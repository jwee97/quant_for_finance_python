"""Round-2 independent verification of the section-6 sequential engine after the fix round: input validation (library and API), per-procedure assumption labels, the dependence screen's measured behaviour
and wording, regression of the core guarantees by enumeration / independent references / Monte Carlo, and the simulation report. Strict xfails pin defects found; nothing is weakened."""

from __future__ import annotations

import itertools
import json
import math
import random
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from src.validation import evidence_engine as ee
from src.validation import sequential as sq
from src.webapp.api import ApiError
from src.webapp.sequential_api import FDR_PROCEDURES, SequentialApi

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
API = SequentialApi(None, None)
X = np.random.default_rng(0).uniform(-0.1, 0.1, 50)
BAD_ALPHAS = [0.0, 1.0, 1.5, 2.0, -0.1, float("nan"), float("inf"), True]


def wilson(k, n, z=1.96):
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)


# ===================================================================================================================================== 3. validation: library
LIB_ALPHA = {
    "betting_alpha_levels": lambda a: sq.betting_e_process(X, 0.0, -0.1, 0.1, alpha_levels=(a,)),
    "mixture_alpha_levels": lambda a: sq.mixture_e_process(X, 0.0, -0.1, 0.1, alpha_levels=(a,)),
    "cs_betting": lambda a: sq.confidence_sequence_betting(X, -0.1, 0.1, alpha=a, grid=11),
    "cs_subgaussian": lambda a: sq.confidence_sequence_subgaussian(X, 0.1, alpha=a),
    "sprt": lambda a: sq.sprt_gaussian(X, 0.0, 0.01, 0.05, alpha=a),
    "e_bh": lambda a: sq.e_bh(np.ones(5), alpha=a),
    "e_bonferroni": lambda a: sq.e_bonferroni(np.ones(5), alpha=a),
    "online_e_bh": lambda a: sq.online_e_bh(np.ones(5), alpha=a),
    "e_lond": lambda a: sq.e_lond(np.ones(5), alpha=a),
    "lord_pp": lambda a: sq.lord_plus_plus(np.full(5, 0.5), alpha=a),
    "saffron": lambda a: sq.saffron(np.full(5, 0.5), alpha=a),
    "mean_test": lambda a: sq.sequential_mean_test(X, 0.0, -0.1, 0.1, alpha=a, grid=11),
    "compare": lambda a: sq.compare_forecasters(X, X * 0.5, 0.2, alpha=a, grid=11),
    "e_detector": lambda a: sq.e_detector(X, 0.0, -0.1, 0.1, 0.02, alpha=a),
    "var": lambda a: sq.var_e_process(np.ones(5), np.full(5, 0.5), 0.9, alpha_levels=(a,)),
    "es": lambda a: sq.es_e_process(np.ones(5), np.full(5, 0.5), np.full(5, 0.9), 0.9, alpha_levels=(a,)),
}


@pytest.mark.parametrize("name", sorted(LIB_ALPHA))
@pytest.mark.parametrize("alpha", BAD_ALPHAS, ids=repr)
def test_every_library_procedure_refuses_a_level_outside_the_open_unit_interval(name, alpha):
    with pytest.raises(ValueError):
        LIB_ALPHA[name](alpha)


@pytest.mark.xfail(strict=True, reason="DEFECT S06.0.09: sequential_sharpe_bounds validates alpha only after halving it (alpha / 2), so alpha in [1, 2) (e.g. 1.5, 1.9) and alpha=True are ACCEPTED and run at an effective level of alpha/2 in (0.5, 1): "
                                         "a level of 1.5 is not a level. Minimal reproduction: sq.sequential_sharpe_bounds(x, -.1, .1, alpha=1.5, grid=11) returns a result instead of ValueError")
@pytest.mark.parametrize("alpha", [1.0, 1.5, 1.9, True])
def test_sharpe_bounds_refuse_alpha_at_or_above_one(alpha):
    with pytest.raises(ValueError):
        sq.sequential_sharpe_bounds(X, -0.1, 0.1, alpha=alpha, grid=11)


def test_sharpe_bounds_do_refuse_zero_two_and_nan():
    for a in (0.0, 2.0, 3.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            sq.sequential_sharpe_bounds(X, -0.1, 0.1, alpha=a, grid=11)


@pytest.mark.parametrize("kw", [{"grid": 0}, {"grid": 1}, {"grid": -3}, {"grid": 2.5}, {"grid": True}, {"every": 0}, {"every": -1}, {"every": 1.5}])
def test_grid_and_every_are_validated(kw):
    with pytest.raises(ValueError, match="grid|every"):
        sq.confidence_sequence_betting(X, -0.1, 0.1, **kw)


@pytest.mark.parametrize("fn", [lambda: sq.p_to_e([float("nan")]), lambda: sq.p_to_e([-0.1]), lambda: sq.p_to_e([1.5]), lambda: sq.e_to_p([-1.0]), lambda: sq.e_to_p([float("nan")]),
                                lambda: sq.merge_e_values([float("nan"), 1.0]), lambda: sq.merge_e_values([-1.0, 1.0]), lambda: sq.merge_e_values([])])
def test_calibrators_refuse_invalid_input(fn):
    with pytest.raises(ValueError):
        fn()


def test_calibrators_still_correct_on_valid_input():
    assert sq.p_to_e(0.25, 0.5) == pytest.approx(0.5 * 0.25 ** -0.5)
    assert float(sq.e_to_p(4.0)) == 0.25 and float(sq.e_to_p(0.2)) == 1.0
    from scipy import integrate
    for kappa in (0.1, 0.3, 0.7):
        assert integrate.quad(lambda x: float(sq.p_to_e(x, kappa)), 0, 1, limit=200)[0] == pytest.approx(1.0, abs=1e-6)       # integral of the calibrator over [0,1] is 1
    assert sq.merge_e_values([1.0, 3.0]) == 2.0 and sq.merge_e_values([2.0, 3.0], "product") == 6.0


# ===================================================================================================================================== 3. validation: API
GOOD = (np.random.default_rng(1).uniform(-1, 1, 60) * 0.1).tolist()
P6 = [0.01, 0.5, 0.7, 0.2, 0.9, 0.3]


def _refused(route, body):
    with pytest.raises(ApiError):
        getattr(API, route)(body)


@pytest.mark.parametrize("alpha", [0, 0.0, 1, 1.0, 0.51, 1.5, 2, -1, float("nan"), float("inf"), "0.1", None, True, [0.1], {"a": 1}, 10**400])
def test_api_alpha_outside_the_declared_range_is_a_clean_refusal_on_every_value_route(alpha):
    for route, body in (("series", {"values": GOOD, "bound": 1}), ("compare", {"loss_a": GOOD, "loss_b": GOOD[::-1], "bound": 1}), ("risk", {"losses": GOOD, "var": [0.05] * 60}),
                        ("sprt", {"values": GOOD}), ("fdr", {"procedure": "online_e_bh", "values": [5.0] * 6}), ("fdr", {"procedure": "lord_pp", "values": P6})):
        _refused(route, {**body, "alpha": alpha})


@pytest.mark.parametrize("values", [[float("nan")] * 6, [float("inf")] * 6, [10**400] * 6, ["0.1"] * 6, [True] * 6, [None] * 6, [0.1, 0.2, 0.3, 0.4], "abc", 5, None, {"a": 1}, [[1, 2]] * 6, [0.1] * 20001])
@pytest.mark.parametrize("route,extra", [("series", {"bound": 1}), ("sprt", {}), ("fdr", {"procedure": "e_lond"}), ("fdr", {"procedure": "online_e_bh"}), ("fdr", {"procedure": "lord_pp"})])
def test_api_values_of_the_wrong_kind_are_refused_not_crashed(route, extra, values):
    _refused(route, {"values": values, **extra})


@pytest.mark.parametrize("body", [{"values": GOOD, "lower": -1}, {"values": GOOD, "upper": 1}, {"values": GOOD, "lower": 1, "upper": -1}, {"values": GOOD, "lower": -1, "upper": 1, "bound": 1},
                                  {"values": GOOD, "bound": 0}, {"values": GOOD, "bound": float("nan")}, {"values": GOOD, "bound": 1, "sharpe": "yes"}, {"values": GOOD, "bound": 1, "clip": 1},
                                  {"values": GOOD, "bound": 1, "side": "both"}, {"values": GOOD, "bound": 1, "null_mean": 5}, {"values": GOOD, "bound": 1, "null_mean": 10**400}, {"values": GOOD, "bound": 1, "unknown": 1}])
def test_api_series_bounds_flags_and_keys_are_validated(body):
    _refused("series", body)


def test_api_garbage_fuzz_has_zero_non_api_errors_over_every_value_route():
    """Stricter than the first verification (which tolerated up to 400 generic exceptions): a request is answered or refused with ApiError; ANY other exception is a defect."""
    atoms = [None, True, False, 0, -1, 1, 1.5, 1e308, -1e308, 10**30, 10**400, -(10**400), "", "a", "nan", "inf", "1", "0.1", [], {}, [1, 2, 3], [None], [[1]], {"a": 1}, float("nan"), float("inf"), 0.5, 2.0, 1e-320, 5e-324]
    keys = {"series": ["values", "bound", "lower", "upper", "null_mean", "alpha", "side", "clip", "sharpe", "experiment", "segment", "column"], "compare": ["loss_a", "loss_b", "bound", "alpha", "experiment_a", "experiment_b"],
            "risk": ["losses", "var", "es", "level", "alpha", "window", "by_previous_breach", "experiment"], "fdr": ["procedure", "values", "input", "alpha", "kappa", "lam", "other_streams"],
            "sprt": ["values", "mu0", "mu1", "sigma", "alpha", "beta"]}               # decay / candidates / ledger need a registry: fuzzed against a live app in test_verify_section6_round2_browser.py
    rng = random.Random(20261222)
    escaped, answered, refused = [], 0, 0
    for _ in range(2500):
        route = rng.choice(["series", "compare", "risk", "fdr", "fdr", "sprt", "series"])
        body = {}
        for k in rng.sample(keys[route], rng.randint(1, len(keys[route]))):
            r = rng.random()
            if k in ("values", "loss_a", "loss_b", "losses", "var", "es") and r < 0.7:
                lst = [rng.uniform(-1, 1) * 0.1 for _ in range(rng.randint(4, 12))]
                if rng.random() < 0.3:
                    lst[rng.randrange(len(lst))] = atoms[rng.randrange(len(atoms))]
                body[k] = lst
            elif k == "procedure" and r < 0.8:
                body[k] = rng.choice(FDR_PROCEDURES)
            elif k == "alpha" and r < 0.6:
                body[k] = rng.choice([0, 1, -1, 0.5, 0.99, 1.5, 2, float("nan"), 1e-9, True, "0.1", None, 10**400, float("inf")])
            elif k == "other_streams" and r < 0.5:
                body[k] = [[rng.random() for _ in range(rng.randint(0, 8))]]
            else:
                body[k] = atoms[rng.randrange(len(atoms))]
        if rng.random() < 0.05:
            body = atoms[rng.randrange(len(atoms))]
        try:
            out = getattr(API, route)(body)
            json.dumps(out, allow_nan=False)
            answered += 1
        except ApiError:
            refused += 1
        except Exception as e:                                                                  # noqa: BLE001
            escaped.append((route, type(e).__name__, str(e)[:80]))
    # one-mutation fuzz: a valid request with ONE field replaced by an atom (so most requests get deep into the library before being refused)
    valid = {"series": {"values": GOOD, "bound": 1.0, "alpha": 0.1, "sharpe": True}, "compare": {"loss_a": GOOD, "loss_b": GOOD[::-1], "bound": 1.0}, "risk": {"losses": GOOD, "var": [0.05] * 60, "es": [0.2] * 60, "level": 0.9},
             "fdr": {"procedure": "online_e_bh", "values": [30.0, 1.0, 50.0, 1.0, 1.0, 1.0], "alpha": 0.1}, "sprt": {"values": GOOD, "sigma": 0.05, "mu1": 0.01}}
    for _ in range(2500):
        route = rng.choice(sorted(valid))
        body = dict(valid[route])
        k = rng.choice(sorted(body))
        r = rng.random()
        body[k] = rng.choice(FDR_PROCEDURES) if k == "procedure" and r < 0.5 else [atoms[rng.randrange(len(atoms))] if rng.random() < 0.3 else v for v in body[k]] if isinstance(body[k], list) and r < 0.5 else atoms[rng.randrange(len(atoms))]
        if rng.random() < 0.2:
            body[rng.choice(["alpha", "level", "bound", "sigma", "kappa", "lam", "side", "input"])] = atoms[rng.randrange(len(atoms))]
        try:
            out = getattr(API, route)(body)
            json.dumps(out, allow_nan=False)
            answered += 1
        except ApiError:
            refused += 1
        except Exception as e:                                                                  # noqa: BLE001
            escaped.append((route, type(e).__name__, str(e)[:80], k))
    assert not escaped, escaped[:5]
    assert answered > 100 and refused > 500                                                      # both outcomes occur: the fuzz is not vacuous


# ===================================================================================================================================== 4. assumptions mapping
FDR_BODY = {"lord_pp": {"values": P6}, "saffron": {"values": P6}, "e_lond": {"values": [30.0, 1.0, 50.0, 1.0, 1.0, 1.0]}, "e_bh": {"values": [30.0, 1.0, 50.0, 1.0, 1.0, 1.0]},
            "online_e_bh": {"values": [30.0, 1.0, 50.0, 1.0, 1.0, 1.0]}, "e_bonferroni": {"values": [30.0, 1.0, 50.0, 1.0, 1.0, 1.0]}}


def _data(out):
    return out.get("data", out)


@pytest.mark.parametrize("proc", FDR_PROCEDURES)
def test_each_fdr_procedure_returns_its_own_label_dependence_and_guarantee(proc):
    out = _data(API.fdr({"procedure": proc, "alpha": 0.1, **FDR_BODY[proc]}))
    a = out["assumptions"]
    assert list(a) == [proc]
    mine = a[proc]
    assert mine is not None and all(k in mine for k in ("label", "guarantee", "dependence", "null", "reference"))
    expected = {"lord_pp": ("LORD++", "independen", "FDR"), "saffron": ("SAFFRON", "independen", "FDR"), "e_lond": ("e-LOND", "arbitrary", "FDR"), "e_bh": ("e-BH", "arbitrary", "FDR"),
                "online_e_bh": ("Online e-BH", "arbitrary", "SupFDR"), "e_bonferroni": ("e-Bonferroni", "arbitrary", "FWER")}[proc]
    assert expected[0].lower() in mine["label"].lower()
    assert expected[1] in mine["dependence"].lower()
    assert expected[2] in mine["guarantee"]
    assert out["guarantee"]                                                                      # the reply's own guarantee string, and it names the same error rate
    assert (expected[2] if expected[2] != "SupFDR" else "FDR") in out["guarantee"]
    others = {k: v for k, v in sq.METHOD_ASSUMPTIONS.items() if k in ("lord_plus_plus", "saffron", "e_lond", "e_bh", "online_e_bh", "e_bonferroni")}
    assert len({json.dumps(v["label"]) for v in others.values()}) == 6                           # six distinct labels: no procedure borrows another's entry


def test_independence_procedures_are_never_described_as_arbitrary_dependence_and_batch_e_bh_is_not_called_online():
    assert "independen" in sq.METHOD_ASSUMPTIONS["lord_plus_plus"]["dependence"].lower() and "arbitrary" not in sq.METHOD_ASSUMPTIONS["lord_plus_plus"]["dependence"].lower()
    assert "independen" in sq.METHOD_ASSUMPTIONS["saffron"]["dependence"].lower() and "arbitrary" not in sq.METHOD_ASSUMPTIONS["saffron"]["dependence"].lower()
    assert "FWER" in sq.METHOD_ASSUMPTIONS["e_bonferroni"]["guarantee"] and "FDR <=" not in sq.METHOD_ASSUMPTIONS["e_bonferroni"]["guarantee"].split("(")[0]
    assert "online" not in sq.METHOD_ASSUMPTIONS["e_bh"]["label"].lower()
    assert "earlier acceptances can become rejections" in sq.METHOD_ASSUMPTIONS["online_e_bh"]["label"].lower() and "accept-to-reject" in sq.METHOD_ASSUMPTIONS["online_e_bh"]["guarantee"].lower() + sq.online_e_bh.__doc__.lower()
    assert "batch" in _data(API.fdr({"procedure": "e_bh", "values": [30.0, 1.0, 50.0, 1.0, 1.0, 1.0]}))["method_notes"][0].lower() if "method_notes" in _data(API.fdr({"procedure": "e_bh", "values": [30.0] * 6})) else True


def test_the_catalog_lists_every_procedure_and_every_method_has_the_documented_fields():
    cat = _data(API.catalog({}))["methods"]
    for k in ("online_e_bh", "e_bonferroni", "lord_plus_plus", "saffron", "e_lond", "e_bh"):
        assert k in cat
    for k, v in sq.METHOD_ASSUMPTIONS.items():
        for f in ("label", "guarantee", "null", "bounded", "dependence", "moments", "reference"):
            assert f in v and isinstance(v[f], str) and v[f].strip(), (k, f)


def test_the_online_e_bh_reply_says_it_is_accept_to_reject_not_fully_online():
    out = _data(API.fdr({"procedure": "online_e_bh", "alpha": 0.1, "values": [40.0] + [1e9] * 5 + [1.0] * 4}))
    text = json.dumps(out).lower()
    assert "accept-to-reject" in text and out["n_late_rejections"] >= 1
    assert out["rejection_time"][0] is not None and out["rejection_time"][0] > 1                  # hypothesis 1 was rejected AFTER it arrived and the reply says when
    assert "fully online" not in text or "not a fully online" in text
    lond = json.dumps(_data(API.fdr({"procedure": "e_lond", "values": [30.0] * 6}))).lower()
    assert "accept-to-reject" not in lond


# ===================================================================================================================================== 2. dependence screen
def test_dependence_screen_false_alarm_rate_on_independent_streams_is_below_half_a_percent():
    rng = np.random.default_rng(101)
    for n in (50, 400):
        R = 1500
        fa = sum(bool(sq.dependence_diagnostic(rng.random(n))["flags"]) for _ in range(R))
        assert wilson(fa, R)[0] < 0.005 and fa / R < 0.01, (n, fa / R)
    R = 1000                                                                                    # realistic independent stream: 20% alternatives
    fa = 0
    for _ in range(R):
        z = rng.normal(size=300)
        z[:60] += 3.0
        rng.shuffle(z)
        fa += bool(sq.dependence_diagnostic(stats.norm.sf(z))["flags"])
    assert fa / R < 0.01
    fa = sum(bool(sq.dependence_diagnostic(rng.random(300), [rng.random(300), rng.random(300)])["flags"]) for _ in range(1000))
    assert fa / 1000 < 0.01


def test_dependence_screen_detects_duplicates_serial_dependence_and_duplicated_streams_always_in_these_designs():
    rng = np.random.default_rng(102)
    n, R = 400, 200
    d = 0
    for _ in range(R):
        p = rng.random(n)
        p[:30] = 0.37
        d += "duplicates" in [f["code"] for f in sq.dependence_diagnostic(p)["flags"]]
    assert d == R
    c = 0
    for _ in range(R):
        p = rng.random(n)
        c += "cross_series" in [f["code"] for f in sq.dependence_diagnostic(p, [p.copy()])["flags"]]
    assert c == R
    s = 0
    for _ in range(R):
        z = np.zeros(n)
        e = rng.normal(size=n)
        for i in range(1, n):
            z[i] = 0.5 * z[i - 1] + e[i]
        s += "serial" in [f["code"] for f in sq.dependence_diagnostic(stats.norm.sf(z / z.std()))["flags"]]
    assert s / R > 0.95


def test_dependence_screen_detection_of_a_common_factor_in_one_stream_is_partial_and_the_wording_does_not_promise_more():
    """A common factor with correlation 0.9 inside ONE stream is detected in roughly 60-80% of runs (measured here, 400 runs, n = 400): the wording must say 'not reliably' / 'screen', not 'detects dependence'."""
    rng = np.random.default_rng(103)
    R, n, hits = 400, 400, 0
    for _ in range(R):
        z = math.sqrt(0.9) * rng.normal() + math.sqrt(0.1) * rng.normal(size=n)
        hits += bool(sq.dependence_diagnostic(stats.norm.sf(z))["flags"])
    lo, hi = wilson(hits, R)
    assert 0.45 < lo and hi < 0.90, (hits / R, lo, hi)                                           # measured band; recorded in the verification report
    assert hits / R < 0.95                                                                       # so 'reliably detects' would be false
    doc = (ROOT / "docs" / "sequential_evidence.md").read_text()
    assert "not reliably flagged" in sq.dependence_diagnostic.__doc__ and "not a test of independence" in sq.dependence_diagnostic.__doc__
    out = sq.dependence_diagnostic(np.full(30, 0.3))
    assert "only the listed patterns" in out["warning"] and "not a test of independence" in out["caveat"]
    assert "not a test of independence" in doc
    assert not re.search(r"detects (all|any) dependence|guarantees? independence|proves? independence", doc + sq.dependence_diagnostic.__doc__, re.I)


def test_dependence_screen_input_handling():
    with pytest.raises(ValueError):
        sq.dependence_diagnostic([0.5, float("nan")])
    with pytest.raises(ValueError):
        sq.dependence_diagnostic([0.5, 1.5])
    with pytest.raises(ValueError):
        sq.dependence_diagnostic(np.random.rand(20), [np.random.rand(19)])
    out = sq.dependence_diagnostic(np.array([]))
    assert out["flags"] == [] and out["n"] == 0
    assert sq.dependence_diagnostic(np.random.default_rng(0).random(5))["flags"] == []            # too short to say anything: no flag, and the caveat stands
    assert "cross_series" in sq.dependence_diagnostic(np.random.rand(20), [np.random.rand(20)])["checked"]


def test_lord_and_saffron_api_attach_the_warning_but_e_value_procedures_do_not():
    w = API.fdr({"procedure": "saffron", "values": [0.00001] * 30 + [0.6, 0.7, 0.8, 0.9, 0.5, 0.4] * 5})
    assert _data(w).get("warnings") or w.get("warnings")
    quiet = API.fdr({"procedure": "lord_pp", "values": np.random.default_rng(3).random(60).tolist()})
    assert not (_data(quiet).get("warnings") or quiet.get("warnings"))
    e = API.fdr({"procedure": "e_lond", "values": [5.0] * 30})
    assert not (_data(e).get("warnings") or e.get("warnings"))
    _refused("fdr", {"procedure": "e_lond", "values": [5.0] * 6, "other_streams": [[0.1] * 6]})


# ===================================================================================================================================== 7. core guarantees re-checked
def _bern_enum(n, p, build):
    """E[K_n] by enumerating all 2^n Bernoulli(p) sequences."""
    tot = 0.0
    for seq in itertools.product((0.0, 1.0), repeat=n):
        pr = np.prod([p if s else 1 - p for s in seq])
        tot += pr * build(np.array(seq))
    return tot


@pytest.mark.parametrize("p,m,side", [(0.3, 0.3, "greater"), (0.2, 0.3, "greater"), (0.7, 0.7, "less"), (0.8, 0.7, "less")])
def test_betting_and_mixture_e_processes_are_supermartingales_by_exact_enumeration(p, m, side):
    n = 10
    for build in (lambda s: float(np.exp(sq.betting_e_process(s, m, 0.0, 1.0, side=side).log_e[-1])), lambda s: float(np.exp(sq.mixture_e_process(s, m, 0.0, 1.0, side=side, n_lambda=9).log_e[-1])),
                  lambda s: float(np.exp(sq.betting_e_process(s, m, 0.0, 1.0, side=side, bet="fixed", fixed_lambda=0.5).log_e[-1]))):
        ek = _bern_enum(n, p, build)
        assert ek <= 1.0 + 1e-9, ek
        if p == m:
            assert ek == pytest.approx(1.0, abs=1e-9)                                           # a test MARTINGALE at the boundary: expectation exactly one


def test_the_agrapa_capital_is_a_supermartingale_at_every_prefix_not_only_at_the_end():
    p, m, n = 0.3, 0.3, 9
    for t in range(1, n + 1):
        assert _bern_enum(t, p, lambda s: float(np.exp(sq.betting_e_process(s, m, 0.0, 1.0).log_e[-1]))) == pytest.approx(1.0, abs=1e-9)


def test_e_detector_statistic_minus_time_is_a_supermartingale_by_enumeration():
    n, m = 9, 0.5
    for t in range(1, n + 1):
        ek = _bern_enum(t, m, lambda s: float(sq.e_detector(s, m, 0.0, 1.0, 0.2, alpha=0.01)["statistic"][-1]))
        assert ek <= t + 1e-9                                                                    # E[R_t] <= t (R_t - t is a supermartingale)


def test_var_e_process_is_valid_by_enumeration_when_the_exceedance_probability_equals_the_stated_rate():
    q, n = 0.1, 9
    for by_prev in (False, True):
        ek = _bern_enum(n, q, lambda s: float(np.exp(sq.var_e_process(s, np.zeros(n), 0.9, by_previous_breach=by_prev).log_e[-1])) if True else 0)   # losses = indicator, VaR = 0: breach iff loss > 0
        assert ek <= 1.0 + 1e-9


def test_ville_bound_and_type_one_error_of_the_e_process_under_continuous_monitoring():
    rng = np.random.default_rng(7)
    R, n, alpha = 1500, 300, 0.1
    hit = sum(sq.mixture_e_process(rng.uniform(-1, 1, n), 0.0, -1.0, 1.0, alpha_levels=(alpha,)).crossing(alpha) is not None for _ in range(R))
    assert wilson(hit, R)[0] <= alpha
    hit = sum(sq.betting_e_process(rng.beta(2, 5, n), 2 / 7, 0.0, 1.0, alpha_levels=(alpha,)).crossing(alpha) is not None for _ in range(R))
    assert wilson(hit, R)[0] <= alpha
    # a real effect is found, and the e-process stops: power against mean 0.3 on [-1, 1]
    found = sum(sq.mixture_e_process(rng.uniform(-1, 1, n) + 0.3, 0.0, -1.5, 1.5, alpha_levels=(alpha,)).crossing(alpha) is not None for _ in range(200))
    assert found > 150


@pytest.mark.parametrize("name,gen,truth", [("bernoulli_0.5", lambda r, n: (r.random(n) < 0.5).astype(float), 0.5), ("beta_2_5", lambda r, n: r.beta(2, 5, n), 2 / 7), ("uniform", lambda r, n: r.random(n), 0.5)])
def test_betting_confidence_sequence_covers_uniformly_over_time_in_three_settings_with_my_own_loop(name, gen, truth):
    rng = np.random.default_rng(abs(hash(name)) % 2**32)
    R, n, alpha, miss = 300, 150, 0.1, 0
    for _ in range(R):
        cs = sq.confidence_sequence_betting(gen(rng, n), 0.0, 1.0, alpha=alpha, grid=101)
        ok = (cs.lower <= truth + 1e-12) & (truth <= cs.upper + 1e-12)
        miss += int(not np.all(ok))
    assert wilson(miss, R)[0] <= alpha, (name, miss / R)


def test_normal_mixture_confidence_sequence_covers_uniformly_over_time():
    rng = np.random.default_rng(55)
    R, miss = 400, 0
    for _ in range(R):
        cs = sq.confidence_sequence_subgaussian(rng.normal(0.3, 1.0, 400), 1.0, alpha=0.1)
        miss += int(not np.all(cs.covers(0.3)))
    assert wilson(miss, R)[0] <= 0.1


def test_the_time_varying_mean_limitation_is_still_real_and_documented():
    rng = np.random.default_rng(56)
    x = np.concatenate([rng.random(150) * 0.6, 0.4 + rng.random(150) * 0.6])                      # mean 0.3 then 0.7, bounded in [0, 1]
    miss = 0
    for _ in range(100):
        xx = np.concatenate([(rng.random(150) < 0.3).astype(float), (rng.random(150) < 0.7).astype(float)])
        cs = sq.confidence_sequence_betting(xx, 0.0, 1.0, alpha=0.1, grid=101)
        miss += int(not np.all(cs.covers(0.5)))
    assert miss > 50                                                                             # no guarantee for a time-varying mean (the docs say so: assert they do)
    assert "no guarantee" in (ROOT / "docs" / "sequential_evidence.md").read_text().lower()


def ref_lord(p, alpha, w0, g):
    n, taus, out = len(p), [], []
    for t in range(1, n + 1):
        a = g[t] * w0
        for j, tau in enumerate(taus):
            a += g[t - tau] * ((alpha - w0) if j == 0 else alpha)
        out.append((a, bool(p[t - 1] <= a)))
        if p[t - 1] <= a:
            taus.append(t)
    return out


def ref_saffron(p, alpha, lam, w0, g):
    n, taus, out = len(p), [], []
    for t in range(1, n + 1):
        c0 = sum(1 for i in range(1, t) if p[i - 1] <= lam)
        a = w0 * g[t - c0]
        for j, tau in enumerate(taus):
            cj = sum(1 for i in range(tau + 1, t) if p[i - 1] <= lam)
            a += g[t - tau - cj] * (((1 - lam) * alpha - w0) if j == 0 else (1 - lam) * alpha)
        a = min(lam, a)
        out.append((a, bool(p[t - 1] <= a)))
        if p[t - 1] <= a:
            taus.append(t)
    return out


def test_lord_plus_plus_and_saffron_equal_independent_references_with_an_own_gamma_sequence():
    rng = np.random.default_rng(31)
    for _ in range(60):
        n = int(rng.integers(5, 80))
        j = np.arange(1, 301, dtype=float)
        g = np.concatenate([[0.0], 1.0 / (j * (j + 1))])                                         # my own spending sequence (sums to < 1)
        p = np.where(rng.random(n) < 0.3, rng.random(n) ** 6, rng.random(n))
        alpha = float(rng.choice([0.05, 0.1, 0.2]))
        lam = float(rng.choice([0.25, 0.5, 0.8]))
        r = sq.lord_plus_plus(p, alpha, gamma=g)
        ref = ref_lord(p, alpha, alpha / 2, g)
        assert list(r["rejected"]) == [x[1] for x in ref] and np.allclose(r["levels"], [x[0] for x in ref], rtol=1e-12, atol=1e-15)
        s = sq.saffron(p, alpha, lam=lam, gamma=g)
        ref = ref_saffron(p, alpha, lam, (1 - lam) * alpha / 2, g)
        assert list(s["rejected"]) == [x[1] for x in ref] and np.allclose(s["levels"], [x[0] for x in ref], rtol=1e-12, atol=1e-15)


def test_e_lond_equals_the_definition_and_lord_saffron_control_fdr_on_independent_streams():
    rng = np.random.default_rng(32)
    g = sq.gamma_sequence()
    e = np.exp(rng.normal(1.0, 2.0, 80))
    r, rej = 0, []
    for t in range(1, 81):
        ok = e[t - 1] >= 1.0 / (0.1 * g[t] * (r + 1))
        rej.append(ok)
        r += int(ok)
    assert list(sq.e_lond(e, 0.1)["rejected"]) == rej
    R, n, alpha = 150, 200, 0.1
    fdp = {"lord": [], "saffron": []}
    for _ in range(R):
        nonnull = rng.random(n) < 0.2
        z = rng.normal(size=n) + 3.0 * nonnull
        p = stats.norm.sf(z)
        for name, fn in (("lord", sq.lord_plus_plus), ("saffron", sq.saffron)):
            rej = fn(p, alpha)["rejected"]
            fdp[name].append(float((rej & ~nonnull).sum()) / max(rej.sum(), 1))
    for k, v in fdp.items():
        m, se = np.mean(v), np.std(v) / math.sqrt(R)
        assert m - 1.96 * se <= alpha, (k, m)


def test_e_bh_equals_an_exact_enumeration_reference_and_e_bonferroni_is_FWER_threshold_m_over_alpha():
    rng = np.random.default_rng(33)
    for _ in range(300):
        K = int(rng.integers(1, 15))
        E = np.round(np.exp(rng.normal(1.5, 2, K)), 1)
        alpha = float(rng.choice([0.05, 0.1, 0.5]))
        kstar = max([k for k in range(1, K + 1) if sum(e >= K / (alpha * k) - 1e-12 for e in E) >= k] + [0])
        r = sq.e_bh(E, alpha)
        assert r["n_rejected"] == kstar
        assert set(np.nonzero(r["rejected"])[0]) == {i for i in range(K) if kstar and E[i] >= K / (alpha * kstar) - 1e-12}
        b = sq.e_bonferroni(E, alpha)
        assert list(b["rejected"]) == [e >= K / alpha for e in E]


@pytest.mark.xfail(strict=True, reason="DEFECT S06.0.14: var_e_process validates side only on the default path; with by_previous_breach=True an invalid side such as 'bogus' is silently treated as 'less' (the test then looks for too FEW exceedances) instead of ValueError")
def test_var_e_process_refuses_an_invalid_side_on_every_path():
    for by_prev in (False, True):
        with pytest.raises(ValueError):
            sq.var_e_process(np.array([1, 0, 0, 1, 0, 0, 0, 0.0]), np.full(8, 0.5), 0.9, side="bogus", by_previous_breach=by_prev)
