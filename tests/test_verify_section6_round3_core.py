"""Round-3 independent re-verification of S06.0.09 (Sharpe bounds), S06.0.14 (VaR/ES e-backtest) and S06.0.19 (assumption / dependence documentation).

Values are generated here (not taken from the fixer's list): numpy scalars, 0-d arrays, Decimal, Fraction, strings, bytes, bools, NaN, inf, huge ints. Strict xfails pin the defects found; nothing is weakened.
"""
from __future__ import annotations

import inspect
import json
import re
import subprocess
import sys
import warnings
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from src.validation import sequential as sq
from src.webapp.api import ApiError
from src.webapp.sequential_api import SequentialApi

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
REP = json.loads((ROOT / "reports" / "sequential_simulations.json").read_text())
R = np.random.default_rng(97)
X = R.uniform(-0.05, 0.05, 60)
P = R.uniform(0, 1, 30)
E = R.uniform(0, 5, 30)
L = np.abs(R.normal(0, 1, 60))
V, ES = np.full(60, 2.0), np.full(60, 3.0)

# invalid for a level strictly inside (0, 1); the numbers in (0,1) are deliberately absent
INVALID = [0, 0.0, -0.0, 1, 1.0, -1, -0.1, 1.5, 2, 1e300, -1e300, float("nan"), float("inf"), -float("inf"), True, False, None, "0.05", "nan", "", b"0.5", [0.5], (0.5,), np.array([0.5]), np.array([0.5, 0.6]),
           {"a": 1}, object(), np.float64("nan"), np.float32(1.0), np.float64(0), np.int64(1), np.int64(0), np.bool_(True), np.array(1.5), np.array(float("nan")), np.array(True), Decimal("1.5"), Decimal("NaN"),
           Decimal("0"), Decimal("Infinity"), Fraction(3, 2), Fraction(0), Fraction(1), 1 + 0j, 0.5 + 0j, -1e-320 * 0 - 1e-5, 1 + 1e-12]
CALLS = {
    "betting_e_process": (lambda k, v: sq.betting_e_process(X, 0.0, -0.1, 0.1, **{k: v}), ("alpha_levels",)),
    "mixture_e_process": (lambda k, v: sq.mixture_e_process(X, 0.0, -0.1, 0.1, **{k: v}), ("alpha_levels",)),
    "confidence_sequence_betting": (lambda k, v: sq.confidence_sequence_betting(X, -0.1, 0.1, grid=11, **{k: v}), ("alpha",)),
    "confidence_sequence_subgaussian": (lambda k, v: sq.confidence_sequence_subgaussian(X, 0.03, **{k: v}), ("alpha",)),
    "sprt_gaussian": (lambda k, v: sq.sprt_gaussian(X, 0.0, 0.01, 0.03, **{k: v}), ("alpha", "beta")),
    "e_bh": (lambda k, v: sq.e_bh(E, **{k: v}), ("alpha",)),
    "e_bonferroni": (lambda k, v: sq.e_bonferroni(E, **{k: v}), ("alpha",)),
    "lord_plus_plus": (lambda k, v: sq.lord_plus_plus(P, **{k: v}), ("alpha",)),
    "saffron": (lambda k, v: sq.saffron(P, **{k: v}), ("alpha",)),
    "e_lond": (lambda k, v: sq.e_lond(E, **{k: v}), ("alpha",)),
    "online_e_bh": (lambda k, v: sq.online_e_bh(E, **{k: v}), ("alpha",)),
    "sequential_mean_test": (lambda k, v: sq.sequential_mean_test(X, 0.0, -0.1, 0.1, grid=11, **{k: v}), ("alpha",)),
    "sequential_sharpe_bounds": (lambda k, v: sq.sequential_sharpe_bounds(X, -0.1, 0.1, grid=11, **{k: v}), ("alpha",)),
    "compare_forecasters": (lambda k, v: sq.compare_forecasters(L, L[::-1], 5.0, grid=11, **{k: v}), ("alpha",)),
    "var_e_process": (lambda k, v: sq.var_e_process(L, V, **{k: v}), ("level", "alpha_levels")),
    "es_e_process": (lambda k, v: sq.es_e_process(L, V, ES, **{k: v}), ("level", "alpha_levels")),
    "joint_var_es_e_process": (lambda k, v: sq.joint_var_es_e_process(L, V, ES, **{k: v}), ("level", "alpha_levels")),
    "e_detector": (lambda k, v: sq.e_detector(R.uniform(0, 1, 50), 0.5, 0.0, 1.0, 0.1, **{k: v}), ("alpha",)),
}
OVERFLOW = lambda v: isinstance(v, int) and not isinstance(v, bool) and abs(v) > 10**308  # noqa: E731


def _wrap(k, v):
    return (v,) if k == "alpha_levels" else v


def _public_level_params():
    out = []
    for name, f in inspect.getmembers(sq, inspect.isfunction):
        if not name.startswith("_") and f.__module__ == sq.__name__:
            out += [(name, p) for p in inspect.signature(f).parameters if p in ("alpha", "level", "beta", "alpha_levels")]
    return out


def test_table_covers_every_public_alpha_level_beta_parameter():
    assert {(n, p) for n, p in _public_level_params()} == {(n, p) for n, (_, ps) in CALLS.items() for p in ps}


@pytest.mark.parametrize("name,param", [(n, p) for n, (_, ps) in CALLS.items() for p in ps])
@pytest.mark.parametrize("bad", INVALID, ids=lambda b: type(b).__name__ + ":" + repr(b)[:18])
def test_library_refuses_every_invalid_level_with_valueerror(name, param, bad):
    with pytest.raises(ValueError):
        CALLS[name][0](param, _wrap(param, bad))


@pytest.mark.parametrize("name,param", [(n, p) for n, (_, ps) in CALLS.items() for p in ps])
@pytest.mark.parametrize("ok", [0.2, np.float64(0.2), np.float32(0.25), Fraction(1, 5), np.array(0.2)], ids=lambda b: type(b).__name__)
def test_valid_levels_of_any_numeric_type_are_accepted(name, param, ok):
    CALLS[name][0](param, _wrap(param, ok))


@pytest.mark.parametrize("name,param", [(n, p) for n, (_, ps) in CALLS.items() for p in ps])
@pytest.mark.parametrize("huge", [10**400, -(10**400)], ids=["+1e400", "-1e400"])
@pytest.mark.xfail(strict=True, reason="DEFECT S06.0.09/S06.0.14 (low severity): an integer level outside the float range raises OverflowError (float() inside _alpha) instead of ValueError, so the documented 'ValueError for an invalid level' contract "
                                       "fails for every public procedure. Repro: sq.sequential_sharpe_bounds(x, -.1, .1, alpha=10**400, grid=11); sq.var_e_process(L, V, level=10**400). The API converts it to 400 only because it range-checks first")
def test_out_of_float_range_integer_level_is_a_valueerror(name, param, huge):
    with pytest.raises(ValueError):
        CALLS[name][0](param, _wrap(param, huge))


@pytest.mark.parametrize("bad", [0, 1, -1, 1.5, float("nan"), True, np.float64(1.0), Fraction(3, 2)])
def test_es_lam_max_numeric_out_of_range_raises_valueerror(bad):
    with pytest.raises(ValueError):
        sq.es_e_process(L, V, ES, lam_max=bad)


@pytest.mark.parametrize("bad", [None, "0.5", b"0.5", "", [0.5], (0.5,), {}, object(), 1 + 0j, Decimal("NaN")], ids=lambda b: type(b).__name__)
@pytest.mark.xfail(strict=True, reason="DEFECT S06.0.14 (low): es_e_process(lam_max=None / '0.5' / list / complex / Decimal('NaN')) raises TypeError / decimal.InvalidOperation instead of ValueError "
                                       "(numeric lam_max out of (0, 1) is correctly a ValueError, the non-numeric forms are not). Repro: sq.es_e_process(L, V, ES, lam_max=None)")
def test_es_lam_max_non_numeric_raises_valueerror(bad):
    with pytest.raises(ValueError):
        sq.es_e_process(L, V, ES, lam_max=bad)


@pytest.mark.xfail(strict=True, reason="DEFECT (S06.0.07/compare, outside the 3 re-verified rows; pinned): compare_forecasters never normalises alpha (no _alpha, no float()): a VALID alpha=Decimal('0.2') passes the level checks "
                                       "downstream and then dies with TypeError at np.log(2.0 / alpha), and the result echoes the raw alpha object. Repro: sq.compare_forecasters(a, b, 5.0, alpha=Decimal('0.2'), grid=11)")
def test_compare_forecasters_accepts_a_valid_decimal_alpha():
    sq.compare_forecasters(L, L[::-1], 5.0, alpha=Decimal("0.2"), grid=11)


@pytest.mark.xfail(strict=True, reason="DEFECT (S06.0.07 mixture betting, outside the 3 re-verified rows; pinned): mixture_e_process never validates cap. cap=1.5 or 5 gives log(negative) and returns an all-NaN e-process "
                                       "silently (RuntimeWarning only), cap=-1 a meaningless one; betting_e_process refuses cap outside (0, 1). Repro: sq.mixture_e_process(np.array([0,0,1,.2,0.]), .5, 0, 1, cap=1.5).log_e")
@pytest.mark.parametrize("cap", [1.5, 5.0, -1.0, 0.0, 1.0, float("nan"), float("inf")])
def test_mixture_e_process_validates_cap(cap):
    with pytest.raises(ValueError):
        sq.mixture_e_process(np.array([0, 0, 1, 0.2, 0.0]), 0.5, 0.0, 1.0, cap=cap)


# ----------------------------------------------------------------------------------------------------------- enums
SIDES = ["Greater", "", "both", None, 1, True, b"greater", ["greater"], ("greater",), np.str_("less "), "greater\n", " less", float("nan"), {"a": 1}, "up", "LESS"]


@pytest.mark.parametrize("side", SIDES, ids=lambda s: repr(s)[:16])
@pytest.mark.parametrize("by_prev", [False, True])
def test_var_side_refused_on_both_paths(side, by_prev):
    with pytest.raises(ValueError):
        sq.var_e_process(L, V, side=side, by_previous_breach=by_prev)


@pytest.mark.parametrize("side", SIDES, ids=lambda s: repr(s)[:16])
def test_other_side_parameters_refused(side):
    with pytest.raises(ValueError):
        sq.betting_e_process(X, 0.0, -0.1, 0.1, side=side)
    with pytest.raises(ValueError):
        sq.mixture_e_process(X, 0.0, -0.1, 0.1, side=side)
    with pytest.raises(ValueError):
        sq.sequential_mean_test(X, 0.0, -0.1, 0.1, side=side, grid=11)


@pytest.mark.parametrize("bad", ["Mean", "", None, 1, b"mean", "avg", ["mean"]])
def test_merge_how_and_direction_refused(bad):
    with pytest.raises(ValueError):
        sq.merge_e_values(E, how=bad)
    with pytest.raises(ValueError):
        sq.e_detector(R.uniform(0, 1, 50), 0.5, 0.0, 1.0, 0.1, direction=bad)


def test_both_valid_sides_run_on_both_var_paths():
    for by_prev in (False, True):
        for side in ("greater", "less"):
            assert np.all(np.isfinite(sq.var_e_process(L, V, side=side, by_previous_breach=by_prev).log_e))


@pytest.mark.parametrize("bad_loss", [[np.nan], [np.inf], [-np.inf]])
def test_nan_or_inf_in_losses_or_forecasts_is_refused_not_read_as_no_breach(bad_loss):
    for arr in ("losses", "var"):
        a, b = L.copy(), V.copy()
        (a if arr == "losses" else b)[3] = bad_loss[0]
        with pytest.raises(ValueError):
            sq.var_e_process(a, b)
    with pytest.raises(ValueError):
        sq.sequential_sharpe_bounds(np.r_[X, bad_loss], -0.1, 0.1, grid=11)


# ----------------------------------------------------------------------------------------------------------- Sharpe and VaR mathematics, independent
def test_sharpe_interval_is_monotone_transform_of_rho_bounds_and_contains_estimate():
    out = sq.sequential_sharpe_bounds(R.uniform(-0.02, 0.04, 400), -0.1, 0.1, alpha=0.1, grid=101)
    rho_lo, rho_hi = out["rho_lower"], out["rho_upper"]
    ok = (np.abs(rho_lo) < 1) & (np.abs(rho_hi) < 1)
    assert np.allclose(out["lower"][ok], rho_lo[ok] / np.sqrt(1 - rho_lo[ok] ** 2)) and np.allclose(out["upper"][ok], rho_hi[ok] / np.sqrt(1 - rho_hi[ok] ** 2))
    assert np.all(out["lower"][-50:] <= out["estimate"][-50:] + 1e-9) and np.all(out["estimate"][-50:] <= out["upper"][-50:] + 1e-9)
    assert out["alpha"] == 0.1


def test_sharpe_alpha_is_the_declared_level_not_half_of_it():
    """alpha is split once (alpha/2 for mean, alpha/2 for second moment): the component confidence sequences carry alpha/2."""
    out = sq.sequential_sharpe_bounds(X, -0.1, 0.1, alpha=0.2, grid=21)
    assert out["mean"].alpha == pytest.approx(0.1) and out["second_moment"].alpha == pytest.approx(0.1)


def test_var_e_process_supermartingale_by_exact_enumeration_for_both_paths():
    """E[K_t | past] <= 1 under the stated exceedance probability, checked by enumerating all 2^8 breach sequences (the loss is above the forecast iff the indicator is 1)."""
    import itertools
    n, level = 8, 0.9
    q = 1 - level
    for by_prev in (False, True):
        tot_prob = 0.0
        mean_e = 0.0
        for bits in itertools.product([0, 1], repeat=n):
            pr = float(np.prod([q if b else 1 - q for b in bits]))
            losses = np.where(np.array(bits) == 1, 2.0, 0.0)
            e = float(np.exp(sq.var_e_process(losses, np.full(n, 1.0), level, by_previous_breach=by_prev).log_e[-1]))
            mean_e += pr * e
            tot_prob += pr
        assert tot_prob == pytest.approx(1.0) and mean_e <= 1.0 + 1e-9, (by_prev, mean_e)


# ----------------------------------------------------------------------------------------------------------- API
API = SequentialApi(None, None)
PV, EV, VALS = P.tolist() * 2, E.tolist() * 2, X.tolist()
BADJ = [0, 0.0, 1, 1.0, -1, -0.1, 1.5, 2, 0.5000001, 1e300, 10**400, -(10**400), float("nan"), float("inf"), -float("inf"), True, False, None, "0.05", "NaN", "", [0.05], {"a": 1}, []]
ROUTES = [("series", {"values": VALS, "bound": 0.2}, ["alpha"]), ("series", {"values": VALS, "bound": 0.2, "sharpe": True}, ["alpha"]), ("compare", {"loss_a": L.tolist(), "loss_b": L[::-1].tolist(), "bound": 5}, ["alpha"]),
          ("risk", {"losses": L.tolist(), "var": V.tolist(), "es": ES.tolist()}, ["alpha"]), ("risk", {"losses": L.tolist(), "var": V.tolist()}, ["level"]),
          ("fdr", {"procedure": "lord_pp", "values": PV}, ["alpha"]), ("fdr", {"procedure": "saffron", "values": PV}, ["alpha", "lam"]), ("fdr", {"procedure": "e_lond", "values": EV}, ["alpha"]),
          ("fdr", {"procedure": "online_e_bh", "values": EV}, ["alpha"]), ("fdr", {"procedure": "e_bh", "values": EV}, ["alpha"]), ("fdr", {"procedure": "e_bonferroni", "values": EV}, ["alpha"]),
          ("fdr", {"procedure": "e_bh", "values": PV, "input": "p"}, ["kappa"]), ("sprt", {"values": VALS, "mu1": 0.01, "sigma": 0.03}, ["alpha", "beta"])]


@pytest.mark.parametrize("route,base,key", [(r, b, k) for r, b, ks in ROUTES for k in ks])
def test_api_routes_refuse_invalid_levels_with_apierror_and_nothing_else(route, base, key):
    for bad in BADJ:
        body = {**base, key: bad}
        if key in ("level",) and bad == 0.5000001:
            continue
        if bad == 0.5000001 and key in ("lam", "kappa"):
            continue                                  # inside the documented range of lam / kappa
        if bad == 0.5000001 and key != "level":
            with pytest.raises(ApiError):           # alpha is capped at 0.5 by the API
                getattr(API, route)(body)
            continue
        with pytest.raises(ApiError):
            getattr(API, route)(body)


@pytest.mark.parametrize("side", SIDES, ids=lambda s: repr(s)[:16])
def test_api_series_side_and_fdr_enums_refused(side):
    with pytest.raises(ApiError):
        API.series({"values": VALS, "bound": 0.2, "side": side})
    with pytest.raises(ApiError):
        API.fdr({"procedure": side, "values": PV})
    with pytest.raises(ApiError):
        API.fdr({"procedure": "e_bh", "values": EV, "input": side})


# ----------------------------------------------------------------------------------------------------------- S06.0.19: documentation numbers
def _warning():
    return sq.dependence_diagnostic(np.full(30, 0.3))["warning"]


def test_warning_numbers_are_exactly_the_report_numbers_and_no_others():
    d = REP["online_fdr_dependence"]
    w = _warning()
    a, b = d["rho_0.9"]["procedures"]["saffron"]["fdr"], d["copied_nulls"]["procedures"]["saffron"]["fdr"]
    assert f"simulated FDR {a:.2f} at alpha {d['alpha']:g} under correlation 0.9 and {b:.2f} when" in w
    # every decimal figure in the sentence quoting the report is one of the report's; the remaining digits are the flag text computed from the data and the 'alpha' / 'correlation' parameters
    quoted = w[w.index("(SAFFRON simulated FDR"):]
    quoted = quoted[:quoted.index("online_fdr_dependence)") + 22]
    assert sorted(re.findall(r"\d+\.\d+", quoted)) == sorted([f"{a:.2f}", f"{b:.2f}", "0.9", f"{d['alpha']:g}"])


def test_warning_follows_a_changed_report_and_degrades_without_one(monkeypatch):
    orig = Path.read_text
    changed = json.loads(json.dumps(REP))
    changed["online_fdr_dependence"]["copied_nulls"]["procedures"]["saffron"]["fdr"] = 0.777
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: json.dumps(changed) if self.name == "sequential_simulations.json" else orig(self, *a, **k))
    assert "0.78 when" in _warning()
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(FileNotFoundError()) if self.name == "sequential_simulations.json" else orig(self, *a, **k))
    w = _warning()
    assert "see reports/sequential_simulations.json" in w and not re.search(r"FDR 0\.\d", w)


def test_no_simulation_figure_is_hand_typed_in_js_or_api():
    for rel in ("src/webapp/static/evidence_sequential.js", "src/webapp/sequential_api.py", "src/validation/evidence_engine.py"):
        t = (ROOT / rel).read_text()
        assert not re.search(r"FDR\s+0\.\d", t), rel
        assert not re.search(r"\b\d+(?:\.\d+)?\s?%\s+of\s+(?:runs|simulations)", t), rel


def test_doc_generated_block_equals_render_of_committed_report_and_report_values_match_doc():
    from src.validation import sequential_sim as sim
    t = (ROOT / "docs" / "sequential_evidence.md").read_text()
    a, b = t.index("<!-- SIM-GENERATED-START -->") + len("<!-- SIM-GENERATED-START -->"), t.index("<!-- SIM-GENERATED-END -->")
    assert t[a:b].strip() == sim.render_docs_section(REP).strip()


def test_hand_typed_doc_figures_outside_the_generated_block_equal_the_report():
    t = " ".join((ROOT / "docs" / "sequential_evidence.md").read_text().split())
    pk, av, vs, pw = REP["peeking_type1"], REP["assumption_violations"], REP["var_es_backtests"], REP["power_and_delay"]["rows"]
    must = [f"**{100 * pk['t_test_with_peeking']['rate']:.1f}%**", f"read once at the end it rejects {100 * pk['fixed_sample_t_test_read_once']['rate']:.1f}%",
            f"rejected {100 * pk['betting_e_process']['rate']:.1f}%", f"**{100 * av['ar1_positive']['rate']:.1f}%**", f"i.i.d. bounded {100 * av['iid_bounded']['rate']:.1f}%", f"**{100 * av['negative_skew_clipped']['rate']:.0f}%**",
            f"{100 * vs['correct']['var']['rate']:.1f}% (VaR), {100 * vs['correct']['es']['rate']:.1f}% (ES), {100 * vs['correct']['joint']['rate']:.1f}% (joint)",
            f"rejected {100 * vs['vol_understated_20pct']['var']['rate']:.1f}%, {100 * vs['vol_understated_20pct']['es']['rate']:.1f}% and {100 * vs['vol_understated_20pct']['joint']['rate']:.1f}%",
            f"median stopping time {pw[0]['median_stopping_time']:.0f}", f"{100 * pw[0]['power_fixed_t_test_at_n_max']:.0f}% power", f"median {pw[1]['median_stopping_time']:g}",
            f"FDR {REP['online_fdr_independent']['procedures']['lord_pp']['fdr']:.3f} (s.e.", f"power {REP['online_fdr_independent']['procedures']['lord_pp']['power']:.2f}",
            f"{REP['online_fdr_correlated']['procedures']['saffron']['fdr']:.3f} (s.e."]
    for m in must:
        assert m in t, m


def test_historical_unregenerated_figures_are_labelled():
    t = (ROOT / "docs" / "sequential_evidence.md").read_text()
    i = t.index("10.7%")
    assert "HISTORICAL" in t[max(0, i - 400):i] and "not reproducible" in t[max(0, i - 400):i]


@pytest.mark.xfail(strict=True, reason="DEFECT S06.0.19 (same class as the round-2 finding, smaller): METHOD_ASSUMPTIONS['confidence_sequence_betting']['null'], shown to users by /api/evidence/sequential/catalog and the Lab page, states "
                                       "'simulation: mean 0.3 then 0.7, true average missed in 97% of runs'. No committed report holds this figure and no committed script generates it (the design is unstated; an independent 100-run "
                                       "replication of 'Bernoulli(0.3) x150 then Bernoulli(0.7) x150, alpha 0.1' gave 99%, with 100x100 observations 87%). A hand-typed simulation figure in a user-visible string")
def test_every_percentage_in_user_visible_method_assumptions_is_in_the_report():
    pct = set()
    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            pct.add(f"{100 * o:.1f}")
            if abs(100 * o - round(100 * o)) < 1e-9:
                pct.add(f"{100 * o:.0f}")           # a whole-number percentage counts only when the report value is exactly that (97% must not match 97.3%)
    walk(REP)
    bad = []
    for k, v in sq.METHOD_ASSUMPTIONS.items():
        for field, s in v.items():
            if isinstance(s, str):
                for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s?%", s):
                    if m.group(1) not in pct | {"100"}:
                        bad.append((k, field, m.group(0)))
    assert not bad, bad


@pytest.mark.xfail(strict=True, reason="DEFECT S06.0.19 (documentation provenance, minor): docs/sequential_evidence.md section 7 quotes the permutation test's measured level ('3000 runs each ... i.i.d. normal 4.7-5.3%, Student-t(6) 4.9%, t(3) 5.2%, GARCH 4.5%') "
                                       "with no committed script or report that produces it (the test file points back at the doc: circular), and unlike the SAFFRON 10.7%/18.3% it is not labelled historical")
def test_permutation_level_figures_are_labelled_or_reproducible():
    t = (ROOT / "docs" / "sequential_evidence.md").read_text()
    i = t.index("4.7–5.3%")
    assert re.search(r"HISTORICAL|not reproducible|not regenerated", t[max(0, i - 500):i + 300])


def test_catalog_and_page_state_assumptions_for_every_method():
    cat = SequentialApi(None, None).catalog({})
    methods = cat["data"]["methods"] if "data" in cat else cat["methods"]
    assert methods
    for k, m in (methods.items() if isinstance(methods, dict) else [(x.get("key"), x) for x in methods]):
        for field in ("guarantee", "null", "bounded", "dependence", "moments"):
            assert str(m.get(field, "")).strip(), (k, field)


@pytest.mark.parametrize("n,expect_flag", [(60, True)])
def test_dependence_screen_flags_duplicates_and_returns_warning_for_lord_saffron_api(n, expect_flag):
    out = API.fdr({"procedure": "saffron", "values": [0.3] * n})
    assert out["warnings"] and "SAFFRON simulated FDR" in out["warnings"][0]
    out2 = API.fdr({"procedure": "e_lond", "values": EV})
    assert not out2["warnings"] or "SAFFRON" not in " ".join(out2["warnings"])


def test_simulation_script_is_deterministic_and_docs_unchanged(tmp_path):
    """Re-run the full study with the committed seed and compare with the committed JSON (all fields but elapsed_seconds)."""
    from src.validation import sequential_sim as sim
    out = json.loads(json.dumps(sim.run_all(seed=2026, scale=1.0), default=lambda o: o.item() if hasattr(o, "item") else list(o)))
    ref = {k: v for k, v in REP.items() if k != "elapsed_seconds"}
    out.pop("elapsed_seconds", None)
    assert out == ref
