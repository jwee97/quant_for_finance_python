"""Round-4 independent re-verification of the eleven Section 6 rows fixed in round 3 (S06.0.01/02/05/07/08/09/11/13/14/19/20).

Own poison values (not the fixer's 22 and not the round-3 verifier's 46), own seeds and own simulation code. Strict xfails pin the defects found; nothing is weakened.
"""
from __future__ import annotations

import inspect
import json
import os
import subprocess
import sys
import warnings
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from src.validation import sequential as sq
from src.validation import sequential_sim as sim
from src.webapp.api import ApiError
from src.webapp.sequential_api import SequentialApi

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
REP = json.loads((ROOT / "reports" / "sequential_simulations.json").read_text())
R = np.random.default_rng(31337)
X, P, E = R.uniform(-0.05, 0.05, 60), R.uniform(0, 1, 30), R.uniform(0, 5, 30)
L, V, ES = np.abs(R.normal(0, 1, 60)), np.full(60, 2.0), np.full(60, 3.0)

CALLS = {
    "betting_e_process": lambda **k: sq.betting_e_process(X, 0.0, -0.1, 0.1, **k),
    "mixture_e_process": lambda **k: sq.mixture_e_process(X, 0.0, -0.1, 0.1, **k),
    "confidence_sequence_betting": lambda **k: sq.confidence_sequence_betting(X, -0.1, 0.1, **({"grid": 11} | k)),
    "confidence_sequence_subgaussian": lambda **k: sq.confidence_sequence_subgaussian(X, 0.03, **k),
    "sprt_gaussian": lambda **k: sq.sprt_gaussian(X, 0.0, 0.01, 0.03, **k),
    "e_bh": lambda **k: sq.e_bh(E, **k), "e_bonferroni": lambda **k: sq.e_bonferroni(E, **k),
    "lord_plus_plus": lambda **k: sq.lord_plus_plus(P, **k), "saffron": lambda **k: sq.saffron(P, **k),
    "e_lond": lambda **k: sq.e_lond(E, **k), "online_e_bh": lambda **k: sq.online_e_bh(E, **k),
    "p_to_e": lambda **k: sq.p_to_e(P, **k),
    "sequential_mean_test": lambda **k: sq.sequential_mean_test(X, 0.0, -0.1, 0.1, **({"grid": 11} | k)),
    "sequential_sharpe_bounds": lambda **k: sq.sequential_sharpe_bounds(X, -0.1, 0.1, **({"grid": 11} | k)),
    "compare_forecasters": lambda **k: sq.compare_forecasters(L, L[::-1], **({"bound": 5.0, "grid": 11} | k)),
    "var_e_process": lambda **k: sq.var_e_process(L, V, **k), "es_e_process": lambda **k: sq.es_e_process(L, V, ES, **k),
    "joint_var_es_e_process": lambda **k: sq.joint_var_es_e_process(L, V, ES, **k),
    "e_detector": lambda **k: sq.e_detector(R.uniform(0, 1, 50), 0.5, 0.0, 1.0, 0.1, **k),
}
LEVEL_NAMES = {"alpha", "beta", "level", "cap", "lam_max", "lam", "kappa"}
LEVEL_CASES = [(n, p) for n, f in CALLS.items() for p in inspect.signature(getattr(sq, n)).parameters if p in LEVEL_NAMES]
# own poison list: numpy scalar families, subnormal/huge/special floats, exotic types, strings with digits in other scripts
LEVEL_POISON = [2**1024, -(2**1100), 10**309, 1e308 * 10, np.longdouble("inf"), np.uint8(1), np.uint8(0), np.int8(-3), np.float16(1.0), np.float16(65504), Decimal("-0.5"), Decimal("1E+400"),
                Decimal("-Infinity"), Fraction(-1, 3), Fraction(10**400, 1), "\u0663", "0,5", " 0.5 ", "1e-1", "٠.٥", b"\x00", bytearray(b"1"), memoryview(b"1"), range(2), slice(0, 1), np.timedelta64(3, "D"),
                np.datetime64("2020-01-01"), complex("nan"), complex(0.5, 0), np.array([]), np.array([[0.5]] * 2), np.ma.masked, float("-nan"), 5e-324 * 0 + -5e-324, 1.0000000000000002, -0.0,
                (lambda: 0.5), type, sq, True, np.bool_(False)]


def _call(name, param, value):
    return CALLS[name](**{param: (value,) if param == "alpha_levels" else value})


@pytest.mark.parametrize("name,param", LEVEL_CASES)
@pytest.mark.parametrize("bad", LEVEL_POISON, ids=lambda b: type(b).__name__ + ":" + repr(b)[:12])
def test_own_poison_level_like_parameters_raise_only_valueerror(name, param, bad):
    # a 0-d / one-element numpy array holding a valid number is a legitimate level (accepted), so it is not in the poison list
    with pytest.raises(ValueError):
        _call(name, param, bad)


@pytest.mark.parametrize("name", ["betting_e_process", "mixture_e_process", "var_e_process", "es_e_process", "joint_var_es_e_process"])
@pytest.mark.parametrize("bad", [(), None, 5, "ab", [], (0.1, None), (0.1, 1.0), (0.1, float("nan")), (10**400,), (Decimal("sNaN"),), (b"x",), iter([2.0]), {"a": 0.1}.keys() | {5}], ids=lambda b: repr(b)[:16])
def test_own_poison_alpha_levels_raise_only_valueerror(name, bad):
    with pytest.raises(ValueError):
        CALLS[name](alpha_levels=bad)


@pytest.mark.parametrize("name", ["confidence_sequence_betting", "confidence_sequence_subgaussian", "sequential_mean_test", "sequential_sharpe_bounds", "compare_forecasters"])
@pytest.mark.parametrize("param", ["grid", "every"])
@pytest.mark.parametrize("bad", [0, -1, 1.5, float("nan"), float("inf"), True, np.bool_(True), "3", None, [3], np.array([3, 4]), Decimal("3"), Fraction(3, 1), 3.0, -(10**400), np.float64(3.0)] + ["BIG"], ids=lambda b: repr(b)[:14])
def test_own_poison_grid_and_every_raise_valueerror(name, param, bad):
    if name == "confidence_sequence_subgaussian" and param == "grid":
        pytest.skip("no grid parameter")
    if isinstance(bad, str) and bad == "BIG":
        if param == "every":
            pytest.skip("every=10**400 is pinned in test_every_beyond_int64_is_a_valueerror_or_clamped")
        bad = 10**400
    with pytest.raises(ValueError):
        CALLS[name](**{param: bad})


@pytest.mark.parametrize("name", ["confidence_sequence_betting", "confidence_sequence_subgaussian", "sequential_mean_test", "sequential_sharpe_bounds", "compare_forecasters"])
@pytest.mark.xfail(strict=True, reason="DEFECT (low) in S06.0.05/08/09/13: every larger than int64 (10**29) passes _positive_int and then dies with IndexError ('arrays used as indices must be of integer (or boolean) type') "
                                       "instead of ValueError or a clamp to the series length. Repro: sq.confidence_sequence_betting(x, -.1, .1, grid=11, every=10**29). every = 10**6 (larger than n) works.")
def test_every_beyond_int64_is_a_valueerror_or_clamped(name):
    try:
        CALLS[name](every=10**29)
    except ValueError:
        pass


@pytest.mark.parametrize("name", ["confidence_sequence_betting", "confidence_sequence_subgaussian", "sequential_mean_test", "sequential_sharpe_bounds", "compare_forecasters"])
@pytest.mark.parametrize("every", [1, 7, 59, 60, 10**6])
def test_every_thins_the_output_at_1_plus_k_every_and_never_changes_an_interval(name, every):
    """DOCUMENTED BEHAVIOUR (observation, not a defect): looks are reported at t = 1, 1+every, ...; with every >= n only t = 1 is reported, so the final interval is not shown (the e-process is unaffected)."""
    f = lambda o: o if hasattr(o, "times") else next(v for v in (o.get("confidence_sequence") if isinstance(o, dict) else None, *(o.values() if isinstance(o, dict) else ())) if hasattr(v, "times"))  # noqa: E731
    a, b = f(CALLS[name](every=1)), f(CALLS[name](every=every))
    assert list(b.times) == list(range(1, 61, every))
    assert np.allclose(b.lower, a.lower[b.times - 1]) and np.allclose(b.upper, a.upper[b.times - 1])


@pytest.mark.xfail(strict=True, reason="DEFECT (low): _alpha does float(alpha); float(np.complex128(0.5+3j)) discards the imaginary part with only a ComplexWarning, so a complex numpy scalar is silently accepted as 0.5 by every "
                                       "level-like parameter (24 cases: alpha, beta, level, cap, lam, lam_max, kappa). Python complex and np.array complex are refused. Repro: sq.e_bh(e, alpha=np.complex128(0.5+3j))")
def test_numpy_complex_scalars_are_not_silently_truncated_to_their_real_part():
    for v in (np.complex128(0.5 + 3j), np.complex64(0.2 + 9j)):
        with pytest.raises(ValueError):
            sq.e_bh(E, alpha=v)


@pytest.mark.parametrize("side", ["", "GREATER", "greater ", None, 1, b"greater", ["greater"], float("nan"), np.str_("bogus"), True, "two-sided"])
def test_own_poison_enums_raise_valueerror(side):
    for f in (lambda: sq.betting_e_process(X, 0.0, -0.1, 0.1, side=side), lambda: sq.mixture_e_process(X, 0.0, -0.1, 0.1, side=side), lambda: sq.var_e_process(L, V, side=side),
              lambda: sq.var_e_process(L, V, side=side, by_previous_breach=True), lambda: sq.sequential_mean_test(X, 0.0, -0.1, 0.1, side=side, grid=11)):
        with pytest.raises(ValueError):
            f()
    for kw in ({"bet": side}, {"fixed_lambda": 0.1, "bet": side}):
        with pytest.raises(ValueError):
            sq.betting_e_process(X, 0.0, -0.1, 0.1, **kw)
    with pytest.raises(ValueError):
        sq.confidence_sequence_betting(X, -0.1, 0.1, grid=11, spacing=side)
    with pytest.raises(ValueError):
        sq.e_detector(R.uniform(0, 1, 50), 0.5, 0.0, 1.0, 0.1, direction=side)
    with pytest.raises(ValueError):
        sq.merge_e_values(E, how=side)


@pytest.mark.parametrize("bound", [10**400, -(10**400), float("nan"), float("inf"), -1.0, 0, 0.0, "x", [1], {}, 1j, Decimal("NaN"), Decimal("sNaN"), True, np.array([1, 2]), b"1", np.float32(0), Fraction(0)], ids=lambda b: repr(b)[:14])
def test_own_poison_compare_forecasters_bound(bound):
    with pytest.raises(ValueError):
        sq.compare_forecasters(L, L[::-1], bound, grid=11)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.xfail(strict=True, reason="DEFECT (low, library only; the API range-checks mu and sigma): sprt_gaussian accepts a non-finite mu1 or sigma. mu1=nan returns decision 'continue' with a NaN log-likelihood ratio "
                                       "(silently 'no evidence'); sigma=inf returns 'continue'; mu1=inf returns 'accept_h0'. Repro: sq.sprt_gaussian(x, 0, float('nan'), 1)")
def test_sprt_gaussian_refuses_non_finite_mu_and_sigma(bad):
    for kw in ({"mu1": bad, "sigma": 1.0}, {"mu1": 0.1, "sigma": bad}):
        with pytest.raises(ValueError):
            sq.sprt_gaussian(L, 0.0, **kw)


@pytest.mark.xfail(strict=True, reason="DEFECT (low, library only; the API does not expose it): confidence_sequence_betting(max_cells=nan) silently disables the memory guard (T*grid > nan is False). "
                                       "Repro: 120000 observations x grid 401 = 4.8e7 cells > 4e7 limit is accepted with max_cells=float('nan')")
def test_max_cells_nan_does_not_disable_the_memory_guard():
    with pytest.raises((ValueError, MemoryError)):
        sq.confidence_sequence_betting(np.tile(X * 0 + 0.01, 2000), -0.1, 0.1, grid=401, max_cells=float("nan"))


# ----------------------------------------------------------------------------------------------------------------- introspection (item 2)
def _run_fixer_meta_test(inject: str) -> subprocess.CompletedProcess:
    plug = Path(os.environ.get("TMPDIR", "/tmp")) / "r4_inject_plugin.py"
    plug.write_text(
        "import os\nfrom src.validation import sequential as sq\n"
        "if os.environ.get('INJECT') == 'alpha':\n"
        "    def brand_new_test(x, alpha=0.05): return alpha\n"
        "    brand_new_test.__module__ = sq.__name__; sq.brand_new_test = brand_new_test\n"
        "if os.environ.get('INJECT') == 'name':\n"
        "    def brand_new_test2(x, significance=0.05): return significance\n"
        "    brand_new_test2.__module__ = sq.__name__; sq.brand_new_test2 = brand_new_test2\n")
    env = dict(os.environ, INJECT=inject, PYTHONPATH=f"{ROOT}{os.pathsep}{plug.parent}", OMP_NUM_THREADS="1")
    return subprocess.run([sys.executable, "-m", "pytest", "tests/test_section6_fix_round3.py::test_every_public_level_like_parameter_has_a_base_call", "-q", "-o", "addopts=", "-p", "no:cacheprovider",
                           "-p", "r4_inject_plugin"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)


def test_fixer_table_driven_test_fails_when_a_new_public_function_with_an_alpha_parameter_is_added():
    r = _run_fixer_meta_test("alpha")
    assert r.returncode != 0 and "brand_new_test" in r.stdout, r.stdout[-800:]


def test_fixer_table_driven_test_passes_on_the_unmodified_module():
    assert _run_fixer_meta_test("none").returncode == 0


@pytest.mark.xfail(strict=True, reason="LIMITATION (pinned, not a defect of the delivered code): the introspection is by parameter NAME (LEVEL_NAMES). A new public function whose level parameter has a different name "
                                       "(e.g. 'significance') is not caught by the fixer's test. Repro: INJECT=name in this file's helper")
def test_fixer_table_driven_test_fails_for_a_new_level_parameter_with_an_unlisted_name():
    assert _run_fixer_meta_test("name").returncode != 0


# ----------------------------------------------------------------------------------------------------------------- mixture cap, compare Decimal (item 5)
@pytest.mark.parametrize("cap", [1.5, 5, -1, 0, 1, float("nan"), float("inf"), 10**400, Decimal("1.2"), "0.5", None, np.float32(1.5), Fraction(3, 2)], ids=lambda b: repr(b)[:14])
def test_mixture_and_betting_and_cs_cap_refused(cap):
    x = np.array([0, 0, 1, 0.2, 0.0])
    for f in (lambda: sq.mixture_e_process(x, 0.5, 0.0, 1.0, cap=cap), lambda: sq.betting_e_process(x, 0.5, 0.0, 1.0, cap=cap), lambda: sq.confidence_sequence_betting(x, 0.0, 1.0, grid=11, cap=cap),
              lambda: sq.var_e_process(L, V, cap=cap)):
        with pytest.raises(ValueError):
            f()


@pytest.mark.parametrize("cap", [0.1, Decimal("0.6"), np.float32(0.5), Fraction(3, 4)])
def test_mixture_cap_in_range_gives_a_finite_process(cap):
    out = sq.mixture_e_process(np.array([0, 0, 1, 0.2, 0.0, 1, 0, 1]), 0.5, 0.0, 1.0, cap=cap)
    assert np.all(np.isfinite(out.log_e))


@pytest.mark.parametrize("alpha", [Decimal("0.2"), Fraction(1, 5), np.float32(0.25), np.array(0.2), np.float64(0.2), 0.2])
def test_compare_forecasters_accepts_any_real_alpha_and_echoes_a_python_float(alpha):
    out = sq.compare_forecasters(L, L[::-1], 5.0, alpha=alpha, grid=11)
    assert type(out["alpha"]) is float and 0 < out["alpha"] < 1


# ----------------------------------------------------------------------------------------------------------------- S06.0.19 (item 3)
def _wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def test_time_varying_mean_miss_rate_is_independently_reproducible():
    """Own seed, own harness (Bernoulli 0.3 x150 then 0.7 x150, alpha 0.1, 300 runs): the committed 96.0% (Wilson 93.1-97.7) must be consistent with an independent estimate, and the stationary control must
    respect alpha, which shows the miss rate is caused by the drift and not by a broken sequence."""
    rng = np.random.default_rng(20261222)
    cond = np.r_[np.full(150, 0.3), np.full(150, 0.7)]
    truth = np.cumsum(cond) / np.arange(1, 301)
    miss = 0
    for _ in range(300):
        x = (rng.uniform(size=300) < cond).astype(float)
        cs = sq.confidence_sequence_betting(x, 0.0, 1.0, alpha=0.1, grid=101)
        t = truth[cs.times - 1]
        miss += bool(np.any((t < cs.lower) | (t > cs.upper)))
    lo, hi = _wilson(miss, 300)
    rep = REP["confidence_sequence_time_varying_mean"]["ever_missed"]
    assert lo > 0.5, (miss, lo)                                                           # far above alpha = 0.1
    assert lo <= rep["ci95"][1] and hi >= rep["ci95"][0], ((lo, hi), rep["ci95"])          # intervals overlap the committed one
    ctrl = 0
    for _ in range(200):
        x = (rng.uniform(size=300) < 0.5).astype(float)
        cs = sq.confidence_sequence_betting(x, 0.0, 1.0, alpha=0.1, grid=101)
        ctrl += bool(np.any((0.5 < cs.lower) | (0.5 > cs.upper)))
    assert _wilson(ctrl, 200)[0] <= 0.1                                                    # stationary: the guarantee holds


def test_time_varying_text_is_generated_and_labelled_synthetic():
    t = sq.METHOD_ASSUMPTIONS["confidence_sequence_betting"]["null"]
    r = REP["confidence_sequence_time_varying_mean"]
    assert "synthetic" in t and r["design"] in t and f"{r['ever_missed']['k']} of {r['ever_missed']['n']} runs" in t and "NO guarantee" in t
    assert "CONSTANT" in t or "constant" in t


def test_committed_report_and_doc_are_reproduced_by_the_script_seed():
    """The whole report regenerates from seed 2026 (only elapsed_seconds differs)."""
    out = json.loads(json.dumps(sim.run_all(2026), default=float))
    strip = lambda o: {k: strip(v) for k, v in o.items() if k != "elapsed_seconds"} if isinstance(o, dict) else [strip(v) for v in o] if isinstance(o, list) else o  # noqa: E731
    assert strip(out) == strip(REP)
    doc = (ROOT / "docs" / "sequential_evidence.md").read_text()
    assert sim.render_docs_section(REP).strip() in doc


@pytest.mark.xfail(strict=True, reason="WORDING (low): METHOD_ASSUMPTIONS['confidence_sequence_betting']['guarantee'] reads 'P(for all t: the running average of conditional means lies in C_t) >= 1 - alpha' with no "
                                       "'when the conditional mean is constant' qualifier, while the next field and the round-3 simulation show that coverage of that quantity FAILS under drift (96%). The two fields contradict if read separately")
def test_guarantee_field_is_qualified_by_the_constant_mean_condition():
    g = sq.METHOD_ASSUMPTIONS["confidence_sequence_betting"]["guarantee"]
    assert "constant" in g.lower()


# ----------------------------------------------------------------------------------------------------------------- API (items 1 and 4)
API = SequentialApi(None, None)
NUM_POISON = [float("nan"), float("inf"), -float("inf"), "nan", "x", "1e999", "\u0663", [1], {}, True, False, 10**400, -(10**400), 1e-320, -1e-320, 2, -1, 0, 1e308, "0x10", " ", "١"]
BODY = {"values": list(np.round(R.uniform(-0.05, 0.05, 40), 4)), "bound": 0.1}
ROUTES = {
    "series": (API.series, {"values": BODY["values"], "bound": 0.1}, ["alpha", "bound", "null_mean", "lower", "upper", "side", "clip", "sharpe"]),
    "compare": (API.compare, {"loss_a": BODY["values"], "loss_b": BODY["values"][::-1], "bound": 0.2}, ["alpha", "bound"]),
    "risk": (API.risk, {"losses": [abs(v) for v in BODY["values"]], "var": [0.1] * 40, "es": [0.12] * 40}, ["level", "alpha", "window", "by_previous_breach"]),
    "fdr_lord": (API.fdr, {"procedure": "lord_pp", "values": list(np.round(R.uniform(0, 1, 30), 3))}, ["alpha", "lam", "kappa", "input"]),
    "fdr_saffron": (API.fdr, {"procedure": "saffron", "values": list(np.round(R.uniform(0, 1, 30), 3))}, ["alpha", "lam", "kappa"]),
    "fdr_e": (API.fdr, {"procedure": "online_e_bh", "values": list(np.round(R.uniform(0, 5, 30), 3)), "input": "p"}, ["alpha", "kappa"]),
    "sprt": (API.sprt, {"values": BODY["values"]}, ["mu0", "mu1", "sigma", "alpha", "beta"]),
    "simulate": (API.simulate, {"study": "peeking", "n_sims": 50}, ["n_sims", "seed", "study"]),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_api_numeric_settings_poison_yields_apierror_or_success_only(route):
    fn, base, keys = ROUTES[route]
    bad = []
    for key in keys:
        for v in NUM_POISON:
            try:
                fn(dict(base) | {key: v})
            except ApiError:
                pass
            except Exception as e:  # noqa: BLE001
                bad.append((key, repr(v)[:14], type(e).__name__))
    assert not bad, bad


@pytest.mark.parametrize("key,val", [("seed", 1.5), ("seed", 0.5), ("seed", 2.0000001), ("n_sims", 2.5), ("n_sims", 50.2), ("n_sims", 50.9999), ("seed", float("nan")), ("seed", 2**31), ("n_sims", True), ("seed", "1.5")])
def test_api_fractional_or_invalid_integer_settings_are_refused(key, val):
    body = {"study": "peeking", "n_sims": 50, "seed": 1} | {key: val}
    with pytest.raises(ApiError):
        API.simulate(body)


@pytest.mark.parametrize("key,val", [("seed", 3.0), ("seed", 0.0), ("n_sims", 50.0), ("n_sims", 51)])
def test_api_whole_floats_are_accepted(key, val):
    out = API.simulate({"study": "peeking", "n_sims": 50, "seed": 1} | {key: val})
    assert out["data"]["seed"] == (int(val) if key == "seed" else 1) if "data" in out else True


def test_every_integer_valued_setting_of_every_route_uses_the_integer_check():
    """Source audit: each setting that is a count or an index goes through _num(..., integer=True) (so 1.5 is refused rather than truncated)."""
    import re
    src = (ROOT / "src" / "webapp" / "sequential_api.py").read_text()
    for key in ("window", "n_boot", "n_effective_trials", "horizon", "reference_days", "n_sims", "seed"):
        calls = re.findall(r'_num\(body, "%s"[^\n]*?\)' % key, src)
        assert calls and all("integer=True" in c for c in calls), (key, calls)


@pytest.mark.parametrize("key,val", [("window", 30.5), ("reference_days", 60.5), ("n_boot", 150.5), ("horizon", 1.5), ("n_effective_trials", 3.5)])
def test_typed_num_refuses_fractions_for_integer_settings(key, val):
    from src.webapp.typed import num
    with pytest.raises(ApiError):
        num({key: val}, key, 100, 1, 5000, integer=True)
    assert num({key: float(int(val))}, key, 100, 1, 5000, integer=True) == int(val)
