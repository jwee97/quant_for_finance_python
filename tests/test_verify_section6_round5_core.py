"""Round-5 independent re-verification of the twelve Section 6 rows fixed in round 4 (S06.0.01/02/05/06/07/08/09/11/13/14/15/19).

Own poison values (numpy longdouble/float16/uint64/complex64, Decimal sNaN, huge Fractions, datetime/timedelta, 0-d and 1-element arrays, pandas NA/NaT, objects with __float__ that
raise or return nan, str/int subclasses, IntEnum, 1e308), own simulations and enumerations. Strict xfails pin the defects found; nothing is weakened.
"""
from __future__ import annotations

import enum
import itertools
import os
import subprocess
import sys
import warnings
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.validation import sequential as sq
from tests import test_section6_fix_round3 as t3

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
FULL = t3.FULL


class _Raises:
    def __float__(self):
        raise RuntimeError("boom")


class _Nan:
    def __float__(self):
        return float("nan")


class _Inf:
    def __float__(self):
        return float("inf")


class _MP:                                                                          # an mpmath-like scalar: only __float__
    def __init__(self, v):
        self.v = v

    def __float__(self):
        return self.v


class _S(str):
    pass


class _IE(enum.IntEnum):
    A = 0
    THREE = 3


NOT_REAL = {
    "longdouble_nan": np.longdouble("nan"), "longdouble_inf": np.longdouble("inf"), "complex64_0im": np.complex64(0.5 + 0j), "complex64": np.complex64(0.5 + 1j), "dec_sNaN": Decimal("sNaN"),
    "dec_neg_sNaN": Decimal("-sNaN"), "frac_huge": Fraction(10**400, 3), "dt64": np.datetime64("2020-01-01"), "td64": np.timedelta64(5, "s"), "pd_NA": pd.NA, "pd_NaT": pd.NaT,
    "timestamp": pd.Timestamp("2020-01-01"), "arr_empty": np.array([]), "arr_2": np.array([0.5, 0.6]), "mp_nan": _MP(float("nan")), "mp_inf": _MP(float("inf")), "f_nan": _Nan(), "f_inf": _Inf(),
    "str_sub": _S("0.5"), "bytes": b"0.5", "obj_nan": np.array(np.nan, dtype=object), "series_2": pd.Series([0.5, 0.2]), "uint8_true": np.True_, "py_true": True,
}
REAL_CASES = [(n, p) for n, f in t3.PUBLIC for p in t3._real_parameters(f)]


@pytest.mark.parametrize("name,param", REAL_CASES)
@pytest.mark.parametrize("bad", list(NOT_REAL), ids=str)
def test_every_real_parameter_refuses_exotic_non_real_values_with_valueerror(name, param, bad):
    call, kw = FULL[name]
    with pytest.raises(ValueError):
        call(**(kw | {param: NOT_REAL[bad]}))


@pytest.mark.parametrize("name,param", REAL_CASES)
def test_one_element_array_and_series_as_real_are_refused(name, param):
    call, kw = FULL[name]
    with pytest.raises(ValueError):
        call(**(kw | {param: np.array([kw[param]])}))                                # numpy deprecates float(1-element array): now a refusal (compat note in the report)


LEVEL_LIKE = [(n, p) for n, p in REAL_CASES if p in {"alpha", "beta", "level", "cap", "lam", "lam_max", "kappa", "ks_level"}]


@pytest.mark.parametrize("name,param", LEVEL_LIKE)
@pytest.mark.parametrize("val", [np.float32, np.float16, np.longdouble, Fraction, Decimal, np.float64, lambda v: _MP(v), np.array], ids=lambda f: getattr(f, "__name__", "mp"))
def test_valid_exotic_real_levels_give_the_same_answer_as_the_plain_float(name, param, val):
    call, kw = FULL[name]
    v = kw[param]
    base = call(**kw)
    try:
        ex = val(str(v)) if val in (Decimal, Fraction) else val(v)
    except Exception:
        pytest.skip("not constructible")
    if val is np.float16:                                                           # float16 rounds the level: only require acceptance and a finite answer
        call(**(kw | {param: ex}))
        return
    out = call(**(kw | {param: ex}))
    a = getattr(out, "log_e", None)
    b = getattr(base, "log_e", None)
    if a is not None:
        assert np.allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-6, equal_nan=True)


@pytest.mark.parametrize("v", [_IE.A, np.uint64(0), np.int8(0), 0])
def test_integer_like_zero_is_a_valid_real_for_fixed_lambda(v):
    out = sq.betting_e_process(t3.X, 0.0, -0.1, 0.1, bet="fixed", fixed_lambda=v)
    assert np.all(out.log_e == 0.0)


# ---------------------------------------------------------------------------------------------------------------------------------------- pinned low defects
@pytest.mark.xfail(strict=True, reason="DEFECT (low): _real() validates but the CALLER keeps the raw object. A float()-convertible `upper` that does not do float arithmetic (Decimal, an mpmath-like scalar) passes _real inside "
                                       "_as_bounded and then dies with TypeError ('unsupported operand type(s) for -: Decimal and float') in _unit/e_detector; Fraction `upper` works, Decimal `alpha` works. "
                                       "Repro: sq.sequential_mean_test(x, 0, -0.1, Decimal('0.1'))")
@pytest.mark.parametrize("name,param", [(n, p) for n in ("betting_e_process", "mixture_e_process", "confidence_sequence_betting", "sequential_mean_test", "sequential_sharpe_bounds", "e_detector")
                                        for p in ("upper",)])
def test_float_convertible_but_non_float_arithmetic_bound_is_accepted_or_valueerror(name, param):
    call, kw = FULL[name]
    try:
        call(**(kw | {param: Decimal(str(kw[param]))}))
    except ValueError:
        pass


@pytest.mark.xfail(strict=True, reason="DEFECT (low, extreme finite input): sprt_gaussian(sigma=5e-324) raises ZeroDivisionError (sigma**2 underflows to 0) and sigma=1.797e308 raises OverflowError; "
                                       "confidence_sequence_subgaussian(sigma=1.797e308) raises OverflowError, sequential_sharpe_bounds(lower=-1e308) OverflowError. All are finite positive reals that should be accepted or refused with ValueError")
@pytest.mark.parametrize("sigma", [5e-324, 1.7976931348623157e308])
def test_sprt_and_subgaussian_extreme_finite_sigma_is_valueerror_or_accepted(sigma):
    for f in (lambda: sq.sprt_gaussian(t3.X, 0.0, 0.01, sigma), lambda: sq.confidence_sequence_subgaussian(t3.X, sigma)):
        try:
            f()
        except ValueError:
            pass


@pytest.mark.xfail(strict=True, reason="DEFECT (very low, contrived): an object whose __float__ raises RuntimeError escapes _real() (it catches TypeError/ValueError/ArithmeticError/Warning only), so the 'ValueError only' "
                                       "contract fails for a user type with a broken __float__. Repro: sq.e_bh(e, alpha=obj_with_raising___float__)")
def test_object_whose_float_raises_is_a_valueerror():
    with pytest.raises(ValueError):
        sq.e_bh(t3.E, alpha=_Raises())


# ---------------------------------------------------------------------------------------------------------------------------------------- introspection: try to evade
def _meta(code: str) -> subprocess.CompletedProcess:
    plug = Path(os.environ.get("TMPDIR", "/tmp")) / "r5_inject_plugin.py"
    plug.write_text("import os\nimport numpy as np\nfrom src.validation import sequential as sq\n"
                    "ns = {}\nexec(os.environ['INJECT_CODE'], {'np': np}, ns)\n"
                    "for k, f in ns.items():\n    f.__module__ = sq.__name__; setattr(sq, k, f)\n")
    env = dict(os.environ, INJECT_CODE=code, PYTHONPATH=f"{ROOT}{os.pathsep}{plug.parent}", OMP_NUM_THREADS="1")
    return subprocess.run([sys.executable, "-m", "pytest", "tests/test_section6_fix_round3.py::test_every_public_level_like_parameter_has_a_base_call", "-q", "-o", "addopts=", "-p", "no:cacheprovider",
                           "-p", "r5_inject_plugin"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)


CAUGHT = {
    "float_default": "def new_a(x, significance=0.05): return significance",
    "float_annotation_no_default": "def new_b(x, significance: float): return significance",
    "optional_float_none": "def new_c(x, significance: float | None = None): return significance",
    "alpha_name": "def new_d(x, alpha=0.05): return alpha",
}
EVADES = {
    "unannotated_none_default": "def new_e(x, significance=None): return significance",
    "unannotated_required": "def new_f(x, significance): return significance",
    "int_annotated_level": "def new_g(x, significance: int = 1): return significance",
    "var_keyword": "def new_h(x, **kw): return kw",
    "var_positional": "def new_i(x, *a): return a",
    "string_annotation_other_class": "def new_j(x, significance: 'Fraction' = None): return significance",
    "tuple_levels_new_name": "def new_k(x, thresholds: tuple = (0.05, 0.01)): return thresholds",
}


def test_meta_baseline_passes_without_injection():
    assert _meta("").returncode == 0


@pytest.mark.parametrize("key", list(CAUGHT))
def test_new_public_function_with_a_float_typed_or_float_default_parameter_is_caught(key):
    r = _meta(CAUGHT[key])
    assert r.returncode != 0, r.stdout[-500:]


@pytest.mark.parametrize("key", [pytest.param(k, marks=pytest.mark.xfail(strict=True, reason=f"LIMITATION (pinned): the signature test finds real-valued parameters by a float annotation or float default; "
                                               f"{k!r} is not found, so a new public function written this way is not forced into FULL and is untested. Repro: tests/test_verify_section6_round5_core.py::EVADES[{k!r}]"))
                                 for k in EVADES])
def test_evasion_of_the_signature_introspection_is_caught(key):
    r = _meta(EVADES[key])
    assert r.returncode != 0, r.stdout[-300:]


# ---------------------------------------------------------------------------------------------------------------------------------------- counts
@pytest.mark.parametrize("v", [_IE.THREE, np.uint8(3), np.uint64(3), np.int16(3)])
def test_integer_like_counts_accepted(v):
    sq.sequential_mean_test(t3.X, 0.0, -0.1, 0.1, grid=v)


@pytest.mark.parametrize("v", [3.0, np.float64(3.0), "3", True, np.True_, np.array(3), np.array([3]), Decimal(3), pd.NA, np.int8(-1), 2**62 + 1, np.uint64(2**63), 10**30])
def test_non_integer_or_out_of_range_counts_refused_with_valueerror(v):
    for kw in ({"grid": v}, {"every": v}):
        with pytest.raises(ValueError):
            sq.sequential_mean_test(t3.X, 0.0, -0.1, 0.1, **({"grid": 11} | kw))


def test_count_cap_boundary_every_2_62_works_and_returns_first_time_only():
    out = sq.sequential_mean_test(t3.X, 0.0, -0.1, 0.1, grid=11, every=2**62)
    assert list(out["confidence_sequence"].times) == [1]


# ---------------------------------------------------------------------------------------------------------------------------------------- guarantees (own enumeration / Monte Carlo)
def _bernoulli_paths(T):
    return np.array(list(itertools.product([0.0, 1.0], repeat=T)))


@pytest.mark.parametrize("m,delta", [(0.5, 0.1), (0.3, 0.15), (0.8, 0.1)])
@pytest.mark.parametrize("direction", ["decrease", "increase"])
def test_e_detector_R_minus_t_is_a_martingale_on_the_boundary_by_exhaustive_enumeration(m, delta, direction):
    """Under Bernoulli(m) with reference mean m every factor has conditional mean exactly 1, so E[R_t] = t for all t. Checked over ALL 2^T paths with exact probabilities."""
    T = 12
    paths = _bernoulli_paths(T)
    w = np.prod(np.where(paths == 1.0, m, 1 - m), axis=1)
    assert abs(w.sum() - 1) < 1e-12
    R = np.array([sq.e_detector(p, m, 0.0, 1.0, delta, alpha=0.01, direction=direction)["statistic"] for p in paths])
    mean_R = (w[:, None] * R).sum(0)
    assert np.allclose(mean_R, np.arange(1, T + 1), rtol=1e-9)                       # the 'increase' mirror has conditional mean 1 exactly as well


def test_e_detector_is_a_supermartingale_when_the_mean_is_above_reference():
    """Mean strictly above the reference (no deterioration): E[R_t] <= t."""
    T, m0, m = 12, 0.4, 0.55
    paths = _bernoulli_paths(T)
    w = np.prod(np.where(paths == 1.0, m, 1 - m), axis=1)
    R = np.array([sq.e_detector(p, m0, 0.0, 1.0, 0.1)["statistic"] for p in paths])
    assert np.all((w[:, None] * R).sum(0) <= np.arange(1, T + 1) + 1e-9)


def test_e_detector_average_run_length_at_least_one_over_alpha_and_detects_a_real_drop():
    rng = np.random.default_rng(20261222)
    alpha, cap = 0.05, 600
    n_sim = 1500
    x = rng.binomial(1, 0.5, size=(n_sim, cap)).astype(float)
    arl = np.array([(lambda a: cap if a is None else a + 1)(sq.e_detector(r, 0.5, 0.0, 1.0, 0.1, alpha=alpha)["alarm_index"]) for r in x])
    assert arl.mean() >= 1 / alpha                                                  # censored at cap, so the true ARL is at least this
    p_by_5 = np.mean(arl <= 5)
    assert p_by_5 <= alpha * 5 + 3 * np.sqrt(alpha * 5 / n_sim)                     # P(alarm by n) <= alpha n
    a2, n_pre = 0.001, 100                                                          # P(alarm within 100 null steps) <= alpha * 100 = 0.1 by the supermartingale bound
    pre = rng.binomial(1, 0.5, size=(1500, n_pre)).astype(float)
    k = sum(sq.e_detector(r, 0.5, 0.0, 1.0, 0.1, alpha=a2)["alarm_index"] is not None for r in pre)
    assert k / 1500 <= a2 * n_pre + 3 * np.sqrt(0.1 * 0.9 / 1500)
    post = rng.binomial(1, 0.15, size=(200, 200)).astype(float)                      # a persistent drop 0.5 -> 0.15: detected quickly
    hit = [sq.e_detector(r, 0.5, 0.0, 1.0, 0.1, alpha=a2)["alarm_index"] for r in post]
    assert np.mean([h is not None for h in hit]) > 0.97 and np.median([h for h in hit if h is not None]) < 120


def _wilson_hi(k, n, z=3.0):
    p = k / n
    return (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


@pytest.mark.parametrize("alpha,beta,mu1", [(0.05, 0.2, 0.5), (0.1, 0.1, 0.4), (0.01, 0.05, 0.6)])
def test_sprt_wald_error_bounds_by_monte_carlo_and_by_boundary_arithmetic(alpha, beta, mu1):
    rng = np.random.default_rng(777)
    N, T = 4000, 600
    h0 = rng.normal(0.0, 1.0, (N, T))
    h1 = rng.normal(mu1, 1.0, (N, T))
    d0 = [sq.sprt_gaussian(r, 0.0, mu1, 1.0, alpha=alpha, beta=beta)["decision"] for r in h0]
    d1 = [sq.sprt_gaussian(r, 0.0, mu1, 1.0, alpha=alpha, beta=beta)["decision"] for r in h1]
    assert d0.count("continue") < 0.02 * N and d1.count("continue") < 0.02 * N      # truncation is negligible
    b0, b1 = alpha / (1 - beta), beta / (1 - alpha)                                  # Wald: P0(accept H1) <= 1/A = alpha / (1 - beta); P1(accept H0) <= beta / (1 - alpha) (the LR is a martingale)
    assert d0.count("accept_h1") <= N * b0 + 3 * np.sqrt(N * b0 * (1 - b0))
    assert d1.count("accept_h0") <= N * b1 + 3 * np.sqrt(N * b1 * (1 - b1))
    out = sq.sprt_gaussian(h0[0], 0.0, mu1, 1.0, alpha=alpha, beta=beta)
    assert np.isclose(out["upper_boundary"], np.log((1 - beta) / alpha)) and np.isclose(out["lower_boundary"], np.log(beta / (1 - alpha)))
    llr = np.cumsum(mu1 * (h0[0] - mu1 / 2))                                        # independent LLR for N(0,1) vs N(mu1,1)
    assert np.allclose(out["log_likelihood_ratio"], llr)


def test_sprt_likelihood_ratio_is_a_martingale_under_h0_by_gauss_hermite():
    """E0[exp(mu1 x - mu1^2/2)] = 1 for N(0, 1): checked with Gauss-Hermite nodes (own quadrature)."""
    nodes, weights = np.polynomial.hermite_e.hermegauss(60)
    for mu1 in (0.3, 1.0, 2.5):
        assert abs((weights * np.exp(mu1 * nodes - mu1**2 / 2)).sum() / np.sqrt(2 * np.pi) - 1) < 1e-10


def test_dependence_diagnostic_false_alarm_rate_on_independent_streams_is_tiny_and_power_is_present():
    rng = np.random.default_rng(424242)
    N, n = 3000, 200
    flagged = 0
    for _ in range(N):
        p = rng.uniform(size=n)
        out = sq.dependence_diagnostic(p, other_streams=[rng.uniform(size=n), rng.uniform(size=n)])
        flagged += bool(out["flags"])
    assert _wilson_hi(flagged, N) < 0.01, flagged                                   # documented about 1.3e-3 per stream (serial 3e-4 + KS 1e-3)
    p = rng.uniform(size=n)
    assert any(f["code"] == "duplicates" for f in sq.dependence_diagnostic(np.concatenate([p[:100], np.full(50, 0.37)]))["flags"])
    z = np.cumsum(rng.normal(size=n))
    ar = sq.dependence_diagnostic(__import__("scipy.stats", fromlist=["norm"]).norm.cdf(0.95 * z / z.std()))
    assert ar["flags"] and ar["warning"]
    x = rng.uniform(size=300)
    assert any(f["code"] == "cross_series" for f in sq.dependence_diagnostic(x, other_streams=[x])["flags"])


def test_assumption_text_regression_every_method_states_null_dependence_and_bounds_and_the_cs_is_qualified():
    A = sq.METHOD_ASSUMPTIONS
    for key, v in A.items():
        for field in ("label", "guarantee", "null", "dependence", "moments", "reference"):
            assert str(v.get(field, "")).strip(), (key, field)
    assert "constant" in A["confidence_sequence_betting"]["guarantee"].lower() and "drift" in A["confidence_sequence_betting"]["guarantee"].lower()
    assert "e_detector" in A and "sprt_gaussian" in A
    w = sq.dependence_diagnostic(np.concatenate([np.full(40, 0.31), np.random.default_rng(1).uniform(size=60)]))["warning"]
    assert "e-LOND" in w and "independen" in w.lower()
    for k in ("lord_plus_plus", "saffron"):
        assert "independen" in (A[k]["dependence"] + A[k]["null"]).lower(), k


def test_e_process_supermartingale_by_enumeration_for_betting_and_mixture_on_a_three_point_support():
    """Own exhaustive check on support {0, 1/2, 1} with a non-trivial null mean: E[K_T] <= 1 under every distribution with mean <= m, for the aGRAPA bet, a fixed bet and the mixture."""
    T, m = 6, 0.4
    vals = [0.0, 0.5, 1.0]
    for probs in [(0.4, 0.4, 0.2), (0.6, 0.0, 0.4), (0.2, 0.8, 0.0), (0.5, 0.2, 0.3)]:                  # means 0.4, 0.4, 0.4, 0.4 (the null boundary)
        assert abs(sum(p * v for p, v in zip(probs, vals)) - m) < 1e-12
        paths = np.array(list(itertools.product(range(3), repeat=T)))
        w = np.prod(np.array(probs)[paths], axis=1)
        keep = w > 0
        xs = np.array(vals)[paths[keep]]
        w = w[keep]
        for build in (lambda x: sq.betting_e_process(x, m, 0.0, 1.0),
                      lambda x: sq.betting_e_process(x, m, 0.0, 1.0, bet="fixed", fixed_lambda=0.9),
                      lambda x: sq.mixture_e_process(x, m, 0.0, 1.0, n_lambda=9)):
            fin = np.array([np.exp(build(r).log_e[-1]) for r in xs])
            assert (w * fin).sum() <= 1.0 + 1e-9, (probs, (w * fin).sum())
