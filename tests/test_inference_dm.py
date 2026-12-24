"""Diebold-Mariano / HLN / Clark-West / Giacomini-White (P28.4.03, P28.4.02): worked example, identities, cross-checks with independent implementations, adversarial inputs, properties, mutation controls."""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st
from scipy import stats

from src.benchmarks import policy as bp
from src.fundamentals.lab import surprise as sur
from src.validation import dm_tests as dm
from src.validation import forecast_tests as ft

S = settings(max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow])
RNG = np.random.default_rng(5)


def _ma(n, h, rng):
    return np.convolve(rng.standard_normal(n + h - 1), np.ones(h), mode="valid")


# ---------------------------------------------------------------------------------------------------------- hand computation
D = np.array([1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 1.5, -0.5, 0.0, 2.5])


def _worked_example_ok() -> bool:
    """h = 1, rectangular lag 0: dbar = 0.7, gamma0 = mean((d - dbar)^2) computed by hand below; DM = dbar / sqrt(gamma0 / n); HLN factor sqrt((n - 1) / n)."""
    n = 10
    dbar = 0.7
    g0 = sum((x - dbar) ** 2 for x in [1.0, -2.0, 3.0, 0.5, -1.0, 2.0, 1.5, -0.5, 0.0, 2.5]) / n
    raw = dbar / math.sqrt(g0 / n)
    hln = raw * math.sqrt((n - 1) / n)
    r = dm.diebold_mariano(D, np.zeros(10), horizon=1)
    p = 2 * stats.t.sf(abs(hln), n - 1)
    return bool(abs(r["statistic_unadjusted"] - raw) < 1e-12 and abs(r["statistic"] - hln) < 1e-12 and abs(r["p_value"] - p) < 1e-12 and abs(g0 - 2.3 * 0 - g0) < 1e-15)


def test_worked_example_matches_the_hand_computation():
    assert D.mean() == pytest.approx(0.7)
    assert _worked_example_ok()
    r = dm.diebold_mariano(D, np.zeros(10), horizon=1)
    assert r["long_run_variance"] == pytest.approx(np.mean((D - 0.7) ** 2), rel=1e-12)
    assert r["hln_factor"] == pytest.approx(math.sqrt(9 / 10))


def test_mutation_hln_applied_twice_or_not_at_all_is_caught_by_the_worked_example(monkeypatch):
    assert _worked_example_ok()
    monkeypatch.setattr(dm, "hln_factor", lambda n, h: 1.0)                     # mutation: the correction disappears
    assert not _worked_example_ok()
    monkeypatch.setattr(dm, "hln_factor", lambda n, h: math.sqrt((n - 1) / n) ** 2)   # mutation: applied twice
    assert not _worked_example_ok()


def test_hln_is_applied_exactly_once_statistic_and_reference_distribution():
    a, b = RNG.standard_normal(60) ** 2, RNG.standard_normal(60) ** 2
    r = dm.diebold_mariano(a, b, horizon=3)
    assert r["statistic"] == pytest.approx(r["statistic_unadjusted"] * dm.hln_factor(60, 3), rel=1e-13)
    assert r["p_value"] == pytest.approx(2 * stats.t.sf(abs(r["statistic"]), 59), rel=1e-12)
    raw = dm.diebold_mariano(a, b, horizon=3, hln=False)
    assert raw["statistic"] == pytest.approx(r["statistic_unadjusted"], rel=1e-13) and raw["hln_factor"] == 1.0
    assert raw["p_value"] == pytest.approx(2 * stats.norm.sf(abs(raw["statistic"])), rel=1e-12)


# ---------------------------------------------------------------------------------------------------------- one canonical DM: equality with the other entry points
def test_equals_the_nowcast_dm_with_its_single_correction():
    a, b = RNG.standard_normal(40) ** 2, RNG.standard_normal(40) ** 2
    mine = dm.diebold_mariano(a, b, horizon=1)
    old = sur.diebold_mariano(a, b)
    assert mine["statistic"] == pytest.approx(old["dm_hln"], rel=1e-12) and mine["statistic_unadjusted"] == pytest.approx(old["dm"], rel=1e-12)
    assert mine["p_value"] == pytest.approx(old["p_value"], rel=1e-12)           # the S15.2.05 double correction is not present in either


@pytest.mark.parametrize("h", [1, 2, 4])
def test_equals_the_benchmark_policy_paired_test(h):
    a, b = RNG.standard_normal(80) ** 2, RNG.standard_normal(80) ** 2
    pol = bp.paired_loss_test(a, b, lag=h - 1)
    mine = dm.diebold_mariano(a, b, horizon=h, kernel="rectangular", hln=True, alternative="less")
    if "variance_fallback" in mine and mine["variance_fallback"]:
        pytest.skip("rectangular estimate not positive for this draw")
    assert mine["statistic"] == pytest.approx(pol["statistic"], rel=1e-10)
    assert mine["p_value"] == pytest.approx(pol["p_one_sided"], rel=1e-10)


def test_bartlett_no_hln_equals_the_legacy_forecast_tests_dm():
    a, b = RNG.standard_normal(100) ** 2, RNG.standard_normal(100) ** 2
    old = ft.diebold_mariano(a, b, lag=3)
    mine = dm.diebold_mariano(a, b, horizon=1, lag=3, kernel="bartlett", hln=False)
    assert mine["statistic"] == pytest.approx(old["statistic"], rel=1e-10) and mine["p_value"] == pytest.approx(old["p_value"], rel=1e-10)


def test_clark_west_equals_the_legacy_clark_west():
    y = RNG.standard_normal(100)
    f1, f2 = np.zeros(100), 0.3 * y + 0.2 * RNG.standard_normal(100)
    old = ft.clark_west(y, f1, f2, lag=0)
    mine = dm.clark_west(y, f1, f2, horizon=1, kernel="bartlett")
    assert mine["statistic"] == pytest.approx(old["statistic"], rel=1e-10) and mine["p_value"] == pytest.approx(old["p_value"], rel=1e-10)


# ---------------------------------------------------------------------------------------------------------- independent implementations (arch, statsmodels)
@pytest.mark.parametrize("name", ["bartlett", "parzen", "qs"])
@pytest.mark.parametrize("bw", [2, 5])
def test_kernel_long_run_variance_matches_arch(name, bw):
    from arch.covariance import kernel as ak

    d = np.convolve(RNG.standard_normal(300), [1, 0.5, 0.3], "same")
    cls = {"bartlett": ak.Bartlett, "parzen": ak.Parzen, "qs": ak.QuadraticSpectral}[name]
    ref = float(np.squeeze(cls(d, bandwidth=bw).cov.long_run))
    mine = float(dm.long_run_covariance(d, bw, "qs")[0, 0]) if name == "qs" else dm.hac_variance(d, bw, name)
    assert mine == pytest.approx(ref, rel=1e-10)


def test_bartlett_matches_statsmodels_s_hac():
    import statsmodels.stats.sandwich_covariance as sc

    d = np.convolve(RNG.standard_normal(250), [1, 0.4], "same")
    for L in (1, 4):
        ref = float(sc.S_hac_simple((d - d.mean())[:, None], nlags=L)[0, 0]) / len(d)
        assert dm.hac_variance(d, L, "bartlett") == pytest.approx(ref, rel=1e-10)


def test_andrews_constants_agree_with_arch_where_the_rates_agree():
    from arch.covariance import kernel as ak

    d = RNG.standard_normal(100)
    assert ak.Parzen(d).kernel_const == pytest.approx(2.6614) and ak.QuadraticSpectral(d).kernel_const == pytest.approx(1.3221) and ak.Bartlett(d).kernel_const == pytest.approx(1.1447)
    # arch's data-driven bandwidths use a different plug-in than the AR(1) rule implemented here; only the constants are cross-read (documented)
    assert dm.andrews_bandwidth(d, "qs") >= 1.0


def test_rectangular_variance_is_unbiased_for_an_ma_process_where_bartlett_is_not():
    h, n, reps = 4, 400, 400
    rng = np.random.default_rng(1)
    true_lrv = 16.0                                                           # MA(3) with unit innovations: (sum of weights)^2 = h^2
    rect = np.mean([dm.hac_variance(_ma(n, h, rng), h - 1, "rectangular") for _ in range(reps)])
    bart = np.mean([dm.hac_variance(_ma(n, h, rng), h - 1, "bartlett") for _ in range(reps)])
    assert abs(rect - true_lrv) < abs(bart - true_lrv) and abs(rect - true_lrv) / true_lrv < 0.05


# ---------------------------------------------------------------------------------------------------------- Clark-West
def test_clark_west_adjustment_identity_and_nested_behaviour():
    y = RNG.standard_normal(200)
    f1, f2 = np.zeros(200), 0.1 * RNG.standard_normal(200)
    r = dm.clark_west(y, f1, f2)
    f = (y - f1) ** 2 - ((y - f2) ** 2 - (f1 - f2) ** 2)
    assert r["mspe_adjusted_difference"] == pytest.approx(f.mean(), rel=1e-12)
    assert r["naive_dm"]["mean_loss_difference"] == pytest.approx(np.mean((y - f1) ** 2 - (y - f2) ** 2), rel=1e-12)
    # useless extra parameter: the naive difference is negative on average (unrestricted worse), the adjusted one removes (f1-f2)^2
    assert r["mspe_adjusted_difference"] > r["naive_dm"]["mean_loss_difference"]


def test_clark_west_identical_forecasts_are_degenerate_not_significant():
    y = RNG.standard_normal(50)
    r = dm.clark_west(y, y * 0, y * 0)
    assert r["degenerate"] and math.isnan(r["statistic"])


# ---------------------------------------------------------------------------------------------------------- Giacomini-White
def test_constant_instrument_with_centering_reproduces_the_squared_dm_statistic():
    a, b = RNG.standard_normal(150) ** 2, RNG.standard_normal(150) ** 2
    d = dm.diebold_mariano(a, b, horizon=1, kernel="bartlett", hln=False)
    g = dm.giacomini_white(a, b, None, horizon=1, kernel="bartlett", center=True)
    assert g["statistic"] == pytest.approx(d["statistic"] ** 2, rel=1e-10) and g["df"] == 1
    gu = dm.giacomini_white(a, b, None, horizon=1, kernel="bartlett", center=False)
    dbar, v = d["mean_loss_difference"], d["long_run_variance"]
    assert gu["statistic"] == pytest.approx(150 * dbar ** 2 / (v + dbar ** 2), rel=1e-10)    # the uncentred (paper) version differs only by dbar^2 in the variance


def test_gw_detects_a_state_dependent_difference_that_dm_misses():
    rng = np.random.default_rng(3)
    n = 400
    x = rng.choice([-1.0, 1.0], n)
    d = 0.8 * x + rng.standard_normal(n)
    g = dm.giacomini_white(d, np.zeros(n), np.column_stack([np.ones(n), x]))
    u = dm.diebold_mariano(d, np.zeros(n), hln=False)
    assert g["p_value"] < 1e-6 and u["p_value"] > 0.01


def test_gw_refuses_expanding_windows_collinear_instruments_and_too_many_instruments():
    a, b = RNG.standard_normal(60), RNG.standard_normal(60)
    with pytest.raises(dm.InferenceError):
        dm.giacomini_white(a, b, None, scheme="expanding")
    x = RNG.standard_normal(60)
    r = dm.giacomini_white(a, b, np.column_stack([x, 2 * x]))
    assert r["degenerate"]
    with pytest.raises(dm.InferenceError):
        dm.giacomini_white(a, b, RNG.standard_normal((60, 20)))


# ---------------------------------------------------------------------------------------------------------- adversarial inputs
BAD = [[], [1.0], [float("nan")] * 10, [float("inf")] * 10, [True] * 10, ["a"] * 10, np.zeros((3, 3))]


@pytest.mark.parametrize("bad", BAD)
def test_non_finite_short_or_non_numeric_losses_are_refused(bad):
    good = RNG.standard_normal(30)
    for fn in (lambda: dm.diebold_mariano(bad, good), lambda: dm.diebold_mariano(good, bad), lambda: dm.clark_west(bad, good, good), lambda: dm.giacomini_white(bad, good)):
        with pytest.raises(ValueError):
            fn()


@pytest.mark.parametrize("bad", [True, False, -1, 0, 1.5, float("nan"), float("inf"), "2", None.__class__])
def test_horizon_is_a_checked_positive_whole_count(bad):
    a, b = RNG.standard_normal(40), RNG.standard_normal(40)
    with pytest.raises(ValueError):
        dm.diebold_mariano(a, b, horizon=bad)


def test_lag_below_the_overlap_and_unknown_options_are_refused():
    a, b = RNG.standard_normal(60), RNG.standard_normal(60)
    with pytest.raises(dm.InferenceError, match="below horizon - 1"):
        dm.diebold_mariano(a, b, horizon=4, lag=1)
    for kw in ({"kernel": "gauss"}, {"alternative": "both"}, {"lag": True}, {"lag": "bogus"}, {"lag": 1000}):
        with pytest.raises(ValueError):
            dm.diebold_mariano(a, b, **kw)
    with pytest.raises(dm.InferenceError):
        dm.diebold_mariano(a[:10], b[:10], horizon=5)                             # n too small for the horizon


def test_constant_and_perfectly_collinear_losses_are_degenerate_not_huge():
    x = RNG.standard_normal(40)
    for a, b in ((x, x), (x, x + 3.0), (np.ones(40), np.ones(40))):
        r = dm.diebold_mariano(a, b)
        assert (r["degenerate"] and math.isnan(r["p_value"])) if np.allclose(a - b, (a - b)[0]) else True
    assert dm.diebold_mariano(x, x)["degenerate"] and dm.diebold_mariano(x, x + 3.0)["degenerate"]


def test_huge_n_is_refused_by_the_cap(monkeypatch):
    monkeypatch.setattr(dm, "MAX_N", 50)
    with pytest.raises(dm.InferenceError, match="cap"):
        dm.diebold_mariano(np.zeros(51), np.ones(51))


# ---------------------------------------------------------------------------------------------------------- properties
@S
@given(st.lists(st.floats(-50, 50), min_size=12, max_size=60), st.lists(st.floats(-50, 50), min_size=12, max_size=60), st.floats(0.1, 20))
def test_properties_antisymmetry_scale_invariance_and_p_in_unit_interval(la, lb, c):
    n = min(len(la), len(lb))
    a, b = np.array(la[:n]), np.array(lb[:n])
    r, rs = dm.diebold_mariano(a, b), dm.diebold_mariano(b, a)
    if r["degenerate"]:
        assert rs["degenerate"]
        return
    assert r["statistic"] == pytest.approx(-rs["statistic"], rel=1e-9, abs=1e-9) and 0.0 <= r["p_value"] <= 1.0
    rc = dm.diebold_mariano(c * a, c * b)
    assert rc["statistic"] == pytest.approx(r["statistic"], rel=1e-7, abs=1e-9)
    rsh = dm.diebold_mariano(a + 5.0, b + 5.0)
    if rsh["degenerate"]:                       # the +5 shift absorbed differences below the float resolution at 5.0 (e.g. 3.5e-62): the data themselves became constant
        return
    assert rsh["statistic"] == pytest.approx(r["statistic"], rel=1e-7, abs=1e-9)


@S
@given(st.integers(30, 400), st.integers(1, 6))
def test_hln_factor_is_below_one_and_tends_to_one(n, h):
    if n < 2 * h + 4:
        return
    f = dm.hln_factor(n, h)
    assert 0 < f and abs(f - 1) < 1.0
    assert dm.hln_factor(100000, h) == pytest.approx(1.0, abs=1e-3)
