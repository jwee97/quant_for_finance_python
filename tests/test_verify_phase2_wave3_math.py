"""Independent verification of the Phase II Wave 3 inference maths (verifier-written; reference code in tests/verify_wave3_reference.py is fresh numpy, not copied from src).

Controls pass; defects are strict xfail pins (each must fail for its stated reason under --runxfail)."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from src.probability import resampling as rs
from src.validation import assumption_registry as reg
from src.validation import dependent_resampling as dr
from src.validation import dm_tests as D
from src.validation import model_confidence_set as M
from src.validation import multiple_testing as mt
from src.validation import robustness as rb
from src.validation import simulation_harness as sh
from src.validation import testing_frontdoor as tf
from tests import verify_wave3_reference as ref

ROOT = Path(__file__).resolve().parents[1]
REPORT = json.loads((ROOT / "reports" / "phase2_inference_simulations.json").read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------------------------ DM / HLN
def test_dm_hln_matches_textbook_on_200_random_cases():
    rng = np.random.default_rng(1)
    n_checked = 0
    for _ in range(200):
        n = int(rng.integers(20, 300))
        h = int(rng.integers(1, 13))
        if n < 2 * h + 4:
            continue
        kern = str(rng.choice(["rectangular", "bartlett", "parzen"]))
        ar = rng.uniform(-0.3, 0.7)
        e = rng.standard_normal(n)
        x = np.zeros(n)
        for t in range(1, n):
            x[t] = ar * x[t - 1] + e[t]
        a, b = x ** 2 + 0.1 * rng.standard_normal(n) ** 2, rng.standard_normal(n) ** 2
        hln, alt = bool(rng.integers(0, 2)), str(rng.choice(["two-sided", "greater", "less"]))
        r = D.diebold_mariano(a, b, h, None, kern, hln, alt)
        if r.get("variance_fallback") or r["degenerate"]:
            continue
        s, raw, p, v = ref.dm(a, b, h, kern, None, hln, alt)
        assert r["statistic"] == pytest.approx(s, rel=1e-9) and r["p_value"] == pytest.approx(p, rel=1e-9) and r["long_run_variance"] == pytest.approx(v, rel=1e-9)
        assert r["statistic_unadjusted"] == pytest.approx(raw, rel=1e-9)
        n_checked += 1
    assert n_checked >= 150


def test_hln_applied_exactly_once_and_reference_is_t_n_minus_1():
    rng = np.random.default_rng(2)
    a, b = rng.standard_normal(40) ** 2, rng.standard_normal(40) ** 2
    r = D.diebold_mariano(a, b, horizon=3, hln=True)
    r0 = D.diebold_mariano(a, b, horizon=3, hln=False)
    f = math.sqrt((40 + 1 - 6 + 3 * 2 / 40) / 40)
    assert r["statistic_unadjusted"] == pytest.approx(r0["statistic"]) and r["hln_factor"] == pytest.approx(f) and r["statistic"] == pytest.approx(r0["statistic"] * f)
    assert r["p_value"] == pytest.approx(2 * stats.t.sf(abs(r["statistic"]), 39)) and r["df"] == 39
    assert r0["hln_factor"] == 1.0 and r0["p_value"] == pytest.approx(2 * stats.norm.sf(abs(r0["statistic"])))


def test_legacy_dm_paths_agree_where_claimed_and_have_no_double_correction():
    from src.benchmarks import policy as bp
    from src.fundamentals.lab import surprise as su
    from src.validation import forecast_tests as ft

    rng = np.random.default_rng(3)
    a, b = rng.standard_normal(60) ** 2, rng.standard_normal(60) ** 2
    new = D.diebold_mariano(a, b, horizon=1, hln=True)
    s = su.diebold_mariano(a, b)
    assert s["dm_hln"] == pytest.approx(new["statistic"], rel=1e-9) and s["p_value"] == pytest.approx(new["p_value"], rel=1e-9)
    pl = bp.paired_loss_test(b, a, lag=0)                              # candidate=b: one-sided 'b is better'
    one_sided = D.diebold_mariano(a, b, horizon=1, hln=True, alternative="greater")
    assert pl["p_one_sided"] == pytest.approx(one_sided["p_value"], rel=1e-9)
    # forecast_tests.diebold_mariano is the UNCORRECTED normal-reference test (documented legacy): equals hln=False
    old = ft.diebold_mariano(a, b, lag=0)
    raw = D.diebold_mariano(a, b, horizon=1, hln=False)
    assert old["statistic"] == pytest.approx(raw["statistic"], rel=1e-9) and old["p_value"] == pytest.approx(raw["p_value"], rel=1e-9)


@pytest.mark.parametrize("h", [1, 2, 5, 12])
def test_overlapping_horizon_lag_rule_uses_h_minus_1(h):
    rng = np.random.default_rng(h)
    n = 150
    e = np.convolve(rng.standard_normal(n + h - 1), np.ones(h), mode="valid")
    a, b = e ** 2, rng.standard_normal(n) ** 2
    r = D.diebold_mariano(a, b, horizon=h, hln=False)
    assert r["lag"] == h - 1 and r["long_run_variance"] == pytest.approx(ref.dm(a, b, h, "rectangular", None, False)[3])


def test_clark_west_matches_textbook_and_is_one_sided_with_naive_dm_reported():
    rng = np.random.default_rng(4)
    bad = 0
    for _ in range(100):
        n, h = int(rng.integers(30, 300)), int(rng.integers(1, 6))
        y = rng.standard_normal(n)
        f1, f2 = np.zeros(n), 0.3 * y + 0.5 * rng.standard_normal(n)
        for dist in ("normal", "t"):
            r = D.clark_west(y, f1, f2, h, None, "rectangular", dist)
            if r["degenerate"]:
                continue
            s, p = ref.cw(y, f1, f2, h, "rectangular", dist)
            bad += not (math.isclose(r["statistic"], s, rel_tol=1e-9) and math.isclose(r["p_value"], p, rel_tol=1e-9))
    assert bad == 0
    y = rng.standard_normal(100)
    r = D.clark_west(y, np.zeros(100), 0.9 * y)
    assert r["alternative"] == "greater" and r["p_value"] < 1e-6 and r["naive_dm"]["statistic"] > 0


def test_giacomini_white_matches_textbook_with_instruments_and_constant_instrument_equals_dm_squared():
    rng = np.random.default_rng(5)
    checked = 0
    for _ in range(100):
        n, q, h = int(rng.integers(40, 300)), int(rng.integers(1, 4)), int(rng.integers(1, 6))
        kern, cen = str(rng.choice(["bartlett", "parzen", "rectangular"])), bool(rng.integers(0, 2))
        a, b = rng.standard_normal(n) ** 2, rng.standard_normal(n) ** 2
        H = np.column_stack([np.ones(n)] + [rng.standard_normal(n) for _ in range(q - 1)])
        r = D.giacomini_white(a, b, H, h, None, kern, "rolling", cen)
        if r["degenerate"]:
            continue
        W, p = ref.gw(a, b, H, h, kern, cen)
        assert r["statistic"] == pytest.approx(W, rel=1e-8) and r["p_value"] == pytest.approx(p, rel=1e-8) and r["df"] == q
        checked += 1
    assert checked >= 80
    a, b = rng.standard_normal(200) ** 2, rng.standard_normal(200) ** 2 + 0.3
    g = D.giacomini_white(a, b, None, 1, None, "bartlett", "rolling", True)
    assert g["statistic"] == pytest.approx(D.diebold_mariano(a, b, 1, None, "rectangular", False)["statistic_unadjusted"] ** 2, rel=1e-9)


def test_giacomini_white_refuses_expanding_window_and_detects_state_dependence_that_dm_misses():
    rng = np.random.default_rng(6)
    n = 400
    x = rng.choice([-1.0, 1.0], n)
    d = 0.5 * x + rng.standard_normal(n)
    with pytest.raises(D.InferenceError):
        D.giacomini_white(d, np.zeros(n), None, scheme="expanding")
    cond = D.giacomini_white(d, np.zeros(n), np.column_stack([np.ones(n), x]))
    assert cond["p_value"] < 1e-6 and D.diebold_mariano(d, np.zeros(n), hln=False)["p_value"] > 0.01


@pytest.mark.parametrize("kernel,L", [("bartlett", 4), ("parzen", 4), ("rectangular", 4), ("qs", 3)])
def test_hac_kernels_equal_independent_weights(kernel, L):
    rng = np.random.default_rng(7)
    d = np.convolve(rng.standard_normal(210), np.ones(3), mode="valid")
    mine = ref.lrv(d, kernel, L)
    n = len(d)
    bw = float(L) if kernel in ("rectangular", "qs") else float(L) + 1.0
    got = float(D.long_run_covariance(d, bw, kernel)[0, 0])
    assert got == pytest.approx(mine, rel=1e-10)
    if kernel == "bartlett":                                              # also the statsmodels Newey-West estimator
        from statsmodels.stats.sandwich_covariance import S_hac_simple

        sm = float(S_hac_simple((d - d.mean())[:, None], nlags=L)[0, 0]) / n
        assert got == pytest.approx(sm, rel=1e-9)


def test_nw94_lag_rule_and_andrews_bandwidth_formulas():
    n = 400
    L, _ = D.resolve_lag("nw94", 1, n, "bartlett")
    assert L == math.floor(4 * (n / 100) ** (2 / 9))
    L2, _ = D.resolve_lag("nw94", 9, 100, "bartlett")
    assert L2 == 8                                                      # floored at h-1
    rng = np.random.default_rng(8)
    u = np.zeros(300)
    e = rng.standard_normal(300)
    for t in range(1, 300):
        u[t] = 0.5 * u[t - 1] + e[t]
    c = u - u.mean()
    rho = float(c[1:] @ c[:-1] / (c[:-1] @ c[:-1]))
    a1, a2 = 4 * rho ** 2 / ((1 - rho) ** 2 * (1 + rho) ** 2), 4 * rho ** 2 / (1 - rho) ** 4
    assert D.andrews_bandwidth(u, "bartlett") == pytest.approx(1.1447 * (a1 * 300) ** (1 / 3))
    assert D.andrews_bandwidth(u, "parzen") == pytest.approx(2.6614 * (a2 * 300) ** (1 / 5))
    assert D.andrews_bandwidth(u, "qs") == pytest.approx(1.3221 * (a2 * 300) ** (1 / 5))


@pytest.mark.parametrize("bad", [-1, True, 2.5, "x", float("nan"), 10 ** 9])
def test_bad_lags_refused(bad):
    rng = np.random.default_rng(9)
    with pytest.raises(D.InferenceError):
        D.diebold_mariano(rng.standard_normal(100) ** 2, rng.standard_normal(100) ** 2, 1, bad)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, float("nan"), 10 ** 12])
def test_bad_horizons_refused(bad):
    rng = np.random.default_rng(10)
    with pytest.raises(D.InferenceError):
        D.diebold_mariano(rng.standard_normal(100) ** 2, rng.standard_normal(100) ** 2, bad)


def test_edge_inputs_refused_or_documented():
    for a, b in [([], []), ([1.0], [2.0]), ([1.0] * 7 + [float("nan")], [0.0] * 8), ([1.0] * 7 + [float("inf")], [0.0] * 8)]:
        with pytest.raises(D.InferenceError):
            D.diebold_mariano(a, b)
    r = D.diebold_mariano([1.0] * 20, [2.0] * 20)                        # constant differential: documented degenerate result, not a huge statistic
    assert r["degenerate"] and math.isnan(r["statistic"])
    with pytest.raises(D.InferenceError):
        D.diebold_mariano(np.arange(10.0), np.arange(10.0)[::-1], horizon=20)
    tied = np.round(np.random.default_rng(0).standard_normal(60), 1) ** 2
    assert np.isfinite(D.diebold_mariano(tied, np.roll(tied, 3))["p_value"])


def test_sign_convention_positive_means_a_has_larger_loss():
    rng = np.random.default_rng(11)
    y = rng.standard_normal(120)
    la, lb = y ** 2, (y - 0.9 * y) ** 2
    r = D.diebold_mariano(la, lb)
    assert r["statistic"] > 0 and D.diebold_mariano(la, lb, alternative="greater")["p_value"] < 1e-6 and D.diebold_mariano(la, lb, alternative="less")["p_value"] > 0.99
    assert D.diebold_mariano(lb, la)["statistic"] == pytest.approx(-r["statistic"])


@pytest.mark.xfail(strict=True, reason="D1: kernel='qs' with h=1 and the default horizon rule gives bandwidth 0 -> 0/0 weights -> the result is labelled degenerate 'constant loss differential' for ordinary data")
def test_pin_qs_kernel_default_lag_is_not_misreported_as_degenerate():
    rng = np.random.default_rng(12)
    a, b = rng.standard_normal(100) ** 2, rng.standard_normal(100) ** 2
    try:
        r = D.diebold_mariano(a, b, 1, None, "qs", True)
    except D.InferenceError:
        return                                                          # an honest refusal would be acceptable
    assert np.isfinite(r["statistic"]) and not r["degenerate"]


@pytest.mark.xfail(strict=True, reason="D1: the same qs/h=1 defect in Clark-West")
def test_pin_qs_kernel_clark_west_default_lag():
    rng = np.random.default_rng(13)
    y = rng.standard_normal(100)
    try:
        r = D.clark_west(y, 0 * y, 0.3 * y + rng.standard_normal(100), 1, None, "qs")
    except D.InferenceError:
        return
    assert np.isfinite(r["statistic"])


# ------------------------------------------------------------------------------------------------------------------ MCS
@pytest.mark.parametrize("stat", ["T_R", "T_max"])
def test_mcs_equals_independent_hln_algorithm_given_the_same_bootstrap_draws(stat):
    for seed in range(25):
        rng = np.random.default_rng(seed)
        n, m = int(rng.integers(60, 200)), int(rng.integers(3, 6))
        L = rng.standard_normal((n, m)) ** 2
        L[:, -1] += rng.choice([0, 0.3, 0.8])
        L[:, 0] -= rng.choice([0, 0.2])
        r = M.model_confidence_set(L, 0.1, stat, 199, mean_block=5.0, seed=seed)
        boot = mt.bootstrap_means(L, 199, 5.0, seed)
        alive, pv = ref.mcs_ref(L, boot, 0.1, stat)
        assert r["members"] == [f"model_{i}" for i in alive]
        assert np.allclose([r["mcs_pvalues"][f"model_{i}"] for i in range(m)], pv)


def test_mcs_pvalue_monotone_deterministic_and_equivariant():
    rng = np.random.default_rng(1)
    L = rng.standard_normal((150, 5)) ** 2
    L[:, 4] += 0.7
    L[:, 3] += 0.3
    r = M.model_confidence_set(L, 0.1, "T_R", 299, seed=3)
    order = r["eliminated_order"]
    pv = [r["mcs_pvalues"][k] for k in order]
    assert pv == sorted(pv) and all(r["mcs_pvalues"][k] <= 1 for k in order)
    assert M.model_confidence_set(L, 0.1, "T_R", 299, seed=3) == r
    shifted = M.model_confidence_set(L + 5.0, 0.1, "T_R", 299, seed=3, mean_block=r["mean_block"])      # a common shift of all losses changes nothing
    base = M.model_confidence_set(L, 0.1, "T_R", 299, seed=3, mean_block=r["mean_block"])
    assert shifted["members"] == base["members"] and np.allclose(list(shifted["mcs_pvalues"].values()), list(base["mcs_pvalues"].values()))
    perm = [4, 2, 0, 3, 1]
    pr = M.model_confidence_set(L[:, perm], 0.1, "T_R", 299, seed=3, mean_block=r["mean_block"])
    assert sorted(perm[int(k.split("_")[1])] for k in pr["members"]) == sorted(int(k.split("_")[1]) for k in base["members"])


@pytest.mark.xfail(strict=True, reason="D2: identical (tied) models: every variance is zero, t = t* = 0 and the strict inequality gives p = 0, so the MCS eliminates a model it cannot distinguish")
def test_pin_mcs_keeps_identical_models():
    r = M.model_confidence_set(np.ones((30, 2)), 0.1, "T_R", 199, seed=1)
    assert len(r["members"]) == 2


def test_mcs_size_at_larger_n_and_reps_is_nominal_within_mc_error():
    """The implementer's report shows 0.874 (T_R, 500 reps, nominal 0.90). Re-run with 600 reps at n=1000: finite-sample property, not a defect (SE ~0.012)."""
    ok = 0
    R = 400
    for r in range(R):
        rng = np.random.default_rng(10_000 + r)
        res = M.model_confidence_set(rng.standard_normal((600, 4)) ** 2, 0.1, "T_R", 299, seed=int(rng.integers(1 << 30)))
        ok += len(res["members"]) == 4
    p = ok / R
    assert p > 0.90 - 3 * math.sqrt(0.09 / R)


def test_mcs_power_dominated_model_eliminated():
    rng = np.random.default_rng(3)
    hits = 0
    for r in range(60):
        L = rng.standard_normal((250, 4)) ** 2
        L[:, 3] += 0.8
        hits += "model_3" not in M.model_confidence_set(L, 0.1, "T_R", 199, seed=r)["members"]
    assert hits / 60 > 0.9


# ------------------------------------------------------------------------------------------------------------------ dependent resampling
def _blocks(idx, n):
    brk = np.flatnonzero(np.diff(idx) % n != 1) + 1
    return np.diff(np.concatenate([[0], brk, [len(idx)]]))[:-1]


@pytest.mark.parametrize("mb", [5.0, 20.0])
def test_stationary_block_lengths_are_geometric_with_requested_mean(mb):
    n = 200_000
    L = _blocks(rs.stationary_indices(n, mb, seed=9), n)
    assert L.mean() == pytest.approx(mb, rel=0.03)
    ks = np.arange(1, 40)
    obs = np.array([(L == k).sum() for k in ks])
    p = 1 / mb
    exp = len(L) * (1 - p) ** (ks - 1) * p
    chi = stats.chisquare(np.append(obs, len(L) - obs.sum()), np.append(exp, len(L) - exp.sum()))
    assert chi.pvalue > 0.001


def test_kernel_edge_properties_wrap_end_effects_and_wild_moments():
    idx = rs.stationary_indices(2000, 50, seed=2)
    assert ((np.diff(idx) < 0) & (np.diff(idx) % 2000 == 1)).any()               # wrap-around
    cnt = np.zeros(100)
    for s in range(2000):
        cnt += np.bincount(rs.circular_block_indices(100, 10, s), minlength=100)
    assert cnt.min() / cnt.mean() > 0.9 and cnt.max() / cnt.mean() < 1.1           # circular: uniform marginal
    cnt = np.zeros(100)
    for s in range(2000):
        cnt += np.bincount(rs.moving_block_indices(100, 10, s), minlength=100)
    assert cnt[0] / cnt.mean() < 0.2 and cnt[50] / cnt.mean() > 1.0                # moving blocks: known end effect (documented property)
    for k in ("rademacher", "mammen", "gaussian"):
        w = rs.wild_bootstrap_multipliers(1_000_000, k, seed=1)
        assert abs(w.mean()) < 0.005 and w.var() == pytest.approx(1.0, abs=0.01)


def test_politis_white_matches_independent_flat_top_implementation_on_20_series():
    rng = np.random.default_rng(5)
    for _ in range(20):
        n, rho = int(rng.integers(50, 3000)), rng.uniform(-0.5, 0.95)
        e = rng.standard_normal(n + 100)
        x = np.zeros(n + 100)
        for t in range(1, n + 100):
            x[t] = rho * x[t - 1] + e[t]
        x = x[100:]
        for kind in ("stationary", "circular"):
            assert rs.optimal_block_length(x, kind) == pytest.approx(ref.pw_ref(x, kind), rel=1e-9)


def test_politis_white_analytic_ar1_value_agrees_with_estimator_on_average():
    for rho in (0.5, 0.9):
        est = np.mean([rs.optimal_block_length(_ar1(np.random.default_rng(s), 500, rho)) for s in range(60)])
        assert est == pytest.approx(dr.politis_white_ar1(rho, 500), rel=0.5)         # an estimator of a rate constant: factor-level agreement only


def _ar1(rng, n, rho):
    e = rng.standard_normal(n + 200)
    x = np.zeros(n + 200)
    for t in range(1, n + 200):
        x[t] = rho * x[t - 1] + e[t]
    return x[200:]


def test_unified_interface_delegates_with_identical_outputs_and_adds_no_second_kernel():
    x = np.random.default_rng(0).standard_normal((300, 3))
    assert (dr.bootstrap_means(x, 50, 7.0, 5) == mt.bootstrap_means(x, 50, 7.0, 5)).all()
    for kind in ("iid", "moving", "circular", "stationary"):
        assert (dr.resample_indices(300, kind, 10, 4) == rs.bootstrap_indices(300, kind, 10, 4)).all()
    assert (dr.wild_multipliers(50, "mammen", 3) == rs.wild_bootstrap_multipliers(50, "mammen", 3)).all()
    s = _ar1(np.random.default_rng(1), 200, 0.5)
    a = dr.dependent_interval(s, "mean", "stationary", 0.9, 12.0, 99, 3, guard_iid=False)
    from src.stats import inference as si

    b = si.bootstrap_ci(s, lambda v: float(np.mean(v)), alpha=0.1, n_boot=99, method="percentile", resample="stationary", block=12.0, seed=3)
    assert a["lower"] == b["lower"] and a["upper"] == b["upper"]
    src = (ROOT / "src" / "validation" / "dependent_resampling.py").read_text(encoding="utf-8")
    assert not re.search(r"rng\.(integers|random|choice)\(", src)                 # no own random draws: only delegation


def test_bootstrap_determinism_per_seed():
    s = _ar1(np.random.default_rng(1), 200, 0.5)
    r1 = dr.dependent_interval(s, "mean", "circular", 0.9, 9.0, 99, 3, guard_iid=False)
    assert r1 == dr.dependent_interval(s, "mean", "circular", 0.9, 9.0, 99, 3, guard_iid=False)


def test_iid_interval_refused_for_serially_correlated_and_allowed_for_white_noise():
    with pytest.raises(D.InferenceError):
        dr.dependent_interval(_ar1(np.random.default_rng(2), 300, 0.7), "mean", "iid")
    assert dr.dependent_interval(np.random.default_rng(2).standard_normal(300), "mean", "iid", n_boot=99)["lower"] < 0


@pytest.mark.xfail(strict=True, reason="D4: the interface docstring says validation.robustness.stationary_bootstrap_indices and probability.resampling.stationary_indices have different random-draw order; with the same generator they return IDENTICAL indices")
def test_pin_documented_divergence_between_the_two_stationary_generators_is_false():
    same = (rs.stationary_indices(500, 10.0, np.random.default_rng(3)) == rb.stationary_bootstrap_indices(500, 10.0, np.random.default_rng(3))).all()
    assert "different random-draw order" in " ".join(dr.__doc__.split())     # the claim is made ...
    assert not same                                                          # ... and is false: the indices are identical


# ------------------------------------------------------------------------------------------------------------------ coverage study
def test_report_labels_and_docs_tables_equal_report():
    assert "simulation recovery under assumed generator" in REPORT["label"] and "not empirical" in REPORT["label"]
    import importlib.util

    spec = importlib.util.spec_from_file_location("ris", ROOT / "scripts" / "run_inference_simulations.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    text = (ROOT / "docs" / "inference_foundations.md").read_text(encoding="utf-8")
    rendered = mod.render_markdown(REPORT).strip()
    assert rendered in text, "the docs tables differ from the tables rendered from the saved report"


def _z(k, R, rate, tn):
    p = k / R
    return (p - rate) / math.sqrt(p * (1 - p) / R + rate * (1 - rate) / tn)


@pytest.mark.parametrize("h,n", [(1, 50), (4, 50), (4, 100)])
def test_dm_size_rerun_with_own_code_and_seeds_matches_report_within_3_se(h, n):
    cell = [v for key, v in REPORT["studies"]["dm_size_horizon"]["cells"].items() if json.loads(key) == {"h": h, "n": n}][0]["results"]
    R, kh, kn = 800, 0, 0
    for r in range(R):
        rng = np.random.default_rng([4242, h, n, r])
        e = [np.convolve(rng.standard_normal(n + h - 1), np.ones(h), mode="valid") ** 2 for _ in range(2)]
        kh += ref.dm(e[0], e[1], h, "rectangular", None, True)[2] < 0.05
        kn += ref.dm(e[0], e[1], h, "rectangular", None, False)[2] < 0.05
    assert abs(_z(kh, R, cell["reject_dm_hln"]["rate"], 2000)) < 3 and abs(_z(kn, R, cell["reject_dm_normal"]["rate"], 2000)) < 3


@pytest.mark.parametrize("n,rho", [(100, 0.5), (100, 0.9), (500, 0.5)])
def test_bootstrap_coverage_rerun_matches_report_within_3_se(n, rho):
    cell = [v for key, v in REPORT["studies"]["bootstrap_coverage_ar1"]["cells"].items() if json.loads(key) == {"n": n, "rho": rho}][0]
    R = 150
    cov = {m: 0 for m in ("iid", "stationary", "circular")}
    for r in range(R):
        rng = np.random.default_rng([99, n, int(rho * 10), r])
        x = _ar1(rng, n, rho)
        for m in cov:
            q = dr.dependent_interval(x, "mean", m, 0.95, n_boot=199, seed=int(rng.integers(1 << 30)), guard_iid=False)
            cov[m] += q["lower"] <= 0 <= q["upper"]
    for m in cov:
        assert abs(_z(cov[m], R, cell["results"][f"{m}.mean.covered"]["rate"], cell["n_reps"])) < 3, m
    assert cell["results"]["iid.mean.covered"]["rate"] < cell["results"]["stationary.mean.covered"]["rate"] if rho > 0 else True


# ------------------------------------------------------------------------------------------------------------------ multiple testing front door
def _own_adj(p, method):
    m = len(p)
    o = np.argsort(p)
    ps = p[o]
    i = np.arange(1, m + 1)
    if method == "bonferroni":
        a = np.minimum(1, ps * m)
    elif method == "holm":
        a = np.minimum(1, np.maximum.accumulate(ps * (m - i + 1)))
    elif method == "hochberg":
        a = np.minimum(1, np.minimum.accumulate((ps * (m - i + 1))[::-1])[::-1])
    else:
        c = 1.0 if method == "bh" else (1 / i).sum()
        a = np.minimum(1, np.minimum.accumulate((ps * m * c / i)[::-1])[::-1])
    out = np.empty(m)
    out[o] = a
    return out


def test_front_door_p_value_procedures_equal_own_and_statsmodels():
    rng = np.random.default_rng(0)
    sm = {"bonferroni": "bonferroni", "holm": "holm", "hochberg": "simes-hochberg", "bh": "fdr_bh", "by": "fdr_by"}
    for t in range(100):
        m = int(rng.integers(1, 60))
        p = rng.uniform(size=m) ** rng.choice([1, 3, 6])
        if t % 7 == 0:
            p = np.round(p, 2)
        for meth, s in sm.items():
            r = tf.multiple_testing(meth, p=p, alpha=0.05)
            a = np.array(r.adjusted_p)
            assert np.allclose(a, _own_adj(p, meth)) and np.allclose(a, multipletests(p, 0.05, s)[1])
            assert list(r.rejected) == list(_own_adj(p, meth) <= 0.05)
    p = np.random.default_rng(1).uniform(size=40) ** 3
    assert np.allclose(tf.multiple_testing("bh", p=p).adjusted_p, stats.false_discovery_control(p, method="bh"))
    assert np.allclose(tf.multiple_testing("by", p=p).adjusted_p, stats.false_discovery_control(p, method="by"))


def test_front_door_e_procedures_equal_paper_formulas():
    rng = np.random.default_rng(2)
    for _ in range(100):
        m, al = int(rng.integers(1, 40)), 0.1
        e = np.exp(rng.normal(0, 2, m)) * rng.choice([0.5, 1, 5])
        es = np.sort(e)[::-1]
        k = max([i for i in range(1, m + 1) if es[i - 1] >= m / (al * i)] + [0])
        order = np.argsort(-e)
        rej = np.zeros(m, bool)
        rej[order[:k]] = True
        assert list(tf.multiple_testing("e_bh", e=e, alpha=al).rejected) == list(rej)
        assert list(tf.multiple_testing("e_bonferroni", e=e, alpha=al).rejected) == list(e >= m / al)


def test_front_door_stated_dependence_assumptions_match_theory():
    S = tf.SPECS
    assert "PRDS" in S["bh"]["dependence"] and "arbitrary" in S["by"]["dependence"] and S["e_bh"]["dependence"] == "arbitrary"
    assert "NOT arbitrary" in S["hochberg"]["dependence"] and S["bonferroni"]["dependence"] == "arbitrary" and S["holm"]["dependence"] == "arbitrary"
    assert "independence" in S["lord_plus_plus"]["dependence"] and "independence" in S["saffron"]["dependence"]
    assert S["e_lond"]["dependence"] == "arbitrary" and "pass" in S["knockoff_selection"]["delegate"].lower() or "caller" in S["knockoff_selection"]["delegate"]
    r = tf.multiple_testing("knockoff_selection", selection=[True, False])
    assert any("cannot verify" in n for n in r.notes)                                # honest pass-through label


@pytest.mark.xfail(strict=True, reason="D3: Storey with lam=1 divides by zero -> pi0 NaN -> every q-value NaN with no refusal")
def test_pin_storey_lambda_one_is_refused():
    with pytest.raises(D.InferenceError):
        tf.multiple_testing("storey", p=[0.1, 0.9], lam=1.0)


@pytest.mark.xfail(strict=True, reason="D5: the registry attributes BH, e-LOND and online e-BH to papers that are not their source (Wang-Ramdas 2022 is the e-BH paper; BH is Benjamini-Hochberg 1995, e-LOND is Xu-Ramdas)")
def test_pin_registry_references_name_the_source_of_the_method():
    bh = " ".join(r["citation"] for r in reg.REGISTRY["mt_bh"]["references"])
    elond = " ".join(r["citation"] for r in reg.REGISTRY["mt_e_lond"]["references"])
    assert "Benjamini" in bh and "Xu" in elond


# ------------------------------------------------------------------------------------------------------------------ registry
def test_every_registry_entry_is_complete_and_labels_honest():
    for k, e in reg.REGISTRY.items():
        assert set(reg.FIELDS) <= set(e), k
        assert e["evidence_class"] in reg.EVIDENCE_CLASSES and e["theorem_guarantee"] and e["failure_modes"] and e["invalid_regimes"], k
        assert e["evidence_class"] != "empirical", k                                  # nothing here is empirical
        for r in e["references"]:
            assert (r["verification_level"] == "unverified") == (r["label"] == "UNVERIFIED REFERENCE")
            assert r["verification_level"] in reg.LADDER and r["verification_level"] not in ("full_text", "sections_read", "assumptions_checked", "reproduced")
    assert reg.REGISTRY["mt_bh"]["theorem_guarantee"].startswith("FDR") and "PRDS" in reg.REGISTRY["mt_bh"]["theorem_guarantee"]
    assert reg.REGISTRY["mt_hochberg"]["theorem_guarantee"] and "NOT arbitrary" in reg.REGISTRY["mt_hochberg"]["theorem_guarantee"]
    assert reg.REGISTRY["dependent_bootstrap"]["evidence_class"] == "simulation" and reg.REGISTRY["model_confidence_set"]["evidence_class"] == "theorem"


def test_bibliographic_strings_match_crossref_lookups_made_by_the_verifier():
    """Looked up via the Crossref API on 2026-12-23 (verifier): HLN97 IJF 13(2):281-291, Clark-West J. Econometrics 138(1):291-311 (2007), Politis-White Econometric Reviews 23(1):53-70 (2004). All three are CORRECT bibliographically."""
    c = {r["citation"] for e in reg.REGISTRY.values() for r in e["references"]}
    for needle in ("13(2):281-291", "138(1):291-311", "23(1):53-70", "74(6):1545-1578", "79(2):453-497"):
        assert any(needle in s for s in c), needle


# ------------------------------------------------------------------------------------------------------------------ harness
def _bern(rng, p=0.3):
    return {"hit": bool(rng.random() < p), "x": float(rng.standard_normal())}


def test_harness_deterministic_across_workers_and_mc_se_formula():
    a = sh.run_study("t", _bern, 400, 5, 1)
    b = sh.run_study("t", _bern, 400, 5, 2)
    assert a["results"] == b["results"]
    h = a["results"]["hit"]
    assert h["mc_se"] == pytest.approx(math.sqrt(h["rate"] * (1 - h["rate"]) / 400)) and h["wilson95"][0] < h["rate"] < h["wilson95"][1]
    assert sh.run_study("t", _bern, 400, 6, 1)["results"] != a["results"]


def test_harness_streams_are_independent_and_unbiased():
    ss = np.random.SeedSequence(3).spawn(200)
    first = np.array([np.random.default_rng(s).random(50) for s in ss])
    assert abs(np.corrcoef(first)[np.triu_indices(200, 1)]).max() < 0.6
    r = sh.run_study("t", _bern, 4000, 11, 1)["results"]["hit"]
    assert abs(r["rate"] - 0.3) < 4 * r["mc_se"]


def test_harness_failure_in_one_replication_propagates_not_silently_dropped():
    def boom(rng):
        raise RuntimeError("x")

    with pytest.raises(RuntimeError):
        sh.run_study("t", boom, 3, 0, 1)


def test_harness_cell_seeds_in_report_script_are_distinct():
    src = (ROOT / "scripts" / "run_inference_simulations.py").read_text(encoding="utf-8")
    offs = [int(m.group(1)) for line in src.splitlines() if line.strip().startswith('cells("') for m in [re.search(r"\d+, (\d+)(?:, \{[^}]*\})?\)$", line.strip())] if m]
    assert len(offs) == len(set(offs)) == 10


# ------------------------------------------------------------------------------------------------------------------ count guards
@pytest.mark.parametrize("bad", [True, -1, 1.5, float("nan"), float("inf"), 10 ** 12, "3"])
@pytest.mark.parametrize("call", ["dm.horizon", "mcs.n_boot", "dr.n", "dr.n_boot", "sl.n_train", "sl.n_scrambles", "sh.n_reps", "sh.n_jobs", "ia.horizon"])
def test_public_count_parameters_refuse_bad_values(call, bad):
    from src.validation import inference_adapter as ia
    from src.validation import selection_leakage as sl

    R = np.random.default_rng(0)
    x, L, X, y = R.standard_normal(100), R.standard_normal((60, 3)) ** 2, R.standard_normal((60, 3)), R.standard_normal(60)
    calls = {"dm.horizon": lambda: D.diebold_mariano(x ** 2, x[::-1] ** 2, horizon=bad), "mcs.n_boot": lambda: M.model_confidence_set(L, n_boot=bad),
             "dr.n": lambda: dr.resample_indices(bad), "dr.n_boot": lambda: dr.bootstrap_means(L, n_boot=bad), "sl.n_train": lambda: sl.selection_leakage_test(sl.clean_screen, X, y, bad),
             "sl.n_scrambles": lambda: sl.selection_leakage_test(sl.clean_screen, X, y, 30, bad), "sh.n_reps": lambda: sh.run_study("t", _bern, bad), "sh.n_jobs": lambda: sh.run_study("t", _bern, 5, 0, bad),
             "ia.horizon": lambda: ia.forecast_comparison(x ** 2, x[::-1] ** 2, bad)}
    with pytest.raises((D.InferenceError, ValueError)):
        calls[call]()


@pytest.mark.xfail(strict=True, reason="D6: seed=None and seed=True are accepted by the seeded entry points (None draws OS entropy, so 'deterministic given the seed' silently fails)")
def test_pin_seed_none_is_refused():
    L = np.random.default_rng(0).standard_normal((60, 3)) ** 2
    with pytest.raises((D.InferenceError, ValueError)):
        M.model_confidence_set(L, n_boot=50, seed=None)
