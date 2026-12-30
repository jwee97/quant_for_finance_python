"""Wave 4w: INDEPENDENT verification of P29.2.02 (state-space after Wave 4h), P29.1.02 (fair protocol), P29.4.01 (dynamic factor / Bai-Ng).

Oracles written here, none of them production code and none of them statsmodels:
  * ``tests/wave4w_dk_oracle.py``: BATCH exact-diffuse Gaussian conditioning in 70-digit mpmath (joint covariance of the observed values, prior variance 1e40, no Kalman recursion),
    giving the exact diffuse smoothed states and the exact diffuse log-likelihood;
  * a hand-coded numpy causal filter for the hedge ratio, a hand-coded SVD/eigenvalue Bai-Ng.
Synthetic data only, no network."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import subspace_angles

import src.econometrics.statespace as S
import src.econometrics.factor as FA

sys.path.insert(0, str(Path(__file__).parent))
from test_verify_phase2_wave4v_statespace import make_series  # noqa: E402
from wave4w_dk_oracle import exact_diffuse  # noqa: E402

LLT_T = [[1, 1], [0, 1]]


def _y(z):
    return z.loc[z.first_valid_index():z.last_valid_index()].to_numpy()


# ----------------------------------------------------------------------------------------------------------- exact diffuse oracle
@pytest.mark.parametrize("gaps", [(), (10, 11, 25)])
@pytest.mark.parametrize("c,off_ratio", [(1.0, 0.0), (1e-6, 0.0), (1e-3, 0.0), (1e3, 0.0), (1e6, 0.0), (1.0, 100.0)])
def test_local_level_equals_the_exact_diffuse_batch_oracle_over_scales_and_moderate_shifts(gaps, c, off_ratio):
    s = make_series(n=40, gaps=gaps)
    z = s * c + off_ratio * float(s.std()) * c
    r = S.local_level(z)
    y = _y(z)
    sm, ll = exact_diffuse(y, [[1]], [1], r.params["sigma2_eps"], [[r.params["sigma2_eta"]]])
    sd = float(np.nanstd(y))
    tol = 1e-6 if off_ratio == 0 else 1e-4                                      # envelope: float64 cancellation grows with (mean/sd)^2 (see the pin below)
    assert np.abs(r.smoothed["level"].to_numpy() - np.array(sm)[:, 0]).max() < tol * sd
    assert abs(r.loglik - ll) < (1e-5 if off_ratio == 0 else 1e-3)


@pytest.mark.parametrize("gaps", [(), (10, 11, 25), (0,)])
@pytest.mark.parametrize("c,off_ratio", [(1.0, 0.0), (1e-6, 0.0), (1e6, 0.0), (1.0, 100.0)])
def test_local_linear_trend_equals_the_exact_diffuse_batch_oracle(gaps, c, off_ratio):
    s = make_series(n=40, gaps=gaps)
    z = s * c + off_ratio * float(s.std()) * c
    r = S.local_linear_trend(z)
    y = _y(z)
    p = r.params
    sm, ll = exact_diffuse(y, LLT_T, [1, 0], p["sigma2_eps"], [[p["sigma2_level"], 0], [0, p["sigma2_slope"]]])
    sm = np.array(sm)
    tol = 1e-6 if off_ratio == 0 else 1e-4
    assert np.abs(r.smoothed["level"].to_numpy() - sm[:, 0]).max() < tol * float(np.nanstd(y))
    assert np.abs(r.smoothed["slope"].to_numpy() - sm[:, 1]).max() < 10 * tol * (np.abs(sm[:, 1]).max() + 1e-300)
    assert abs(r.loglik - ll) < (1e-4 if off_ratio == 0 else 1e-2)


def test_gap_inside_the_diffuse_window_smoother_is_still_exact_but_the_likelihood_is_not_the_exact_diffuse_one_documented_limit():
    s = make_series(n=40, gaps=(1, 2, 3))
    r = S.local_linear_trend(s)
    y = _y(s)
    p = r.params
    sm, ll = exact_diffuse(y, LLT_T, [1, 0], p["sigma2_eps"], [[p["sigma2_level"], 0], [0, p["sigma2_slope"]]])
    assert np.abs(r.smoothed["level"].to_numpy() - np.array(sm)[:, 0]).max() < 1e-6 * float(y[np.isfinite(y)].std())
    assert abs(r.loglik - ll) > 1.0                  # the burn is the first k TIME steps, so the unresolved diffuse directions leave prior terms in the sum (documented in the row's limitations)


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 (shift invariance is not accurate for a large mean-to-sd ratio): the row and the docstring claim local_level / local_linear_trend are invariant to shifting y 'to order 1e-7' because the level prior is "
                   "N(0, 1e7 (sd^2 + mean^2)). In float64 the filter then carries P0/H of about 1e7 (1 + (mean/sd)^2): catastrophic cancellation in P - K Z P. Against the exact diffuse batch oracle (mpmath, kappa 1e40) the smoothed level is off by "
                   "6.8e-5 to 1e-3 sd at mean/sd = 1e3 (series dependent), 7e-4 at 3e3, 1.5e-2 at 1e4 and 4.4e-2 sd at 3e4 (log-likelihood off by 0.58 at 3e4), against a documented 1e-7 and the 1e-3 sd the Wave 4h tests use. "
                   "Fix: filter the CENTRED series in the final model and add the mean back (a0 = mean already has no cost). Fails under --runxfail.")
def test_pin_local_level_shift_invariance_holds_for_a_large_mean_to_sd_ratio():
    s = make_series(n=40, gaps=(10, 11, 25))
    z = s + 3e4 * float(s.std())
    r = S.local_level(z)
    y = _y(z)
    sm, ll = exact_diffuse(y, [[1]], [1], r.params["sigma2_eps"], [[r.params["sigma2_eta"]]])
    assert np.abs(r.smoothed["level"].to_numpy() - np.array(sm)[:, 0]).max() < 1e-3 * float(np.nanstd(y))
    assert abs(r.loglik - ll) < 1e-3


@pytest.mark.parametrize("ratio", [10.0, 100.0])
def test_shift_error_bound_documented_measured_up_to_mean_over_sd_100(ratio):
    """Recorded accuracy envelope: up to a mean/sd ratio of 100 the smoothed level agrees with the exact diffuse answer to 1e-4 sd (6.8e-5 sd at 1e3 on one series, 1e-3 sd on another)."""
    s = make_series(n=40, gaps=(10, 11, 25))
    z = s + ratio * float(s.std())
    r = S.local_level(z)
    y = _y(z)
    sm, _ = exact_diffuse(y, [[1]], [1], r.params["sigma2_eps"], [[r.params["sigma2_eta"]]])
    assert np.abs(r.smoothed["level"].to_numpy() - np.array(sm)[:, 0]).max() < 1e-4 * float(np.nanstd(y))


def test_statsmodels_default_tolerance_oracle_defect_at_scale_1e_6_is_real_and_production_is_the_accurate_one():
    """Judges the retirement of the 4v pin: at scale 1e-6 statsmodels with its default ssm.tolerance misjudges the diffuse period; the exact batch oracle sides with production."""
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    s = make_series(gaps=(30, 31, 100))
    z = s * 1e-6
    r = S.local_level(z)
    p = [r.params["sigma2_eps"], r.params["sigma2_eta"]]
    m = UnobservedComponents(z.to_numpy(), "llevel")
    m.ssm.initialize_diffuse()
    default = m.smooth(p).smoothed_state[0]
    m2 = UnobservedComponents(z.to_numpy(), "llevel")
    m2.ssm.initialize_diffuse()
    m2.ssm.tolerance = 1e-40
    tight = m2.smooth(p).smoothed_state[0]
    sd = float(z.std())
    assert np.abs(default - tight).max() > 1e-2 * sd                                    # the default-tolerance oracle is itself wrong at this scale
    rr = S.local_level(make_series(n=60, gaps=(30, 31)) * 1e-6)
    sm, _ = exact_diffuse(_y(make_series(n=60, gaps=(30, 31)) * 1e-6), [[1]], [1], rr.params["sigma2_eps"], [[rr.params["sigma2_eta"]]])
    assert np.abs(rr.smoothed["level"].to_numpy() - np.array(sm)[:, 0]).max() < 1e-6 * float(np.nanstd(_y(make_series(n=60, gaps=(30, 31)) * 1e-6)))
    # the 4h replacement oracle (tolerance 1e-40) agrees with production as well
    assert np.abs(r.smoothed["level"].to_numpy() - tight).max() < 1e-3 * sd


# ---------------------------------------------------------------------------------------------------------------- hedge-ratio causality
def _pair(n=320, seed=0, beta=1.5):
    rng = np.random.default_rng(seed)
    x = pd.Series(np.cumsum(rng.normal(0, 1, n)) + 40, index=pd.date_range("2016-01-01", periods=n))
    b = beta + np.cumsum(rng.normal(0, 0.01, n))
    y = pd.Series(2.0 + b * x.to_numpy() + rng.normal(0, 1, n), index=x.index)
    return y, x


@pytest.mark.parametrize("kind", ["noise", "huge", "constant", "nan_block"])
def test_hedge_ratio_fixed_q_every_output_is_blind_to_rewrites_after_the_cut_at_many_cuts(kind):
    y, x = _pair(seed=3)
    rng = np.random.default_rng(11)
    base = S.kalman_hedge_ratio(y, x, q=0.02)
    for cut in (8, 20, 50, 97, 150, 233, 318):
        y2, x2 = y.copy(), x.copy()
        m = len(y) - cut - 1
        if kind == "noise":
            y2.iloc[cut + 1:], x2.iloc[cut + 1:] = rng.normal(0, 40, m), rng.normal(0, 40, m)
        elif kind == "huge":
            y2.iloc[cut + 1:], x2.iloc[cut + 1:] = 1e9 * rng.standard_normal(m), -1e7 * rng.random(m)
        elif kind == "constant":
            y2.iloc[cut + 1:], x2.iloc[cut + 1:] = 5.0, 5.0
        else:
            y2.iloc[cut + 1:] = np.nan
        alt = S.kalman_hedge_ratio(y2, x2, q=0.02)
        for key in ("beta", "alpha", "spread", "zscore"):
            a, b = base[key].iloc[:cut + 1].to_numpy(), alt[key].reindex(base[key].index).iloc[:cut + 1].to_numpy()
            assert np.array_equal(a, b, equal_nan=True), (key, cut, kind)


def test_hedge_ratio_fixed_q_equals_an_independent_hand_filter_including_the_expanding_zscore():
    y, x = _pair(n=260, seed=21)
    q = 0.03
    out = S.kalman_hedge_ratio(y, x, q=q)
    n, k = len(y), 2
    Z = np.column_stack([np.ones(n), x.to_numpy()])
    b, P = np.zeros(k), np.eye(k) * 1e6
    bs, vs, Fs = [], [], []
    for t in range(n):
        Pp = P + (np.eye(k) * q * q if t > 0 else 0)
        z = Z[t]
        F = z @ Pp @ z + 1.0
        v = y.iloc[t] - z @ b
        K = Pp @ z / F
        b = b + K * v
        P = Pp - np.outer(K, z @ Pp)
        bs.append(b.copy()); vs.append(v); Fs.append(F)
    bs, vs, Fs = np.array(bs), np.array(vs), np.array(Fs)
    assert np.allclose(out["alpha"].to_numpy(), bs[:, 0], atol=1e-8) and np.allclose(out["beta"].to_numpy(), bs[:, 1], atol=1e-8)
    ratio = vs ** 2 / Fs
    z = np.full(n, np.nan)
    for t in range(n):
        if t >= k + 5:                                                      # expanding variance of the innovations BEFORE t, needs k + 5 of them
            z[t] = vs[t] / np.sqrt(Fs[t] * ratio[:t].mean())
    assert np.allclose(out["zscore"].to_numpy(), z, atol=1e-8, equal_nan=True)
    prev = np.r_[np.nan, bs[:-1, 0]], np.r_[np.nan, bs[:-1, 1]]
    assert np.allclose(out["spread"].to_numpy(), y.to_numpy() - prev[0] - prev[1] * x.to_numpy(), atol=1e-8, equal_nan=True)
    assert abs(out["beta"].iloc[-1] - 1.5) < 0.35


def test_time_varying_regression_two_regressors_fixed_q_causal_init_is_prefix_equal_and_default_is_not():
    rng = np.random.default_rng(5)
    n = 200
    idx = pd.date_range("2019-01-01", periods=n)
    X = pd.DataFrame(rng.normal(size=(n, 2)), index=idx, columns=["a", "b"])
    y = pd.Series(0.5 + X.a * 1.0 - 0.7 * X.b + rng.normal(0, 0.5, n), index=idx)
    y2, X2 = y.copy(), X.copy()
    y2.iloc[120:] += rng.normal(0, 30, n - 120)
    X2.iloc[120:] *= 7.0
    a = S.time_varying_regression(y, X, q=0.05, fit_q=False, causal_init=True)
    b = S.time_varying_regression(y2, X2, q=0.05, fit_q=False, causal_init=True)
    assert np.array_equal(a["filtered"].iloc[:120].to_numpy(), b["filtered"].iloc[:120].to_numpy())
    assert np.array_equal(a["standardised_errors"].iloc[:120].to_numpy(), b["standardised_errors"].iloc[:120].to_numpy(), equal_nan=True)
    assert not np.array_equal(a["smoothed"].iloc[:120].to_numpy(), b["smoothed"].iloc[:120].to_numpy())     # negative control: the smoother does use the future
    c = S.time_varying_regression(y, X, q=0.05, fit_q=False)
    d = S.time_varying_regression(y2, X2, q=0.05, fit_q=False)
    assert not np.array_equal(c["filtered"].iloc[:120].to_numpy(), d["filtered"].iloc[:120].to_numpy())     # default causal_init=False keeps the documented full-sample moments (non-vacuous test)


def test_refit_on_prefix_equals_the_prefix_fit_and_ignores_every_later_observation():
    y, x = _pair(n=240, seed=8)
    origins = [y.index[i] for i in (100, 140, 199)]
    for q in (None, 0.02):
        rp = S.refit_on_prefix(y, x, origins, q=q)
        for o in origins:
            h = S.kalman_hedge_ratio(y.loc[:o], x.loc[:o], q=q)
            assert rp.loc[o, "beta"] == float(h["beta"].iloc[-1]) and rp.loc[o, "alpha"] == float(h["alpha"].iloc[-1]) and rp.loc[o, "q"] == float(h["q"])
        y2, x2 = y.copy(), x.copy()
        rng = np.random.default_rng(1)
        y2.iloc[200:] = rng.normal(0, 99, 40); x2.iloc[200:] = rng.normal(0, 99, 40)
        assert np.array_equal(rp.to_numpy(), S.refit_on_prefix(y2, x2, origins, q=q).to_numpy())
    leak = np.abs(S.kalman_hedge_ratio(y, x)["beta"].iloc[:199] - S.kalman_hedge_ratio(y.where(y.index < y.index[200], 0.0), x)["beta"].iloc[:199]).max()
    assert leak > 0                                                         # q=None whole-sample path is non-causal in its hyper-parameters (documented), non-vacuous control


def test_causal_init_with_q_none_still_leaks_through_ml_hyperparameters_documented():
    y, x = _pair(n=220, seed=2)
    y2, x2 = y.copy(), x.copy()
    y2.iloc[150:] = np.random.default_rng(3).normal(0, 25, 70)
    a, b = S.kalman_hedge_ratio(y, x), S.kalman_hedge_ratio(y2, x2)
    assert not np.array_equal(a["beta"].iloc[:150].to_numpy(), b["beta"].iloc[:150].to_numpy())


# ---------------------------------------------------------------------------------------------------------------------- P29.1.02
from src.benchmarks import policy as BP  # noqa: E402


@pytest.mark.xfail(strict=True, reason="PIN P29.1.02: the acceptance criterion requires the protocol to be 'registered as a task-family entry in the benchmark policy registry (eligible baselines: random walk, drift, AR(p) by BIC, HAR for volatility; "
                   "metrics CRPS/pinball/QLIKE; DM/MCS inference)'. src/benchmarks/policy.py registers no time-series forecast task family (owner decision pending, docs/phase_ii/ts_forecast_policy_proposal.md), so a formal fair-protocol run "
                   "is never promotion eligible. Fails under --runxfail until the owner decides and the policy is registered.")
def test_pin_a_time_series_forecast_task_family_is_registered_in_the_benchmark_policy_registry():
    ids = [i.lower() for i in BP.POLICIES]
    fams = [p.task_family.lower() for p in BP.POLICIES.values()]
    assert any(i.startswith(("ts.forecast", "ts_forecast")) for i in ids) or any(f in ("ts_distributional_forecast",) or "time-series forecast" in f or "time series forecast" in f for f in fams), ids


def _hist(n=1400, seed=0):
    from src.forecast.base import History
    rng = np.random.default_rng(seed)
    return History(100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01)), pd.bdate_range("2014-01-01", periods=n))


def test_fair_protocol_state_identical_origins_fail_closed_without_baselines_exploratory_stamp_and_never_promotion_eligible():
    from src.forecast import evaluate as ev
    from src.forecast.ts_baselines import ARBic
    h = _hist()
    kw = dict(horizon=5, n_origins=8, step=6, n_paths=40, refit_days=63)
    with pytest.raises(ev.ProtocolError):
        ev.evaluate_fair(h, {"ar": ARBic()}, baselines={}, tier="formal", **kw)
    r = ev.evaluate_fair(h, {"ar": ARBic()}, baselines=ev.default_baselines(), tier="formal", **kw)
    assert r["loss"].shape == (8, len(r["models"])) and {"ar"} <= set(r["models"])
    assert r["status"]["promotion_eligible"] is False and r["status"]["promotion_blockers"]
    e = ev.evaluate_fair(h, {"ar": ARBic()}, tier="exploratory", **kw)
    assert "UNVALIDATED" in e["status"]["label"].upper() or "unvalidated" in str(e["status"]["validation_status"]).lower()
    assert r["origins"] == e["origins"]
    with pytest.raises(ev.ProtocolError, match="purge/embargo enforced"):
        ev.evaluate_fair(h, {"ar": ARBic()}, baselines=ev.default_baselines(), step=4, purge_embargo=0, horizon=5, n_origins=8, n_paths=40)
    o = ev.evaluate_fair(h, {"ar": ARBic()}, baselines=ev.default_baselines(), horizon=5, n_origins=8, step=4, n_paths=40)
    assert o["overlapping_targets"] is True and o["purge_embargo"] is None            # the default stays overlapping (opt-in purge), recorded


# ---------------------------------------------------------------------------------------------------------------------- P29.4.01
def _panel(N, T, r, rng, rho=0.5):
    f = np.zeros((T + 50, r))
    e = rng.standard_normal((T + 50, r))
    for t in range(1, T + 50):
        f[t] = rho * f[t - 1] + e[t]
    f = f[50:]
    L = rng.standard_normal((N, r))
    return f, L, f @ L.T + rng.standard_normal((T, N))


def _oracle_ic(X, kmax=8):
    Z = (X - X.mean(0)) / X.std(0, ddof=1)
    T, N = Z.shape
    ev = np.sort(np.linalg.eigvalsh(Z @ Z.T))[::-1]
    out = []
    C2 = min(N, T)
    for k in range(1, kmax + 1):
        V = ev[k:].sum() / (N * T)
        out.append((np.log(V) + k * (N + T) / (N * T) * np.log(N * T / (N + T)), np.log(V) + k * (N + T) / (N * T) * np.log(C2), np.log(V) + k * np.log(C2) / C2))
    return np.array(out)


def test_bai_ng_equals_hand_coded_eigenvalue_oracle_on_30_panels():
    rng = np.random.default_rng(777)
    for _ in range(30):
        _, _, X = _panel(int(rng.integers(30, 120)), int(rng.integers(60, 220)), int(rng.integers(1, 5)), rng)
        t = FA.bai_ng_criteria(pd.DataFrame(X, index=pd.date_range("2000", periods=len(X))))
        assert np.allclose(t[["ic1", "ic2", "ic3"]].to_numpy(), _oracle_ic(X), atol=1e-10)


@pytest.mark.parametrize("N,T,r,seed", [(100, 200, 3, 41), (200, 200, 3, 42), (100, 200, 1, 43), (300, 300, 3, 44)])
def test_ic1_and_ic2_select_the_planted_r_in_at_least_95_percent_of_200_replications(N, T, r, seed):
    rng = np.random.default_rng(seed)
    hit = np.zeros(2)
    for _ in range(200):
        _, _, X = _panel(N, T, r, rng)
        o = _oracle_ic(X)
        hit += (o.argmin(0)[:2] + 1) == r
    assert (hit / 200 >= 0.95).all(), hit / 200


def test_ic3_reaches_95_percent_only_for_large_panels_measured():
    """IC3 measured at my seeds (200 replications, r = 3, AR(0.5) factors): N=T=200 -> 0.35, N=T=300 -> 0.895, N=T=400 -> 1.000."""
    res = {}
    for N in (200, 400):
        rng = np.random.default_rng(1000 + N)
        res[N] = np.mean([(_oracle_ic(_panel(N, N, 3, rng)[2]).argmin(0)[2] + 1) == 3 for _ in range(200)])
    assert res[200] < 0.95 and res[400] >= 0.95, res


@pytest.mark.xfail(strict=True, reason="PIN P29.4.01: at N = T = 200 with r = 3 (IC1 and IC2 both 1.00) the third Bai-Ng criterion IC3, returned on equal footing by bai_ng_criteria and accepted by select_n_factors, selects the planted r in 0.35 of 200 "
                   "replications (my seeds), so 'Bai-Ng IC selects the true r in at least 95 percent of 200 replications' is not met by every criterion the module offers at a panel size where IC1/IC2 are perfect. "
                   "It is met by IC3 only at N = T >= 400. Fails under --runxfail.")
def test_pin_ic3_selects_the_planted_r_at_n_t_200():
    rng = np.random.default_rng(1200)
    hit = np.mean([FA.select_n_factors(pd.DataFrame(_panel(200, 200, 3, rng)[2], index=pd.date_range("2000", periods=200)), 8, "ic3") == 3 for _ in range(200)])
    assert hit >= 0.95, hit


def test_factor_space_angle_to_the_truth_shrinks_with_n_and_t_through_the_production_filter():
    means = []
    for N, T in ((15, 40), (50, 120), (150, 300)):
        a = []
        for s in range(15):
            f, _, X = _panel(N, T, 2, np.random.default_rng(300 + s))
            m = FA.fit_dynamic_factor(pd.DataFrame(X, index=pd.date_range("2000", periods=T)), 2, 1)
            a.append(np.degrees(subspace_angles(f, m.pca_factors.to_numpy()).max()))
        means.append(np.mean(a))
    assert means[0] > means[1] > means[2], means


def test_ragged_edge_mcar_reproduces_dense_estimates_up_to_the_documented_loss_and_nowcast_is_causal():
    """Documented loss (docs/phase_ii/ts_econometrics_dossier.md): 10 percent MCAR keeps the factor space within 8 degrees of the dense fit and the common component correlated > 0.9 with the truth."""
    N, T = 60, 220
    f, L, X = _panel(N, T, 2, np.random.default_rng(90))
    idx = pd.date_range("2000", periods=T)
    D = pd.DataFrame(X, index=idx)
    mask = np.random.default_rng(91).random(X.shape) < 0.10
    M = D.mask(mask)
    d, m = FA.fit_dynamic_factor(D, 2, 1), FA.fit_dynamic_factor(M, 2, 1)
    assert np.degrees(subspace_angles(d.smoothed_factors.to_numpy(), m.smoothed_factors.to_numpy()).max()) < 8.0
    truth = f @ L.T
    assert np.corrcoef(m.common_component().to_numpy()[mask], truth[mask])[0, 1] > 0.9
    # the loss is monotone in the missing share: no free lunch
    err = {}
    for frac in (0.0, 0.1, 0.3):
        mk = np.random.default_rng(92).random(X.shape) < frac
        r = FA.fit_dynamic_factor(D.mask(mk), 2, 1)
        err[frac] = np.linalg.norm(r.common_component().to_numpy() - truth)
    assert err[0.0] <= err[0.1] * 1.02 and err[0.1] < err[0.3] * 1.02
    # causality of the nowcast: with the fitted model held fixed the filtered states up to the cut ignore a rewritten future
    z = ((M - d.mean) / d.std).to_numpy()
    cut = 150
    z2 = z.copy()
    z2[cut + 1:] = 1e3 * np.random.default_rng(0).standard_normal(z2[cut + 1:].shape)
    fa, fb = d.model.filter(z), d.model.filter(z2)
    assert np.array_equal(fa.filtered_state[:cut + 1], fb.filtered_state[:cut + 1])
    sa, sb = d.model.smooth(z)["smoothed_state"], d.model.smooth(z2)["smoothed_state"]
    assert not np.allclose(sa[:cut + 1], sb[:cut + 1])                                  # negative control: the smoother leaks the future


# ------------------------------------------------------------------------------------------- judging the Wave 4h retirements (stricter replacements)
def _uc_known(y, kappa):
    from statsmodels.tsa.statespace.structural import UnobservedComponents
    mu, sd = float(np.nanmean(y)), float(np.nanstd(y))
    m = UnobservedComponents(y, "lltrend")
    m.initialize_known(np.zeros(2), np.diag([kappa * (sd ** 2 + mu ** 2), kappa * sd ** 2]))
    m.ssm.loglikelihood_burn = 2
    return m


def test_kappa_dependence_is_exactly_the_documented_limit_without_the_or_escape():
    """The 4h replacement of the kappa test accepts EITHER outcome; here each case is asserted exactly: gap at step 1 moves the likelihood by -0.5 ln 10 for kappa 1e6 -> 1e7, a gap at step 40 does not."""
    for gaps, expected in (((1,), -0.5 * np.log(10)), ((40,), 0.0)):
        s = make_series(gaps=gaps)
        y = s.to_numpy()
        r = S.local_linear_trend(s)
        p = [r.params["sigma2_eps"], r.params["sigma2_level"], r.params["sigma2_slope"]]
        a, b = _uc_known(y, 1e6).loglike(p), _uc_known(y, 1e7).loglike(p)
        assert abs((b - a) - expected) < 1e-5
        assert abs(r.loglik - b) < 1e-5


@pytest.mark.parametrize("gaps", [(), (20, 21, 22, 90), (1, 2, 3)])
def test_llt_multi_step_forecast_equals_statsmodels_at_the_production_prior(gaps):
    """The retired 4v LLT test also compared forecast(4); the 4h replacement dropped that assertion, restored here."""
    s = make_series(gaps=gaps)
    y = s.to_numpy()
    r = S.local_linear_trend(s)
    p = [r.params["sigma2_eps"], r.params["sigma2_level"], r.params["sigma2_slope"]]
    res = _uc_known(y, 1e7).smooth(p)
    assert np.allclose(r.forecast(4), res.forecast(4), atol=1e-3)


@pytest.mark.parametrize("fn", ["local_level", "local_linear_trend"])
def test_constant_and_numerically_constant_series_are_value_errors(fn):
    idx = pd.date_range("2020", periods=80)
    for v in (pd.Series(3.0, index=idx), pd.Series(1e6, index=idx), pd.Series(2.0, index=idx) + 1e-14 * np.arange(80)):
        with pytest.raises(ValueError):
            getattr(S, fn)(v)
