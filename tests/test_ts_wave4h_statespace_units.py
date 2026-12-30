"""Wave 4h: unit-invariant diffuse prior for local_level / local_linear_trend, causal kalman_hedge_ratio, consistent refusal of constant series.

The statsmodels oracle is evaluated with the production prior supplied explicitly (initialize_known), so any difference is not a prior-constant artefact."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.statespace.structural import UnobservedComponents

import src.econometrics.statespace as S

sys.path.insert(0, str(Path(__file__).parent))
from test_verify_phase2_wave4v_statespace import SCENARIOS, make_series  # noqa: E402


def _uc_llt(y, r):
    mu, sd = float(np.nanmean(y)), float(np.nanstd(y))
    m = UnobservedComponents(y, "lltrend")
    m.initialize_known(np.zeros(2), np.diag([1e7 * (sd ** 2 + mu ** 2), 1e7 * sd ** 2]))
    return m


@pytest.mark.parametrize("name", ["interior_runs", "half_missing", "gap_at_step_2", "long_run"])
def test_llt_gaps_equal_statsmodels_with_the_production_prior(name):
    s = make_series(**SCENARIOS[name])
    r = S.local_linear_trend(s)
    y = s.loc[s.first_valid_index():s.last_valid_index()].to_numpy()
    p = [r.params["sigma2_eps"], r.params["sigma2_level"], r.params["sigma2_slope"]]
    uc = _uc_llt(y, r)
    uc.ssm.loglikelihood_burn = 2                                                       # the burn is TIME steps (k_states)
    assert abs(r.loglik - uc.loglike(p)) < 1e-3
    res = uc.smooth(p)
    assert np.allclose(r.smoothed["level"], res.smoothed_state[0], atol=1e-3)
    assert np.allclose(r.smoothed["slope"], res.smoothed_state[1], atol=1e-3)
    assert np.allclose(r.filtered["level"], res.filtered_state[0], atol=1e-3)


def test_burn_in_counts_time_steps_with_the_production_prior():
    s = make_series(gaps=(1,))
    y = s.to_numpy()
    r = S.local_linear_trend(s)
    p = [r.params["sigma2_eps"], r.params["sigma2_level"], r.params["sigma2_slope"]]
    uc = _uc_llt(y, r)
    f = r.model.filter(y, 2)
    assert f.n_obs_used == len(y) - 2
    assert abs(f.loglik - uc.loglike(p)) < 1e-3
    assert r.model.filter(y, 0).loglik != pytest.approx(f.loglik, abs=1e-3)


@pytest.mark.parametrize("fn,spec", [("local_level", "llevel"), ("local_linear_trend", "lltrend")])
@pytest.mark.parametrize("c,off", [(1.0, 0.0), (100.0, 5000.0), (1e3, 0.0), (1e-6, 0.0), (7.3, -2e4)])
def test_rescaling_and_shifting_leaves_standardised_output_unchanged(fn, spec, c, off):
    s = make_series(gaps=(30, 31, 100))
    base = getattr(S, fn)(s)
    z = s * c + off
    r = getattr(S, fn)(z)
    sd = float(z.std())
    assert np.abs(r.smoothed["level"].to_numpy() - (base.smoothed["level"].to_numpy() * c + off)).max() < 1e-3 * sd
    assert np.allclose(r.params["sigma2_eps"] / c ** 2, base.params["sigma2_eps"], rtol=2e-2)
    # exact diffuse statsmodels oracle at the fitted parameters
    m = UnobservedComponents(z.to_numpy(), spec)
    m.ssm.initialize_diffuse()
    m.ssm.tolerance = 1e-40                                                              # the default 1e-19 treats variances of order 1e-12 as zero (oracle limit at scale 1e-6)
    p = list(r.params.values())
    assert np.abs(r.smoothed["level"].to_numpy() - m.smooth(p).smoothed_state[0]).max() < 1e-3 * sd


@pytest.mark.parametrize("fn", ["local_level", "local_linear_trend"])
def test_constant_series_raises_value_error(fn):
    with pytest.raises(ValueError):
        getattr(S, fn)(pd.Series(2.0, index=pd.date_range("2020", periods=100)))


def test_time_varying_regression_constant_response_is_value_error_or_finite():
    idx = pd.date_range("2020", periods=100)
    X = pd.DataFrame({"a": np.random.default_rng(0).normal(size=100)}, index=idx)
    try:
        r = S.time_varying_regression(pd.Series(1.0, index=idx), X)
    except ValueError:
        return
    assert np.isfinite(r["filtered"].to_numpy()).all()


def _pair(n=420, seed=11):
    rng = np.random.default_rng(seed)
    x = pd.Series(np.cumsum(rng.normal(0, 1, n)) + 50, index=pd.date_range("2018-01-01", periods=n))
    y = 3.0 + 1.5 * x + pd.Series(rng.normal(0, 1, n), index=x.index)
    return y, x


def test_hedge_ratio_with_supplied_q_is_exactly_causal():
    y, x = _pair()
    y2, x2 = y.copy(), x.copy()
    rng = np.random.default_rng(0)
    y2.iloc[300:] = rng.normal(0, 50, len(y) - 300)
    x2.iloc[300:] = rng.normal(0, 50, len(x) - 300)
    a, b = S.kalman_hedge_ratio(y, x, q=0.01), S.kalman_hedge_ratio(y2, x2, q=0.01)
    assert np.array_equal(a["beta"].iloc[:300].to_numpy(), b["beta"].iloc[:300].to_numpy())
    assert np.array_equal(a["alpha"].iloc[:300].to_numpy(), b["alpha"].iloc[:300].to_numpy())
    za, zb = a["zscore"].iloc[:300].to_numpy(), b["zscore"].iloc[:300].to_numpy()
    assert np.array_equal(za, zb, equal_nan=True)
    assert abs(a["beta"].iloc[250] - 1.5) < 0.1


def test_filtered_beta_with_supplied_q_equals_prefix_computation_at_every_cut():
    y, x = _pair(300)
    full = S.kalman_hedge_ratio(y, x, q=0.02)["beta"]
    for cut in (60, 150, 299):
        pre = S.kalman_hedge_ratio(y.iloc[:cut + 1], x.iloc[:cut + 1], q=0.02)["beta"]
        assert pre.iloc[-1] == full.iloc[cut]


def test_refit_on_prefix_removes_the_hyperparameter_leak():
    y, x = _pair(260)
    y2, x2 = y.copy(), x.copy()
    y2.iloc[200:] = np.random.default_rng(1).normal(0, 30, 60)
    x2.iloc[200:] = np.random.default_rng(2).normal(0, 30, 60)
    origins = [y.index[i] for i in (120, 160, 199)]
    a, b = S.refit_on_prefix(y, x, origins), S.refit_on_prefix(y2, x2, origins)
    assert np.array_equal(a.to_numpy(), b.to_numpy())
    leak = np.abs(S.kalman_hedge_ratio(y, x)["beta"].iloc[:200] - S.kalman_hedge_ratio(y2, x2)["beta"].iloc[:200]).max()
    assert leak > 0                                                                      # the ML-q path is documented as non-causal; refit_on_prefix is the legitimate one


def test_causal_init_regression_matches_hand_filter_for_fixed_q():
    rng = np.random.default_rng(4)
    n, q = 120, 0.05
    idx = pd.date_range("2020", periods=n)
    X = pd.DataFrame({"a": rng.normal(size=n)}, index=idx)
    y = pd.Series(1 + X.a.cumsum() * 0.01 + rng.normal(0, .3, n), index=idx)
    r = S.time_varying_regression(y, X, q=q, fit_q=False, causal_init=True)
    Z = np.column_stack([np.ones(n), X.a.to_numpy()])
    b, P = np.zeros(2), np.eye(2) * 1e6
    out = []
    for t in range(n):
        Pp = P if t == 0 else P + np.eye(2) * q ** 2
        z = Z[t]
        F = z @ Pp @ z + 1.0
        K = Pp @ z / F
        b = b + K * (y.iloc[t] - z @ b)
        P = Pp - np.outer(K, z) @ Pp
        out.append(b.copy())
    assert np.allclose(r["filtered"].to_numpy(), np.array(out), atol=1e-8)


def test_gap_inside_the_diffuse_window_likelihood_depends_on_the_prior_constant_documented_limit():
    """Unchanged limit: with an unresolved diffuse direction beyond the burn-in the likelihood moves with kappa by 0.5 log(kappa ratio) per direction (as in statsmodels)."""
    s = make_series(gaps=(1,))
    y = s.to_numpy()
    r = S.local_linear_trend(s)
    p = [r.params["sigma2_eps"], r.params["sigma2_level"], r.params["sigma2_slope"]]
    mu, sd = float(np.nanmean(y)), float(np.nanstd(y))
    lls = []
    for kappa in (1e6, 1e7):
        m = UnobservedComponents(y, "lltrend")
        m.initialize_known(np.zeros(2), np.diag([kappa * (sd ** 2 + mu ** 2), kappa * sd ** 2]))
        m.ssm.loglikelihood_burn = 2
        lls.append(m.loglike(p))
    assert abs((lls[1] - lls[0]) + 0.5 * np.log(10)) < 0.05 or abs(lls[1] - lls[0]) < 1e-3   # moves by -0.5 log 10 per unresolved direction, or is kappa-free here
    assert abs(r.loglik - lls[1]) < 1e-3
