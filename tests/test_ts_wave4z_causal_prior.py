"""Wave 4z: causal prior of local_level / local_linear_trend, causal filtered_std, estimate invariance to a shift (measured), Joseph form, degenerate Bai-Ng grids, strict q / n_factors, compute budgets.
Synthetic data only; oracle = tests/wave4w_dk_oracle.py (independent mpmath exact diffuse)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.econometrics.factor as FA
import src.econometrics.statespace as S
from src.webapp.api import ApiError
from src.webapp.tsresearch_api import TsResearchApi
from src.webapp.tsresearch_statespace import _simulate

sys.path.insert(0, str(Path(__file__).parent))
from test_verify_phase2_wave4v_statespace import make_series  # noqa: E402
from wave4w_dk_oracle import exact_diffuse  # noqa: E402

ROUTES = TsResearchApi().post_routes()
SS, DFM = "/api/tsresearch/statespace", "/api/tsresearch/dfm"


def _y(z):
    return z.loc[z.first_valid_index():z.last_valid_index()].to_numpy()


@pytest.mark.parametrize("ratio", [0.0, 1e3, 1e6])
def test_causal_local_level_equals_the_exact_diffuse_oracle_at_any_mean_over_sd(ratio):
    s = make_series(n=40, gaps=(10, 11, 25))
    z = s + ratio * float(s.std())
    r = S.local_level(z, causal=True)
    y = _y(z)
    sm, ll = exact_diffuse(y, [[1]], [1], r.params["sigma2_eps"], [[r.params["sigma2_eta"]]])
    assert np.abs(r.smoothed["level"].to_numpy() - np.array(sm)[:, 0]).max() < 1e-6 * float(np.nanstd(y))
    assert abs(r.loglik - ll) < 1e-5                                    # same likelihood as the default and the exact diffuse one to O(1/kappa): the diffuse prior makes the prior mean irrelevant


@pytest.mark.parametrize("fn", [S.local_level, S.local_linear_trend])
@pytest.mark.parametrize("kind", ["noise", "huge", "constant", "nan_block"])
def test_causal_prior_filtered_path_is_bitwise_prefix_equal_with_the_model_held_fixed(fn, kind):
    s = make_series(n=120, gaps=(30, 31))
    r = fn(s, causal=True)
    y = _y(s).copy()
    y2 = y.copy()
    y2[61:] = {"noise": 7.0 * np.random.default_rng(1).standard_normal(len(y) - 61), "huge": 1e9, "constant": 3.0, "nan_block": np.nan}[kind]
    assert np.array_equal(r.model.filter(y).filtered_state[:61], r.model.filter(y2).filtered_state[:61])


def test_the_default_prior_is_not_strictly_causal_documented_and_the_causal_prior_is():
    s = make_series(n=100)
    y = s.to_numpy().copy()
    y2 = y.copy()
    y2[50:] += 1e6
    r = S.local_level(s, causal=True)
    assert np.array_equal(r.model.filter(y).filtered_state[:50], r.model.filter(y2).filtered_state[:50])                 # model held fixed: bitwise prefix-equal
    a = S.local_level(s, causal=False)
    m = a.model
    m2 = S.StateSpace(m.T, m.Z, m.H, m.Q, a0=[float(y2.mean())], P0=[[1e7 * float(y2.std()) ** 2]])          # the SAME fitted variances, the default prior recomputed from the rewritten sample
    assert abs(m.filter(y).filtered_state[0, 0] - m2.filter(y).filtered_state[0, 0]) > 1e-9                   # whole-sample centring: an early filtered level moves (5e-8 here; 6e-3 on the verifier series with a smaller rewritten sd), the causal prior below does not
    c = S.local_level(s, causal=True)
    mc = c.model
    mc2 = S.StateSpace(mc.T, mc.Z, mc.H, mc.Q, a0=[float(y[0])], P0=mc.P0)                                      # the causal prior recomputed from the rewritten sample: first observation unchanged
    assert np.array_equal(mc.filter(y).filtered_state, mc2.filter(y).filtered_state)


def test_fitted_variances_are_invariant_to_a_shift_to_the_stated_tolerance_after_the_optimiser_polish():
    """Measured (seed 404, n 60, two interior gaps, shift 1e5 sd): local level variances agree to 2e-8 relative (before the polish: sigma2_eta 2.6e-3); trend: sigma2_eps and sigma2_level agree to 1e-3 relative or better (measured 1e-6 to 5e-4 depending on the polish budget)."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_verify_phase2_wave4y_oracle import series
    s = series(404, n=60, gaps=(20, 21))
    for causal in (False, True):
        a, b = S.local_level(s, causal=causal), S.local_level(s + 1e5 * float(s.std()), causal=causal)
        for k in a.params:
            assert b.params[k] == pytest.approx(a.params[k], rel=1e-5), (causal, k)
        assert b.loglik == pytest.approx(a.loglik, abs=1e-6)
        a, b = S.local_linear_trend(s, causal=causal), S.local_linear_trend(s + 1e5 * float(s.std()), causal=causal)
        assert b.params["sigma2_eps"] == pytest.approx(a.params["sigma2_eps"], rel=1e-3) and b.params["sigma2_level"] == pytest.approx(a.params["sigma2_level"], rel=2e-3)
        assert abs(b.params["sigma2_slope"] - a.params["sigma2_slope"]) < 1e-3 * a.params["sigma2_eps"]      # slope variance sits at the boundary: compare absolutely
        assert b.loglik == pytest.approx(a.loglik, abs=1e-5)


def test_joseph_form_keeps_filtered_covariances_non_negative_under_a_1e9_rewrite_and_filtered_std_is_causal_and_finite():
    df, _ = _simulate("time_varying_regression", 260, 21)
    base = S.time_varying_regression(df["y"], df[["x"]], q=0.05, fit_q=False, causal_init=True)
    d2 = df.copy()
    d2.iloc[131:, 0] = 1e9
    r = S.time_varying_regression(d2["y"], d2[["x"]], q=0.05, fit_q=False, causal_init=True)
    assert np.array_equal(base["filtered_std"].iloc[:131].to_numpy(), r["filtered_std"].iloc[:131].to_numpy())
    assert np.isfinite(r["filtered_std"].to_numpy()).all() and np.isfinite(base["filtered_std"].to_numpy()).all()
    m = S.StateSpace(np.eye(2), np.ones((1, 2)), [[1.0]], np.eye(2) * 1e-4, P0=np.eye(2) * 1e12)
    f = m.filter(np.r_[0.0, 1e9, np.zeros(50), 1e12])
    assert (np.einsum("tii->ti", f.filtered_cov) >= -1e-9 * np.abs(np.einsum("tii->ti", f.filtered_cov)).max()).all()


def test_filtered_sd_guard_raises_a_typed_error_not_nan_for_a_materially_negative_variance():
    cov = np.zeros((3, 2, 2))
    cov[1] = np.diag([1.0, -0.5])
    with pytest.raises(ValueError):
        S._filtered_sd(cov)
    assert np.isfinite(S._filtered_sd(np.array([np.diag([1.0, -1e-15])]))).all()


# ------------------------------------------------------------------------------------------------------------------------------------------ DFM grid
def test_bai_ng_refuses_k_max_at_or_above_the_panel_width_and_returns_only_finite_valid_k():
    rng = np.random.default_rng(0)
    D = pd.DataFrame(rng.standard_normal((60, 6)), index=pd.bdate_range("2000-01-03", periods=60))
    with pytest.raises(ValueError):
        FA.bai_ng_criteria(D, 6)
    with pytest.raises(ValueError):
        FA.bai_ng_criteria(D.iloc[:5], 5)
    t = FA.bai_ng_criteria(D, 5)
    assert list(t.index) == [1, 2, 3, 4, 5] and np.isfinite(t[["ic1", "ic2", "ic3"]].to_numpy()).all()


def test_dfm_route_refuses_degenerate_grids_and_null_n_factors_and_bounds_the_compute():
    for bad in ({"n_series": 10, "n": 80, "kmax": 10}, {"n_factors": None}, {"n_factors": "3"}, {"n_series": 200, "n": 600, "replications": 50}, {"n_series": 100, "n": 200},
                {"n_series": 300, "n": 600}, {"n_series": 80, "n": 300}):
        with pytest.raises(ApiError):
            ROUTES[DFM]({"n_series": 30, "n": 100, **bad} if "n_series" not in bad else bad)
    with pytest.raises(ApiError):
        ROUTES[DFM]({"n_series": 12, "n": 80, "kmax": 8, "n_factors": 12})
    r = ROUTES[DFM]({"n_series": 10, "n": 80, "kmax": 5})
    assert all(v < 10 for v in r["selected"].values()) and all(np.isfinite([row["ic1"], row["ic2"], row["ic3"]]).all() for row in r["bai_ng"])


# --------------------------------------------------------------------------------------------------------------------------------- statespace route
def test_statespace_route_null_or_nonnumeric_q_is_refused_and_absent_q_still_means_estimate():
    for bad in (None, "abc", "0.1", True, float("nan")):
        with pytest.raises(ApiError):
            ROUTES[SS]({"model": "kalman_hedge_ratio", "n": 100, "q": bad})
    r = ROUTES[SS]({"model": "kalman_hedge_ratio", "n": 100})
    assert r["q_fixed"] is False and r["causal"]["filtered"] is False


def test_statespace_route_causal_flag_prior_note_and_default():
    d = ROUTES[SS]({"model": "local_level", "n": 120, "seed": 2})
    assert d["causal"]["filtered"] is True and d["causal"]["prior_causal"] is True and "FIRST observation" in d["causal"]["prior_used"]
    w = ROUTES[SS]({"model": "local_level", "n": 120, "seed": 2, "causal": False})
    assert w["causal"]["filtered"] is False and w["causal"]["prior_causal"] is False and "WHOLE-sample" in w["causal"]["prior_used"]
    for bad in ({"model": "kalman_hedge_ratio", "causal": True}, {"model": "local_level", "causal": "true"}, {"model": "local_level", "causal": None}):
        with pytest.raises(ApiError):
            ROUTES[SS]({"n": 100, **bad})
    assert "Exactly invariant" not in d["shift_note"] and "optimiser tolerance" in d["shift_note"]


def test_statespace_route_compute_budget_is_a_typed_refusal():
    with pytest.raises(ApiError):
        ROUTES[SS]({"model": "kalman_hedge_ratio", "n": 601})
    with pytest.raises(ApiError):
        ROUTES[SS]({"model": "local_linear_trend", "n": 601})
    r = ROUTES[SS]({"model": "kalman_hedge_ratio", "n": 601, "q": 0.02})                 # a fixed q is one pass of the filter: no ML budget applies
    assert r["q_fixed"] is True


def test_the_two_routes_have_licence_gate_classes():
    from src.dataplatform import gate as licence_gate
    from src.dataplatform import route_classes
    for r in (SS, DFM):
        assert route_classes.ROUTE_TABLE[r][0] == "none" and route_classes.ROUTE_TABLE[r][1]
    assert licence_gate.startup_offenders(list(ROUTES)) == []


def test_dfm_n_factors_explicit_null_is_refused_and_absent_means_criterion_choice():
    """Replaces test_verify_phase2_wave4y_causal_api.py::test_dfm_n_factors_explicit_null_means_criterion_choice_documented_not_an_error (retired in tests/retired_wave4z.txt): premise changed by the owner-side
    instruction that a mistyped / null 'Fitted factors' must never silently become the criterion's choice. The same request without the key keeps the old meaning."""
    with pytest.raises(ApiError):
        ROUTES[DFM]({"n_series": 20, "n": 100, "n_factors": None, "seed": 1})
    rep = ROUTES[DFM]({"n_series": 20, "n": 100, "seed": 1})
    assert rep["n_factors_fitted"] == rep["n_factors_selected_by_criterion"]
