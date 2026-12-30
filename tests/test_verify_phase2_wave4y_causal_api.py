"""Wave 4y: INDEPENDENT verification of the Wave 4x claims for P29.2.02 (state space / Kalman) and P29.4.01 (dynamic factor model): causality flags of the new routes are checked by real
prefix tests, hostile bodies, degenerate outputs. Synthetic data only, no network. The oracles are written here; none is production code.

Pins (strict xfail, fail under --runxfail) are named ``test_pin_*``."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import src.econometrics.factor as FA
import src.econometrics.statespace as S
from src.webapp.api import ApiError
from src.webapp.tsresearch_api import TsResearchApi
from src.webapp.tsresearch_statespace import _simulate
from tests.test_verify_phase2_wave4e_garch_exposure import live, post  # noqa: F401

sys.path.insert(0, str(Path(__file__).parent))

ROUTES = TsResearchApi().post_routes()
SS, DFM = "/api/tsresearch/statespace", "/api/tsresearch/dfm"
KINDS = ("noise", "huge", "constant", "nan_block")


def _rewrite(df: pd.DataFrame, cut: int, kind: str, seed: int = 0) -> pd.DataFrame:
    out = df.copy()
    rng = np.random.default_rng(seed)
    sl = slice(cut + 1, None)
    for c in out.columns:
        n = len(out) - cut - 1
        if kind == "noise":
            out.iloc[sl, out.columns.get_loc(c)] = 7.0 * rng.standard_normal(n)
        elif kind == "huge":
            out.iloc[sl, out.columns.get_loc(c)] = 1e9 * rng.standard_normal(n)
        elif kind == "constant":
            out.iloc[sl, out.columns.get_loc(c)] = 3.0
        else:
            out.iloc[sl, out.columns.get_loc(c)] = np.nan
    return out


# ------------------------------------------------------------------------------------------------------ causal flags are TRUE (fixed q): bitwise prefix tests
@pytest.mark.parametrize("seed", [11, 12])
@pytest.mark.parametrize("kind", KINDS)
def test_hedge_ratio_fixed_q_every_output_is_bitwise_blind_to_the_future_on_the_route_series(seed, kind):
    df, _ = _simulate("kalman_hedge_ratio", 300, seed)
    base = S.kalman_hedge_ratio(df["y"], df["x"], q=0.02)
    for cut in (30, 80, 150, 220, 290):
        d2 = _rewrite(df, cut, kind, seed)
        h = S.kalman_hedge_ratio(d2["y"], d2["x"], q=0.02)
        for key in ("beta", "alpha", "spread", "zscore"):
            a, b = base[key].iloc[:cut + 1].to_numpy(), h[key].iloc[:cut + 1].to_numpy()
            assert np.array_equal(a, b, equal_nan=True), (key, cut, kind)


@pytest.mark.parametrize("kind", KINDS)
def test_time_varying_regression_causal_init_filtered_and_standardised_errors_are_bitwise_blind_to_the_future(kind):
    df, _ = _simulate("time_varying_regression", 260, 21)
    base = S.time_varying_regression(df["y"], df[["x"]], q=0.05, fit_q=False, causal_init=True)
    for cut in (25, 90, 200):
        d2 = _rewrite(df, cut, kind, 3)
        r = S.time_varying_regression(d2["y"], d2[["x"]], q=0.05, fit_q=False, causal_init=True)
        n = cut + 1
        assert np.array_equal(base["filtered"].iloc[:n].to_numpy(), r["filtered"].iloc[:n].to_numpy())
        assert np.array_equal(base["standardised_errors"].iloc[:n].to_numpy(), r["standardised_errors"].iloc[:n].to_numpy(), equal_nan=True)


def test_route_flags_filtered_true_exactly_when_q_is_fixed_and_the_q_null_negative_control_really_leaks():
    """The reply says causal.filtered is False when q is null: confirm by a prefix test that it really leaks (so False is a TRUE statement), and True when q is fixed (bitwise test above)."""
    for model in ("time_varying_regression", "kalman_hedge_ratio"):
        assert ROUTES[SS]({"model": model, "n": 120, "seed": 1, "q": 0.03})["causal"]["filtered"] is True
        assert ROUTES[SS]({"model": model, "n": 120, "seed": 1})["causal"]["filtered"] is False
    df, _ = _simulate("kalman_hedge_ratio", 220, 6)
    base = S.kalman_hedge_ratio(df["y"], df["x"], q=None)
    d2 = _rewrite(df, 110, "huge", 6)
    h = S.kalman_hedge_ratio(d2["y"], d2["x"], q=None)
    assert not np.array_equal(base["beta"].iloc[:111].to_numpy(), h["beta"].iloc[:111].to_numpy())          # ML hyper-parameters read the whole sample


def test_local_level_filtered_flag_true_given_fitted_parameters_and_smoothed_flag_false_are_true_statements():
    df, _ = _simulate("local_level", 200, 4)
    r = S.local_level(df["y"])
    y = df["y"].to_numpy()
    for kind in KINDS:
        d2 = _rewrite(df, 100, kind, 1)
        fa, fb = r.model.filter(y), r.model.filter(d2["y"].to_numpy())
        assert np.array_equal(fa.filtered_state[:101], fb.filtered_state[:101])                                 # model (incl. its prior) held fixed
    sa, sb = r.model.smooth(y)["smoothed_state"], r.model.smooth(_rewrite(df, 100, "noise", 1)["y"].to_numpy())["smoothed_state"]
    assert not np.allclose(sa[:101], sb[:101])                                                                  # smoothed flag False is true
    rep = ROUTES[SS]({"model": "local_level", "n": 200, "seed": 4})
    assert rep["causal"]["filtered"] is True and rep["causal"]["smoothed"] is False


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02: local_level/local_linear_trend prior mean = whole-sample mean (a leak of ~2.4e-8 per unit of sample-mean shift into the filtered level at early t, 6e-3 at t=0 for a +1e6 rewrite of 50 observations, variances held fixed); the route causal note names only the variances/q as whole-sample estimates. Fails under --runxfail.")
def test_pin_local_level_prior_mean_uses_the_whole_sample_and_the_causal_note_does_not_say_so():
    """The level prior is N(mean(y), 1e7 sd^2) with the mean and sd of the WHOLE sample (Wave 4x). With the fitted variances held fixed, rewriting data after t changes the filtered level at t
    (measured: 6e-3 at t=0 for a +1e6 rewrite of 50 observations, 2.4e-8 per unit of shift of the sample mean). The route flag ``filtered: true`` is qualified 'given the fitted parameters' and the
    note lists only the variances (and q) as whole-sample estimates; the whole-sample prior mean is not named. Low severity (1e-7 weight) but the flag-plus-note is the user's only causality statement:
    it must name the prior centring, or the reply must carry it in the flags."""
    rep = ROUTES[SS]({"model": "local_level", "n": 120, "seed": 2})
    text = json.dumps(rep["causal"]).lower()
    assert "prior" in text or "centr" in text or "sample mean" in text


# ------------------------------------------------------------------------------------------------------ filtered_std in the causal path
@pytest.mark.xfail(strict=True, reason="PIN P29.2.02: time_varying_regression(causal_init=True, q fixed) returns 'filtered_std' scaled by the WHOLE-sample observation variance (scale = sqrt(se2), se2 = mean over all innovations): "
                   "rewriting data after t changes filtered_std at t, although the same dict's 'filtered' and 'standardised_errors' are bitwise causal and the docstring calls the reported variance 'a summary, not used by the "
                   "filter'. A user who plots causal bands from filtered_std gets a look-ahead scale. Fix: scale by the expanding estimate (se2_t) or drop/flag the column. Fails under --runxfail.")
def test_pin_causal_init_filtered_std_is_blind_to_the_future():
    df, _ = _simulate("time_varying_regression", 260, 21)
    base = S.time_varying_regression(df["y"], df[["x"]], q=0.05, fit_q=False, causal_init=True)
    d2 = _rewrite(df, 130, "huge", 3)
    r = S.time_varying_regression(d2["y"], d2[["x"]], q=0.05, fit_q=False, causal_init=True)
    assert np.array_equal(base["filtered_std"].iloc[:131].to_numpy(), r["filtered_std"].iloc[:131].to_numpy())


# ------------------------------------------------------------------------------------------------------ DFM flags
def test_dfm_flags_filtered_true_given_fitted_model_smoothed_false_and_parameters_leak_are_true_statements():
    rng = np.random.default_rng(77)
    T, N, k = 180, 30, 2
    f = np.zeros((T, k))
    for t in range(1, T):
        f[t] = 0.5 * f[t - 1] + rng.standard_normal(k)
    X = f @ rng.standard_normal((N, k)).T + rng.standard_normal((T, N))
    D = pd.DataFrame(X, index=pd.bdate_range("2000-01-03", periods=T))
    fit = FA.fit_dynamic_factor(D, k, 1)
    z = ((D - fit.mean) / fit.std).to_numpy()
    for kind in KINDS:
        z2 = z.copy()
        z2[91:] = {"noise": 7.0, "huge": 1e9, "constant": 3.0, "nan_block": np.nan}[kind] * (rng.standard_normal(z2[91:].shape) if kind in ("noise", "huge") else 1.0)
        assert np.array_equal(fit.model.filter(z).filtered_state[:91], fit.model.filter(z2).filtered_state[:91])
    sm1, sm2 = fit.model.smooth(z)["smoothed_state"], fit.model.smooth(np.vstack([z[:91], 5 * rng.standard_normal((89, N))]))["smoothed_state"]
    assert not np.allclose(sm1[:91], sm2[:91])
    # parameters_estimated_on_full_sample: a fit on the prefix gives different loadings (so the flag True is true); the standardisation mean/std is also whole-panel
    pre = FA.fit_dynamic_factor(D.iloc[:91], k, 1)
    assert not np.allclose(np.abs(pre.loadings.to_numpy()), np.abs(fit.loadings.to_numpy()), atol=1e-6)
    assert not np.allclose(pre.mean.to_numpy(), fit.mean.to_numpy(), atol=1e-9)
    rep = ROUTES[DFM]({"n_series": 30, "n": 120, "seed": 2})
    assert rep["causal"]["filtered"] is True and rep["causal"]["smoothed"] is False and rep["causal"]["parameters_estimated_on_full_sample"] is True


@pytest.mark.xfail(strict=True, reason="PIN P29.4.01: /api/tsresearch/dfm accepts kmax >= min(n_series, n). At k = N the residual variance is exactly zero, log(0) = -inf (RuntimeWarning 'divide by zero encountered in log' "
                   "from src/econometrics/factor.py), the three criteria are serialised as null and idxmin picks k = kmax = N as the 'selected' number of factors for IC1, IC2 and IC3 ('selected': {ic1: 10, ic2: 10, ic3: 10} at "
                   "n_series 10, kmax 10) and the model with n_factors_fitted = N is fitted. A degenerate criterion is reported as a valid selection. bai_ng_criteria itself (library) has the same defect for k_max >= min(N, T). "
                   "Fix: refuse kmax >= min(N, T) (or restrict the grid to k < min(N, T)). Fails under --runxfail.")
def test_pin_dfm_route_never_selects_a_factor_number_from_a_degenerate_criterion():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            rep = ROUTES[DFM]({"n_series": 10, "n": 80, "kmax": 10})
        except ApiError:
            return
    for row in rep["bai_ng"]:
        assert all(row[c] is not None and np.isfinite(row[c]) for c in ("ic1", "ic2", "ic3"))
    assert all(v < 10 for v in rep["selected"].values())


@pytest.mark.xfail(strict=True, reason="PIN P29.4.01 (library face of the same defect): bai_ng_criteria(k_max >= min(N, T)) returns -inf for k = N and the argmin selects it; select_n_factors then returns N. Fails under --runxfail.")
def test_pin_bai_ng_library_refuses_or_excludes_k_equal_to_the_panel_width():
    rng = np.random.default_rng(0)
    D = pd.DataFrame(rng.standard_normal((60, 6)), index=pd.bdate_range("2000-01-03", periods=60))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            t = FA.bai_ng_criteria(D, 6)
        except ValueError:
            return
    assert np.isfinite(t[["ic1", "ic2", "ic3"]].to_numpy()).all()


# ------------------------------------------------------------------------------------------------------ hostile bodies (direct)
def _no_nonfinite(o, path=""):
    if isinstance(o, float):
        assert np.isfinite(o), path
    elif isinstance(o, dict):
        for k, v in o.items():
            _no_nonfinite(v, path + "/" + k)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            _no_nonfinite(v, f"{path}[{i}]")


HOSTILE = [{"n": 10 ** 400}, {"n": -1}, {"n": float("nan")}, {"n": float("inf")}, {"shift": float("nan")}, {"shift": float("inf")}, {"shift": 1e5 + 1}, {"q": float("nan")}, {"q": -0.1},
           {"q": 1e-9}, {"q": 1e9}, {"q": True}, {"q": [0.1]}, {"q": {"a": 1}}, {"seed": -1}, {"seed": 2 ** 31}, {"seed": 10 ** 400}, {"seed": True}, {"seed": "1"}, {"seed": [1]},
           {"model": ["local_level"]}, {"model": {"a": 1}}, {"model": None}, {"model": "LOCAL_LEVEL"}, {"model": "local_level\u202e"}, {"model": "ｌｏｃａｌ_level"}, {"missing": None}, {"missing": True},
           {"steps": 10 ** 400}, {"steps": float("nan")}, {"\u0430bc": 1}, {"n\u200b": 100}, {"": 1}]


@pytest.mark.parametrize("bad", HOSTILE, ids=[str(i) for i in range(len(HOSTILE))])
def test_statespace_route_refuses_hostile_values_with_apierror_only(bad):
    with pytest.raises(ApiError):
        ROUTES[SS]({"model": "kalman_hedge_ratio", **bad} if "model" not in bad else bad)


HOSTILE_DFM = [{"n_series": 10 ** 400}, {"n_series": float("nan")}, {"n": float("inf")}, {"rho": float("nan")}, {"rho": float("inf")}, {"rho": True}, {"rho": None}, {"rho": [0.5]},
               {"missing_frac": float("nan")}, {"missing_frac": -0.01}, {"missing_frac": True}, {"missing_frac": None}, {"criterion": ["ic1"]}, {"criterion": None}, {"criterion": "IC1"},
               {"n_factors": True}, {"n_factors": "3"}, {"n_factors": [3]}, {"n_factors": 9}, {"n_factors": 3.0}, {"seed": 2 ** 31}, {"seed": True}, {"replications": 51}, {"replications": True},
               {"nowcast_h": -1}, {"nowcast_h": True}, {"r_true": 0}, {"r_true": True}, {"kmax": 1}, {"kmax": 11}, {"\u0430bc": 1}]


@pytest.mark.parametrize("bad", HOSTILE_DFM, ids=[str(i) for i in range(len(HOSTILE_DFM))])
def test_dfm_route_refuses_hostile_values_with_apierror_only(bad):
    with pytest.raises(ApiError):
        ROUTES[DFM]({"n_series": 20, "n": 100, **bad})


def test_dfm_n_factors_explicit_null_means_criterion_choice_documented_not_an_error():
    rep = ROUTES[DFM]({"n_series": 20, "n": 100, "n_factors": None, "seed": 1})
    assert rep["n_factors_fitted"] == rep["n_factors_selected_by_criterion"]


@pytest.mark.parametrize("body", [{"model": m, "n": 60, "seed": s, "missing": mi} for m in ("local_level", "local_linear_trend", "time_varying_regression", "kalman_hedge_ratio")
                                  for s, mi in ((0, "none"), (5, "interior"), (2 ** 31 - 1, "edges"))])
def test_statespace_replies_at_the_smallest_n_contain_no_nonfinite_number_and_are_labelled(body):
    rep = ROUTES[SS](body)
    _no_nonfinite(rep)
    assert rep["source"] == "simulated" and rep["status"]["tier"] == "exploratory" and rep["status"]["promotion_eligible"] is False


@pytest.mark.parametrize("body", [{"n_series": 10, "n": 80, "missing_frac": 0.3, "r_true": 5, "n_factors": 8, "factor_order": 3, "seed": 9},
                                  {"n_series": 12, "n": 80, "kmax": 10, "nowcast_h": 10, "rho": 0.9, "seed": 3}, {"n_series": 40, "n": 90, "rho": -0.9, "r_true": 5, "seed": 4}])
def test_dfm_replies_in_corner_configurations_contain_no_nonfinite_number(body):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rep = ROUTES[DFM](body)
    _no_nonfinite(rep)
    assert rep["source"] == "simulated" and rep["status"]["promotion_eligible"] is False


def test_http_hostile_json_nan_infinity_literals_deep_nesting_and_oversize_are_400_not_500(live):  # noqa: F811
    for route, ok in ((SS, {"n": 100}), (DFM, {"n_series": 20, "n": 100})):
        assert post(live, b'{"n": NaN}', route)[0] == 400
        assert post(live, b'{"n": Infinity}', route)[0] == 400
        assert post(live, b'{"n": -Infinity}', route)[0] == 400
        assert post(live, b'{"seed": 1e999}', route)[0] == 400
        assert post(live, b"{" * 5000 + b"}" * 5000, route)[0] == 400
        assert post(live, b'{"a":' * 100 + b"1" + b"}" * 100, route)[0] == 400
        assert post(live, b"", route)[0] == 200                                                      # server convention shared by every route: an empty body is {} (all defaults)
        assert post(live, b"null", route)[0] == 400
        assert post(live, b'{"model": "local_level", "model": "local_linear_trend"}' if route == SS else b'{"seed": 1, "seed": 2}', route)[0] == 400
        assert post(live, b'{"\\u006e": 100, "n": 100}', route)[0] == 400                                # same key spelt twice through an escape
        assert post(live, {"x" * 20000: 1}, route)[0] == 400
        assert post(live, b"\xff\xfe", route)[0] == 400
        assert post(live, ok, route)[0] == 200


@pytest.mark.xfail(strict=True, reason="PIN P29.2.02 / P29.4.01 api integration: the two Wave 4x routes /api/tsresearch/statespace and /api/tsresearch/dfm are registered but have no declared licence-gate class in "
                   "src/dataplatform/route_classes.py (ROUTE_TABLE has '/api/tsresearch/arima': ('none', _NONE) and its siblings, not these two). Under an activation record server.start() raises GateError "
                   "'routes registered without a declared licence-gate class ...: /api/tsresearch/dfm, /api/tsresearch/statespace': the whole server refuses to start; tests/test_verify_phase2_gatestage7.py::"
                   "test_the_futures_series_route_refuses_the_whole_series_over_http_and_serves_a_chart fails at tip 6743ee7 for exactly this reason (not for a futures-series defect). Fails under --runxfail.")
def test_pin_the_wave4x_routes_are_classified_for_the_licence_gate():
    from src.dataplatform import gate as licence_gate
    app_routes = {**TsResearchApi().post_routes()}
    assert licence_gate.startup_offenders(list(app_routes)) == []
