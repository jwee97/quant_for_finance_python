"""P29.1.01 / P29.10.02: the common protocol, its adapters and the scramble-future harness (mechanism tests on synthetic data)."""
import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings, strategies as st

from src.forecast import causality as C
from src.forecast import protocol as P
from src.forecast import scoring as S
from src.forecast.base import ForecastError, History
from src.forecast.registry import METHODS


def make(n=900, seed=1, k=3):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    r = rng.standard_normal((n, k)) * 0.01
    h = History(100 * np.exp(np.cumsum(r[:, 0])), idx)
    panel = pd.DataFrame(r[:, 1:], index=idx, columns=["a", "b"])
    return h, panel, r


def test_spec_card_documents_everything():
    for name, m in METHODS.items():
        s = P.spec_of(m)
        assert s.model_id == name and s.output_kind in P.OUTPUT_KINDS and s.min_history == m.min_history and s.causal
    h, panel, _ = make()
    s = P.VARForecaster(panel).spec
    assert "dated <= as_of" in s.information_set and "cumulative log return" in s.output_unit
    with pytest.raises(ValueError):
        P.ProtocolSpec("x", output_kind="bogus")


def test_timestamp_and_position_origins_agree_and_future_is_masked():
    h, panel, _ = make()
    m = P.VARForecaster(panel)
    a = P.forecast_at(m, h, 700, (1, 5), 100, 3)
    b = P.forecast_at(m, h, h.index[700], (1, 5), 100, 3)
    c = P.forecast_at(m, h, str(h.index[700].date()), (1, 5), 100, 3)
    assert np.array_equal(a.samples, b.samples) and np.array_equal(a.samples, c.samples)
    assert a.info["protocol"]["observations_used"] == 701
    with pytest.raises(P.LookaheadError):
        P.forecast_at(m, h, "2000-01-01", (1,), 10, 0)
    with pytest.raises(P.LookaheadError):
        P.forecast_at(m, h, 10_000, (1,), 10, 0)
    with pytest.raises(P.LookaheadError):
        P.forecast_at(m, h, True, (1,), 10, 0)           # a boolean is not a position or a time


def test_var_adapter_matches_native_forecast_and_variance():
    from src.econometrics.var import fit_var
    h, panel, r = make(1000, 2)
    m = P.VARForecaster(panel, p=1)
    fc = P.forecast_at(m, h, 899, (1, 5), 20000, 4)
    df = pd.concat([pd.Series(h.upto(899).r, index=h.index[1:900]), panel], axis=1, join="inner").dropna()
    df.columns = ["target", "a", "b"]
    res = fit_var(df, 1)
    mean = np.cumsum(res.forecast(5)["target"].to_numpy())
    cov1 = res.forecast_cov(1)[0][0, 0]
    assert abs(fc.samples[:, 0].mean() - mean[0]) < 4 * np.sqrt(cov1 / 20000)
    assert abs(fc.samples[:, 0].var() / cov1 - 1) < 0.05
    assert fc.samples.shape == (20000, 5)


def test_bvar_lam_limits_use_prior_shrinkage_in_adapter():
    h, panel, _ = make(800, 5)
    tight = P.forecast_at(P.BVARForecaster(panel, lam=1e-4), h, 700, (3,), 5000, 1)
    assert abs(tight.samples[:, 0].mean()) < 5e-3                                         # returns prior mean 0
    assert np.isfinite(tight.samples).all()


def test_vecm_adapter_recovers_cointegrated_dynamics():
    rng = np.random.default_rng(3)
    n = 1500
    common = np.cumsum(rng.standard_normal(n) * 0.01)
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = 0.9 * spread[t - 1] + rng.standard_normal() * 0.005
    idx = pd.bdate_range("2015-01-01", periods=n)
    target = common + spread
    other = pd.DataFrame({"o": common}, index=idx)
    h = History(np.exp(target + 4), idx)
    f = P.forecast_at(P.VECMForecaster(other, rank=1, k_ar_diff=1), h, 1400, (1, 20), 3000, 2)
    assert np.isfinite(f.samples).all() and f.samples.shape == (3000, 20)
    # error correction: when the spread is high the 20-step mean is pulled down relative to the one-step drift
    s_now = spread[1400]
    assert (f.samples[:, 19].mean()) * np.sign(s_now) < 0.02


def test_dfm_adapter_runs_and_is_seeded():
    h, panel, _ = make(900, 7)
    m = P.DFMForecaster(panel, n_factors=1)
    a = P.forecast_at(m, h, 800, (1, 5), 100, 9)
    b = P.forecast_at(m, h, 800, (1, 5), 100, 9)
    c = P.forecast_at(m, h, 800, (1, 5), 100, 10)
    assert np.array_equal(a.samples, b.samples) and not np.array_equal(a.samples, c.samples)


def test_net_adapter_with_sklearn_mlp_stub_and_scoring():
    from sklearn.neural_network import MLPRegressor
    h, _, _ = make(700, 11)
    m = P.NetForecaster(lambda: MLPRegressor(hidden_layer_sizes=(8,), max_iter=300, random_state=0), lags=4)
    fc = P.forecast_at(m, h, 650, (1, 5), 200, 5)
    y = 0.001
    assert np.isfinite(S.crps(fc.at(5), np.array([y]))[0]) and np.isfinite(S.pinball(fc.at(5), np.array([y]))).all()


def test_panel_rows_after_the_origin_are_never_used():
    h, panel, _ = make()
    m1 = P.VARForecaster(panel)
    p2 = panel.copy()
    p2.iloc[701:] = 5.0
    a = P.forecast_at(m1, h, 700, (3,), 50, 1)
    b = P.forecast_at(P.VARForecaster(p2), h, 700, (3,), 50, 1)
    assert np.array_equal(a.samples, b.samples)


# RETIRED (Wave 4c, defect D3): the registry now also holds non-METHODS entries (baselines, net), so this loop's METHODS[name] lookup no longer applies; replaced by tests/test_ts_causality_optin.py.
@pytest.mark.skip(reason="RETIRED: replaced by tests/test_ts_causality_optin.py::test_harness_passes_every_registered_model")
def test_harness_passes_every_registered_model_and_registration_is_complete():
    h, panel, r = make(900, 1)
    assert C.uncovered() == []
    lv = pd.DataFrame(np.cumsum(r[:, 1:], axis=1), index=h.index, columns=["a", "b"])
    for name, fac in C.CAUSALITY_REGISTRY.items():
        if name in P.ADAPTERS:
            res = C.check_causality(fac, h, 700, lv if name == "vecm" else panel, (1, 5), 40, 0)
        elif METHODS[name].heavy or name in ("gp_returns", "gp_drift", "gp_price", "analog", "hmm", "heston", "sv_kalman", "pdv"):
            continue                                                                         # slow fits are exercised in the dedicated slow test below
        else:
            res = C.check_causality(fac, h, 700, None, (1, 5), 40, 0)
        assert res["passed"], (name, res)


def test_harness_passes_slow_models():
    h, _, _ = make(1300, 1)
    for name in ("gp_returns", "analog", "hmm"):
        assert C.check_causality(C.CAUSALITY_REGISTRY[name], h, 1100, None, (1, 5), 30, 0)["passed"], name


def test_negative_control_centred_smoother_fails_and_unregistered_model_is_listed():
    h, panel, _ = make()
    bad = C.check_causality(lambda p: C.LeakyCentredSmoother(p), h, 700, panel)
    assert not bad["passed"] and bad["max_abs_diff"] > 0
    C.register("tmp_new_model_for_test", lambda p: P.VARForecaster(p))
    try:
        assert "tmp_new_model_for_test" not in C.uncovered()
    finally:
        C.CAUSALITY_REGISTRY.pop("tmp_new_model_for_test")


def test_scramble_changes_the_future_only():
    h, panel, _ = make()
    b = C.scramble_history(h, 500)
    assert np.array_equal(b.close[:501], h.close[:501]) and not np.array_equal(b.close[501:], h.close[501:])
    p2 = C.scramble_panel(panel, h.index[500])
    assert panel.iloc[:501].equals(p2.iloc[:501]) and not panel.iloc[501:].equals(p2.iloc[501:])


@settings(max_examples=8, deadline=None)
@given(st.integers(min_value=600, max_value=850), st.integers(min_value=0, max_value=50))
def test_property_var_causal_at_any_origin(pos, seed):
    h, panel, _ = make(900, 1)
    assert C.check_causality(lambda p: P.VARForecaster(p), h, pos, panel, (1, 3), 20, seed)["passed"]
