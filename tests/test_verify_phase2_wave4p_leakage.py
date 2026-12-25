"""Independent verification (Wave 4 verifier) of P29.1.01 point-in-time masking and P29.10.02 causality harness.

Every test builds its own data and its own leaky/causal models; nothing here reuses the implementer's tests as the oracle. SYNTHETIC data only (evidence class: mechanism test).
Strict xfail pins state the DESIRED behaviour and fail today (``pytest --runxfail`` shows the stated defect).
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.forecast import causality as cz
from src.forecast import protocol as pr
from src.forecast.base import Forecast, ForecastError, Forecaster, History
from src.forecast.registry import METHODS

warnings.filterwarnings("ignore")


def make(n=900, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    r = rng.standard_normal((n, 3)) * 0.01
    h = History(100 * np.exp(np.cumsum(r[:, 0])), idx)
    panel = pd.DataFrame(r[:, 1:], index=idx, columns=["a", "b"])
    return h, panel, r


class Spy(Forecaster):
    """Records exactly what fit/predict were shown."""
    name, min_history, window, lookback = "spy", 50, 5000, 5000

    def fit(self, h, horizons):
        self.fit_seen = (h.n, h.index.max() if h.index is not None else None)
        return {}

    def predict(self, state, h, horizons, n, rng):
        self.pred_seen = (h.n, h.index.max() if h.index is not None else None)
        return Forecast(np.zeros((n, max(horizons))))


# ------------------------------------------------------------------------------------------------------------------------------------ masking
def test_position_and_timestamp_origin_show_only_dates_up_to_as_of():
    h, _, _ = make()
    for o in (300, 650):
        m1, m2 = Spy(), Spy()
        pr.forecast_at(m1, h, o, (1,), 20, 0)
        pr.forecast_at(m2, h, h.index[o], (1,), 20, 0)
        assert m1.fit_seen == m2.fit_seen == (o + 1, h.index[o]) and m1.pred_seen == m2.pred_seen


def test_origin_between_two_bars_uses_last_bar_before_it():
    h, _, _ = make()
    m = Spy()
    pr.forecast_at(m, h, h.index[300] + pd.Timedelta(hours=13), (1,), 20, 0)      # 13:00 on a bar's day: the bar dated 00:00 is visible, the next is not
    assert m.fit_seen[1] == h.index[300]


def test_origin_before_first_bar_and_outside_data_refused():
    h, _, _ = make()
    with pytest.raises(pr.LookaheadError):
        pr.forecast_at(Spy(), h, "2010-01-01", (1,), 10, 0)
    with pytest.raises(pr.LookaheadError):
        pr.forecast_at(Spy(), h, h.n + 5, (1,), 10, 0)
    with pytest.raises(pr.LookaheadError):
        pr.forecast_at(Spy(), h, -1, (1,), 10, 0)


def test_duplicate_index_value_keeps_both_rows_of_the_same_date_and_nothing_later():
    h, _, _ = make()
    idx = h.index.tolist()
    idx[500] = idx[499]
    hd = History(h.close, pd.DatetimeIndex(idx))
    m = Spy()
    pr.forecast_at(m, hd, idx[499], (1,), 10, 0)
    assert m.fit_seen == (501, idx[499])


def test_future_replaced_by_extreme_values_in_target_does_not_change_any_forecast_for_every_adapter():
    """Own scramble (extreme values + a huge level shift), independent of ``causality.scramble_*``."""
    h, panel, r = make(900, 3)
    lv = pd.DataFrame(np.cumsum(r[:, 1:], axis=1), index=h.index, columns=["a", "b"])
    pos = 700
    far = h.close.copy()
    far[pos + 1:] = 1e6
    hbad = History(far, h.index)
    for name, cls in pr.ADAPTERS.items():
        p = lv if name == "vecm" else panel
        pb = p.copy()
        pb.iloc[pos + 1:] = 123.0
        a = pr.forecast_at(cls(p), h, pos, (1, 5), 40, 7)
        b = pr.forecast_at(cls(pb), hbad, pos, (1, 5), 40, 7)
        assert np.array_equal(a.samples, b.samples), name


def test_panel_nan_padded_future_and_extra_rows_beyond_the_data_do_not_leak_or_break():
    h, panel, _ = make(900, 4)
    pos = 700
    pn = panel.copy()
    pn.iloc[pos + 1:] = np.nan
    extra = pd.DataFrame(np.full((30, 2), 9.0), index=pd.bdate_range(h.index[-1] + pd.Timedelta(days=1), periods=30), columns=panel.columns)
    pe = pd.concat([panel, extra])
    base = pr.forecast_at(pr.VARForecaster(panel), h, pos, (3,), 30, 1)
    for p in (pn, pe):
        assert np.array_equal(pr.forecast_at(pr.VARForecaster(p), h, pos, (3,), 30, 1).samples, base.samples)


def test_unsorted_panel_rows_do_not_matter():
    h, panel, _ = make(900, 5)
    shuffled = panel.sample(frac=1.0, random_state=0)
    a = pr.forecast_at(pr.VARForecaster(panel), h, 700, (3,), 30, 1)
    b = pr.forecast_at(pr.VARForecaster(shuffled), h, 700, (3,), 30, 1)
    assert np.allclose(a.samples, b.samples)                     # the panel is masked by date and re-aligned by the concat join


def test_integer_origin_cannot_reach_the_fit_cutoff_check():
    """Characterisation: for an integer origin ``past.n - 1 > pos`` is unreachable (``upto(pos)`` has pos+1 rows), so LookaheadError('fit cut-off after as_of') guards nothing on that path."""
    h, _, _ = make()
    for o in (60, 400, 899):
        m = Spy()
        pr.forecast_at(m, h, o, (1,), 10, 0)
        assert m.fit_seen[0] == o + 1


# ------------------------------------------------------------------------------------------------------------------------------------ defects
@pytest.mark.xfail(strict=True, reason="DEFECT D1: forecast_at assumes a sorted index. With an unsorted DatetimeIndex searchsorted returns a wrong position, the model is shown bars dated AFTER as_of, and the "
                                       "protocol stamp (fit_cutoff = last row's date) still looks innocent. History does not validate monotonicity either.")
def test_unsorted_index_must_not_expose_bars_dated_after_as_of():
    h, _, _ = make()
    o = np.r_[np.arange(300, 400), np.arange(0, 300), np.arange(400, h.n)]       # positions 0..99 hold dates 300..399
    hu = History(h.close[o], h.index[o])
    as_of = h.index[350]
    m = Spy()
    try:
        pr.forecast_at(m, hu, as_of, (1,), 10, 0)
    except ForecastError:
        return                                                        # refusing the malformed input is acceptable
    assert m.fit_seen[1] <= as_of and m.pred_seen[1] <= as_of


@pytest.mark.xfail(strict=True, reason="DEFECT D2: a tz-aware History index makes every timestamp origin die with a raw TypeError (cutoff tz-aware vs as_of naive UTC) instead of working or raising a ForecastError.")
def test_tz_aware_history_with_timestamp_origin_works_or_raises_a_protocol_error():
    h, _, _ = make()
    hz = History(h.close, h.index.tz_localize("America/New_York"))
    try:
        pr.forecast_at(Spy(), hz, "2017-06-01", (1,), 10, 0)
    except ForecastError:
        return
    except TypeError as exc:                                          # pragma: no cover
        pytest.fail(f"raw TypeError leaked: {exc}")


def test_tz_aware_history_with_integer_origin_still_works():
    h, _, _ = make()
    hz = History(h.close, h.index.tz_localize("America/New_York"))
    m = Spy()
    pr.forecast_at(m, hz, 400, (1,), 10, 0)
    assert m.fit_seen[0] == 401


# ------------------------------------------------------------------------------------------------------------------------------------ harness: negative controls
def _panel_model(kind):
    class M(pr.PanelForecaster):
        name, min_history, window, lookback = "x", 100, 400, 400

        def fit(self, h, horizons):
            return {}

        def predict(self, state, h, horizons, n, rng):
            p = self.panel.iloc[:, 0]
            last = h.index[-1]
            if kind == "causal":
                mu = float(p.loc[p.index <= last].tail(5).mean())
            elif kind == "global_zscore":                                    # normalisation with full-sample moments
                z = (p - p.mean()) / p.std()
                mu = float(z.loc[z.index <= last].tail(5).mean()) * 1e-3
            elif kind == "scaler_fit_on_full_sample":
                mu = float(p.loc[p.index <= last].tail(5).mean() / p.abs().max())
            elif kind == "lead_feature":                                     # a leaky feature: tomorrow's value
                mu = float(p.shift(-1).loc[last])
            elif kind == "full_sample_rank":
                mu = float(p.rank(pct=True).loc[last]) * 1e-3
            elif kind == "centred_smoother":
                mu = float(p.rolling(21, center=True, min_periods=1).mean().loc[last])
            else:
                raise AssertionError(kind)
            return Forecast(np.cumsum(mu + 0.01 * rng.standard_normal((n, max(horizons))), axis=1))
    return M


@pytest.mark.parametrize("kind", ["global_zscore", "scaler_fit_on_full_sample", "lead_feature", "full_sample_rank", "centred_smoother"])
def test_harness_fails_every_negative_control(kind):
    h, panel, _ = make()
    M = _panel_model(kind)
    res = cz.check_causality(lambda p: M(p), h, 700, panel, (1, 5), 40, 0)
    assert not res["passed"] and res["max_abs_diff"] > 0, (kind, res)


def test_harness_passes_the_causal_twin_of_the_negative_controls():
    h, panel, _ = make()
    M = _panel_model("causal")
    res = cz.check_causality(lambda p: M(p), h, 700, panel, (1, 5), 40, 0)
    assert res["passed"] and res["max_abs_diff"] == 0.0 and not res["inconclusive"]


def test_harness_catches_hidden_state_carried_between_origins():
    class Stateful(Forecaster):
        name, min_history = "stateful", 50

        def fit(self, h, horizons):
            return {}

        def predict(self, state, h, horizons, n, rng):
            mu = getattr(self, "_prev", 0.0)
            self._prev = float(h.r[-1])
            return Forecast(np.cumsum(mu + 0.01 * rng.standard_normal((n, max(horizons))), axis=1))
    h, _, _ = make()
    res = cz.check_causality(lambda p: Stateful(), h, 700, None, (1, 5), 40, 0)
    assert not res["passed"] and res["contaminated_diff"] not in (None, 0.0)


def test_harness_every_registered_method_is_positive_and_not_vacuous():
    """Positive control for every registered CHEAP method and adapter, with an independent seed/origin from the implementer's tests (slow fits are covered by the dedicated test below)."""
    h, panel, r = make(1000, 21)
    lv = pd.DataFrame(np.cumsum(r[:, 1:], axis=1), index=h.index, columns=["a", "b"])
    slow = {"gp_returns", "gp_drift", "gp_price", "analog", "hmm", "heston", "sv_kalman", "pdv"}
    done = []
    for name, fac in cz.CAUSALITY_REGISTRY.items():
        if name in slow or (name in METHODS and METHODS[name].heavy):
            continue
        if name in pr.ADAPTERS:
            res = cz.check_causality(fac, h, 750, lv if name == "vecm" else panel, (2, 7), 30, 11)
        else:
            res = cz.check_causality(fac, h, 750, None, (2, 7), 30, 11)
        assert res["passed"] and not res["inconclusive"] and res["max_abs_diff"] == 0.0, (name, res)
        done.append(name)
    assert len(done) >= 20


def test_harness_slow_registered_methods_positive():
    h, _, _ = make(1400, 9)
    for name in ("gp_returns", "analog", "hmm", "sv_kalman"):
        res = cz.check_causality(cz.CAUSALITY_REGISTRY[name], h, 1200, None, (1, 3), 30, 4)
        assert res["passed"], (name, res)


# ------------------------------------------------------------------------------------------------------------------------------------ registration is it a guarantee?
def test_uncovered_lists_a_new_registry_method_that_has_not_opted_in():
    class New(Forecaster):
        name, min_history = "new_unregistered_model", 50

        def fit(self, h, horizons):
            return {}

        def predict(self, state, h, horizons, n, rng):
            return Forecast(np.zeros((n, max(horizons))))
    METHODS["new_unregistered_model"] = New()
    try:
        assert "new_unregistered_model" in cz.uncovered()
    finally:
        METHODS.pop("new_unregistered_model")
    assert "new_unregistered_model" not in cz.uncovered()


def test_registry_is_populated_automatically_from_the_methods_so_the_opt_in_is_by_default():
    """Characterisation: every METHODS/ADAPTERS entry present at import time is auto-registered with ``type(m)()``; ``uncovered()`` is empty by construction at import, so the repo test
    ``uncovered() == []`` is satisfied without any model author doing anything (it fails only for models added to METHODS after the module is imported)."""
    assert set(cz.CAUSALITY_REGISTRY) >= set(METHODS) | set(pr.ADAPTERS)


@pytest.mark.xfail(strict=True, reason="DEFECT D3: 'uncovered()' only looks at METHODS and ADAPTERS. The Section 29 baselines (ts_baselines.TS_BASELINES: drift, ar_bic, ridge_ar) and NetForecaster are time-series "
                                       "models but are neither registered nor reported as uncovered, so 'any new model must opt in' is not enforced for them (a new Forecaster outside the two dicts is invisible).")
def test_every_section29_forecaster_class_is_registered_or_reported_uncovered():
    from src.forecast.ts_baselines import TS_BASELINES
    unseen = [n for n in [*TS_BASELINES, "net"] if n not in cz.CAUSALITY_REGISTRY and n not in cz.uncovered()]
    assert unseen == [], unseen


def test_ts_baselines_and_net_pass_the_harness_when_run_through_it_manually():
    from sklearn.linear_model import Ridge
    from src.forecast.ts_baselines import TS_BASELINES
    h, _, _ = make(1000, 5)
    for k, c in TS_BASELINES.items():
        assert cz.check_causality(lambda p, c=c: c(), h, 800, None, (1, 5), 30, 0)["passed"], k
    assert cz.check_causality(lambda p: pr.NetForecaster(lambda: Ridge(alpha=1.0), lags=3), h, 800, None, (1, 5), 30, 0)["passed"]


def test_harness_cannot_see_a_leak_that_does_not_go_through_what_it_scrambles():
    """Characterisation of the necessary-not-sufficient limit stated by the implementer: a model that reads the TRUE future through a closure or a module global (not via History/panel) passes."""
    h, panel, _ = make()
    full = panel.copy()

    class Closure(pr.PanelForecaster):
        name, min_history, window, lookback = "closure", 100, 400, 400

        def fit(self, hh, horizons):
            return {}

        def predict(self, state, hh, horizons, n, rng):
            mu = float(full.iloc[:, 0].loc[full.index > hh.index[-1]].head(3).mean())
            return Forecast(np.cumsum(mu + 0.01 * rng.standard_normal((n, max(horizons))), axis=1))
    assert cz.check_causality(lambda p: Closure(p), h, 700, panel, (1, 5), 40, 0)["passed"]


def test_non_vacuity_flag_when_there_is_no_future_to_scramble():
    h, panel, _ = make(900, 2)
    res = cz.check_causality(lambda p: pr.VARForecaster(p), h, h.n - 1, panel, (1,), 20, 0)
    assert res["inconclusive"] and not res["passed"]


def test_registry_rows_count_and_literal_row_text():
    """Row P29.10.02 text: 'replaces all observations after the origin with noise and asserts forecast equality': the harness scrambles BOTH target and panel after the origin with noise."""
    h, panel, _ = make()
    b = cz.scramble_history(h, 500)
    assert np.array_equal(b.close[:501], h.close[:501]) and (np.abs(np.log(b.close[501:] / h.close[501:])) > 0).all()
    p2 = cz.scramble_panel(panel, h.index[500])
    assert p2.iloc[:501].equals(panel.iloc[:501]) and (p2.iloc[501:] != panel.iloc[501:]).all().all()


# ------------------------------------------------------------------------------------------------------------------------------------ a REAL ml.deep net behind NetForecaster
def _torch_regressor_factory(kind="lstm", lags=6):
    torch = pytest.importorskip("torch")
    from src.ml.deep.nets import RNNNet

    class Reg:
        """Minimal fit/predict wrapper around the repo's own ``ml.deep.nets.RNNNet`` (an nn.Module): NOT shipped by the implementer, written here to test whether the adapter can drive a real ml.deep net."""

        def fit(self, X, y):
            torch.manual_seed(0)
            self.mu, self.sd = float(X.mean()), float(X.std()) + 1e-12
            self.net = RNNNet(kind, 1, 1, hidden=8, layers=1, dropout=0.0)
            opt = torch.optim.Adam(self.net.parameters(), 1e-2)
            xt = torch.tensor(((X - self.mu) / self.sd)[:, :, None], dtype=torch.float32)
            yt = torch.tensor(y / self.sd, dtype=torch.float32)[:, None]
            for _ in range(15):
                opt.zero_grad()
                loss = ((self.net(xt) - yt) ** 2).mean()
                loss.backward()
                opt.step()
            return self

        def predict(self, X):
            with torch.no_grad():
                return self.net(torch.tensor(((X - self.mu) / self.sd)[:, :, None], dtype=torch.float32)).numpy().ravel() * self.sd
    return lambda: Reg()


def test_netforecaster_can_drive_a_real_ml_deep_net_causally_and_is_scored_by_crps_and_pinball():
    from src.forecast import scoring as S
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    h, _, _ = make(800, 6)
    fac = _torch_regressor_factory()
    res = cz.check_causality(lambda p: pr.NetForecaster(fac, lags=6), h, 600, None, (1, 5), 30, 0)
    assert res["passed"] and not res["inconclusive"], res
    fc = pr.forecast_at(pr.NetForecaster(fac, lags=6), h, 600, (1, 5), 100, 3)
    y = 0.001
    assert np.isfinite(S.crps(fc.at(5), np.array([y]))[0]) and np.isfinite(S.pinball(fc.at(5), np.array([y]))).all()
    assert pr.spec_of(pr.NetForecaster(fac)).evidence_class.startswith("mechanism (exploratory")


def test_var_adapter_one_step_mean_and_sd_equal_a_hand_computed_var1_ols():
    """Independent oracle: VAR(1) with intercept by least squares written here; the adapter's 1-step target return draws must have that mean and the residual sd of the target equation."""
    h, panel, _ = make(900, 12)
    pos = 700
    past = h.upto(pos)
    tgt = pd.Series(past.r, index=past.index[1:])
    df = pd.concat([tgt.rename("target"), panel], axis=1, join="inner").dropna().loc[:past.index[-1]]
    Y = df.to_numpy()
    X = np.column_stack([np.ones(len(Y) - 1), Y[:-1]])
    B = np.linalg.lstsq(X, Y[1:], rcond=None)[0]
    res = Y[1:] - X @ B
    mean1 = float(np.r_[1.0, Y[-1]] @ B[:, 0])
    sd1 = float(np.sqrt((res[:, 0] ** 2).sum() / (len(res) - X.shape[1])))
    fc = pr.forecast_at(pr.VARForecaster(panel), h, pos, (1,), 20000, 0)
    x = fc.at(1)
    assert x.mean() == pytest.approx(mean1, abs=4 * sd1 / np.sqrt(len(x)) + 1e-4)
    assert x.std() == pytest.approx(sd1, rel=0.03)
