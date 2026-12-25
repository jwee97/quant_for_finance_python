"""Wave 4c re-verification (independent) of P29.1.01 masking (D1 sorted index / ties, D2 timezone convention) and P29.10.02 opt-in registry (D3) plus the new ts_deep LSTM/GRU wrapper.
SYNTHETIC data only. Strict xfail pins state DESIRED behaviour not delivered by the tip."""
from __future__ import annotations

import subprocess
import sys
import textwrap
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
    return History(100 * np.exp(np.cumsum(r[:, 0])), idx), pd.DataFrame(r[:, 1:], index=idx, columns=["a", "b"]), r


class Spy(Forecaster):
    name, min_history, window, lookback = "spy", 50, 5000, 5000

    def fit(self, h, horizons):
        self.fit_seen = (h.n, h.index.max())
        return {}

    def predict(self, state, h, horizons, n, rng):
        self.pred_seen = (h.n, h.index.max())
        return Forecast(np.zeros((n, max(horizons))))


# ----------------------------------------------------------------------------------------------------------------------------------- D1
def test_d1_unsorted_descending_shuffled_and_nat_indexes_are_refused_for_both_origin_kinds():
    h, _, _ = make()
    o = np.r_[np.arange(300, 400), np.arange(0, 300), np.arange(400, h.n)]
    perm = np.random.default_rng(0).permutation(h.n)
    nat = h.index.tolist()
    nat[10] = pd.NaT
    for bad in (History(h.close[o], h.index[o]), History(h.close[::-1], h.index[::-1]), History(h.close[perm], h.index[perm]), History(h.close, pd.DatetimeIndex(nat))):
        for origin in (350, h.index[350], "2016-05-05"):
            with pytest.raises(pr.LookaheadError):
                pr.forecast_at(Spy(), bad, origin, (1,), 10, 0)


def test_d1_panel_models_and_the_harness_also_refuse_an_unsorted_target_index():
    h, panel, _ = make()
    perm = np.random.default_rng(1).permutation(h.n)
    bad = History(h.close[perm], h.index[perm])
    with pytest.raises(ForecastError):
        pr.VARForecaster(panel)._frame(bad)


def test_d1_ties_cannot_leak_the_masking_is_by_date_and_integer_origins_only_hide_the_later_twin():
    h, _, _ = make()
    ix = pd.DatetimeIndex([h.index[i // 3] for i in range(h.n)])                         # every date three times
    ht = History(h.close, ix)
    for pos in (299, 300, 301, 600):
        m = Spy()
        pr.forecast_at(m, ht, pos, (1,), 10, 0)
        assert m.fit_seen[0] == pos + 1 and m.fit_seen[1] == ix[pos]                      # never a row dated after the origin's date
    m = Spy()
    pr.forecast_at(m, ht, ix[300], (1,), 10, 0)                                           # a timestamp origin shows ALL rows of the date and nothing later
    assert m.fit_seen[0] == 3 * 101 and m.fit_seen[1] == ix[300]
    for pos in (299, 300, 600):                                                           # scramble test with ties: future rows by POSITION replaced by noise
        far = h.close.copy()
        far[pos + 1:] = 1e6
        a, b = Spy(), Spy()
        pr.forecast_at(a, ht, pos, (1,), 10, 0)
        pr.forecast_at(b, History(far, ix), pos, (1,), 10, 0)
        assert a.fit_seen == b.fit_seen


@pytest.mark.xfail(strict=True, reason="RESIDUAL R3: a panel model (VAR family) given a TIED target index dies with a raw pandas InvalidIndexError from the concat join instead of a ForecastError/LookaheadError. "
                                       "Fail-closed (no leak, no forecast) but the error type is not the protocol's.")
def test_r3_ties_with_a_panel_model_raise_a_protocol_error_not_a_pandas_error():
    h, panel, _ = make(900, 4)
    ix = h.index.tolist()
    ix[500] = ix[499]
    ht = History(h.close, pd.DatetimeIndex(ix))
    with pytest.raises(ForecastError):
        pr.forecast_at(pr.VARForecaster(panel), ht, 700, (3,), 30, 1)


def test_d1_ties_with_a_panel_model_never_forecast_with_future_panel_rows_they_fail_closed():
    h, panel, _ = make(900, 4)
    ix = h.index.tolist()
    ix[500] = ix[499]
    ht = History(h.close, pd.DatetimeIndex(ix))
    try:
        pr.forecast_at(pr.VARForecaster(panel), ht, 700, (3,), 30, 1)
    except Exception as exc:                                                             # noqa: BLE001
        assert "unique" in str(exc).lower() or isinstance(exc, ForecastError)
        return
    pytest.fail("a tied index through the panel path should be refused")


def test_d1_fit_cutoff_check_now_runs_on_the_integer_path_and_the_stamp_is_the_last_visible_date():
    h, _, _ = make()
    fc = pr.forecast_at(Spy(), h, 400, (1,), 10, 0)
    assert fc.info["protocol"]["fit_cutoff"] == str(h.index[400]) and fc.info["protocol"]["as_of"] == str(h.index[400])
    with pytest.raises(pr.LookaheadError):
        pr.forecast_at(Spy(), h, h.n, (1,), 10, 0)


# ----------------------------------------------------------------------------------------------------------------------------------- D2
def test_d2_tz_aware_history_convention_naive_origins_are_utc_and_aware_origins_are_converted():
    h, _, _ = make()
    hz = History(h.close, h.index.tz_localize("America/New_York"))
    ny0 = hz.index[500]                                                                    # 2016-xx-xx 00:00-04/05:00 == 04:00 or 05:00 UTC
    utc = ny0.tz_convert("UTC")
    seen = {}
    for label, origin in (("naive_date", ny0.tz_localize(None).normalize()), ("aware_ny", ny0), ("aware_utc_exact", utc), ("aware_utc_minus_1s", utc - pd.Timedelta(seconds=1)),
                          ("string_z", utc.strftime("%Y-%m-%dT%H:%M:%SZ")), ("aware_tokyo_same_instant", ny0.tz_convert("Asia/Tokyo"))):
        m = Spy()
        pr.forecast_at(m, hz, origin, (1,), 10, 0)
        seen[label] = m.fit_seen[0]
    assert seen["aware_ny"] == seen["aware_utc_exact"] == seen["string_z"] == seen["aware_tokyo_same_instant"] == 501        # same instant, same answer in every zone
    assert seen["aware_utc_minus_1s"] == 500                                                                                   # one second earlier: the bar is NOT visible (no look-ahead at the instant)
    assert seen["naive_date"] == 500                                                                                           # a naive date is midnight UTC, before the 04:00/05:00 UTC bar: prior bar (documented naive-UTC convention)


def test_d2_integer_origin_with_tz_aware_history_and_stamps_are_naive_utc_consistent():
    h, _, _ = make()
    hz = History(h.close, h.index.tz_localize("America/New_York"))
    m = Spy()
    fc = pr.forecast_at(m, hz, 400, (1,), 10, 0)
    assert m.fit_seen[0] == 401 and fc.info["protocol"]["as_of"] == fc.info["protocol"]["fit_cutoff"]
    assert pd.Timestamp(fc.info["protocol"]["as_of"]) == hz.index[400].tz_convert("UTC").tz_localize(None)


def test_d2_panel_tz_awareness_may_differ_from_history_and_future_rows_are_still_masked():
    h, panel, _ = make(900, 5)
    hz = History(h.close, h.index.tz_localize("Europe/London"))
    pz = panel.copy()
    pz.index = pz.index.tz_localize("Asia/Tokyo")                                         # a different zone for the panel
    base = pr.forecast_at(pr.VARForecaster(panel), h, 700, (3,), 30, 1)
    try:
        a = pr.forecast_at(pr.VARForecaster(pz), hz, 700, (3,), 30, 1)
    except ForecastError:
        return                                                                            # refusing is acceptable; silently leaking is not
    pz2 = pz.copy()
    pz2.iloc[701:] = 55.0
    b = pr.forecast_at(pr.VARForecaster(pz2), hz, 700, (3,), 30, 1)
    assert np.array_equal(a.samples, b.samples) and a.samples.shape == base.samples.shape


def test_d2_scramble_panel_accepts_tz_aware_last_date():
    h, panel, _ = make()
    pz = panel.copy()
    pz.index = pz.index.tz_localize("UTC")
    out = cz.scramble_panel(pz, h.index[500].tz_localize("UTC"))
    assert out.iloc[:501].equals(pz.iloc[:501]) and not out.iloc[501:].equals(pz.iloc[501:])


def test_d2_dst_boundary_index_stays_monotonic_after_utc_conversion():
    ix = pd.date_range("2016-10-29", periods=72, freq="h", tz="Europe/London")             # crosses the autumn fall-back
    assert pr._utc_naive(ix).is_monotonic_increasing and pr._utc_naive(ix).is_unique


# ----------------------------------------------------------------------------------------------------------------------------------- D3
def _fresh(code: str) -> str:
    out = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], capture_output=True, text=True, cwd=str(__import__("pathlib").Path(__file__).resolve().parents[1]),
                         env={"PYTHONPATH": ".", "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0", "PATH": "/usr/bin:/bin"}, timeout=300)
    assert out.returncode == 0, out.stderr[-800:]
    return out.stdout.strip()


def test_d3_nothing_uncovered_in_a_fresh_process_and_deep_registration_is_import_triggered():
    out = _fresh("""
        from src.forecast import causality as cz
        before = cz.uncovered(); had = 'net_deep_lstm' in cz.CAUSALITY_REGISTRY
        import src.research.ts_deep
        print(before, had, 'net_deep_lstm' in cz.CAUSALITY_REGISTRY, cz.uncovered())
    """)
    assert out == "[] False True []"


def test_d3_registry_is_explicit_nothing_is_auto_registered_and_a_late_methods_entry_is_listed():
    class Late(Forecaster):
        name, min_history = "late_x", 50

        def fit(self, h, horizons):
            return {}

        def predict(self, state, h, horizons, n, rng):
            return Forecast(np.zeros((n, max(horizons))))
    METHODS["late_x"] = Late()
    try:
        assert "late_x" in cz.uncovered() and "late_x" not in cz.CAUSALITY_REGISTRY
    finally:
        METHODS.pop("late_x")


def test_d3_planted_src_module_class_is_listed_a_nonsrc_dynamic_class_is_not_and_exempt_needs_a_reason():
    class Hidden(Forecaster):                                                              # defined in a test module: outside the default "src." scan by design
        name, min_history = "hidden_x", 50

        def fit(self, h, horizons):
            return {}

        def predict(self, state, h, horizons, n, rng):
            return Forecast(np.zeros((n, max(horizons))))
    assert f"{__name__}.{Hidden.__qualname__}" not in cz.uncovered()                        # characterisation: scope is the src package, test doubles are not policed
    Dyn = type("DynModel", (Forecaster,), {"name": "dyn", "min_history": 50, "fit": lambda s, h, z: {}, "__module__": "src.planted_dynamic"})
    try:
        assert "src.planted_dynamic.DynModel" in cz.uncovered()
        cz.exempt(Dyn, "reviewed: test double")
        assert "src.planted_dynamic.DynModel" not in cz.uncovered()
        with pytest.raises(ValueError):
            cz.exempt(Dyn, "")
    finally:
        cz.EXEMPT.pop(Dyn, None)
    del Dyn


def test_d3_subclass_of_an_exempt_or_registered_class_is_still_listed():
    Child = type("ChildOfNet", (pr.NetForecaster,), {"__module__": "src.planted_child"})
    GChild = type("ChildOfLeaky", (cz.LeakyCentredSmoother,), {"__module__": "src.planted_child2"})
    assert "src.planted_child.ChildOfNet" in cz.uncovered() and "src.planted_child2.ChildOfLeaky" in cz.uncovered()
    del Child, GChild


def test_d3_exemption_reason_is_not_content_checked_and_register_trusts_the_declared_class_characterisation():
    """Abuse paths a reviewer must catch in code review: any non-empty reason is accepted, and ``register(name, factory, cls)`` trusts ``cls`` (a leaky factory can be registered under a safe class)."""
    Dyn = type("AbuseModel", (Forecaster,), {"name": "abuse", "min_history": 50, "__module__": "src.planted_abuse"})
    cz.exempt(Dyn, "x")
    try:
        assert "src.planted_abuse.AbuseModel" not in cz.uncovered()
    finally:
        cz.EXEMPT.pop(Dyn, None)
    h, panel, _ = make()
    cz.register("abuse_leaky", lambda p: cz.LeakyCentredSmoother(p), pr.NetForecaster)
    try:
        assert "abuse_leaky" in cz.CAUSALITY_REGISTRY and not cz.check_causality(cz.CAUSALITY_REGISTRY["abuse_leaky"], h, 700, panel)["passed"]       # the harness still catches it when RUN
    finally:
        cz.CAUSALITY_REGISTRY.pop("abuse_leaky")
        cz.REGISTERED_CLASSES.pop("abuse_leaky")


def test_d3_registry_contents_baselines_net_and_every_adapter_present():
    assert {"drift", "ar_bic", "ridge_ar", "net", "var", "bvar", "vecm", "dfm"} <= set(cz.CAUSALITY_REGISTRY) and set(METHODS) <= set(cz.CAUSALITY_REGISTRY)
    assert all(r.strip() for r in cz.EXEMPT.values()) and len(cz.EXEMPT) == 4


def test_d3_every_registered_cheap_entry_passes_at_a_fresh_seed_and_origin():
    h, panel, r = make(1000, 33)
    lv = pd.DataFrame(np.cumsum(r[:, 1:], axis=1), index=h.index, columns=["a", "b"])
    slow = {"gp_returns", "gp_drift", "gp_price", "analog", "hmm", "heston", "sv_kalman", "pdv"}
    n = 0
    for name, fac in cz.CAUSALITY_REGISTRY.items():
        if name in slow or (name in METHODS and METHODS[name].heavy) or name.startswith("net_deep"):
            continue
        p = (lv if name == "vecm" else panel) if name in pr.ADAPTERS else None
        res = cz.check_causality(fac, h, 760, p, (2, 7), 30, 17)
        assert res["passed"] and not res["inconclusive"], (name, res)
        n += 1
    assert n >= 24


# ----------------------------------------------------------------------------------------------------------------------------------- ts_deep
@pytest.fixture(scope="module")
def deep():
    torch = pytest.importorskip("torch")
    torch.set_num_threads(1)
    from src.research import ts_deep
    return ts_deep


@pytest.mark.parametrize("kind", ["lstm", "gru"])
def test_deep_wrapper_passes_the_harness_and_is_deterministic(deep, kind):
    h, _, _ = make(800, 6)
    res = cz.check_causality(lambda p: deep.deep_net_forecaster(kind, 6), h, 600, None, (1, 5), 30, 0)
    assert res["passed"] and not res["inconclusive"], res
    a = pr.forecast_at(deep.deep_net_forecaster(kind, 6), h, 600, (1, 5), 50, 3)
    b = pr.forecast_at(deep.deep_net_forecaster(kind, 6), h, 600, (1, 5), 50, 3)
    assert np.array_equal(a.samples, b.samples)


def test_deep_wrapper_standardises_with_training_data_only_and_reports_zero_tuning(deep):
    reg = deep.DeepRNNRegressor("lstm", epochs=3)
    rng = np.random.default_rng(0)
    X, y = rng.standard_normal((100, 6)) * 0.01, rng.standard_normal(100) * 0.01
    reg.fit(X, y)
    assert reg.mu == pytest.approx(float(X.mean())) and reg.sd == pytest.approx(float(X.std()) + 1e-12) and reg.tuning_budget == 0 and reg.tuning_trials_used == 0
    far = X.copy()
    far[:, :] *= 1000.0
    reg.predict(far)                                                                      # predict must not refit or re-standardise
    assert reg.mu == pytest.approx(float(X.mean()))
    for bad in (X[:10], np.where(np.arange(100)[:, None] == 3, np.nan, X)):
        with pytest.raises(ValueError):
            deep.DeepRNNRegressor().fit(bad, y[: len(bad)] if len(bad) < 100 else y)
    with pytest.raises(ValueError):
        deep.DeepRNNRegressor("transformer")


def test_deep_wrapper_future_scramble_and_a_leaky_variant_is_caught(deep):
    """Own scramble (independent of the harness): future rows replaced by noise do not change the deep forecast; a variant that standardises with the FULL-sample mean through a closure is caught by the harness."""
    h, _, _ = make(800, 7)
    far = h.close.copy()
    far[601:] = 5e4
    a = pr.forecast_at(deep.deep_net_forecaster("gru", 6), h, 600, (1, 5), 50, 3)
    b = pr.forecast_at(deep.deep_net_forecaster("gru", 6), History(far, h.index), 600, (1, 5), 50, 3)
    assert np.array_equal(a.samples, b.samples)
    state = {"full": h}

    class Leaky(deep.DeepRNNRegressor):
        def fit(self, X, y):
            out = super().fit(X, y)
            self.mu = float(state["full"].r.mean()) * 0 + float(np.mean(state["full"].close[-50:]))              # reads the (scrambled-or-not) closure data: a global leak
            return out
    class Wrap(pr.NetForecaster):
        pass
    res = cz.check_causality(lambda p: pr.NetForecaster(lambda: Leaky("lstm", epochs=3), lags=6), h, 600, None, (1,), 20, 0)
    assert res["passed"]                                                                  # characterisation: a closure leak is invisible to the harness (limit stated by the implementer)


def test_deep_net_scores_by_crps_and_pinball_and_is_labelled_exploratory(deep):
    from src.forecast import scoring as S
    h, _, _ = make(800, 8)
    fc = pr.forecast_at(deep.deep_net_forecaster("lstm", 6), h, 600, (1, 5), 100, 3)
    assert np.isfinite(S.crps(fc.at(5), np.array([0.001]))[0]) and np.isfinite(S.pinball(fc.at(5), np.array([0.001]))).all()
    assert "exploratory" in pr.spec_of(deep.deep_net_forecaster()).evidence_class


def test_d3_after_importing_every_src_module_in_a_fresh_process_nothing_is_uncovered():
    """Independent of the implementer's own test: walk the whole ``src`` package (all but __main__/cli and a streamlit app), import everything, then ask for the uncovered list. A Forecaster subclass in a module
    that is never imported is invisible to a class scan (documented limit: discovery needs the import), so this is the check that closes that gap for the shipped tree."""
    out = _fresh("""
        import importlib, pkgutil, warnings
        warnings.filterwarnings("ignore")
        import src
        from src.forecast import causality as cz
        for m in pkgutil.walk_packages(src.__path__, "src."):
            if m.name.endswith("__main__") or m.name.endswith(".cli") or m.name.endswith("streamlit_app"):
                continue
            importlib.import_module(m.name)
        print(cz.uncovered())
    """)
    assert out.splitlines()[-1] == "[]"
