"""Independent verification, S05.1.03 / S05.1.05 / S05.1.07, round 13 (verifier; not the implementer).

Rounds 10-12 sampled callables by name and each fixer round closed the listed instances while new instances of the same classes appeared at callables nobody had probed. Round 13 changes the method:
a CLASS-LEVEL audit. An AST pass enumerates every public function, method and constructor under ``src`` that has a numeric parameter whose name says lag / shift / embargo / purge / horizon / skip / delay /
lookback / window / periods / step / offset / gap and whose value reaches a shift, slice, rolling window, range or index (2,841 parameters of 1,799 callables carry a count-like numeric name; 1,224 of them,
in 851 callables, reach such a sink). Each one that is not covered by ``checked_counts`` or a validating call was attacked with -1 / 0 / 2.5 / True / NaN / a huge value, on synthetic frames, and judged by
PERTURBATION (do the output rows before a cut change when only the input rows after the cut are rewritten?), by an independent oracle, or by the exception type. The defects found are the pins below.

Every pin is a STRICT xfail (``XF``): it documents a defect that is open at the tip; a fix turns it into XPASS = failure, so the pin has to be removed with the fix. Check them with
``pytest --runxfail``: each must fail for the reason in its mark, and nothing else in the file may fail. CONTROLS (unmarked) pass today and show the harness is not trivially failing. Every defect test is
written as "refuses the value OR leaks nothing" so that a fix by refusal and a fix by correct semantics both pass. Synthetic data only; the protected NVDA/MU segment is never touched.
"""

import copy
import dataclasses
import importlib
import inspect
import json
import os
import pickle
import re
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

warnings.filterwarnings("ignore")
XF = lambda reason: pytest.mark.xfail(strict=True, reason=reason)                    # noqa: E731
REFUSAL = (ValueError, TypeError)
T = pd.Timestamp
SEED = 20261224
IDX = pd.bdate_range("2020-01-01", periods=500)
CUT = 300


def _frame(seed, k=8):
    return pd.DataFrame(np.random.default_rng(seed).normal(0, 0.01, (500, k)), IDX, [f"A{i}" for i in range(k)])


R0, R1 = _frame(SEED), _frame(SEED + 1)
P0 = 100 * (1 + R0).cumprod()


def _later(x):
    """The same input with every row from CUT on rewritten (positive multiplicative noise); rows before CUT are untouched."""
    if isinstance(x, (pd.DataFrame, pd.Series)) and len(x) == 500:
        y = x.copy()
        y.iloc[CUT:] = y.iloc[CUT:].to_numpy() * np.exp(np.random.default_rng(1).normal(0, 0.5, y.iloc[CUT:].shape))
        return y
    return x.copy() if isinstance(x, (pd.DataFrame, pd.Series)) else x


def _earlier_rows(o):
    if isinstance(o, (pd.DataFrame, pd.Series)):
        o = o.loc[o.index < IDX[CUT]] if isinstance(o.index, pd.DatetimeIndex) else o.iloc[:0]
        return np.asarray(o.to_numpy(dtype=float, na_value=np.nan)).ravel()
    if isinstance(o, dict):
        return np.concatenate([_earlier_rows(v) for v in o.values()] + [np.zeros(0)])
    if isinstance(o, (list, tuple)):
        return np.concatenate([_earlier_rows(v) for v in o] + [np.zeros(0)])
    return np.zeros(0)


def refuses_or_causal(call, inputs):
    """``call(**inputs)`` refuses (ValueError/TypeError) or its output rows before CUT do not change when the inputs from CUT on are rewritten. A raw crash is a failure of its own."""
    try:
        a = _earlier_rows(call(**{k: (v.copy() if isinstance(v, (pd.DataFrame, pd.Series)) else v) for k, v in inputs.items()}))
    except REFUSAL:
        return True
    b = _earlier_rows(call(**{k: _later(v) for k, v in inputs.items()}))
    assert len(a) == len(b) and len(a) > 0, "the harness could not compare rows"
    return bool(np.allclose(np.nan_to_num(a, nan=-9), np.nan_to_num(b, nan=-9), atol=1e-12))


# ====================================================================================================================== controls
def test_control_the_perturbation_probe_is_quiet_for_a_causal_function_and_loud_for_a_forward_one():
    from src.features.momentum import total_return_momentum
    assert refuses_or_causal(lambda prices: total_return_momentum(prices, 5, 1), {"prices": P0})
    assert not refuses_or_causal(lambda prices: prices.shift(-1), {"prices": P0})


@pytest.mark.parametrize("path,kw,bad", [
    ("src.backtest.execution:apply_execution_lag", {"weights": R0.abs()}, ("lag", -1)),
    ("src.derivatives.volstrat:realised_forward", {"spot": P0.iloc[:, 0]}, ("horizon", -1)),
    ("src.ml.targets:forward_return", {"prices": P0, "h": 5}, ("lag", -1)),
    ("src.alphalab.attribution:selection_sizing_timing", {"weights": R1.abs(), "returns": R0}, ("lag", -1)),
    ("src.signals.alpha_engine:forward_returns", {"returns": R0}, ("horizon", -1)),
    ("src.ml.sizing:calibration", {"score": R1, "returns": R0, "horizon": 5}, ("lag", -1)),
    ("src.alphalab.economics:signal_book", {"signal": R1, "returns": R0}, ("lag", -1)),
    ("src.network.compare:rank_ic", {"score": R1, "returns": R0}, ("lag", -1)),
])
def test_control_callables_that_the_earlier_rounds_decorated_still_refuse_a_negative_count(path, kw, bad):
    mod, fn = path.split(":")
    f = getattr(importlib.import_module(mod), fn)
    with pytest.raises(REFUSAL):
        f(**kw, **{bad[0]: bad[1]})


# ====================================================================================================================== A. look-ahead through a negative count, at callables no earlier round reached
@pytest.mark.parametrize("which", ["total_return_momentum.skip", "log_momentum.skip"])
@XF("the momentum builders shift the price panel by a negative skip / lookback and return a value stamped t computed from prices after t (volatility_scaled_momentum was fixed in round 12, its two callees were not)")
def test_momentum_builders_refuse_a_negative_skip_or_lookback_or_do_not_read_later_rows(which):
    from src.features import momentum as m
    name, param = which.split(".")
    f = getattr(m, name)
    assert refuses_or_causal(lambda prices: f(prices, **({"lookback": 5, "skip": 1} | {param: -1})), {"prices": P0}), f"{which}=-1 stamps t with a price from after t"


@XF("signal_library shifts prices by a negative skip: the signal at t reads prices after t")
def test_signal_library_refuses_a_negative_skip_or_does_not_read_later_rows():
    from src.alphalab.discover import signal_library
    assert refuses_or_causal(lambda prices: signal_library(prices, skip=-1), {"prices": P0})


@XF("combine_strategy_returns shifts the blend weights by lag=-1: the weight held at t is the one computed at t+1")
def test_combine_strategy_returns_refuses_a_negative_lag_or_does_not_read_later_rows():
    from src.signals.combine import combine_strategy_returns
    assert refuses_or_causal(lambda returns: combine_strategy_returns(returns, lag=-1), {"returns": R0})


@XF("matured_ic(horizon=-1) shifts the IC series backwards: the IC 'known on t' is the one of t+1")
def test_matured_ic_refuses_a_negative_horizon_or_does_not_read_later_rows():
    from src.signals.alpha_engine import matured_ic
    assert refuses_or_causal(lambda fwd, signal: matured_ic(signal, fwd, -1), {"fwd": R0, "signal": R1})


@XF("select_schedule(embargo<0): the selection window then ends AFTER the refit date and ranks candidates on days that have not happened")
def test_select_schedule_refuses_a_negative_embargo_or_ignores_the_days_after_the_refit_date():
    from src.ml.simulation import select_schedule
    rng = np.random.default_rng(5)
    a, b = pd.Series(rng.normal(0, .01, 600), pd.bdate_range("2020-01-01", periods=600)), pd.Series(rng.normal(0, .01, 600), pd.bdate_range("2020-01-01", periods=600))
    start = a.index[400]
    a2 = a.copy()
    a2.iloc[400:] = 0.05 * np.sign(rng.normal(size=200)) + 0.02
    try:
        x = select_schedule({"a": a, "b": b}, [start], [{"id": "a"}, {"id": "b"}], "a", embargo=-20)
        y = select_schedule({"a": a2, "b": b}, [start], [{"id": "a"}, {"id": "b"}], "a", embargo=-20)
    except REFUSAL:
        return
    assert x == y, "the score of a candidate at the refit date changed when only later days were rewritten"


@XF("time_ordered_selection(horizon<=-1) uses rows [0, train_end - (horizon - 1)): rows at and after train_end (rows_used > train_end)")
def test_time_ordered_selection_refuses_a_negative_horizon_or_never_reads_rows_after_train_end():
    from src.mathlib.infotheory import time_ordered_selection
    rng = np.random.default_rng(11)
    X = rng.normal(size=(300, 5))
    y = X[:, 0] + rng.normal(size=300)
    try:
        r = time_ordered_selection(X, y, 200, 2, -60)
    except REFUSAL:
        return
    assert r["rows_used"] <= 200, f"rows_used={r['rows_used']} reads past train_end=200"


@XF("fit_apply_regime_alpha(horizon<0): cut = train_end - horizon lies after train_end, so the slopes are fitted on rows that are 'after the training end'")
def test_fit_apply_regime_alpha_refuses_a_negative_horizon_or_fits_only_before_train_end():
    from src.models.regime_policy import fit_apply_regime_alpha
    rng = np.random.default_rng(12)
    sig, fwd = rng.normal(size=400), rng.normal(size=400)
    P = np.column_stack([np.full(400, .5), np.full(400, .5)])
    fwd2 = fwd.copy()
    fwd2[250:] = 5 * sig[250:]
    try:
        a = fit_apply_regime_alpha(sig, fwd, P, 250, -30)["slopes"]
        b = fit_apply_regime_alpha(sig, fwd2, P, 250, -30)["slopes"]
    except REFUSAL:
        return
    assert np.allclose(a, b), "the fitted slopes changed when only outcomes after train_end were rewritten"


@XF("triple_barrier_events(entry_lag<0) enters before the event (pos_entry < pos0): the label is measured from a price the decision could not have traded at")
def test_triple_barrier_events_refuses_a_negative_entry_lag_or_enters_no_earlier_than_the_event():
    from src.finml.events import triple_barrier_events
    rng = np.random.default_rng(13)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, .01, 600))), pd.bdate_range("2020-01-01", periods=600))
    tgt = pd.Series(0.02, close.index)
    try:
        out = triple_barrier_events(close, close.index[100:200:20], tgt, vertical_bars=5, entry_lag=-2)
    except REFUSAL:
        return
    assert (out["pos_entry"] >= out["pos0"]).all()


@XF("delay_report.timing(execution_lag<0) reports fills BEFORE the decision (calendar_days -2.0) instead of refusing")
def test_delay_timing_refuses_a_negative_execution_lag_or_reports_no_fill_before_the_decision():
    from src.ml.delay_report import timing
    try:
        out = timing(IDX, IDX[50:100:10], -2)
    except REFUSAL:
        return
    assert out["calendar_days"]["max"] >= 0 and out["calendar_days"]["mean"] >= 0


@XF("signal_predictiveness(horizon=-1) regresses the signal on the PAST change of the target: slope t = -390, correlation -0.999 on pure noise, reported as predictiveness")
def test_signal_predictiveness_refuses_a_non_positive_horizon_or_finds_nothing_in_noise():
    from src.derivatives.volstrat import signal_predictiveness
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2020-01-01", periods=600)
    r = pd.Series(rng.normal(0, .01, 600), idx)
    try:
        out = signal_predictiveness(r, r.cumsum(), -1)
    except REFUSAL:
        return
    assert abs(out["t"]) < 5, f"t={out['t']:.1f}: the signal 'predicts' the change that produced it"


# ====================================================================================================================== B. a negative lag silently switches the overlap correction off
def _ma2(n=400):
    e = np.random.default_rng(3).normal(size=n + 5)
    return e[:-5] + 0.6 * e[1:-4] + 0.6 * e[2:-3]


@pytest.mark.parametrize("which", ["derivatives.volstrat.hac_mean", "fundamentals.evaluate.newey_west", "ml.inference.long_run_variance"])
@XF("a negative HAC lag count is treated as 0 (no overlap correction): the result equals lags=0 and understates the long-run variance of an MA(2) series by ~30%")
def test_hac_estimators_refuse_a_negative_lag_count(which):
    mod, fn = which.rsplit(".", 1)
    f = getattr(importlib.import_module("src." + mod), fn)
    x = _ma2()
    if fn == "long_run_variance":
        call = lambda L: f(x - x.mean(), L)                                                 # noqa: E731
    elif fn == "hac_mean":
        call = lambda L: f(x, lags=L)["se"]                                                 # noqa: E731
    else:
        call = lambda L: list(f(pd.Series(x), L).values())[1]                              # noqa: E731
    base = call(0)
    try:
        v = call(-3)
    except REFUSAL:
        return
    assert not np.isclose(v, base), "lags=-3 silently equals lags=0: the overlap correction was switched off"


# ====================================================================================================================== C. a wrong exception (or a raw crash) on a non-positive count
def _w(path, kw, param, value):
    mod, fn = path.split(":")
    f = getattr(importlib.import_module("src." + mod), fn)
    return lambda: f(**kw, **{param: value})


_SER = P0.iloc[:, 0]
_RESID_IC = pd.DataFrame(np.random.default_rng(4).normal(0, .1, (500, 2)), IDX, ["a", "b"])
_PROBS = pd.DataFrame(np.c_[np.full(500, .5), np.full(500, .5)], IDX, ["r0", "r1"])
RAW = (IndexError, ZeroDivisionError, OverflowError, KeyError, AttributeError, RuntimeError, UnboundLocalError)
WRONG_EXC = [
    ("derivatives.volstrat:har_forecast", {"spot": _SER}, "horizon", -1),
    ("stats.timeseries:arch_lm", {"x": R0.iloc[:, 0].to_numpy()}, "lags", -1),
    ("stats.regression:rolling_ols", {"y": R0.iloc[:, 0], "X": R0.iloc[:, 1:3]}, "window", -1),
    ("probability.resampling:optimal_block_length", {"x": R0.iloc[:, 0].to_numpy()}, "max_lag", -1),
    ("features.returns:ljung_box", {"returns": R0}, "lags", -1),
    ("portfolio.engine.distributional:density_forecast_scenarios", {"returns": R0}, "horizon", -1),
    ("ml.dro:calibrate_inflation", {"returns": R0}, "horizon", -1),
    ("ml.features:fracdiff", {"prices": P0, "d": 0.4}, "window", -1),
    ("features.mean_reversion:variance_ratio", {"series": _SER}, "lag", 0),
    ("alphalab.combine:regime_weights", {"ic": _RESID_IC, "probs": _PROBS, "min_history": 20, "min_mass": 5}, "horizon", -5),
    ("probability.montecarlo:simulate_ou", {"x0": 0.0, "kappa": 1.0, "theta": 0.0, "sigma": 0.2, "horizon": 1.0, "n_paths": 3}, "steps", -1),
    ("probability.sde:simulate_cir", {"v0": 0.04, "kappa": 1.0, "theta": 0.04, "xi": 0.2, "horizon": 1.0, "n_paths": 3}, "steps", -1),
]


@pytest.mark.parametrize("path,kw,param,value", WRONG_EXC, ids=[f"{w[0].split(':')[1]}({w[2]}={w[3]})" for w in WRONG_EXC])
@XF("a non-positive count reaches the body and crashes with a raw IndexError / ZeroDivisionError / OverflowError instead of a ValueError that names the parameter")
def test_a_non_positive_count_is_refused_with_a_value_error_not_a_raw_crash(path, kw, param, value):
    try:
        _w(path, kw, param, value)()
    except REFUSAL:
        return
    except RAW as exc:
        pytest.fail(f"{path} {param}={value}: raw {type(exc).__name__}: {str(exc)[:80]}")


# ====================================================================================================================== D. the holdout guard (synthetic bundle only)
@pytest.fixture(scope="module")
def _holdout(tmp_path_factory):
    from src.ml import experiments as xe, registry as rg
    from tests.ml_helpers import make_bundle
    from tests.test_ml_holdout_controls import BASE, plan_for_data
    bundle = make_bundle(6, 1300, seed=21, alpha=1.0)
    reg = rg.Registry(tmp_path_factory.mktemp("ml13") / "ml")
    plan = plan_for_data(reg, bundle)
    dev = xe.run_experiment(BASE, bundle=bundle, registry=reg, explain=False, robustness=False, stop_after="validation")
    return {"bundle": bundle, "reg": reg, "plan": plan, "dev": dev, "BASE": BASE, "xe": xe}


def test_control_feature_ic_refuses_every_cut_it_cannot_show_to_be_in_the_development_segment(_holdout):
    from src.ml import explainability as xp, research_controls as rc
    ds = _holdout["dev"].dataset
    dev_end = pd.Timestamp(ds.meta["development_end"])
    last = ds.Y[ds.target].unstack("asset").index.max()
    xp.feature_ic(ds, until=dev_end - pd.Timedelta(days=30))                                  # the guard is not simply refusing everything
    for bad in (dev_end + pd.Timedelta(days=1), last - pd.Timedelta(days=10), last, pd.NaT, "", float("nan"), None):
        with pytest.raises(rc.HoldoutAccessError):
            xp.feature_ic(ds, until=bad)
    legacy = dataclasses.replace(ds, meta={k: v for k, v in ds.meta.items() if k != "development_end"})   # a dataset from before the field existed
    with pytest.raises(rc.HoldoutAccessError):
        xp.feature_ic(legacy, until=dev_end - pd.Timedelta(days=30))
    from src.ml.datasets import declare_development_end
    before = ds.meta["development_end"]
    declare_development_end(ds, dev_end + pd.Timedelta(days=200))                              # a later declaration cannot widen the look
    assert ds.meta["development_end"] == before


def test_control_a_direct_run_and_a_finalisation_cannot_read_a_reserved_history(_holdout):
    from src.ml import optimization as opt, research_controls as rc
    with pytest.raises(_holdout["xe"].ExperimentError, match="protects"):
        _holdout["xe"].run_experiment(_holdout["BASE"], bundle=_holdout["bundle"], registry=_holdout["reg"], explain=False, robustness=False)
    with pytest.raises(rc.HoldoutAccessError):
        opt.finalize(_holdout["BASE"], {}, bundle=_holdout["bundle"], registry=_holdout["reg"])


@XF("a DEVELOPMENT run (stop_after='validation') whose split puts validation_fraction=0.55, test=0, forward=0 predicts every date of the frozen plan's reserved test and forward segments, "
    "is labelled 'development' and writes nothing to the access ledger: the reservation covers dates, the development path never compares its predicted dates with it")
def test_a_development_run_cannot_predict_dates_inside_a_reservation_by_moving_the_split(_holdout):
    from src.ml import research_controls as rc
    cfg = copy.deepcopy(_holdout["BASE"])
    cfg["split"] = {**cfg["split"], "validation_fraction": 0.55, "test_fraction": 0.0, "forward_fraction": 0.0}
    reserved_from = pd.Timestamp(_holdout["dev"].report["segments"]["plan"]["test"]["start"])
    log_before = len([a for a in rc.access_log(_holdout["reg"]) if a["access_kind"] in ("exposure", "evaluate")])
    try:
        run = _holdout["xe"].run_experiment(cfg, bundle=_holdout["bundle"], registry=_holdout["reg"], explain=False, robustness=False, stop_after="validation")
    except (_holdout["xe"].ExperimentError, rc.HoldoutAccessError, ValueError):
        return
    reached = run.train.predictions.index.get_level_values(0).max()
    logged = len([a for a in rc.access_log(_holdout["reg"]) if a["access_kind"] in ("exposure", "evaluate")]) > log_before
    assert reached < reserved_from or logged or run.report["holdout"]["status"] != "development", \
        f"predictions reach {reached.date()}, inside the reservation that starts {reserved_from.date()}, and the run is labelled {run.report['holdout']['status']!r} with nothing in the ledger"


@XF("feature_registry.feature_table(ds) ranks every feature against the target over EVERY labelled date, the reserved test and forward segments included: the table changes when only reserved labels change, "
    "and nothing refuses it (feature_ic, the guarded twin, does)")
def test_feature_table_refuses_or_does_not_read_labels_after_the_development_end(_holdout):
    from src.ml import feature_registry as fr
    ds = _holdout["dev"].dataset
    dev_end = pd.Timestamp(ds.meta["development_end"])
    Y2 = ds.Y.astype(float).copy()
    late = Y2.index.get_level_values(0) > dev_end
    Y2.loc[late, :] = np.random.default_rng(0).normal(size=(int(late.sum()), Y2.shape[1]))
    try:
        a, b = fr.feature_table(ds), fr.feature_table(dataclasses.replace(ds, Y=Y2))
    except REFUSAL:
        return
    except Exception as exc:                                                                    # HoldoutAccessError is a ControlError, not necessarily a ValueError
        from src.ml import research_controls as rc
        if isinstance(exc, rc.HoldoutAccessError):
            return
        raise
    assert all(abs((x.get("mean_ic") or 0) - (y.get("mean_ic") or 0)) < 1e-12 for x, y in zip(a, b)), "the screen changed when only the reserved labels changed"


def test_the_holdout_guard_is_not_an_access_control_a_caller_can_widen_the_stored_development_end_directly(_holdout):
    """CHARACTERISATION of a disclosed limitation (not a pin): the development end lives in a plain dict, so ``ds.meta['development_end'] = ...`` widens what ``feature_ic`` will read."""
    from src.ml import explainability as xp
    ds = dataclasses.replace(_holdout["dev"].dataset, meta=dict(_holdout["dev"].dataset.meta))
    last = ds.Y[ds.target].unstack("asset").index.max()
    ds.meta["development_end"] = str((last + pd.Timedelta(days=5)).date())
    cut = last - pd.Timedelta(days=10)                                                          # inside the reserved segment
    xp.feature_ic(ds, until=cut)                                                                # accepted: documented, not detectable by this guard


# ====================================================================================================================== E. records with two time fields: ordering at construction
A_, B_ = T("2024-01-02"), T("2024-03-04")


def _mod(m):
    return importlib.import_module("src." + m)


ORDERED = {
    "research.units.Conversion(observed_at<=available_at)": lambda a, b: _mod("research.units").Conversion(1.0, "USD", 1.1, "EUR", 1.1, A_, a, b, 0.0, False, False),
    "engine.orders.Order(submitted_at<=arrival_at)": lambda a, b: _mod("engine.orders").Order("X", 1.0, submitted_at=a, arrival_at=b),
    "fundamentals.filings.base.FilingRef(period_end<=filed_at)": lambda a, b: _mod("fundamentals.filings.base").FilingRef("s", "US", "c", "d", period_end=str(a.date()), filed_at=str(b.date())),
    "fundamentals.importer.ir.Fact(period_start<=period_end)": lambda a, b: _mod("fundamentals.importer.ir").Fact("c", 1.0, period_end=str(b.date()), period_start=str(a.date())),
    "fundamentals.importer.model.FinancialPeriod(start_date<=end_date)": lambda a, b: _mod("fundamentals.importer.model").FinancialPeriod(str(b.date()), str(a.date())),
    "assets.provenance.Provenance(observed_at<=as_of)": lambda a, b: _mod("assets.provenance").Provenance("k", "s", observed_at=str(a), as_of=str(b)),
    "research.pipeline.StageRecord(as_of<=recorded_at)": lambda a, b: _mod("research.pipeline").StageRecord("data", "a", a, recorded_at=b),
    "instruments.master.IdentifierAssertion(valid_from<=valid_to)": lambda a, b: _mod("instruments.master").IdentifierAssertion(1, "i", "ticker", "X", "N", str(a.date()), str(b.date()), "2024-01-01"),
    "utils.dates.DateWindow(start<=end)": lambda a, b: _mod("utils.dates").DateWindow("w", a, b),
    "marketdata.models.BarsRequest(start<=end)": lambda a, b: _mod("marketdata.models").BarsRequest("X", start=str(a.date()), end=str(b.date())),
}
ALREADY_ORDERED = {
    "ml.realism.Listing(start<end)": lambda a, b: _mod("ml.realism").Listing("s", "T", a, b),
    "ml.realism.Timeline(decision<=submitted)": lambda a, b: _mod("ml.realism").Timeline(a, b, b + pd.Timedelta(days=1), "close", "c"),
    "research.contracts.ExecutionPlan(decision<=first_fill)": lambda a, b: _mod("research.contracts").ExecutionPlan("p", "d", a, b, "next_open", ()),
    "marketdata.store.PriceSnapshot(timestamp<=available_at)": lambda a, b: _mod("marketdata.store").PriceSnapshot("X", "s", a, b, 1., 1., 1., 1., 1., pd.Timedelta(0)),
    "fundamentals.store.PeriodStatement(period_end<=filing_date)": lambda a, b: _mod("fundamentals.store").PeriodStatement("FY", str(a.date()), {"a": 1}, filing_date=str(b.date())),
}


@pytest.mark.parametrize("name", sorted(ALREADY_ORDERED))
def test_control_records_whose_two_time_fields_are_ordered_refuse_a_swap(name):
    f = ALREADY_ORDERED[name]
    f(A_, B_)
    with pytest.raises(REFUSAL):
        f(B_, A_)


@pytest.mark.parametrize("name", sorted(ORDERED))
@XF("the record accepts its two time fields in the impossible order (swap mutation): an observation available before it was made, a filing before its period ended, a window that ends before it starts")
def test_a_record_with_two_time_fields_refuses_the_swapped_order(name):
    f = ORDERED[name]
    f(A_, B_)                                                                                   # the ordered pair is accepted: the harness builds a valid record
    with pytest.raises(REFUSAL):
        f(B_, A_)


def test_control_temporal_record_validate_refuses_every_swapped_invariant():
    from src.dataplatform.temporal import TemporalError, TemporalRecord
    a, b = T("2024-01-02", tz="UTC"), T("2024-03-04", tz="UTC")
    for early, late in [("event_time", "publication_time"), ("publication_time", "receipt_time"), ("receipt_time", "known_time"), ("publication_time", "available_time"), ("receipt_time", "ingestion_time")]:
        TemporalRecord(**{early: a, late: b}).validate()
        with pytest.raises(TemporalError):
            TemporalRecord(**{early: b, late: a}).validate()
    with pytest.raises(TemporalError):
        TemporalRecord(valid_time=b, valid_end=a).validate()


# ====================================================================================================================== F. manifest, lineage and PipelineRun tamper
def _store(tmp):
    from src.research.datalayer import DatasetVersions
    dv = DatasetVersions(Path(tmp))
    v1 = dv.commit("d", pd.DataFrame({"a": [1., 2, 3]}), known_at="2024-01-05")["version"]
    v2 = dv.commit("d", pd.DataFrame({"a": [1., 2, 3, 4]}), parent=v1, known_at="2024-02-05")["version"]
    v3 = dv.commit("d", pd.DataFrame({"a": [9., 9, 9, 9, 9]}), parent=v2, known_at="2024-03-05")["version"]
    return dv, Path(tmp), (v1, v2, v3)


def _rewrite(root, name, ver, reseal=False, **fields):
    from src.research.datalayer import DatasetVersions
    p = root / name / ver / "manifest.json"
    os.chmod(p, 0o644)
    m = json.loads(p.read_text())
    m.update(fields)
    if reseal:
        m["manifest_sha256"] = DatasetVersions._seal(m)                                          # the attacker knows the public algorithm
    p.write_text(json.dumps(m, sort_keys=True, indent=1))


def test_control_tampering_that_does_not_recompute_the_seal_a_deleted_parent_and_a_foreign_symlink_are_detected(tmp_path):
    dv, root, (v1, v2, v3) = _store(tmp_path / "a")
    assert dv.verify("d", v3)["ok"]
    _rewrite(root, "d", v2, known_at="2020-01-01")
    assert not dv.verify("d", v2)["ok"] and not dv.verify("d", v3)["ok"], "a rewritten known_at (no reseal) must break the version and its child"
    dv, root, (v1, v2, v3) = _store(tmp_path / "b")
    shutil.rmtree(root / "d" / v1)
    assert any("missing" in p for p in dv.verify("d", v3)["problems"])
    with pytest.raises(Exception):
        dv.lineage("d", v3)
    dv, root, (v1, v2, v3) = _store(tmp_path / "c")
    (root / "g").mkdir()
    os.symlink(root / "d" / v1, root / "g" / v1)                                                 # the same version directory presented under another dataset name
    assert not dv.verify("g", v1)["ok"]
    d = root / "d" / v1
    os.chmod(d / "data.parquet", 0o644)
    os.remove(d / "data.parquet")
    pd.DataFrame({"a": [7., 7, 7]}).to_parquet(root / "other.parquet")
    os.symlink(root / "other.parquet", d / "data.parquet")                                       # a symlink to different content
    assert not dv.verify("d", v1)["ok"]


def test_control_a_duplicate_commit_keeps_the_first_availability_stamp(tmp_path):
    dv, root, (v1, v2, v3) = _store(tmp_path / "a")
    again = dv.commit("d", pd.DataFrame({"a": [1., 2, 3]}), known_at="2023-01-01")
    assert again["version"] == v1 and again["known_at"].startswith("2024-01-05")


@XF("verify() does not re-check the ordering that commit() enforces: a child version whose manifest was resealed with a known_at BEFORE its parent's verifies as ok (the lazy attacker who rewrites one manifest "
    "and recomputes its seal is not caught by the ancestry check, which only compares hashes)")
def test_verify_flags_a_child_version_known_before_its_parent_even_when_the_seal_is_recomputed(tmp_path):
    dv, root, (v1, v2, v3) = _store(tmp_path)
    _rewrite(root, "d", v2, reseal=True, known_at="2023-06-01")                                  # v1 is known 2024-01-05, so v2 now claims to be known 7 months earlier than its parent
    r = dv.verify("d", v2)
    assert not r["ok"], "a child known before its parent verifies"


def test_limitation_a_resealed_manifest_is_not_detectable_the_seal_is_a_hash_not_a_signature(tmp_path):
    """CHARACTERISATION of the disclosed limitation: an attacker who rewrites ``known_at`` (consistently with the parent order) and recomputes the public seal is not detected."""
    dv, root, (v1, v2, v3) = _store(tmp_path)
    _rewrite(root, "d", v2, reseal=True, known_at="2024-01-06")
    assert dv.verify("d", v2)["ok"] is True


def _run():
    from src.research.pipeline import PipelineRun
    r = PipelineRun("r1", T("2024-01-10"))
    r.add("data", "d1", T("2024-02-01"))                                                         # dated after the decision: look-ahead
    assert r.problems()
    return r


@pytest.mark.parametrize("how", ["setattr", "copy.copy", "deepcopy", "pickle"])
def test_control_pipeline_run_fixed_fields_refuse_ordinary_reassignment_on_copies_too(how):
    r = _run()
    c = {"setattr": r, "copy.copy": copy.copy(r), "deepcopy": copy.deepcopy(r), "pickle": pickle.loads(pickle.dumps(r))}[how]
    for field, value in (("decision_time", T("2025-01-01")), ("mode", "prospective"), ("run_id", "other")):
        with pytest.raises(AttributeError):
            setattr(c, field, value)


def test_limitation_pipeline_run_can_be_changed_by_object_setattr_dict_writes_replace_and_a_subclass():
    """CHARACTERISATION of what the frozen fields do NOT stop (documented, not pinned: Python gives no way to forbid them): ``object.__setattr__``, ``__dict__``, ``dataclasses.replace`` (a new run
    with the SAME run_id, a different decision time and the SAME records dict), a subclass overriding ``__setattr__``, and in-place edits of ``records``."""
    from src.research.pipeline import PipelineRun
    r = _run()
    object.__setattr__(r, "decision_time", T("2025-01-01"))
    assert not r.problems()
    r = _run()
    r.__dict__["decision_time"] = T("2025-01-01")
    assert not r.problems()
    r = _run()
    c = dataclasses.replace(r, decision_time=T("2025-01-01"))
    assert c.run_id == r.run_id and c.records is r.records and not c.problems() and r.problems()

    class Sub(PipelineRun):
        def __setattr__(self, n, v):
            object.__setattr__(self, n, v)
    s = Sub("r1", T("2024-01-10"))
    s.add("data", "d1", T("2024-02-01"))
    s.decision_time = T("2025-01-01")
    assert not s.problems()
    r = _run()
    r.records.pop("d1")
    assert not r.problems()


# ====================================================================================================================== G. the two disclosed limitations
def test_control_price_snapshot_ordering_holds_for_every_import_path_a_caller_can_use():
    import subprocess
    import sys
    code = ("import pandas as pd\n{imp}\nT=pd.Timestamp\n"
            "try:\n    PriceSnapshot('X','b',T('2024-03-05'),T('2024-03-01'),1.,1.,1.,1.,1.,pd.Timedelta(0)); print('ACCEPTED')\n"
            "except (ValueError, TypeError): print('REFUSED')\n")
    for imp in ("from src.marketdata.store import PriceSnapshot", "import src.marketdata.store as s; PriceSnapshot = s.PriceSnapshot", "from src.marketdata import PriceSnapshot",
                "import importlib; PriceSnapshot = importlib.import_module('src.marketdata.store').PriceSnapshot"):
        out = subprocess.run([sys.executable, "-c", code.format(imp=imp)], capture_output=True, text=True, cwd=str(Path(__file__).parent.parent), env={**os.environ, "PYTHONPATH": "."}).stdout.strip()
        assert out == "REFUSED", (imp, out)
    loader = ("import importlib.util, pandas as pd\nspec = importlib.util.spec_from_file_location('standalone_store', 'src/marketdata/store.py')\nm = importlib.util.module_from_spec(spec)\n"
              "try:\n    spec.loader.exec_module(m); print('LOADED')\nexcept ImportError:\n    print('IMPORTERROR')\n")
    out = subprocess.run([sys.executable, "-c", loader], capture_output=True, text=True, cwd=str(Path(__file__).parent.parent), env={**os.environ, "PYTHONPATH": "."}).stdout.strip()
    assert out in ("IMPORTERROR", "LOADED"), out                                                  # loading the file outside its package: see the next test for the case that it loads


def test_control_the_standalone_load_of_store_py_cannot_bypass_the_ordering():
    import subprocess
    import sys
    code = ("import importlib.util, pandas as pd\nspec = importlib.util.spec_from_file_location('standalone_store', 'src/marketdata/store.py')\nm = importlib.util.module_from_spec(spec)\n"
            "try:\n    spec.loader.exec_module(m)\nexcept ImportError:\n    print('NOT-LOADABLE'); raise SystemExit\nT=pd.Timestamp\n"
            "try:\n    m.PriceSnapshot('X','b',T('2024-03-05'),T('2024-03-01'),1.,1.,1.,1.,1.,pd.Timedelta(0)); print('ACCEPTED')\n"
            "except (ValueError, TypeError): print('REFUSED')\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(Path(__file__).parent.parent), env={**os.environ, "PYTHONPATH": "."}).stdout.strip()
    assert out in ("NOT-LOADABLE", "REFUSED"), out


def test_control_identity_astype_lines_normalise_the_unit_of_an_already_typed_arrow_column_and_do_not_parse_text():
    """src/dataplatform/identity.py ~132-134: the value is already typed; the cast only changes the unit, so the same instant in us (Arrow) and ns (numpy) hashes alike, and a naive out-of-range
    instant is refused (OutOfBoundsDatetime is a ValueError). The round-8 guard test that flags these two lines is therefore a false positive for the TEXT-parse contract it was written for."""
    import pyarrow as pa
    from src.dataplatform import identity as ident
    arrow = lambda us, tz="UTC": pa.table({"t": pa.array([us], pa.timestamp("us", tz=tz))}).to_pandas(types_mapper=pd.ArrowDtype)        # noqa: E731
    assert ident.frame_hash(arrow(1_700_000_000_000_000)) == ident.frame_hash(pd.DataFrame({"t": pd.to_datetime([1_700_000_000_000_000_000], utc=True)}))
    with pytest.raises(ValueError):
        ident.frame_hash(arrow(253_402_300_800_000_000, None))


@XF("a tz-aware Arrow timestamp outside the nanosecond range (year 10000) is cast to ns by pandas with silent int64 wrap: dataplatform.identity hashes it as 1972-01-01 00:00:00 UTC, so two different "
    "instants share a dataset identity (the naive twin raises OutOfBoundsDatetime, so the tz path is the inconsistent one)")
def test_identity_does_not_wrap_a_tz_aware_arrow_instant_outside_the_nanosecond_range():
    import pyarrow as pa
    from src.dataplatform import identity as ident
    arrow = lambda us: pa.table({"t": pa.array([us], pa.timestamp("us", tz="UTC"))}).to_pandas(types_mapper=pd.ArrowDtype)               # noqa: E731
    try:
        far = ident.frame_hash(arrow(253_402_300_800_000_000))
    except (ValueError, OverflowError):
        return
    assert far != ident.frame_hash(arrow(63_072_000_000_000)), "year 10000 hashes as 1972-01-01"


def test_the_time_parse_allowlist_has_eight_reviewed_entries_each_with_a_stated_reason():
    """The round-6 verifier test ``test_the_guard_walks_all_of_src_and_the_allowlist_has_the_five_entries`` (a verifier-written pin: NOT edited here) expects 5 entries; the list has 8. Each entry was read
    against its code: all eight are dtype casts of an already validated value, allocations that read nothing, or windows whose reach is bounded by the caller (see the report for the line-by-line review)."""
    lines = [ln for ln in Path(__file__).with_name("time_parse_allowlist.txt").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]
    assert len(lines) == 8
    for ln in lines:
        where, reason = ln.split(" | ", 1)
        assert where.count("::") >= 2 and len(reason) >= 60, ln[:80]
        assert Path(__file__).parent.parent.joinpath(where.split("::")[0]).exists()
