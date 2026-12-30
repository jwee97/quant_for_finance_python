"""Reviewed fixtures for the automatic probe (``tests/time_autoprobe.py``): the NON-time arguments (and, where the generic value does not fit, the valid time arguments) that make a baseline call of a point-in-time
sensitive function succeed, so that the bad-value battery can be run against it. A fixture builds FRESH objects on every call (a function may mutate its input). Key: ``module:qualname`` without the ``src.`` prefix.
A function without a fixture is probed only when the generic builder (defaults and annotation-driven dummies) works; the rest is listed in ``tests/time_autoprobe_skipped.txt``."""
from __future__ import annotations

import numpy as np
import pandas as pd

IDX = pd.bdate_range("2030-01-02", periods=300)


def _frame(cols=("A", "B", "C", "D", "E", "F"), n=300, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(0, 0.01, (n, len(cols))), index=IDX[:n], columns=list(cols))


def _labels() -> pd.DataFrame:
    pos = np.arange(0, 200)
    return pd.DataFrame({"t0": IDX[pos], "t1": IDX[np.minimum(pos + 5, 299)]})


def _vintages() -> pd.DataFrame:
    return pd.DataFrame({"reference_date": ["2030-01-02", "2030-01-02", "2030-02-01"], "available_at": ["2030-01-20", "2030-02-10", "2030-03-01"], "value": [1.0, 1.1, 2.0], "vintage": [0, 1, 0]})


def _events() -> pd.DataFrame:
    return pd.DataFrame({"timestamp": IDX[:12], "instrument_id": ["X"] * 12, "event_type": ["quote"] * 12, "bid": [1.0] * 12, "ask": [1.1] * 12})


FIXTURES = {
    "features.returns:rolling_correlation": lambda: {"returns": _frame(), "reference": "A", "window": 60},
    "features.pca:rolling_explained_variance": lambda: {"returns": _frame(), "window": 120, "step": 21, "n_components": 2},
    "probability.evt:gev_return_level": lambda: {"fit": {"xi": 0.1, "mu": 0.0, "sigma": 1.0}, "period": 10.0},
    "ml.intervals:label_ends": lambda: {"positions": np.arange(30)},
    "ml.intervals:label_frame": lambda: {"dates": IDX[:60], "positions": np.arange(30)},
    "ml.intervals:purged_kfold_rows": lambda: {"positions": np.arange(100), "horizon": 3},
    "alphalab.ic:lagged_ic": lambda: {"signal": _frame(seed=1), "returns": _frame(seed=2), "lags": (1, 2, 3)},
    "ml.splitters:purged_kfold_splits": lambda: {"n": 300, "n_splits": 5},
    "ml.splitters:embargoed_split": lambda: {"n": 300, "test_fraction": 0.2},
    "ml.splitters:walk_forward_splits": lambda: {"n": 300, "first_test": 150, "step": 30},
    "ml.splitters:cpcv_splits": lambda: {"n": 300, "n_groups": 6, "n_test_groups": 2},
    "validation.cpcv:cpcv_splits": lambda: {"n": 300},
    "ops.cv:cpcv_splits": lambda: {"n": 300},
    "ops.cv:purged_kfold": lambda: {"n": 300},
    "validation.walk_forward:purged_kfold_indices": lambda: {"index": IDX},
    "ml.targets:forward_vol": lambda: {"returns": _frame(), "h": 10},
    "ml.targets:forward_return": lambda: {"prices": (1 + _frame()).cumprod(), "h": 5},
    "ml.targets:forward_drawdown": lambda: {"prices": (1 + _frame()).cumprod(), "h": 5},
    "ml.targets:label_end": lambda: {"dates": IDX[:100], "trading_dates": IDX, "horizon": 5},
    "ml.transfer:label_end": lambda: {"dates": IDX[:100], "trading_dates": IDX, "horizon": 5},
    "ml.notrade:decision_dates": lambda: {"index": IDX, "frequency": "monthly"},
    "research.integrity:overlapping_labels": lambda: {"n_dates": 200, "horizon": 5, "train_positions": np.arange(100), "test_positions": np.arange(110, 150)},
    "network.leadlag:lagged_cross_correlation": lambda: {"x": _frame().to_numpy()},
    "validation.permutation:lagged_pair": lambda: {"x": _frame()["A"], "y": _frame(seed=3)["A"]},
    "validation.permutation:circular_shift_test": lambda: {"values": np.random.default_rng(0).normal(size=300), "flag": np.random.default_rng(1).random(300) > 0.5, "n_shifts": 50},
    "execution_sim.settlement:settlement_lag": lambda: {"asset_class": "equity"},
    "data.health:check_point_in_time": lambda: {"period_end": pd.Series(IDX[:5]), "available": pd.Series(IDX[10:15])},
    "alphalab.combine:signal_corr_known": lambda: {"zs": {"a": _frame(seed=1), "b": _frame(seed=2)}, "upto": 200},
    "ml.pit:known_value": lambda: {"records": _vintages(), "reference_date": "2030-01-02", "at": "2030-03-01"},
    "ml.pit:vintage_asof": lambda: {"records": _vintages(), "decision": "us_equity", "decision_dates": IDX[:40]},
    "ml.sessions:known_on": lambda: {"release_instants": pd.DatetimeIndex(["2030-01-20", "2030-02-10"]), "values": pd.Series([1.0, 2.0]), "decision": "us_equity", "decision_dates": IDX[:40]},
    "ml.sessions:release_known": lambda: {"release": pd.DatetimeIndex(["2030-01-20", "2030-02-10"]), "decision": "us_equity", "decision_dates": IDX[:40]},
    "ml.sessions:decision_instants": lambda: {"decision": "us_equity", "dates": IDX[:40]},
    "ml.sessions:information_lag": lambda: {"session": "us_equity", "decision": "us_equity"},
    "research.datalayer:align_asof": lambda: {"series": {"a": pd.DataFrame({"available_at": ["2030-01-02", "2030-01-10"], "value": [1.0, 2.0]})}, "decision_times": ["2030-01-05", "2030-01-12"]},
    "alphalab.registry:pit_violations": lambda: {"panel": _frame(), "info_times": pd.DataFrame(_frame().index.to_numpy()[:, None].repeat(6, 1), index=IDX, columns=list("ABCDEF"))},
    "marketdata.contracts:stale_flags": lambda: {"events": _events()},
    "portfolio.dynamic_covariance:walk_forward_dynamic_covariance": lambda: {"returns": _frame(n=300), "origins": IDX[250:260], "min_train": 200, "models": ("ogarch",)},
    # --- Phase II: instruments.master / dataplatform.revisions / dataplatform.temporal (receivers below; INS-00000001 has ticker AAA, INS-00000002 has a delisting known 2030-12-01)
    "instruments.master:InstrumentMaster.add_instrument": lambda: {"asset_class": "equity", "issuer_id": "ISS-B"},
    "instruments.master:InstrumentMaster.add_identifier": lambda: {"instrument_id": "INS-00000001", "scheme": "cusip", "value": "037833100"},
    "instruments.master:InstrumentMaster.change_identifier": lambda: {"instrument_id": "INS-00000001", "scheme": "ticker", "new_value": "BBB", "exchange": "NYSE"},
    "instruments.master:InstrumentMaster.record_event": lambda: {"instrument_id": "INS-00000001", "kind": "listing"},
    "instruments.master:InstrumentMaster.delist": lambda: {"instrument_id": "INS-00000001"},
    "instruments.master:InstrumentMaster.declare_coverage": lambda: {"key": "ticker", "status": "complete"},
    "instruments.master:InstrumentMaster.coverage": lambda: {"key": "ticker"},
    "instruments.master:InstrumentMaster.resolve": lambda: {"scheme": "ticker", "value": "AAA", "exchange": "NYSE"},
    "instruments.master:InstrumentMaster.identifiers": lambda: {"instrument_id": "INS-00000001"},
    "instruments.master:InstrumentMaster.history": lambda: {"instrument_id": "INS-00000001", "scheme": "isin"},
    "instruments.master:InstrumentMaster.terminal_policy": lambda: {"instrument_id": "INS-00000002"},
    "instruments.master:InstrumentMaster.universe_on": lambda: {},
    "instruments.master:InstrumentMaster.manifest_entries": lambda: {"instrument_ids": ["INS-00000002"]},
    "instruments.master:occ_symbol": lambda: {"root": "AAPL", "right": "C", "strike": 150.0},
    "instruments.master:universe_events": lambda: {"master": _master()},
    "instruments.master:delisting_policy": lambda: {"master": _master(), "instrument_id": "INS-00000002", "known_at": "2030-12-15"},
    "instruments.master:import_security_master_rows": lambda: {"master": _bare_master(), "securities": [{"security_id": 1, "ticker": "AAA", "exchange": "NYSE"}], "aliases": []},
    "instruments.master:universe_announcements": lambda: {"master": _master()},
    "fundamentals.store:PeriodStatement.__init__": lambda: {"fiscal_period": "FY", "period_end": "2030-06-30", "values": {"revenue": 1.0}, "filing_date": "2030-08-15", "accepted_date": "2030-08-15", "publication_date": "2030-08-16"},
    "ml.datasets:declare_development_end": lambda: {"ds": _dataset_stub(), "end": "2030-06-28"},
    "finml.cv:purge_train": lambda: {"labels": _event_labels(), "train": np.arange(60, 120), "test_blocks": [np.arange(20, 40)]},
    "finml.cv:purged_folds": lambda: {"labels": _event_labels()},
    "finml.cv:cpcv_event_splits": lambda: {"labels": _event_labels()},
    "ml.horizon_combo:horizon_weights": lambda: {"ic": {1: _ic(), 5: _ic(1)}, "lag": 1},
    "ml.horizon_combo:ic_by_horizon": lambda: {"scores_by_h": {1: _frame(seed=3), 5: _frame(seed=4)}, "prices": 100 * (1 + _frame(seed=5)).cumprod(), "lag": 1},
    "derivatives.validation:walk_forward": lambda: {"returns_by_setting": {"a": _frame(seed=6)["A"], "b": _frame(seed=7)["B"]}},
    "alphalab.combine:walk_forward_combination": lambda: {"signals": {"a": _frame(seed=8), "b": _frame(seed=9)}, "forward": _frame(seed=10), "min_history": 100, "refit_every": 20, "min_assets": 4},
    "execution_sim.settlement:settlement_lag": lambda: {"asset_class": "us_equity", "trade_date": "2030-03-05"},
    "ml.sessions:release_instant": lambda: {"dates": IDX[:20], "local_time": __import__("datetime").time(9, 0), "tz": "America/New_York"},
    "ml.sessions:release_known": lambda: {"release": __import__("src.ml.sessions", fromlist=["x"]).release_instant(IDX[:20], __import__("datetime").time(9, 0), "America/New_York"), "decision": "us_equity", "decision_dates": IDX[:20]},
    "ml.sessions:asof_panel": lambda: {"frame": _frame(n=40), "sessions": "us_equity", "decision": "us_equity"},
    "ml.targets:make_target": lambda: {"name": "excess_ret_5", "prices": 100 * (1 + _frame(seed=11)).cumprod(), "returns": _frame(seed=11)},
    "ml.splitters:walk_forward_splits": lambda: {"n": 300, "first_test": 150, "step": 30, "purge": 5, "window": "expanding"},
    "ml.execution:decision_weights": lambda: {"weights": _frame(seed=12).abs(), "returns": _frame(seed=13), "investable": None, "bt_cfg": {"rebalance": "monthly"}, "lag_total": 1},
    "network.similarity:labels_as_of": lambda: {"dated": pd.DataFrame({"asset": ["X", "Y"], "effective_from": pd.to_datetime(["2030-01-02", "2030-03-01"]), "label": ["a", "b"]}), "day": "2030-02-01"},
    "instruments.fx:fx_forward": lambda: {"base": "EUR", "quote": "USD", "value_date_": pd.Timestamp("2031-06-30"), "strike": 1.1},
    "ml.targets:make_targets": lambda: {"names": ["excess_ret_5"], "prices": 100 * (1 + _frame(seed=11)).cumprod(), "returns": _frame(seed=11)},
    "ml.calibration:walk_forward_calibrate": lambda: {"p": pd.Series(np.random.default_rng(31).uniform(0.2, 0.8, 300), IDX), "y": pd.Series((np.random.default_rng(32).uniform(size=300) > 0.5).astype(float), IDX),
                                                      "label_end": pd.Series(IDX[np.minimum(np.arange(300) + 5, 299)], IDX), "refit_dates": [IDX[250], IDX[280]], "min_calibration": 50},
    "ml.robustness:segment_labels_for": lambda: {"ctx_dates": IDX[:100], "plan_labels": pd.Series(["train"] * 60 + ["test"] * 40, IDX[:100])},
    "research.adapters:vintage_snapshot": lambda: {"records": _vintages(), "as_of": "2030-03-15", "name": "gdp"},
    "alphalab.registry:SignalRegistry.as_of": lambda: {"name": "s", "date": "2030-03-01"},
    "ml.realism:BorrowBook.available": lambda: {"security_id": "S1", "date": "2030-03-01"},
    "ml.realism:BorrowBook.rate": lambda: {"security_id": "S1", "date": "2030-03-01"},
    "assets.crypto_store:CryptoStore.book_asof": lambda: {"venue": "v", "instrument": "i", "ts": "2030-03-01"},
    "assets.crypto_store:CryptoStore.book_asof_decision": lambda: {"venue": "v", "instrument": "i", "ts": "2030-03-01"},
    "instruments.master:UniverseResult.__init__": lambda: {"ids": (), "excluded_no_listing": (), "coverage": "complete", "hindsight": False},
    "research.temporal_bridge:bitemporal_records": lambda: {"store": _bitemporal_store(), "series": "x", "entity": "A"},
    "dataplatform.revisions:RevisionStore.append": lambda: {"series": "x", "value": 1.0},
    "dataplatform.revisions:RevisionStore.as_of": lambda: {"valid_from": "2030-01-02", "valid_to": "2030-01-03"},
    "dataplatform.revisions:RevisionStore.history": lambda: {"series": "x", "valid_time": "2030-01-02"},
    "dataplatform.temporal:TemporalRecord.__init__": lambda: {f: "2030-03-01T00:00:00Z" for f in ("event_time", "valid_time", "valid_end", "publication_time", "receipt_time", "known_time", "available_time", "revision_time", "ingestion_time")},
}


def _event_labels() -> pd.DataFrame:
    return pd.DataFrame({"pos0": np.arange(120), "pos1": np.arange(120) + 4})


def _ic(seed: int = 0) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(0.02, 0.1, 300), IDX)


def _dataset_stub():
    """A bare object with the one attribute ``declare_development_end`` touches (``meta``): a dataset needs a full bundle to build, and only the record of the date is being probed."""
    class _Stub:
        meta: dict = {}

        def __init__(self):
            self.meta = {}
    return _Stub()


def _bitemporal_store():
    from src.research.datalayer import BitemporalStore
    st = BitemporalStore()
    st.append("x", "A", "2030-01-01", "2030-01-02", 1.0)
    st.append("x", "A", "2030-01-01", "2030-12-02", 2.0)
    return st


def _bare_master():
    from src.instruments.master import InstrumentMaster
    return InstrumentMaster()


def _master():
    """A fresh master: INS-00000001 (ticker AAA on NYSE, an ISIN known 2030-12-01, coverage complete, later incomplete/unavailable declarations) and INS-00000002 (delisted 2030-06-01, known 2030-12-01)."""
    m = _bare_master()
    for k in ("ticker", "cusip", "isin", "universe"):
        m.declare_coverage(k, "complete", "1990-01-01")
    m.declare_coverage("ticker", "incomplete", "2030-02-01", known_at="2030-12-01")
    m.declare_coverage("ticker", "unavailable", "2030-06-01", known_at="2030-01-01")
    a = m.add_instrument("equity", "ISS-A", "2000-01-01")
    m.add_identifier(a, "ticker", "AAA", "2000-01-01", exchange="NYSE")
    m.add_identifier(a, "isin", "US0378331005", "2000-01-01", known_at="2030-12-01")
    b = m.add_instrument("equity", "ISS-C", "2000-01-01")
    m.add_identifier(b, "ticker", "CCC", "2000-01-01", exchange="NYSE")
    m.record_event(b, "delisting", "2030-06-01", known_at="2030-12-01", terminal_policy="missing")
    return m


def _revision_store():
    import tempfile

    from src.dataplatform.revisions import RevisionStore
    s = RevisionStore(tempfile.mkdtemp() + "/raw", "ecb", "euro_fx_reference_rates")
    s.append_many([("x", "2030-01-02", "2030-02-01", 1.0), ("x", "2030-01-02", "2030-12-01", 2.0), ("x", "2030-02-10", "2030-02-15", 3.0), ("x", "2030-11-01", "2030-12-01", 4.0)])
    return s


# a method's receiver when the class cannot be built without arguments or needs state for a valid baseline call; key "module:Class" (no ``src.``)
def _tmp() -> str:
    import tempfile
    return tempfile.mkdtemp(prefix="autoprobe_")


def _signal_registry():
    from src.alphalab.registry import SignalRegistry
    reg = SignalRegistry(_tmp())
    reg.register("s", _frame(n=60, seed=21))
    return reg


RECEIVERS = {
    "alphalab.registry:SignalRegistry": _signal_registry,
    "ml.realism:BorrowBook": lambda: __import__("src.ml.realism", fromlist=["x"]).BorrowBook(pd.DataFrame({"S1": np.full(300, 1000.0)}, index=IDX), pd.DataFrame({"S1": np.full(300, 0.02)}, index=IDX)),
    "assets.crypto_store:CryptoStore": lambda: __import__("src.assets.crypto_store", fromlist=["x"]).CryptoStore(_tmp()),
    "instruments.master:InstrumentMaster": _master,
    "dataplatform.revisions:RevisionStore": _revision_store,
}



# ---------------------------------------------------------------------------------------------------------------------------------- Phase II temporal v2 / latency / cache, Wave 3 inference (additive: round 14)
def _ts(text="2030-03-01T00:00:00Z"):
    return pd.Timestamp(text)


def _v2_policy_kwargs() -> dict:
    from src.dataplatform.latency import DelayRule
    return {"policy_id": "probe.policy", "version": 1, "basis": "assumed", "source": "synthetic probe", "timestamp_fields": ("event_time",), "delay": DelayRule("fixed", delay_seconds=3600.0), "data_type": "price_bar",
            "assumptions": ("the vendor delivers one hour after the bar",), "uncertainty": "plus or minus ten minutes"}


def _tagged(payload):
    from src.experiment import cache as cc
    from src.experiment.verdict import EnvironmentRestrictions, judge
    return judge("fc", "forecast.ml_neural", [], cc._payload_hash(payload), "exploratory", policy_id="ml.forward_return.neural",
                 env=EnvironmentRestrictions.from_environ({}))[1]


_KEY = "exec-v2:" + "ab" * 32
_LEDGER = {"schema": "consumed-holdouts-v1", "holdouts": [{"holdout_id": "h", "assets": ["ZZZ"], "covers_from": "2008-01-02", "covers_through": "2008-12-31"}]}


def _losses(seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(1.0, 0.2, 120), rng.normal(1.0, 0.2, 120)


def _real_v1_record():
    from src.dataplatform.temporal import TemporalRecord
    return TemporalRecord(event_time="2030-03-01T00:00:00Z", valid_time="2030-03-01T00:00:00Z", known_time="2030-03-02T00:00:00Z", available_time="2030-03-02T00:00:00Z") if False else _v1_stub()


def _v1_stub():
    from src.dataplatform.temporal import TemporalRecord
    return TemporalRecord(**{f: "2030-03-01T00:00:00Z" for f in ("event_time", "valid_time", "valid_end", "publication_time", "receipt_time", "known_time", "available_time") if f in TemporalRecord.__dataclass_fields__})


FIXTURES.update({
    "dataplatform.latency:AvailabilityResult.__init__": lambda: {"available_at": _ts(), "status": "observed", "policy_identity": "probe.policy:1"},
    "dataplatform.latency:DelayRule.__init__": lambda: {"kind": "fixed", "delay_seconds": 3600.0, "release_time": None},
    "dataplatform.latency:LatencyPolicy.__init__": lambda: _v2_policy_kwargs(),
    "dataplatform.temporal_v2:ScheduledRecord.__init__": lambda: {"kind": "scheduled_announcement", "announced_at": _ts("2030-01-01T00:00:00Z"), "available_at": _ts("2030-01-02T00:00:00Z"), "scheduled_for": _ts("2030-03-01T00:00:00Z"), "target_time": None, "effective_time": None,
                                                                    "revision_time": None},
    "dataplatform.temporal_v2:TemporalRecordV2.__init__": lambda: {"event_time": _ts("2030-03-01T00:00:00Z"), "valid_time": _ts("2030-03-01T00:00:00Z"), "valid_end": None, "source_known_at": _ts("2030-03-02T00:00:00Z"),
                                                                   "available_at": _ts("2030-03-02T00:00:00Z"), "revision_time": None, "decision_time": None, "latency_policy": None},
    "dataplatform.temporal_v2:from_v1": lambda: {"rec": _v1_stub(), "known_time_as": "source_known_at"},
    "dataplatform.temporal_v2:read_record": lambda: {"m": {"schema_version": 2, "event_time": "2030-03-01T00:00:00Z", "valid_time": "2030-03-01T00:00:00Z"}, "known_time_as": None},
    "experiment.cache:ArtifactCache.get": lambda: {"key": _KEY, "holdout_ledger": _LEDGER, "assets": ["AAPL"], "window": ("2030-01-01T00:00:00Z", "2030-06-01T00:00:00Z")},
    "experiment.cache:ArtifactCache.put": lambda: {"key": _KEY, "payload": {"w": 1}, "artifact": _tagged({"w": 1}), "holdout_ledger": _LEDGER, "assets": ["AAPL"], "window": ("2030-01-01T00:00:00Z", "2030-06-01T00:00:00Z")},
    "research.temporal_bridge:strict_append": lambda: {"store": _revision_store(), "series": "x", "valid_time": "2030-03-01T00:00:00Z", "known_time": "2030-03-02T00:00:00Z", "value": 1.0,
                                                       "received_at": "2030-03-02T01:00:00Z"},
    "validation.dependent_resampling:ljung_box": lambda: {"x": np.random.default_rng(0).normal(size=120), "max_lag": 5},
    "validation.dm_tests:clark_west": lambda: {"actual": np.random.default_rng(1).normal(size=120), "restricted": np.random.default_rng(2).normal(size=120), "unrestricted": np.random.default_rng(3).normal(size=120), "horizon": 1, "lag": 4},
    "validation.dm_tests:diebold_mariano": lambda: {"loss_a": _losses(1)[0], "loss_b": _losses(1)[1], "horizon": 1, "lag": 4},
    "validation.dm_tests:giacomini_white": lambda: {"loss_a": _losses(2)[0], "loss_b": _losses(2)[1], "horizon": 1, "lag": 4},
    "validation.dm_tests:hac_variance": lambda: {"d": np.random.default_rng(4).normal(size=120), "lag": 3},
    "validation.dm_tests:long_run_covariance": lambda: {"z": np.random.default_rng(5).normal(size=(120, 2)), "lag": 3},
    "validation.dm_tests:resolve_lag": lambda: {"lag": 4, "horizon": 1, "n": 120, "kernel": "bartlett"},
    "validation.inference_adapter:forecast_comparison": lambda: {"loss_a": _losses(3)[0], "loss_b": _losses(3)[1], "horizon": 1},
    "derivatives.synthetic:generate_market": lambda: {"n_days": 30},                       # a cheap baseline (the default 504 days takes over a minute under load and was skipped)
    "engine.synthetic:synthetic_multi_asset_market": lambda: {"n_days": 30, "with_options": False},
    "validation.inference_report:inference_stamp": lambda: {"method": "hac", "lag": 5},
    "validation.inference_report:panel_interval": lambda: {"values": np.random.default_rng(3).normal(size=60), "entity": np.repeat(np.arange(6), 10), "period": np.tile(np.arange(10), 6)},
    "validation.inference_studies:clark_west_task": lambda: {"rng": np.random.default_rng(6), "beta": 0.0},
    "validation.inference_studies:mcs_task": lambda: {"rng": np.random.default_rng(7), "n": 60, "m": 3, "shift": 0.0, "statistic": "T_max", "n_boot": 49},
})
RECEIVERS["experiment.cache:ArtifactCache"] = lambda: __import__("src.experiment.cache", fromlist=["x"]).ArtifactCache(__import__("tempfile").mkdtemp(prefix="autoprobe_"))


# ---------------------------------------------------------------------------------------------------------------------------------- Wave 4f: foundation-model adapter (research.ts_foundation)
def _tf():
    return __import__("src.research.ts_foundation", fromlist=["x"])


FIXTURES.update({
    "research.ts_foundation:IdentityRecord.__init__": lambda: {"model_name": "m", "version": "1", "checksum_sha256": "0" * 64, "contamination_note": "synthetic", "training_cutoff": "2020-01-01"},
    "research.ts_foundation:check_evaluation_window": lambda: {"record": _tf().IdentityRecord("m", "1", "0" * 64, "2000-01-01", "synthetic"), "first_origin": pd.Timestamp("2030-01-02")},
    "research.ts_foundation:StubBackend.predict_quantiles": lambda: {"context": np.random.default_rng(0).standard_normal(200) * 0.01, "horizon": 5, "levels": (0.05, 0.5, 0.95)},
    "research.ts_foundation:StubBackend.predict_samples": lambda: {"context": np.random.default_rng(0).standard_normal(200) * 0.01, "horizon": 5, "n": 20, "seed": 0},
})


FIXTURES.update({
    "research.temporal_bridge:read_revisions": lambda: {"store": _revision_store(), "mode": "point_in_time", "series": "x", "known_at": "2030-12-15T00:00:00Z", "valid_from": "2030-01-01T00:00:00Z", "valid_to": "2030-12-31T00:00:00Z"},
})
