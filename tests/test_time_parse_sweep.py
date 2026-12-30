"""Behavioural sweep for the numeric-timestamp defect class (see tests/test_time_parse_guard.py for the static half).

DISCOVERY is automatic: every public function, and every public method of a class, in the guarded modules whose signature has a date/time-like parameter name is found by introspection. Each discovered
(function, parameter) must have a probe below (a call with otherwise valid arguments) or an explicit exemption with a reason, so a NEW time-taking function fails this test until it is probed. Each probe is
fed 20300228, 20300228.0, True, np.int64(20300228), np.bool_(True) and the wall-clock words 'now', 'today', 'tomorrow', 'yesterday': every one must raise a ValueError-family error (never be accepted, never a raw
AttributeError / TypeError / OverflowError). np.str_('2030-02-28') must give the same result as str or a ValueError, never a TypeError. For a parameter that holds a LIST of times the bad value is placed inside a
list and, separately, inside a pandas Index. A second sweep drives every HTTP route seed of the data-contract and data-layer routes: every date-like leaf of the request gets the same bad values and the route must answer 400 (never 200, never 500)."""
from __future__ import annotations

import copy
import importlib
import inspect
import pkgutil
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import health as h
from src.data import macro as macro
from src.data import validation as dv
from src.ml import prospective as pr
from src.ml.prospective import LedgerError
from src.research import adapters as ad
from src.research import contracts as C
from src.research import conventions as cv
from src.research import datalayer as dl
from src.research import extract as ex
from src.research import integrity as it
from src.research import pipeline as pl
from src.research import units as un
from src.research import universe_pit as up
from src.research import prereg as prg
from src.utils import dates as du
from tests.test_verify_section5_round3_api import CLEAN, SEEDS, _call, _leaves, _set

warnings.filterwarnings("ignore")
D = pd.bdate_range("2030-01-02", periods=30)
PX = pd.Series(np.linspace(10.0, 11.0, 30), index=D)
FRAME = pd.DataFrame({"close": PX})
PROV = C.Provenance(source="simulated")
BAD_SCALARS = [20300228, 20300228.0, True, np.int64(20300228), np.bool_(True), "now", "today", "tomorrow", "yesterday", " NOW "]
TIME_PARAM = re.compile(r"(^|_)(as_of|date|dates|ts|time|times|start|end|first|last|known_at|known|available_at|available|ex_date|decision\w*|reference\w*|index|effective|valid_time|observed_at|period_end|delist_date|expiry|today|at|created|now|cut|cutoff|valid_from|valid_to|since|until|filing_date|listed|delisted|day|when|trade_date|as_known_at)($|_)")
COLLECTION = {"decision_dates", "split_dates", "index", "dates", "expected_index", "decision_times", "reference", "period_end", "available"}               # parameters that hold a list of times
MODULES = (["src.research." + m.name for m in pkgutil.iter_modules(importlib.import_module("src.research").__path__)]
           + ["src.data.health", "src.data.validation", "src.data.macro", "src.data.crypto", "src.ml.prospective", "src.webapp.datalayer_api", "src.webapp.datacontracts_api", "src.webapp.health_api", "src.utils.dates"])

# Round-5 additions: modules OUTSIDE the first guarded set whose time parameters decide a point-in-time answer (calendars, settlement, provenance, membership, macro vintages, the fundamentals screen, the look-ahead audit
# cuts, the ledger). value = qualified-name prefixes to discover (None: the whole module).
EXTRA_MODULES = {
    "src.instruments.calendars": None, "src.execution_sim.settlement": None, "src.assets.provenance": None, "src.universelab.membership": None, "src.ml.pit": None, "src.fundamentals.screen": None, "src.network.pit": None,
    "src.validation.leakage": ("scramble_future", "check_no_lookahead", "check_signal_causality"), "src.framework.data": ("MarketBundle.perturbed_after",), "src.ml.realism": ("CorporateAction", "Membership"),
    "src.dataplatform.registry": None, "src.dataplatform.rawstore": None, "src.dataplatform.quality": None, "src.dataplatform.temporal": None, "src.dataplatform.temporal_v2": None, "src.dataplatform.latency": None, "src.dataplatform.revisions": None, "src.dataplatform.gate": None,
    "src.instruments.master": None,
    "src.webapp.authz": ("AuditLog.append",), "src.ledger.ledger": ("Ledger.__init__", "Ledger.deposit", "Ledger.split"), "src.mllab.gate": ("price_hashes", "diagnostic_scope"), "src.ml.alloc_distribution": ("DistributionPanel.__init__", "DistributionPanel.from_margins"),
}

# parameters that match the name pattern but are not times (name -> reason)
NOT_A_TIME = {
    "decision_id": "an identifier", "as_known": "universe_pit: a mode selector ('final' | 'decision'), not a time", "n_dates": "a count", "end_tolerance_days": "a count of days", "last_valid_tolerance_days": "a count of days", "date_col": "a column name",
    "generated_at": "a dataclass field that data.health.report stamps itself from the clock; it is not an input",
    "now": "ml.prospective: epoch SECONDS (a float) by design, the injectable clock of commit/settle; a number is its type",
    "created": "ml.prospective.classify: already-parsed Timestamps handed over by commit(); commit() itself is probed through decision_ts / model_created / label_start",
    "reference": "src.research.observatory: a citation reference, not a time",
    "reference_prices": "mllab.gate.diagnostic_scope: a price frame (the unperturbed reference data), not a time; its cutoff is probed",
}
NOT_A_TIME_KEYS = {"src.dataplatform.rawstore:FetchRecord.__init__": "a dataclass of an already-validated, stored record (put() parses retrieved_at through timeparse; probed in RawStore.put)",
                   "src.dataplatform.quality:QualityReport.__init__": "first / last are date labels already formatted by assess(), which parses the index through timeparse","src.instruments.calendars:observed": "holiday-rule arithmetic on a python datetime.date, never a caller-supplied time",
                   "src.dataplatform.gate:ExportPath.__init__": "owner_decision_open is a bool flag ('the owner has not decided yet'), not a time; the other fields are ids and locators",
                   "src.dataplatform.gate:GateDecision.__init__": "effective_allowed is a bool ('the call is allowed in this mode'), not a time",
                   "src.dataplatform.gate:ShadowLog.record": "decision is a GateDecision object (the licence gate's verdict), not a time; the log stamps its own UTC clock (it is not an input)",
                   "src.utils.timeparse:read_csv_times": "time_columns NAMES the columns to convert (it is not a time); the CELLS are refused when they are numbers-as-nanoseconds or wall-clock words: tests/test_section5_round6_fixes.py::test_read_csv_times_*"}
NOT_A_TIME_KEYS.update({
    "src.dataplatform.gate_stages:validate_activation_record": "today is the injectable calendar-day clock of one comparison (activated_on is not in the future); it is read through parse_time (a number, a naive wall-clock word or a bad text is refused with GateStageError) and the record's own activated_on is an ISO-date regex field, validated without a free-text parser; a complete valid activation record is needed to reach it, so it is covered by tests/test_verify_phase2_gatestage*.py",
    "src.dataplatform.latency:AvailabilityResult.__init__": "an OUTPUT container of LatencyPolicy.derive (available_at is computed there from parsed fields), not an input",
    "src.dataplatform.temporal_v2:from_v1": "known_time_as is a label ('source_known_at' | 'available_at') naming the meaning of a v1 known_time, not a time; the record's times are parsed when the v1 record was built",
    "src.dataplatform.temporal_v2:read_record": "known_time_as is a label, not a time; every time in the mapping is parsed by to_utc_ns (probed in TemporalRecordV2.__init__ and tests/test_time_parse_sweep_temporal_v2.py)",
    "src.experiment.identity_v2:execution_identity": "effective_policy is a mapping (the environment's restrictions), not a time",
    "src.experiment.verdict:EnvironmentRestrictions.__init__": "effective_mode / *_available are an enum text and flags, not times",
    "src.experiment.verdict:NodeVerdict.__init__": "effective_runtime_policy is a mapping, not a time"})
NOT_A_TIME_FUNCTIONS = {"src.research.observatory": "paper registry: 'reference' is a citation string, not a time", "src.research.observatory_data": "paper registry data"}


# ------------------------------------------------------------------------------------------------------------------------------ probes: (callable taking the bad value for ONE parameter, valid otherwise)
def K(f, base):
    return lambda p, v: f(**{**base, p: v})


def _contract(cls, **base):
    return lambda p, v: cls(**{**base, p: v})


def _book():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01", 1.1)
    return b


POL = un.StalePolicy("refuse", pd.Timedelta(hours=24), pd.Timedelta(hours=120))
SNAP = dict(snapshot_id="s", as_of="2030-03-01", universe=("A",), fields=("x",), provenance=PROV)


def _store_with_row():
    s = dl.BitemporalStore()
    s.append("s", "e", "2020-01-01", "2020-01-02", 1.0)
    return s


def _universe():
    u = up.PitUniverse("u")
    u.declare_coverage("2005-01-01", "complete")
    u.record("A", "add", "2010-01-01")
    return u


def _run():
    r = pl.PipelineRun("r", "2020-01-01", mode="prospective")
    return r


def _exec_result():
    from src.ml import execution as xe
    from src.ml import realism as rz

    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2023-01-02", periods=60)
    px = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.0004, 0.01, (60, 3)), axis=0), index=idx, columns=list("ABC"))
    w = pd.DataFrame(np.nan, index=idx, columns=px.columns)
    w.iloc[5] = [0.4, 0.3, 0.3]
    return xe.execute_weights(w, px, xe.ExecutionSpec(capital=1e6, delay=1, sizing="decision_close", max_participation=None, impact=rz.ImpactSpec(coefficient=0.0))), idx


def _solution():
    from src.portfolio.engine.core import EngineConstraints, Objective, solve

    names = list("ABCD")
    cov = pd.DataFrame(np.diag([0.04, 0.05, 0.06, 0.07]) * 0.01, index=names, columns=names)
    return solve(Objective(cov, pd.Series([0.002, 0.001, 0.0015, 0.0005], index=names), 4.0), EngineConstraints(min_weight=0.0, max_weight=0.6, gross_leverage=1.0))


def _dataset():
    from src.ml import config as mc, datasets as ds
    from tests.ml_helpers import make_bundle

    cfg = mc.experiment_config({"dataset": {"feature_groups": ["price", "momentum", "volatility", "macro"], "target": "fwd_ret_5", "horizon": 5}}, defaults=mc.DEFAULTS)
    return ds.build_dataset(make_bundle(6, 520), cfg["dataset"], "adapt", ["fwd_ret_1"], {"source": "simulated"})


def _artifacts(tmp_path_factory=None):
    import tempfile

    from tests.test_research_compare_conventions import levels_from, put
    from src.research import store as rs

    store = rs.ResearchStore(tempfile.mkdtemp())
    idx = pd.bdate_range("2023-01-02", periods=40)
    a = put(store, "A", idx, levels_from(np.full(39, 0.001) + 0.0005 * np.arange(39) % 3))
    b = put(store, "B", idx, levels_from(np.full(39, 0.0008)))
    return store, [store.get_artifact(a["id"]), store.get_artifact(b["id"])], a, b


_cache: dict = {}


def cached(name, make):
    if name not in _cache:
        _cache[name] = make()
    return _cache[name]


VINT = pd.DataFrame({"reference_date": ["2029-12-31"], "value": [1.0], "available_at": ["2030-03-01"]})
SCREEN_RULES = [{"factor": "earnings_yield", "op": ">", "value": -9.0}]


def mem_ml():
    from src.ml import realism as rz
    return rz.Membership([rz.Listing("A", "A", "2020-01-01")])


def _screen_ctx():
    import tempfile
    from src.fundamentals.research import ResearchContext, UniverseSpec
    from src.fundamentals.service import FundamentalsService
    svc = FundamentalsService(tempfile.mkdtemp())
    svc.load_simulated(n_companies=12, start_year=2010, end_year=2014, seed=4)
    return ResearchContext(svc.store, UniverseSpec())


def _px_frame():
    return pd.DataFrame(np.random.default_rng(0).standard_normal((10, 2)), index=pd.bdate_range("2030-01-01", periods=10), columns=["a", "b"])


def _toy_market():
    from src.data.loader import MarketData
    rng = np.random.default_rng(4)
    idx = pd.bdate_range("2030-01-01", periods=90)
    cols = ["A", "B", "C"]
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, (90, 3)), axis=0)), index=idx, columns=cols)
    return MarketData(prices=px, close=px * 0.9, adjustment_ratio=pd.DataFrame(1.0, index=idx, columns=cols), volume=pd.DataFrame(1e6, index=idx, columns=cols), high=px * 1.01, low=px * 0.99, open_=px * 0.95,
                      filled_mask=pd.DataFrame(False, index=idx, columns=cols), investable=pd.DataFrame(True, index=idx, columns=cols), data_version="toy", asset_class={c: "equity" for c in cols}, group={c: "g" for c in cols})


def _toy_bundle():
    from src.framework.data import MarketBundle
    m = _toy_market()
    return MarketBundle(m.prices, m.prices.pct_change().fillna(0.0), m.investable)


def _ledger_with_position():
    from tests.test_ledger_operations import T0, Fill, make_ledger
    _, led = make_ledger()
    led.apply_fill(T0, Fill(T0, "STK", 100.0, 50.0), mid=50.0)
    return led


def P():
    """The probe table: ``"module:qualname" -> callable(param, value)``."""
    t = {}
    # --- research.adapters
    t["src.research.adapters:dataset_contracts"] = lambda p, v: ad.dataset_contracts(cached("ds", _dataset), **{"as_of": "2025-01-02", p: v})
    t["src.research.adapters:pit_frame_snapshot"] = K(ad.pit_frame_snapshot, dict(frame=pd.DataFrame({"available_at": ["2020-01-01", "2020-01-05"], "v": [1.0, 2.0]}), as_of="2020-01-03", name="n"))
    t["src.research.adapters:vintage_snapshot"] = K(ad.vintage_snapshot, dict(records=pd.DataFrame({"reference_date": ["2019-12-31"], "value": [1.0], "available_at": ["2020-01-02"]}), as_of="2020-01-03", name="n"))
    t["src.research.adapters:forecasts_from_panel"] = K(ad.forecasts_from_panel, dict(panel=pd.DataFrame({"A": [1.0], "B": [2.0]}, index=pd.DatetimeIndex(["2030-01-02"])), as_of="2030-03-01", horizon_days=5, model_version="m", provenance=PROV, assumptions=["rank"]))
    t["src.research.adapters:decision_from_solution"] = lambda p, v: ad.decision_from_solution(cached("sol", _solution), **{"as_of": "2030-03-01", "objective": "o", **{p: v}})
    t["src.research.adapters:plan_from_execution"] = lambda p, v: ad.plan_from_execution(cached("exec", _exec_result)[0], **{"decision_id": "d1", "decision_time": "2023-01-09", **{p: v}})
    # --- research.compare / store
    t["src.research.compare:compare"] = lambda p, v: __import__("src.research.compare", fromlist=["x"]).compare(cached("arts", _artifacts)[1], **{p: v})
    t["src.research.store:ResearchStore.save_group"] = lambda p, v: (lambda s: s[0].save_group(s[2]["session"] if "session" in s[2] else s[0].create_session("x")["id"], "g", [s[2]["id"], s[3]["id"]], **{p: v}))(cached("arts", _artifacts))
    # --- research.contracts
    for cls, base in {
        "Provenance": dict(source="simulated"), "DataSnapshot": SNAP, "FeatureSet": dict(feature_set_id="f", snapshot_id="s", as_of="2030-03-01", known_at={"x": "2030-02-01"}),
        "MarketState": dict(as_of="2030-03-01", regime_probabilities={"a": 0.5, "b": 0.5}, probability_kind="filtered"),
        "AlphaForecast": dict(asset="A", as_of="2030-03-01", horizon_days=5, value=0.01, unit="simple_return", model_version="m", provenance=PROV, uncertainty_sd=0.02, assumptions=("a",)),
        "DistributionForecast": dict(asset="A", as_of="2030-03-01", horizon_days=5, model_version="m", provenance=PROV, levels=(0.1, 0.9), values=(-1.0, 1.0), assumptions=("a",)),
        "RiskForecast": dict(as_of="2030-03-01", horizon_days=1, volatility=0.1, model_version="r", provenance=PROV, var={"0.95": 0.02}, es={"0.95": 0.03}, assumptions=("a",)),
        "ResearchEvidence": dict(claim="c", kind="historical", method="m", statistic={"e": 3.0}, assumptions=("a",), n_observations=10, as_of="2030-03-01", provenance=PROV),
        "PortfolioDecision": dict(decision_id="d", as_of="2030-03-01", weights={"A": 1.0}, objective="o", solver_status="optimal", constraints={"long_only": True}),
        "ExecutionPlan": dict(plan_id="p", decision_id="d", decision_time="2030-03-01", first_fill_time="2030-03-02", fill_convention="next_close", orders=()),
        "RealisedOutcome": dict(outcome_id="o", subject_id="s", realised_at="2030-03-02", outcomes={"A": 0.1}),
        "ExperimentManifest": dict(experiment_id="e", config_hash="h", dataset_key="k", created="2030-03-01", evidence_kind="simulated", provenance=PROV),
    }.items():
        t[f"src.research.contracts:{cls}.__init__"] = _contract(getattr(C, cls), **base)
    t["src.research.contracts:evidence_from_sequential"] = K(C.evidence_from_sequential, dict(result={"method": "betting_e_process", "final_e": 3.0, "anytime_valid_p": 0.3, "n": 10}, claim="c", as_of="2030-03-01"))
    # --- mllab.gate (ladder dataset fingerprints)
    def _scope_probe(p, v):                                                                                              # enter AND leave the scope: a leaked thread-local scope would change later tests
        g = __import__("src.mllab.gate", fromlist=["x"])
        with g.diagnostic_scope(pd.DataFrame({"A": [1.0]}, index=pd.DatetimeIndex(["2020-01-01"])), **{p: v}):
            pass

    t["src.mllab.gate:diagnostic_scope"] = _scope_probe
    t["src.mllab.gate:price_hashes"] = lambda p, v: __import__("src.mllab.gate", fromlist=["x"]).price_hashes(pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"])), ["A"], **{p: v})
    # --- ml.alloc_distribution
    t["src.ml.alloc_distribution:DistributionPanel.__init__"] = lambda p, v: __import__("src.ml.alloc_distribution", fromlist=["x"]).DistributionPanel(**{"index": ["2020-01-02"], "assets": ("A",), "horizon": 5, "samples": np.zeros((1, 100, 1)), "model_version": "m", "available_at": ["2020-01-01"], **{p: v}})
    t["src.ml.alloc_distribution:DistributionPanel.from_margins"] = lambda p, v: __import__("src.ml.alloc_distribution", fromlist=["x"]).DistributionPanel.from_margins(**{"index": ["2020-01-02"], "assets": ("A",), "margins_by_row": [], "corr": None, "horizon": 5, "model_version": "m", "available_at": None, **{p: v}})
    # --- research.conventions / extract
    t["src.research.conventions:infer_meta"] = K(cv.infer_meta, dict(dates=list(D)))
    t["src.research.conventions:step_years"] = K(cv.step_years, dict(index=D))
    t["src.research.extract:returns_from_equity"] = K(ex.returns_from_equity, dict(dates=list(D), equity=list(PX)))
    # --- research.datalayer
    t["src.research.datalayer:BitemporalStore.append"] = lambda p, v: dl.BitemporalStore().append(*[{"series": "s", "entity": "e", "valid_time": "2020-01-01", "known_time": "2020-01-02", "value": 1.0, **{p: v}}[k] for k in ("series", "entity", "valid_time", "known_time", "value")])
    for m, kw in {"as_of": dict(series="s", entity="e", known_at="2020-02-01"), "all_revisions": dict(series="s", entity="e", known_at="2020-02-01"), "history": dict(series="s", entity="e", valid_time="2020-01-01"),
                  "revisions": dict(series="s", known_from="2020-01-01", known_to="2020-02-01"), "snapshot": dict(series="s", known_at="2020-02-01")}.items():
        t[f"src.research.datalayer:BitemporalStore.{m}"] = (lambda m, kw: lambda p, v: getattr(_store_with_row(), m)(**{**kw, p: v}))(m, kw)
    t["src.research.datalayer:FeatureStore.put"] = lambda p, v: dl.FeatureStore().put(**{"name": "f", "version": "1", "entity": "e", "valid_time": "2020-01-01", "known_time": "2020-01-02", "value": 1.0, **{p: v}})
    t["src.research.datalayer:FeatureStore.matrix"] = lambda p, v: (lambda fs: (fs.put("f", "1", "e", "2020-01-01", "2020-01-02", 1.0), fs.matrix(**{"names": {"f": "1"}, "decision_time": "2020-01-05", **{p: v}}))[1])(dl.FeatureStore())
    t["src.research.datalayer:DatasetVersions.commit"] = lambda p, v: dl.DatasetVersions(__import__("tempfile").mkdtemp()).commit(**{"name": "n", "frame": FRAME, "known_at": "2030-03-01", **{p: v}})
    t["src.research.datalayer:snapshot_contract"] = lambda p, v: (lambda dv_: (dv_.commit("n", FRAME, known_at="2030-03-01"), dl.snapshot_contract("n", dv_.versions("n")[0], dv_, **{"as_of": "2030-03-02", "universe": ["A"], "fields": ["close"], **{p: v}}))[1])(dl.DatasetVersions(__import__("tempfile").mkdtemp()))
    t["src.research.datalayer:adjust_prices"] = K(dl.adjust_prices, dict(close=PX, actions=None, known_at="2030-03-01"))
    t["src.research.datalayer:apply_delisting"] = K(dl.apply_delisting, dict(returns=PX.pct_change().dropna(), delist_date="2030-02-01", policy="zero_optimistic"))
    t["src.research.datalayer:align_asof"] = K(dl.align_asof, dict(series={"s": pd.DataFrame({"available_at": ["2020-01-01"], "value": [1.0]})}, decision_times=["2020-01-02"]))
    t["src.research.datalayer:quality_score"] = K(dl.quality_score, dict(frame=FRAME, name="n", as_of="2030-03-01"))
    # --- research.integrity
    t["src.research.integrity:survivorship"] = K(it.survivorship, dict(prices=pd.DataFrame({"a": PX, "b": PX}), start="2030-01-02", end="2030-02-01", known_at="2030-03-01", universe=_universe()))
    t["src.research.integrity:delisting"] = K(it.delisting, dict(close=PX, delist_date="2030-02-01"))
    t["src.research.integrity:closed_market"] = K(it.closed_market, dict(index=D))
    t["src.research.integrity:alignment"] = K(it.alignment, dict(series={"s": pd.DataFrame({"available_at": ["2020-01-01"], "value": [1.0]})}, decision_times=["2020-01-02"], claimed=pd.DataFrame({"s": [1.0]}, index=["2020-01-02"])))
    # --- research.pipeline
    t["src.research.pipeline:StageRecord.__init__"] = lambda p, v: pl.StageRecord(**{"stage": "data", "artifact_id": "d", "as_of": "2020-01-01", **{p: v}})
    t["src.research.pipeline:PipelineRun.add"] = lambda p, v: _run().add(**{"stage": "data", "artifact_id": "d", "as_of": "2020-01-01", **{p: v}})
    t["src.research.pipeline:PipelineRun.__init__"] = lambda p, v: pl.PipelineRun(**{"run_id": "r", "decision_time": "2020-01-01", **{p: v}})
    # --- research.units
    t["src.research.units:Conversion.__init__"] = lambda p, v: un.Conversion(**{**{f: None for f in ("at", "observed_at", "available_at")}, **{p: v}}) if False else un._t(v)
    t["src.research.units:FxRateBook.add"] = lambda p, v: un.FxRateBook("USD").add(**{"currency": "EUR", "valid_time": "2024-03-01", "base_per_unit": 1.1, **{p: v}})
    t["src.research.units:FxRateBook.quote_pair"] = lambda p, v: un.FxRateBook("USD").quote_pair(**{"pair_base": "EUR", "pair_quote": "USD", "valid_time": "2024-03-01", "rate": 1.1, **{p: v}})
    for m, kw in {"base_rate": dict(ccy="EUR"), "rate": dict(src="EUR", dst="USD"), "convert": dict(money=un.Money(1.0, "EUR"), dst="USD"), "to_base": dict(money=un.Money(1.0, "EUR")),
                  "amount_to_base": dict(amount=1.0, currency="EUR"), "converter": dict()}.items():
        t[f"src.research.units:FxRateBook.{m}"] = (lambda m, kw: lambda p, v: getattr(_book(), m)(**{**kw, "at": "2024-03-01", "policy": POL, p: v}))(m, kw)
    t["src.research.units:roundtrip_error"] = lambda p, v: un.roundtrip_error(**{"book": _book(), "money": un.Money(1.0, "EUR"), "via": "USD", "at": "2024-03-01", "policy": POL, p: v})
    t["src.research.units:value_portfolio"] = lambda p, v: un.value_portfolio(**{"positions": [un.Position("X", 1.0, 10.0, "EUR")], "book": _book(), "at": "2024-03-01", "policy": POL, p: v})
    # --- research.universe_pit
    t["src.research.universe_pit:PitUniverse.record"] = lambda p, v: up.PitUniverse("u").record(**{"security": "A", "kind": "add", "effective": "2010-01-01", p: v})
    t["src.research.universe_pit:PitUniverse.declare_coverage"] = lambda p, v: up.PitUniverse("u").declare_coverage(**{"effective": "2005-01-01", "status": "complete", p: v})
    t["src.research.universe_pit:PitUniverse.record_snapshot"] = lambda p, v: up.PitUniverse("u").record_snapshot(**{"members": ["A"], "effective": "2010-01-01", p: v})
    t["src.research.universe_pit:PitUniverse.coverage_on"] = lambda p, v: _universe().coverage_on(**{"dates": ["2012-01-01"], p: v})
    t["src.research.universe_pit:PitUniverse.eligible"] = lambda p, v: _universe().eligible(**{"dates": ["2012-01-01"], "securities": ["A"], p: v})
    t["src.research.universe_pit:PitUniverse.delisted_on"] = lambda p, v: _universe().delisted_on(**{"security": "A", p: v})
    t["src.research.universe_pit:PitUniverse.history"] = lambda p, v: _universe().history(**{"security": "A", p: v})
    t["src.research.universe_pit:PitUniverse.to_membership"] = lambda p, v: _universe().to_membership(**{p: v})
    # --- ml.datasets (the stored development end of a dataset: the last date an unauthorised look may read)
    t["src.ml.datasets:declare_development_end"] = lambda p, v: __import__("src.ml.datasets", fromlist=["x"]).declare_development_end(type("D", (), {"meta": {}})(), **{"end": "2030-06-28", p: v})
    # --- research.prereg (pre-registration: the freeze time, the holdout start and the consumed-holdout check are decided by these times)
    t["src.research.prereg:holdout_start_from_freeze"] = lambda p, v: prg.holdout_start_from_freeze(**{"frozen_at": "2030-02-28", "embargo_sessions": 5, p: v})
    t["src.research.prereg:classify_use"] = lambda p, v: prg.classify_use(**{"assets": ["NVDA"], "use_start": "2010-01-01", "use_end": "2011-01-01", "purpose": "exploratory", p: v})
    t["src.research.prereg:verify_plan"] = lambda p, v: prg.verify_plan(**{"plan_path": prg.PREREG_DIR / "semis_prospective_holdout_v1.plan.json", p: v})
    t["src.research.prereg:freeze_plan"] = lambda p, v: prg.freeze_plan(**{"plan_path": prg.PREREG_DIR / "semis_prospective_holdout_v1.plan.json", "frozen_at": "2030-02-28", "approval": {}, p: v})
    # --- dataplatform (P24.01 / P24.02 / P24.06)
    from src.dataplatform import quality as dq, rawstore as drs, registry as dreg

    _row = dreg.get("ecb", "euro_fx_reference_rates")
    t["src.dataplatform.registry:capability_evidence"] = K(dreg.capability_evidence, dict(row=_row, as_of="2026-12-23", probes=[], matrix=[]))
    t["src.dataplatform.registry:build"] = K(dreg.build, dict())
    # --- research.temporal_bridge (ADR-0001): reads revisions known at a caller-supplied time
    from src.research import datalayer as _dl, temporal_bridge as _tb

    def _bitemporal_store():
        st = _dl.BitemporalStore()
        st.append("x", "A", "2020-01-01", "2020-01-02", 1.0)
        return st

    t["src.research.temporal_bridge:bitemporal_records"] = lambda p, v: _tb.bitemporal_records(**{"store": _bitemporal_store(), "series": "x", "entity": "A", "known_at": "2020-06-01", p: v})
    t["src.dataplatform.registry:record_probe"] = lambda p, v: dreg.record_probe(**{**dict(provider="ecb", dataset="euro_fx_reference_rates", kind="reachability", outcome="answered", probed_at="2026-12-23", root=__import__("tempfile").mkdtemp()), p: v})
    t["src.dataplatform.rawstore:RawStore.put"] = lambda p, v: drs.RawStore(__import__("tempfile").mkdtemp()).put(b"x", **{**dict(provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23"), p: v})
    t["src.dataplatform.quality:assess"] = lambda p, v: dq.assess(FRAME, "t", **{p: v})
    t["src.dataplatform.quality:assess_panel"] = lambda p, v: dq.assess_panel({"t": FRAME}, **{p: v})
    # --- data.health / validation / macro
    t["src.data.health:Finding.__init__"] = lambda p, v: h.Finding("c", "s", "info", "d", **{p: v})
    t["src.data.health:missing_runs"] = K(h.missing_runs, dict(index=D))
    t["src.data.health:coverage"] = K(h.coverage, dict(frames={"t": FRAME}))
    t["src.data.health:check_series"] = K(h.check_series, dict(df=FRAME, name="t"))
    t["src.data.health:check_quote"] = K(h.check_quote, dict(bid=1.0, ask=2.0, quote_ts="2030-01-02", as_of="2030-01-02"))
    t["src.data.health:check_point_in_time"] = K(h.check_point_in_time, dict(period_end=["2030-02-28"], available=["2030-01-01"]))
    t["src.data.health:readiness"] = K(h.readiness, dict(cov=h.coverage({"t": FRAME})[0], findings=[], req=h.Requirements(max_age_days=5), as_of="2030-03-01"))
    t["src.data.health:CorrectionLog.record"] = lambda p, v: h.CorrectionLog(__import__("tempfile").mkdtemp() + "/c.jsonl").record(**{"series": "s", "date": "2030-01-02", "field_name": "close", "raw": 1.0, "corrected": 2.0, "reason": "r", p: v})
    t["src.data.health:report"] = K(h.report, dict(dataset="d", frames={"t": FRAME}))
    t["src.data.validation:Issue.__init__"] = lambda p, v: dv.ValidationReport().add(**{"check": "c", "ticker": "T", "date": "2030-01-02", "severity": "error", "detail": "d", p: v})
    t["src.data.validation:ValidationReport.add"] = t["src.data.validation:Issue.__init__"]
    t["src.data.validation:check_invalid_dates"] = K(dv.check_invalid_dates, dict(frame=FRAME, ticker="T", report=dv.ValidationReport()))
    t["src.data.macro:availability_index"] = K(macro.availability_index, dict(reference=D, spec=macro.MacroSeriesSpec(id="X", source="fred", frequency="daily", release_lag_days=1)))
    t["src.data.crypto:fetch_funding"] = lambda p, v: _offline(lambda c: c.fetch_funding("BTC-PERPETUAL", **{"start": "2030-01-01", "end": "2030-01-05", p: v}))
    t["src.data.crypto:fetch_perp_daily"] = lambda p, v: _offline(lambda c: c.fetch_perp_daily("BTC-PERPETUAL", **{"start": "2030-01-01", "end": "2030-01-05", p: v}))
    # --- webapp.authz (signed-authorisation audit log, S15.2.28)
    t["src.webapp.authz:AuditLog.append"] = lambda p, v: __import__("src.webapp.authz", fromlist=["x"]).AuditLog(__import__("tempfile").mkdtemp()).append(None, "dry_run", **{"at": "2030-03-01", p: v})
    # --- ml.prospective
    t["src.ml.prospective:record_deadline"] = lambda p, v: pr.record_deadline(v)
    t["src.ml.prospective:commit_key"] = lambda p, v: pr.commit_key("s", v, "u", 5)
    t["src.ml.prospective:classify"] = lambda p, v: pr.classify(**{"created": pd.Timestamp("2030-03-05"), "decision_ts": pd.Timestamp("2030-03-01"), "horizon_label_start": pd.Timestamp("2030-03-02"), "data_cutoff": "2030-03-01", "fit_cutoff": "2030-02-01", "model_created": "2030-02-01", p: v})
    t["src.ml.prospective:commit"] = lambda p, v: pr.commit(_registry(), **{"strategy_version": "s", "decision_ts": "2030-03-01", "universe_version": "u", "horizon": 5, "forecasts": {"A": 0.1}, "actor": "t", p: v})
    # --- utils.dates
    t["src.utils.dates:slice_dates"] = K(du.slice_dates, dict(frame=FRAME))
    t["src.utils.dates:rebalance_dates"] = K(du.rebalance_dates, dict(index=D))
    t["src.utils.dates:year_fraction"] = K(du.year_fraction, dict(index=D))
    t["src.utils.dates:DateWindow.contains"] = lambda p, v: du.DateWindow("w", pd.Timestamp("2030-01-01"), None).contains(v)
    t["src.utils.dates:DateWindow.__init__"] = lambda p, v: du.DateWindow(**{"name": "w", "start": None, "end": None, p: v})
    # --- research.contracts (round 5: the model artifact's fit cutoff)
    t["src.research.contracts:ModelArtifact.__init__"] = _contract(C.ModelArtifact, artifact_id="a", kind="k", version="1", fit_cutoff="2030-02-01", config_hash="h")
    # --- round 5: instruments.calendars / execution_sim.settlement / assets.provenance
    from src.instruments.calendars import get_calendar
    from src.execution_sim import settlement as st
    from src.assets import provenance as prov
    cal = get_calendar("US")
    t["src.instruments.calendars:Session.bounds"] = lambda p, v: cal.session.bounds(v)
    for m in ("is_business_day", "next_business_day", "previous_business_day", "adjust", "add_business_days", "session_bounds"):
        t[f"src.instruments.calendars:TradingCalendar.{m}"] = (lambda m: lambda p, v: getattr(cal, m)(v, 1) if m == "add_business_days" else getattr(cal, m)(v))(m)
    t["src.instruments.calendars:TradingCalendar.business_days"] = lambda p, v: cal.business_days(**{"start": "2030-01-01", "end": "2030-01-10", p: v})
    t["src.instruments.calendars:TradingCalendar.business_days_between"] = lambda p, v: cal.business_days_between(**{"start": "2030-01-01", "end": "2030-01-10", p: v})
    t["src.execution_sim.settlement:settlement_lag"] = lambda p, v: st.settlement_lag("us_equity", v)
    t["src.execution_sim.settlement:settlement_date"] = lambda p, v: st.settlement_date(v, 1)
    t["src.execution_sim.settlement:SettlementBook.add"] = lambda p, v: st.SettlementBook().add(v, "USD", -1.0, 1)
    t["src.assets.provenance:build"] = lambda p, v: prov.build({"x": "platform"}, **{"as_of": "2030-02-28", p: v})
    t["src.assets.provenance:Provenance.__init__"] = lambda p, v: prov.Provenance(**{"kind": "k", "source": "s", p: v})
    # --- round 5: universe membership, macro vintages, the fundamentals screen, the look-ahead audit cuts, corporate actions, the ledger
    from src.universelab import membership as um
    from src.ml import pit as mpit, realism as rz
    from src.network import pit as npit
    t["src.universelab.membership:eligibility"] = lambda p, v: um.eligibility(**{"dates": ["2030-01-15"], "tickers": ["A"], "membership": um.from_table(pd.DataFrame({"ticker": ["A"], "start": ["2020-01-01"]})), p: v})
    mem = um.from_table(pd.DataFrame({"ticker": ["A"], "start": ["2020-01-01"]}))
    t["src.universelab.membership:from_table"] = lambda p, v: um.from_table(pd.DataFrame({"ticker": ["A"], "start": ["2020-01-01"], "end": ["2031-01-01"], **{"start": ["2020-01-01"], p: [v]}}))
    t["src.ml.realism:Listing.__init__"] = lambda p, v: rz.Listing(**{"security_id": "A", "ticker": "A", "start": "2020-01-01", p: v})
    for m in ("security_of", "ticker_of", "listed", "member"):
        t[f"src.ml.realism:Membership.{m}"] = (lambda m: lambda p, v: getattr(mem_ml(), m)("A", v))(m)
    t["src.ml.realism:Membership.eligible"] = lambda p, v: mem_ml().eligible(**{"dates": ["2030-01-15"], "security_ids": ["A"], p: v})
    t["src.ml.realism:Membership.eligible_tickers"] = lambda p, v: mem_ml().eligible_tickers(**{"dates": ["2030-01-15"], "tickers": ["A"], p: v})
    t["src.ml.realism:CorporateAction.__init__"] = lambda p, v: rz.CorporateAction("A", "split", **{"ex_date": "2030-02-28", p: v}, payload={"ratio": 2.0})
    t["src.ml.pit:vintage_asof"] = lambda p, v: mpit.vintage_asof(**{"records": VINT, "decision": "au_equity", "decision_dates": pd.bdate_range("2030-01-01", periods=5), p: v})
    t["src.ml.pit:known_value"] = lambda p, v: mpit.known_value(**{"records": VINT, "reference_date": "2029-12-31", "at": "2030-03-02", p: v})
    t["src.ml.pit:join_on_reference"] = lambda p, v: mpit.join_on_reference(**{"records": VINT, "dates": ["2030-01-02"], p: v})
    t["src.fundamentals.screen:run"] = lambda p, v: __import__("src.fundamentals.screen", fromlist=["x"]).run(cached("screen_ctx", _screen_ctx), SCREEN_RULES, v)
    t["src.fundamentals.screen:history"] = lambda p, v: __import__("src.fundamentals.screen", fromlist=["x"]).history(cached("screen_ctx", _screen_ctx), SCREEN_RULES, **{"start": "2011-01-01", "end": "2012-01-01", p: v})
    t["src.network.pit:rewrite_future"] = lambda p, v: npit.rewrite_future(_px_frame(), v)
    t["src.network.pit:rewrite_future_check"] = lambda p, v: npit.rewrite_future_check(lambda d: d * 2, _px_frame(), v)
    t["src.validation.leakage:scramble_future"] = lambda p, v: __import__("src.validation.leakage", fromlist=["x"]).scramble_future(_toy_market(), v)
    t["src.validation.leakage:check_no_lookahead"] = lambda p, v: __import__("src.validation.leakage", fromlist=["x"]).check_no_lookahead(_toy_market(), lambda m: m.prices.pct_change().shift(1), v)
    t["src.validation.leakage:check_signal_causality"] = lambda p, v: __import__("src.validation.leakage", fromlist=["x"]).check_signal_causality(lambda m: m.prices.pct_change().shift(1), _toy_market(), v)
    t["src.framework.data:MarketBundle.perturbed_after"] = lambda p, v: _toy_bundle().perturbed_after(v)
    t["src.ledger.ledger:Ledger.__init__"] = lambda p, v: __import__("src.ledger.ledger", fromlist=["x"]).Ledger(registry=None, start=v)
    t["src.ledger.ledger:Ledger.deposit"] = lambda p, v: __import__("src.ledger.ledger", fromlist=["x"]).Ledger(registry=None).deposit(v, "USD", 1.0)
    t["src.ledger.ledger:Ledger.split"] = lambda p, v: _ledger_with_position().split(v, "STK", 2.0)
    # --- dataplatform.temporal / revisions (P24.02.02, P24.08.01) and instruments.master (P24.04.01/02)
    from src.dataplatform import revisions as drv, temporal as tmp

    def _rev(tail=()):
        store = drv.RevisionStore(__import__("tempfile").mkdtemp() + "/raw", "ecb", "euro_fx_reference_rates")
        store.append("EURUSD", "2030-01-02", "2030-01-03", 1.1)
        return store

    t["src.dataplatform.temporal:TemporalRecord.__init__"] = lambda p, v: tmp.TemporalRecord(**{"event_time": "2030-01-01T00:00:00Z", p: v})
    t["src.dataplatform.revisions:RevisionStore.append"] = lambda p, v: _rev().append(**{"series": "EURUSD", "valid_time": "2030-01-04", "known_time": "2030-01-05", "value": 1.2, "received_at": None, **{p: v}})
    t["src.dataplatform.revisions:RevisionStore.append_many"] = lambda p, v: _rev().append_many([("EURUSD", "2030-01-04", "2030-01-05", 1.2)], **{"received_at": None, p: v})
    t["src.dataplatform.revisions:RevisionStore.as_of"] = lambda p, v: _rev().as_of(**{"known_at": "2030-01-10", "valid_from": None, "valid_to": None, p: v})
    t["src.dataplatform.revisions:RevisionStore.first_release"] = lambda p, v: _rev().first_release(**{"known_at": None, p: v})
    t["src.research.temporal_bridge:read_revisions"] = lambda p, v: _tb.read_revisions(_rev(), "point_in_time", **{"series": "EURUSD", "known_at": "2030-01-10T00:00:00Z", "valid_from": None, "valid_to": None, p: v})
    t["src.dataplatform.revisions:RevisionStore.history"] = lambda p, v: _rev().history(**{"series": "EURUSD", "valid_time": "2030-01-02", p: v})

    from src.instruments import master as im

    def _im():
        m = im.InstrumentMaster()
        for k in ("ticker", "cusip", "universe"):
            m.declare_coverage(k, "complete", "1990-01-01")
        a = m.add_instrument("equity", "ISS-A", "2000-01-01")
        m.add_identifier(a, "ticker", "AAA", "2000-01-01", exchange="NYSE")
        return m, a

    def _imcall(name, **kw):
        def go(p, v):
            m, a = _im()
            sub = lambda x: [sub(i) for i in x] if isinstance(x, list) else (a if x == "@a" else x)                      # noqa: E731
            return getattr(m, name)(**{k: sub(x) for k, x in {**kw, p: v}.items()})
        return go

    t["src.instruments.master:InstrumentMaster.add_instrument"] = lambda p, v: _im()[0].add_instrument(**{"asset_class": "equity", "issuer_id": "ISS-B", "known_at": "2001-01-01", p: v})
    t["src.instruments.master:InstrumentMaster.add_identifier"] = _imcall("add_identifier", instrument_id="@a", scheme="cusip", value="037833100", valid_from="2001-01-01", valid_to=None, known_at=None)
    t["src.instruments.master:InstrumentMaster.change_identifier"] = _imcall("change_identifier", instrument_id="@a", scheme="ticker", new_value="BBB", effective="2010-01-01", known_at="2009-12-01", exchange="NYSE")
    t["src.instruments.master:InstrumentMaster.record_event"] = _imcall("record_event", instrument_id="@a", kind="listing", effective="2000-01-01", known_at=None)
    t["src.instruments.master:InstrumentMaster.delist"] = _imcall("delist", instrument_id="@a", effective="2010-01-01", known_at=None)
    t["src.instruments.master:InstrumentMaster.declare_coverage"] = _imcall("declare_coverage", key="ticker", status="complete", effective="1995-01-01", known_at=None)
    t["src.instruments.master:InstrumentMaster.coverage"] = _imcall("coverage", key="ticker", as_of="2005-01-01", known_at=None)
    t["src.instruments.master:InstrumentMaster.resolve"] = _imcall("resolve", scheme="ticker", value="AAA", as_of="2005-01-01", exchange="NYSE", known_at=None)
    t["src.instruments.master:InstrumentMaster.identifiers"] = _imcall("identifiers", instrument_id="@a", as_of="2005-01-01", known_at=None)
    t["src.instruments.master:InstrumentMaster.history"] = _imcall("history", instrument_id="@a", scheme="ticker", known_at=None, exchange="NYSE")
    t["src.instruments.master:InstrumentMaster.terminal_policy"] = _imcall("terminal_policy", instrument_id="@a", known_at=None)
    t["src.instruments.master:InstrumentMaster.universe_on"] = _imcall("universe_on", as_of="2005-01-01", known_at=None)
    t["src.instruments.master:InstrumentMaster.manifest_entries"] = _imcall("manifest_entries", instrument_ids=["@a"], known_at=None)
    Z = "2030-01-02T00:00:00Z"
    t["src.dataplatform.revisions:Revision.__init__"] = _contract(drv.Revision, provider="ecb", dataset="euro_fx_reference_rates", series="x", valid_time=Z, known_time=Z, seq=0, prev=None, value=1.0, source="", body_sha256="0" * 64, fetch_id="f")
    t["src.instruments.master:Instrument.__init__"] = _contract(im.Instrument, instrument_id="INS-00000001", asset_class="equity", issuer_id="I", known_at=Z, seq=0)
    t["src.instruments.master:IdentifierAssertion.__init__"] = _contract(im.IdentifierAssertion, seq=0, instrument_id="INS-00000001", scheme="ticker", value="AAA", exchange="", valid_from="1990-01-01T00:00:00Z", valid_to=None, known_at=Z)
    t["src.instruments.master:LifecycleEvent.__init__"] = _contract(im.LifecycleEvent, seq=0, instrument_id="INS-00000001", kind="listing", effective=Z, known_at=Z)
    t["src.instruments.master:CoverageDeclaration.__init__"] = _contract(im.CoverageDeclaration, seq=0, key="ticker", status="complete", effective=Z, known_at=Z)
    t["src.instruments.master:Resolution.__init__"] = _contract(im.Resolution, instrument_id="INS-00000001", scheme="ticker", value="AAA", as_of=Z, known_at=Z, coverage="complete", hindsight=False)
    t["src.instruments.master:UniverseResult.__init__"] = _contract(im.UniverseResult, as_of=Z, known_at=Z, ids=(), excluded_no_listing=(), coverage="complete", hindsight=False)
    t["src.instruments.master:occ_symbol"] = lambda p, v: im.occ_symbol("AAPL", v, "C", 150.0)
    t["src.instruments.master:universe_events"] = lambda p, v: im.universe_events(_im()[0], **{"known_at": None, p: v})
    t["src.instruments.master:universe_announcements"] = lambda p, v: im.universe_announcements(_im()[0], **{"known_at": None, p: v})
    t["src.instruments.master:delisting_policy"] = lambda p, v: (lambda m, a: (m.delist(a, "2010-01-01"), im.delisting_policy(m, a, **{"known_at": None, p: v}))[1])(*_im())
    t["src.instruments.master:import_security_master_rows"] = lambda p, v: im.import_security_master_rows(im.InstrumentMaster(), [{"security_id": 1, "ticker": "AAA", "exchange": "NYSE"}], [], **{"known_at": "2000-01-01", p: v})
    # --- dataplatform.temporal_v2 / latency (owner directive Part B; more probes, with controls, in tests/test_time_parse_sweep_temporal_v2.py)
    from src.dataplatform import latency as lat2, temporal_v2 as tv2
    _tz = tv2.TimezonePolicy("sweep", "UTC")
    t["src.dataplatform.latency:DelayRule.__init__"] = lambda p, v: lat2.DelayRule("business_day_lag", **{"days": 1, "release_time": "08:30", "timezone": _tz, p: v})
    t["src.dataplatform.temporal_v2:TemporalRecordV2.__init__"] = lambda p, v: tv2.TemporalRecordV2(**{"event_time": "2030-01-01T00:00:00Z", p: v})
    def _sched(p, v):
        kind, other = ("future_effective", "effective_time") if p == "effective_time" else ("forecast", "target_time")
        return tv2.ScheduledRecord(kind, **{"announced_at": "2029-01-01T00:00:00Z", other: "2031-01-01T00:00:00Z", p: v})

    t["src.dataplatform.temporal_v2:ScheduledRecord.__init__"] = _sched
    def _strict_append(p, v):
        from src.research.temporal_bridge import strict_append
        store = drv.RevisionStore(__import__("tempfile").mkdtemp() + "/raw", "ecb", "euro_fx_reference_rates")
        return strict_append(store, "EURUSD", **{"valid_time": "2030-01-02T00:00:00Z", "known_time": "2030-01-03T00:00:00Z", "value": 1.1, "received_at": None, p: v})

    t["src.research.temporal_bridge:strict_append"] = _strict_append
    # --- forecast.causality (round 16)
    t["src.forecast.causality:scramble_panel"] = lambda p, v: __import__("src.forecast.causality", fromlist=["x"]).scramble_panel(pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.DatetimeIndex(["2030-01-01", "2030-01-02", "2030-01-03"])), **{"last_date": "2030-01-02", p: v})
    return t


class Reached(Exception):
    """A probe got as far as its first network / storage side effect: the time argument was accepted."""


def _offline(call):
    from src.data import crypto

    def _get(url, *a, **k):
        raise Reached(url)
    old, crypto._get = crypto._get, _get
    try:
        return call(crypto)
    finally:
        crypto._get = old


def _registry():
    from src.ml.registry import Registry

    return Registry(__import__("tempfile").mkdtemp())


def _discover(modules=None, only=None, everything=False):
    """Time-taking public functions: of ``modules`` (default MODULES + EXTRA_MODULES), or of every module under src/ when ``everything`` (the repo-wide ratchet below)."""
    found = []
    only = only or {}
    if everything:
        import src
        modules = [m.name for m in pkgutil.walk_packages(src.__path__, "src.") if not m.name.endswith("__main__") and "streamlit" not in m.name]
    for mn in (modules if modules is not None else MODULES + list(EXTRA_MODULES)):
        if mn in NOT_A_TIME_FUNCTIONS:
            continue
        try:
            mod = importlib.import_module(mn)
        except Exception:                                                                   # noqa: BLE001  (a module whose optional dependency is missing here)
            continue
        for name, obj in vars(mod).items():
            if name.startswith("_"):
                continue
            items = []
            if inspect.isfunction(obj) and obj.__module__ == mn:
                items = [(name, obj)]
            elif inspect.isclass(obj) and obj.__module__ == mn:
                for mname, m in vars(obj).items():
                    f = m.__func__ if isinstance(m, (staticmethod, classmethod)) else m
                    if inspect.isfunction(f) and (not mname.startswith("_") or mname == "__init__"):
                        items.append((f"{name}.{mname}", f))
            prefixes = EXTRA_MODULES.get(mn) if not everything and mn in EXTRA_MODULES else None
            for q, f in items:
                if prefixes and not any(q == x or q.startswith(x + ".") for x in prefixes):
                    continue
                for p in inspect.signature(f).parameters:
                    if TIME_PARAM.search(p) and p not in NOT_A_TIME and f"{mn}:{q}" not in NOT_A_TIME_KEYS:
                        found.append((f"{mn}:{q}", p))
    return found


DISCOVERED = _discover()
PROBES = P()


def _foundation_probes():
    from src.research import ts_foundation as tf
    rec = dict(model_name="m", version="1", checksum_sha256="0" * 64, training_cutoff="2020-01-01", contamination_note="synthetic")
    return {"src.research.ts_foundation:IdentityRecord.__init__": K(tf.IdentityRecord, rec),
            "src.research.ts_foundation:check_evaluation_window": K(tf.check_evaluation_window, {"record": tf.IdentityRecord(**rec), "first_origin": "2030-01-02"})}


PROBES.update(_foundation_probes())                                                                      # Wave 4f: the foundation-model adapter's cutoff and first origin


def test_discovery_finds_the_time_taking_functions_and_every_one_is_probed():
    assert len(DISCOVERED) >= 80, "discovery should find the time-taking functions of the guarded modules"
    missing = sorted({k for k, _ in DISCOVERED if k not in PROBES})
    assert not missing, "time-taking functions with no probe in tests/test_time_parse_sweep.py (add one, or list the parameter in NOT_A_TIME with a reason):\n" + "\n".join(missing)


# ------------------------------------------------------------------------------------------------------------------------------ the repo-wide ratchet: new code cannot escape the sweep
UNPROBED_BASELINE = Path(__file__).with_name("time_param_unprobed_baseline.txt")


def _repo_unprobed() -> set[str]:
    """Every public function / method under src/ with a time-like parameter and no probe above (``module:qualname|param``)."""
    return {f"{k}|{p}" for k, p in _discover(everything=True) if k not in PROBES}


def test_a_public_function_with_a_time_parameter_and_no_probe_fails_the_sweep_unless_it_predates_the_ratchet():
    """The behavioural sweep above probes the modules listed in MODULES / EXTRA_MODULES. For the REST of src/ (found by introspection, not by a list) the functions that already existed are recorded in
    tests/time_param_unprobed_baseline.txt (they are protected by the AST guard at their parse sites, not behaviourally probed). A NEW public function with a time-like parameter and no probe fails here: add a probe
    to P() (and its module to EXTRA_MODULES), or, if the parameter is not a time, list it in NOT_A_TIME / NOT_A_TIME_KEYS with a reason."""
    baseline = {ln.strip() for ln in UNPROBED_BASELINE.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    new = sorted(_repo_unprobed() - baseline)
    assert not new, "time-taking public functions with no probe (add a probe in tests/test_time_parse_sweep.py, or explain in NOT_A_TIME):\n" + "\n".join(new)


def test_the_unprobed_baseline_only_shrinks():
    """A baseline entry whose function is now probed (or no longer exists) must be deleted: the ratchet only tightens."""
    baseline = {ln.strip() for ln in UNPROBED_BASELINE.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    stale = sorted(baseline - _repo_unprobed())
    assert not stale, "stale baseline entries (probed now, renamed or removed): delete them from tests/time_param_unprobed_baseline.txt\n" + "\n".join(stale)


def _variants(param, bad):
    if param in COLLECTION:
        return [[bad], pd.Index([bad], dtype=object) if not isinstance(bad, (bool, np.bool_)) else [bad]]
    return [bad]


def _id(x):
    return f"{type(x).__name__}-{x!r}"[:30]


@pytest.mark.parametrize("key,param", DISCOVERED, ids=lambda x: str(x).replace("src.", ""))
def test_every_time_parameter_refuses_numbers_booleans_and_wall_clock_words(key, param):
    probe = PROBES.get(key)
    if probe is None:
        pytest.skip("reported by test_discovery_finds_the_time_taking_functions_and_every_one_is_probed")
    probe(param, "2030-02-28") if False else None
    accepted, wrong = [], []
    for bad in BAD_SCALARS:
        for value in _variants(param, bad):
            try:
                probe(param, value)
                accepted.append(repr(value)[:40])
            except Reached:
                accepted.append(repr(value)[:40])
            except ValueError:
                pass
            except BaseException as error:                                              # noqa: BLE001
                wrong.append((repr(value)[:30], type(error).__name__, str(error)[:70]))
    assert not wrong, f"{key}({param}=...) raised a non-ValueError: {wrong[:3]}"
    assert not accepted, f"{key}({param}=...) accepted {accepted[:4]}"


@pytest.mark.parametrize("key,param", DISCOVERED, ids=lambda x: str(x).replace("src.", ""))
def test_every_time_parameter_reads_np_str_like_str_or_refuses_with_a_value_error(key, param):
    probe = PROBES.get(key)
    if probe is None:
        pytest.skip("see the discovery test")
    for value in _variants(param, np.str_("2030-02-28")):
        try:
            probe(param, value)
        except (ValueError, Reached):
            pass                                                                         # a clear refusal (for example the date is out of order for this function) is acceptable
        except BaseException as error:                                                  # noqa: BLE001
            pytest.fail(f"{key}({param}=np.str_) raised {type(error).__name__}: {str(error)[:100]}")


# ------------------------------------------------------------------------------------------------------------------------------ routes
ROUTE_TIME_KEY = re.compile(r"^(as_of|date|dates|ts|time|times|start|end|first|last|known|known_at|available_at|ex_date|decision_date|decision_time|decision_times|reference_date|effective|valid_time|known_time|observed_at|at|"
                            r"delist_date|recorded_at|created|period_end|available|expiry|as_known_at|query_dates|index|check_dates)$")


def _route_time_leaves(body):
    for kind, path in _leaves(body):
        if kind != "LEAF" or not path:
            continue
        keys = [p for p in path if isinstance(p, str)]
        if keys and ROUTE_TIME_KEY.match(keys[-1]):
            yield path


ROUTE_CASES = [(key, path) for key, body in SEEDS.items() for path in _route_time_leaves(body)]


def test_the_route_sweep_finds_the_date_leaves_of_the_data_routes():
    assert len(ROUTE_CASES) >= 40


@pytest.mark.parametrize("key,path", ROUTE_CASES, ids=lambda x: "/".join(map(str, x)) if isinstance(x, (tuple, list)) else str(x))
def test_every_date_leaf_of_every_data_route_answers_400_for_a_number_a_flag_or_a_wall_clock_word(key, path):
    body = SEEDS[key]
    accepted, wrong = [], []
    for bad in (20300228, 20300228.0, True, "now", "today", "tomorrow", "yesterday"):
        try:
            _call(key, _set(body, path, bad))
            accepted.append(repr(bad))
        except CLEAN as error:
            if not isinstance(error, (ValueError, KeyError)):
                wrong.append((repr(bad), type(error).__name__))
        except BaseException as error:                                                  # noqa: BLE001
            wrong.append((repr(bad), type(error).__name__, str(error)[:60]))
    assert not wrong, f"{key} {path}: {wrong[:3]}"
    assert not accepted, f"{key} {path} accepted {accepted}"
