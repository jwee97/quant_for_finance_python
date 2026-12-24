"""The licence-gate path map and the writer/export scan (PHASE_II P24.14.01 and P24.01.02; ADR-0005; OD-09).

What this module is
-------------------
The registry (:mod:`src.dataplatform.registry`) says what each provider dataset's terms allow, per operation, and :func:`registry.licence_gate` refuses anything that is not an explicit, verified ``yes``.
This module answers the next question: WHICH operation does each place where data can leave the working tree (or enter a committed, packaged or shared artifact) perform, and would the licence gate refuse it?

* :data:`PATHS` is the inventory (section 9.4 of ``PHASE_II_WAVE1_READINESS.md``): one entry per export or publication route, client-side download, report writer, raw-store export, committed data directory,
  package-data entry and script writer, each with the operation(s) it performs (a PROPOSAL: the owner decides which existing behaviour changes, so ``owner_decision_open`` is True), the datasets whose content
  it can carry when that is known, and whether it already calls the gate (``wired``). Only :meth:`RawStore.export_bundle` calls the gate today.
* :func:`check_path` evaluates one path (with the datasets the caller says it carries) against the registry. A path whose dataset scope is not declared is evaluated as UNKNOWN, and unknown is denied.
  :func:`check_bundle` is the same for a bundle: ONE quarantined dataset (redistribution not confirmed) blocks the whole bundle.
* Modes. ``shadow`` (the default) records what the gate WOULD refuse and changes nothing: :func:`guard` never raises in shadow mode and returns the decision. ``enforce`` raises :class:`LicenceError`.
  Enforce is selectable only by explicit configuration (:data:`MODE_ENV` or the ``mode`` argument); the date from which enforcement becomes the default is an OWNER decision that has not been taken.
  The web server calls :func:`shadow_route` for every inventoried export, bundle and backup route (shadow only, never enforced, no response changes); no route calls :func:`guard` in enforce mode.
* :func:`scan` finds, by static search of the repository, every writer or export path (routes whose name says export / download / backup / bundle / publish / zip / report, client scripts that create a download,
  files that write files or databases, tracked data directories, package-data entries). :func:`unrouted` lists the ones that are not in :data:`PATHS`; the test fails on any. The scan is textual: it
  finds the places that CAN write; it does not prove what any of them writes (``classification`` says so).

What it does not do
-------------------
It grants nothing: it reads the registry. It does not implement the P24.14.01 "export of a flagged dataset with an explicit override logged" clause: an override conflicts with OD-09 (unknown is denied); the clause is superseded by amendment A2-001
(``docs/phase_ii/amendments.md``); no override exists here. Staged enforcement (stages 2-5, the activation record) is in :mod:`src.dataplatform.gate_stages`. Candidate dataset mappings of committed data are inferred from manifests and module names and are NOT verified file by file. Not legal advice.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

import ast
import os
import re
import tomllib
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from . import registry
from .registry import LicenceError

MODES = ("shadow", "enforce")
DEFAULT_MODE = "shadow"
MODE_ENV = "QL_DATAPLATFORM_GATE_MODE"
LOG_SIZE = 500
ROOT = Path(__file__).resolve().parents[2]
SELF = "src/dataplatform/gate.py"                      # excluded from the writer scan: it contains the search patterns
CLASSIFICATION = "by file path and static search; not reviewed line by line, so what a writer writes is not established"


class GateError(ValueError):
    """An invalid mode or request to the gate (not a licence refusal: those are :class:`LicenceError`)."""


_REPORT_FILES = (
    "src/assistant/documents.py", "src/framework/dashboard.py", "src/framework/docs.py", "src/framework/tearsheet.py", "src/ml/model_report.py", "src/research/verification_coverage.py",
    "src/utils/plotting.py",
)
_ROUTE_FILES = (
    "src/webapp/health_api.py", "src/webapp/research_api.py", "src/webapp/store_api.py",
)
_INGEST_FILES = (
    "src/assets/crypto_store.py", "src/assets/free_data/store.py", "src/assets/free_data/yahoo_futures.py", "src/assets/margin_schedules.py", "src/assets/option_history.py", "src/data/altdata.py",
    "src/data/clean.py", "src/data/crypto.py", "src/data/download.py", "src/data/macro.py", "src/data/validation.py", "src/dataplatform/rawstore.py", "src/dataplatform/revisions.py", "src/fundamentals/cli.py",
    "src/fundamentals/filings/cvm.py", "src/fundamentals/filings/dart.py", "src/fundamentals/filings/edinet.py", "src/fundamentals/filings/esef.py", "src/fundamentals/importer/arelle_check.py",
    "src/fundamentals/importer/benchmark.py", "src/fundamentals/importer/docling_adapter.py", "src/fundamentals/importer/pipeline.py", "src/fundamentals/pitstore.py",
    "src/fundamentals/providers/sec_edgar.py", "src/fundamentals/schema.py", "src/marketdata/client.py", "src/marketdata/loaders.py", "src/marketdata/massive.py", "src/marketdata/storage.py",
    "src/research_db/builder.py", "src/utils/providers.py", "src/webapp/data_finzdata.py", "src/webapp/finzdata.py", "src/webapp/universe.py",
)
_STATE_FILES = (
    "src/algo/catalog.py", "src/alphalab/catalog.py", "src/alphalab/registry.py", "src/assets/experiments.py", "src/assistant/sqlguard.py", "src/backtest/engine.py", "src/books/catalog.py",
    "src/cli.py", "src/dataplatform/registry.py", "src/framework/experiments.py", "src/instruments/master.py", "src/instruments/registry.py", "src/ml/bundle.py", "src/ml/cli.py", "src/ml/datasets.py", "src/ml/deep/checkpoint.py",
    "src/ml/deep/commit.py", "src/ml/deep/integrity.py", "src/ml/deep/model.py", "src/ml/deep/runs.py", "src/ml/deep/session.py", "src/ml/deep/trainer.py", "src/ml/execution.py",
    "src/ml/experiments.py", "src/ml/optimization.py", "src/ml/param_schema.py", "src/ml/provenance.py", "src/ml/registry.py", "src/ml/rl/sb3_state.py", "src/ml/simulation.py", "src/ops/store.py",
    "src/research/datalayer.py", "src/research/store.py", "src/signalbook/store.py", "src/store/appdb.py", "src/strategies/user.py", "src/utils/experiments.py", "src/webapp/authz.py",
    "src/webapp/jobs.py",
)
_SCRIPT_FILES = (
    "scripts/allocator_robustness_study.py", "scripts/audit_api_consistency.py", "scripts/audit_engineering.py", "scripts/baseline_environment.py", "scripts/benchmark_gradient_monitoring.py",
    "scripts/benchmark_methods.py", "scripts/benchmark_training.py", "scripts/build_distributional_tracker_update.py", "scripts/causal_forest_coverage.py", "scripts/data_raw_inventory.py", "scripts/dependency_compat.py", "scripts/check_architecture.py",
    "scripts/engineering_dependencies.py", "scripts/frontend_conformance_report.py", "scripts/measure_network_diagnostics.py", "scripts/nvda_mu_allocation_study.py", "scripts/observatory_report.py",
    "scripts/phase2_consolidate.py", "scripts/phase2_readiness.py", "scripts/phase2_tracker.py", "scripts/preregistration_freeze.py", "scripts/preregistration_power.py",
    "scripts/requirement_dependencies.py", "scripts/run_alpha_ml_studies.py", "scripts/run_baseline.py", "scripts/run_distributional_studies.py", "scripts/run_execution_realism_studies.py",
    "scripts/run_fundamentals_studies.py", "scripts/run_inference_simulations.py", "scripts/run_microstructure_studies.py", "scripts/run_network_illustration.py", "scripts/run_options_studies.py", "scripts/run_portfolio_studies.py",
    "scripts/run_regime_studies.py", "scripts/run_research_architecture_studies.py", "scripts/run_sequential_simulations.py", "scripts/run_systemic_studies.py", "scripts/test_order_smoke.py",
    "scripts/tracker.py", "scripts/vendor_libs.py", "scripts/verification_coverage.py", "scripts/verification_queue.py", "scripts/verify_exchanges.py", "scripts/verify_windows_recovery.py",
)

# ------------------------------------------------------------------------------------------------------------------------ the inventory
@dataclass(frozen=True)
class ExportPath:
    id: str
    kind: str                       # route | client | report | raw_export | bundle | ingest | state | committed_data | package_data | script
    title: str
    locators: tuple                 # what the scan must find: "route:/api/..", "file:src/..", "client:src/..", "data:data/..", "package:pkg=pattern"
    operations: tuple               # the operations this path performs (a proposal); empty = performs none (a read-only listing)
    datasets: tuple = ()            # "provider/dataset" keys the content can carry when KNOWN; empty = scope not declared (evaluated as unknown = denied)
    wired: bool = False             # True only when the path already calls the licence gate
    owner_decision_open: bool = True
    note: str = ""

    def as_dict(self) -> dict:
        d = asdict(self)
        d["classification"] = CLASSIFICATION
        d["owner_operations"] = list(owner_operations_of(self.id))             # PROPOSED mapping to the owner's eleven operations (shadow only)
        return d


def _P(id, kind, title, locators, ops, datasets=(), wired=False, open_=True, note="") -> ExportPath:
    return ExportPath(id, kind, title, tuple(locators), tuple(ops), tuple(datasets), wired, open_, note)


def _files(prefix: str, files) -> tuple:
    return tuple("file:" + f for f in files)



_ETF = ("AGG", "DBC", "EEM", "EFA", "GLD", "HYG", "IEF", "IWM", "LQD", "QQQ", "SHY", "SLV", "SPY", "TLT", "VNQ")
_CAND = "candidate dataset mapping inferred from the manifest and the module that wrote it; NOT verified file by file"

PATHS: tuple = (
    _P("route.health_export", "route", "CSV export of data-health results", ("route:/api/health/export",), ("derived_outputs",), note="the datasets behind a result are chosen by the caller"),
    _P("route.health_report", "route", "data-health report", ("route:/api/health/report",), ("research",), open_=False,
       note="read for DISPLAY by the data-health page (owner operation internal_display), not an export: the shadow hook does not record it (W1E-B1); the CSV of findings is route.health_export"),
    _P("route.research_export", "route", "CSV or Markdown export of research results", ("route:/api/research/export",), ("derived_outputs",)),
    _P("route.fund_pit_export", "route", "point-in-time fundamentals written as Parquet under data/user/pit", ("route:/api/fund/pit/export",), ("storage", "derived_outputs"), note="storage (local) and derived outputs on download"),
    _P("route.storage_backup", "route", "zip backup of data/user databases", ("route:/api/storage/backup",), ("storage", "redistribution"), note="redistribution only if the zip is shared; the gate cannot know that"),
    _P("route.storage_backups_list", "route", "list of backup file names", ("route:/api/storage/backups",), (), open_=False, note="read-only listing; performs no operation on data"),
    _P("route.ml_report", "route", "model reports (read, build, list)", ("route:/api/ml/report", "route:/api/ml/report/build", "route:/api/ml/reports"), ("derived_outputs",)),
    _P("route.ml_report_html", "route", "self-contained HTML report of one experiment (opened in a new tab)", ("route:/api/ml/report-html",), ("derived_outputs", "redistribution"), note="a full report can be saved and shared"),
    _P("route.ml_delay_report", "route", "delay-sensitivity report of a saved experiment", ("route:/api/ml/delay-report",), ("derived_outputs",)),
    _P("route.health_verify_backup", "route", "restore a backup into a scratch folder and verify it", ("route:/api/health/verify-backup",), ("storage",), open_=False, note="local scratch restore; nothing leaves the working tree"),
    _P("client.download", "client", "client-side download of any JSON, CSV or SVG the page holds", tuple("client:src/webapp/static/" + f for f in ("app.js", "compare.js", "health.js", "ml.js", "pages.js", "workspace.js")),
       ("derived_outputs",), note="cannot be gated in the browser; it can only be gated at the route that produced the content"),
    _P("bundle.rawstore_export", "raw_export", "RawStore.export_bundle (raw responses and fetch records)", ("file:src/dataplatform/rawstore.py",), ("redistribution",), wired=True, open_=False,
       note="calls registry.licence_gate('redistribution', ...) for every selected record before writing anything"),
    _P("bundle.any", "bundle", "any other bundle, archive or publication of provider data", (), ("redistribution",), open_=False, note="used by check_bundle: one quarantined dataset blocks the whole bundle; has no locator"),
    _P("writer.reports", "report", "tearsheets, dashboards, documentation and model-report writers (HTML and figures with series values)", _files("", _REPORT_FILES), ("derived_outputs", "redistribution")),
    _P("writer.route_modules", "state", "route modules that also write files or databases (health, research, store)", _files("", _ROUTE_FILES), ("storage",)),
    _P("writer.ingest", "ingest", "downloaders, adapters and stores that write provider data to disk (local working copies)", _files("", _INGEST_FILES), ("storage",)),
    _P("writer.state", "state", "stores, registries, caches and run records that write local working state", _files("", _STATE_FILES), ("storage",), note="may embed provider-derived values; local only"),
    _P("writer.scripts", "script", "scripts under scripts/ that write reports, logs and tracking files that may be committed", _files("", _SCRIPT_FILES), ("derived_outputs", "redistribution")),
    # --- found by the widened scan (wave 1b fix: keyword-mode and Path.open writers, more table/object writers, vendored client code). The operation mapping is a PROPOSAL (owner_decision_open); no grant is implied.
    _P("writer.append_logs", "state", "append-only logs and ledgers opened with Path.open('a'/'a+b') (extraction log, benchmark ledger, data-health log, ML-lab gate ledger, web observability log)",
       tuple("file:" + f for f in ("src/assistant/extraction.py", "src/benchmarks/policy.py", "src/data/health.py", "src/mllab/gate.py", "src/webapp/obs.py")), ("storage",), note="local working state; what a record embeds is not established"),
    _P("writer.model_serialisation", "state", "model serialisation to an in-memory buffer (joblib.dump, torch.save) for the model bundle", tuple("file:" + f for f in ("src/ml/graph.py", "src/ml/models.py")), ("storage",),
       note="a buffer, not a file at this call; may embed provider-derived training state"),
    _P("writer.markdown_renderers", "report", "Markdown renderers (to_markdown) in the advanced ML CLI and API; return strings", tuple("file:" + f for f in ("src/ml/advanced_cli.py", "src/webapp/ml_advanced_api.py")), ("derived_outputs",),
       note="textual scan finds the call, not a file write; classified conservatively as a possible export"),
    _P("client.vendor_echarts", "client", "vendored ECharts library (contains a built-in image/download feature)", ("client:src/webapp/static/vendor/echarts.min.js",), ("derived_outputs",),
       note="third-party library code, not provider data; listed because the client scan matches its download idiom"),
    _P("data.committed_etf_csv", "committed_data", "15 ETF daily CSVs under data/raw (committed and in the Docker image)", tuple("data:data/raw/" + t + ".csv" for t in _ETF), ("redistribution",),
       ("yahoo/equity_etf_daily",), note=_CAND + "; data/metadata/manifest.json names yahoo"),
    _P("data.committed_macro", "committed_data", "macro series under data/raw/macro", ("data:data/raw/macro",), ("redistribution",), ("fred/macro_series_csv", "yahoo/equity_etf_daily"), note=_CAND + "; the manifest names fred and yahoo"),
    _P("data.committed_framework", "committed_data", "framework series under data/raw/framework", ("data:data/raw/framework",), ("redistribution",), ("fred/macro_series_csv",), note=_CAND + "; the manifest names fred"),
    _P("data.committed_altdata", "committed_data", "alternative-data series under data/raw/altdata", ("data:data/raw/altdata",), ("redistribution",), ("fred/macro_series_csv", "yahoo/equity_etf_daily", "cftc/commitments_of_traders"),
       note=_CAND),
    _P("data.committed_crypto", "committed_data", "crypto funding, perpetual and stablecoin series under data/raw/crypto", ("data:data/raw/crypto",), ("redistribution",), ("deribit/perpetual_daily_funding", "defillama/stablecoin_supply"),
       note=_CAND + "; the crypto manifest names no provider"),
    _P("data.committed_factors", "committed_data", "Fama-French factor files under data/raw/factors", ("data:data/raw/factors",), ("redistribution",), ("fama_french/factors_daily",), note=_CAND),
    _P("data.committed_fomc_text", "committed_data", "172 FOMC statement texts under data/raw/text", ("data:data/raw/text",), ("redistribution",), ("federal_reserve/fomc_statements",),
       note="no registry row exists for this dataset: unregistered, so unknown, so denied"),
    _P("data.committed_manifests", "committed_data", "provenance manifests under data/metadata (each carries a licence block with status UNKNOWN: denied)", ("data:data/metadata",), ("redistribution",), note="metadata about provider data; every committed manifest carries a licence block (status UNKNOWN, effect denied) naming the registry rows its data may come from"),
    _P("package.free_data_csv", "package_data", "src/assets/free_data/*.csv shipped inside the wheel", ("package:src.assets.free_data=*.csv",), ("redistribution",), note="which provider the catalogue CSVs derive from is not established here"),
    _P("package.webapp_static", "package_data", "src/webapp static files shipped inside the wheel", ("package:src.webapp=static/*", "package:src.webapp=static/vendor/*"), ("redistribution",), open_=False,
       note="user-interface code and vendored libraries, not provider data (their own licences are outside this registry)"),
)
PATHS += (
    # --- found by the AST scan and the widened route/client verbs (wave 1c fix). Each is a PROPOSAL (owner_decision_open, no datasets declared, so denied if enforced); no grant is implied.
    _P("writer.signalroute_user_records", "state", "signal route: user records written through an atomic temporary file and os.replace", ("file:src/webapp/signalroute.py",), ("storage",),
       note="a user-record store (the user's own signal definitions); local working state; found by the AST scan (Z.open_private + os.replace), which the textual scan cannot see"),
    _P("writer.experiment_cache", "state", "experiment artifact cache: JSON entries written through a temporary file and os.replace under a caller-given root", ("file:src/experiment/cache.py",), ("storage",),
       note="local working state of the experiment layer (a cached node payload with its label and hash); it stores no provider response and exports nothing; a PROPOSAL, no grant is implied"),
    _P("route.health_snapshots", "route", "list of data-health snapshots", ("route:/api/health/snapshots",), ("research",), open_=False,
       note="read for DISPLAY by the data-health page (owner operation internal_display): a listing, not an export, so the shadow hook does not record it (W1E-B1)"),
    _P("route.options_snapshot", "route", "keep today's option chain of an underlying (one file per date)", ("route:/api/options/snapshot",), ("storage",), note="writes a local file per date; the chain's provider is the caller's"),
    _P("route.training_archive", "route", "training archive", ("route:/api/training/archive",), ("storage", "derived_outputs"), note="matched by the 'archive' verb; what it archives is not established by the scan"),
    _P("route.lab_dynamic", "route", "lab routes composed by concatenation ('/api/<lab>/' + name) in the execution, fundamentals, options and systemic lab modules",
       tuple("route:dynamic:src/webapp/" + f for f in ("execution_api.py", "fundlab_api.py", "options_lab_api.py", "systemic_api.py")), ("derived_outputs",),
       note="computed results returned to the caller; the route names are built at run time, so the scan can say only that the module composes routes"),
)
PATHS += (
    # --- Wave 3 / Wave 8 writers (gate stage 2, operation mapping verification). REAL operation mappings; shadow only, nothing granted.
    _P("route.viz_export", "route", "visualisation export: the same chart spec as a CSV or JSON body with its provenance header (POST /api/viz/export; the client turns the returned content into a download)",
       ("route:/api/viz/export", "file:src/webapp/viz_api.py"), ("derived_outputs",),
       note="derived_result_export: the body is rebuilt from the spec's own data source, so it can carry the values of any dataset the builder reads; the datasets are chosen by the caller (scope not declared, so denied if enforced). "
            "The other /api/viz routes (render, validate, prove, reproduce) return the spec to the page for DISPLAY (internal_display) and are not export routes. viz_api.py performs no file write: it is found by the writer scan through its to_csv/to_json renderers"),
)
_BY_ID = {p.id: p for p in PATHS}
if len(_BY_ID) != len(PATHS):
    raise GateError("duplicate path ids in the gate inventory")


def paths() -> tuple:
    return PATHS


def get_path(path_id: str) -> ExportPath:
    try:
        return _BY_ID[path_id]
    except KeyError:
        raise GateError(f"unknown gate path '{path_id}'") from None


# ------------------------------------------------------------------------------------------------------------------------ mode
def current_mode(environ=None) -> dict:
    """The mode from explicit configuration. Default ``shadow``; ``enforce`` only when :data:`MODE_ENV` says so. Any other value is an error (never read as shadow, never as enforce)."""
    raw = (environ if environ is not None else os.environ).get(MODE_ENV)
    if raw in (None, ""):
        return {"mode": DEFAULT_MODE, "source": "default", "env": MODE_ENV}
    if raw not in MODES:
        raise GateError(f"{MODE_ENV} must be one of {MODES}, not {raw!r}")
    return {"mode": raw, "source": "environment", "env": MODE_ENV}


# ------------------------------------------------------------------------------------------------------------------------ decisions
@dataclass(frozen=True)
class GateDecision:
    path_id: str
    mode: str
    registered: bool
    operations: tuple
    datasets: tuple
    scope_declared: bool
    refusals: tuple = ()            # ({dataset, operation, reason}, ...)
    quarantined: tuple = ()         # datasets whose redistribution is not confirmed
    would_refuse: bool = False
    effective_allowed: bool = True  # shadow: always True (nothing is changed); enforce: not would_refuse
    note: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _evaluate(path_id: str, operations: tuple, datasets, mode: str, registered: bool, note: str = "") -> GateDecision:
    if mode not in MODES:
        raise GateError(f"mode must be one of {MODES}")
    ds = tuple(datasets or ())
    refusals, quarantined = [], []
    if not registered:
        refusals.append({"dataset": "", "operation": "", "reason": "the path is not in the gate inventory: unknown is denied"})
    elif operations and not ds:
        refusals.append({"dataset": "", "operation": ",".join(operations), "reason": "the datasets this path carries were not declared: scope unknown, so denied"})
    for key in ds:
        provider, _, dataset = str(key).partition("/")
        try:
            row = registry.get(provider, dataset)
        except registry.RegistryError:
            refusals.append({"dataset": key, "operation": ",".join(operations), "reason": "not in the provider registry: unknown is denied"})
            quarantined.append(key)
            continue
        if not row.licence.permits("redistribution"):
            quarantined.append(key)
        for op in operations:
            try:
                registry.licence_gate(op, provider, dataset)
            except LicenceError as error:
                refusals.append({"dataset": key, "operation": op, "reason": str(error)})
    would = bool(refusals)
    return GateDecision(path_id, mode, registered, tuple(operations), ds, bool(ds) or not operations, tuple(refusals), tuple(sorted(set(quarantined))), would, (not would) or mode == "shadow", note)


def check_path(path_id: str, datasets=None, mode: str | None = None) -> GateDecision:
    """Evaluate a path. ``datasets`` are the ``provider/dataset`` keys the content carries (default: those the inventory declares). Pure: records nothing, raises nothing for a refusal."""
    mode = mode or current_mode()["mode"]
    p = _BY_ID.get(path_id)
    if p is None:
        return _evaluate(path_id, (), (), mode, False)
    return _evaluate(path_id, p.operations, datasets if datasets is not None else p.datasets, mode, True, p.note)


def check_bundle(datasets, mode: str | None = None) -> GateDecision:
    """A bundle that contains ANY quarantined dataset (redistribution not confirmed) is refused as a whole: one entry decides it."""
    return check_path("bundle.any", tuple(datasets or ()), mode)


class ShadowLog:
    """What the gate WOULD have refused, from :func:`guard` calls in this process (bounded; in memory; never persisted). Provenance: ``observed_call``, not simulated."""

    @checked_counts(positive=('size',), whole=('size',), maximum={'size': 10_000_000})
    def __init__(self, size: int = LOG_SIZE):
        self._d: deque = deque(maxlen=size)

    def record(self, decision: GateDecision, export_class: str | None = None) -> dict:
        entry = {"at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "provenance": "observed_call", **decision.as_dict()}
        if export_class:
            entry["export_class"] = export_class
        self._d.append(entry)
        return entry

    def entries(self) -> list:
        return list(self._d)

    def clear(self) -> None:
        self._d.clear()


LOG = ShadowLog()


def guard(path_id: str, datasets=None, mode: str | None = None, log: ShadowLog | None = None) -> GateDecision:
    """The call an export or publication path makes. Shadow: records the decision and returns it, NEVER raises and never changes what the caller does. Enforce: raises :class:`LicenceError` when the decision
    is a refusal. A guard in a route is added only by a change that the owner has approved (the shadow-to-enforce date is an owner decision)."""
    d = check_path(path_id, datasets, mode)
    (log if log is not None else LOG).record(d)
    if d.mode == "enforce" and d.would_refuse:
        raise LicenceError(f"{path_id}: refused by the licence gate: " + "; ".join(r["reason"] for r in d.refusals))
    return d


# The owner's operation classes for a place where data leaves the working tree, per inventoried route (a PROPOSED mapping: the operation checked is still the registry operation of the inventory entry).
# Staged rollout required by the owner directive: inventory + shadow -> mapping verification -> remediation -> independent gate verification -> activation. Only the first stage exists; NOTHING here is enforced.
EXPORT_CLASSES = ("raw_data_export", "derived_result_export", "repository_bundling", "publication")
ROUTE_CLASS = {
    "route.health_export": "derived_result_export", "route.research_export": "derived_result_export",
    "route.fund_pit_export": "raw_data_export", "route.options_snapshot": "raw_data_export", "route.storage_backup": "repository_bundling", "route.training_archive": "repository_bundling",
    "route.viz_export": "derived_result_export",
    "route.ml_report": "derived_result_export", "route.ml_report_html": "publication", "route.ml_delay_report": "derived_result_export",
}


# PROPOSED mapping (owner_decision_open where uncertain) of every inventoried route to the OWNER's operations (registry.OWNER_OPERATIONS); shadow only. A route class that EXPORTS provider data must evaluate the
# redistribution right: that is what the registry gate calls an export of provider data, and what a raw-data export, a repository bundle and a publication all need.
ROUTE_OWNER_OPERATIONS = {
    "route.viz_export": ("derived_result_export",), "route.health_export": ("derived_result_export",), "route.health_report": ("internal_display",), "route.research_export": ("derived_result_export",), "route.ml_report": ("derived_data_generation", "derived_result_export"),
    "route.ml_delay_report": ("derived_result_export",), "route.ml_report_html": ("derived_result_export", "publication"), "route.fund_pit_export": ("raw_data_export",), "route.options_snapshot": ("raw_data_export",),
    "route.storage_backup": ("repository_bundling",), "route.training_archive": ("repository_bundling",), "route.health_snapshots": ("internal_display",), "route.storage_backups_list": ("internal_display",),
}


def owner_operations_of(path_id: str) -> tuple:
    """The owner operations proposed for an inventoried route ( () when none is mapped)."""
    return ROUTE_OWNER_OPERATIONS.get(path_id, ())


def _extend_route_operations() -> None:
    """Add the registry operations that the proposed owner operations need to the inventory entries (additive: an existing operation is never removed), so a raw-data export evaluates 'redistribution'."""
    global PATHS, _BY_ID
    out = []
    for p in PATHS:
        extra = tuple(op for o in ROUTE_OWNER_OPERATIONS.get(p.id, ()) if p.id in ROUTE_CLASS and ROUTE_CLASS[p.id] in ("raw_data_export", "repository_bundling", "publication") for op in registry.OWNER_OPERATION_MAP[o])
        out.append(replace(p, operations=tuple(dict.fromkeys(p.operations + extra))) if extra else p)
    PATHS = tuple(out)
    _BY_ID = {p.id: p for p in PATHS}


_extend_route_operations()


@lru_cache(maxsize=1)
def _route_index() -> dict:
    return {loc[len("route:"):]: p.id for p in PATHS if p.id in ROUTE_CLASS for loc in p.locators if loc.startswith("route:") and not loc.startswith("route:dynamic:")}


def shadow_route(route: str, log: ShadowLog | None = None) -> GateDecision | None:
    """Called by the web server for every authorised request to an inventoried export, bundle or backup route: evaluates the route's inventory entry in SHADOW mode (whatever :data:`MODE_ENV` says: enforcement is not
    active anywhere), records it in the shadow log with its export class, and returns the decision. Returns None for a route that is not an export route. NEVER raises and never changes the response."""
    try:
        path_id = _route_index().get(route)
        if path_id is None:
            return None
        d = check_path(path_id, None, "shadow")
        (log if log is not None else LOG).record(d, ROUTE_CLASS[path_id])
        return d
    except Exception:                                                                                     # a logging aid must never break a request
        return None


# ------------------------------------------------------------------------------------------------------------------------ scan
_ARG = r"(?:[^()\n]|\([^()\n]*\))*"       # call arguments on one line, one level of nested parentheses
_WRITER_RE = re.compile(r"\.to_csv\(|\.to_parquet\(|\.write_text\(|\.write_bytes\(|zipfile|\.to_html\(|\.to_json\(|\.savefig\(|\.write_html\(|to_excel\(|ExcelWriter\(|shutil\.(copy|make_archive)|json\.dump\(|pickle\.dump|np\.save"
                     r"|sqlite3\.connect"
                     r"|\.to_pickle\(|\.to_feather\(|\.to_hdf\(|\.to_markdown\(|\.to_latex\(|\.to_sql\(|\.to_stata\(|\.to_xml\(|write_table\(|write_feather\(|joblib\.dump\(|torch\.save\("
                     r"|open\(" + _ARG + r"(?:,\s*|\bmode\s*=\s*)[\"'][wax][bt+]*[\"']"       # open(p, 'w'), open(p, mode='wb')
                     r"|\.open\(\s*[\"'][wax][bt+]*[\"']")                                          # Path(p).open('w')
# W1C-G10: the verbs that name an export (case-insensitive: Export, EXPORT) plus dump / archive / share / csv / snapshot; a path built by concatenation ("/api/execsim/" + name) is found as a dynamic route of its file
_ROUTE = re.compile(r"(?i)[\"'](/api/[A-Za-z0-9_/\-]*(?:export|download|backup|bundle|publish|zip|report|dump|archive|share|csv|snapshot)[A-Za-z0-9_/\-]*)[\"']")
_ROUTE_DYNAMIC = re.compile(r"[\"']/api/[A-Za-z0-9_/\-]*[\"']\s*\+")
# W1C-G11: besides download(): the File System Access picker, a clipboard write, and a data: URI of a text or document type
_CLIENT = re.compile(r"download\(|\.download\s*=|createObjectURL|\bsaveAs\(|setAttribute\(\s*[\"']download[\"']|showSaveFilePicker|clipboard\.writeText|[\"']data:(?:text|application)/[A-Za-z0-9+.\-]+")
_DATA_DIRS = (("data/raw", "data"), ("data/metadata", "data"))


# ------------------------------------------------------------------------------------------------------------------------ AST writer scan (W1C-G7..G9)
_MODE = re.compile(r"[rwaxbtU+]{1,5}(?::[A-Za-z0-9]+)?")
_OPEN_FUNCS = {"open", "io.open", "gzip.open", "bz2.open", "lzma.open", "codecs.open", "builtins.open", "_open", "os.fdopen", "tarfile.open"}
_WRITE_FLAGS = {"O_WRONLY", "O_RDWR", "O_CREAT", "O_APPEND", "O_TRUNC", "O_EXCL"}
_MOVERS = {"shutil.move", "os.replace", "os.rename", "urllib.request.urlretrieve", "urlretrieve", "request.urlretrieve"}
_YAML = {"yaml.dump", "yaml.safe_dump", "yaml.dump_all", "yaml.safe_dump_all"}                         # write to a stream only when one is given (without it they return a string)
_OFFICE = (".xlsx", ".xlsm", ".xls", ".docx", ".pptx")


def _dotted(node: ast.AST) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return ""


def _mode_literals(node: ast.AST):
    """Every string constant the node can evaluate to (a conditional expression gives both branches)."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        yield node.value
    elif isinstance(node, ast.IfExp):
        yield from _mode_literals(node.body)
        yield from _mode_literals(node.orelse)


def _writes_mode(value: str) -> bool:
    return bool(_MODE.fullmatch(value)) and any(c in value.split(":")[0] for c in "wax+")


_CANDIDATE = re.compile(r"open|replace|rename|move|urlretrieve|\.save|yaml")


@lru_cache(maxsize=4096)
def ast_writes(text: str) -> bool:
    """True when the module CALLS something that writes: ``open``-like with a writing mode on any line layout (``'r+'`` included), ``os.open`` with a writing flag, ``shutil.move`` / ``os.replace`` / ``urlretrieve``,
    ``tarfile.open(p, 'w:gz')``, ``numpy.save*`` under any alias, ``yaml.dump``, ``<workbook>.save('x.xlsx')``. A module that does not parse is not decided here (the textual scan still sees it)."""
    if not _CANDIDATE.search(text):
        return False                                                                                  # no call name that could write: skip the parse
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return False
    numpy_names = {"numpy", "np"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            numpy_names |= {a.asname for a in node.names if a.name == "numpy" and a.asname}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else name
        if name in _OPEN_FUNCS or attr == "open":
            modes = list(node.args[1:2]) + [k.value for k in node.keywords if k.arg == "mode"]
            if attr == "open" and name not in _OPEN_FUNCS:                                            # Path(p).open('w') takes the mode first
                modes += list(node.args[:1])
            if any(_writes_mode(v) for m in modes for v in _mode_literals(m)):
                return True
        if name == "os.open" and any(isinstance(n, ast.Attribute) and n.attr in _WRITE_FLAGS or isinstance(n, ast.Name) and n.id in _WRITE_FLAGS for a in node.args[1:2] for n in ast.walk(a)):
            return True
        if name in _MOVERS or name.endswith(".urlretrieve"):
            return True
        if name in _YAML and (len(node.args) >= 2 or any(k.arg == "stream" for k in node.keywords)):
            return True
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("save", "savez", "savez_compressed", "savetxt") and _dotted(node.func.value) in numpy_names:
            return True
        if isinstance(node.func, ast.Attribute) and node.func.attr == "save" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and node.args[0].value.lower().endswith(_OFFICE):
            return True
    return False


class _WriterScan:
    """``search(text)`` is truthy when the module text has a writer by the textual pattern OR by the AST pass (one place that decides what a writer is)."""

    @staticmethod
    def search(text: str):
        return _WRITER_RE.search(text) or ast_writes(text) or None


_WRITER = _WriterScan()


def scan(root: str | Path | None = None) -> set:
    """Every writer or export locator found by static search. Textual: it finds where something CAN be written, not what is written."""
    root = Path(root) if root else ROOT
    out = set()
    for sub, pattern in (("src", "**/*.py"), ("scripts", "*.py")):
        for p in sorted((root / sub).glob(pattern)):
            rel = p.relative_to(root).as_posix()
            if rel == SELF or "__pycache__" in rel:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            if _WRITER.search(text):
                out.add("file:" + rel)
    for p in sorted((root / "src" / "webapp").rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for m in _ROUTE.finditer(text):
            out.add("route:" + m.group(1))
        if _ROUTE_DYNAMIC.search(text):
            out.add("route:dynamic:" + p.relative_to(root).as_posix())
    for p in sorted((root / "src" / "webapp" / "static").rglob("*.js")):
        if _CLIENT.search(p.read_text(encoding="utf-8", errors="ignore")):
            out.add("client:" + p.relative_to(root).as_posix())
    raw = root / "data" / "raw"
    if raw.is_dir():
        for child in sorted(raw.iterdir()):
            out.add("data:" + child.relative_to(root).as_posix())
    if (root / "data" / "metadata").is_dir():
        out.add("data:data/metadata")
    pyproject = root / "pyproject.toml"
    if pyproject.is_file():
        for pkg, pats in tomllib.loads(pyproject.read_text(encoding="utf-8")).get("tool", {}).get("setuptools", {}).get("package-data", {}).items():
            for pat in pats:
                out.add(f"package:{pkg}={pat}")
    return out


def inventory_locators() -> set:
    return {loc for p in PATHS for loc in p.locators}


def unrouted(root: str | Path | None = None) -> list:
    """Writer or export locators found in the repository that no inventory entry names. Any entry here is a path nobody has mapped to an operation."""
    return sorted(scan(root) - inventory_locators())


def stale(root: str | Path | None = None) -> list:
    """Inventory locators that the scan no longer finds (a removed file, route or directory)."""
    return sorted(inventory_locators() - scan(root))


# ------------------------------------------------------------------------------------------------------------------------ report
def _row_matrix() -> list:
    out = []
    for r in registry.ROWS:
        lic = r.licence
        out.append({"key": r.key, "origin": r.origin, "verified": lic.verified, "quarantined": not lic.permits("redistribution"),
                    "ops": {op: lic.permits(op) for op in registry.OPERATIONS}, "reviewer": lic.reviewer, "reviewed_on": lic.reviewed_on, "clause_ref": lic.clause_ref, "quotation": lic.quotation,
                    "evidence_complete": bool(lic.reviewer and lic.clause_ref) if lic.verified else False})
    return out


def report(root: str | Path | None = None, log: ShadowLog | None = None) -> dict:
    """The read-only gate report: mode, the evaluated path matrix, the row x operation matrix, the shadow log, the scan result. Every block carries its provenance."""
    mode = current_mode()
    decisions = []
    for p in PATHS:
        d = check_path(p.id, None, mode["mode"])
        decisions.append({**p.as_dict(), "decision": d.as_dict()})
    rows = _row_matrix()
    un, st = unrouted(root), stale(root)
    log_entries = (log if log is not None else LOG).entries()
    return {
        "mode": mode,
        "operations": list(registry.OPERATIONS),
        "paths": decisions,
        "rows": rows,
        "log": log_entries,
        "scan": {"unrouted": un, "stale": st, "n_found": len(scan(root)), "classification": CLASSIFICATION},
        "summary": {"paths": len(PATHS), "paths_would_refuse": sum(1 for d in decisions if d["decision"]["would_refuse"]), "paths_wired": sum(1 for p in PATHS if p.wired), "rows": len(rows),
                    "rows_quarantined": sum(1 for r in rows if r["quarantined"]), "rows_verified": sum(1 for r in rows if r["verified"]), "log_entries": len(log_entries)},
        "provenance": {"paths": "inventory by static search; operation mapping is a proposal awaiting an owner decision",
                       "decisions": "evaluated: the registry rule applied to the inventory, NOT observed traffic",
                       "rows": "the registry as committed; verified means the terms were read on the date shown, by the reviewer shown",
                       "log": "observed_call: shadow evaluations recorded in this process by the web server (shadow_route) and by guard() callers; nothing is enforced"},
        "notes": ["Shadow mode records what would be refused and changes no response; enforce is selectable only by explicit configuration, and the date it becomes the default is an owner decision.",
                  "Unknown is denied. Public accessibility never implies a right. A quarantined dataset (redistribution not confirmed) blocks any bundle that includes it.",
                  "The P24.14.01 'override logged' clause is NOT implemented and is superseded by amendment A2-001 (docs/phase_ii/amendments.md): it conflicts with OD-09 and with the owner rule that an override must not manufacture a missing right; no override exists.",
                  "An engineering record, not legal advice."],
    }
