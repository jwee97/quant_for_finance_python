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
import json
import os
import re
import tomllib
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

from . import registry, route_classes
from .registry import LicenceError

MODES = ("shadow", "enforce")
DEFAULT_MODE = "shadow"
MODE_ENV = "QL_DATAPLATFORM_GATE_MODE"
LOG_SIZE = 500
ROOT = Path(__file__).resolve().parents[2]
SELF = "src/dataplatform/gate.py"                      # excluded from the writer scan: it contains the search patterns (audit_guard.py, which holds the audit event names as data, is excluded with it)
CLASSIFICATION = "by file path and static search; not reviewed line by line, so what a writer writes is not established"


class GateError(ValueError):
    """An invalid mode or request to the gate (not a licence refusal: those are :class:`LicenceError`)."""


_WORKFLOWS = tuple("file:.github/workflows/" + n for n in ("benchmark.yml", "ci.yml", "live-feeds.yml", "ml-heavy.yml"))
_REPORT_FILES = (
    "src/assistant/documents.py", "src/framework/dashboard.py", "src/framework/docs.py", "src/framework/tearsheet.py", "src/ml/model_report.py", "src/research/verification_coverage.py",
    "src/utils/plotting.py",
)
_ROUTE_FILES = (
    "src/webapp/health_api.py", "src/webapp/research_api.py", "src/webapp/store_api.py",
)
_INGEST_FILES = (
    "src/framework/data.py", "src/framework/crypto_bundle.py",                       # callers of the downloaders (missing series are acquired into data/acquired)
    "src/data/acquisition.py",                       # the helper that routes new downloads to data/acquired and writes them atomically
    "src/assets/crypto_store.py", "src/assets/free_data/store.py", "src/assets/free_data/yahoo_futures.py", "src/assets/margin_schedules.py", "src/assets/option_history.py", "src/data/altdata.py",
    "src/data/clean.py", "src/webapp/signals_api.py", "src/data/crypto.py", "src/data/download.py", "src/data/macro.py", "src/data/validation.py", "src/dataplatform/rawstore.py", "src/dataplatform/revisions.py", "src/fundamentals/cli.py",
    "src/fundamentals/filings/cvm.py", "src/fundamentals/filings/dart.py", "src/fundamentals/filings/edinet.py", "src/fundamentals/filings/esef.py", "src/fundamentals/importer/arelle_check.py",
    "src/fundamentals/importer/benchmark.py", "src/fundamentals/importer/docling_adapter.py", "src/fundamentals/importer/pipeline.py", "src/fundamentals/pitstore.py",
    "src/fundamentals/providers/sec_edgar.py", "src/fundamentals/schema.py", "src/marketdata/client.py", "src/marketdata/loaders.py", "src/marketdata/massive.py", "src/marketdata/storage.py",
    "src/research_db/builder.py", "src/utils/providers.py", "src/webapp/data_finzdata.py", "src/webapp/finzdata.py", "src/webapp/universe.py",
)
_STATE_FILES = (
    "src/algo/catalog.py", "src/framework/demo.py", "src/ml/live.py", "src/alphalab/catalog.py", "src/alphalab/registry.py", "src/assets/experiments.py", "src/assistant/sqlguard.py", "src/backtest/engine.py", "src/books/catalog.py",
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
    "scripts/run_fundamentals_studies.py", "scripts/run_inference_simulations.py", "scripts/verify_wave4e_simulations.py", "scripts/gen_johansen_tables.py", "scripts/verify_wave4r_simulations.py", "scripts/measure_bai_ng_rates.py", "scripts/seal_legacy_status.py", "experiments/stage15_macro.py", "experiments/stage19_probabilistic.py", "experiments/stage23_altdata.py", "experiments/stage28_text.py", "scripts/run_ts_simulations.py", "scripts/run_ts_retrospective.py",
    # V2-G-S1 (round 2): experiment and benchmark scripts, found once the scan covered experiments/ and benchmarks/. Same proposed mapping as scripts/: they write reports, figures and logs that may be committed.
    "benchmarks/fundamentals_importer/generate.py", "benchmarks/fundamentals_importer/harness.py", "benchmarks/fundamentals_importer/real_structures.py", "benchmarks/fundamentals_importer/report.py", "benchmarks/fundamentals_perf.py", "experiments/context.py", "experiments/forecast_study.py", "experiments/institutional_findings.py", "experiments/library_survey.py", "experiments/live_feed_smoke.py", "experiments/plant_bugs.py", "experiments/run_all.py", "experiments/stage01_data.py", "experiments/stage12_results.py", "experiments/stage16_regimes.py", "experiments/stage17_dynamic_covariance.py", "experiments/stage21_bayesian.py", "experiments/stage24_combination.py", "experiments/stage26_distributed.py", "experiments/stage30_library.py", "experiments/stage34_foundation.py", "experiments/strategies.py", "experiments/timing_world.py",
    "scripts/run_microstructure_studies.py", "scripts/run_network_illustration.py", "scripts/run_options_studies.py", "scripts/run_portfolio_studies.py",
    "scripts/run_regime_studies.py", "scripts/run_research_architecture_studies.py", "scripts/run_sequential_simulations.py", "scripts/run_systemic_studies.py", "scripts/test_order_smoke.py",
    "scripts/tracker.py", "scripts/notebook_io.py", "scripts/vendor_libs.py", "scripts/verification_coverage.py", "scripts/verification_queue.py", "scripts/verify_exchanges.py", "scripts/verify_windows_recovery.py",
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
    _P("route.storage_backup_download", "route", "bytes of one backup zip of data/user databases returned to the browser (base64)", ("route:/api/storage/backup-download",), ("storage", "redistribution"), note="round 6 (V6-I1): the download that the backup route used to do inline; an export route"),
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
    _P("writer.reports", "report", "tearsheets, dashboards, documentation and model-report writers (HTML and figures with series values)", _files("", _REPORT_FILES) + _WORKFLOWS, ("derived_outputs", "redistribution"),
       note="includes the CI workflows that publish files with actions/upload-artifact (V4-S8): the proposed mapping is publication of derived outputs; none of them carries a declared dataset"),
    _P("writer.route_modules", "state", "route modules that also write files or databases (health, research, store)", _files("", _ROUTE_FILES), ("storage",)),
    _P("writer.ingest", "ingest", "downloaders, adapters and stores that write provider data to disk (local working copies)", _files("", _INGEST_FILES), ("storage",)),
    _P("writer.state", "state", "stores, registries, caches and run records that write local working state", _files("", _STATE_FILES), ("storage",), note="may embed provider-derived values; local only"),
    _P("writer.scripts", "script", "scripts under scripts/ that write reports, logs and tracking files that may be committed", _files("", _SCRIPT_FILES), ("derived_outputs", "redistribution")),
    # --- found by the widened scan (wave 1b fix: keyword-mode and Path.open writers, more table/object writers, vendored client code). The operation mapping is a PROPOSAL (owner_decision_open); no grant is implied.
    _P("writer.append_logs", "state", "append-only logs and ledgers opened with Path.open('a'/'a+b') (extraction log, benchmark ledger, data-health log, ML-lab gate ledger, web observability log)",
       tuple("file:" + f for f in ("src/utils/logging.py", "src/assistant/extraction.py", "src/benchmarks/policy.py", "src/data/health.py", "src/mllab/gate.py", "src/webapp/obs.py")), ("storage",), note="local working state; what a record embeds is not established"),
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
    _P("package.free_data_csv", "package_data", "src/assets/free_data/*.csv shipped inside the wheel", ("package:src.assets.free_data=*.csv",), ("redistribution",), datasets=("finzdata/futures_contracts", "yahoo/futures_chart"), note="which provider the catalogue CSVs derive from is not established here"),
    _P("package.webapp_static", "package_data", "src/webapp static files shipped inside the wheel", ("package:src.webapp=static/*", "package:src.webapp=static/vendor/*"), ("redistribution",), open_=False,
       note="user-interface code and vendored libraries, not provider data (their own licences are outside this registry)"),
)
PATHS += (
    # --- found by the AST scan and the widened route/client verbs (wave 1c fix). Each is a PROPOSAL (owner_decision_open, no datasets declared, so denied if enforced); no grant is implied.
    _P("writer.signalroute_user_records", "state", "signal route: user records written through an atomic temporary file and os.replace", ("file:src/webapp/signalroute.py",), ("storage",),
       note="a user-record store (the user's own signal definitions); local working state; found by the AST scan (Z.open_private + os.replace), which the textual scan cannot see"),
    _P("writer.experiment_cache", "state", "experiment artifact cache: JSON entries written through a temporary file and os.replace under a caller-given root", ("file:src/experiment/cache.py",), ("storage",),
       note="local working state of the experiment layer (a cached node payload with its label and hash); it stores no provider response and exports nothing; a PROPOSAL, no grant is implied"),
    _P("route.inference_report", "route", "inference report assembled from caller-supplied results (round 7: the merged Wave 3 route; the URL matches the export verb 'report')", ("route:/api/inference/report",), (), open_=False,
       note="builds a report from the numbers the caller sends; reads no provider data and writes nothing: not provider data"),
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
AUDIT_ENV = "QUANT_GATE_AUDIT_LOG"            # optional path of an append-only JSON-lines audit file of gate decisions (decisions only: never a key, a token or a request body)
_ACTIVATION_CACHE: dict = {}
_LAST_GOOD: dict = {}
ACTIVATION_TTL_SECONDS = 20.0
_SCRATCH_TREE = None                         # set ONLY by src/dataplatform/gate_testing.py (never imported by production code): the tree whose activation record is read
ENFORCING_SOURCES = ("activation_record", "activation_record_invalid")


def _repo_root() -> Path:
    return Path(_SCRATCH_TREE) if _SCRATCH_TREE is not None else ROOT


_ACT_LOCAL = __import__("threading").local()                  # set while THIS thread validates the record: the runtime guard must not re-enter the validation from the git subprocess it starts


def tree_marker():
    """Which tree the record is read from (an opaque value; the runtime guard re-reads the mode when it changes)."""
    return _repo_root()


def computing_activation() -> bool:
    return bool(getattr(_ACT_LOCAL, "on", False))


def _activation(root=None) -> dict:
    prior = getattr(_ACT_LOCAL, "on", False)
    _ACT_LOCAL.on = True
    try:
        return _activation_state(root)
    finally:
        _ACT_LOCAL.on = prior


def _activation_state(root=None) -> dict:
    """The state of the activation record of THIS repository (V5-W1: callers cannot choose the tree). ``active``: a valid record. ``present`` and not ``active``: a record that does not validate (damaged, emptied, future-dated,
    stale digest, deleted report, unknown field, garbage): the gate FAILS CLOSED, see :func:`current_mode`. Absent file: shadow. A failure of git itself (transient) keeps the last validated decision of an UNCHANGED record, else
    fails closed. Cached for a few seconds per (root, file stat)."""
    import time
    base = Path(root) if root is not None else _repo_root()
    f = base / "config" / "gate_activation.json"
    if not os.path.lexists(f):
        hit = _ACTIVATION_CACHE.get(str(base))
        if hit is not None and hit[0] == ("absent",) and time.monotonic() - hit[1] < ACTIVATION_TTL_SECONDS:      # the git question below is asked once per window, not per request
            return hit[2]
        _ACTIVATION_CACHE.pop(str(base), None)
        if not (base / ".git").exists():                    # no .git (the shipped Docker image excludes it): an absent record is shadow; documented, git cannot say whether it was tracked
            return {"active": False, "present": False, "reason": "no activation record"}
        try:                                                # V6-W1: with .git, a record that HEAD or the index tracks but the working tree lacks is a DAMAGED record: fail closed (invalid), never shadow
            from . import gate_stages
            state = gate_stages.activation_state(base)
        except Exception as error:
            state = {"active": False, "present": True, "reason": f"the activation record is absent and git could not be consulted ({type(error).__name__}): failing closed"}
        if state.get("present"):
            _audit({"event": "activation_record_invalid", "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "reason": str(state.get("reason", ""))[:300],
                    "message": "the licence gate is FAILING CLOSED: every export is refused until the record is repaired."})
            out = {"active": False, "present": True, "reason": state.get("reason", "")}
        else:
            out = {"active": False, "present": False, "reason": "no activation record"}
        _ACTIVATION_CACHE[str(base)] = (("absent",), time.monotonic(), out)
        return out
    try:
        st = os.lstat(f)
        key = (st.st_mtime_ns, st.st_size, st.st_ino, st.st_ctime_ns)             # ctime changes on any in-place write even when size and mtime are restored (round 7)
    except OSError:
        key = None
    hit = _ACTIVATION_CACHE.get(str(base))
    if hit is not None and hit[0] == key and time.monotonic() - hit[1] < ACTIVATION_TTL_SECONDS:
        return hit[2]
    try:
        from . import gate_stages                           # lazy: gate_stages imports this module
        state = gate_stages.activation_state(base)
        if state.get("transient"):
            good = _LAST_GOOD.get(str(base))
            if good is not None and good[0] == key:         # git failed once: keep the decision validated for this very file
                state = {**good[1], "stale": True, "reason": state["reason"]}
    except Exception as error:                              # never raise from a mode lookup; a present record that cannot be evaluated fails closed
        state = {"active": False, "present": True, "reason": f"activation record could not be evaluated: {type(error).__name__}"}
    if state.get("active") and not state.get("stale"):
        _LAST_GOOD[str(base)] = (key, state)
    elif not state.get("active"):
        _audit({"event": "activation_record_invalid", "at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "reason": str(state.get("reason", ""))[:300],
                "message": "the licence gate is FAILING CLOSED: every export is refused until the record is repaired. After any change to the mapping (inventory, OWNER_OPERATION_MAP) re-verify (stage 4) and re-activate (stage 5)."})
    _ACTIVATION_CACHE[str(base)] = (key, time.monotonic(), state)
    return state


def current_mode(environ=None, root=None) -> dict:
    """The mode. A present activation record makes it ``enforce`` and nothing in the environment or an argument can lower it: a VALID record gives ``source: activation_record``; a present record that does not validate gives
    ``source: activation_record_invalid`` (fail closed: exports are refused, internal workflows continue). Only an ABSENT record leaves the default ``shadow``; ``enforce`` can still be requested through :data:`MODE_ENV` (stricter
    only, library-level). Any other value of the variable is an error."""
    raw = (environ if environ is not None else os.environ).get(MODE_ENV)
    if raw not in (None, "") and raw not in MODES:
        raise GateError(f"{MODE_ENV} must be one of {MODES}, not {raw!r}")
    act = _activation()                                       # ``root`` is accepted for compatibility and ignored
    if act.get("active"):
        rec = act["record"]
        return {"mode": "enforce", "source": "activation_record", "env": MODE_ENV, "activated_on": rec["activated_on"], "commit": rec["commit"]}
    if act.get("present"):
        return {"mode": "enforce", "source": "activation_record_invalid", "env": MODE_ENV, "reason": act.get("reason", ""), "refuse_exports": True}
    if raw in (None, ""):
        return {"mode": DEFAULT_MODE, "source": "default", "env": MODE_ENV}
    return {"mode": raw, "source": "environment", "env": MODE_ENV}


def _effective_mode(mode: str | None) -> str:
    """The mode a decision is evaluated in. Under any activation record (valid or not) it is enforce whatever ``mode`` says (V5-W1)."""
    act = _activation()
    if act.get("active") or act.get("present"):
        return "enforce"
    return mode or current_mode()["mode"]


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


def floor_datasets(p: "ExportPath", extra=None) -> tuple:
    """The inventory's declared datasets are a FLOOR (V2-G-D1): a caller may ADD datasets (a stricter scope) but can never swap or remove one, so a parameter cannot manufacture a right."""
    return tuple(dict.fromkeys(tuple(p.datasets) + tuple(extra or ())))


def check_path(path_id: str, datasets=None, mode: str | None = None, root=None) -> GateDecision:
    """Evaluate a path. ``datasets`` are ``provider/dataset`` keys the content carries IN ADDITION to those the inventory declares (the declared ones are a floor and cannot be removed). Pure: records nothing, raises nothing for a refusal."""
    mode = _effective_mode(mode)                          # ``root`` is accepted for compatibility and ignored (V5-W5)
    p = _BY_ID.get(path_id)
    if p is None:
        return _evaluate(path_id, (), (), mode, False)
    return _evaluate(path_id, p.operations, floor_datasets(p, datasets), mode, True, p.note)


def check_bundle(datasets, mode: str | None = None) -> GateDecision:
    """A bundle that contains ANY quarantined dataset (redistribution not confirmed) is refused as a whole: one entry decides it."""
    return check_path("bundle.any", tuple(datasets or ()), mode)


def _audit(entry: dict) -> None:
    """Append a would-refuse (shadow) or refused (enforce) decision to the audit file named by :data:`AUDIT_ENV`, when one is configured. Best effort: an audit-write failure never changes a shadow response (enforce refuses on its own)."""
    path = os.environ.get(AUDIT_ENV)
    if not path:
        return
    keep = {k: entry.get(k) for k in ("at", "path_id", "mode", "operations", "datasets", "would_refuse", "refusals", "export_class", "enforced", "staged_class", "event", "reason", "message") if k in entry}
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(keep, sort_keys=True, default=str) + "\n")
    except OSError:
        pass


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
        if entry.get("would_refuse"):
            _audit(entry)
        return entry

    def entries(self) -> list:
        return list(self._d)

    def clear(self) -> None:
        self._d.clear()


LOG = ShadowLog()


def guard(path_id: str, datasets=None, mode: str | None = None, log: ShadowLog | None = None, root=None) -> GateDecision:
    """The call an export, publication or bundling path makes. Shadow (no activation record): records the decision (and audits a would-refuse) and returns it, NEVER raises. Under an activation record the mode is enforce
    WHATEVER ``mode`` or ``root`` say (both are ignored: V5-W1/W5); the stage-5 owner-operation decision of :func:`gate_stages.staged_decision` is the decision, a refusal raises :class:`LicenceError`, and so does any failure to
    compute it. A record that is present but invalid refuses every export-class path. There is no override parameter: a caller can add datasets to the declared floor, never remove one, and nothing manufactures a missing right."""
    cur = current_mode()
    d = check_path(path_id, datasets, mode)
    if cur["source"] in ENFORCING_SOURCES:
        try:
            from . import gate_stages
            sd = gate_stages.staged_decision(path_id, datasets)
            refusals, would = tuple(sd.refusals), sd.would_refuse
            if cur["source"] == "activation_record_invalid" and sd.gate_class in ("export", "unknown"):
                refusals += ({"dataset": "", "operation": "", "reason": "the activation record is present but does not validate (" + str(cur.get("reason", ""))[:200] + "): every export is refused; re-verify (stage 4) and re-activate (stage 5)"},)
                would = True
            d = replace(d, would_refuse=would, effective_allowed=not would, refusals=refusals, note=(d.note + " | stage-5 decision: " + sd.gate_class).strip(" |"))
        except Exception as error:                           # enforce is fail closed: a decision that cannot be computed refuses
            d = replace(d, would_refuse=True, effective_allowed=False, refusals=({"dataset": "", "operation": "", "reason": f"the stage-5 decision could not be computed ({type(error).__name__}): denied"},))
    (log if log is not None else LOG).record(d)
    if d.mode == "enforce" and d.would_refuse:
        raise LicenceError(f"{path_id}: refused by the licence gate: " + "; ".join(r["reason"] for r in d.refusals))
    return d


# The owner's operation classes for a place where data leaves the working tree, per inventoried route (a PROPOSED mapping: the operation checked is still the registry operation of the inventory entry).
# Staged rollout required by the owner directive: inventory + shadow -> mapping verification -> remediation -> independent gate verification -> activation. Only the first stage exists; NOTHING here is enforced.
EXPORT_CLASSES = ("raw_data_export", "derived_result_export", "repository_bundling", "publication")
ROUTE_CLASS = {
    "route.health_export": "derived_result_export", "route.research_export": "derived_result_export",
    "route.fund_pit_export": "raw_data_export", "route.options_snapshot": "raw_data_export", "route.storage_backup": "repository_bundling", "route.storage_backup_download": "repository_bundling", "route.training_archive": "repository_bundling",
    "route.viz_export": "derived_result_export",
    "route.ml_report": "derived_result_export", "route.ml_report_html": "publication", "route.ml_delay_report": "derived_result_export",
}


# PROPOSED mapping (owner_decision_open where uncertain) of every inventoried route to the OWNER's operations (registry.OWNER_OPERATIONS); shadow only. A route class that EXPORTS provider data must evaluate the
# redistribution right: that is what the registry gate calls an export of provider data, and what a raw-data export, a repository bundle and a publication all need.
ROUTE_OWNER_OPERATIONS = {
    "route.viz_export": ("derived_result_export",), "route.health_export": ("derived_result_export",), "route.health_report": ("internal_display",), "route.research_export": ("derived_result_export",), "route.ml_report": ("derived_data_generation", "derived_result_export"),
    "route.ml_delay_report": ("derived_result_export",), "route.ml_report_html": ("derived_result_export", "publication"), "route.fund_pit_export": ("raw_data_export",), "route.options_snapshot": ("raw_data_export",),
    "route.storage_backup": ("repository_bundling",), "route.storage_backup_download": ("repository_bundling",), "route.training_archive": ("repository_bundling",), "route.health_snapshots": ("internal_display",), "route.storage_backups_list": ("internal_display",),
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


_ROUTE_DATASETS: dict = {}
INTERNAL_ROUTE_URLS = {
    "/api/ml/reports": "a LISTING of the reports built for one experiment (internal display: no data is exported)",
    "/api/training/archive": "moves a training run inside the gitignored data/user/training (housekeeping; nothing leaves the working tree)",
}
DYNAMIC_ROUTE_PREFIXES: dict = {}                 # round 6 (V6-R2): the blanket prefixes of the four labs are GONE: every registered lab route has its own entry in route_classes.ROUTE_TABLE; kept (empty) because the mapping digest covers it
_EXPORTISH = re.compile(r"(?i)^/api/[A-Za-z0-9_/\-]*(?:export|download|backup|bundle|publish|zip|report|dump|archive|share|csv|snapshot|pdf|html)")
_EXPORTISH_EXEMPT = ("/api/docs/", "/api/job/")


def register_route_datasets(route: str, resolver) -> None:
    """A SERVER-SIDE function ``resolver(request) -> iterable of 'provider/dataset'`` that says which datasets the route's result carries, derived from the artifact lineage (never from a client claim). A route with no resolver, or
    whose resolver fails or returns nothing, has an undeterminable scope: unknown is denied."""
    _ROUTE_DATASETS[route] = resolver


def route_datasets(route: str, request=None):
    fn = _ROUTE_DATASETS.get(route)
    if fn is None:
        return None
    try:
        out = fn(request)
        out = tuple(str(x) for x in out) if out else None
    except Exception:
        return None
    return out


@lru_cache(maxsize=1)
def _all_route_index() -> dict:
    return {loc[len("route:"):]: p.id for p in PATHS for loc in p.locators if loc.startswith("route:") and not loc.startswith("route:dynamic:")}


def route_path_id(route: str):
    """The inventory path of a URL path: an inventoried route, or a dynamic lab route; None when the URL is not inventoried."""
    pid = _all_route_index().get(route)
    if pid is None:
        for pref, target in DYNAMIC_ROUTE_PREFIXES.items():
            if route.startswith(pref):
                return target
    return pid


def route_class(route: str):
    """The declared gate class of a registered URL path from the central table (``export``, ``internal`` or ``none``), or None when the route has no class (V6-R1)."""
    row = route_classes.ROUTE_TABLE.get(route)
    if row is not None:
        return row[0]
    for pref, (cls, _why) in route_classes.PREFIX_TABLE.items():
        if route.startswith(pref):
            return cls
    return None


def unclassified_routes(routes) -> list:
    """The registered URL paths that carry no gate class (V6-R1)."""
    return sorted({r for r in routes if route_class(r) is None})


def startup_offenders(routes) -> list:
    """What makes ``server.start()`` refuse under enforcement: a route with no declared class, or an export-like route that is in no inventory entry."""
    return sorted(set(unclassified_routes(routes)) | set(check_registered_routes(routes)))


_TABULAR_KEYS = {"rows", "data", "records", "table", "tabular", "columns", "values", "series", "csv", "content", "items", "frame", "dataframe", "bars", "prices"}
WALK_MAX_DEPTH, WALK_MAX_NODES = 24, 50_000
BLOB_MIN_CHARS = 200                  # a text value this long with no spaces that decodes as base64, or this long hex x2, is a binary blob (an archive, a file) and not prose
HEX_MIN_CHARS = 256
COLUMN_MIN_LEN = 20                   # parallel arrays: two or more lists of equal length >= this are columns of a table
DISPLAY_TOTAL_POINTS = 1000           # round 8: the TOTAL of numbers a display route may return in any shape (a chart page shows a few aligned series of at most DISPLAY_MAX_POINTS points each: close, drawdown, two volatilities)
DISPLAY_MAX_POINTS = 250              # an internal DISPLAY route may show a chart of this many points (about one year of daily bars); a longer series is a bulk extraction (round 7)
_B64 = re.compile(r"[A-Za-z0-9+/_\-]+={0,2}")
_HEX = re.compile(r"[0-9a-fA-F]+")


def _blob_text(text: str) -> bool:
    import base64
    import binascii
    t = text.strip()
    if len(t) >= HEX_MIN_CHARS and _HEX.fullmatch(t):
        return True
    if len(t) >= BLOB_MIN_CHARS and _B64.fullmatch(t):
        try:
            base64.b64decode(t + "=" * (-len(t) % 4), altchars=b"-_" if ("-" in t or "_" in t) else None, validate=True)
            return True
        except (binascii.Error, ValueError):
            return False
    return False


def _walk(result):
    """Yield every node of a payload with a depth and node budget (round 7: no fixed nesting limit that a deeper payload can step around)."""
    stack, n = [(result, 0)], 0
    while stack and n < WALK_MAX_NODES:
        node, depth = stack.pop()
        n += 1
        yield node, depth
        if depth < WALK_MAX_DEPTH:
            if isinstance(node, dict):
                stack.extend((v, depth + 1) for v in node.values())
            elif isinstance(node, (list, tuple)):
                stack.extend((v, depth + 1) for v in node[:2000])


def _rows_like(v) -> bool:
    return isinstance(v, (list, tuple)) and len(v) >= 1 and all(isinstance(x, (dict, list, tuple)) for x in v[:5]) and any(isinstance(x, (dict, list, tuple)) and len(x) >= 2 for x in v[:5])


def looks_tabular(result) -> bool:
    """True when a handler result looks like a dataset: bytes; CSV-like text; a long base64 or hex string (a file); a list of rows or records; a dict of data-like keys holding rows, at any depth; or parallel column arrays (two or
    more equal-length lists of at least 20 values)."""
    for node, _d in _walk(result):
        if isinstance(node, (bytes, bytearray)):
            return True
        if isinstance(node, str):
            if (node.count("\n") >= 2 and node.count(",") >= 2) or _blob_text(node):
                return True
        elif isinstance(node, (list, tuple)) and node is result and _rows_like(node):
            return True
        elif isinstance(node, dict):
            if any(str(k).lower() in _TABULAR_KEYS and (_rows_like(v) or (isinstance(v, (list, tuple)) and len(v) >= COLUMN_MIN_LEN)) for k, v in node.items()):
                return True
            cols = [len(v) for v in node.values() if isinstance(v, (list, tuple)) and len(v) >= COLUMN_MIN_LEN]
            if len(cols) >= 2 and len(set(cols)) < len(cols):
                return True
    return False


def longest_series(result) -> int:
    """The length of the longest list in a payload (kept for reporting; the display rule is the TOTAL budget of :func:`payload_stats`)."""
    return max((len(n) for n, _d in _walk(result) if isinstance(n, (list, tuple))), default=0)


STAT_MAX_NODES = 200_000              # round 8: the total-budget walk visits every element; a payload with more nodes than this, or nested deeper than WALK_MAX_DEPTH, is REFUSED (the walk fails closed)
STAT_MAX_TEXT = 4_000_000             # a single text longer than this is not scanned and is treated as exhausting the budget
_NUMTOKEN = re.compile(r"(?<![\w.\-])-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.\-])")


def _mime_blob(text: str) -> bool:
    """A base64 text wrapped over several lines (``base64.encodebytes``): every line is base64 characters and the whole decodes."""
    lines = [x for x in text.strip().splitlines() if x]
    return len(lines) >= 2 and all(_B64.fullmatch(x.strip()) for x in lines) and _blob_text("".join(x.strip() for x in lines))


_DIGITRUN = re.compile(r"[0-9][0-9.]*")                                    # a run of digits and dots, whatever surrounds it (letters, underscores, commas, no separator at all)
_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")
DIGITRUN_CHARS_PER_NUMBER = 8                                              # a run longer than this holds several numbers glued together (a protobuf-like length-prefixed stream)
SHORT_TEXT = 64
CHUNK_MIN_CHARS = 40                                                       # a base64-looking string at least this long, in a container with others, is a chunk of a cut blob


_B64SHORT = re.compile(r"[A-Za-z0-9+/]+={0,2}")
_NFKC = __import__("unicodedata").normalize


def _encoded_units(text: str, key: bool = False) -> int:
    """Round 10 (B1/B2): a short string made only of base64 or hex characters that looks like encoded data (it holds a digit, a '+' or '/', or - for a value, not a key - several lower/upper case changes) counts as
    one number per :data:`DIGITRUN_CHARS_PER_NUMBER` characters, so a series cut into many short strings (or into groups of two to four) is added up instead of being invisible. Plain words, tickers and ISO dates are
    not counted (no digit and no case changes, or a hyphen)."""
    t = text.strip()
    if len(t) < 8 or _B64SHORT.fullmatch(t) is None or t.isdigit():
        return 0
    if any(c.isdigit() for c in t) or "+" in t or "/" in t or (not key and sum(1 for a, b in zip(t, t[1:]) if a.isalpha() and b.isalpha() and a.islower() != b.islower()) >= 2):
        return len(t) // DIGITRUN_CHARS_PER_NUMBER
    return 0


def _text_numbers(text: str, key: bool = False) -> int:
    """How many numbers a text carries (round 9: whatever delimits them, a letter, an underscore, nothing; round 10: after Unicode compatibility normalisation, so subscript, superscript, fullwidth and circled digits are
    digits, and a letter or currency code glued to a number does not hide it). A short value counts as one number when it is one whole numeric token or is at least 80 per cent digits (``0b1010``-style strings), and
    otherwise its runs of digits and dots (a run longer than :data:`DIGITRUN_CHARS_PER_NUMBER` characters counts as several numbers); a long text, and every dict KEY, counts its runs after the ISO dates are taken
    out. Words, ascii85, base32 and similar encodings are not recognised (documented limits)."""
    if not text:
        return 0
    text = _NFKC("NFKC", text)
    if not key and len(text) <= SHORT_TEXT:
        t = text.strip()
        if not t or _DATETIME.fullmatch(t):
            return 0
        if _NUMTOKEN.fullmatch(t) or sum(c.isdigit() for c in t) >= 0.8 * len(t):
            return 1
        body = _DATETIME.sub(" ", t)
        return max(sum(max(1, len(r) // DIGITRUN_CHARS_PER_NUMBER) for r in _DIGITRUN.findall(body) if any(c.isdigit() for c in r)), len(_NUMTOKEN.findall(t)))
    body = _DATETIME.sub(" ", text)
    n = sum(max(1, len(r) // DIGITRUN_CHARS_PER_NUMBER) for r in _DIGITRUN.findall(body) if any(c.isdigit() for c in r))
    if key and not _NUMTOKEN.fullmatch(text.strip()):
        return n if n >= 2 else 0                                           # a label such as vol_21 or s0 carries an index, not data; a key with two or more numbers (a pair, a point) is data
    return n


def _is_chunk(text) -> bool:
    return isinstance(text, str) and len(text) >= CHUNK_MIN_CHARS and " " not in text and _B64.fullmatch(text) is not None and _HEX.fullmatch(text) is None


def _chunked_blob(texts) -> bool:
    """Base64 cut into several strings of one container (each too short to be a blob alone), or broken by spaces / newlines inside one text: the pieces are added up."""
    chunks = [t for t in texts if _is_chunk(t)]
    return len(chunks) >= 3 and sum(len(t) for t in chunks) >= BLOB_MIN_CHARS


def _spaced_blob(text: str) -> bool:
    parts = text.split()
    return len(parts) >= 4 and sum(len(x) for x in parts) >= BLOB_MIN_CHARS and all(_is_chunk(x) for x in parts[:-1]) and (len(parts[-1]) >= 1 and _B64.fullmatch(parts[-1]) is not None)


def payload_stats(result) -> dict:
    """The TOTAL size of a payload whatever its container shape (round 8: R8-L1 / R8-D1; round 9: R9-K1, R9-B1, R9-B2, R9-N1): ``numbers`` counts every numeric leaf (int or float, not bool), the numbers a text carries
    (:func:`_text_numbers`) and the numbers in every dict KEY; ``run`` is the largest number of numbers held directly by one container (a series, a dict of points, a text of tokens, a dict whose KEYS are the data);
    ``blob`` is true for bytes, a base64 text (also wrapped over lines, broken by spaces, or cut into several strings of one container) and a long hex text; ``exhausted`` is true when the walk met more than
    :data:`STAT_MAX_NODES` nodes, a nesting deeper than :data:`WALK_MAX_DEPTH`, or a text longer than :data:`STAT_MAX_TEXT`. A caller must treat ``exhausted`` as 'refuse' (fail closed). A heuristic, not a proof:
    words, ascii85, base32, a number spelled in words, one bit per element and a text over :data:`STAT_MAX_TEXT` characters are not recognised (the last is refused as unmeasurable)."""
    stack, nodes, numbers, blob, exhausted, run = [(result, 0)], 0, 0, False, False, 0
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if nodes > STAT_MAX_NODES:
            exhausted = True
            break
        if isinstance(node, bool) or node is None:
            continue
        if isinstance(node, (int, float)):
            numbers += 1
        elif isinstance(node, (bytes, bytearray)):
            blob = True
        elif isinstance(node, str):
            if len(node) > STAT_MAX_TEXT:
                exhausted = True
                break
            if _blob_text(node) or ("\n" in node and _mime_blob(node)) or (len(node) >= BLOB_MIN_CHARS and _spaced_blob(node)):
                blob = True
            else:
                tokens = max(_text_numbers(node), _encoded_units(node))
                numbers += tokens
                run = max(run, tokens)
        elif isinstance(node, (dict, list, tuple, set, frozenset)):
            if depth >= WALK_MAX_DEPTH:
                exhausted = True
                break
            kids = list(node.values()) if isinstance(node, dict) else list(node)
            ktok = sum(max(_text_numbers(k, key=True), _encoded_units(k, key=True)) for k in node if isinstance(k, str)) if isinstance(node, dict) else 0
            numbers += ktok + sum(1 for k in node if isinstance(k, (int, float)) and not isinstance(k, bool)) * (1 if isinstance(node, dict) else 0)
            strs = [v for v in kids if isinstance(v, str)]
            if len(strs) >= 3 and _chunked_blob(strs):
                blob = True
            run = max(run, ktok + sum(1 for v in kids if isinstance(v, (int, float)) and not isinstance(v, bool)) + sum(max(_text_numbers(v), _encoded_units(v)) for v in strs if len(v) <= SHORT_TEXT))
            stack.extend((v, depth + 1) for v in kids)
    return {"numbers": numbers, "run": run, "blob": blob, "exhausted": exhausted, "nodes": nodes}


def display_limit(route: str) -> tuple:
    """The (total, run) limits of a display route: (:data:`DISPLAY_TOTAL_POINTS`, :data:`DISPLAY_MAX_POINTS`), or the documented per-route limits of ``route_classes.DISPLAY_LIMITS``."""
    from . import route_classes
    ent = route_classes.DISPLAY_LIMITS.get(route)
    return (ent[0], ent[1]) if ent else (DISPLAY_TOTAL_POINTS, DISPLAY_MAX_POINTS)


def route_result_guard(route: str, result) -> None:
    """Runtime default-deny (V6-R1, widened in rounds 7 and 8): under an activation record a route that has NO declared class and returns a tabular or dataset-like payload (including a TOTAL of more than
    :data:`DISPLAY_MAX_POINTS` numbers in any shape, a blob, or a payload the walk cannot finish) is refused; a route of class ``display`` may return at most its limit of numbers in total and is refused beyond that or when the
    walk is exhausted (bulk extraction). Other classes are not inspected (their class decides). The check is a heuristic, not a proof."""
    if not _enforcing():
        return
    cls = route_class(route)
    if cls is None:
        st = payload_stats(result)
        if st["exhausted"] or st["blob"] or st["numbers"] > DISPLAY_TOTAL_POINTS or st["run"] > DISPLAY_MAX_POINTS or looks_tabular(result):
            LOG.record(_evaluate(route, (), (), "enforce", False))
            raise LicenceError(f"{route}: refused by the licence gate: the route has no declared gate class and returned a dataset-like payload: unknown is denied")
    elif cls == "display":
        st = payload_stats(result)
        total, run = display_limit(route)
        if st["exhausted"] or st["blob"] or st["numbers"] > total or st["run"] > run:
            LOG.record(_evaluate(route, (), (), "enforce", False))
            raise LicenceError(f"{route}: refused by the licence gate: an internal display route returned more than {total} numbers in total, a series of more than {run}, or a payload the gate cannot size (bulk extraction of provider data)")


def is_uninventoried_export_route(route: str) -> bool:
    """A URL that LOOKS like an export (the scan's verbs, plus pdf and html) and is in no inventory entry (V5-R1). Under an activation record such a route is refused at run time."""
    return bool(_EXPORTISH.match(route)) and not route.startswith(_EXPORTISH_EXEMPT) and route_path_id(route) is None


def check_registered_routes(routes) -> list:
    """The registered URL paths the gate would refuse for being uninventoried export-like routes (the server checks them at start under an activation record, and a test checks the real application)."""
    return sorted(r for r in routes if is_uninventoried_export_route(r))


def enforcing() -> bool:
    """True under an activation record, valid or not (the gate fails closed)."""
    return current_mode()["source"] in ENFORCING_SOURCES


def _enforcing() -> bool:
    return current_mode()["source"] in ENFORCING_SOURCES


_UNRESOLVED = object()


def route_precheck(route: str, datasets=None, root=None, request=None):
    """Under an activation record only: refuse an export route BEFORE its handler runs (no side effect of a refused export). ``datasets`` are the datasets the route's result carries as determined by the SERVER; None means
    'could not be determined' and an export is then refused (unknown is denied). A URL that is not inventoried but looks like an export is refused. Shadow: does nothing. Raises :class:`LicenceError`."""
    if not _enforcing() or route in INTERNAL_ROUTE_URLS:
        return _UNRESOLVED
    pid = route_path_id(route)
    if pid is None:
        if is_uninventoried_export_route(route):
            LOG.record(_evaluate(route, (), (), "enforce", False))
            raise LicenceError(f"{route}: refused by the licence gate: the route is not in the gate inventory and looks like an export: unknown is denied")
        return _UNRESOLVED
    resolved = datasets if datasets is not None else route_datasets(route, request)             # resolved ONCE per request: the value is handed to route_guard (round 6), so a resolver that changes its answer cannot let the handler run and refuse afterwards
    guard(pid, resolved, "enforce", None)
    return resolved


def route_guard(route: str, log: ShadowLog | None = None, root=None, datasets=None, request=None, resolved=_UNRESOLVED) -> GateDecision | None:
    """What the web server calls for an inventoried export, bundle or backup route after the request was accepted. Shadow (the default): the old shadow evaluation, would-refuse decisions go to the audit file, never raises.
    Under an activation record: :func:`guard` with the route's inventory entry; a refusal raises :class:`LicenceError` (the server answers 403), and so does any failure to evaluate."""
    if not _enforcing():
        return shadow_route(route, log)
    if route in INTERNAL_ROUTE_URLS:
        return None
    pid = route_path_id(route)
    if pid is None:
        route_precheck(route)
        return None
    if resolved is not _UNRESOLVED:                                                                     # the datasets the pre-check resolved: not asked again
        return guard(pid, resolved, "enforce", log)
    return guard(pid, datasets if datasets is not None else route_datasets(route, request), "enforce", log)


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


_CANDIDATE_EXTRA = r"open|replace|rename|move|urlretrieve|\.save|yaml|write|sink_|tofile|to_orc|to_gbq|touch|link|FileHandler|shelve|duckdb|copy|subprocess|system|popen|requests|httpx|urllib|sendmail|send_message|upload|put_object|" \
                        r"imaplib|zipapp|ctypes|CDLL|LoadLibrary|asyncio|extract|exec|spawn|print|import \*|methodcaller|getattr|attrgetter|pprint|print_|py_compile|compileall|runpy|cProfile|profile|faulthandler|dump_stats|to_|mkstemp|mkdtemp|Temporary|dump|FileIO|COPY|EXPORT|ATTACH|aiohttp|smtplib|boto|ipc|new_file|new_stream|csv\.|sqlite|memmap|HDFStore|__import__|import_module"
# Widened in gate stage round 2 (V2-G-W1..W7). Calls are resolved through the module's import aliases (``import shutil as sh``, ``from shutil import copyfile``) to a canonical dotted name.
_CANON_WRITERS = {
    "shutil.copy", "shutil.copy2", "shutil.copyfile", "shutil.copyfileobj", "shutil.copytree", "shutil.move", "shutil.make_archive", "shutil.unpack_archive",
    "os.replace", "os.rename", "os.renames", "os.symlink", "os.link", "os.write", "os.mkfifo", "os.truncate", "os.sendfile",
    "json.dump", "pickle.dump", "marshal.dump", "joblib.dump", "toml.dump", "tomli_w.dump", "plistlib.dump", "cloudpickle.dump", "dill.dump",
    "pyarrow.parquet.write_table", "pyarrow.parquet.write_to_dataset", "pyarrow.parquet.write_metadata", "pyarrow.parquet.ParquetWriter", "pyarrow.csv.write_csv", "pyarrow.csv.CSVWriter", "pyarrow.feather.write_feather",
    "pyarrow.ipc.new_file", "pyarrow.ipc.new_stream", "pyarrow.dataset.write_dataset", "pyarrow.orc.write_table", "pandas.HDFStore", "pandas.io.pytables.HDFStore",
    "logging.FileHandler", "logging.handlers.RotatingFileHandler", "logging.handlers.TimedRotatingFileHandler", "logging.handlers.WatchedFileHandler", "socket.socket", "socket.create_connection", "requests.request_upload",
    "shelve.open", "dbm.open", "sqlite3.connect", "tempfile.mkstemp", "tempfile.mkdtemp", "tempfile.NamedTemporaryFile", "tempfile.SpooledTemporaryFile",
    "xml.etree.ElementTree.ElementTree.write", "zipfile.ZipFile", "tarfile.TarFile", "gzip.GzipFile", "bz2.BZ2File", "lzma.LZMAFile",
    "smtplib.SMTP", "smtplib.SMTP_SSL", "ftplib.FTP", "paramiko.SSHClient", "boto3.client", "boto3.resource", "google.cloud.storage.Client", "azure.storage.blob.BlobServiceClient",
    "requests.post", "requests.put", "requests.patch", "httpx.post", "httpx.put", "httpx.patch", "urllib.request.urlopen_data",
    # round 5 (V5-S3): serialisers and image / model / array writers reached through a module-level function
    "scipy.io.savemat", "scipy.sparse.save_npz", "scipy.io.wavfile.write", "cv2.imwrite", "cv2.imwritemulti", "imageio.imwrite", "imageio.imsave", "imageio.mimwrite", "imageio.mimsave", "imageio.v2.imwrite", "imageio.v3.imwrite",
    "skimage.io.imsave", "torch.jit.save", "torch.onnx.export", "torch.save", "onnx.save", "onnx.save_model", "safetensors.torch.save_file", "safetensors.numpy.save_file", "safetensors.save_file", "safetensors.torch.save_model",
    # round 6 (V6-S1)
    "matplotlib.pyplot.imsave", "matplotlib.image.imsave", "pyperclip.copy", "nbformat.write", "nbformat.v4.write", "zarr.save", "zarr.save_array", "zarr.save_group", "zarr.convenience.save",
    "os.pwrite", "os.writev", "os.pwritev", "scipy.io.mmwrite", "shelve.DbfilenameShelf", "dbm.dumb.open", "dbm.gnu.open", "dbm.ndbm.open", "mailbox.mbox", "mailbox.Maildir", "mailbox.MH", "mailbox.Babyl", "mailbox.MMDF", "os.copy_file_range", "pickle.Pickler", "dill.Pickler", "cloudpickle.Pickler", "pyarrow.output_stream", "pyarrow.OSFile_write", "numpy.save", "numpy.savez", "numpy.savez_compressed", "numpy.savetxt",
}
# constructors that write only when opened with a writing mode (a missing mode is the library default: read for h5py / netCDF4 / tables, append for zarr)
_MODE_OPENERS = {"h5py.File": False, "netCDF4.Dataset": False, "tables.open_file": False, "tables.openFile": False, "zarr.open_group": True, "zarr.open": True, "zarr.open_array": True, "pyarrow.OSFile": False, "h5netcdf.File": False}
_WRITER_METHODS = {"storlines", "mmwrite", "write_csv", "write_parquet", "write_ipc", "write_ndjson", "write_json", "write_avro", "write_excel", "write_delta", "write_database", "write_image", "write_html",
                   "sink_parquet", "sink_csv", "sink_ipc", "sink_ndjson", "tofile", "to_orc", "to_gbq", "to_clipboard", "symlink_to", "hardlink_to", "touch", "sendmail", "send_message", "upload_file", "upload_fileobj",
                   "put_object", "upload_blob", "upload_from_filename", "upload_from_file", "upload_from_string", "write_to_dataset", "write_feather", "savefig", "to_parquet", "to_csv",
                   "to_netcdf", "to_zarr", "write_ipc_stream", "extractall", "imsave", "dump_stats", "savemat", "save_npz", "save_model", "to_hdf", "to_pickle", "to_feather", "to_excel", "to_json"}
_SHELL_WRITERS = {"curl", "wget", "cp", "mv", "rsync", "scp", "sftp", "tee", "dd", "tar", "zip", "unzip", "ftp", "aws", "gsutil", "gcloud", "az", "install", "ln", "rclone", "s3cmd", "lftp", "nc", "ncat", "netcat", "7z", "7za", "7zr", "gzip", "bzip2", "xz", "zstd", "pg_dump", "pg_dumpall", "mysqldump", "restic", "borg", "mc"}
_SUBPROC_LEAVES = ("run", "call", "check_call", "check_output", "Popen", "system", "popen", "getoutput", "getstatusoutput", "spawnl", "execv", "execl", "execle", "execlp", "execlpe", "execve", "execvp", "execvpe", "spawnv", "spawnve", "spawnvp", "spawnle", "spawnlp", "posix_spawn", "posix_spawnp", "create_subprocess_exec", "create_subprocess_shell")
_SUBPROC = {"subprocess.run", "subprocess.call", "subprocess.check_call", "subprocess.check_output", "subprocess.Popen", "subprocess.getoutput", "subprocess.getstatusoutput", "os.system", "os.popen", "os.spawnl", "os.execv", "os.execl", "os.execle", "os.execlp", "os.execlpe", "os.execve", "os.execvp", "os.execvpe", "os.spawnv", "os.spawnve", "os.spawnvp",
          "os.spawnle", "os.spawnlp", "os.posix_spawn", "os.posix_spawnp", "asyncio.create_subprocess_exec", "asyncio.create_subprocess_shell"}
_CANDIDATE = None                        # set below, once the writer tables are complete
_REDIRECT = re.compile(r"(?:^|[^<>=|&\-0-9a-zA-Z_])[0-9]?>>?[ \t]*(?:(?!&|/dev/null\b)[^\s>&|]|$)")             # a target that is a literal, or a target that follows the constant (f-string or concatenation)
_ACQUIRE_CALLS = ("download_all", "download_one", "download_universe", "ensure_fomc_corpus", "ensure_macro_raw", "ensure_alt_raw", "ensure_crypto_raw", "download_cftc")          # the project's own downloaders: a caller writes provider data through them (V4-Q5)
_UPLOAD_METHODS = ("POST", "PUT", "PATCH", "DELETE")
_SQL_WRITE = re.compile(r"(?is)\bCOPY\b.+\bTO\b|\bEXPORT\s+DATABASE\b|\bATTACH\b|\bINTO\s+OUTFILE\b")
RESIDUAL_BLIND_SPOTS = (
    "a writer reached through a helper in another module (the helper's module is found; its callers are not)",
    "an alias made by assignment (o = open; o(p, 'w')) or getattr / eval / exec with a built string",
    "a command assembled at run time from variables (subprocess.run(cmd)) or a script file run by name",
    "writers in files that are not Python (JavaScript, shell, Makefile, SQL scripts, notebooks) other than the client download idioms",
    "a third-party client that writes inside a method with an unlisted name (store.save(), db.insert(), client.put())",
    "Path.rename / Path.replace on a receiver that is not recognisably a Path (a name assigned elsewhere, an attribute, a function result) and csv.writer onto an unseen file object",
    "a mode taken from a variable is flagged as a possible write (read-only uses are false positives)",
    "a dynamic import whose module name is not a literal (__import__(name), importlib.import_module(variable)); literal names ARE resolved",
    "a shell redirect or pipe that is assembled from variables, or lives in a script file or an environment variable that is run by name (a literal redirect in os.system / subprocess strings IS detected)",
    "numpy.memmap or open_memmap with a mode held in a variable is flagged as possibly writing; a memmap whose mode is the default 'r+' on a function parameter is not seen",
    "logging.config.dictConfig with a handler built from a variable, and any file handler configured in a YAML or INI file read at run time (basicConfig(filename=...) and a literal FileHandler ARE detected)",
    "raw network sends through a helper object (socket.sendall, FTP.storbinary and http.client request(POST) are detected by method name; a custom client with another method name is not), and CI publishing other than upload-artifact, upload-pages-artifact, release and registry publish actions (reusable workflows, shell steps that curl a file out)",
    "git add / commit through a library (GitPython, dulwich) rather than a subprocess string",
    "files outside src/, scripts/, experiments/, benchmarks/, examples/ and the top level (tests/ is deliberately not scanned)",
    "round 8: the writer scan is a TRIPWIRE, not a proof, and enforcement of WRITER paths is DETECTION-ONLY: nothing stops a script at run time. The probe of 149 fresh idioms detected 108 before round 8 and the 12 named misses were added, but 22 documented residuals (assignment aliases, computed getattr / importlib, a csv writer onto an unseen file object, third-party client calls with an unlisted method) and 7 stream or fd writes opened elsewhere remain invisible",
    "round 7: a writer passed by reference is detected only by a known writer attribute name (to_csv, save, savez, ...); a reference through a string built at run time (getattr(df, name)), or a third-party client method with an unlisted name, is not. The 24 third-party client calls of the round-7 probe (pymongo, redis, kafka, azure, catboost, bokeh, networkx writers, pyarrow orc / dataset writers, ...) are covered by the generic third-party-client residual above, not by a rule",
)


def _build_candidate() -> "re.Pattern":
    """The cheap text pre-filter is BUILT from the writer tables, so an entry of ``_CANON_WRITERS`` can never be unreachable because its text is missing from a hand-kept list (V4-S1)."""
    leaves = {c.rpartition(".")[2] for c in _CANON_WRITERS} | set(_WRITER_METHODS) | set(_SUBPROC_LEAVES) | set(_ACQUIRE_CALLS) | {"fileinput", "urlopen", "post", "put", "patch", "File", "Dataset", "open_file", "open_group", "OSFile", "output_stream", "Pickler", "write", "nbformat", "getoutput", "getstatusoutput", "basicConfig", "dictConfig", "FileHandler", "socket", "request", "sendall"}
    return re.compile(_CANDIDATE_EXTRA + "|" + "|".join(sorted(re.escape(x) for x in leaves if x)))


_NUMERIC_WRITE_BITS = 0o1 | 0o2 | 0o100 | 0o200 | 0o1000 | 0o2000        # O_WRONLY, O_RDWR, O_CREAT, O_EXCL, O_TRUNC, O_APPEND (Linux values; the same on the other POSIX systems for the access bits)


def _numeric_write_flags(args) -> bool:
    """An ``os.open`` flags argument built from integer literals (and ``|``) that has a writing bit set; a flags argument that is a variable is flagged as possibly writing."""
    if not args:
        return False

    def value(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, int) and not isinstance(n.value, bool):
            return n.value
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr):
            a, b = value(n.left), value(n.right)
            return None if a is None or b is None else a | b
        return None
    v = value(args[0])
    if v is not None:
        return bool(v & _NUMERIC_WRITE_BITS)
    return isinstance(args[0], ast.Name)


def _dynamic_module(node: ast.AST) -> str:
    """``__import__('os')`` and ``importlib.import_module('shutil')`` with a LITERAL module name resolve to that module (V3-G-W1)."""
    if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        f = _dotted(node.func)
        if f in ("__import__", "importlib.import_module", "import_module"):
            return node.args[0].value
    return ""


_CANDIDATE = _build_candidate()


def _canonical(node: ast.AST, aliases: dict) -> str:
    if isinstance(node, ast.Attribute):
        mod = _dynamic_module(node.value)
        if mod:
            return mod + "." + node.attr
    name = _dotted(node)
    if not name:
        return ""
    head, _, rest = name.partition(".")
    base = aliases.get(head, head)
    return base + ("." + rest if rest else "")


def _strings(node: ast.AST):
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            yield n.value


def _pathlike(node: ast.AST, aliases: dict, path_names: set) -> bool:
    if isinstance(node, ast.Call):
        c = _canonical(node.func, aliases)
        return c.endswith("Path") or c.endswith("PurePath") or c in ("pathlib.Path.home", "pathlib.Path.cwd") or (isinstance(node.func, ast.Attribute) and node.func.attr in ("with_suffix", "with_name", "resolve", "joinpath"))
    if isinstance(node, ast.Name):
        return node.id in path_names
    if isinstance(node, ast.Attribute):
        return node.attr in ("parent", "parents") or _pathlike(node.value, aliases, path_names)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        return _pathlike(node.left, aliases, path_names) or _pathlike(node.right, aliases, path_names)
    return False


def command_writes(parts, redirect_texts=()) -> bool:
    """True when a command (its constant argument strings) runs an upload, archive, copy or in-place-edit tool (shared by the static scan and the runtime audit guard, so the two cannot drift): any tool of
    ``_SHELL_WRITERS``, ``git push`` / ``add`` / ``commit`` and friends, ``gh release|gist`` upload / create, ``dvc push``, ``sed -i``, or a literal shell redirect."""
    toks = {t for v in parts for t in re.split(r"[\s;|&]+", v) if t}
    toks |= {t.rsplit("/", 1)[-1] for t in list(toks)}
    if toks & _SHELL_WRITERS or ("git" in toks and ("push" in toks or toks & {"add", "commit", "rm", "mv", "tag", "stash"})):
        return True
    if ("gh" in toks and toks & {"upload", "create", "edit"} and toks & {"release", "gist", "repo"}) or ("dvc" in toks and "push" in toks) or ("sed" in toks and any(t.startswith("-i") or (t.startswith("-") and not t.startswith("--") and "i" in t[1:] and t[1:].replace("i", "").replace("n", "").replace("E", "") == "") for t in toks)):
        return True
    return any(_REDIRECT.search(v) for v in list(redirect_texts) + list(parts))


@lru_cache(maxsize=4096)
def ast_writes(text: str) -> bool:
    """True when the module CALLS something that writes. Resolves import aliases. Covers: ``open``-like calls with a writing mode (a mode that is not a string literal counts as possibly writing), ``os.open`` with a writing
    flag, shutil / os movers and copiers (also ``from shutil import copyfile``), Path methods (rename, replace, touch, symlink_to), numpy / pickle / json / joblib / yaml dumpers, polars / pyarrow / duckdb file writers (including
    COPY / EXPORT / ATTACH statements and ``duckdb.connect(<file>)``), logging file handlers, shelve, tempfile files, subprocess / os.system calls naming curl, wget, cp, mv, rsync, scp, tar, ``git push``, network
    uploads (requests / httpx post, put, patch; smtplib; cloud clients), ``tofile`` and ``write_image``. A module that does not parse is not decided here (the textual scan still sees it). The residual blind spots are listed
    in :data:`RESIDUAL_BLIND_SPOTS`."""
    if not _CANDIDATE.search(text):
        return False
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError):
        return False
    aliases: dict = {"pa": "pyarrow", "pq": "pyarrow.parquet", "pc": "pyarrow.csv", "pl": "polars", "sh": "shutil"}                   # the conventional aliases, used when the import is not in this module
    path_names: set = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                aliases[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
                if a.asname is None and "." in a.name:
                    aliases.setdefault(a.name.split(".")[0], a.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            for a in node.names:
                if a.name == "*":                                                                                    # round 8: ``from shutil import *`` brings every writer of the module in under its bare name
                    for c in _CANON_WRITERS | _ALWAYS_WRITE | _SUBPROC:
                        head, _, leaf = c.rpartition(".")
                        if head == node.module:
                            aliases.setdefault(leaf, c)
                else:
                    aliases[a.asname or a.name] = f"{node.module}.{a.name}"
    numpy_names = {k for k, v in aliases.items() if v == "numpy"} | {"numpy", "np"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and _pathlike(node.value, aliases, path_names):
            path_names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _dotted(node.func)
        canon = _canonical(node.func, aliases)
        attr = node.func.attr if isinstance(node.func, ast.Attribute) else name
        if name in _OPEN_FUNCS or canon in _OPEN_FUNCS or attr == "open" or canon in ("io.FileIO", "os.fdopen"):
            modes = list(node.args[1:2]) + [k.value for k in node.keywords if k.arg == "mode"]
            if attr == "open" and name not in _OPEN_FUNCS and canon not in _OPEN_FUNCS:                     # Path(p).open('w') takes the mode first
                modes += list(node.args[:1])
            for m in modes:
                lits = list(_mode_literals(m))
                if any(_writes_mode(v) for v in lits):
                    return True
                if not lits and not isinstance(m, ast.Constant):
                    if canon in _OPEN_FUNCS or name in _OPEN_FUNCS or canon == "io.FileIO":                      # a mode that is a variable, an f-string or a call: possibly writing
                        return True
        if canon == "os.open" and _numeric_write_flags(node.args[1:2]):          # V6-S1: os.open(p, 65): the flags are an integer, not the O_* names
            return True
        if canon == "os.open" and any(isinstance(n, ast.Attribute) and n.attr in _WRITE_FLAGS or isinstance(n, ast.Name) and n.id in _WRITE_FLAGS for a in node.args[1:2] for n in ast.walk(a)):
            return True
        if name in _MOVERS or canon in _MOVERS or name.endswith(".urlretrieve") or canon in _CANON_WRITERS or canon.endswith(".urlretrieve"):
            return True
        if (canon in _YAML or name in _YAML) and (len(node.args) >= 2 or any(k.arg == "stream" for k in node.keywords)):
            return True
        if isinstance(node.func, ast.Attribute):
            owner = _canonical(node.func.value, aliases)
            if node.func.attr in ("save", "savez", "savez_compressed", "savetxt") and (owner in numpy_names or _dotted(node.func.value) in numpy_names):
                return True
            if node.func.attr == "save" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and node.args[0].value.lower().endswith(_OFFICE):
                return True
            if node.func.attr in _WRITER_METHODS:
                return True
            if node.func.attr in ("rename", "replace") and len(node.args) == 1 and not node.keywords and _pathlike(node.func.value, aliases, path_names):                  # Series.rename(x) is NOT flagged (residual blind spot)
                return True
            if node.func.attr in ("execute", "sql", "executescript") and any(_SQL_WRITE.search(v) for a in node.args for v in _strings(a)):
                return True
        if canon in ("numpy.memmap", "numpy.lib.format.open_memmap", "numpy.lib.stride_tricks.memmap") or name in ("np.memmap",) or canon.endswith(".open_memmap"):
            mode = next((k.value for k in node.keywords if k.arg == "mode"), None)
            if mode is None and not canon.endswith("open_memmap") and len(node.args) > 2:
                mode = node.args[2]
            if not (isinstance(mode, ast.Constant) and mode.value == "r"):                       # numpy's default mode is 'r+' (writes), open_memmap's is 'r+'; only an explicit 'r' is a read
                return True
        if canon == "duckdb.connect":
            target = node.args[0] if node.args else next((k.value for k in node.keywords if k.arg == "database"), None)
            if target is not None and not (isinstance(target, ast.Constant) and target.value in (":memory:", "")):
                return True
        if canon in _SUBPROC:
            _pargs = node.args[:2] if "spawn" in canon.rpartition(".")[2] else node.args[:1]                                      # os.spawn*(mode, file, ...): the program is the second argument
            direct = [v for a in _pargs for v in ([a.value] if isinstance(a, ast.Constant) and isinstance(a.value, str) else [e.value for e in getattr(a, "elts", []) if isinstance(e, ast.Constant) and isinstance(e.value, str)])]
            if not direct:                                                   # an f-string or a concatenation: its constant parts
                direct = [v for a in _pargs if isinstance(a, (ast.JoinedStr, ast.BinOp)) for v in _strings(a)]
            if command_writes(direct, [v for a in _pargs for v in _strings(a)]):
                return True
        if attr in _ACQUIRE_CALLS or name in _ACQUIRE_CALLS:
            return True
        if canon in ("logging.basicConfig",) and any(k.arg in ("filename",) for k in node.keywords):                  # V4-S2
            return True
        if canon in ("logging.config.dictConfig", "logging.config.fileConfig") and (canon.endswith("fileConfig") or any("FileHandler" in v or "filename" in v for a in node.args for v in _strings(a))):
            return True
        if canon == "requests.request" and node.args and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).upper() in _UPLOAD_METHODS:                  # V4-S5
            return True
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("request", "putrequest") and node.args and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).upper() in _UPLOAD_METHODS:
            return True                                                                                                  # http.client connection.request('POST', ...)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("sendall", "storbinary", "storlines", "sendto") and canon.split(".")[0] not in ("self",):
            return True
        if canon in ("urllib.request.urlopen", "urllib.request.Request") and (any(k.arg == "data" for k in node.keywords) or len(node.args) >= 2):        # a body given by keyword or positionally is a POST
            return True
        if canon in _MODE_OPENERS or canon.rpartition(".")[2] in ("OSFile",) and canon.startswith("pyarrow"):
            mode = next((k.value for k in node.keywords if k.arg == "mode"), node.args[1] if len(node.args) > 1 else None)
            lits = list(_mode_literals(mode)) if mode is not None else []
            if (mode is None and _MODE_OPENERS.get(canon, False)) or any(_writes_mode(v) for v in lits) or (mode is not None and not lits):
                return True
        if isinstance(node.func, ast.Attribute) and node.func.attr == "dump" and node.args and not _canonical(node.func.value, aliases).split(".")[0] in ("yaml", "ruamel", "json", "toml", "tomli_w", "plistlib", "pprint"):
            return True                                                                                                    # ndarray.dump(path), Pickler(fh).dump(obj); yaml / json dumps to a string are not writes
        if canon == "fileinput.input" and any(k.arg == "inplace" and not (isinstance(k.value, ast.Constant) and k.value.value is False) for k in node.keywords):
            return True                                                                                                    # fileinput.input(inplace=True) rewrites the file
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("post", "put", "patch") and any(k.arg in ("data", "json", "content", "files", "body") for k in node.keywords):
            return True                                                                                                    # a Session / Client / ClientSession upload (the receiver type is not tracked)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "write" and isinstance(node.func.value, ast.Call) and _canonical(node.func.value.func, aliases).endswith("ElementTree"):
            return True                                                                                                    # ElementTree(root).write(path)
    return _round7_writes(tree, aliases)


# Round 7 (R7-S1): standard-library, numpy and pandas writers that no earlier rule covered, and a writer passed BY REFERENCE (map(df.to_csv, ...), functools.partial(df.to_csv, p), operator.methodcaller('to_csv', p),
# df.pipe(pd.DataFrame.to_csv, p), getattr(df, 'to_csv')). A reference to a known writer attribute used as a value is a writer: the target cannot be resolved statically, so the reference alone is flagged.
_REF_WRITER_ATTRS = {"to_csv", "to_parquet", "to_json", "to_excel", "to_pickle", "to_feather", "to_hdf", "to_sql", "to_html", "to_markdown", "to_latex", "to_stata", "to_xml", "to_orc", "to_clipboard", "to_netcdf", "to_zarr",
                     "save", "savez", "savez_compressed", "savetxt", "dump_stats", "write_text", "write_bytes", "savefig", "tofile", "write_html", "write_image", "write_csv", "write_parquet", "to_gbq"}
_STREAM_CALLS = {"pprint.pprint": "stream", "pprint.pp": "stream", "traceback.print_exc": "file", "traceback.print_exception": "file", "traceback.print_tb": "file", "traceback.print_stack": "file",
                 "traceback.print_last": "file", "traceback.print_list": "file", "faulthandler.enable": "file", "faulthandler.dump_traceback": "file"}
_ALWAYS_WRITE = {"py_compile.compile", "compileall.compile_dir", "compileall.compile_file", "compileall.compile_path", "runpy.run_path", "runpy.run_module", "numpy.lib.format.write_array", "numpy.lib.format.write_array_header_1_0",
                 "numpy.lib.format.write_array_header_2_0", "numpy.lib.npyio.savez", "distutils.dir_util.copy_tree", "distutils.file_util.copy_file", "distutils.dir_util.mkpath", "distutils.archive_util.make_archive",
                 "setuptools.archive_util.unpack_archive", "zipapp.create_archive", "ctypes.CDLL", "ctypes.PyDLL", "ctypes.WinDLL", "ctypes.cdll.LoadLibrary", "ctypes.pydll.LoadLibrary", "ctypes.util.find_library_write", "pickletools.dis", "cProfile.Profile.dump_stats", "profile.Profile.dump_stats", "pstats.Stats.dump_stats", "trace.Trace.results"}


def _round7_writes(tree: ast.AST, aliases: dict) -> bool:
    called = {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in _REF_WRITER_ATTRS and id(node) not in called:
            return True                                                                                                    # a writer attribute used as a value (passed to map / partial / pipe / a table of callables)
        if isinstance(node, ast.Call):
            canon = _canonical(node.func, aliases)
            if canon == "print" or (isinstance(node.func, ast.Name) and node.func.id == "print"):
                for k in node.keywords:                                                                                # round 8: print(..., file=fh) writes to a stream; only sys.stdout / sys.stderr / None are not a file
                    if k.arg == "file" and not (isinstance(k.value, ast.Constant) and k.value.value is None) and _dotted(k.value) not in ("sys.stdout", "sys.stderr", "sys.__stdout__", "sys.__stderr__"):
                        return True
            if isinstance(node.func, ast.Attribute) and node.func.attr == "extract" and any(v.split(".")[0] in ("tarfile", "zipfile", "py7zr", "rarfile") for v in aliases.values()):
                return True                                                                                            # tarfile / zipfile ``extract`` writes the member to disk
            if isinstance(node.func, ast.Attribute) and node.func.attr == "append" and any(v.split(".")[0] == "imaplib" for v in aliases.values()):
                return True                                                                                            # imaplib ``append`` uploads a message to a mail server
            if isinstance(node.func, ast.Attribute) and node.func.attr == "open" and any(k.arg == "data" for k in node.keywords) and any(v.split(".")[0] == "urllib" for v in aliases.values()):
                return True                                                                                            # urllib opener.open(url, data=...) is a POST
            if canon in _ALWAYS_WRITE or canon.endswith((".dump_stats", ".copy_tree")):
                return True
            kw = _STREAM_CALLS.get(canon)
            if kw and (any(k.arg == kw for k in node.keywords) or (canon.startswith("pprint") and len(node.args) >= 2)):
                return True
            if canon in ("cProfile.run", "cProfile.runctx", "profile.run", "profile.runctx") and (len(node.args) >= (3 if canon.endswith("ctx") else 2) or any(k.arg == "filename" for k in node.keywords)):
                return True
            fn = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ""
            if fn in ("methodcaller", "getattr", "attrgetter", "call") and node.args and isinstance(node.args[0 if fn == "methodcaller" or fn == "attrgetter" else min(1, len(node.args) - 1)], ast.Constant):
                arg = node.args[0 if fn in ("methodcaller", "attrgetter") else min(1, len(node.args) - 1)].value
                if isinstance(arg, str) and arg in _REF_WRITER_ATTRS:
                    return True                                                                                                # methodcaller('to_csv', p) / getattr(df, 'to_csv')
    return False



class _WriterScan:
    """``search(text)`` is truthy when the module text has a writer by the textual pattern OR by the AST pass (one place that decides what a writer is)."""

    @staticmethod
    def search(text: str):
        return _WRITER_RE.search(text) or ast_writes(text) or (_WORKFLOW_PUBLISH.search(text) if "upload" in text or "publish" in text or "release" in text or "deploy" in text else None) or None


_WRITER = _WriterScan()


SCAN_ROOTS = (("src", "**/*.py"), ("scripts", "**/*.py"), ("experiments", "**/*.py"), ("benchmarks", "**/*.py"), ("examples", "**/*.py"), ("", "*.py"))     # V2-G-S1: every Python tree that can write (tests/ is not one)


_WORKFLOW_PUBLISH = re.compile(r"upload-artifact|upload-pages-artifact|gh-release|action-gh-release|docker/build-push|twine upload|pypi-publish|deploy-pages")


def scan(root: str | Path | None = None) -> set:
    """Every writer or export locator found by static search. Textual: it finds where something CAN be written, not what is written."""
    root = Path(root) if root else ROOT
    out = set()
    for sub, pattern in SCAN_ROOTS:
        for p in sorted((root / sub).glob(pattern) if sub else root.glob(pattern)):
            rel = p.relative_to(root).as_posix()
            if rel in (SELF, "src/dataplatform/audit_guard.py") or "__pycache__" in rel:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            if _WRITER.search(text):
                out.add("file:" + rel)
    wf = root / ".github" / "workflows"
    if wf.is_dir():
        for p in sorted(wf.glob("*.y*ml")):
            if _WORKFLOW_PUBLISH.search(p.read_text(encoding="utf-8", errors="ignore")):
                out.add("file:" + p.relative_to(root).as_posix())                                                    # a CI workflow that publishes files (V4-S8)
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


RUNTIME_STATE_NAMES = frozenset(("LOG", "COUNTS", "_STATE", "_LOCAL", "_ACT_LOCAL", "_ACTIVATION_CACHE", "_LAST_GOOD", "_BY_ID", "PATHS", "_UNRESOLVED", "_SCAN_CACHE", "_SCAN_STATE", "_WARM", "_CACHE", "RUNTIME_STATE_NAMES"))      # excluded from the mapping digest: they change while the process runs
_SCAN_STATE = {"result": None, "at": 0.0, "running": False, "fn": None}


def warm_scan() -> None:
<<<<<<< HEAD
    """Run the repository scan once so that its parsed results are cached (the first scan of a process parses about a thousand files: 16 s cold, 1 s warm). Started in a daemon thread by the server."""
    import logging

=======
    """Run the repository scan once so that its parsed results are cached (the first scan of a process parses about a thousand files: 16 s cold on an idle machine, 30 s under load). Started in a daemon thread by the
    server; the gate report answers ``scan pending`` while it runs instead of making a request wait for it (round 10)."""
    import time
    _SCAN_STATE["running"] = True
>>>>>>> worktree-agent-a0bfdf8ae1933a0e8
    try:
        found = scan()
        _SCAN_STATE.update(result=found, at=time.monotonic(), fn=scan)
    except Exception:                                                        # a warm-up must never stop the server
<<<<<<< HEAD
        logging.getLogger(__name__).warning("gate warm-up scan failed; the first request will scan on demand", exc_info=True)
=======
        pass
    finally:
        _SCAN_STATE["running"] = False


def _scan_for_report(root):
    """(found, state): ``fresh`` (scanned now), ``cached`` (the warm-up's result, at most five minutes old and of the same scan function) or ``pending`` (the warm-up is still running: no figures, an honest state)."""
    import time
    if root is not None:
        return scan(root), "fresh"
    st = _SCAN_STATE
    if st["result"] is not None and st["fn"] is scan and time.monotonic() - st["at"] < 300:
        return st["result"], "cached"
    if st["running"]:
        return None, "pending"
    found = scan()
    st.update(result=found, at=time.monotonic(), fn=scan)
    return found, "fresh"
>>>>>>> worktree-agent-a0bfdf8ae1933a0e8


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
    found, scan_state = _scan_for_report(root)                              # round 9: one scan serves the three figures; round 10: a cached or pending scan never blocks the request
    un, st = (sorted(found - inventory_locators()), sorted(inventory_locators() - found)) if found is not None else (None, None)
    log_entries = (log if log is not None else LOG).entries()
    return {
        "mode": mode,
        "operations": list(registry.OPERATIONS),
        "paths": decisions,
        "rows": rows,
        "log": log_entries,
        "scan": {"state": scan_state, "unrouted": un, "stale": st, "n_found": len(found) if found is not None else None, "classification": CLASSIFICATION},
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
