"""The dashboard's application logic, independent of HTTP so it can be tested directly.

Everything a browser can do is a method here: list what can be run, check tickers, run a backtest as a background job, vet a formula, read a guide.
Strategies are never taken as code from the browser: formulas are parsed by ``src.strategies.expression`` and Python strategies are files you put in ``user_strategies/``.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import inspect
import json
import os
import math
import re
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..framework import ALLOCATORS, DETECTORS, MODELS, Pipeline, PipelineSpec, benchmark_label, load_library
from ..framework.requirements import factory_min_assets, minimum_assets, universe_problem
from ..framework.tearsheet import red_flags
from ..references import references
from ..strategies import expression
from ..strategies.user import TEMPLATE, load_user_strategies
from .payload import clean, result_payload
from ..equity.factors import names as factor_names
from ..equity.portfolio import PRESETS as book_presets
from ..strategies.factor_models import KINDS as learner_kinds
from ..strategies.factor_timing import CALENDAR_STATES, MACRO_STATES
from ..ml import live, resources
from ..ml.deep import context as train_context
from ..ml.deep.context import TrainingHalted
from ..ml.live import Telemetry
from ..store.appdb import AppDb, TrainingLog
from ..utils import cancellation
from .jobs import ACTIVE, BEAT, JobLog

RETRYABLE = ("error", "cancelled", "interrupted")
RETRY_KINDS = ("backtest", "regime")                                   # runs whose request is all there is to them: no files, no keys, nothing that changed under them
_REQUEST_HINT = contextvars.ContextVar("request_hint", default=None)       #  the request being handled, so that the job it starts knows its run id and whether it resumes
REQUEST_LIMIT = 20_000                                               # a request larger than this is not kept with the job
from .universe import CLASSES, MAX_TICKERS, TickerStore, UniverseBuilder, UniverseError, massive_source, normalise

COMBINATIONS = {
    "equal": "Average the models' forecasts",
    "confidence": "Weight each model by how confident its forecast is",
    "precision": "Weight each model by the inverse of its forecast variance",
    "ic_weighted": "Weight by each model's recent information coefficient (needs more than one model and a long history)",
    "decay_weighted": "Weight by information coefficient at the holding period, using each model's fitted alpha decay",
    "optimal_ic": "Weight to maximise the information ratio of the combination: the inverse covariance of the models' information coefficients times their means (needs more than one model and a long history)",
    "orthogonal_ic": "The same after making the models' forecasts independent of each other, each keeping only what the earlier ones did not say (needs more than one model and a long history)",
    "cost_aware": "Weight by each model's trailing net Sharpe ratio",
    "regime_conditional": "Weight by how each model has done in the current regime (needs a regime detector)",
}
CHOICES = {"mode": ["cross_sectional", "time_series"], "features": ["price", "price_macro"], "updater": ["ridge", "nlms", "kalman"],
           ("constrained_long_short", "book"): list(book_presets), ("multi_period", "book"): list(book_presets), ("ml_factor_model", "kind"): list(learner_kinds),
           ("calendar_factor_timing", "state"): list(CALENDAR_STATES), ("macro_factor_timing", "state"): list(MACRO_STATES), ("earnings_season_premium", "source"): ["auto", "file", "volume"], ("fundamental_dcf", "factor"): ["dcf_upside", "mdcf_upside", "mdcf_prob"],
           ("fundamental_value", "factor"): ["composite"] + factor_names("value"), ("fundamental_quality", "factor"): ["composite"] + factor_names("quality"),
           ("fundamental_momentum", "factor"): ["composite"] + factor_names("momentum") + factor_names("estimates"),
           ("fundamental_alpha", "weights"): ["optimal", "equal"], ("fundamental_alpha", "orthogonalize"): ["gram_schmidt", "symmetric", "none"],
           ("fundamental_alpha", "context"): ["", "value", "growth", "earnings_variability", "size"],
           ("deep_window", "kind"): ["nbeats", "nhits", "patchtst", "tsmixer", "timemixer", "fnn", "cnn", "lstm", "gru", "transformer"],
           ("graph_centrality", "graph"): ["tmfg", "mst"], ("graph_centrality", "centrality"): ["clique", "eigenvector", "strength", "degree"], ("graph_centrality", "tilt"): ["peripheral", "central"],
           ("hierarchical_sensitivity_parity", "sensitivity"): ["risk", "factor"], ("bayesian", "kind"): ["mvo_sample", "bayes_stein", "bayes_predictive"],
           ("dynamic_cov", "model"): ["dcc", "ogarch", "static"], ("static", "book"): ["equal_weight", "inverse_vol", "risk_parity", "mean_cvar", "hrp", "herc", "mvo"],
           ("policy_portfolio", "preset"): ["60_40", "permanent", "all_weather", "bogleheads"], ("policy_portfolio", "calendar"): ["monthly", "quarterly", "semiannual", "annual", "never"]}
ALLOCATOR_TEXT = {"sleeves": "Independent sleeves: every asset is its own small strategy with an equal slice of capital times its signal, cash when flat (needs exactly one strategy; best for pullback, trend-filter and calendar rules)",
                  "score_stack": "Trade the signal as written: rank and scale the raw score, with no calibration against history (needs exactly one strategy; best for your own formulas)",
                  "forecast_stack": "Calibrated forecast: learn from matured history how much a unit of the score has paid, then size positions (a signal that has not paid gets no position)"}
SLOW = {"multi_period": "plans the next few months as a quadratic programme every month: several seconds on 15 assets, longer on 60", "constrained_long_short": "solves a quadratic programme every month: about ten seconds on 15 assets, a minute on 60", "mv_cvar": "solves a CVaR-constrained programme every month from 400 scenarios: about a minute",
        "qubo_select": "anneals a QUBO every month from 16 random starts: a minute or two", "ml_factor_model": "refits a learner every month (every third for trees and the network): seconds, longer for forests",
        "fundamental_dcf": "values every company every month, with a Monte Carlo of 400 paths for the multipath version: a few seconds", "fundamental_alpha": "builds the factors and the walk-forward weights: several seconds",
        "tca_mvo": "solves a cost-aware optimisation every month: a few seconds", "deep_window": "trains a neural network every year of history: about 10-20 seconds", "chronos": "downloads and runs a foundation model: about a minute on CPU",
        "timesfm": "runs a 200M-parameter model on CPU: many minutes on a long history", "es_policy": "trains a policy: about 10 seconds", "q_learning_exposure": "refits a small Q-function every month: several seconds"}
DOC_ROOT_FILES = {"dashboard": "dashboard.md", "how_to_add_a_strategy": "how_to_add_a_strategy.md", "start_here": "START_HERE.md", "glossary": "glossary.md", "tour_of_a_backtest_day": "tour_of_a_backtest_day.md",
                  "roadmap_coverage": "roadmap_coverage.md", "algorithmic_trading": "algorithmic_trading.md", "quant_books_coverage": "quant_books_coverage.md", "platform_integration": "platform_integration.md", "feature_audit": "feature_audit.md",
                  "free_data": "free_data.md", "tuning": "tuning.md", "forecasting": "forecasting.md", "fundamentals": "fundamentals.md", "scenarios": "scenarios.md", "signals": "signals.md", "alphalab": "alphalab.md", "roadmap_audit": "roadmap_audit.md"}
SAFE_SLUG = re.compile(r"^[a-z0-9][a-z0-9_-]{0,80}\Z")

# What the page needs from this server. 1 was the first catalogue; 2 added data sources (``sources``), the ticker-count check (``/api/requirements``), earnings and trades; 3 added the Execution and
# Cash flows tabs (``/api/exec``, ``/api/cash``); 4 added the Options, Futures, Crypto and Machine learning workspaces (``asset_api``, ``ml_api``); 5 added the Free data downloads of the Options, Futures and
# Crypto tabs (``data_api``) and the ``downloaded`` source kind those tabs now read; 6 added a keyed provider's data to the Futures, Crypto and Options cards; 7 added the Yahoo futures search and the Clear buttons
# of the background runs (``/api/jobs/clear``); 8 added the Tune tab (``tune_api``); 9 added the Forecast tab (``forecast_api``); 10 added the option-model modes of the Options tab (``models_api``); 11 added the Fundamentals tab (``fundamentals_api``); 12 added the signals board, the strategy settings and the curve views of the Futures tab and the new strategies and
# views of the Crypto tab; 13 added the implied-distribution and open-interest views, the structure comparison and the backtest sweep of the Options tab and the new scores of the Fundamentals tab; 14 added the Enter reports mode of the Fundamentals tab (financial reports typed or pasted in by the person, stored in the database); 15 added the Rates tab (Nelson-Siegel and Svensson yield curves, the dynamic factors of a history of curves) and the normal (Bachelier) volatility of the Options tab's smile; 16 added the Scenarios tab (resampling, statistical and learned scenario generators, with a quality table); 17 added the Signals tab (follows, one run across markets, changes, a record of every signal issued, a daily schedule and alerts). 18 added the research workspace (sessions with a shared context, saved results, the Market Regime Lab and the Research Comparison: ``research_api``); 19 added the Financial ML Lab; 20 added the training history, the storage and machine pages; 21 added the Alpha, Risk and Portfolio Lab (``lab_api``). The page compares it with its own number and says so
# when the server behind it is older (the files were updated while the app was running, so it still runs the old code): the whole page needs 2, and the newer tabs ask for 3 or more on their own, so an
# older app still runs the Backtest tab.
API_VERSION = 21
CODE_ROOT = Path(__file__).resolve().parents[1]


def code_signature(root: Path = CODE_ROOT) -> tuple[int, float]:
    """``(number of Python files, newest modification time)`` under ``root``. Compared with the value taken when this process started, a difference means the code changed on disk after the
    app loaded it, so the app is running something older than what the files now say (comparing the files with each other, not with the clock, so a skewed clock cannot fake it)."""
    count, newest = 0, 0.0
    for path in Path(root).rglob("*.py"):
        try:
            newest = max(newest, path.stat().st_mtime)
            count += 1
        except OSError:
            continue
    return count, newest


LAUNCH_SIGNATURE = code_signature()
FROZEN_SIGNATURE: tuple[int, float] | None = None                  # set only by the test suite (tests/conftest.py): while it is set, the app reports the code as unchanged, so editing a source file during a long test run cannot raise the "restart needed" banner under a browser test


def current_signature() -> tuple[int, float]:
    return FROZEN_SIGNATURE or code_signature()


class ApiError(ValueError):
    """A request the user can fix; the message is shown in the page."""


def _kind_of(default) -> str:
    if isinstance(default, bool):
        return "bool"
    if isinstance(default, int):
        return "int"
    if isinstance(default, float):
        return "float"
    if isinstance(default, str):
        return "str"
    return "json"


def parameters(registry_kind: str, name: str, factory) -> list[dict]:
    """The constructor arguments of a plug-in as form fields: name, kind, default, choices."""
    try:
        signature = inspect.signature(factory.__init__ if inspect.isclass(factory) else factory)
    except (TypeError, ValueError):
        return []
    out = []
    for p in signature.parameters.values():
        if p.name == "self" or p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        default = None if p.default is inspect.Parameter.empty else p.default
        choices = CHOICES.get((name, p.name)) or CHOICES.get(p.name)
        out.append({"name": p.name, "kind": "choice" if choices else _kind_of(default), "default": list(default) if isinstance(default, tuple) else default,
                    "choices": choices, "required": p.default is inspect.Parameter.empty})
    return out


class JobCancelled(cancellation.Cancelled):
    """Raised from a job's ``progress`` call once somebody asked it to stop: a ``BaseException`` so that a ``work`` function that catches ``Exception`` for its own reasons cannot swallow it."""


class Job:
    """One run on the worker: a backtest, a training, a search, a download. ``kind`` says which (``backtest``, ``ml``, ``data`` or ``task``). The table of jobs lives in memory; when a ``sink`` is set (the
    app's :class:`~webapp.jobs.JobLog`) every change of state, and the progress message at most every ``MESSAGE_GAP`` seconds, is also written to disk."""

    MESSAGE_GAP = 2.0

    def __init__(self, label: str, kind: str = "task"):
        self.id, self.label, self.kind, self.status, self._message = uuid.uuid4().hex[:12], label, kind, "queued", "waiting for a free worker"
        self.created, self.result, self.error, self.finished = time.time(), None, None, None
        self.sink = None                                              # called as sink(job, final); set by ``App._register``
        self._saved_at = 0.0
        self.cancel_event = threading.Event()                         # set by ``App.cancel_job``; honoured at the job's next progress message
        self.future = None                                            # the pool's handle: a job that has not started can be taken back
        self.fraction: float | None = None                            # how much of the work is done (0..1) when the work says so: ``progress(text, fraction)`` or ``cancellation.checkpoint(fraction)``; never goes backwards
        self.started_at: float | None = None                          # when the work began to run (not when it was queued): the base of the estimate
        self.progress_at: float | None = None                         # when the work last said anything
        self.session = None                                           # the research session this run belongs to, when the request named one
        self.request = None                                           # {"path", "body"} of the request that started it, so that a failed run can be started again
        self.retry_of = None
        self.run = None                                               # {"dir", "resume", "warm", "grad_level", "request"}: the training run this job writes into (every job has one; it is created only if a loop checkpoints)
        self.training_run = None                                      # the id of the Training monitor run this job writes (a deep network's checkpoints), so that an interrupted job points at what can be resumed
        self.telemetry = Telemetry(on_message=self._say, check=self._check)  # what a network being trained says each epoch (src/ml/live.py): shown in ``view()["live"]`` and as the progress message

    def _say(self, text: str) -> None:
        self.message = text
        self.progress_at = time.time()

    def advance(self, fraction: float | None, text: str | None = None) -> None:
        """Record progress from the work: a fraction in [0, 1] (ignored when it is not a finite number; kept monotone so that a bar never moves back) and/or a message."""
        now = time.time()
        self.progress_at = now
        f = cancellation.clean_fraction(fraction)
        if f is not None:
            self.fraction = max(self.fraction or 0.0, f)
        if text is not None:
            self.message = str(text)

    def progress_view(self) -> dict | None:
        """``{"fraction", "eta_seconds", "idle_seconds"}`` of a running job that has reported a fraction; the estimate is the linear extrapolation of the time since the work started, so it is only an
        estimate (it is withheld below 2% done, where it would be noise) and is never given for a job that is not running."""
        if self.fraction is None or self.status != "running":
            return None
        now = time.time()
        run_for = now - (self.started_at or self.created)
        eta = run_for * (1.0 - self.fraction) / self.fraction if self.fraction >= 0.02 and run_for > 0 else None
        return {"fraction": round(self.fraction, 4), "eta_seconds": None if eta is None else round(eta, 1), "idle_seconds": round(now - (self.progress_at or self.started_at or self.created), 1)}

    def _check(self) -> None:
        if self.cancel_event.is_set():
            raise JobCancelled()
        resources.watchdog()                                         # a stop with a message, before the kernel's stop without one

    @property
    def message(self) -> str:
        return self._message

    @message.setter
    def message(self, text: str) -> None:
        self._message = text
        if self.sink is not None and time.time() - self._saved_at >= self.MESSAGE_GAP:
            self.save()

    def save(self, final: bool = False) -> None:
        if self.sink is not None:
            self._saved_at = time.time()
            self.sink(self, final)

    @property
    def ref(self) -> str | None:
        """What a finished job made, when it made one thing with an id (a saved experiment), so that the page can link to it."""
        result = self.result
        return result["id"] if isinstance(result, dict) and isinstance(result.get("id"), str) else None

    def record(self, disk: bool = False) -> dict:
        """The small summary kept on disk and listed by ``/api/jobs`` (never the result). ``disk`` adds the request that started the run (the list does not show it)."""
        out = {"id": self.id, "label": self.label, "kind": self.kind, "status": self.status, "message": self._message, "error": self.error, "created": self.created, "finished": self.finished, "ref": self.ref,
               "fraction": 1.0 if self.status == "done" else self.fraction, "session": self.session, "retry_of": self.retry_of, "training_run": self.training_run or (self.run["id"] if self.run and os.path.isdir(self.run["dir"]) else None), "cancelling": self.cancel_event.is_set() and self.status in ACTIVE}
        if disk and self.request is not None:
            out["request"] = self.request
        return out

    def view(self) -> dict:
        out = {"id": self.id, "label": self.label, "kind": self.kind, "status": self.status, "message": self._message, "error": self.error, "result": self.result,
               "elapsed": round((self.finished or time.time()) - self.created, 1), "fraction": 1.0 if self.status == "done" else self.fraction}
        progress = self.progress_view()
        if progress is not None:
            out["progress"] = progress
        live_view = self.telemetry.snapshot()
        if live_view is not None:
            out["live"] = live_view
        return out


class App:
    def __init__(self, config, store: TickerStore | None = None, builder: UniverseBuilder | None = None, root: Path | None = None):
        self.config, self.root = config, Path(root or config.root)
        load_library()
        self.builder = builder or UniverseBuilder(config, store or TickerStore(self.root / "data" / "user" / "prices"), sources={"massive": massive_source(self.root)})
        self.jobs: dict[str, Job] = {}
        self.appdb = AppDb(self.root / "data" / "user" / "app.db")           # training history, every job ever run, kept answers (src/store/appdb.py)
        self.appdb.mark_interrupted()                                         # a training the last run of the app died in is marked as such, with what it had done by then
        self.joblog = JobLog(self.root / "data" / "user" / "jobs")
        self.joblog.db = self.appdb   # every job's record on disk: a reloaded page finds its run again, and a restarted app knows what it lost
        self.joblog.mark_interrupted()
        self.beat_every, self._beating = BEAT, False                 # while a job is queued or running the app says so every few seconds (see _beat), so a crashed app's jobs can be told from live ones
        self.trials: dict[str, set] = {}
        self._pool = ThreadPoolExecutor(max_workers=1)             # one at a time: the models set process-wide torch flags and share the data caches
        self._data_pool = ThreadPoolExecutor(max_workers=1)        # statements and prices being fetched: they wait for each other (a provider's allowance is one budget), never for a backtest or a search
        self._lock = threading.Lock()
        self._lab_lock = threading.Lock()                          # the Execution and Cash flows tabs: numpy work of a few seconds, one request at a time so a click storm cannot use every core
        # The Options, Futures, Crypto and Machine learning workspaces keep their endpoints in their own modules; the server asks these tables, so ``server.py`` does not change per workspace.
        from .asset_api import AssetApi
        from .data_api import DataApi
        from .ml_api import MlApi
        from .tune_api import TuneApi
        from .forecast_api import ForecastApi
        from .fundamentals_api import FundamentalsApi
        from .models_api import ModelsApi
        from .rates_api import RatesApi
        from .research_api import ResearchApi
        from .finml_api import FinmlApi
        from .store_api import StoreApi
        from .sequential_api import SequentialApi
        from .scenarios_api import ScenariosApi
        from .signals_api import SignalsApi
        from .lab_api import LabApi
        from .universe_api import UniverseApi
        from .health_api import HealthApi

        self.extra_get: dict = {"/api/jobs": lambda q=None: self.jobs_list()}   # path -> fn(query: dict) for GET /api/...?a=1&b=2
        self.extra_post: dict = {"/api/jobs/clear": self.jobs_clear, "/api/jobs/cancel": self.jobs_cancel, "/api/jobs/retry": self.jobs_retry}           # path -> fn(body: dict) for POST /api/...
        from . import labauth as _labauth

        self.extra_get["/api/lab/auth/status"] = lambda q=None: _labauth.status(self)         # read-only: the effective ledger policy and whether operators are configured (no names, no secrets)
        self.data = DataApi(self)                                  # the free-data downloads of the three asset tabs (their own worker, apart from the backtests)
        assets = AssetApi(self)
        self.fundamentals = FundamentalsApi(self)                    # the Fundamentals tab: its own database, apart from the backtests' price files
        self.signals = SignalsApi(self, assets)                      # the Signals tab: kept, so the command line and the daily schedule reach the same book
        ml = MlApi(self)
        self.research = ResearchApi(self, ml)                       # sessions, saved results, the regime lab and the comparison (data/user/research)
        for part in (assets, ml, self.data, TuneApi(self), ForecastApi(self), ModelsApi(self, assets), self.fundamentals, RatesApi(self), ScenariosApi(self), self.signals, self.research, FinmlApi(self), StoreApi(self), LabApi(self), UniverseApi(self), HealthApi(self), SequentialApi(self, ml)):
            self.extra_get.update(part.get_routes())
            self.extra_post.update(part.post_routes())
        # Research-workstream slots: each workstream registers its API part on its own line, replacing its marker (one blank line between slots keeps parallel branches mergeable).
        extra_parts: list = []
        from .covariance_api import CovarianceApi; extra_parts.append(CovarianceApi(self, ml))

        from .regimes_api import RegimesApi; extra_parts.append(RegimesApi(self, ml))

        from .microstructure_api import MicrostructureApi; extra_parts.append(MicrostructureApi(self))

        from .mathlib_api import MathlibApi; extra_parts.append(MathlibApi(self, ml))

        from .datalayer_api import DataLayerApi; extra_parts.append(DataLayerApi(self, ml))

        from .network_api import NetworkApi; extra_parts.append(NetworkApi(self, ml))

        from .execution_api import ExecutionApi; extra_parts.append(ExecutionApi(self, ml))

        from .distributional_api import DistributionalApi; extra_parts.append(DistributionalApi(self, ml))


        from .systemic_api import SystemicApi; extra_parts.append(SystemicApi(self, ml))

        from .options_lab_api import OptionsLabApi; extra_parts.append(OptionsLabApi(self, ml))

        from .alpha_ml_api import AlphaMlApi; extra_parts.append(AlphaMlApi(self, ml))

        from .fundlab_api import FundLabApi; extra_parts.append(FundLabApi(self, ml))

        from .portfolio_engine_api import PortfolioEngineApi; extra_parts.append(PortfolioEngineApi(self, ml))

        from .observatory_api import ObservatoryApi; extra_parts.append(ObservatoryApi(self, ml))

        from .workspaces_api import WorkspacesApi; extra_parts.append(WorkspacesApi(self))  # slot:engineering

        from .datacontracts_api import DataContractsApi; extra_parts.append(DataContractsApi(self, ml))  # slot:datacontracts

        from .integration_api import IntegrationApi; extra_parts.append(IntegrationApi(self, ml))  # slot:integration

        from .dataplatform_api import DataPlatformApi; extra_parts.append(DataPlatformApi(self, ml))  # slot:dataplatform

        from .viz_api import VizApi; extra_parts.append(VizApi(self, ml))  # slot:viz

        from .signalroute import SignalRouteApi; extra_parts.append(SignalRouteApi(self, ml))  # slot:signedtoken
        from .prereg_api import PreregApi; extra_parts.append(PreregApi(self, ml))  # slot:prereg
        from .experiment_api import ExperimentApi; extra_parts.append(ExperimentApi(self, ml))  # slot:experiment

        from .inference_api import InferenceApi; extra_parts.append(InferenceApi(self, ml))  # slot:inference
        from .tsresearch_api import TsResearchApi; extra_parts.append(TsResearchApi(self, ml))  # slot:tsresearch

        for part in extra_parts:
            self.extra_get.update(part.get_routes())
            self.extra_post.update(part.post_routes())
        from .route_schemas import enforce_post_schemas

        enforce_post_schemas(self)                                  # S21.0.15: the legacy routes refuse a body key they do not read (a misspelt setting is not silently ignored)
        from .status_policy import install as install_status_policy

        install_status_policy(self)                                 # S14.0.27 (A-001): the status policy table (refuse / label) applied centrally to the routes that read a saved experiment

    # ------------------------------------------------------------------------------------------------------ catalogue
    def catalog(self) -> dict:
        models = []
        for e in MODELS.entries():
            if e.family == "crypto":
                continue
            instance_requires = list(getattr(e.factory, "requires", ()) or ())
            models.append({"name": e.name, "family": e.family or "other", "description": e.description, "params": parameters("model", e.name, e.factory), "requires": instance_requires,
                           "slow": SLOW.get(e.name), "user": not getattr(e.factory, "__module__", "").startswith("src.strategies"), "structured": bool(getattr(e.factory, "structured", False)),
                           "book": getattr(e.factory, "book", None), "rebalance": getattr(e.factory, "rebalance", None), "position_mode": getattr(e.factory, "position_mode", None),
                           "min_assets": factory_min_assets(e.factory), "references": references("model", e.name)})
        allocators = [{"name": e.name, "description": e.description, "params": parameters("allocator", e.name, e.factory), "slow": SLOW.get(e.name), "references": references("allocator", e.name)} for e in ALLOCATORS.entries()
                      if e.name not in ("model_weights", "regime_switch")]
        for a in allocators:
            a["description"] = ALLOCATOR_TEXT.get(a["name"], a["description"])
        detectors = [{"name": e.name, "description": e.description} for e in DETECTORS.entries() if e.name != "static"]
        default = self.builder.default_bundle()
        return clean({
            "api_version": API_VERSION, "restart_needed": current_signature() != LAUNCH_SIGNATURE, "observed_default": os.environ.get("QUANT_OBSERVED_ONLY", "1").lower() not in ("0", "false", "no", "off"),
            "models": models, "allocators": allocators, "detectors": detectors, "combinations": [{"name": k, "description": v} for k, v in COMBINATIONS.items()],
            "default_tickers": list(default.assets), "default_classes": dict(default.asset_class), "classes": list(CLASSES), "max_tickers": MAX_TICKERS,
            "sources": [src.status() for src in self.builder.sources.values()], "default_source": "yahoo",
            "data_range": [str(default.index[0].date()), str(default.index[-1].date())],
            "formula": {"functions": [{"name": k, "signature": v[0], "help": v[1]} for k, v in expression.FUNCTIONS.items()],
                        "examples": [{"title": t, "expr": e, "mode": m} for t, e, m in expression.EXAMPLES]},
            "template": TEMPLATE.format(title="My idea", name="my_idea", cls="MyIdea"), "user_folder": "user_strategies",
        })

    def reload_strategies(self) -> dict:
        return {"files": load_user_strategies(self.root, reload=True), "models": [e.name for e in MODELS.entries()]}

    # ------------------------------------------------------------------------------------------------------ tickers
    def check_tickers(self, body: dict) -> dict:
        try:
            return self.builder.check(body.get("tickers") or [], body.get("start") or None, bool(body.get("refresh")), body.get("source"))
        except UniverseError as error:
            raise ApiError(str(error)) from None

    def test_source(self, body: dict) -> dict:
        """Check that a data source works with one cheap call (for Massive: the key and the plan's stock bars). Never returns the key."""
        try:
            src = self.builder.source(body.get("source"))
        except UniverseError as error:
            raise ApiError(str(error)) from None
        test = getattr(src.provider, "test", None)
        if test is None:
            return clean({"ok": True, "message": f"{src.label} needs no key"})
        return clean(test(kind=body["kind"]) if body.get("kind") in ("futures", "crypto") else test())            # a tab can ask for its own data: a plan may include stocks and not futures

    # ------------------------------------------------------------------------------------------------------ formulas
    def check_formula(self, body: dict) -> dict:
        formula, mode = str(body.get("expr") or ""), str(body.get("mode") or "cross_sectional")
        try:
            model = MODELS.create("expression", expr=formula, mode=mode)
            tickers, source = body.get("tickers") or self.builder.default_tickers(), body.get("source")
            waiting = self.builder.waiting(tickers, body.get("start"), source)
            if waiting:
                label = self.builder.source(source).label
                return {"ok": False, "error": f"{', '.join(waiting)} {'has' if len(waiting) == 1 else 'have'} not been downloaded from {label} yet. Run a backtest once (it downloads them, within the rate limit), then check the formula."}
            bundle, info = self.builder.resolve(tickers, body.get("classes"), body.get("start"), False, source)
            score = model.score(bundle).dropna(how="all")
        except (expression.FormulaError, ValueError, UniverseError) as error:
            return {"ok": False, "error": str(error)}
        if score.empty:
            return {"ok": False, "error": "the formula produced no values (the windows may be longer than the history)"}
        latest = score.iloc[-1].dropna().sort_values(ascending=False)
        return clean({"ok": True, "as_of": str(score.index[-1].date()), "first": str(score.index[0].date()), "coverage": float(score.notna().mean().mean()),
                      "latest": [{"ticker": t, "score": v} for t, v in latest.items()], "universe": info})

    # ------------------------------------------------------------------------------------------------------ backtests
    def _models(self, body: dict) -> tuple[list[dict], list]:
        """The strategies a request names as ``[{"name", "params"}]`` and as built instances; raises ``ApiError`` for one that does not exist or does not accept its settings."""
        models = body.get("models") or []
        if not 1 <= len(models) <= 4:
            raise ApiError("choose between one and four strategies")
        spec_models, instances = [], []
        for m in models:
            name, params = str(m.get("name") or ""), dict(m.get("params") or {})
            if name not in MODELS:
                raise ApiError(f"unknown strategy '{name}'")
            try:
                instances.append(MODELS.create(name, **params))
            except (TypeError, ValueError, KeyError) as error:
                raise ApiError(f"{name}: {error}") from None
            spec_models.append({"name": name, "params": params})
        return spec_models, instances

    def _allocation(self, body: dict, n_models: int) -> dict | None:
        if not body.get("allocator"):
            return None
        name = str(body["allocator"])
        if name not in ALLOCATORS:
            raise ApiError(f"unknown allocator '{name}'")
        params = dict(body.get("allocator_params") or {})
        if name in ("score_stack", "sleeves") and n_models != 1:
            raise ApiError(f"'{name}' needs exactly one strategy")
        try:
            ALLOCATORS.create(name, **params)
        except (TypeError, ValueError, KeyError) as error:
            raise ApiError(f"{name}: {error}") from None
        return {"allocator": name, "params": params}

    def requirements(self, body: dict) -> dict:
        """How many tickers the chosen strategies and allocation need and whether ``body["tickers"]`` (a count) is enough: the page uses it to explain a disabled Run button."""
        _, instances = self._models(body)
        allocation = self._allocation(body, len(instances))
        need, reasons = minimum_assets(instances, allocation)
        try:
            have = int(body.get("tickers") or 0)
        except (TypeError, ValueError):
            raise ApiError("tickers must be a count") from None
        problem = "Choose at least one ticker." if have < 1 else universe_problem(instances, allocation, have)
        return {"need": need, "have": have, "ok": problem is None, "message": problem, "reasons": reasons}

    def build_spec(self, body: dict, n_tickers: int | None = None) -> dict:
        """The pipeline specification for a request. With ``n_tickers`` it also refuses a universe too small for the chosen strategies (a ranking needs at least two tickers)."""
        spec_models, instances = self._models(body)
        spec: dict = {"name": str(body.get("label") or " + ".join(m["name"] for m in spec_models))[:80], "models": spec_models}
        if len(spec_models) > 1:
            rule = str(body.get("combination") or "equal")
            if rule not in COMBINATIONS:
                raise ApiError(f"unknown combination rule '{rule}'")
            spec["combination"] = {"rule": rule}
        allocation = self._allocation(body, len(spec_models))
        if allocation:
            spec["allocation"] = allocation
        if n_tickers is not None:
            problem = universe_problem(instances, allocation, n_tickers)
            if problem:
                raise ApiError(problem)
        if body.get("regime"):
            if str(body["regime"]) not in DETECTORS:
                raise ApiError(f"unknown regime detector '{body['regime']}'")
            spec["regime"] = {"detector": str(body["regime"])}
            if body.get("regime_risk"):
                spec["risk"] = {"mode": "regime"}
        elif body.get("regime_risk"):
            raise ApiError("a volatility target by regime needs a regime detector")
        if spec.get("combination", {}).get("rule") == "regime_conditional" and "regime" not in spec:
            raise ApiError("the regime-conditional rule needs a regime detector")
        if body.get("aum"):
            aum = float(body["aum"])
            if not 1e4 <= aum <= 1e12:
                raise ApiError("assets under management must be between $10 thousand and $1 trillion")
            spec["execution"] = {"aum": aum}
        spec["evaluation"] = {"benchmarks": ["equal_weight", "risk_parity"], "causality": bool(body.get("validate", False))}
        if body.get("explain"):
            spec["evaluation"]["explain"] = True
        return spec

    @staticmethod
    def _capital(body: dict) -> float:
        """The starting capital the earnings are shown on: the request's ``capital``, else the assets under management if given, else $100,000."""
        raw = body.get("capital") or body.get("aum") or 100_000
        try:
            capital = float(raw)
        except (TypeError, ValueError):
            raise ApiError("starting capital must be a number") from None
        if not 1e3 <= capital <= 1e12:
            raise ApiError("starting capital must be between $1 thousand and $1 trillion")
        return capital

    @staticmethod
    def _account(body: dict) -> dict:
        """What the person's broker charges beyond the backtest's proportional cost (``account``: a fee per order in dollars, a borrow fee and a margin rate in per cent a year)."""
        from .payload import ACCOUNT_DEFAULTS, ACCOUNT_LIMITS

        raw = body.get("account") or {}
        if not isinstance(raw, dict):
            raise ApiError("account must be an object")
        out = {}
        for key, default in ACCOUNT_DEFAULTS.items():
            value = raw.get(key)
            if value in (None, ""):
                out[key] = default
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                raise ApiError(f"{key.replace('_', ' ')} must be a number") from None
            lo, hi = ACCOUNT_LIMITS[key]
            if not np.isfinite(value) or not lo <= value <= hi:
                raise ApiError(f"{key.replace('_', ' ')} must be between {lo:g} and {hi:g}")
            out[key] = value
        return out

    def submit(self, body: dict) -> dict:
        try:
            tickers = normalise(body.get("tickers") or self.builder.default_tickers())
            self.builder.preflight(tickers, body.get("start"), body.get("source"))
        except UniverseError as error:
            raise ApiError(str(error)) from None
        spec = self.build_spec(body, n_tickers=len(tickers))
        capital = self._capital(body)
        self._account(body)                                                                             # a broker fee that makes no sense is refused before the run, not after it
        job = self._register(Job(spec["name"], "backtest"))
        job.future = self._pool.submit(self._run, job, spec, tickers, body, capital)
        return {"job": job.id}

    def _register(self, job: Job) -> Job:
        with self._lock:
            self.jobs[job.id] = job
            for old in list(self.jobs)[:-60]:
                self.jobs.pop(old, None)
            start, self._beating = not self._beating, True
        job.sink = lambda j, final: self.joblog.save(j.record(disk=True), j.result if final and j.status == "done" else None)
        job.telemetry.store = TrainingLog(self.appdb, job.id, job.label)
        job.save()
        if start:
            threading.Thread(target=self._beat, name="job-heartbeat", daemon=True).start()
        return job

    def _beat(self) -> None:
        """While a job is queued or running, say so on its record every few seconds, then stop. A process id cannot tell a crashed app's job from a live one (the numbers are reused), the beat can."""
        while True:
            time.sleep(self.beat_every)
            with self._lock:
                alive = [j.id for j in self.jobs.values() if j.status in ACTIVE]
                if not alive:
                    self._beating = False
                    return
            self.joblog.beat(alive)

    def submit_task(self, label: str, work, kind: str = "task", lane: str = "compute") -> dict:
        """Run ``work(progress)`` on a worker and return ``{"job": id}``; the page polls ``/api/job/<id>`` like it does for a backtest. ``work`` returns a JSON-able result and calls
        ``progress(text)`` to say what it is doing; whatever it raises that the user can fix (``ApiError``, ``ValueError``, ``KeyError``) reaches the page as the job's message.

        There are two workers, one thread each. The ``compute`` lane runs backtests, searches and studies one at a time. The ``data`` lane runs work that mostly waits for a provider (statements, prices): a
        long search does not hold up a fetch, and a fetch does not hold up a backtest. Work in one lane still waits for the work before it in that lane."""
        if lane not in ("compute", "data"):
            raise ValueError("lane must be compute or data")
        from ..mllab import gate as bench_gate                                             # S14.0.27: the worker thread keeps the request's benchmark-gate scope (an explicit opt-down the API approved)

        gate_scope, user_work = bench_gate.capture(), work

        def work(progress):                                                                # noqa: F811 - wraps the caller's work
            with bench_gate.scope(gate_scope):
                return user_work(progress)

        job = self._register(Job(label, kind))
        hint = _REQUEST_HINT.get() or {}
        body = hint.get("body") or {}
        run_id = str(body.get("run_id") or job.id)
        if not re.fullmatch(r"[A-Za-z0-9_.-]{3,80}", run_id):
            raise ApiError("run_id is 3 to 80 letters, digits, '.', '_' or '-'")
        request = {"path": hint.get("path"), "body": {k: v for k, v in body.items() if k not in ("resume", "warm_start", "run_id")}, "run_id": run_id, "label": label, "created_at": time.time()} if hint else None
        job.run = {"dir": str(self.root / "data" / "user" / "training" / run_id), "resume": bool(body.get("resume")), "warm": bool(body.get("warm_start")), "grad_level": str(body.get("grad_monitor") or "auto"), "request": request,
                   "id": run_id}
        job.future = (self._data_pool if lane == "data" else self._pool).submit(self._run_task, job, work)
        return {"job": job.id}

    @staticmethod
    def _cancelled(job: Job, note: str) -> None:
        job.status, job.message, job.result, job.error = "cancelled", note, None, None

    @staticmethod
    def _run_task(job: Job, work) -> None:
        def progress(text: str, fraction: float | None = None) -> None:
            if job.cancel_event.is_set():
                raise JobCancelled()
            resources.watchdog()
            job.advance(fraction, str(text))

        def checkpoint(fraction: float | None, note: str | None) -> None:                    # library code: ``src.utils.cancellation.checkpoint``
            if job.cancel_event.is_set():
                raise JobCancelled()
            resources.watchdog()
            job.advance(fraction, note)

        try:
            if job.cancel_event.is_set():
                App._cancelled(job, "cancelled before it started")
                job.finished = time.time()
                job.save(final=True)
                return
            job.status, job.message = "running", "starting"
            job.started_at = job.progress_at = time.time()
            job.save()
            run = job.run or {}
            with live.use(job.telemetry), cancellation.use(checkpoint), (train_context.use(run["dir"], run["resume"], run["warm"], run["grad_level"], run["request"]) if run else contextlib.nullcontext()):
                job.result = clean(work(progress))
            job.status, job.message = "done", "finished"
            if run:
                try:
                    from ..ml.deep import runs as _runs

                    _runs.trim_completed(Path(run["dir"]))                                  # disk retention: the fallback checkpoints of a run that ended normally
                except Exception:                                                        # noqa: BLE001 - housekeeping never fails a job
                    pass
            if job.cancel_event.is_set():                           # the work ended before it reached a point where it could stop: its result is thrown away, not half kept
                App._cancelled(job, "cancelled: the run had already finished its work, so its result was discarded")
        except JobCancelled:
            App._cancelled(job, "cancelled while running")
            job.telemetry.abort("cancelled")
        except TrainingHalted as halt:                              # a stop or pause from the Training monitor: the run is resumable, and nothing half-trained was saved as an experiment
            App._cancelled(job, str(halt))
            job.telemetry.abort("cancelled")
        except resources.ResourceLimit as error:
            job.status, job.error = "error", str(error)
            job.telemetry.abort("error")
        except (ApiError, ValueError, KeyError) as error:
            job.status, job.error = "error", str(error.args[0] if isinstance(error, KeyError) and error.args else error)
            job.telemetry.abort("error")
        except Exception as error:                                   # a bug must reach the user as a message, not a hung page
            traceback.print_exc()
            job.status, job.error = "error", f"{type(error).__name__}: {error}"
            job.telemetry.abort("error")
        job.finished = time.time()
        job.save(final=True)

    @staticmethod
    def universe_key(universe: dict) -> str:
        """What counts as 'the same data' for the trial counter: the tickers and the first date."""
        return hashlib.sha1(json.dumps([universe["tickers"], universe["first"]], sort_keys=True).encode()).hexdigest()[:10]

    @staticmethod
    def spec_digest(spec: dict) -> str:
        """What counts as 'the same idea': the specification without its name and evaluation settings. The Backtest tab and the Tune tab fingerprint a try the same way, so a setting found by a search
        and then run in the Backtest tab is one trial, not two."""
        return hashlib.sha1(json.dumps({k: v for k, v in spec.items() if k not in ("name", "evaluation")}, sort_keys=True, default=str).encode()).hexdigest()[:12]

    def _run(self, job: Job, spec: dict, tickers: list[str], body: dict, capital: float = 100_000.0) -> None:
        def progress(text: str) -> None:
            if job.cancel_event.is_set():
                raise JobCancelled()
            job.message = text

        try:
            if job.cancel_event.is_set():
                self._cancelled(job, "cancelled before it started")
                job.finished = time.time()
                job.save(final=True)
                return
            job.status, job.message = "running", "building the universe (downloading any new tickers)"
            job.save()
            started = time.perf_counter()
            bundle, universe = self.builder.resolve(tickers, body.get("classes"), body.get("start"), bool(body.get("refresh")), body.get("source"), progress)
            key, digest = self.universe_key(universe), self.spec_digest(spec)
            with self._lock:
                seen = self.trials.setdefault(key, set())
                seen.add(digest)
                spec["evaluation"]["n_trials"] = len(seen)
            if len(universe["tickers"]) < 5:                       # the platform default of five zeroes a smaller book, and the risk-parity benchmark needs five assets
                spec.setdefault("execution", {})["min_assets"] = 1
                spec["evaluation"]["benchmarks"] = ["equal_weight"]
            job.message = "running the pipeline"
            pipeline = Pipeline(PipelineSpec.from_dict(spec), self.config, bundle)
            with live.use(job.telemetry):                          # a network trained inside a backtest tells the page what each epoch did
                result = pipeline.run(validate=bool(spec["evaluation"]["causality"]))
            spec_view = PipelineSpec.from_dict(spec).to_dict()
            job.result = result_payload(result, bundle, red_flags(result), universe, spec_view, yaml.safe_dump(spec_view, sort_keys=False), time.perf_counter() - started, capital, self._account(body))
            job.result["trials_in_universe"] = len(seen)
            vlab = benchmark_label.label_of(result)                                                    # S14.0.27 amended: every neural strategy form (deep_window, deep_representation, ml_factor_model mlp) carries its benchmark status
            job.result["benchmark_validation"], job.result["validation_status"] = vlab, vlab["validation_status"]
            job.result["validation"] = {**job.result["validation"], "validation_status": vlab["validation_status"]}
            if vlab["validation_status"] not in (benchmark_label.NO_GATED_MODEL, benchmark_label.PASSED):
                job.result["validation_warning"] = vlab["label"]
            if job.result["held_days"] < 20 or not np.isfinite(result.metrics.get("sharpe", np.nan)):
                job.result["warning"] = ("This strategy held (almost) no positions. With the calibrated forecast the framework holds nothing when a signal has not paid in the past; "
                                         "choose 'Trade the signal as written' under Portfolio, or check that the signal has enough history.")
            job.status, job.message = "done", "finished"
            if job.cancel_event.is_set():
                self._cancelled(job, "cancelled: the run had already finished its work, so its result was discarded")
        except JobCancelled:
            self._cancelled(job, "cancelled while running")
            job.telemetry.abort("cancelled")
        except resources.ResourceLimit as error:
            job.status, job.error = "error", str(error)
            job.telemetry.abort("error")
        except (ApiError, UniverseError, ValueError, KeyError) as error:
            job.status, job.error = "error", str(error.args[0] if isinstance(error, KeyError) and error.args else error)
            job.telemetry.abort("error")
        except Exception as error:                                   # a model bug must reach the user as a message, not a hung page
            traceback.print_exc()
            job.status, job.error = "error", f"{type(error).__name__}: {error}"
            job.telemetry.abort("error")
        job.finished = time.time()
        job.save(final=True)

    def job(self, job_id: str) -> dict:
        """``GET /api/job/<id>``: a job's state and, once it is done, its result. A job from before the app was restarted is read back from its record."""
        job = self.jobs.get(job_id)
        if job is not None:
            return job.view()
        kept = self.joblog.get(job_id)
        if kept is None:
            raise ApiError("unknown job")
        if kept["status"] in ACTIVE and self.joblog.mark_interrupted():                      # a record that still says running: is its app still there?
            kept = self.joblog.get(job_id) or kept
        return kept

    def jobs_list(self) -> dict:
        """``GET /api/jobs``: the recent jobs, newest first, without their results: what is running or waiting, what finished, failed or was lost when the app stopped. The page uses it to find a run again
        after a reload."""
        self.joblog.mark_interrupted()                                                        # a run whose app crashed is shown as stopped, not as running
        with self._lock:
            live = {j.id: j.record() | {"elapsed": round((j.finished or time.time()) - j.created, 1)} for j in self.jobs.values()}
        rows = list(live.values())
        requests = {r["id"]: bool(r.get("request")) for r in self.joblog.records()}
        for record in self.joblog.records():
            if record["id"] not in live:
                rows.append({k: record.get(k) for k in ("id", "label", "kind", "status", "message", "error", "created", "finished", "ref", "fraction", "session", "retry_of")}
                            | {"elapsed": round(float(record.get("finished") or record.get("updated") or time.time()) - float(record.get("created") or 0.0), 1)})
        for r in rows:
            r["cancellable"] = r["status"] in ACTIVE and r["id"] in self.jobs                           # only a run that is going in this app can be told to stop
            r["retryable"] = r["status"] in RETRYABLE and requests.get(r["id"], False) and r.get("kind") in RETRY_KINDS
        rows.sort(key=lambda r: float(r["created"] or 0.0), reverse=True)
        return clean({"jobs": rows[:60], "active": sum(r["status"] in ACTIVE for r in rows)})

    def jobs_cancel(self, body: dict) -> dict:
        """``POST /api/jobs/cancel`` ``{"id"}``: ask a queued or running job to stop. A job that has not started is taken off the queue at once; a running one stops at its next progress message (a run that
        does not report progress finishes its work and its result is then discarded). Either way a cancelled job leaves no result. Returns the job's new state."""
        job_id = str(body.get("id") or "")
        with self._lock:
            job = self.jobs.get(job_id)
        if job is None:
            raise ApiError("this run is not going in this app (it finished, or the app was restarted)")
        if job.status not in ACTIVE:
            raise ApiError(f"this run is already {job.status}")
        job.cancel_event.set()
        if job.status == "queued" and job.future is not None and job.future.cancel():
            self._cancelled(job, "cancelled before it started")
            job.finished = time.time()
            job.save(final=True)
        else:
            job.message = "cancelling: it stops at its next checkpoint"
            job.save()
        return {"id": job.id, "status": job.status, "message": job.message}

    def jobs_retry(self, body: dict) -> dict:
        """``POST /api/jobs/retry`` ``{"id"}``: start a failed, cancelled or interrupted run again from the beginning, with the request that started it. Only the kinds in ``RETRY_KINDS`` can be
        started again this way, and nothing is resumed: a new job is made and says which one it repeats."""
        job_id = str(body.get("id") or "")
        live = self.jobs.get(job_id)
        record = self.joblog.get(job_id)
        raw = next((r for r in self.joblog.records() if r["id"] == job_id), None)
        if live is None and (record is None or raw is None):
            raise ApiError("unknown run")
        status, kind = (live.status, live.kind) if live is not None else (record["status"], record["kind"])      # the run in this app is the truth; its file may be a moment behind
        req = live.request if live is not None else raw.get("request")
        if status not in RETRYABLE:
            raise ApiError(f"only a failed, cancelled or interrupted run can be started again; this one is {status}")
        if not req or kind not in RETRY_KINDS:
            raise ApiError("this kind of run cannot be started again from here: start it again from its own tab")
        fn = self.submit if req["path"] == "/api/backtest" else self.extra_post.get(req["path"])
        if fn is None:
            raise ApiError("the request that started this run is no longer available")
        out = fn(dict(req["body"]))
        new = self.jobs.get(out.get("job"))
        if new is not None:
            new.retry_of, new.request = job_id, req                                          # the new run keeps the original request (not "retry this id"), so it can be repeated again
            new.session = live.session if live is not None else raw.get("session")
            new.save()
        return out

    def with_request(self, path: str, fn, body: dict):
        """Run a POST handler and, when it started a job, remember the request on that job (for a retry) and the research session the request named."""
        token = _REQUEST_HINT.set({"path": path, "body": body if isinstance(body, dict) else {}})
        try:
            out = fn(body)
        finally:
            _REQUEST_HINT.reset(token)
        job = self.jobs.get(out.get("job")) if isinstance(out, dict) else None
        if job is not None and job.request is None:
            if len(json.dumps(body, default=str)) <= REQUEST_LIMIT:
                job.request = {"path": path, "body": body}
            job.session = str(body["session"]) if isinstance(body.get("session"), str) and re.fullmatch(r"[0-9a-f]{12}", body["session"]) else None
            job.save()
        return out

    def jobs_clear(self, body: dict) -> dict:
        """``POST /api/jobs/clear``: take runs off the list. ``{"id": ...}`` clears one (a run that is really going in this app cannot be: it would only come back, and a run cannot be stopped from here);
        ``{"ended": true, "kind": "ml"}`` clears every finished, failed or stopped run (of that kind, when given). Returns ``{"cleared": n}``. A record that still says running, but whose app is gone, is
        cleared as well: that is the stuck sign after a crash."""
        self.joblog.mark_interrupted()
        if body.get("id") is not None:
            job_id = str(body["id"])
            with self._lock:
                job = self.jobs.get(job_id)
                if job is not None and job.status in ACTIVE:
                    raise ApiError("this run is still going in this app, and a run cannot be stopped from here: stop the app (on Replit: Stop, then Run) to end it")
                known = self.jobs.pop(job_id, None) is not None
            return {"cleared": int(self.joblog.remove(job_id) or known)}
        if body.get("ended") is True:
            kind = body.get("kind")
            gone = []
            with self._lock:
                gone += [j.id for j in self.jobs.values() if j.status not in ACTIVE and kind in (None, j.kind)]
                for job_id in gone:
                    self.jobs.pop(job_id, None)
            for record in self.joblog.records():
                if record.get("status") not in ACTIVE and kind in (None, record.get("kind")) and record["id"] not in gone:
                    gone.append(record["id"])
            for job_id in gone:
                self.joblog.remove(job_id)
            return {"cleared": len(gone)}
        raise ApiError('say which run to clear: {"id": ...} for one, or {"ended": true} for every run that is over')

    def reset_trials(self) -> dict:
        from . import labauth as LA

        with LA.privileged(self, "trials.reset", ["trials"], "reset the recorded trial counts", "api") as auth:                  # the trial counts feed the multiple-testing correction: an authenticated operator
            with self._lock:
                self.trials.clear()
        return {"ok": True, **auth.label()}


    # ------------------------------------------------------------------------------------------------------ the execution lab
    EXEC_ACTIONS = ("run", "frontier", "basket", "hft")

    def exec_lab(self, body: dict) -> dict:
        """The Execution tab: run algorithms on a simulated day (``run``), trace the cost-risk frontier (``frontier``), work a demonstration basket (``basket``) or run a high-frequency simulation
        (``hft``). Everything is computed on a stylised market from the numbers in the request; no prices are downloaded."""
        from ..algo import factory

        action = str(body.get("action") or "run")
        if action not in self.EXEC_ACTIONS:
            raise ApiError(f"action must be one of {list(self.EXEC_ACTIONS)}")
        seed = _number(body, "seed", 0, 0, 1_000_000, integer=True)
        market = dict(side=_choice(body, "side", "buy", ("buy", "sell")), shares=_number(body, "shares", 200_000, 1, 1e9), adv=_number(body, "adv", 2_000_000, 1e3, 1e10),
                      sigma=_number(body, "sigma", 0.02, 0.001, 0.2), price=_number(body, "price", 50.0, 0.01, 1e5), spread_bps=_number(body, "spread_bps", 4.0, 0, 200),
                      intervals=_number(body, "intervals", 26, 4, 100, integer=True))
        with self._lab_lock:
            try:
                if action == "run":
                    algos = body.get("algos") or ["twap", "vwap"]
                    if not isinstance(algos, (str, list, tuple)):
                        raise ApiError("algos must be a list of algorithm names")
                    algos = algos.replace(",", " ").split() if isinstance(algos, str) else [str(a) for a in algos]
                    if not 1 <= len(algos) <= 8 or any(len(a) > 80 for a in algos):
                        raise ApiError("choose between one and eight algorithms")
                    target = body.get("target_bps")
                    out = factory.run_order(algos, style=_choice(body, "style", "aggressive", ("aggressive", "working", "passive")), paths=_number(body, "paths", 300, 20, 2000, integer=True), seed=seed,
                                            scenario=_choice(body, "scenario", "normal", ("normal", "trend_up", "trend_down", "mean_reverting", "crisis")),
                                            max_participation=_number(body, "max_participation", 0.35, 0.01, 1.0), target_bps=None if target in (None, "") else _number(body, "target_bps", 0, -1000, 1000), **market)
                    out["inputs"] = {**market, "seed": seed}
                elif action == "frontier":
                    out = factory.efficient_frontier(**market)
                    out["inputs"] = dict(market)
                elif action == "basket":
                    inputs = dict(size=_number(body, "size", 8, 2, 16, integer=True), seed=seed, risk_aversion=_number(body, "risk_aversion", 1e-3, 1e-6, 10.0),
                                  block_threshold=_number(body, "block_threshold", 0.005, 1e-4, 1.0), share=_number(body, "share", 0.5, 0.0, 1.0))
                    out = factory.basket_report(**inputs)
                    out["inputs"] = inputs
                else:
                    out = factory.hft_report(_choice(body, "sim", "etf", factory.HFT_SIMS), seed)
                    out["inputs"] = {"sim": out["sim"], "seed": seed}
            except (ValueError, KeyError) as error:
                raise ApiError(str(error.args[0] if isinstance(error, KeyError) and error.args else error)) from None
        return clean(out)

    # ------------------------------------------------------------------------------------------------------ the cash-flow lab
    CASH_ACTIONS = ("simulate", "spending", "redeem", "ldi")

    def _mix(self, body: dict, bundle) -> pd.Series:
        """The portfolio the cash-flow tools work on: the weights in the request, else an equal weight of the tickers."""
        tickers = [t for t in normalise(body.get("tickers") or self.builder.default_tickers()) if t in bundle.prices.columns]
        given = body.get("weights") or {}
        if not isinstance(given, dict):
            raise ApiError("weights must be a mapping from ticker to weight")
        if given:
            try:
                w = pd.Series({str(k).upper(): float(v) for k, v in given.items() if str(k).upper() in tickers})
            except (TypeError, ValueError):
                raise ApiError("weights must be numbers") from None
            if w.empty or (w < 0).any() or w.sum() <= 0:
                raise ApiError("weights must be non-negative, add up to more than zero, and name tickers that are in the list")
        else:
            w = pd.Series(1.0, index=tickers)
        return w / w.sum()

    def cash_lab(self, body: dict) -> dict:
        """The Cash flows tab: a portfolio followed through deposits, withdrawals and dividends under each policy (``simulate``), payments out of it under spending rules (``spending``), the cost of a
        redemption (``redeem``) and liability-driven investing (``ldi``). The portfolio is made of the tickers already downloaded for the Backtest tab."""
        from ..cashflow import flows, liabilities, redemption, simulate, spending
        from ..cashflow.policies import POLICIES

        action = str(body.get("action") or "simulate")
        if action not in self.CASH_ACTIONS:
            raise ApiError(f"action must be one of {list(self.CASH_ACTIONS)}")
        source = body.get("source")
        try:
            tickers = normalise(body.get("tickers") or self.builder.default_tickers())
            waiting = self.builder.waiting(tickers, body.get("start"), source)
            if waiting:
                label = self.builder.source(source).label
                raise ApiError(f"{', '.join(waiting)} {'has' if len(waiting) == 1 else 'have'} not been downloaded from {label} yet. Run a backtest once (it downloads them, within the rate limit), then use this tab.")
            bundle, info = self.builder.resolve(tickers, body.get("classes"), body.get("start"), False, source)
        except UniverseError as error:
            raise ApiError(str(error)) from None
        mix = self._mix(body, bundle)
        prices = bundle.prices[list(mix.index)].dropna()
        if len(prices) < 260:
            raise ApiError("the chosen tickers share less than a year of prices")
        week = lambda s: [None if not math.isfinite(v) else round(float(v), 4) for v in s.iloc[::5].to_numpy(dtype=float)]            # noqa: E731  (weekly points keep the page light)
        head = {"mix": {k: float(v) for k, v in mix.items()}, "period": [str(prices.index[0].date()), str(prices.index[-1].date())], "action": action}
        with self._lab_lock:
            try:
                if action == "simulate":
                    chosen = body.get("policies") or ["pro_rata", "correct_drift", "rebalance", "cash"]
                    if not isinstance(chosen, list) or not 1 <= len(chosen) <= 5 or any(p not in POLICIES for p in chosen):
                        raise ApiError(f"policies must be 1 to 5 of {list(POLICIES)}")
                    deposit, withdraw, growth = _number(body, "deposit", 0, 0, 1e9), _number(body, "withdraw", 0, 0, 1e9), _number(body, "growth", 0.0, -0.5, 1.0)
                    initial, rebalance = _number(body, "initial", 100_000, 1e3, 1e12), _choice(body, "rebalance", "none", simulate.REBALANCE)
                    dividend_yield, dividend_policy = _number(body, "dividend_yield", 0.0, 0.0, 0.2), _choice(body, "dividend_policy", "flow", simulate.DIVIDEND_POLICIES)
                    cost_bps, dca_months = _number(body, "cost_bps", 5.0, 0.0, 200.0), _number(body, "dca_months", 1, 1, 36, integer=True)
                    schedule = flows.flow_schedule(prices.index, deposit=deposit, withdraw=withdraw, growth=growth)
                    rows, nav, dev = [], {}, {}
                    for policy in chosen:
                        r = simulate.simulate_cashflows(prices, mix, schedule, initial=initial, inflow_policy=policy, outflow_policy=policy, rebalance=rebalance, dividend_yield=dividend_yield or None,
                                                        dividend_policy=dividend_policy, cost_bps=cost_bps, dca_months=dca_months)
                        keep = ("final_value", "profit", "irr", "twr_annual", "turnover", "costs", "dividends", "mean_deviation", "max_deviation", "mean_cash", "deposits", "withdrawals")
                        rows.append({"policy": policy, **{k: r.summary[k] for k in keep}})
                        nav[policy], dev[policy] = week(r.nav), week(r.deviation)
                    out = {**head, "rows": rows, "dates": [str(d.date()) for d in prices.index[::5]], "nav": nav, "deviation": dev,
                           "inputs": {"initial": initial, "deposit": deposit, "withdraw": withdraw, "growth": growth, "rebalance": rebalance, "dividend_yield": dividend_yield, "dividend_policy": dividend_policy,
                                      "cost_bps": cost_bps, "dca_months": dca_months}}
                elif action == "spending":
                    rules = body.get("rules") or list(spending.RULES)
                    if not isinstance(rules, list) or not 1 <= len(rules) <= 4 or any(x not in spending.RULES for x in rules):
                        raise ApiError(f"rules must be 1 to 4 of {list(spending.RULES)}")
                    daily = (prices.pct_change().dropna() @ mix).to_numpy()
                    # The futures are drawn once and every rule faces the same ones (the draw is the slow part: paths x years x 252 numbers, so the limits keep a request to a few seconds and about a gigabyte).
                    args = dict(initial=_number(body, "initial", 1_000_000, 1e3, 1e12), years=_number(body, "years", 30, 1, 50, integer=True), paths=_number(body, "paths", 1000, 100, 2000, integer=True),
                                inflation=_number(body, "inflation", 0.02, -0.05, 0.2), seed=_number(body, "seed", 0, 0, 1_000_000, integer=True))
                    rate, target_ruin = _number(body, "rate", 0.04, 0.001, 0.5), _number(body, "target_ruin", 0.05, 0.001, 0.5)
                    annual = spending.bootstrap_annual_returns(daily, args["years"], args["paths"], seed=args["seed"])
                    shared = dict(annual_returns=annual, initial=args["initial"], years=args["years"], inflation=args["inflation"])
                    results = {rule: spending.simulate_spending(rule=rule, rate=rate, **shared) for rule in rules}
                    safe = spending.sustainable_rate(target_ruin=target_ruin, rule="fixed_real", **shared)
                    out = {**head, "rate": rate, "years": args["years"], "inflation": args["inflation"], "initial": args["initial"], "paths": args["paths"], "days": int(len(daily)), "sustainable_rate": safe,
                           "target_ruin": target_ruin,
                           "rows": [{"rule": k, **{m: v[m] for m in ("ruin_probability", "spending_cut_probability", "mean_real_spending", "years_funded")},
                                     "median_final_real_wealth": v["final_real_wealth"][0.5], "p05_final_real_wealth": v["final_real_wealth"][0.05]} for k, v in results.items()],
                           "bands": {k: v["bands"] for k, v in results.items()}}
                elif action == "redeem":
                    cash = _number(body, "cash", 0.05, 0.0, 0.9)
                    weights = mix * (1.0 - cash)
                    if bundle.volume is not None:
                        dollars = (bundle.prices[list(mix.index)] * bundle.volume[list(mix.index)]).tail(60).median()
                        note = "Dollar volume is the median of the last 60 days in the data."
                    else:
                        dollars, note = pd.Series(1e8, index=mix.index), "The data has no volume; every asset is assumed to trade $100 million a day."
                    sigma = bundle.returns[list(mix.index)].tail(252).std()
                    aum, share, participation = _number(body, "aum", 1e9, 1e5, 1e13), _number(body, "redemption", 0.1, 0.001, 0.9), _number(body, "participation", 0.1, 0.01, 1.0)
                    table = redemption.compare_redemption_policies(weights, aum, share, dollars, sigma, policies=("pro_rata", "liquid", "cash"), cash=cash, participation=participation)
                    out = {**head, "cash": cash, "note": note, "rows": [{"policy": str(i), **{c: float(v) for c, v in row.items()}} for i, row in table.iterrows()],
                           "inputs": {"aum": aum, "redemption": share, "cash": cash, "participation": participation}}
                else:
                    if "DGS10" not in bundle.macro.columns or bundle.macro["DGS10"].dropna().empty:
                        raise ApiError("liability-driven investing needs the 10-year Treasury yield (DGS10), which this data does not have")
                    if not all(isinstance(body.get(k) or [], (list, tuple)) for k in ("hedge", "seeking")):
                        raise ApiError("hedge and seeking are lists of tickers")
                    hedge, seeking = [str(t).upper() for t in body.get("hedge") or []], [str(t).upper() for t in body.get("seeking") or []]
                    if not hedge or not seeking or any(t not in bundle.prices.columns for t in hedge + seeking):
                        raise ApiError("name at least one bond fund to hedge with and one return-seeking fund, from the tickers in the list")
                    years = _number(body, "liability_years", 25, 5, 60, integer=True)
                    liab = liabilities.Liability.level(100.0, years)
                    fr0 = _number(body, "funding_ratio", 0.85, 0.3, 3.0)
                    frames, rows = {}, []
                    for label, ratio in (("unhedged", 0.0), ("glide path", "glide"), ("fully hedged", 1.0)):
                        o = liabilities.simulate_ldi(bundle.prices, bundle.macro["DGS10"], liab, hedge, seeking, initial_funding_ratio=fr0, hedge_ratio=ratio, pay=False)
                        frames[label] = o["frame"]
                        rows.append({"plan": label, **o["summary"]})
                    first = next(iter(frames.values()))
                    out = {**head, "hedge": hedge, "seeking": seeking, "rows": rows, "dates": [str(d.date()) for d in first.index[::5]], "funding_ratio": {k: week(v["funding_ratio"]) for k, v in frames.items()},
                           "hedge_weight": {k: week(v["w_hedge"]) for k, v in frames.items()}, "inputs": {"funding_ratio": fr0, "liability_years": years, "payment": 100.0}}
            except (ValueError, KeyError) as error:
                raise ApiError(str(error.args[0] if isinstance(error, KeyError) and error.args else error)) from None
        out["universe"] = {"tickers": info["tickers"], "source": info.get("source"), "data_provenance": info.get("data_provenance")} if isinstance(info, dict) else None
        return clean(out)

    # ------------------------------------------------------------------------------------------------------ guides
    def docs_index(self) -> dict:
        docs = self.root / "docs"
        pinned = [{"slug": slug, "title": _title(docs / f), "group": "Start"} for slug, f in DOC_ROOT_FILES.items() if (docs / f).exists()]
        guides = []
        for path in sorted((docs / "techniques").glob("*.md")):
            if path.stem == "index":
                continue
            meta = _front(path)
            guides.append({"slug": f"technique-{path.stem}", "title": meta.get("title", path.stem), "group": "Technique guides", "difficulty": meta.get("difficulty", 3)})
        guides.sort(key=lambda g: (g["difficulty"], g["title"]))
        cards = [{"slug": f"strategy-{p.stem}", "title": p.stem, "group": "Strategy cards"} for p in sorted((docs / "strategies").glob("*.md")) if p.stem != "index"]
        return {"docs": pinned + guides + cards}

    def doc(self, slug: str) -> dict:
        if not SAFE_SLUG.match(slug):
            raise ApiError("unknown guide")
        docs = self.root / "docs"
        if slug in DOC_ROOT_FILES:
            path = docs / DOC_ROOT_FILES[slug]
        elif slug.startswith("technique-"):
            path = docs / "techniques" / f"{slug.removeprefix('technique-')}.md"
        elif slug.startswith("strategy-"):
            path = docs / "strategies" / f"{slug.removeprefix('strategy-')}.md"
        else:
            raise ApiError("unknown guide")
        if not path.is_file() or docs.resolve() not in path.resolve().parents:
            raise ApiError("unknown guide")
        text = path.read_text(encoding="utf-8")
        if text.startswith("---\n"):
            text = text.split("\n---\n", 1)[1] if "\n---\n" in text else text
        return {"slug": slug, "title": _title(path), "markdown": text}


def _number(body: dict, key: str, default, lo: float, hi: float, integer: bool = False) -> float:
    """A number from a request, with its default and its range; the message says which field is wrong."""
    raw = body.get(key, default)
    raw = default if raw is None or raw == "" else raw
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ApiError(f"{key.replace('_', ' ')} must be a number") from None
    if not math.isfinite(value) or not lo <= value <= hi:
        raise ApiError(f"{key.replace('_', ' ')} must be between {lo:g} and {hi:g}")
    return int(round(value)) if integer else value


def _choice(body: dict, key: str, default: str, allowed) -> str:
    value = body.get(key)
    value = default if value in (None, "") else str(value)
    if value not in allowed:
        raise ApiError(f"{key.replace('_', ' ')} must be one of {sorted(allowed)}")
    return value


def _front(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n") or "\n---\n" not in text:
        return {}
    try:
        return yaml.safe_load(text.split("\n---\n", 1)[0].removeprefix("---\n")) or {}
    except yaml.YAMLError:
        return {}


def _title(path: Path) -> str:
    meta = _front(path)
    if meta.get("title"):
        return str(meta["title"])
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return path.stem

