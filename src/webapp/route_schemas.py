"""Strict request keys for the legacy POST routes (S21.0.15, API consistency).

Until round 3 of the integration verification 34 POST routes (the original tabs: forecast, scenarios, regime, ML train/tune/search, fundamentals helpers, storage, ...) read the few settings they know from the
request body with ``body.get`` and ignored everything else, so a misspelt setting ran with the default and an object where a text was expected was not refused. The routes of the research labs refuse an unknown
key by name (``typed.only`` / ``alpha_ml_common``); this module gives the legacy routes the same rule WITHOUT touching each handler: the table below names the keys each route reads (taken from the handler, the
helpers it passes the body to, and the page that posts to it) and :func:`enforce_post_schemas` wraps the registered handler so that a body with another key is refused with a 400 that names the key and lists the
accepted ones. A ``kind`` that is not an accepted key of the route (these routes have none) is therefore refused too.

Handlers called directly from Python (``app.ml.train(body)``) are not wrapped; the HTTP layer, the job retry and the training resume go through ``Api.extra_post`` and are.
``tests/test_verify_integration_round2_api.py`` probes every registered POST route with an unknown field and a garbage ``kind`` and pins the lenient set to the empty list, so a new route cannot join silently.
"""

from __future__ import annotations

import functools

from .api import ApiError
from .typed import only

_SESSION = {"session"}                                                              # ``Api.with_request`` reads it from the body of any route that starts a job (the Strategy Lab's open research session)
_MODE = {"data_mode"}                                                               # ``app.js`` adds it to every request body of the options, futures and crypto tabs (observed-only by default); ``AssetApi._gated`` reads it
_DB = {"db"}                                                                        # ``FD.send`` adds the Fundamentals tab's database ("real" or "demo") to every request body
_UNIVERSE = {"classes", "start", "source", "refresh", "tickers", "session"}          # the pages' ``Q.universeBody()``


def _ml_keys() -> dict[str, set[str]]:
    from .ml_api import SPEC

    try:
        from ..mllab.gate import KEYS as gate_keys
    except ImportError:                                                             # the gate module owns its request keys; without it only the fixed ones apply
        gate_keys = ()
    sections = set(SPEC)
    exp = sections | {"model", "name", "notes", "seed", "study"} | _SESSION
    training = {"mode", "explain", "robustness", "grad_monitor", "checkpointing", "run_id", "profile", "force", "resume", "warm_start"} | set(gate_keys)
    search = {"kinds", "finalize", "n_random", "n_bayes", "generations", "population", "top_k", "idempotency_key", "selection", "robustness"} | set(gate_keys)
    tune = {"effort", "engine", "finalize", "method", "n_trials", "idempotency_key", "selection", "robustness"} | set(gate_keys)
    return {
        "/api/ml/dataset/build": {"dataset", "split", "name", "extra_targets"} | _SESSION,
        "/api/ml/train": exp | training,
        "/api/ml/search": exp | search | {"explain"},
        "/api/ml/tune": exp | tune | training,
        "/api/ml/features/study": exp | {"ablation", "ablate_groups", "explain"} | set(gate_keys),
        "/api/ml/simulate": exp | {"grid", "lookback_days", "explain"} | set(gate_keys),
    }


_FIXED: dict[str, set[str]] = {
    "/api/crypto/history/record": {"coin"} | _MODE,
    "/api/crypto/margin-schedules/refresh": {"symbol", "mode"} | _MODE,
    "/api/forecast/run": {"ticker", "methods", "horizon", "effort", "seed"} | _UNIVERSE,
    "/api/fund/coverage/backfill": {"security_ids", "quarters"} | _DB,
    "/api/fund/import/create": {"label", "note", "ticker", "security_id"} | _DB,
    "/api/fund/monitor": {"alpha_ids", "db"},
    "/api/fund/pit/export": _DB,
    "/api/fund/prices": {"db", "fx", "refresh", "security_ids", "start"} | _DB,
    "/api/fund/provider/test": {"db", "provider"},
    "/api/fund/sync/plan": {"db", "periods", "provider", "security_ids", "start_year"},
    "/api/futures/signals": {"data", "roots"} | _MODE | _SESSION,
    "/api/futures/strategy/backtest": {"strategy", "data", "roots", "frequency", "params", "lookback", "target_vol", "cost_bps"} | _MODE | _SESSION,
    "/api/health/export": {"dataset"},
    "/api/health/retry": {"dataset"} | _SESSION,
    "/api/health/validate": {"dataset"} | _SESSION,
    "/api/market/migrate": set(),
    "/api/options/historical-backtest": {"underlying", "structure", "dte", "every", "quantity", "commission"} | _MODE | _SESSION,
    "/api/options/strategy/backtest": {"strategy", "params", "timing", "days", "seed", "capital", "premium", "commission", "fill_fraction"} | _MODE | _SESSION,
    "/api/options/strategy/compare": {"strategies", "timing", "days", "seed", "capital", "premium", "commission", "fill_fraction"} | _MODE | _SESSION,
    "/api/rates/dynamic": {"source", "text", "lambda", "horizon", "test_days", "step", "unit", "seed"},
    "/api/regime/run": {"assets", "tickers", "model", "n_states", "min_train", "refit_every", "min_days"} | _UNIVERSE,
    "/api/research/session/create": {"name", "context"},
    "/api/scenarios/run": {"generators", "horizon", "n", "seed", "research_mode"} | _UNIVERSE,
    "/api/signals/settings": {"paper", "schedule", "webhook"},
    "/api/storage/backup": {"include_settings"},
    "/api/storage/cache/clear": {"kind"},
    "/api/training/preflight": {"arch", "profile", "amp", "batch_size", "blocks", "layers", "lookback", "max_rows", "n_features", "width", "workers"},
    "/api/training/prune": {"dry_run", "keep_days"},
}


def post_keys() -> dict[str, frozenset]:
    """Route -> the keys its body may hold (the table of this module)."""
    table = {**_FIXED, **_ml_keys()}
    return {path: frozenset(keys) for path, keys in table.items()}


def _strict(path: str, fn, allowed: frozenset):
    @functools.wraps(fn)
    def checked(body=None):
        if isinstance(body, dict):
            only(body, allowed, path)
            if "kind" in body and not isinstance(body["kind"], str):                  # the only accepted ``kind`` is the cache's (a name); a list or object is not coerced with str()
                raise ApiError("kind must be a text")
        elif body is not None:
            raise ApiError(f"{path} takes a JSON object")
        return fn(body) if body is not None else fn({})

    checked.__self__ = getattr(fn, "__self__", None)                                  # callers (tests) reach the API object through the registered handler, as with ``AssetApi._gated``
    checked.strict_keys = allowed                                                   # type: ignore[attr-defined]
    return checked


def enforce_post_schemas(app) -> None:
    """Wrap the registered handler of every route of the table (see the module docstring); a route that is not registered is an error (the table must not drift from the routes)."""
    for path, keys in post_keys().items():
        fn = app.extra_post.get(path)
        if fn is None:
            raise RuntimeError(f"route_schemas names {path}, which is not registered")
        app.extra_post[path] = _strict(path, fn, keys)
