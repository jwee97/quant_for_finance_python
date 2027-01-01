"""Foundation-model adapter behind the time-series protocol (Wave 4d, P29.1.01).

``FoundationForecaster`` implements ``forecast.base.Forecaster`` over a pluggable ``FoundationBackend`` (a Chronos / TimesFM style model: a context window of past returns in, quantiles or sample paths of
the next ``horizon`` returns out). This module contains NO model-hub access, NO download and NO network code, and no real backend: a real backend is a separate object that the owner supplies after the
steps below, and nothing in this repository or its tests loads pretrained weights.

Weights are refused unless BOTH hold: (1) an identity record exists (model name, version, SHA-256 of the weights file, training-data cutoff date, a written contamination note) and (2) the local weights
file's SHA-256 equals the recorded one. A forecast is refused when the origin precedes the recorded training cutoff (the model may have seen the targets): a model trained through date ``c`` can only be
evaluated at origins on or after ``c``. The evaluation window is checked as well: ``check_evaluation_window``.

Evidence class: MECHANISM ONLY. The only backend shipped is ``StubBackend``, a deterministic TEST DOUBLE (an AR(1) fit by moments with Gaussian quantiles); it is not a foundation model and results from it say
nothing about foundation models. No real foundation-model evaluation exists in this repository. Every forecast from this adapter is exploratory, unvalidated and never promotion eligible. The identity of a
run (``forecast.evaluate.model_identity``) includes the backend id, the context length, the output kind and the digest of the identity record.

What the owner must do to enable a real evaluation: (1) choose the model and record its identity (name, version, checksum of the weights file, training-data cutoff, contamination note) in a JSON record
BEFORE any download; (2) place the weights on local storage and let ``verify_weights`` pass; (3) supply a backend object implementing ``FoundationBackend`` that reads only that local file;
(4) choose evaluation origins on or after the cutoff; (5) register a task-family benchmark policy (docs/phase_ii/ts_forecast_policy_proposal.md). Packages alone authorise no evaluation.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from src.utils.numeric import checked_counts

from ..forecast import causality
from ..utils.timeparse import parse_time, refuse_naive_clock_text
from ..forecast.base import Forecast, Forecaster, ForecastError, History
from ..forecast.protocol import samples_from_quantiles

LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)


class FoundationRefusal(ForecastError):
    """Weights or an evaluation refused: missing or invalid identity record, checksum mismatch, or contamination."""


@dataclass(frozen=True)
class IdentityRecord:
    """What must be known about a foundation model before it may be run. ``checksum_sha256`` is the SHA-256 of the weights file."""
    model_name: str
    version: str
    checksum_sha256: str
    training_cutoff: str                  # ISO date: the last date of data the model was trained on (as stated by its provider)
    contamination_note: str

    def __post_init__(self):
        for k in ("model_name", "version", "contamination_note"):
            if not isinstance(getattr(self, k), str) or not getattr(self, k).strip():
                raise FoundationRefusal(f"identity record: {k} is required")
        if not isinstance(self.checksum_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", self.checksum_sha256):
            raise FoundationRefusal("identity record: checksum_sha256 must be 64 lowercase hex digits")
        try:
            cut = date.fromisoformat(self.training_cutoff)
        except (TypeError, ValueError):
            raise FoundationRefusal("identity record: training_cutoff must be an ISO date (YYYY-MM-DD)") from None
        if not date(1990, 1, 1) <= cut <= date(2100, 12, 31):
            raise FoundationRefusal("identity record: training_cutoff must lie between 1990-01-01 and 2100-12-31 (a plausibility range; a cutoff later than the evaluation origins makes every origin a contamination refusal)")

    @property
    def cutoff(self) -> pd.Timestamp:
        return parse_time(self.training_cutoff, "training_cutoff", FoundationRefusal)

    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def load_record(path) -> IdentityRecord:
    """Read an identity record from a local JSON file (unknown or missing fields refused)."""
    p = Path(path)
    if not p.is_file():
        raise FoundationRefusal(f"no identity record at {p}: record the model's identity, checksum and training cutoff before any use")
    try:
        d = json.loads(p.read_text())
    except ValueError as exc:
        raise FoundationRefusal(f"identity record is not valid JSON: {exc}") from None
    fields = {"model_name", "version", "checksum_sha256", "training_cutoff", "contamination_note"}
    if not isinstance(d, dict) or set(d) != fields:
        raise FoundationRefusal(f"identity record must have exactly the fields {sorted(fields)}")
    return IdentityRecord(**d)


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_weights(record: IdentityRecord | None, weights_path) -> None:
    """Refuse unless the record exists and the LOCAL weights file hashes to the recorded checksum. Reads the file only; never touches the network."""
    if record is None:
        raise FoundationRefusal("refusing to load weights: no identity record (model name and version, checksum, training cutoff, contamination note)")
    if weights_path is None or not Path(weights_path).is_file():
        raise FoundationRefusal("refusing to load weights: no local weights file at the given path")
    if file_sha256(weights_path) != record.checksum_sha256:
        raise FoundationRefusal("refusing to load weights: the file's SHA-256 differs from the recorded checksum")


def stat_key(weights_path) -> tuple:
    """(resolved path, size, mtime_ns, ctime_ns, inode, device) of the weights file: a replaced, retargeted, truncated or rewritten file changes it. The change time ``ctime_ns`` is set by the
    kernel on every write and on every ``utime`` call and cannot be set from user space, so an in-place rewrite that restores size, mtime and inode (``os.utime``) still moves it."""
    import os
    real = os.path.realpath(weights_path)
    st = os.stat(real)
    return (real, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_ino, st.st_dev)


def check_evaluation_window(record: IdentityRecord | None, first_origin) -> None:
    """Refuse an evaluation whose first origin precedes the training cutoff: the targets may lie inside the model's training data."""
    if record is None:
        raise FoundationRefusal("no identity record: contamination cannot be assessed")
    refuse_naive_clock_text(first_origin, "first_origin", FoundationRefusal)                  # a zone-less clock TEXT is refused; a naive Timestamp OBJECT is the engine clock (a History index)
    first_origin = parse_time(first_origin, "first_origin", FoundationRefusal)
    if first_origin < record.cutoff:
        raise FoundationRefusal(f"contamination: the first origin {first_origin.date()} precedes the training cutoff {record.training_cutoff}; the model may have seen the targets ({record.contamination_note})")


@runtime_checkable
class FoundationBackend(Protocol):
    """A pluggable model: DATA attributes ``backend_id`` (str), ``context_length`` (int), ``output_kind`` (``"samples"`` or ``"quantiles"``) and ``requires_weights`` (bool; a backend cannot opt out of the
    weights gate when a weights path is supplied or declared as ``weights_path``), and the method for its output kind, checked by ``FoundationForecaster``:

    * ``predict_samples(context, horizon, n, seed) -> (n, horizon)`` next returns (``output_kind == "samples"``);
    * ``predict_quantiles(context, horizon, levels) -> (horizon, len(levels))`` quantiles of each next return (``output_kind == "quantiles"``).

    Backends that need weights read a local weights file only, after ``verify_weights`` passed.
    """

    backend_id: str
    context_length: int
    output_kind: str
    requires_weights: bool


def _check_horizon(horizon) -> int:
    if isinstance(horizon, bool) or not isinstance(horizon, (int, np.integer)) or not 1 <= int(horizon) <= 10000:
        raise ValueError("horizon must be an integer between 1 and 10000")
    return int(horizon)


class StubBackend:
    """TEST DOUBLE, mechanism only: not a foundation model. A deterministic AR(1) fitted by moments to the context, with Gaussian quantiles or samples. Needs no weights and does no I/O."""

    backend_id = "stub_ar1_test_double"
    requires_weights = False

    def __init__(self, context_length: int = 128, output_kind: str = "quantiles"):
        if output_kind not in ("samples", "quantiles"):
            raise ValueError("output_kind is 'samples' or 'quantiles'")
        self.context_length, self.output_kind = int(context_length), output_kind

    def _moments(self, ctx):
        x = np.asarray(ctx, float)
        mu, sd = float(x.mean()), float(x.std()) + 1e-12
        phi = float(np.clip(np.corrcoef(x[1:], x[:-1])[0, 1], -0.95, 0.95)) if len(x) > 3 else 0.0
        return mu, sd, phi

    def _mean_path(self, ctx, horizon):
        mu, sd, phi = self._moments(ctx)
        m, last = [], float(np.asarray(ctx)[-1])
        for _ in range(horizon):
            last = mu + phi * (last - mu)
            m.append(last)
        return np.array(m), sd

    def predict_quantiles(self, context, horizon, levels):
        from scipy import stats
        horizon = _check_horizon(horizon)
        m, sd = self._mean_path(context, horizon)
        return m[:, None] + sd * stats.norm.ppf(np.asarray(levels))[None, :]

    def predict_samples(self, context, horizon, n, seed):
        horizon = _check_horizon(horizon)
        m, sd = self._mean_path(context, horizon)
        return m[None, :] + sd * np.random.default_rng(seed).standard_normal((n, horizon))


class FoundationForecaster(Forecaster):
    """A ``Forecaster`` over a ``FoundationBackend``. Causal by construction: ``predict`` passes the backend only the last ``context_length`` returns up to the origin."""

    name = "foundation"
    short = "Foundation-model adapter"
    label = "Foundation-model adapter (mechanism only; UNVALIDATED)"
    family = "Time series"
    text = "A pluggable pretrained-style model maps the recent return history (context window) to quantiles or sample paths of the next returns; paths are cumulated."
    assumes = "The backend's marginal forecasts are calibrated for daily returns; for a quantile backend, steps are drawn independently."
    fails = "No real foundation-model evaluation exists here; pretrained models may have seen the evaluation period (contamination); without a benchmark ladder the result is UNVALIDATED."
    min_history = 200
    window = 1000
    lookback = 1000
    heavy = False

    def __init__(self, backend: FoundationBackend, record: IdentityRecord | None = None, weights_path=None):
        if not isinstance(backend, FoundationBackend) or not callable(getattr(backend, "predict_samples" if getattr(backend, "output_kind", None) == "samples" else "predict_quantiles", None)):
            raise FoundationRefusal("the backend does not implement the FoundationBackend interface (data attributes and the method of its output kind)")
        if backend.output_kind not in ("samples", "quantiles") or int(backend.context_length) < 8:
            raise FoundationRefusal("backend: output_kind must be 'samples' or 'quantiles' and context_length at least 8")
        declared = getattr(backend, "weights_path", None)
        weights_path = weights_path if weights_path is not None else declared
        # a backend cannot opt out of the weights gate: it is required when the backend says so, when a weights path is supplied, or when the backend itself declares a weights path
        self._needs_weights = bool(backend.requires_weights) or weights_path is not None
        self.record = record
        self._weights_path, self._verified_key = weights_path, None
        if self._needs_weights:
            self._check_weights()                                                  # refuse before the backend is ever used
        self.backend = backend
        self.backend_id = str(backend.backend_id)
        self.context_length = int(backend.context_length)
        self.output_kind = str(backend.output_kind)
        self.record_digest = record.digest() if record is not None else "none"
        self.evidence_class = "mechanism only" + (" (test double)" if not self._needs_weights else "")
        self.promotion_eligible = False

    def _check_weights(self) -> None:
        """Verify the weights file against the identity record. Called at construction AND at every fit and predict before use. The SHA-256 is cached against the file's (resolved path, size, mtime_ns, inode,
        device): while that key is unchanged the cached verdict stands, as soon as it changes (replaced file, retargeted symlink, truncation, rewrite) the file is hashed again and a mismatch refuses.
        The change time defeats an in-place rewrite that restores size and mtime with ``os.utime``. Residual: a writer that also sets the system clock back, or that swaps the file between the check and the backend's own read, is not detected by a stat key (a held descriptor would not help: the backend opens the path itself)."""
        record = self.record
        key = None
        try:
            key = stat_key(self._weights_path) if self._weights_path is not None else None
        except OSError:
            key = None
        if key is not None and key == self._verified_key and record is not None:
            return
        self._verified_key = None
        verify_weights(record, self._weights_path)
        self._verified_key = stat_key(self._weights_path)

    def _check_origin(self, h: History) -> None:
        if self._needs_weights:
            self._check_weights()
        if self.record is not None and h.index is not None:
            check_evaluation_window(self.record, h.index[-1])
        elif self._needs_weights:
            raise FoundationRefusal("no identity record: refusing to forecast")

    def fit(self, h: History, horizons):
        self._check_origin(h)
        if len(h.r) < self.min_history:
            raise ForecastError(f"need at least {self.min_history} returns")
        return {"origin": None if h.index is None else h.index[-1]}

    @checked_counts(positive=('horizons', 'n'), whole=('horizons', 'n'))
    def predict(self, state, h: History, horizons, n, rng):
        self._check_origin(h)
        steps = max(horizons)
        ctx = np.asarray(h.r, float)[-self.context_length:]
        if ctx.size < 8 or not np.isfinite(ctx).all():
            raise ForecastError("the context window needs at least 8 finite returns")
        n = int(n)
        if self.output_kind == "samples":
            out = np.asarray(self.backend.predict_samples(ctx, steps, n, int(rng.integers(0, 2 ** 31 - 1))), float)
        else:
            q = np.asarray(self.backend.predict_quantiles(ctx, steps, LEVELS), float)
            if q.shape != (steps, len(LEVELS)):
                raise ForecastError("the backend returned quantiles of the wrong shape")
            out = np.column_stack([samples_from_quantiles(LEVELS, q[s], n, int(rng.integers(0, 2 ** 31 - 1))) for s in range(steps)])
        if out.shape != (n, steps) or not np.isfinite(out).all():
            raise ForecastError("the backend returned non-finite or wrongly shaped samples")
        return Forecast(np.cumsum(out, axis=1), {"backend": self.backend_id, "context_length": self.context_length, "evidence": self.evidence_class})


causality.register("foundation_stub", lambda panel: FoundationForecaster(StubBackend(128, "quantiles")), FoundationForecaster)
