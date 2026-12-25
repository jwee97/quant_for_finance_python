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

from ..forecast import causality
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
            date.fromisoformat(self.training_cutoff)
        except (TypeError, ValueError):
            raise FoundationRefusal("identity record: training_cutoff must be an ISO date (YYYY-MM-DD)") from None

    @property
    def cutoff(self) -> pd.Timestamp:
        return pd.Timestamp(self.training_cutoff)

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


def check_evaluation_window(record: IdentityRecord | None, first_origin) -> None:
    """Refuse an evaluation whose first origin precedes the training cutoff: the targets may lie inside the model's training data."""
    if record is None:
        raise FoundationRefusal("no identity record: contamination cannot be assessed")
    if pd.Timestamp(first_origin) < record.cutoff:
        raise FoundationRefusal(f"contamination: the first origin {pd.Timestamp(first_origin).date()} precedes the training cutoff {record.training_cutoff}; the model may have seen the targets ({record.contamination_note})")


@runtime_checkable
class FoundationBackend(Protocol):
    """A pluggable model. ``requires_weights`` backends read a local weights file and must be built only after ``verify_weights`` passed. ``output_kind`` is ``"samples"`` (``predict_samples``) or
    ``"quantiles"`` (``predict_quantiles``)."""

    backend_id: str
    context_length: int
    output_kind: str
    requires_weights: bool

    def predict_samples(self, context: np.ndarray, horizon: int, n: int, seed: int) -> np.ndarray: ...      # (n, horizon) next returns

    def predict_quantiles(self, context: np.ndarray, horizon: int, levels: tuple) -> np.ndarray: ...       # (horizon, len(levels)) quantiles of each next return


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
        m, sd = self._mean_path(context, horizon)
        return m[:, None] + sd * stats.norm.ppf(np.asarray(levels))[None, :]

    def predict_samples(self, context, horizon, n, seed):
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
        if not isinstance(backend, FoundationBackend):
            raise FoundationRefusal("the backend does not implement the FoundationBackend interface")
        if backend.output_kind not in ("samples", "quantiles") or int(backend.context_length) < 8:
            raise FoundationRefusal("backend: output_kind must be 'samples' or 'quantiles' and context_length at least 8")
        if backend.requires_weights:
            verify_weights(record, weights_path)                                   # refuse before the backend is ever used
        self.backend, self.record = backend, record
        self.backend_id = str(backend.backend_id)
        self.context_length = int(backend.context_length)
        self.output_kind = str(backend.output_kind)
        self.record_digest = record.digest() if record is not None else "none"
        self.evidence_class = "mechanism only" + (" (test double)" if not backend.requires_weights else "")
        self.promotion_eligible = False

    def _check_origin(self, h: History) -> None:
        if self.record is not None and h.index is not None:
            check_evaluation_window(self.record, h.index[-1])
        elif self.backend.requires_weights:
            raise FoundationRefusal("no identity record: refusing to forecast")

    def fit(self, h: History, horizons):
        self._check_origin(h)
        if len(h.r) < self.min_history:
            raise ForecastError(f"need at least {self.min_history} returns")
        return {"origin": None if h.index is None else h.index[-1]}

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
