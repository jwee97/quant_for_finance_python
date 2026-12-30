"""Standardised research contracts: the typed vocabulary that carries a result from data to realised outcome without losing what it depends on.

DataSnapshot -> FeatureSet -> MarketState -> AlphaForecast / DistributionForecast / RiskForecast -> ResearchEvidence -> PortfolioDecision -> ExecutionPlan -> RealisedOutcome, plus ModelArtifact and
ExperimentManifest. These are **not new stores**: the platform already keeps the records (the ML registry's experiment reports, the prospective ledger's commitments and settlements, the provenance
digests, the envelopes of the API). The contracts are validated, immutable views of those records, with adapters, so that every consumer can rely on the same fields and the same time-integrity rules:

* a quantity used at decision time ``as_of`` must have been *available* by ``as_of`` (``observed_through <= available_through <= as_of``);
* a feature's ``known_at`` may not be after the decision it feeds;
* a regime probability used for a decision must be **filtered** (real time); a smoothed one is for retrospective analysis only;
* a model whose fit used data up to ``fit_cutoff`` cannot forecast a date at or before it;
* an outcome cannot be realised before the forecast horizon has elapsed;
* every forecast carries its horizon, timestamp, uncertainty (or an explicit statement that none was estimated), model version, provenance and assumptions;
* evidence is labelled simulated, historical, replicated or prospective, and carries the assumptions under which it holds.

Validation raises :class:`ContractError` naming the field and the rule. Nothing here computes a financial quantity.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping

import numpy as np
import pandas as pd

from ..utils import timeparse as _tp
from ..utils.timeparse import NUMERIC_TIME_MESSAGE, RELATIVE_TIME_WORDS, is_numeric_time  # noqa: F401  (re-exported: the shared primitive lives in utils.timeparse)

SOURCES = ("platform", "user_file", "downloaded", "simulated", "mixed", "unavailable")      # the same vocabulary as assets.common.SOURCES
EVIDENCE_KINDS = ("simulated", "historical", "replicated", "prospective")
PROBABILITY_KINDS = ("filtered", "smoothed")
FILL_CONVENTIONS = ("next_open", "next_close", "vwap_window", "twap_window", "limit_queue", "same_close_assumed")
UNCERTAINTY_STATUS = ("estimated", "not_estimated")
SCALES = ("decimal", "percent", "bps")                                   # how a return-like number is written: 0.01 | 1.0 | 100.0 for one percent (see research.units)
_SCALE_FACTOR = {"decimal": 1.0, "percent": 1e-2, "bps": 1e-4}
SCALE_FREE_UNITS = ("rank_score", "probability_up")


class ContractError(ValueError):
    """A record that breaks the contract it claims to satisfy."""


def ts(x, name: str = "timestamp") -> pd.Timestamp:
    """A naive-UTC timestamp through the shared primitive (:func:`src.utils.timeparse.parse_time`): numbers, booleans and 'now'-like words are refused with a :class:`ContractError`."""
    return _tp.parse_time(x, name, ContractError)


def time_index(idx, name: str = "index") -> pd.DatetimeIndex:
    """An index/column of times as a DatetimeIndex; numbers (yyyymmdd) are refused (see :func:`src.utils.timeparse.time_index`)."""
    return _tp.time_index(idx, name, ContractError)


def _gate_clock(v, label: str) -> None:
    """The strict instant gate of the contracts: a time OF DAY without a zone is not an instant (a Tokyo 20:00 stamped as UTC would pass a look-ahead check it should fail). A zone-less MIDNIGHT is the date
    itself (what a date serialises to) and a date-only text is a date: both unchanged."""
    if v is None:
        return
    try:
        _tp.refuse_naive_clock_time(v, label, ContractError)
    except ContractError:
        t = None
        try:
            t = _tp.parse_time(v, label, ContractError)
        except (ContractError, ValueError):
            pass
        if t is None or t.tzinfo is not None or t != t.normalize() or isinstance(v, (int, float)):
            raise


def _gate_as_of(v, label: str) -> None:
    """The decision-time field ``as_of`` of every contract: the one place a zone-less clock time would be read as UTC against a look-ahead comparison (the same strict gate as the availability stamps)."""
    _gate_clock(v, label)


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise ContractError(message)


def _finite(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_, str)):                         # True is not 1 and "0.01" is not a number: a unit or type mistake must not pass as a value
        raise ContractError(f"{name} must be a number, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ContractError(f"{name} must be a number, got {x!r}") from None
    except OverflowError:
        raise ContractError(f"{name} is too large to be a finite number") from None
    _need(math.isfinite(v), f"{name} must be finite")
    return v


def _scalar_map(m: Mapping, name: str) -> None:
    """Every value of a statistic / constraint / metric map is a finite number (a flag is allowed): a string, list or nested map stored as a 'statistic' is a unit or type mistake echoed back as valid."""
    for k, v in m.items():
        if v is None or isinstance(v, (bool, np.bool_)):
            continue
        _finite(v, f"{name}[{k!r}]")


def _ident(x: Any, name: str) -> str:
    """An identifier field is a non-empty string: ``5``, ``3.5`` or ``['A']`` are not identifiers and must not be echoed back as valid."""
    if not isinstance(x, str) or not x.strip():
        raise ContractError(f"{name} must be a non-empty string, got {x!r}")
    return x


def _nonblank(x: Any) -> bool:
    return isinstance(x, str) and bool(x.strip())


# Field kinds of every contract. ``_typecheck`` runs first in each ``__post_init__`` so that a wrong TYPE (a list as a claim, an int as a dataset key, a string as a mapping) is refused instead of echoed back as a valid
# record; the value rules follow in the constructor. ``tests/test_verify_section5_round2_*`` introspect this table: a contract field missing from it fails the suite, so a new field cannot skip type checking.
#   ident: non-blank str | text: str (may be empty) | time / time?: timestamp (never a number) / or None | num / num?: finite-checked later, but a real number (no bool/str) / or None
#   int: integer (no bool) | map / map?: Mapping / or None | seq: list or tuple | strs: sequence of str | bool | prov: Provenance | enum: str (membership checked by the rule)
FIELD_KINDS: dict[str, dict[str, str]] = {
    "Provenance": {"source": "enum", "dataset_key": "text", "content_hash": "text", "observed_through": "time?", "available_through": "time?", "lineage": "strs", "label": "text"},
    "DataSnapshot": {"snapshot_id": "ident", "as_of": "time", "universe": "strs", "fields": "strs", "provenance": "prov", "quality": "map", "assumptions": "strs"},
    "FeatureSet": {"feature_set_id": "ident", "snapshot_id": "ident", "as_of": "time", "known_at": "map", "feature_hash": "text", "leakage_checked": "bool", "assumptions": "strs"},
    "MarketState": {"as_of": "time", "regime_probabilities": "map", "probability_kind": "enum", "intended_use": "enum", "model_version": "text", "assumptions": "strs"},
    "AlphaForecast": {"asset": "ident", "as_of": "time", "horizon_days": "num", "value": "num", "unit": "enum", "model_version": "ident", "provenance": "prov", "uncertainty_status": "enum", "uncertainty_sd": "num?",
                      "quantiles": "map?", "assumptions": "strs", "scale": "enum"},
    "DistributionForecast": {"asset": "ident", "as_of": "time", "horizon_days": "num", "model_version": "ident", "provenance": "prov", "levels": "seq", "values": "seq", "samples": "seq", "calibration": "map",
                             "assumptions": "strs", "scale": "enum"},
    "RiskForecast": {"as_of": "time", "horizon_days": "num", "volatility": "num", "model_version": "ident", "provenance": "prov", "covariance_hash": "text", "var": "map", "es": "map", "assumptions": "strs", "scale": "enum"},
    "ResearchEvidence": {"claim": "ident", "kind": "enum", "method": "ident", "statistic": "map", "assumptions": "strs", "n_observations": "int", "as_of": "time", "provenance": "prov", "limitations": "strs"},
    "PortfolioDecision": {"decision_id": "ident", "as_of": "time", "weights": "map", "objective": "ident", "solver_status": "enum", "constraints": "map", "forecast_ids": "strs", "assumed_cost_bps": "num?",
                          "assumptions": "strs", "currency": "text", "notional": "num?"},
    "ExecutionPlan": {"plan_id": "ident", "decision_id": "ident", "decision_time": "time", "first_fill_time": "time", "fill_convention": "enum", "orders": "seq", "assumed_costs": "map", "simulated_assumptions": "strs",
                      "currency": "text"},
    "RealisedOutcome": {"outcome_id": "ident", "subject_id": "ident", "realised_at": "time", "outcomes": "map", "vintage": "enum"},
    "ModelArtifact": {"artifact_id": "ident", "kind": "ident", "version": "ident", "fit_cutoff": "time", "config_hash": "ident", "artifact_hash": "text", "metrics": "map"},
    "ExperimentManifest": {"experiment_id": "ident", "config_hash": "ident", "dataset_key": "ident", "created": "time", "evidence_kind": "enum", "provenance": "prov", "parent": "text", "code_hash": "text",
                           "segments": "map", "holdout_status": "text", "warnings": "strs"},
}


def _typecheck(obj) -> None:
    """Refuse a field of the wrong type (see ``FIELD_KINDS``) before any value rule runs."""
    from collections.abc import Sequence

    cls = type(obj).__name__
    for name, kind in FIELD_KINDS[cls].items():
        v = getattr(obj, name)
        label = f"{cls}.{name}"
        optional = kind.endswith("?")
        k = kind.rstrip("?")
        if v is None:
            _need(optional, f"{label} is required (got None)")
            continue
        if k == "ident":
            _ident(v, label)
        elif k in ("text", "enum"):
            _need(isinstance(v, str), f"{label} must be a string, got {v!r}")
        elif k == "time":
            if name == "as_of":
                _gate_as_of(v, label)
            ts(v, label)
        elif k == "num":
            _need(not isinstance(v, (bool, str)) and isinstance(v, (int, float, np.number)), f"{label} must be a number, got {v!r}")
        elif k == "int":
            _need(not isinstance(v, bool) and isinstance(v, (int, np.integer)), f"{label} must be an integer, got {v!r}")
        elif k == "bool":
            _need(isinstance(v, (bool, np.bool_)), f"{label} must be true or false, got {v!r}")
        elif k == "map":
            _need(isinstance(v, Mapping), f"{label} must be a mapping, got {type(v).__name__}")
        elif k in ("seq", "strs"):
            _need(isinstance(v, (list, tuple, np.ndarray, pd.Index)) or (isinstance(v, Sequence) and not isinstance(v, (str, bytes))), f"{label} must be a list or tuple, got {type(v).__name__}")
            if k == "strs":
                _need(all(isinstance(x, str) for x in v), f"{label} must contain only strings")
        elif k == "prov":
            _need(isinstance(v, Provenance), f"{label} must be a Provenance")


def _assumed(obj) -> None:
    """MASTER_SPEC 5.2: every forecast carries its assumptions. A non-empty tuple of non-blank strings is required whatever the source (a simulated forecast has assumptions too: the generator, the horizon convention,
    the scale). No default text is supplied: a placeholder naming the producer would pass the rule while saying nothing, so the caller states the assumptions."""
    a = _tup(obj.assumptions)
    object.__setattr__(obj, "assumptions", a)
    _need(len(a) > 0 and all(_nonblank(x) for x in a),
          f"{type(obj).__name__}: a forecast carries its assumptions: give a non-empty list of non-blank strings stating what the forecast takes for granted (model class, distributional form, scale, data treatment)")


REAL_SOURCES = ("platform", "user_file", "downloaded", "mixed")


def _identified(prov: "Provenance", who: str) -> None:
    """A forecast from real data must be traceable to it: at least a content hash, a dataset key, a lineage or the observation/availability times. ``simulated`` and ``unavailable``
    sources need none (nothing real to identify)."""
    if prov.source in REAL_SOURCES:
        _need(bool(_nonblank(prov.content_hash) or _nonblank(prov.dataset_key) or any(_nonblank(x) for x in prov.lineage) or prov.observed_through is not None or prov.available_through is not None),
              f"{who}: provenance.source={prov.source!r} but nothing identifies the data (no content_hash, dataset_key, lineage, observed_through or available_through): a forecast carries its data provenance")


def _tup(x) -> tuple:
    return tuple(x) if not isinstance(x, tuple) else x


@dataclass(frozen=True)
class Provenance:
    """Where a record's inputs came from and when they were known."""

    source: str
    dataset_key: str = ""
    content_hash: str = ""
    observed_through: Any = None
    available_through: Any = None
    lineage: tuple = ()
    label: str = ""

    def __post_init__(self):
        _typecheck(self)
        _need(self.source in SOURCES, f"provenance.source must be one of {SOURCES}, got {self.source!r}")
        for _n in ("observed_through", "available_through"):                  # the availability stamps pass the same strict gate as every store (a zone-less clock time has no instant)
            _gate_clock(getattr(self, _n), f"provenance.{_n}")
        if self.observed_through is not None and self.available_through is not None:
            _need(ts(self.observed_through, "observed_through") <= ts(self.available_through, "available_through"),
                  "observed_through must not be after available_through: data cannot be available before it was observed")
        object.__setattr__(self, "lineage", _tup(self.lineage))


@dataclass(frozen=True)
class DataSnapshot:
    """An immutable view of data as known at ``as_of``."""

    snapshot_id: str
    as_of: Any
    universe: tuple
    fields: tuple
    provenance: Provenance
    quality: Mapping = field(default_factory=dict)
    assumptions: tuple = ()

    def __post_init__(self):
        _typecheck(self)
        _need(len(self.universe) > 0 and len(self.fields) > 0, "a snapshot names its universe and its fields")
        a = ts(self.as_of, "as_of")
        if self.provenance.available_through is not None:
            _need(ts(self.provenance.available_through, "available_through") <= a, "snapshot as_of is before the data it contains became available: look-ahead")
        _need(_nonblank(self.provenance.content_hash) or self.provenance.source in ("simulated", "unavailable"), "a snapshot of real data carries a content hash (immutability)")
        object.__setattr__(self, "universe", _tup(self.universe))
        object.__setattr__(self, "fields", _tup(self.fields))
        object.__setattr__(self, "assumptions", _tup(self.assumptions))


@dataclass(frozen=True)
class FeatureSet:
    """Named features built from one snapshot, each with the time it became known."""

    feature_set_id: str
    snapshot_id: str
    as_of: Any
    known_at: Mapping
    feature_hash: str = ""
    leakage_checked: bool = False
    assumptions: tuple = ()

    def __post_init__(self):
        _typecheck(self)
        _need(bool(self.known_at), "a feature set names its features")
        a = ts(self.as_of, "as_of")
        late = sorted(k for k, v in self.known_at.items() if ts(v, f"known_at[{k}]") > a)
        _need(not late, f"features known after the decision time (look-ahead): {late}")
        object.__setattr__(self, "assumptions", _tup(self.assumptions))


@dataclass(frozen=True)
class MarketState:
    """A regime/state estimate at ``as_of``. ``probability_kind`` says whether it was available in real time."""

    as_of: Any
    regime_probabilities: Mapping
    probability_kind: str
    intended_use: str = "decision"
    model_version: str = ""
    assumptions: tuple = ()

    def __post_init__(self):
        _typecheck(self)
        _need(self.probability_kind in PROBABILITY_KINDS, f"probability_kind must be one of {PROBABILITY_KINDS}")
        _need(self.intended_use in ("decision", "retrospective"), "intended_use must be 'decision' or 'retrospective'")
        _need(not (self.probability_kind == "smoothed" and self.intended_use == "decision"),
              "a smoothed regime probability uses data after as_of and cannot be used for a decision; use the filtered probability")
        p = [_finite(v, f"regime_probabilities[{k}]") for k, v in self.regime_probabilities.items()]
        _need(len(p) >= 1 and all(0.0 <= v <= 1.0 for v in p) and abs(sum(p) - 1.0) < 1e-6, "regime probabilities lie in [0, 1] and sum to one")


@dataclass(frozen=True)
class AlphaForecast:
    """A forecast of an asset's return over ``horizon_days`` made at ``as_of``."""

    asset: str
    as_of: Any
    horizon_days: float
    value: float
    unit: str
    model_version: str
    provenance: Provenance
    uncertainty_status: str = "estimated"
    uncertainty_sd: float | None = None
    quantiles: Mapping | None = None
    assumptions: tuple = ()
    scale: str = "decimal"

    def __post_init__(self):
        _typecheck(self)
        _identified(self.provenance, "AlphaForecast")
        _need(self.scale in SCALES, f"scale must be one of {SCALES}: a return of 1 may mean 1% or 100%")
        _need(not (self.unit in SCALE_FREE_UNITS and self.scale != "decimal"), f"unit {self.unit!r} has no percent/bps scale; leave scale='decimal'")
        a = ts(self.as_of, "as_of")
        _need(_finite(self.horizon_days, "horizon_days") > 0, "horizon_days must be positive")
        _finite(self.value, "value")
        _need(self.unit in ("simple_return", "log_return", "excess_return", "rank_score", "probability_up"), "unit must name what the number means")
        _need(self.uncertainty_status in UNCERTAINTY_STATUS, f"uncertainty_status must be one of {UNCERTAINTY_STATUS}")
        if self.uncertainty_status == "estimated":
            _need(self.uncertainty_sd is not None or self.quantiles, "an estimated uncertainty needs uncertainty_sd or quantiles; say uncertainty_status='not_estimated' if there is none")
            if self.uncertainty_sd is not None:
                _need(_finite(self.uncertainty_sd, "uncertainty_sd") >= 0, "uncertainty_sd must be non-negative")
        elif self.uncertainty_sd is not None or self.quantiles:
            raise ContractError("uncertainty_status='not_estimated' but an uncertainty was given")
        if self.provenance.available_through is not None:
            _need(ts(self.provenance.available_through, "available_through") <= a, "forecast as_of is before its inputs were available: look-ahead")
        object.__setattr__(self, "assumptions", _tup(self.assumptions))
        _assumed(self)                                              # last: a record with a specific defect reports that defect first

    @property
    def target_time(self) -> pd.Timestamp:
        return ts(self.as_of) + pd.Timedelta(days=float(self.horizon_days))

    @property
    def value_decimal(self) -> float:
        """The forecast as a decimal fraction (the platform's internal convention); ``value`` and ``uncertainty_sd`` are in ``scale``."""
        return float(self.value) * (1.0 if self.unit in SCALE_FREE_UNITS else _SCALE_FACTOR[self.scale])


@dataclass(frozen=True)
class DistributionForecast:
    """A predictive distribution given by quantiles (levels increasing, values non-decreasing) or by samples."""

    asset: str
    as_of: Any
    horizon_days: float
    model_version: str
    provenance: Provenance
    levels: tuple = ()
    values: tuple = ()
    samples: tuple = ()
    calibration: Mapping = field(default_factory=dict)
    assumptions: tuple = ()
    scale: str = "decimal"

    def __post_init__(self):
        _typecheck(self)
        _identified(self.provenance, "DistributionForecast")
        _need(self.scale in SCALES, f"scale must be one of {SCALES}")
        _need(_finite(self.horizon_days, "horizon_days") > 0, "horizon_days > 0 is required")
        lv, vals, sm = _tup(self.levels), _tup(self.values), _tup(self.samples)
        _need(bool(sm) != bool(lv), "give either quantiles (levels and values) or samples")
        if lv:
            _need(len(lv) == len(vals) and len(lv) >= 2, "levels and values must have the same length (at least 2)")
            _need(all(0.0 < _finite(q, "level") < 1.0 for q in lv) and all(b > a for a, b in zip(lv, lv[1:])), "quantile levels lie in (0, 1) and strictly increase")
            _need(all(math.isfinite(_finite(v, "value")) for v in vals) and all(b >= a for a, b in zip(vals, vals[1:])), "quantile values must be finite and must not decrease: crossing quantiles are an invalid distribution")
        else:
            _need(len(sm) >= 10 and all(math.isfinite(float(v)) for v in sm), "samples must be at least 10 finite numbers")
        object.__setattr__(self, "levels", lv)
        object.__setattr__(self, "values", vals)
        object.__setattr__(self, "samples", sm)
        object.__setattr__(self, "assumptions", _tup(self.assumptions))
        _assumed(self)


@dataclass(frozen=True)
class RiskForecast:
    """A forecast of risk over a horizon: volatility, VaR and ES at stated levels, and the covariance estimate they come from."""

    as_of: Any
    horizon_days: float
    volatility: float
    model_version: str
    provenance: Provenance
    covariance_hash: str = ""
    var: Mapping = field(default_factory=dict)
    es: Mapping = field(default_factory=dict)
    assumptions: tuple = ()
    scale: str = "decimal"

    def __post_init__(self):
        _typecheck(self)
        _need(self.scale in SCALES, f"scale must be one of {SCALES}: volatility, VaR and ES are written in this scale")
        _identified(self.provenance, "RiskForecast")
        _need(_finite(self.horizon_days, "horizon_days") > 0 and _finite(self.volatility, "volatility") >= 0, "horizon_days > 0 and volatility >= 0 are required")
        for lvl, v in self.var.items():
            _need(0.5 < _finite(lvl, "level") < 1.0 and _finite(v, "VaR") >= 0, "VaR levels lie in (0.5, 1) and VaR is a non-negative loss")
        for lvl, e in self.es.items():
            _need(lvl in self.var, f"an ES at level {lvl} needs the VaR at that level")
            _need(_finite(e, "ES") >= self.var[lvl] - 1e-12, f"ES at {lvl} must be at least the VaR at {lvl}")
        _assumed(self)


@dataclass(frozen=True)
class ResearchEvidence:
    """A claim with the kind of evidence behind it and the assumptions under which it holds."""

    claim: str
    kind: str
    method: str
    statistic: Mapping
    assumptions: tuple
    n_observations: int
    as_of: Any
    provenance: Provenance
    limitations: tuple = ()

    def __post_init__(self):
        _typecheck(self)
        _need(self.kind in EVIDENCE_KINDS, f"kind must be one of {EVIDENCE_KINDS}")
        _scalar_map(self.statistic, "statistic")
        _need(len(_tup(self.assumptions)) > 0, "evidence states the assumptions under which it holds")
        _need(int(self.n_observations) >= 0, "n_observations must be non-negative")
        _need(not (self.kind == "prospective" and self.provenance.source == "simulated"), "simulated data cannot be prospective evidence")
        object.__setattr__(self, "assumptions", _tup(self.assumptions))
        object.__setattr__(self, "limitations", _tup(self.limitations))


@dataclass(frozen=True)
class PortfolioDecision:
    """Target weights decided at ``as_of`` from named forecasts, with the constraints and solver outcome."""

    decision_id: str
    as_of: Any
    weights: Mapping
    objective: str
    solver_status: str
    constraints: Mapping = field(default_factory=dict)
    forecast_ids: tuple = ()
    assumed_cost_bps: float | None = None
    assumptions: tuple = ()
    currency: str = ""
    notional: float | None = None

    def __post_init__(self):
        _typecheck(self)
        _need((self.notional is None) == (not self.currency), "a notional is a money amount: give notional and its currency together (weights are dimensionless fractions of it)")
        if self.currency:
            from .units import UnitError, check_currency

            try:
                check_currency(self.currency)
            except UnitError as error:
                raise ContractError(str(error)) from None
            _need(_finite(self.notional, "notional") > 0, "notional must be positive")
        ts(self.as_of, "as_of")
        w = {k: _finite(v, f"weight[{k}]") for k, v in self.weights.items()}
        _need(len(w) > 0, "a decision has weights")
        _need(self.solver_status in ("optimal", "feasible", "fallback", "infeasible", "not_applicable"), "solver_status must say what happened")
        c = self.constraints
        _scalar_map(c, "constraints")
        if self.solver_status in ("optimal", "feasible"):
            if c.get("long_only"):
                _need(all(v >= -1e-9 for v in w.values()), "weights break the long-only constraint")
            if "max_weight" in c:
                _need(all(abs(v) <= float(c["max_weight"]) + 1e-9 for v in w.values()), "weights break the maximum-weight constraint")
            if "max_gross" in c:
                _need(sum(abs(v) for v in w.values()) <= float(c["max_gross"]) + 1e-9, "weights break the gross-exposure constraint")
            if c.get("fully_invested"):
                _need(abs(sum(w.values()) - 1.0) < 1e-6, "weights are not fully invested")
        object.__setattr__(self, "forecast_ids", _tup(self.forecast_ids))
        object.__setattr__(self, "assumptions", _tup(self.assumptions))


@dataclass(frozen=True)
class ExecutionPlan:
    """How a decision is to be traded. The fill-price convention is explicit: a signal is not assumed to execute at the close that generated it."""

    plan_id: str
    decision_id: str
    decision_time: Any
    first_fill_time: Any
    fill_convention: str
    orders: tuple
    assumed_costs: Mapping = field(default_factory=dict)
    simulated_assumptions: tuple = ()
    currency: str = ""

    def __post_init__(self):
        _typecheck(self)
        if self.currency:
            from .units import UnitError, check_currency

            try:
                check_currency(self.currency)
            except UnitError as error:
                raise ContractError(str(error)) from None
        _need(self.fill_convention in FILL_CONVENTIONS, f"fill_convention must be one of {FILL_CONVENTIONS}")
        d, f = ts(self.decision_time, "decision_time"), ts(self.first_fill_time, "first_fill_time")
        _need(f >= d, "the first fill cannot precede the decision")
        if self.fill_convention != "same_close_assumed":
            _need(f > d, f"fill convention {self.fill_convention!r} executes after the decision time, but first_fill_time equals decision_time")
        else:
            _need(any("same close" in a.lower() or "same-close" in a.lower() for a in self.simulated_assumptions), "a same-close fill is an optimistic simulation assumption and must be listed in simulated_assumptions")
        _need(len(self.orders) >= 0, "orders must be a sequence")
        object.__setattr__(self, "orders", _tup(self.orders))
        object.__setattr__(self, "simulated_assumptions", _tup(self.simulated_assumptions))


@dataclass(frozen=True)
class RealisedOutcome:
    """What happened for a decision or forecast, with the vintage of the data (first observed or revised)."""

    outcome_id: str
    subject_id: str
    realised_at: Any
    outcomes: Mapping
    vintage: str = "first"

    def __post_init__(self):
        _typecheck(self)
        _need(len(self.outcomes) > 0, "outcomes are finite numbers")
        for k, v in self.outcomes.items():
            _finite(v, f"outcomes[{k!r}]")                                  # a string such as '0.1' is not a number
        _need(self.vintage in ("first", "revised"), "vintage is 'first' or 'revised'")

    def check_after(self, forecast: AlphaForecast) -> None:
        """An outcome cannot be realised before the forecast's horizon has elapsed."""
        _need(ts(self.realised_at) >= forecast.target_time, f"outcome realised at {self.realised_at} is before the forecast target time {forecast.target_time}: the label is not yet observable")


@dataclass(frozen=True)
class ModelArtifact:
    """A fitted model: its version, the last day of data it saw, and hashes that identify it."""

    artifact_id: str
    kind: str
    version: str
    fit_cutoff: Any
    config_hash: str
    artifact_hash: str = ""
    metrics: Mapping = field(default_factory=dict)

    def __post_init__(self):
        _typecheck(self)
        _scalar_map(self.metrics, "metrics")

    @property
    def cutoff_exclusive(self) -> pd.Timestamp:
        """The first instant a forecast may be stamped. ``fit_cutoff`` is "the last day of data the fit used": a date-only (midnight) cutoff means that whole day, including its close, was used,
        so the first allowed forecast time is the start of the NEXT day. A cutoff with an explicit time of day (not midnight) is that instant, and a forecast must be strictly after it. To state
        a midnight instant exactly, give the cutoff one microsecond earlier or use the previous day plus an explicit time."""
        c = ts(self.fit_cutoff)
        return c.normalize() + pd.Timedelta(days=1) if c == c.normalize() else c + pd.Timedelta(microseconds=1)

    def check_can_forecast(self, forecast: AlphaForecast) -> None:
        _need(ts(forecast.as_of) >= self.cutoff_exclusive, f"model fit used data through {self.fit_cutoff} (a date-only cutoff includes that whole day); it cannot make a forecast as of {forecast.as_of}, which is not after it (first allowed time {self.cutoff_exclusive})")
        _need(forecast.model_version == self.version, f"forecast model_version {forecast.model_version!r} is not this artifact's version {self.version!r}")


@dataclass(frozen=True)
class ExperimentManifest:
    """The identity and lineage of an experiment: what configuration, data and code produced it, and what kind of evidence it is."""

    experiment_id: str
    config_hash: str
    dataset_key: str
    created: Any
    evidence_kind: str
    provenance: Provenance
    parent: str = ""
    code_hash: str = ""
    segments: Mapping = field(default_factory=dict)
    holdout_status: str = ""
    warnings: tuple = ()

    def __post_init__(self):
        _typecheck(self)
        _need(self.evidence_kind in EVIDENCE_KINDS, f"evidence_kind must be one of {EVIDENCE_KINDS}")
        object.__setattr__(self, "warnings", _tup(self.warnings))


CONTRACTS: dict[str, type] = {c.__name__: c for c in (Provenance, DataSnapshot, FeatureSet, MarketState, AlphaForecast, DistributionForecast, RiskForecast, ResearchEvidence, PortfolioDecision, ExecutionPlan,
                                                      RealisedOutcome, ModelArtifact, ExperimentManifest)}

RULES: dict[str, list[str]] = {
    "DataSnapshot": ["observed_through <= available_through <= as_of", "real data carries a content hash"],
    "FeatureSet": ["every feature's known_at <= as_of"],
    "MarketState": ["a smoothed probability may not be used for a decision", "probabilities sum to one"],
    "AlphaForecast": ["horizon > 0", "uncertainty estimated or explicitly not_estimated", "inputs available by as_of", "return scale is decimal, percent or bps (rank scores and probabilities are scale-free)", "assumptions stated (non-empty, non-blank)"],
    "DistributionForecast": ["quantile levels increase and values do not decrease (no crossing)", "assumptions stated (non-empty, non-blank)"],
    "RiskForecast": ["ES >= VaR at each level", "assumptions stated (non-empty, non-blank)"],
    "ResearchEvidence": ["claim and method are non-empty strings", "kind in simulated/historical/replicated/prospective", "assumptions stated", "simulated data is never prospective"],
    "PortfolioDecision": ["constraints satisfied when the solver reports optimal/feasible", "a notional always carries its currency"],
    "ExecutionPlan": ["explicit fill convention", "no fill before the decision", "a same-close fill is listed as an optimistic simulation assumption"],
    "RealisedOutcome": ["not realised before the forecast target time (check_after)"],
    "ModelArtifact": ["forecast as_of is after the fit cutoff (a date-only cutoff covers the whole day; check_can_forecast)"],
    "ExperimentManifest": ["evidence kind declared", "dataset_key is a non-empty string"],
}


def to_dict(obj) -> dict:
    """A JSON-safe dictionary of a contract (timestamps as ISO strings)."""
    def conv(v):
        if isinstance(v, (pd.Timestamp,)):
            return v.isoformat()
        if isinstance(v, dict) or isinstance(v, Mapping):
            return {str(k): conv(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [conv(x) for x in v]
        if hasattr(v, "__dataclass_fields__"):
            return conv(asdict(v))
        return v
    return conv(asdict(obj))


def catalog() -> list[dict]:
    """The contracts with their fields and the rules they enforce (what the API and the documentation list)."""
    return [{"name": n, "fields": [f.name for f in fields(c)], "rules": RULES.get(n, []), "doc": (c.__doc__ or "").strip().split("\n")[0]} for n, c in CONTRACTS.items()]


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ adapters over existing records
def manifest_from_report(report: Mapping) -> ExperimentManifest:
    """An ML experiment's ``report.json`` (``ml.registry``) as a manifest. Evidence kind is *historical* (walk-forward) unless the report says the data were simulated."""
    prov = report.get("provenance") or {}
    src = str(prov.get("source") or "platform")
    src = {"user": "user_file", "synthetic": "simulated"}.get(src, src)
    if src not in SOURCES:
        src = "mixed"
    hold = report.get("holdout") or {}
    lin = report.get("lineage") or {}
    return ExperimentManifest(experiment_id=str(report["id"]), config_hash=str(report["config_hash"]), dataset_key=str(report.get("dataset_key") or ""), created=_report_created(report),
                              evidence_kind="simulated" if src == "simulated" else "historical", provenance=Provenance(source=src, dataset_key=str(report.get("dataset_key") or ""), label=str(prov.get("label") or ""),
                                                                                                                       lineage=tuple(str(lin[k]) for k in ("study", "operation") if lin.get(k))),
                              parent=str(lin.get("parent") or ""), code_hash=str((report.get("reproducibility") or {}).get("source_tree_hash") or ""), segments=(report.get("segments") or {}).get("plan") or {},
                              holdout_status=str(hold.get("status") or ""), warnings=tuple(str(w) for w in (report.get("warnings") or [])))


def _report_created(report: Mapping):
    created = report.get("created")
    if not created:
        raise ContractError("the report records no creation time ('created'): a manifest must not invent one (a placeholder such as 1970-01-01 would pass every time rule)")
    return created


def forecasts_from_commitment(row: Mapping, model_version: str | None = None) -> list[AlphaForecast]:
    """The forecasts of a prospective-ledger commitment (``ml.prospective``) as :class:`AlphaForecast`. The ledger stores a score per asset that it evaluates by rank IC, so the unit is ``rank_score`` (not a
    return); uncertainty is not part of the ledger and is stated as ``not_estimated``."""
    import json

    f = row["forecasts"] if isinstance(row["forecasts"], dict) else json.loads(row["forecasts"])
    prov = Provenance(source="platform", available_through=row.get("data_cutoff"), observed_through=row.get("data_cutoff"), label=str(row.get("universe_version") or ""))
    version = model_version or str(row.get("strategy_version"))
    return [AlphaForecast(asset=a, as_of=row["decision_ts"], horizon_days=float(row["horizon"]), value=float(v), unit="rank_score", model_version=version, provenance=prov,
                          uncertainty_status="not_estimated", assumptions=("ledger forecasts carry no uncertainty estimate", "each value is a rank score: ordinal and cross-sectional (only the ordering of assets on one decision date is meaningful, not the size, and not across dates)", "horizon is in business days, evaluated by rank information coefficient")) for a, v in f.items()]


def decision_from_commitment(row: Mapping) -> PortfolioDecision | None:
    """The committed target weights as a :class:`PortfolioDecision`, or None if the commitment holds only forecasts."""
    import json

    if not row.get("weights"):
        return None
    w = row["weights"] if isinstance(row["weights"], dict) else json.loads(row["weights"])
    return PortfolioDecision(decision_id=str(row["commitment_id"]), as_of=row["decision_ts"], weights=w, objective=str(row.get("strategy_version")), solver_status="not_applicable",
                             forecast_ids=(str(row["commitment_id"]),), assumptions=("weights as committed; the ledger does not record the optimiser's status",))


def outcome_from_settlement(commitment: Mapping, settlement: Mapping) -> RealisedOutcome:
    """A ledger settlement as a :class:`RealisedOutcome` (first or revised vintage)."""
    import json

    o = settlement["outcomes"] if isinstance(settlement["outcomes"], dict) else json.loads(settlement["outcomes"])
    return RealisedOutcome(outcome_id=f"{commitment['commitment_id']}#v{settlement['version']}", subject_id=str(commitment["commitment_id"]), realised_at=settlement["settled_at"], outcomes=o,
                           vintage="first" if int(settlement["version"]) == 1 else "revised")


def evidence_from_sequential(result: Mapping, claim: str, as_of, source: str = "platform", kind: str = "historical") -> ResearchEvidence:
    """A sequential-evidence analysis (``validation.sequential``/``evidence_engine``) as :class:`ResearchEvidence` with the method's own stated assumptions."""
    from ..validation import evidence_engine as ee

    method = result.get("method") or "betting_e_process"
    defs = ee.all_assumptions().get(method) or ee.all_assumptions()["betting_e_process"]
    stat = {k: result[k] for k in ("final_e", "anytime_valid_p", "n") if k in result} or {k: v for k, v in (result.get("mixture") or {}).items() if k in ("final_e", "anytime_valid_p", "n")}
    return ResearchEvidence(claim=claim, kind=kind, method=method, statistic=stat,
                            assumptions=(f"null: {defs['null']}", f"bounded: {defs['bounded']}", f"dependence: {defs['dependence']}"), n_observations=int(result.get("n") or stat.get("n") or 0), as_of=as_of,
                            provenance=Provenance(source=source), limitations=(defs.get("moments", ""),))
