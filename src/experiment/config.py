"""Strict configuration validation for experiment DAG specs and node configs (P25.02.01), and the canonical JSON the spec hash is computed over.

One validator, three entry points (library, API, CLI): every one of them calls :func:`src.experiment.validate.validate_spec`, which calls this module for every node's ``config``.

**Consolidation, not a fifth validator.** The platform had four validators with different verdict semantics (``ml.param_schema.validate_params``, ``research.context.validate_context``,
``utils.config.Config``, ``webapp.route_schemas``) plus ``framework.pipeline.PipelineSpec.from_dict``. This module does not re-implement their checks:

* numbers, text and menus are checked by ``ml.param_schema.Setting.check`` (the same range, finite-number, bool-is-not-a-number and one-spelling rules the ML routes use);
* a model's ``params`` object is checked by ``ml.param_schema.effective_params`` (unknown setting refused by name, defaults filled and recorded);
* tickers use ``research.context.TICKER`` and ``MAX_ASSETS``; dates use the shared ``utils.timeparse.parse_time`` (numbers, "today" and incomplete dates refused);
* fill conventions and portfolio objectives come from ``research.contracts.FILL_CONVENTIONS`` and ``portfolio.nco.OBJECTIVES``.

What is stricter here than in the form-oriented validators, on purpose: a spec is a record that is hashed, so ``null`` and a blank string are refused (a form's blank means "use the default"; a spec says the
default explicitly), a switch must be a JSON boolean (not 0/1, not text), text is not silently stripped, and an unknown key is always an error. The existing validators keep their behaviour and their callers.

Defaults are filled explicitly: the canonical config returned by :func:`validate_fields` contains every field of the component's schema, so the stored spec states every value it runs with.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping

from ..ml import param_schema as ps
from ..research.context import MAX_ASSETS, TICKER
from ..utils.timeparse import parse_time

INT, FLOAT, BOOL, CHOICE, TEXT, DATE, TICKERS, ML_PARAMS = "int", "float", "bool", "choice", "text", "date", "tickers", "ml_params"
KINDS = (INT, FLOAT, BOOL, CHOICE, TEXT, DATE, TICKERS, ML_PARAMS)
MIN_YEAR, MAX_YEAR = 1900, 2100
MAX_DEPTH = 8
MAX_STRING = 4000
MAX_INT = 2 ** 63 - 1
REQUIRED = object()                                           # sentinel: a field without a default
IDENT = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,79}")

CANONICAL_VERSION = 1                                         # bump only with a documented migration: stored hashes would change


class ConfigError(ValueError):
    """A value a spec cannot take. ``key`` is the dotted path of the offending key, ``code`` one of the codes of :data:`CODES`."""

    def __init__(self, message: str, key: str = "", code: str = "config"):
        super().__init__(message)
        self.key, self.code = key, code


CODES = ("unknown_key", "missing_key", "type", "range", "date", "non_finite", "choice", "config", "size")


# ------------------------------------------------------------------------------------------------------------------ canonical JSON and hashing
def _walk(obj: Any, path: str, depth: int = 0) -> None:
    """Refuse anything that is not plain JSON data: non-finite numbers, non-string keys, callables or other objects, too-deep nesting."""
    if depth > MAX_DEPTH:
        raise ConfigError(f"{path or 'spec'}: nested more than {MAX_DEPTH} levels deep", path, "size")
    if obj is None or isinstance(obj, (bool, str)):
        if isinstance(obj, str) and len(obj) > MAX_STRING:
            raise ConfigError(f"{path or 'spec'}: text longer than {MAX_STRING} characters", path, "size")
        return
    if isinstance(obj, int):
        if abs(obj) > MAX_INT:
            raise ConfigError(f"{path}: integer outside the 64-bit range", path, "range")
        return
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ConfigError(f"{path}: must be a finite number (got {obj!r})", path, "non_finite")
        return
    if isinstance(obj, (list, tuple)):
        for i, x in enumerate(obj):
            _walk(x, f"{path}[{i}]", depth + 1)
        return
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ConfigError(f"{path or 'spec'}: keys must be text (got {type(k).__name__})", path, "type")
            _walk(v, f"{path}.{k}" if path else k, depth + 1)
        return
    raise ConfigError(f"{path}: {type(obj).__name__} is not JSON data (a spec holds no executable code, callables or objects)", path, "type")


def plain(obj: Any) -> Any:
    """``obj`` as plain JSON data (tuples become lists, keys sorted by :func:`canonical_json`). Raises :class:`ConfigError` for anything else."""
    _walk(obj, "")
    return json.loads(json.dumps(obj, allow_nan=False))


def canonical_json(obj: Any) -> str:
    """The canonical text of plain JSON data: sorted keys, no spaces, ASCII, no NaN/Infinity. The one spelling every hash in this package is computed over."""
    _walk(obj, "")
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


def canonical_hash(obj: Any, domain: str) -> str:
    """SHA-256 (hex) of ``domain`` + canonical JSON: the domain string keeps hashes of different kinds of object from colliding."""
    return hashlib.sha256((f"{domain}/v{CANONICAL_VERSION}\n" + canonical_json(obj)).encode("ascii")).hexdigest()


def loads_strict(text: str) -> Any:
    """``json.loads`` that refuses NaN/Infinity and duplicate object keys (a duplicate key is two meanings for one name: it is refused, not resolved by "last wins")."""
    def pairs(items):
        seen: dict = {}
        for k, v in items:
            if k in seen:
                raise ConfigError(f"duplicate key {k!r} in the JSON text", k, "type")
            seen[k] = v
        return seen

    def const(name):
        raise ConfigError(f"{name} is not a JSON number: a spec holds finite numbers only", "", "non_finite")

    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=const)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"the spec is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})", "", "type") from None
    except RecursionError:
        raise ConfigError("the spec is nested too deeply", "", "size") from None
    except ConfigError:
        raise
    except ValueError:                                                                # e.g. an integer literal over the interpreter's digit limit (int-string conversion limit)
        raise ConfigError("the spec holds a number that is too large to read (integer literal over the digit limit)", "", "size") from None


# ------------------------------------------------------------------------------------------------------------------ fields
@dataclass(frozen=True)
class Field:
    """One key of a component's config: its kind, its default (``REQUIRED`` when the key has none), its range or its menu."""

    name: str
    kind: str
    default: Any = REQUIRED
    low: float | None = None
    high: float | None = None
    low_open: bool = False
    high_open: bool = False
    choices: tuple = ()
    model_key: str = "model"                                  # ml_params only: the sibling key naming the model whose settings are checked
    doc: str = ""

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"field {self.name!r}: kind must be one of {KINDS}")
        if self.kind == CHOICE and not self.choices:
            raise ValueError(f"field {self.name!r}: a choice needs its menu")
        if self.default is not REQUIRED and self.kind not in (ML_PARAMS,):
            self.check(self.default, self.name, {})          # a default must itself pass the field's own check

    @property
    def required(self) -> bool:
        return self.default is REQUIRED

    def describe(self) -> dict:
        s = ps.Setting(self.name, ps.INT if self.kind == INT else ps.FLOAT, None, self.low, self.high, self.low_open, self.high_open) if self.kind in (INT, FLOAT) else None
        return {"name": self.name, "kind": self.kind, "required": self.required, "default": None if self.required else self.default, "choices": list(self.choices),
                "range": s.range_text() if s else "", "doc": self.doc}

    # ----------------------------------------------------------------------------------------------------------- one value
    def check(self, value: Any, path: str, siblings: Mapping) -> Any:
        """The canonical form of ``value``; raises :class:`ConfigError` naming ``path``."""
        if value is None:
            raise ConfigError(f"{path} must not be null: write the value (a spec states its defaults explicitly)", path, "type")
        try:
            if self.kind in (INT, FLOAT):
                return self._number(value, path)
            if self.kind == BOOL:
                if not isinstance(value, bool):
                    raise ConfigError(f"{path} must be true or false (a JSON boolean), not {ps._kind_of(value)}", path, "type")
                return value
            if self.kind == CHOICE:
                if not isinstance(value, str):
                    raise ConfigError(f"{path} must be one of {list(self.choices)}, not {ps._kind_of(value)}", path, "type")
                if value not in self.choices:
                    raise ConfigError(f"{path} must be one of {list(self.choices)} (got {ps._short(value)})", path, "choice")
                return value
            if self.kind == TEXT:
                return self._text(value, path)
            if self.kind == DATE:
                return self._date(value, path)
            if self.kind == TICKERS:
                return self._tickers(value, path)
            return self._ml_params(value, path, siblings)
        except ps.ParamError as exc:
            raise ConfigError(str(exc), path, "range" if "between" in str(exc) or "at least" in str(exc) or "at most" in str(exc) or "above" in str(exc) or "below" in str(exc) else "type") from None

    def _number(self, value: Any, path: str):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"{path} must be {'a whole number' if self.kind == INT else 'a number'}, not {ps._kind_of(value)}", path, "type")
        if isinstance(value, float) and not math.isfinite(value):
            raise ConfigError(f"{path} must be a finite number (got {value!r})", path, "non_finite")
        setting = ps.Setting(self.name, ps.INT if self.kind == INT else ps.FLOAT, None, self.low, self.high, self.low_open, self.high_open)
        out = setting.check(value, path)
        if out is ps._UNSET:
            raise ConfigError(f"{path} must be a number", path, "type")
        return out

    def _text(self, value: Any, path: str) -> str:
        if not isinstance(value, str):
            raise ConfigError(f"{path} must be text, not {ps._kind_of(value)}", path, "type")
        if not value or value != value.strip():
            raise ConfigError(f"{path} must be non-empty text without leading or trailing blanks", path, "type")
        if len(value) > ps.MAX_TEXT or any(ord(c) < 32 or ord(c) == 127 for c in value):
            raise ConfigError(f"{path} must be at most {ps.MAX_TEXT} characters without control characters", path, "range")
        if not IDENT.fullmatch(value):
            raise ConfigError(f"{path} must be an identifier of letters, digits and . _ : - (at most 80 characters)", path, "type")
        return value

    def _date(self, value: Any, path: str) -> str:
        if not isinstance(value, str):
            raise ConfigError(f"{path} must be a date written as text YYYY-MM-DD, not {ps._kind_of(value)}", path, "date")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            raise ConfigError(f"{path} must be a date written YYYY-MM-DD (got {ps._short(value)})", path, "date")
        try:
            t = parse_time(value, path, ConfigError)
        except ConfigError as exc:
            raise ConfigError(str(exc), path, "date") from None
        if not MIN_YEAR <= t.year <= MAX_YEAR:
            raise ConfigError(f"{path} must be between {MIN_YEAR} and {MAX_YEAR}", path, "range")
        return t.date().isoformat()

    def _tickers(self, value: Any, path: str) -> list:
        if not isinstance(value, list) or not value:
            raise ConfigError(f"{path} must be a non-empty list of tickers", path, "type")
        if len(value) > MAX_ASSETS:
            raise ConfigError(f"{path} names at most {MAX_ASSETS} tickers", path, "range")
        out = []
        for i, t in enumerate(value):
            if not isinstance(t, str) or not TICKER.fullmatch(t):
                raise ConfigError(f"{path}[{i}] is not a ticker (upper-case letters, digits and . ^ = -, at most 12 characters): {ps._short(t)}", f"{path}[{i}]", "type")
            if t in out:
                raise ConfigError(f"{path}[{i}] repeats the ticker {t}", f"{path}[{i}]", "type")
            out.append(t)
        return out

    def _ml_params(self, value: Any, path: str, siblings: Mapping) -> dict:
        model = siblings.get(self.model_key)
        if not isinstance(value, Mapping):
            raise ConfigError(f"{path} must be an object of settings (name: value), not {ps._kind_of(value)}", path, "type")
        if not isinstance(model, str):
            raise ConfigError(f"{path} cannot be checked until {self.model_key} is a valid model name", path, "type")
        try:
            known = ps.schema(model)
        except ps.ParamError as exc:
            raise ConfigError(str(exc), path, "choice") from None
        for k, v in value.items():                            # the shared checker is lenient about null and blanks (a form's "use the default"); a spec states values.
            if v is None or (isinstance(v, str) and not v.strip() and not (k in known and known[k].default == v)):       # a blank that IS the model's own default is how a canonical spec writes it
                raise ConfigError(f"{path}.{k} must not be null or blank: write the value", f"{path}.{k}", "type")
        try:
            out = ps.effective_params(model, value, path)    # unknown names refused by name; relations checked; every default filled
        except ps.ParamError as exc:
            raise ConfigError(str(exc), path, "unknown_key" if "is not a setting" in str(exc) else "range") from None
        return plain(out)


Relation = Callable[[Mapping], "str | None"]


def validate_fields(fields: tuple, raw: Any, path: str = "config", relations: tuple = (), skip_unknown_check: bool = False) -> tuple[dict, list]:
    """``raw`` checked against ``fields``: returns ``(canonical config with every default filled, [ConfigError, ...])``.

    Every problem found is returned (not only the first), so a person sees all of them at once. The canonical config lists the keys in the order of ``fields``; a hash is over sorted keys anyway.
    Unknown keys are errors named by key. A value is checked in the order of ``fields`` so an ``ml_params`` field sees the already-checked ``model`` beside it.
    """
    errors: list = []
    if not isinstance(raw, Mapping):
        return {}, [ConfigError(f"{path} must be an object, not {ps._kind_of(raw)}", path, "type")]
    known = {f.name for f in fields}
    for k in sorted(map(str, raw)):
        if k not in known:
            errors.append(ConfigError(f"{path}.{k} is not a setting of this component; its settings are {sorted(known)}", f"{path}.{k}", "unknown_key"))
    out: dict = {}
    for f in fields:
        p = f"{path}.{f.name}"
        if f.name in raw:
            try:
                out[f.name] = f.check(raw[f.name], p, out)
            except ConfigError as exc:
                errors.append(exc)
        elif f.required:
            errors.append(ConfigError(f"{p} is required", p, "missing_key"))
        elif f.kind == ML_PARAMS:
            try:
                out[f.name] = f.check({}, p, out)
            except ConfigError as exc:
                errors.append(exc)
        else:
            out[f.name] = f.check(f.default, p, out)               # the default in its canonical spelling (0.0 and 0 are one value, one hash)
    if not errors:
        for rel in relations:
            msg = rel(out)
            if msg:
                errors.append(ConfigError(f"{path}: {msg}", path, "range"))
    return out, errors
