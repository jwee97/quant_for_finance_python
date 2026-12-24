"""Content identity of datasets and artifacts (ADR-0003, OD-05 principle; PHASE_II_WAVE1_READINESS section 2).

Two of the four separate identities live here: ``dataset_hash`` (canonical contents and schema of the inputs a run read) and ``artifact_hash`` (content of a produced artifact). ``spec_hash`` and
``execution_fingerprint`` are NOT computed here (the experiment layer owns them); nothing in this module touches ``framework.ExperimentManager`` or the ``runs`` table.

Pure functions, no clock, no network, no file access except :func:`artifact_hash` / :func:`read_verified`, which read the file they are given. Layer 2: imports only numpy, pandas and the standard library.
The canonicalisation SEMANTICS follow ``experiment.config.canonical_json`` (sorted keys, compact separators, ASCII, NaN refused, a domain-and-version line) but are reimplemented, because ``experiment`` is layer 6;
the frame rules follow the prototype ``ml.provenance.frame_hash`` (layer 5, not imported) with the deliberate differences listed below.

Scheme versions. Every returned identifier carries its scheme: ``dataset-v2:<64 hex>``, ``schema-v1:<64 hex>``, ``artifact-v1:<64 hex>``, ``artifact-frame-v1:<64 hex>``. A rule change MUST create a new scheme
string so old and new values can never be mistaken for each other (``CANONICAL_VERSION`` below is hashed into every value).

Canonical JSON (:func:`canonical_json`)
  sorted keys (keys must be text), separators ``,`` and ``:``, ``ensure_ascii``, ``allow_nan=False``; ``bool`` / ``int`` / ``float`` keep their JSON type (``1`` and ``1.0`` differ); ``-0.0`` is written ``0.0``;
  NaN and infinities are refused; tuples and lists are lists; sets are sorted lists; an aware timestamp is ISO 8601 UTC with nanoseconds, a NAIVE timestamp is refused (never read as local time); any other type
  is refused (the legacy ``default=str`` is a hole: ``str(obj)`` silently depends on the object's repr).

Frames (:func:`frame_hash`)
  * schema: index level names and canonical dtypes, column names (text) and canonical dtypes, in DECLARED order (order is part of the schema: downstream code is positional); ``column_order="sorted"`` gives the
    order-insensitive form (names must then be unique);
  * canonical dtype tags: ``bool``, ``int8..int64`` / ``uint8..uint64`` (nullable and plain integers share a tag), ``float16/32/64`` (a float32 and a float64 column differ even when the values are equal),
    ``datetime64[ns]`` (naive) and ``datetime64[ns,UTC]`` (aware, every zone normalised to the UTC instant), ``timedelta64[ns]``, ``text`` (object, ``string`` and categorical columns of text);
    sub-nanosecond-resolution differences of the pandas storage unit (``us``/``ms``/``ns``) do not change the hash;
  * values: integers as exact 8-byte little-endian (no float64 round trip, so integers above 2**53 stay exact: a difference from the prototype), floats as float64 little-endian with ``-0.0`` -> ``0.0``
    (a difference from the prototype, which distinguishes them), booleans as bytes, datetimes as UTC nanoseconds, text as an 8-byte length then UTF-8; every column also carries a missing-value mask, so a NaN
    (one bit pattern) can never equal a zero and a missing text can never equal the empty string;
  * a NAIVE datetime in a frame is accepted and tagged ``datetime64[ns]`` (the platform convention is naive UTC, ``utils.timeparse``); it is a different dtype from an aware one, so naive vs aware is detected.
    This differs from the scalar rule above (ASSUMPTION; readiness section 2.10 does not cover it);
  * a column that is not one of the listed kinds (complex, ``float128``, object with non-text values, MultiIndex columns, non-text column names) raises ``TypeError``: fail closed.

``dataset_hash`` never uses a name, a shape or a date bound on its own: every input frame is hashed over every row and column. Inputs are addressed by ROLE (``prices``, ``volume`` ...); the role names are part
of the identity, the name of the bundle and any creation time are not.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd

CANONICAL_VERSION = 1
DATASET_SCHEME = "dataset-v2"
SCHEMA_SCHEME = "schema-v1"
ARTIFACT_SCHEME = "artifact-v1"
ARTIFACT_FRAME_SCHEME = "artifact-frame-v1"
FRAME_DOMAIN = "frame-v1"
BUNDLE_FRAMES = ("prices", "returns", "investable", "high", "low", "volume", "macro", "marks")
BUNDLE_VALUES = ("macro_meta", "asset_class", "group")


class ArtifactMismatch(ValueError):
    """A stored artifact does not hash to the recorded value; the read is refused."""


# ------------------------------------------------------------------------------------------------------------------ canonical JSON
def _utc_text(x) -> str:
    if x.tzinfo is None or x.utcoffset() is None:
        raise ValueError("a naive timestamp is refused in an identity input (it would be read as local time): attach a timezone")
    u = x.astimezone(_dt.timezone.utc)
    nano = int(getattr(x, "nanosecond", 0))
    return u.strftime("%Y-%m-%dT%H:%M:%S") + f".{u.microsecond:06d}{nano:03d}Z"


def _normalise(obj):
    if obj is None or isinstance(obj, (bool, np.bool_)):
        return None if obj is None else bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        x = float(obj)
        if x != x or x in (float("inf"), float("-inf")):
            raise ValueError("NaN and infinity are refused in canonical JSON")
        return x + 0.0                                                      # -0.0 -> 0.0
    if isinstance(obj, str):
        return str(obj)
    if isinstance(obj, _dt.datetime):                                       # includes pandas.Timestamp
        return _utc_text(obj)
    if isinstance(obj, np.datetime64):
        raise ValueError("a numpy datetime64 carries no timezone and is refused in an identity input")
    if isinstance(obj, _dt.date):
        return obj.isoformat()
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"mapping keys must be text, got {type(k).__name__}")
            out[str(k)] = _normalise(v)
        return out
    if isinstance(obj, (list, tuple)):
        return [_normalise(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        items = [_normalise(v) for v in obj]
        return sorted(items, key=lambda v: json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=True))
    raise TypeError(f"{type(obj).__name__} has no canonical form (refused instead of falling back to str())")


def canonical_json(obj) -> str:
    """The canonical JSON text of ``obj`` (rules in the module docstring)."""
    return json.dumps(_normalise(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def canonical_hash(obj, domain: str) -> str:
    """64-hex SHA-256 of ``"<domain>:v<CANONICAL_VERSION>\\n" + canonical_json(obj)``; the domain keeps hashes of different kinds apart."""
    if not isinstance(domain, str) or not domain:
        raise ValueError("domain must be non-empty text")
    return hashlib.sha256(f"{domain}:v{CANONICAL_VERSION}\n".encode("ascii") + canonical_json(obj).encode("ascii")).hexdigest()


# ------------------------------------------------------------------------------------------------------------------ columns
def _u8(n: int) -> bytes:
    return int(n).to_bytes(8, "little", signed=False)


def _column(values) -> tuple[str, bytes]:
    """``(canonical dtype tag, digest)`` of one column or index level."""
    s = values if isinstance(values, pd.Series) else pd.Series(values)
    dt = s.dtype
    n = len(s)
    if isinstance(dt, pd.CategoricalDtype):
        s = s.astype(object)
        dt = s.dtype
    if isinstance(dt, pd.ArrowDtype) and getattr(dt, "kind", "") in ("M", "m"):
        # an Arrow-backed timestamp/duration has the same logical content as the numpy-backed one and must hash identically (any unit is normalised to ns below)
        tz = getattr(dt.pyarrow_dtype, "tz", None)
        target = (f"timestamp[ns, tz={tz}][pyarrow]" if tz else "timestamp[ns][pyarrow]") if dt.kind == "M" else "duration[ns][pyarrow]"
        try:                                                                                          # a SAFE Arrow cast: an instant outside 64-bit nanoseconds (years 1677-2262) is refused, not wrapped into another instant
            converted = s.astype(target)
        except (ValueError, OverflowError, NotImplementedError) as exc:                               # pyarrow's ArrowInvalid is a ValueError
            raise ValueError(f"a {dt} column holds a value outside the range of 64-bit nanoseconds (years 1677 to 2262): it cannot be hashed without wrapping into another instant ({exc})") from None
        s = pd.Series(converted.array._pa_array.to_pandas().array, index=s.index)                    # noqa: SLF001  (numpy-backed nanoseconds, the same as a numpy-backed column)
        dt = s.dtype
    if isinstance(dt, pd.DatetimeTZDtype) or (getattr(dt, "kind", "") == "M"):
        tag = "datetime64[ns,UTC]" if isinstance(dt, pd.DatetimeTZDtype) else "datetime64[ns]"
        mask = s.isna().to_numpy()
        ints = np.asarray(s.array.as_unit("ns").asi8, dtype="<i8").copy()
        ints[mask] = 0
        body = ints.tobytes()
    elif getattr(dt, "kind", "") == "m":
        tag = "timedelta64[ns]"
        mask = s.isna().to_numpy()
        ints = np.asarray(s.array.as_unit("ns").asi8, dtype="<i8").copy()
        ints[mask] = 0
        body = ints.tobytes()
    elif pd.api.types.is_bool_dtype(dt):
        tag = "bool"
        mask = s.isna().to_numpy()
        body = s.to_numpy(dtype=bool, na_value=False).astype(np.uint8).tobytes()
    elif pd.api.types.is_integer_dtype(dt):
        npdt = np.dtype(getattr(dt, "numpy_dtype", dt))
        tag = npdt.name
        mask = s.isna().to_numpy()
        wide = "<u8" if npdt.kind == "u" else "<i8"
        arr = s.to_numpy(dtype=npdt, na_value=0) if not isinstance(dt, np.dtype) else s.to_numpy()
        body = np.ascontiguousarray(arr.astype(wide)).tobytes()
    elif pd.api.types.is_float_dtype(dt):
        npdt = np.dtype(getattr(dt, "numpy_dtype", dt))
        if npdt.itemsize > 8:
            raise TypeError(f"{npdt.name} is wider than float64 and has no canonical form")
        tag = npdt.name
        mask = s.isna().to_numpy()
        x = s.to_numpy(dtype="float64", na_value=np.nan).copy()
        x[mask] = 0.0
        body = np.ascontiguousarray((x + 0.0).astype("<f8")).tobytes()       # + 0.0: -0.0 -> 0.0
    elif pd.api.types.is_object_dtype(dt) or pd.api.types.is_string_dtype(dt):
        tag = "text"
        items = s.tolist()
        mask = np.zeros(n, dtype=bool)
        parts = []
        for i, v in enumerate(items):
            if v is None or v is pd.NA or (isinstance(v, float) and v != v):
                mask[i] = True
                parts.append(_u8(0))
            elif isinstance(v, str):
                b = v.encode("utf-8")
                parts.append(_u8(len(b)) + b)
            else:
                raise TypeError(f"an object column may hold text and missing values only, found {type(v).__name__}")
        body = b"".join(parts)
    else:
        raise TypeError(f"dtype {dt} has no canonical form")
    h = hashlib.sha256()
    h.update(b"col-v1\0" + tag.encode("ascii") + b"\0" + _u8(n) + mask.astype(np.uint8).tobytes() + b"\0")
    h.update(body)
    return tag, h.digest()


def _as_frame(obj) -> pd.DataFrame:
    if isinstance(obj, pd.Series):
        return obj.to_frame("value" if obj.name is None else obj.name)
    if isinstance(obj, pd.DataFrame):
        return obj
    raise TypeError(f"expected a DataFrame or Series, got {type(obj).__name__}")


def _parts(frame, column_order: str) -> tuple[dict, list[bytes]]:
    if column_order not in ("declared", "sorted"):
        raise ValueError("column_order must be 'declared' or 'sorted'")
    frame = _as_frame(frame)
    if isinstance(frame.columns, pd.MultiIndex):
        raise TypeError("MultiIndex columns have no canonical form")
    names = list(frame.columns)
    if not all(isinstance(c, str) for c in names):
        raise TypeError("column names must be text (an integer 1 and the text '1' would otherwise collide)")
    order = list(range(len(names)))
    if column_order == "sorted":
        if len(set(names)) != len(names):
            raise ValueError("column_order='sorted' needs unique column names")
        order = sorted(order, key=lambda i: names[i])
    index = frame.index
    levels = [index.get_level_values(i) for i in range(index.nlevels)]
    idx_cols = [_column(lv) for lv in levels]
    cols = [_column(frame.iloc[:, i]) for i in order]
    schema = {"version": CANONICAL_VERSION, "column_order": column_order,
              "index": [{"name": None if nm is None else str(nm), "dtype": t} for nm, (t, _) in zip(index.names, idx_cols)],
              "columns": [{"name": names[i], "dtype": t} for i, (t, _) in zip(order, cols)]}
    return schema, [d for _, d in idx_cols] + [d for _, d in cols]


def schema_hash(frame, *, column_order: str = "declared") -> str:
    """``schema-v1:<hex>`` of the names and canonical dtypes (index levels and columns) only; independent of the values and of the number of rows."""
    schema, _ = _parts(frame, column_order)
    return f"{SCHEMA_SCHEME}:" + canonical_hash(schema, SCHEMA_SCHEME)


def frame_hash(frame, *, column_order: str = "declared") -> str:
    """64-hex content hash of a frame or series: schema, every index level, every column, every row (module docstring)."""
    schema, digests = _parts(frame, column_order)
    h = hashlib.sha256()
    h.update(f"{FRAME_DOMAIN}:v{CANONICAL_VERSION}\n".encode("ascii") + canonical_json(schema).encode("ascii") + b"\n")
    for d in digests:
        h.update(d)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------------------ datasets
def _entry(value, column_order: str) -> dict:
    if value is None:
        return {"kind": "absent"}
    if isinstance(value, (pd.DataFrame, pd.Series)):
        return {"kind": "frame", "hash": frame_hash(value, column_order=column_order), "schema": schema_hash(value, column_order=column_order)}
    return {"kind": "value", "json": canonical_json(value)}


def dataset_manifest(inputs: Mapping, *, column_order: str = "declared") -> dict:
    """``{"dataset_hash", "schema_hash", "parts"}``. ``inputs`` maps a role name to a frame, a series, ``None`` (an absent input; different from an empty frame) or a JSON-able value (labels, release
    lags, asset lists). The parts are returned so a cache miss can be explained input by input."""
    if not isinstance(inputs, Mapping) or not all(isinstance(k, str) for k in inputs):
        raise TypeError("inputs must be a mapping from text role names to data")
    parts = {k: _entry(v, column_order) for k, v in inputs.items()}
    dh = f"{DATASET_SCHEME}:" + canonical_hash(parts, DATASET_SCHEME)
    sh = f"{SCHEMA_SCHEME}:" + canonical_hash({k: p.get("schema", p["kind"]) for k, p in parts.items()}, "dataset-schema")
    return {"dataset_hash": dh, "schema_hash": sh, "parts": parts}


def dataset_hash(inputs: Mapping, *, column_order: str = "declared") -> str:
    """``dataset-v2:<hex>`` of the canonical contents and schema of ``inputs`` (see :func:`dataset_manifest`)."""
    return dataset_manifest(inputs, column_order=column_order)["dataset_hash"]


def bundle_inputs(bundle) -> dict:
    """The role -> data mapping of a market bundle (duck typed: ``framework.data.MarketBundle`` is not imported). The bundle NAME is not an input. ``market`` (an underlying ``MarketData``) is not an input
    either: the frames are what a model reads."""
    out = {name: getattr(bundle, name, None) for name in BUNDLE_FRAMES}
    for name in BUNDLE_VALUES:
        out[name] = dict(getattr(bundle, name, None) or {})
    out["assets"] = list(getattr(bundle, "prices").columns) if getattr(bundle, "prices", None) is not None else []
    return out


def bundle_dataset_hash(bundle, *, column_order: str = "declared") -> str:
    return dataset_hash(bundle_inputs(bundle), column_order=column_order)


# ------------------------------------------------------------------------------------------------------------------ artifacts
def artifact_hash(source, *, chunk: int = 1 << 20) -> str:
    """``artifact-v1:<sha256 of the bytes>`` of bytes-like input or of the file at an ``os.PathLike`` (text paths are refused: ``"abc"`` could mean a path or content). The plain SHA-256, so
    ``sha256sum`` reproduces it."""
    h = hashlib.sha256()
    if isinstance(source, (bytes, bytearray, memoryview)):
        h.update(source)
    elif isinstance(source, os.PathLike):
        with Path(source).open("rb") as f:
            while block := f.read(chunk):
                h.update(block)
    else:
        raise TypeError("artifact_hash takes bytes or a pathlib.Path; use artifact_frame_hash for a table")
    return f"{ARTIFACT_SCHEME}:{h.hexdigest()}"


def artifact_frame_hash(frame) -> str:
    """``artifact-frame-v1:<hex>`` of a table by its canonical frame form (independent of the file format it may be stored in)."""
    return f"{ARTIFACT_FRAME_SCHEME}:" + hashlib.sha256(f"{ARTIFACT_FRAME_SCHEME}:v{CANONICAL_VERSION}\n".encode("ascii") + bytes.fromhex(frame_hash(frame))).hexdigest()


def verify_artifact(source, expected: str) -> None:
    """Raise :class:`ArtifactMismatch` unless ``source`` (bytes or Path) hashes to ``expected``."""
    got = artifact_hash(source)
    if got != expected:
        raise ArtifactMismatch(f"artifact hash mismatch: expected {expected}, found {got}")


def read_verified(path, expected: str) -> bytes:
    """The bytes of the file at ``path``, only if they hash to ``expected`` (read once, hashed in memory: no gap between check and use); otherwise :class:`ArtifactMismatch`."""
    data = Path(path).read_bytes()
    verify_artifact(data, expected)
    return data
