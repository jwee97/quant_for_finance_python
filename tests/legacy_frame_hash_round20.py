"""Vendored VERBATIM from commit 0e21d0e (the round-20 tip, src/ml/provenance.py): the frame_hash version-3 algorithm exactly as it was when it wrote manifests. It is a test FIXTURE: round 22 restored that
algorithm in src (``frame_hash(version=3)``) and made version 4 the default, and these tests commit a dataset the way the round-20 code did, then verify it at the tip. Never edit the algorithm here."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

_PER_SECOND = {"s": 1, "ms": 1_000, "us": 1_000_000, "ns": 1_000_000_000}
_I64_MIN = np.iinfo("int64").min


def _lp(b: bytes) -> bytes:
    """A length-prefixed field: no payload can run into the next one, whatever bytes it holds."""
    return len(b).to_bytes(8, "little") + b


def _time_parts(values) -> tuple:
    """``(missing_mask, seconds, nanoseconds)`` of a datetime or timedelta array: exact for every unit and the whole pandas range (seconds and the sub-second part are separate int64 arrays, so nothing is multiplied
    into overflow and the same instants give the same bytes whatever the unit)."""
    arr = values.array if hasattr(values, "array") else values
    unit = getattr(arr, "unit", "ns")
    per = _PER_SECOND[unit]
    raw = np.asarray(arr.asi8 if hasattr(arr, "asi8") else arr.view("int64"), dtype="int64")
    miss = raw == _I64_MIN
    sec = np.where(miss, 0, raw // per).astype("int64")
    frac = np.where(miss, 0, (raw % per) * (1_000_000_000 // per)).astype("int64")
    return miss, sec, frac


def _scalar_parts(a) -> tuple:
    """``(seconds, nanoseconds)`` of one numpy datetime64 / timedelta64 scalar, in exact integer arithmetic (any unit)."""
    unit = np.datetime_data(a.dtype)[0]
    per = _PER_SECOND[unit]
    raw = int(a.astype("int64"))
    return raw // per, (raw % per) * (1_000_000_000 // per)


def _enc_cell(v) -> bytes:
    """One cell with an explicit type tag and a length prefix: int and text with the same digits differ, None / NaN (missing) differs from '', an integer is exact (never through float), text may hold any byte."""
    if v is None or v is pd.NA or v is pd.NaT or (isinstance(v, (float, np.floating)) and v != v):
        return b"n"
    if isinstance(v, (bool, np.bool_)):
        return b"b1" if v else b"b0"
    if isinstance(v, (int, np.integer)):
        return b"i" + _lp(str(int(v)).encode())
    if isinstance(v, (float, np.floating)):
        return b"f" + np.float64(v).tobytes()
    if isinstance(v, str):
        return b"s" + _lp(v.encode("utf-8", "surrogatepass"))
    if isinstance(v, (bytes, bytearray)):
        return b"y" + _lp(bytes(v))
    if isinstance(v, pd.Timestamp):
        sec, frac = _scalar_parts(v.asm8)
        return b"t" + (b"z" if v.tzinfo is not None else b"-") + sec.to_bytes(8, "little", signed=True) + frac.to_bytes(8, "little", signed=True)
    if isinstance(v, pd.Timedelta):
        sec, frac = _scalar_parts(v.asm8)
        return b"d" + sec.to_bytes(8, "little", signed=True) + frac.to_bytes(8, "little", signed=True)
    if isinstance(v, tuple):
        return b"T" + len(v).to_bytes(8, "little") + b"".join(_lp(_enc_cell(x)) for x in v)
    return b"o" + _lp(type(v).__qualname__.encode()) + _lp(repr(v).encode("utf-8", "surrogatepass"))


def _dtype_text_v3(t) -> str:
    kind = str(getattr(t, "kind", "O"))
    if kind == "M":
        return "M:datetime64" + ("" if getattr(t, "tz", None) is None else "[tz]")                  # unit is storage; the zone-awareness is part of the dataset
    if kind == "m":
        return "m:timedelta64"
    return kind + ":" + str(t)


def _column_bytes_v3(values) -> bytes:
    s = pd.Series(values)
    kind = getattr(s.dtype, "kind", "O")
    if kind in "Mm":
        miss, sec, frac = _time_parts(s)
        return miss.astype(np.uint8).tobytes() + sec.tobytes() + frac.tobytes()
    if kind in "iu" and not s.isna().any():
        return np.ascontiguousarray(s.to_numpy(dtype="uint64" if kind == "u" else "int64")).tobytes()
    if kind == "b" and not s.isna().any():
        return s.to_numpy(dtype=bool).astype(np.uint8).tobytes()
    if kind == "f" and not isinstance(s.dtype, pd.api.extensions.ExtensionDtype):
        x = s.to_numpy(dtype="float64").copy()
        x[np.isnan(x)] = np.nan                                                                    # one bit pattern for every NaN
        return np.ascontiguousarray(x).tobytes()
    return b"".join(_lp(_enc_cell(v)) for v in s.tolist())


def _frame_digest_v3(obj) -> "hashlib._Hash":
    h = hashlib.sha256()
    h.update(b"frame_hash_v3")
    h.update(len(obj.columns).to_bytes(8, "little"))
    for c in obj.columns:
        h.update(_lp(_enc_cell(c)))                                                                # a label keeps its type: 1 and '1' differ
    for t in obj.dtypes:
        h.update(_lp(_dtype_text_v3(t).encode()))
    index = obj.index
    h.update(index.nlevels.to_bytes(8, "little"))
    for i in range(index.nlevels):
        level = index.get_level_values(i)
        h.update(_lp(_dtype_text_v3(level.dtype).encode()))
        h.update(_lp(_column_bytes_v3(level)))
    h.update(len(obj).to_bytes(8, "little"))
    for c in obj.columns:
        h.update(_lp(_column_bytes_v3(obj[c])))
    return h


def frame_hash_v3_round20(obj) -> dict:
    """What ``frame_hash(obj)`` returned at 0e21d0e (version 3 was the default)."""
    if isinstance(obj, pd.Series):
        obj = obj.to_frame("value")
    index = obj.index
    h = _frame_digest_v3(obj)
    first = str(index[0]) if len(index) else None
    last = str(index[-1]) if len(index) else None
    return {"sha256": h.hexdigest(), "rows": int(len(obj)), "columns": int(obj.shape[1]), "first": first, "last": last, "hash_version": 3}
