"""Complete provenance of an experiment: what data, what code, what environment, what configuration produced it (spec v3, P0-24).

The legacy ``datasets.bundle_fingerprint`` hashes the shape of a bundle and its last 250 price rows. It is a fine cache key and a poor identity: an old price, a restated macro value or a changed release date
leaves it unchanged. This module hashes the whole history of every input, in a form that does not depend on the pandas version that held it (values as bytes, dates as UTC nanoseconds), and puts the hashes of
the data, the source tree, the merged configuration, the feature schema, the fold plan and the output contract into one identity. The environment and the hardware are recorded beside it but are not part of the
identity: the same inputs on another machine are the same experiment, and ``reproducible`` says whether the outputs agree within the tolerance that is legitimate for that model on that device.

What a record cannot do is prove that the inputs were right, only that they are the ones recorded. A missing git checkout is stated as ``commit unavailable`` next to the source-tree hash, not invented.
"""

from __future__ import annotations

import datetime
import decimal
import fractions
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np
import pandas as pd
from src.utils.timeparse import as_datetime_index, as_timestamp, refuse_naive_clock_time

ROOT = Path(__file__).resolve().parents[2]
VERSION = 1
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "torch", "lightgbm", "xgboost", "ngboost", "statsmodels", "hmmlearn", "gymnasium", "stable-baselines3", "optuna", "pyarrow")
# exact for the CPU families that are deterministic given a seed; the others are compared with a tolerance that is a property of the model and the device (spec 3.4), not a way to make a test pass
TOLERANCES = {"default": 0.0, "torch_cpu": 1e-5, "torch_gpu": 1e-3, "rl": 1e-4}


def canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))


def digest(obj, n: int = 64) -> str:
    return hashlib.sha256(canon(obj).encode()).hexdigest()[:n]


# ------------------------------------------------------------------------------------------------------------------ content hashing
def _column_bytes(values) -> bytes:
    """The bytes of one column, the same on every pandas version: numbers as float64 (NaN canonical), booleans as bytes, dates as UTC nanoseconds, anything else as text."""
    s = pd.Series(values)
    kind = getattr(s.dtype, "kind", "O")
    if kind == "M":
        idx = as_datetime_index(s)
        if idx.tz is not None:
            idx = idx.tz_convert("UTC").tz_localize(None)
        return np.ascontiguousarray(idx.as_unit("ns").asi8 if hasattr(idx, "as_unit") else idx.asi8).tobytes()
    if kind == "b":
        return s.to_numpy(dtype=bool).astype(np.uint8).tobytes()
    if kind in "fiu":
        x = s.to_numpy(dtype="float64", na_value=np.nan).copy()
        x[np.isnan(x)] = np.nan                                                                    # one bit pattern for every NaN
        return np.ascontiguousarray(x).tobytes()
    return "\x1f".join("" if v is None or (isinstance(v, float) and v != v) else str(v) for v in s.tolist()).encode("utf-8")


FRAME_HASH_VERSION = 4          # 2: a datetime column hashes by its INSTANTS, not by its resolution (ns/us/ms/s give one hash). 1 is the legacy form (the unit was part of the dtype text), kept for old manifests


def _dtype_text(t, version: int) -> str:
    kind = str(getattr(t, "kind", "O"))
    if version >= 2 and kind == "M":
        tz = getattr(t, "tz", None)
        return "M:datetime64" + ("" if tz is None else "[tz]")                                    # the unit is a storage detail; the bytes below are UTC nanoseconds whatever the unit
    return kind + ":" + str(t)


# ------------------------------------------------------------------------------------------------------------------ hash version 3 (injective canonical encoding)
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


class HashEncodingError(TypeError):
    """A cell holds a type that frame_hash version 4 cannot encode exactly (it is refused, never hashed through repr())."""


def _tz_key(tz) -> str:
    """The identity of a time zone: the IANA key when it has one, else its text ('UTC', 'UTC+05:00'). Asia/Tokyo and UTC are different datasets although the instants agree."""
    return str(getattr(tz, "key", None) or getattr(tz, "zone", None) or tz)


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
        return b"t" + (b"z" + _lp(_tz_key(v.tzinfo).encode()) if v.tzinfo is not None else b"-") + sec.to_bytes(8, "little", signed=True) + frac.to_bytes(8, "little", signed=True)
    if isinstance(v, pd.Timedelta):
        sec, frac = _scalar_parts(v.asm8)
        return b"d" + sec.to_bytes(8, "little", signed=True) + frac.to_bytes(8, "little", signed=True)
    if isinstance(v, (complex, np.complexfloating)):
        return b"c" + np.float64(complex(v).real).tobytes() + np.float64(complex(v).imag).tobytes()
    if isinstance(v, decimal.Decimal):
        return b"D" + _lp(str(v).encode())
    if isinstance(v, fractions.Fraction):
        return b"F" + _lp(f"{v.numerator}/{v.denominator}".encode())
    if isinstance(v, datetime.datetime):                                                            # before date: a datetime is a date
        return b"k" + _lp(v.isoformat().encode()) + _lp(_tz_key(v.tzinfo).encode() if v.tzinfo is not None else b"")
    if isinstance(v, datetime.date):
        return b"e" + _lp(v.isoformat().encode())
    if isinstance(v, datetime.time):
        return b"m" + _lp(v.isoformat().encode())
    if isinstance(v, tuple):
        return b"T" + len(v).to_bytes(8, "little") + b"".join(_lp(_enc_cell(x)) for x in v)
    if isinstance(v, list):
        return b"L" + len(v).to_bytes(8, "little") + b"".join(_lp(_enc_cell(x)) for x in v)
    if isinstance(v, (set, frozenset)):                                                             # a set has no order: the encoded members are sorted
        return b"S" + len(v).to_bytes(8, "little") + b"".join(_lp(e) for e in sorted(_enc_cell(x) for x in v))
    if isinstance(v, dict):                                                                         # key order does not change the mapping: entries sorted by the encoded key
        items = sorted((_enc_cell(k), _enc_cell(x)) for k, x in v.items())
        return b"M" + len(items).to_bytes(8, "little") + b"".join(_lp(k) + _lp(x) for k, x in items)
    if isinstance(v, pd.Series):                                                                    # a Series cell: its dtype, index, name and every value, exactly
        return b"P" + _lp(_dtype_text_v4(v.dtype).encode()) + _lp(_enc_cell(v.name)) + _lp(_enc_cell(v.index.to_numpy())) + _lp(_enc_cell(v.to_numpy()))
    if isinstance(v, np.ndarray):                                                                   # exact: dtype, shape and every element (repr() summarises a large array and would collide)
        shape = b"".join(int(n).to_bytes(8, "little") for n in v.shape)
        if v.dtype.kind == "O":
            body = b"".join(_lp(_enc_cell(x)) for x in v.ravel().tolist())
        elif v.dtype.kind in "Mm":
            body = _lp(np.ascontiguousarray(v.view("int64")).tobytes()) + _lp(str(v.dtype).encode())
        else:
            x = np.ascontiguousarray(v)
            if x.dtype.kind == "f":
                x = x.copy()
                x[np.isnan(x)] = np.nan
            body = _lp(x.tobytes())
        return b"a" + _lp(str(v.dtype).encode()) + _lp(shape) + body
    if isinstance(v, np.generic):
        return _enc_cell(v.item())
    raise HashEncodingError(f"a cell of type {type(v).__qualname__} has no exact canonical encoding (frame_hash v4 encodes None/NaN, bool, int, float, str, bytes, Timestamp, Timedelta, complex, Decimal, Fraction, date, datetime, time, tuple, list, set, dict, Series and ndarray)")


def _dtype_text_v4(t) -> str:
    if isinstance(t, pd.CategoricalDtype):                                                          # the categories (in order, typed) and the ordered flag are part of the dataset
        cats = hashlib.sha256(b"".join(_lp(_enc_cell(c)) for c in t.categories.tolist())).hexdigest()
        return f"category:{t.categories.dtype}:{'ordered' if t.ordered else 'unordered'}:{len(t.categories)}:{cats}"
    kind = str(getattr(t, "kind", "O"))
    if kind == "M":
        tz = getattr(t, "tz", None)
        return "M:datetime64" + ("" if tz is None else "[tz=" + _tz_key(tz) + "]")                  # unit is storage; the zone NAME is part of the dataset (returned by load())
    if kind == "m":
        return "m:timedelta64"
    return kind + ":" + str(t)


def _column_bytes_v4(values) -> bytes:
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


def _frame_digest_v4(obj) -> "hashlib._Hash":
    h = hashlib.sha256()
    h.update(b"frame_hash_v4")
    h.update(len(obj.columns).to_bytes(8, "little"))
    for c in obj.columns:
        h.update(_lp(_enc_cell(c)))                                                                # a label keeps its type: 1 and '1' differ
    for t in obj.dtypes:
        h.update(_lp(_dtype_text_v4(t).encode()))
    index = obj.index
    h.update(index.nlevels.to_bytes(8, "little"))
    for i in range(index.nlevels):
        level = index.get_level_values(i)
        h.update(_lp(_dtype_text_v4(level.dtype).encode()))
        h.update(_lp(_column_bytes_v4(level)))
    h.update(len(obj).to_bytes(8, "little"))
    for j in range(obj.shape[1]):                                                                  # positional: duplicate column names are hashed, not an error
        h.update(_lp(_column_bytes_v4(obj.iloc[:, j])))
    names = list(index.names)
    if any(n is not None for n in names):                                                           # index names are part of the dataset (parquet keeps them); unnamed frames keep their hash
        h.update(b"index_names")
        for n in names:
            h.update(_lp(_enc_cell(n) if n is not None else b"-"))
    return h


# ------------------------------------------------------------------------------------------------------------------ LEGACY hash version 3 (verbatim from the round-20 tip; verifies manifests written then)
def _enc_cell_v3(v) -> bytes:
    """LEGACY (hash_version 3, restored verbatim from the round-20 tip 0e21d0e; never edit: stored manifests depend on it). One cell with an explicit type tag and a length prefix: int and text with the same digits differ, None / NaN (missing) differs from '', an integer is exact (never through float), text may hold any byte."""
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
        return b"T" + len(v).to_bytes(8, "little") + b"".join(_lp(_enc_cell_v3(x)) for x in v)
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
    return b"".join(_lp(_enc_cell_v3(v)) for v in s.tolist())


def _frame_digest_v3(obj) -> "hashlib._Hash":
    h = hashlib.sha256()
    h.update(b"frame_hash_v3")
    h.update(len(obj.columns).to_bytes(8, "little"))
    for c in obj.columns:
        h.update(_lp(_enc_cell_v3(c)))                                                                # a label keeps its type: 1 and '1' differ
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



def frame_hash(obj, version: int = FRAME_HASH_VERSION) -> dict:
    """The full-content hash of a frame or series: its index (every level), its columns and every value. ``{"sha256", "rows", "columns", "first", "last", "hash_version"}``; ``None`` hashes as an absent input.
    ``version=4`` (default): as 3 plus exact recursive encoding of list / dict / set / Series / ndarray / Decimal cells (a type without an exact encoding raises HashEncodingError), categorical categories, index names, zone NAMES, positional columns.
    ``version=3`` reproduces the round-20 algorithm (0e21d0e) byte for byte, for stored manifests only: length-prefixed, type-tagged cells, exact integers, a distinct missing tag, typed column labels, index dtype and zone-awareness, instants and durations as exact seconds + nanoseconds (any unit, whole pandas range).
    ``version=2`` and ``version=1`` reproduce the legacy hashes for old manifests only: v2 is NOT injective (int64 above 2**53, a separator inside text, None vs '', naive vs aware index, int vs text label collide), v1 also depends on the datetime unit; never the default."""
    if version not in (1, 2, 3, 4):
        raise ValueError("version must be 1, 2 or 3 (legacy, labelled; verify old manifests only) or 4")
    if obj is None:
        return {"sha256": None, "rows": 0, "columns": 0, "first": None, "last": None, "hash_version": version}
    if isinstance(obj, pd.Series):
        obj = obj.to_frame("value")
    index = obj.index
    if version in (3, 4):
        h = _frame_digest_v4(obj) if version == 4 else _frame_digest_v3(obj)
        first = str(index[0]) if len(index) else None
        last = str(index[-1]) if len(index) else None
        return {"sha256": h.hexdigest(), "rows": int(len(obj)), "columns": int(obj.shape[1]), "first": first, "last": last, "hash_version": version}
    h = hashlib.sha256()
    h.update(canon([str(c) for c in obj.columns]).encode())
    h.update(canon([_dtype_text(t, version) for t in obj.dtypes]).encode())
    levels = [index.get_level_values(i) for i in range(index.nlevels)]
    h.update(f"index:{index.nlevels}".encode())
    for level in levels:
        h.update(_column_bytes(level))
    for c in obj.columns:
        h.update(_column_bytes(obj[c]))
    first = str(index[0]) if len(index) else None
    last = str(index[-1]) if len(index) else None
    return {"sha256": h.hexdigest(), "rows": int(len(obj)), "columns": int(obj.shape[1]), "first": first, "last": last, "hash_version": version}


def mapping_hash(mapping: dict | None) -> str | None:
    return None if mapping is None else digest(mapping, 64)


# ------------------------------------------------------------------------------------------------------------------ data
BUNDLE_INPUTS = ("prices", "returns", "investable", "high", "low", "volume", "macro", "marks")


def input_manifest(bundle) -> dict:
    """The full-history hash of every input a market bundle carries (prices, returns, the investable mask, high, low, volume, every macro series, the closed-market marks), and of the descriptions that say how the
    values became public (``macro_meta``: release lags, qualities), the asset classes and the groups. A changed old price, a restated macro value or a changed publication date changes ``sha256``."""
    parts = {name: frame_hash(getattr(bundle, name, None)) for name in BUNDLE_INPUTS}
    descriptions = {"macro_meta": mapping_hash(dict(getattr(bundle, "macro_meta", {}) or {})), "asset_class": mapping_hash(dict(getattr(bundle, "asset_class", {}) or {})),
                    "group": mapping_hash(dict(getattr(bundle, "group", {}) or {})), "assets": list(getattr(bundle, "assets", []) or [])}
    return {"version": VERSION, "inputs": parts, "descriptions": descriptions, "sha256": digest({"inputs": {k: v["sha256"] for k, v in parts.items()}, "descriptions": descriptions}, 64)}


def dataset_manifest(ds) -> dict:
    """Everything the model could have read, hashed over its whole history: the dataset's prices, returns, investable mask, features and targets, the build-time manifest of the bundle (when the dataset was built
    from one), and the policies that decide which values were eligible (label convention, session policy, point-in-time record)."""
    parts = {"prices": ds.prices, "returns": ds.returns, "investable": ds.investable, "X": ds.X, "Y": ds.Y}
    marks = getattr(ds, "marks", None)
    if marks is not None:
        parts["marks"] = marks
    frames = {name: frame_hash(frame) for name, frame in parts.items()}
    meta = ds.meta or {}
    audit = meta.get("audit") or {}
    policies = {"label_convention": meta.get("label_convention"), "sessions": audit.get("sessions"), "pit": audit.get("pit"), "normalize": meta.get("normalize"), "winsor": meta.get("winsor"),
                "lag": int(ds.lag), "horizon": int(ds.horizon), "target": ds.target, "assets": list(ds.assets), "features": list(ds.features)}
    source = meta.get("input_manifest")
    return {"version": VERSION, "frames": frames, "policies": policies, "bundle": source, "data_hash": digest({"frames": {k: v["sha256"] for k, v in frames.items()}, "policies": policies,
                                                                                                          "bundle": None if source is None else source.get("sha256")}, 64)}


def outcome_hash(ds, first, last) -> str:
    """The hash of the realised returns of every asset over ``[first, last]``: the identity of the outcomes a holdout would reveal, whatever the dataset was called and however it was keyed."""
    refuse_naive_clock_time(first, "first", ValueError)
    refuse_naive_clock_time(last, "last", ValueError)
    window = ds.returns.loc[as_timestamp(first):as_timestamp(last)]
    return frame_hash(window)["sha256"]


# ------------------------------------------------------------------------------------------------------------------ code
def _tree_files(roots: tuple) -> list[Path]:
    files: list[Path] = []
    for r in roots:
        base = ROOT / r
        if base.is_dir():
            files += [p for p in base.rglob("*") if p.is_file() and p.suffix in (".py", ".yaml", ".yml", ".js", ".html") and "__pycache__" not in p.parts]
    return sorted(files)


_TREE_CACHE: dict = {}


def source_tree_hash(roots: tuple = ("src", "config")) -> dict:
    """SHA-256 over the relative path and bytes of every source and configuration file of the platform, with the git commit when the tree is a checkout. An uploaded archive without ``.git`` says
    ``commit unavailable``: the tree hash is then the whole identity of the code."""
    files = _tree_files(roots)
    stamp = (tuple(roots), len(files), max((f.stat().st_mtime_ns for f in files), default=0))
    if stamp in _TREE_CACHE:
        return dict(_TREE_CACHE[stamp])
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode())
        h.update(f.read_bytes())
    out = {"sha256": h.hexdigest(), "files": len(files), "roots": list(roots), **_git()}
    _TREE_CACHE.clear()
    _TREE_CACHE[stamp] = out
    return dict(out)


def _git() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5, check=False)
        if commit.returncode != 0:
            return {"git_commit": None, "git_dirty": None, "git_note": "commit unavailable: this tree is not a git checkout"}
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=10, check=False)
        return {"git_commit": commit.stdout.strip(), "git_dirty": bool(dirty.stdout.strip()), "git_note": None}
    except (OSError, subprocess.SubprocessError):
        return {"git_commit": None, "git_dirty": None, "git_note": "commit unavailable: git could not be run"}


# ------------------------------------------------------------------------------------------------------------------ environment and hardware
def environment_record() -> dict:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    torch_info = None
    if "torch" in sys.modules:                                                                      # reported when it is loaded; importing it here would make a base install heavier
        t = sys.modules["torch"]
        try:
            torch_info = {"version": t.__version__, "cuda": bool(t.cuda.is_available()), "threads": int(t.get_num_threads()), "deterministic_algorithms": bool(t.are_deterministic_algorithms_enabled())}
        except Exception:                                                                           # noqa: BLE001 - a courtesy field
            torch_info = {"version": getattr(t, "__version__", None)}
    env = {"python": platform.python_version(), "implementation": platform.python_implementation(), "platform": platform.platform(), "packages": packages, "torch": torch_info,
           "threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED")}}
    env["sha256"] = digest({k: v for k, v in env.items()}, 64)
    return env


def hardware_record() -> dict:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    gpu = None
    if "torch" in sys.modules:
        t = sys.modules["torch"]
        try:
            if t.cuda.is_available():
                gpu = t.cuda.get_device_name(0)
        except Exception:                                                                           # noqa: BLE001
            gpu = None
    return {"cpu": cpu, "cpu_count": os.cpu_count(), "machine": platform.machine(), "gpu": gpu, "backend": "cuda" if gpu else "cpu"}


def seed_policy(cfg: dict) -> dict:
    return {"seed": int(cfg.get("seed", 0)), "policy": "one integer seed from the configuration seeds every random source the experiment uses (numpy generators, model random_state, torch manual_seed); "
                                                       "a family that cannot be made deterministic on a device says so in its tolerance", "tolerances": TOLERANCES}


# ------------------------------------------------------------------------------------------------------------------ experiment record
def folds_record(train) -> dict:
    folds = [{k: f.get(k) for k in ("fold", "test_start", "test_end", "n_train", "n_test", "fit_cutoff", "label_end_max", "train_rows_hash", "skipped")} for f in getattr(train, "folds", [])]
    return {"n": len(folds), "hash": digest(folds, 64), "folds": folds}


def features_record(ds) -> dict:
    schema = {"features": list(ds.features), "dtypes": [str(t) for t in ds.X[list(ds.features)].dtypes] if len(ds.features) else []}
    return {"names": list(ds.features), "n": len(ds.features), "hash": digest(schema, 64)}


def provenance_record(cfg: dict, ds, train=None, contract: dict | None = None, chash: str | None = None) -> dict:
    """The record of one experiment: data, code, environment, hardware, seeds, the full merged configuration, the features, the folds and the output contract, and the ``identity`` that covers the ones that decide the result."""
    from .config import config_hash

    chash = chash or config_hash(cfg)
    data, code = dataset_manifest(ds), source_tree_hash()
    features, folds = features_record(ds), folds_record(train) if train is not None else {"n": 0, "hash": None, "folds": []}
    contract_hash = digest(contract, 64) if contract else None
    identity = digest({"v": VERSION, "data": data["data_hash"], "code": code["sha256"], "config": chash, "seed": int(cfg.get("seed", 0)), "features": features["hash"], "folds": folds["hash"],
                       "contract": contract_hash}, 64)
    env = environment_record()
    return {"version": VERSION, "identity": identity, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "data": data, "code": code, "environment": env, "hardware": hardware_record(),
            "config": {"hash": chash, "merged": cfg}, "seeds": seed_policy(cfg), "features": features, "folds": folds, "output_contract": {"hash": contract_hash, "contract": contract}}


COMPONENTS = {"data": lambda r: r["data"]["data_hash"], "code": lambda r: r["code"]["sha256"], "config": lambda r: r["config"]["hash"], "seed": lambda r: r["seeds"]["seed"],
              "features": lambda r: r["features"]["hash"], "folds": lambda r: r["folds"]["hash"], "output_contract": lambda r: r["output_contract"]["hash"],
              "environment": lambda r: r["environment"]["sha256"]}


def compare(a: dict, b: dict) -> dict:
    """Which components of two records differ. ``same_identity`` is the identity equality; ``differs`` names the changed components (the environment is listed but is not part of the identity)."""
    differs = [name for name, get in COMPONENTS.items() if get(a) != get(b)]
    return {"same_identity": a["identity"] == b["identity"], "differs": differs, "environment_differs": "environment" in differs}


def family_tolerance(kind: str, backend: str = "cpu") -> float:
    """The tolerance a repeated run of this model family may differ by on this device: exact for the deterministic CPU families, looser for neural and reinforcement learning ones."""
    if kind in ("ppo", "sac", "recurrent_ppo", "rl_ppo", "rl_sac"):
        return TOLERANCES["rl"]
    if kind in ("lstm", "gru", "tcn", "patchtst", "nbeats", "nhits", "itransformer", "dlinear", "tft", "ae", "vae", "gcn", "gat", "mlp"):
        return TOLERANCES["torch_gpu"] if backend == "cuda" else TOLERANCES["torch_cpu"]
    return TOLERANCES["default"]


def reproducible(a: dict, b: dict, predictions_a, predictions_b, kind: str = "ridge") -> dict:
    """Whether two runs reproduce each other: the identities must be equal, and the predictions must agree within the family's tolerance on the device the first ran on."""
    tol = family_tolerance(kind, a.get("hardware", {}).get("backend", "cpu"))
    pa, pb = np.asarray(predictions_a, dtype=float), np.asarray(predictions_b, dtype=float)
    same_shape = pa.shape == pb.shape
    worst = float(np.nanmax(np.abs(pa - pb))) if same_shape and pa.size else float("nan")
    same = compare(a, b)
    ok = bool(same["same_identity"] and same_shape and (worst <= tol or (pa.size == 0)))
    return {"reproduced": ok, "max_abs_difference": worst, "tolerance": tol, "identity": same}


# ------------------------------------------------------------------------------------------------------------------ persistence
def store(registry, experiment_id: str, record: dict) -> int:
    """Append the record to the registry (it is never rewritten) and write ``provenance.json`` beside the experiment's artifacts."""
    with registry._lock, registry._conn() as c:                                                   # noqa: SLF001 - the registry's own tables
        cur = c.execute("INSERT INTO provenance (experiment_id, identity, data_hash, code_hash, environment_hash, config_hash, features_hash, folds_hash, contract_hash, seed, record, created) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (experiment_id, record["identity"], record["data"]["data_hash"], record["code"]["sha256"], record["environment"]["sha256"], record["config"]["hash"], record["features"]["hash"],
                         record["folds"]["hash"], record["output_contract"]["hash"], int(record["seeds"]["seed"]), json.dumps(record, default=str), record["created"]))
        seq = int(cur.lastrowid)
    target = registry.experiment_dir(experiment_id) / "provenance.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2, default=str))
    os.replace(tmp, target)
    return seq


def load(registry, experiment_id: str) -> dict | None:
    """The latest provenance record of an experiment, or ``None`` for one saved before this record existed (it says ``not recorded``; it is not reconstructed)."""
    with registry._conn() as c:                                                                  # noqa: SLF001
        row = c.execute("SELECT record FROM provenance WHERE experiment_id=? ORDER BY seq DESC LIMIT 1", (experiment_id,)).fetchone()
    return json.loads(row["record"]) if row else None


def summary(record: dict | None) -> dict:
    """The short form that goes into a report: the identity and the hashes it is made of."""
    if record is None:
        return {"status": "not recorded", "note": "this experiment was saved before provenance records existed"}
    return {"status": "recorded", "version": record["version"], "identity": record["identity"], "data_hash": record["data"]["data_hash"], "code_hash": record["code"]["sha256"],
            "environment_hash": record["environment"]["sha256"], "config_hash": record["config"]["hash"], "git_commit": record["code"].get("git_commit"), "git_note": record["code"].get("git_note"),
            "backend": record["hardware"].get("backend")}
