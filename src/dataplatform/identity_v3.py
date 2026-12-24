"""Dataset identity, version 3 (owner directive OD-13: ONE dataset identity across pandas / Arrow / Polars / DuckDB; pins E1, E2). Additive: ``identity.dataset_hash`` (``dataset-v2:``) is unchanged and
never reinterpreted; a v3 value is a different function and carries its own scheme prefix ``dataset-v3:``.

What v3 adds over v2 is the route a NATIVE object takes to the canonical pandas form. The v2 hash of a pandas frame already ignores the engine; the defect was in the engine-to-pandas step:
Polars ``to_pandas()`` (and Arrow's default) turns an integer column with nulls into ``float64``, which is a different logical column (``Int64`` with a mask). v3 therefore converts through Arrow with a
documented CANONICAL LOGICAL TYPE MAPPING, never through the default lossy conversion:

==========================  ===============================================
Arrow logical type          canonical pandas dtype (hashed by v2 ``_column``)
==========================  ===============================================
int8..int64, uint8..uint64  nullable ``Int8..Int64`` / ``UInt8..UInt64``
float16/32/64               nullable ``Float32/Float64`` (null == NaN: both masked)
bool                        nullable ``boolean``
string / large_string       ``string``
timestamp / duration        numpy / tz-aware datetime64 (unit normalised to ns by v2)
dictionary                  categorical, then text by v2
==========================  ===============================================

LIMIT (stated, not hidden): information destroyed BEFORE this module sees the object cannot be recovered. A frame that was already converted with the default Polars ``to_pandas`` holds float64, and its
hash is the hash of a float64 column; pass the native Polars / Arrow / DuckDB object instead. Decimals, lists and structs have no canonical form (``TypeError``), as in v2.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import pandas as pd

from . import identity as _v2

PREFIX = "dataset-v3:"


def _mapper(arrow_type):
    import pyarrow as pa
    t = arrow_type
    if pa.types.is_boolean(t):
        return pd.BooleanDtype()
    if pa.types.is_integer(t):
        return {"int8": pd.Int8Dtype(), "int16": pd.Int16Dtype(), "int32": pd.Int32Dtype(), "int64": pd.Int64Dtype(), "uint8": pd.UInt8Dtype(), "uint16": pd.UInt16Dtype(), "uint32": pd.UInt32Dtype(),
                "uint64": pd.UInt64Dtype()}[str(t)]
    if pa.types.is_float16(t):
        return pd.Float32Dtype()
    if pa.types.is_float32(t):
        return pd.Float32Dtype()
    if pa.types.is_float64(t):
        return pd.Float64Dtype()
    if pa.types.is_string(t) or pa.types.is_large_string(t):
        return pd.StringDtype()
    return None                                                              # timestamps, durations, dictionaries: pandas' default conversion is lossless


def _arrow_to_pandas(table) -> pd.DataFrame:
    return table.to_pandas(types_mapper=_mapper)


def to_canonical_pandas(obj) -> pd.DataFrame | pd.Series:
    """The canonical pandas form of a pandas, pyarrow, Polars (eager or lazy) or DuckDB-relation object, through the logical type mapping above."""
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return obj
    mod = type(obj).__module__.split(".")[0]
    if mod == "pyarrow":
        import pyarrow as pa
        if isinstance(obj, pa.Table):
            return _arrow_to_pandas(obj)
        if isinstance(obj, pa.RecordBatch):
            return _arrow_to_pandas(pa.Table.from_batches([obj]))
    elif mod == "polars":
        if hasattr(obj, "collect"):
            obj = obj.collect()
        if hasattr(obj, "to_arrow"):
            return _arrow_to_pandas(obj.to_arrow())
    elif mod == "duckdb":
        for name in ("fetch_arrow_table", "arrow", "to_arrow_table"):
            fn = getattr(obj, name, None)
            if fn is not None:
                t = fn()
                if hasattr(t, "read_all"):
                    t = t.read_all()
                return _arrow_to_pandas(t)
    raise TypeError(f"cannot hash a {type(obj).__module__}.{type(obj).__name__}: expected a pandas, pyarrow, Polars or DuckDB object")


def dataset_hash_v3(inputs: Mapping, *, column_order: str = "declared") -> str:
    """``dataset-v3:<hex>`` over a mapping of named frames / tables. Equal logical data hash equally whatever engine holds it."""
    if not isinstance(inputs, Mapping) or not inputs:
        raise TypeError("inputs is a non-empty mapping of name to frame")
    canonical = {k: to_canonical_pandas(v) for k, v in inputs.items()}
    v2 = _v2.dataset_hash(canonical, column_order=column_order)
    return PREFIX + hashlib.sha256(("dataset-v3/canonical-logical-types\n" + v2.split(":", 1)[1]).encode("ascii")).hexdigest()


def frame_hash_v3(obj, *, column_order: str = "declared") -> str:
    return dataset_hash_v3({"frame": obj}, column_order=column_order)


__all__ = ["PREFIX", "to_canonical_pandas", "dataset_hash_v3", "frame_hash_v3"]
