"""INDEPENDENT VERIFICATION round 3 (temporal v3): dataset identity v2 vs v3 across pandas / Arrow / Polars (eager and lazy) / DuckDB, and the cache payload round trip. The verifier wrote none of the code.

RETIRED / REPLACED xfail pins of earlier rounds (judged individually):
  XFAIL test_verify_phase2_temporal_v2_identity.py::test_pin_nullable_integer_column_has_one_identity_across_pandas_and_polars (PIN E1) and ::test_pin_dataset_hash_accepts_polars_and_arrow_objects_directly (PIN E2):
      these pinned the dataset-v2 FUNCTION (identity.dataset_hash), which the owner-approved design keeps byte-identical; the implementer added dataset-v3 instead. LEGITIMATE premise: the requirement (OD-13, one
      identity across engines) is met by dataset_hash_v3; the strict xfails stay xfail on v2 by design. Replaced here by the same two questions asked of v3, plus the v2 control that documents what v2 does NOT do.
  XFAIL test_verify_phase2_temporal_v2r2_identity.py::test_pin_a_ledger_alone_detects_nothing_about_the_consumed_assets (PIN C6): see tests/test_verify_phase2_temporal_v3_cache.py.
Synthetic frames only.
"""
from __future__ import annotations

import datetime as dt
import hashlib

import numpy as np
import pandas as pd
import pytest

from src.dataplatform import identity as di
from src.dataplatform import identity_v3 as d3
from src.experiment import identity_v2 as iv

pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")
duckdb = pytest.importorskip("duckdb")


def h3(obj, **kw):
    return d3.dataset_hash_v3({"x": obj}, **kw)


def engines(df: pd.DataFrame) -> dict:
    t = pa.Table.from_pandas(df, preserve_index=False)
    return {"pandas": df.reset_index(drop=True), "arrow": t, "arrow_batch": pa.RecordBatch.from_pandas(df, preserve_index=False), "polars": pl.from_arrow(t), "polars_lazy": pl.from_arrow(t).lazy(),
            "duckdb": duckdb.connect().from_arrow(t)}


CASES = {
    "int": pd.DataFrame({"a": [1, 2, 3]}),
    "int_nulls": pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64")}),
    "int_all_null": pd.DataFrame({"a": pd.array([None, None], dtype="Int64")}),
    "uint64_edge": pd.DataFrame({"a": np.array([2 ** 64 - 1, 2 ** 63, 0], dtype="uint64")}),
    "int_big_nulls": pd.DataFrame({"a": pd.array([2 ** 53 + 1, None, -(2 ** 62)], dtype="Int64")}),
    "float": pd.DataFrame({"a": [1.5, 2.5, -3.25]}),
    "float_nan": pd.DataFrame({"a": [1.0, np.nan, 3.0]}),
    "float_inf": pd.DataFrame({"a": [np.inf, -np.inf, 0.0]}),
    "float_neg_zero": pd.DataFrame({"a": [0.0, -0.0, 1.0]}),
    "bool": pd.DataFrame({"a": [True, False, True]}),
    "bool_nulls": pd.DataFrame({"a": pd.array([True, None, False], dtype="boolean")}),
    "str": pd.DataFrame({"a": ["x", "yy", ""]}),
    "str_nulls": pd.DataFrame({"a": ["x", None, "z"]}),
    "str_unicode": pd.DataFrame({"a": ["\u00e9", "\u65e5\u672c", "a\u0301"]}),
    "ts_utc": pd.DataFrame({"a": pd.to_datetime(["2024-01-01 00:00", "2024-06-01 12:30"], utc=True)}),
    "ts_naive": pd.DataFrame({"a": pd.to_datetime(["2024-01-01 00:00", "2024-06-01 12:30"])}),
    "ts_nat": pd.DataFrame({"a": pd.to_datetime(["2024-01-01", None], utc=True)}),
    "categorical": pd.DataFrame({"a": pd.Categorical(["u", "v", "u", None])}),
    "multi": pd.DataFrame({"i": pd.array([1, None], dtype="Int64"), "f": [0.5, np.nan], "s": ["a", None], "b": pd.array([True, None], dtype="boolean")}),
    "empty": pd.DataFrame({"a": pd.Series([], dtype="float64"), "b": pd.Series([], dtype="object")}),
    "empty_int": pd.DataFrame({"a": pd.Series([], dtype="Int64")}),
    "one_row": pd.DataFrame({"a": [7], "b": ["z"]}),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_one_dataset_v3_identity_across_pandas_arrow_polars_lazy_and_duckdb(name):
    got = {e: h3(o) for e, o in engines(CASES[name]).items()}
    assert len(set(got.values())) == 1, got
    assert next(iter(got.values())).startswith("dataset-v3:")


def test_the_nullable_integer_case_that_pinned_E1_and_the_native_object_case_that_pinned_E2_hold_for_v3():
    nat = pl.DataFrame({"a": [1, None, 3]})
    via_default = nat.to_pandas()                                                                                   # the lossy default conversion: float64 with NaN
    assert via_default["a"].dtype == "float64"
    pdn = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64")})
    assert h3(nat) == h3(pdn) == h3(nat.to_arrow()) == h3(nat.lazy())                                               # E1 and E2 for v3
    assert h3(via_default) != h3(nat), "information destroyed before the hash cannot be recovered (documented limit): the float64 column is a different logical column"


def test_dataset_v2_is_unchanged_and_does_not_claim_cross_engine_identity():
    nat = pl.DataFrame({"a": [1, None, 3]})
    assert di.dataset_hash({"x": nat.to_pandas()}) != di.dataset_hash({"x": pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64")})})                  # the v2 control (why v3 exists)
    with pytest.raises(TypeError):
        di.dataset_hash({"x": nat})                                                                                  # v2 takes pandas objects only
    assert di.dataset_hash({"x": CASES["float"]}).startswith("dataset-v2:") and h3(CASES["float"]).startswith("dataset-v3:")
    assert di.dataset_hash({"x": CASES["float"]}).split(":")[1] != h3(CASES["float"]).split(":")[1]


def test_dataset_v3_is_the_documented_pure_function_of_the_v2_hash_of_the_canonical_frame():
    df = CASES["multi"]
    v2 = di.dataset_hash({"x": d3.to_canonical_pandas(df)})
    assert h3(df) == "dataset-v3:" + hashlib.sha256(("dataset-v3/canonical-logical-types\n" + v2.split(":", 1)[1]).encode("ascii")).hexdigest()


# ------------------------------------------------------------------------------------------------------------------ what MUST differ
def test_distinct_logical_content_gets_distinct_identities_across_engines():
    base = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", None]})
    variants = {
        "value": pl.DataFrame({"a": [1, 2, 4], "b": ["x", "y", None]}), "null_moved": pl.DataFrame({"a": [1, 2, 3], "b": ["x", None, "y"]}), "row_order": base.reverse(), "dropped_row": base.head(2),
        "renamed_col": base.rename({"a": "z"}), "col_order": base.select("b", "a"), "extra_col": base.with_columns(c=pl.lit(1)), "int_vs_float": base.with_columns(pl.col("a").cast(pl.Float64)),
        "str_vs_int": base.with_columns(pl.col("a").cast(pl.String)), "empty_string_vs_null": pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", ""]}), "int8": base.with_columns(pl.col("a").cast(pl.Int8)),
        "float32": base.with_columns(pl.col("a").cast(pl.Float32)),
    }
    hb = h3(base)
    seen = {hb}
    for k, v in variants.items():
        hv = h3(v)
        assert hv != hb, k
        seen.add(hv)
    assert len(seen) == len(variants) + 1                                                                           # and no two variants collide with each other


def test_one_nanosecond_one_ulp_and_large_integers_that_a_float_would_round_stay_distinct():
    a = pl.DataFrame({"t": pl.Series([dt.datetime(2024, 1, 1)], dtype=pl.Datetime("ns")).dt.replace_time_zone("UTC")})
    b = pl.DataFrame({"t": pl.Series([1704067200_000_000_001], dtype=pl.Datetime("ns")).dt.replace_time_zone("UTC")})
    assert h3(a) != h3(b)
    x = 1.0
    assert h3(pl.DataFrame({"a": [x]})) != h3(pl.DataFrame({"a": [np.nextafter(x, 2)]}))
    assert h3(pl.DataFrame({"a": [2 ** 53 + 1, None]})) != h3(pl.DataFrame({"a": [2 ** 53, None]}))                  # an Int64 with nulls routed through float64 would collide here
    assert h3(pl.DataFrame({"a": pl.Series([2 ** 64 - 1, 2 ** 64 - 2], dtype=pl.UInt64)})) != h3(pl.DataFrame({"a": pl.Series([2 ** 64 - 1, 2 ** 64 - 3], dtype=pl.UInt64)}))


def test_timestamp_units_collapse_only_when_the_instant_is_equal_and_time_zones_do_not_change_the_instant():
    s = [dt.datetime(2024, 1, 1), dt.datetime(2024, 1, 2, 3, 4, 5)]
    by_unit = {u: pl.DataFrame({"a": pl.Series(s, dtype=pl.Datetime(u))}) for u in ("ms", "us", "ns")}
    assert len({h3(v) for v in by_unit.values()}) == 1
    assert h3(pl.DataFrame({"a": pl.Series([1], dtype=pl.Datetime("ns"))})) != h3(pl.DataFrame({"a": pl.Series([1], dtype=pl.Datetime("us"))}))        # 1 ns is not 1 us
    utc = pl.DataFrame({"a": pl.Series(s, dtype=pl.Datetime("us")).dt.replace_time_zone("UTC")})
    tokyo = utc.with_columns(pl.col("a").dt.convert_time_zone("Asia/Tokyo"))
    assert h3(utc) == h3(tokyo) == h3(pd.DataFrame({"a": pd.to_datetime(s, utc=True)}))
    assert h3(utc) != h3(by_unit["us"])                                                                             # a zone-less wall clock is not an instant: naive and UTC differ


def test_a_pandas_frame_pandas_extension_dtypes_and_arrow_backed_pandas_agree_with_the_native_objects():
    nat = pl.DataFrame({"i": [1, None], "s": ["a", None], "f": [0.5, None]})
    pd_arrow = nat.to_arrow().to_pandas(types_mapper=pd.ArrowDtype)
    pd_numpy_ext = pd.DataFrame({"i": pd.array([1, None], dtype="Int64"), "s": pd.array(["a", None], dtype="string"), "f": pd.array([0.5, None], dtype="Float64")})
    assert h3(nat) == h3(pd_arrow) == h3(pd_numpy_ext)


def test_nan_payloads_and_negative_zero_are_one_value_and_null_equals_nan_is_the_documented_float_convention():
    a = np.array([np.nan, 1.0])
    b = a.copy()
    b.view(np.uint64)[0] = 0x7FF8000000000123                                                                       # a NaN with another payload
    assert h3(pd.DataFrame({"a": a})) == h3(pd.DataFrame({"a": b}))
    assert h3(pd.DataFrame({"a": [0.0]})) == h3(pd.DataFrame({"a": [-0.0]}))
    assert h3(pl.DataFrame({"a": [1.0, None]})) == h3(pl.DataFrame({"a": [1.0, float("nan")]}))                       # DOCUMENTED CONVENTION (module docstring): a float null and NaN are both 'missing'
    assert h3(pd.DataFrame({"a": [np.inf]})) != h3(pd.DataFrame({"a": [-np.inf]}))


def test_column_order_duplicate_index_and_unique_name_rules():
    ab, ba = pd.DataFrame({"a": [1], "b": [2]}), pd.DataFrame({"b": [2], "a": [1]})
    assert h3(ab) != h3(ba) and h3(ab, column_order="sorted") == h3(ba, column_order="sorted")
    dup_idx = pd.DataFrame({"a": [1, 2]}, index=[0, 0])
    assert h3(dup_idx) != h3(pd.DataFrame({"a": [1, 2]}, index=[0, 1])) and h3(dup_idx) != h3(pd.DataFrame({"a": [2, 1]}, index=[0, 0]))
    assert h3(pd.DataFrame({"a": [1, 2]})) == h3(pl.DataFrame({"a": [1, 2]}))                                         # a default RangeIndex is the 'no index' of the native engines
    assert h3(pd.DataFrame({"a": [1, 2]}, index=[5, 6])) != h3(pd.DataFrame({"a": [1, 2]}))                           # a real index is content
    with pytest.raises(ValueError):
        h3(pd.DataFrame([[1, 2]], columns=["a", "a"]), column_order="sorted")
    with pytest.raises(TypeError):
        h3(pd.DataFrame({1: [1]}))                                                                                    # an integer column name would collide with the text '1'
    assert h3(pd.DataFrame([[1, 2]], columns=["a", "a"])) != h3(pd.DataFrame([[2, 1]], columns=["a", "a"]))


def test_empty_frames_keep_their_schema_and_a_mapping_is_order_independent_and_name_sensitive():
    assert h3(CASES["empty"]) != h3(pd.DataFrame({"a": pd.Series([], dtype="int64"), "b": pd.Series([], dtype="object")}))
    assert h3(pl.DataFrame({"a": []}, schema={"a": pl.Int64})) == h3(CASES["empty_int"].astype({"a": "Int64"}))
    x, y = pd.DataFrame({"a": [1]}), pd.DataFrame({"a": [2]})
    assert d3.dataset_hash_v3({"p": x, "q": y}) == d3.dataset_hash_v3({"q": y, "p": x}) != d3.dataset_hash_v3({"p": y, "q": x})
    for bad in ({}, None, [x], x, "x"):
        with pytest.raises(TypeError):
            d3.dataset_hash_v3(bad)


def test_unsupported_logical_types_are_refused_not_silently_hashed():
    for obj in (pl.DataFrame({"a": [[1], [2]]}), pl.DataFrame({"a": [{"k": 1}]}), pl.DataFrame({"a": [b"x"]}), pl.DataFrame({"a": [dt.date(2024, 1, 1)]}), duckdb.sql("select 1::HUGEINT a"),
                duckdb.sql("select DATE '2024-01-01' d")):
        with pytest.raises(TypeError):
            h3(obj)
    with pytest.raises(TypeError):
        h3(object())
    with pytest.raises(TypeError):
        h3(np.array([1, 2]))


def test_documented_limit_pure_calendar_date_columns_have_no_canonical_form_in_any_engine():
    """NOT a pin: a Polars Date / Arrow date32 / DuckDB DATE column is refused (fail closed, TypeError), so a frame with such a column has no dataset identity until the caller casts it to a timestamp. The v3 docstring
    lists decimals, lists and structs as refused but not dates; stated here so a user is not surprised."""
    with pytest.raises(TypeError):
        h3(pa.table({"d": pa.array([dt.date(2024, 1, 1)], type=pa.date32())}))


def test_a_sliced_chunked_and_multi_batch_arrow_table_hashes_like_its_contiguous_equivalent():
    full = pa.table({"a": [1, 2, 3, 4, None], "s": ["a", "b", "c", "d", None]})
    pieces = pa.concat_tables([full.slice(0, 2), full.slice(2, 3)])
    assert h3(full) == h3(pieces) == h3(pa.table({"a": [2, 3], "s": ["b", "c"]}).__class__.from_batches(full.to_batches())) and h3(full.slice(1, 2)) == h3(pa.table({"a": [2, 3], "s": ["b", "c"]}))


def test_the_duckdb_query_result_and_a_relation_with_a_different_row_order_differ():
    r1 = duckdb.sql("select * from (values (1, 'a'), (2, 'b')) t(i, s)")
    r2 = duckdb.sql("select * from (values (2, 'b'), (1, 'a')) t(i, s)")
    assert h3(r1) == h3(pd.DataFrame({"i": [1, 2], "s": ["a", "b"]}).astype({"i": "Int32"}))
    assert h3(r1) != h3(r2)


def test_the_execution_identity_accepts_v2_and_v3_dataset_hashes_and_rejects_everything_else():
    kw = dict(semantic_hash="dag-v2:" + "c" * 64, code_revision="r", dependency_versions={"n": "1"}, seed=1, research_tier="exploratory", policy_version=1, effective_policy={"g": 1})
    ok = iv.execution_identity(dataset_hashes={"p": h3(CASES["int"])}, **kw)
    assert ok != iv.execution_identity(dataset_hashes={"p": di.dataset_hash({"x": CASES["int"]})}, **kw)
    for bad in ("dataset-v4:" + "0" * 64, "dag-v2:" + "0" * 64, "dataset-v3:xyz", "", None, 5):
        with pytest.raises(iv.IdentityError):
            iv.execution_identity(dataset_hashes={"p": bad}, **kw)


# ------------------------------------------------------------------------------------------------------------------ cache payload round trip (P25.03.01 'a hit returns the stored artifact')
def test_a_persisted_cache_round_trips_json_faithful_payloads_exactly(tmp_path):
    from tests.test_verify_phase2_temporal_v3_cache import PERM, key, put
    from src.experiment import cache as cc
    c = cc.ArtifactCache(tmp_path / "c")
    for i, p in enumerate(({"w": [1, 2, 3]}, {"x": 1.0}, {"x": True, "y": None}, {"big": 2 ** 70}, {"nested": {"a": [1, {"b": "c"}]}}, {"s": "\u00e9\u65e5"}, {"f": -0.0})):
        k = key(seed=i)
        put(c, k, p)
        got = c.get(k, env=PERM)[0]
        assert got == p and repr(got) == repr(p)


@pytest.mark.xfail(strict=True, reason="PIN D1: a PERSISTED cache hit is not the stored object: an int dict key comes back as text and a tuple as a list, while the payload hash (canonical JSON) is equal for both, so {1: 'a'} and {'1': 'a'} are one cache "
                                       "identity and the hit silently changes the payload's type structure (the in-memory cache returns the original object). put() should refuse a non-JSON-faithful payload, or get() return what was stored")
def test_pin_a_persisted_cache_hit_equals_the_stored_payload_for_non_text_keys_and_tuples(tmp_path):
    from tests.test_verify_phase2_temporal_v3_cache import PERM, key, put
    from src.experiment import cache as cc
    c = cc.ArtifactCache(tmp_path / "c")
    for i, p in enumerate(({1: "a"}, {"w": (1, 2)})):
        k = key(seed=100 + i)
        put(c, k, p)
        got = c.get(k, env=PERM)[0]
        assert got == p and repr(got) == repr(p)


def test_the_in_memory_cache_aliases_the_stored_object_and_a_mutation_is_detected_as_corruption_not_served():
    """Documented side of D1: in memory the SAME object is stored and returned; mutating it after put makes the next get raise CacheRefusal (the recorded payload hash no longer matches): fail-safe, but a hit is
    only as immutable as the caller's discipline."""
    from tests.test_verify_phase2_temporal_v3_cache import PERM, key, put
    from src.experiment import cache as cc
    c = cc.ArtifactCache()
    k = key()
    p = put(c, k, {"w": [1, 2]})
    got = c.get(k, env=PERM)[0]
    assert got is p
    got["w"].append(3)
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM)
