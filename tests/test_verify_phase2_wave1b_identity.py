"""Independent verification (wave 1b) of src/dataplatform/identity.py (ADR-0003, OD-05 principle). A reference canonicaliser written HERE (different encoding) decides what 'same data' means; the module under test must
agree with it on every pair. Synthetic frames only."""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import textwrap
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.dataplatform import identity as I

ROOT = Path(__file__).resolve().parents[1]
PROFILE = settings(max_examples=60, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))


# ---------------------------------------------------------------------------------------------------------------- independent reference canonicaliser
def _tag(dt) -> str:
    if isinstance(dt, pd.CategoricalDtype):
        return "text"
    if isinstance(dt, pd.DatetimeTZDtype):
        return "dt-utc"
    k = getattr(dt, "kind", "")
    if k == "M":
        return "dt-naive"
    if k == "m":
        return "td"
    if k == "b":
        return "bool"
    if k in "iu":
        return np.dtype(getattr(dt, "numpy_dtype", dt)).name
    if k == "f":
        return np.dtype(getattr(dt, "numpy_dtype", dt)).name
    return "text"


def _cell(v, tag):
    if v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and v != v):
        return None
    if tag.startswith(("int", "uint")):
        return ("i", int(v))
    if tag.startswith("float"):
        f = float(v)
        return ("f", 0.0 if f == 0 else f.hex())
    if tag == "bool":
        return ("b", bool(v))
    if tag in ("dt-utc", "dt-naive"):
        return ("t", pd.Timestamp(v).value if tag == "dt-naive" else pd.Timestamp(v).tz_convert("UTC").value)
    if tag == "td":
        return ("d", pd.Timedelta(v).value)
    return ("s", str(v))


def ref(frame) -> str:
    cols = []
    for i, name in enumerate(frame.columns):
        s = frame.iloc[:, i]
        tag = _tag(s.dtype)
        vals = [_cell(v, tag) for v in (s.astype(object) if isinstance(s.dtype, pd.CategoricalDtype) else s).tolist()]
        cols.append((name, tag, vals))
    idx = []
    for lv in range(frame.index.nlevels):
        s = pd.Series(frame.index.get_level_values(lv))
        tag = _tag(s.dtype)
        idx.append((frame.index.names[lv], tag, [_cell(v, tag) for v in s.tolist()]))
    return hashlib.sha256(repr((idx, cols)).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------- frame factory and mutations
def base(rng: random.Random) -> pd.DataFrame:
    n = rng.randint(3, 6)
    t0 = pd.Timestamp("2024-01-01", tz="UTC")
    return pd.DataFrame({
        "i": np.array([rng.randint(-5, 5) for _ in range(n)], dtype="int64"),
        "f": np.array([rng.choice([0.0, 1.5, -2.25, 1e-9, 3.0, np.nan]) for _ in range(n)], dtype="float64"),
        "s": [rng.choice(["a", "b", "", None, "é", "日本"]) for _ in range(n)],
        "t": [t0 + pd.Timedelta(hours=rng.randint(0, 5)) for _ in range(n)],
    }, index=pd.Index(list(range(n)), name="k"))


def _cell_change(df, rng):
    d = df.copy()
    c = rng.choice(list(d.columns))
    r = rng.randrange(len(d))
    col = d[c]
    if c == "i":
        d.iloc[r, d.columns.get_loc(c)] = int(col.iloc[r]) + rng.choice([1, -1, 2**40])
    elif c == "f":
        v = col.iloc[r]
        d.iloc[r, d.columns.get_loc(c)] = 7.0 if v != v or v != 7.0 else 8.0
    elif c == "s":
        v = col.iloc[r]
        d.iloc[r, d.columns.get_loc(c)] = "zz" if v != "zz" else "yy"
    else:
        d.iloc[r, d.columns.get_loc(c)] = col.iloc[r] + pd.Timedelta(microseconds=rng.choice([1, 1000, 3600 * 10**6]))
    return d


def _equiv_ops():
    """Transformations that must NOT change the identity (they are re-encodings of the same data)."""
    def neg_zero(df, rng):
        d = df.copy()
        d["f"] = d["f"].where(d["f"] != 0, -0.0)
        return d

    def unit(df, rng):
        d = df.copy()
        d["t"] = d["t"].astype(f"datetime64[{rng.choice(['ns', 'us', 'ms', 's'])}, UTC]") if False else d["t"].dt.as_unit(rng.choice(["ns", "us"]))
        return d

    def tz(df, rng):
        d = df.copy()
        d["t"] = d["t"].dt.tz_convert(rng.choice(["Asia/Tokyo", "America/New_York", "Europe/Berlin"]))
        return d

    def categorical(df, rng):
        d = df.copy()
        d["s"] = d["s"].astype("category")
        return d

    def nullable_int(df, rng):
        d = df.copy()
        d["i"] = d["i"].astype("Int64")
        return d

    def obj_text(df, rng):
        d = df.copy()
        d["s"] = d["s"].astype(object).where(d["s"].notna(), None)
        return d

    def string_dtype(df, rng):
        d = df.copy()
        d["s"] = d["s"].astype("string")
        return d

    def nan_variant(df, rng):
        d = df.copy()
        a = d["f"].to_numpy().copy()
        a[np.isnan(a)] = np.frombuffer(np.uint64(0x7FF8000000000123).tobytes(), dtype="float64")[0]
        d["f"] = a
        return d
    return [neg_zero, unit, tz, categorical, nullable_int, obj_text, string_dtype, nan_variant]


def _change_ops():
    def cell(df, rng):
        return _cell_change(df, rng)

    def drop_row(df, rng):
        return df.drop(df.index[rng.randrange(len(df))])

    def add_row(df, rng):
        return pd.concat([df, df.iloc[[0]].set_axis([max(df.index) + 1])]).rename_axis("k")

    def swap_rows(df, rng):
        if len(df) < 2:
            return None
        order = list(range(len(df)))
        i, j = rng.sample(order, 2)
        order[i], order[j] = order[j], order[i]
        d = df.iloc[order]
        return d if ref(d) != ref(df) else None

    def rename_col(df, rng):
        return df.rename(columns={rng.choice(list(df.columns)): "renamed"})

    def reorder_cols(df, rng):
        c = list(df.columns)
        rng.shuffle(c)
        return df[c] if c != list(df.columns) else None

    def idx_name(df, rng):
        return df.rename_axis("other")

    def idx_value(df, rng):
        d = df.copy()
        d.index = [x + (100 if i == 1 else 0) for i, x in enumerate(d.index)]
        return d.rename_axis("k")

    def cast_f32(df, rng):
        d = df.copy()
        d["f"] = d["f"].astype("float32")
        return d

    def cast_i32(df, rng):
        d = df.copy()
        d["i"] = d["i"].astype("int32")
        return d

    def cast_i_float(df, rng):
        d = df.copy()
        d["i"] = d["i"].astype("float64")
        return d

    def naive_t(df, rng):
        d = df.copy()
        d["t"] = d["t"].dt.tz_localize(None)
        return d

    def nan_to_zero(df, rng):
        d = df.copy()
        d["f"] = d["f"].fillna(0.0)
        return d if ref(d) != ref(df) else None

    def none_to_empty(df, rng):
        d = df.copy()
        d["s"] = d["s"].fillna("")
        return d if ref(d) != ref(df) else None

    def f_ulp(df, rng):
        d = df.copy()
        a = d["f"].to_numpy().copy()
        k = [i for i, v in enumerate(a) if v == v]
        if not k:
            return None
        a[k[0]] = np.nextafter(a[k[0]], np.inf)
        d["f"] = a
        return d
    return [cell, drop_row, add_row, swap_rows, rename_col, reorder_cols, idx_name, idx_value, cast_f32, cast_i32, cast_i_float, naive_t, nan_to_zero, none_to_empty, f_ulp]


# ---------------------------------------------------------------------------------------------------------------- differential and collision search
def test_hash_equivalence_classes_equal_the_reference_on_100k_mutated_frames():
    rng = random.Random(2026)
    eq_ops, ch_ops = _equiv_ops(), _change_ops()
    h2r: dict = {}
    r2h: dict = {}
    n = 0
    n_equiv = n_changed = 0
    while n < 100_000:
        b = base(rng)
        group = [b]
        for _ in range(rng.randint(8, 14)):
            d = b
            if rng.random() < 0.65:
                m = rng.choice(ch_ops)(d, rng)
                if m is None:
                    continue
                d = m
            if rng.random() < 0.35:
                try:
                    d = rng.choice(eq_ops)(d, rng)
                except (KeyError, ValueError, TypeError):                      # an op that does not apply to the mutated shape (e.g. renamed column)
                    pass
            group.append(d)
        for f in group:
            h, r = I.frame_hash(f), ref(f)
            assert h2r.setdefault(h, r) == r, "COLLISION: two reference-different frames share a hash"
            assert r2h.setdefault(r, h) == h, "SPLIT: two reference-equal frames hash differently"
            n += 1
        n_equiv += len(group)
    assert n >= 100_000 and len(h2r) > 20_000


def test_every_mutation_class_changes_the_hash_and_every_equivalence_class_does_not():
    rng = random.Random(5)
    seen_change = {}
    for _ in range(300):
        b = base(rng)
        for op in _change_ops():
            m = op(b, rng)
            if m is None or ref(m) == ref(b):
                continue
            assert I.frame_hash(m) != I.frame_hash(b), op.__name__
            seen_change[op.__name__] = seen_change.get(op.__name__, 0) + 1
        for op in _equiv_ops():
            assert I.frame_hash(op(b, rng)) == I.frame_hash(b), op.__name__
    assert set(seen_change) == {o.__name__ for o in _change_ops()}, set(o.__name__ for o in _change_ops()) - set(seen_change)


# ---------------------------------------------------------------------------------------------------------------- canonicalisation edge cases
def f1(**cols):
    return pd.DataFrame(cols)


def test_negative_zero_nan_and_missing_semantics():
    assert I.frame_hash(f1(a=[0.0, 1.0])) == I.frame_hash(f1(a=[-0.0, 1.0]))
    assert I.frame_hash(f1(a=[np.nan])) != I.frame_hash(f1(a=[0.0]))
    assert I.frame_hash(f1(a=["", "x"])) != I.frame_hash(f1(a=[None, "x"]))
    assert I.frame_hash(f1(a=[np.inf])) != I.frame_hash(f1(a=[-np.inf])) != I.frame_hash(f1(a=[np.nan]))
    assert I.frame_hash(f1(a=pd.array([1, None], dtype="Int64"))) != I.frame_hash(f1(a=pd.array([1, 0], dtype="Int64")))
    assert I.frame_hash(f1(a=[True, False])) != I.frame_hash(f1(a=[1, 0]))
    assert I.frame_hash(f1(a=pd.array([True, None], dtype="boolean"))) != I.frame_hash(f1(a=pd.array([True, False], dtype="boolean")))


def test_int64_above_2_pow_53_stays_exact_and_uint64_extremes():
    a, b = 2**53, 2**53 + 1
    assert I.frame_hash(f1(x=np.array([a], dtype="int64"))) != I.frame_hash(f1(x=np.array([b], dtype="int64")))
    assert I.frame_hash(f1(x=np.array([2**63 - 1], dtype="int64"))) != I.frame_hash(f1(x=np.array([2**63 - 2], dtype="int64")))
    assert I.frame_hash(f1(x=np.array([2**64 - 1], dtype="uint64"))) != I.frame_hash(f1(x=np.array([2**64 - 2], dtype="uint64")))
    assert I.frame_hash(f1(x=np.array([-1], dtype="int64"))) != I.frame_hash(f1(x=np.array([2**64 - 1], dtype="uint64")))
    assert I.frame_hash(f1(x=np.array([5], dtype="int8"))) != I.frame_hash(f1(x=np.array([5], dtype="int64")))
    assert I.frame_hash(f1(x=np.array([5], dtype="int64"))) != I.frame_hash(f1(x=np.array([5], dtype="uint64")))


def test_float32_vs_float64_and_float16():
    assert I.frame_hash(f1(x=np.array([0.5], dtype="float32"))) != I.frame_hash(f1(x=np.array([0.5], dtype="float64")))
    assert I.frame_hash(f1(x=np.array([0.1], dtype="float32"))) != I.frame_hash(f1(x=np.array([0.1], dtype="float64")))
    assert I.frame_hash(f1(x=np.array([0.5], dtype="float16"))) != I.frame_hash(f1(x=np.array([0.5], dtype="float32")))
    assert I.frame_hash(f1(x=np.array([1.0000000000000002], dtype="float64"))) != I.frame_hash(f1(x=np.array([1.0], dtype="float64")))


def test_timezone_and_unit_and_naive_vs_aware():
    t = pd.Timestamp("2026-03-08T07:30:00Z")
    aware = lambda z: f1(t=pd.Series([t.tz_convert(z)]))
    assert I.frame_hash(aware("UTC")) == I.frame_hash(aware("America/New_York")) == I.frame_hash(aware("Asia/Kolkata"))
    assert I.frame_hash(aware("UTC")) != I.frame_hash(f1(t=pd.Series([t.tz_localize(None)])))
    for unit in ("s", "ms", "us", "ns"):
        assert I.frame_hash(f1(t=pd.Series([t]).dt.as_unit(unit))) == I.frame_hash(aware("UTC"))
    assert I.frame_hash(aware("UTC")) != I.frame_hash(f1(t=pd.Series([t + pd.Timedelta(nanoseconds=1)])))
    # sub-microsecond is preserved through ns
    assert I.frame_hash(f1(t=pd.Series([t + pd.Timedelta(nanoseconds=1)]))) != I.frame_hash(f1(t=pd.Series([t + pd.Timedelta(nanoseconds=2)])))
    # NaT is not the epoch
    assert I.frame_hash(f1(t=pd.to_datetime(pd.Series([pd.NaT])))) != I.frame_hash(f1(t=pd.to_datetime(pd.Series(["1970-01-01"]))))
    # DST: the two 01:30 of a fall-back night are different instants
    a = pd.Timestamp("2026-11-01 01:30").tz_localize("America/New_York", ambiguous=True)
    b = pd.Timestamp("2026-11-01 01:30").tz_localize("America/New_York", ambiguous=False)
    assert I.frame_hash(f1(t=pd.Series([a]))) != I.frame_hash(f1(t=pd.Series([b])))


def test_unicode_is_hashed_as_utf8_bytes_without_normalisation_and_refuses_unencodable():
    nfc, nfd = unicodedata.normalize("NFC", "é"), unicodedata.normalize("NFD", "é")
    assert nfc != nfd and I.frame_hash(f1(s=[nfc])) != I.frame_hash(f1(s=[nfd]))          # documented: no normal form applied
    assert I.frame_hash(f1(s=["日本"])) == I.frame_hash(f1(s=["日本"].copy()))
    assert I.frame_hash(f1(s=["a\u0000b"])) != I.frame_hash(f1(s=["ab"]))
    assert I.frame_hash(f1(s=["ab", ""])) != I.frame_hash(f1(s=["a", "b"]))                   # length prefix: no concatenation ambiguity
    assert I.frame_hash(f1(s=["a", "bc"])) != I.frame_hash(f1(s=["ab", "c"]))
    with pytest.raises((UnicodeEncodeError, ValueError, TypeError)):
        I.frame_hash(f1(s=["\ud800"]))
    assert I.canonical_json({"é": "日本"}) == '{"\\u00e9":"\\u65e5\\u672c"}'


def test_fail_closed_dtypes_and_names():
    for bad in (f1(x=np.array([1 + 2j])), f1(x=[1, "a"]), f1(x=[b"a"]), f1(x=[{"a": 1}]), f1(x=[pd.Timestamp("2026-01-01")]).astype(object), f1(x=pd.period_range("2026-01", periods=2, freq="M")),
                f1(x=pd.arrays.SparseArray([1.0, 0.0]))):
        with pytest.raises(TypeError):
            I.frame_hash(bad)
    with pytest.raises(TypeError):
        I.frame_hash(pd.DataFrame({1: [1]}))
    with pytest.raises(TypeError):
        I.frame_hash(pd.DataFrame([[1]], columns=pd.MultiIndex.from_tuples([("a", "b")])))
    with pytest.raises(TypeError):
        I.frame_hash([[1, 2]])
    with pytest.raises(ValueError):
        I.frame_hash(pd.DataFrame([[1, 2]], columns=["a", "a"]), column_order="sorted")
    with pytest.raises(ValueError):
        I.frame_hash(f1(a=[1]), column_order="whatever")
    # naive datetime is accepted in a frame but refused as a scalar input (documented asymmetry)
    I.frame_hash(f1(t=pd.to_datetime(["2026-01-01"])))
    with pytest.raises(ValueError):
        I.canonical_json({"t": pd.Timestamp("2026-01-01")})


def test_column_order_declared_vs_sorted_and_series_and_index_levels():
    a, b = f1(x=[1, 2], y=[3.0, 4.0]), f1(y=[3.0, 4.0], x=[1, 2])
    assert I.frame_hash(a) != I.frame_hash(b) and I.frame_hash(a, column_order="sorted") == I.frame_hash(b, column_order="sorted")
    assert I.frame_hash(a, column_order="sorted") != I.frame_hash(a)
    s = pd.Series([1, 2], name="x")
    assert I.frame_hash(s) == I.frame_hash(f1(x=[1, 2]))
    m1 = pd.DataFrame({"v": [1, 2]}, index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["p", "q"]))
    m2 = pd.DataFrame({"v": [1, 2]}, index=pd.MultiIndex.from_tuples([("a", 1), ("b", 3)], names=["p", "q"]))
    m3 = pd.DataFrame({"v": [1, 2]}, index=pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["p", "r"]))
    assert len({I.frame_hash(m1), I.frame_hash(m2), I.frame_hash(m3)}) == 3
    assert I.schema_hash(a) == I.schema_hash(f1(x=[9, 9, 9], y=[1.0, 2.0, 3.0])) != I.schema_hash(b)
    assert I.frame_hash(f1(x=[1.0])) != I.frame_hash(f1(x=[1.0]).iloc[0:0])
    assert I.frame_hash(pd.DataFrame()) != I.frame_hash(pd.DataFrame(index=[1]))


def test_canonical_json_rules():
    assert I.canonical_json({"b": 1, "a": [1.0, True, None]}) == '{"a":[1.0,true,null],"b":1}'
    assert I.canonical_json(1) != I.canonical_json(1.0) and I.canonical_json(True) != I.canonical_json(1)
    assert I.canonical_json(-0.0) == I.canonical_json(0.0) == "0.0"
    assert I.canonical_json({3, 1, 2}) == "[1,2,3]" and I.canonical_json((1, 2)) == I.canonical_json([1, 2])
    assert I.canonical_json(np.int64(2**62)) == str(2**62) and I.canonical_json(2**70) == str(2**70)
    for bad in (float("nan"), float("inf"), np.float64("-inf"), {1: 2}, b"x", object(), np.datetime64("2026-01-01"), pd.Timestamp("2026-01-01"), pd.NaT, complex(1, 1)):
        with pytest.raises((ValueError, TypeError)):
            I.canonical_json(bad)
    assert I.canonical_json(pd.Timestamp("2026-01-01T10:00:00+02:00")) == '"2026-01-01T08:00:00.000000000Z"'
    assert I.canonical_json(pd.Timestamp("2026-01-01T10:00:00Z") + pd.Timedelta(nanoseconds=7)) == '"2026-01-01T10:00:00.000000007Z"'
    assert I.canonical_hash({"a": 1}, "x") != I.canonical_hash({"a": 1}, "y")


@given(st.recursive(st.one_of(st.none(), st.booleans(), st.integers(-2**70, 2**70), st.floats(allow_nan=False, allow_infinity=False), st.text(max_size=6)),
                    lambda c: st.one_of(st.lists(c, max_size=4), st.dictionaries(st.text(max_size=4), c, max_size=4)), max_leaves=12))
@PROFILE
def test_property_canonical_json_is_a_faithful_injective_encoding(obj):
    text = I.canonical_json(obj)
    back = json.loads(text)
    assert I.canonical_json(back) == text                                  # idempotent
    def norm(x):
        if isinstance(x, float):
            return x + 0.0
        if isinstance(x, list):
            return [norm(v) for v in x]
        if isinstance(x, dict):
            return {k: norm(v) for k, v in x.items()}
        return x
    assert json.dumps(back, sort_keys=True) == json.dumps(norm(obj), sort_keys=True)


# ---------------------------------------------------------------------------------------------------------------- dataset identity
class Bundle:
    def __init__(self, **kw):
        idx = pd.bdate_range("2021-01-01", periods=30)
        rng = np.random.default_rng(1)
        px = pd.DataFrame(100 + rng.normal(0, 1, (30, 3)).cumsum(0), index=idx, columns=list("ABC"))
        self.name = "bundle"
        self.prices = px
        self.returns = px.pct_change().fillna(0.0)
        self.investable = pd.DataFrame(True, index=idx, columns=px.columns)
        self.high = self.low = self.volume = self.marks = None
        self.volume = pd.DataFrame(1e6, index=idx, columns=px.columns)
        self.macro = pd.DataFrame({"vix": np.linspace(10, 20, 30)}, index=idx)
        self.macro_meta = {"vix": {"release_lag_days": 1}}
        self.asset_class = {c: "equity" for c in px.columns}
        self.group = {}
        self.market = object()
        for k, v in kw.items():
            setattr(self, k, v)


def test_dataset_hash_changes_for_every_input_mutation_and_not_for_rename_or_market():
    ref_b = Bundle()
    h0 = I.bundle_dataset_hash(ref_b)
    assert I.bundle_dataset_hash(Bundle(name="renamed")) == h0 and I.bundle_dataset_hash(Bundle(market=object())) == h0
    muts = {}
    p = ref_b.prices.copy(); p.iloc[3, 1] *= 1.0000001; muts["price"] = Bundle(prices=p)
    v = ref_b.volume.copy(); v.iloc[:, :] += 1; muts["volume"] = Bundle(volume=v)
    m = ref_b.macro.copy(); m.iloc[7, 0] += 1e-6; muts["macro"] = Bundle(macro=m)
    muts["lag"] = Bundle(macro_meta={"vix": {"release_lag_days": 2}})
    inv = ref_b.investable.copy(); inv.iloc[2, 2] = False; muts["inv"] = Bundle(investable=inv)
    muts["class"] = Bundle(asset_class={c: "etf" for c in "ABC"})
    muts["group"] = Bundle(group={"A": "g"})
    muts["marks"] = Bundle(marks=ref_b.prices.copy())
    muts["high"] = Bundle(high=ref_b.prices.copy())
    muts["col_rename"] = Bundle(prices=ref_b.prices.rename(columns={"A": "Z"}))
    muts["row_shift"] = Bundle(prices=ref_b.prices.shift(1).bfill())
    hs = {k: I.bundle_dataset_hash(b) for k, b in muts.items()}
    assert all(h != h0 for h in hs.values()) and len(set(hs.values())) == len(hs), hs
    # role names are part of the identity: the same frame under another role is another dataset
    assert I.dataset_hash({"prices": ref_b.prices}) != I.dataset_hash({"volume": ref_b.prices})
    # absent != empty != empty value
    assert len({I.dataset_hash({"x": None}), I.dataset_hash({"x": pd.DataFrame()}), I.dataset_hash({"x": {}}), I.dataset_hash({"x": []}), I.dataset_hash({})}) == 5
    assert I.dataset_hash({"a": 1, "b": 2}) == I.dataset_hash({"b": 2, "a": 1})
    assert I.dataset_hash({"x": 1}) != I.dataset_hash({"x": 1.0}) != I.dataset_hash({"x": True})
    with pytest.raises(TypeError):
        I.dataset_hash({1: 2})
    man = I.dataset_manifest({"x": ref_b.prices, "y": 3, "z": None})
    assert set(man["parts"]) == {"x", "y", "z"} and man["dataset_hash"].startswith("dataset-v2:") and man["schema_hash"].startswith("schema-v1:")
    # changing only values leaves the schema hash alone; changing a dtype changes it
    assert I.dataset_manifest({"x": ref_b.prices * 2, "y": 3, "z": None})["schema_hash"] == man["schema_hash"]
    assert I.dataset_manifest({"x": ref_b.prices.astype("float32"), "y": 3, "z": None})["schema_hash"] != man["schema_hash"]


# ---------------------------------------------------------------------------------------------------------------- determinism across processes, hash seeds, pandas units
_DET = textwrap.dedent("""
    import sys, json
    import numpy as np, pandas as pd
    from src.dataplatform import identity as I
    idx = pd.bdate_range("2021-01-01", periods=20)
    df = pd.DataFrame({"a": np.arange(20.0), "s": ["x%d" % i for i in range(20)], "t": idx.tz_localize("UTC")}, index=idx)
    out = {"frame": I.frame_hash(df), "ds": I.dataset_hash({"p": df, "tags": {"z", "a", "m", "q"}, "d": {"k": {"b", "a"}}, "assets": ["A", "B"]}),
           "schema": I.schema_hash(df), "af": I.artifact_frame_hash(df), "unit": I.frame_hash(df.assign(t=df["t"].dt.as_unit(sys.argv[1]))) }
    print(json.dumps(out, sort_keys=True))
""")


def _run(seed: str, unit: str = "ns") -> dict:
    env = {**os.environ, "PYTHONHASHSEED": seed, "OMP_NUM_THREADS": "1"}
    return json.loads(subprocess.run([sys.executable, "-c", _DET, unit], cwd=ROOT, env=env, capture_output=True, text=True, check=True).stdout)


def test_hashes_are_identical_across_processes_hash_seeds_and_storage_units():
    outs = [_run(s) for s in ("0", "1", "12345", "random")]
    assert all(o == outs[0] for o in outs)
    assert _run("0", "us")["frame"] == outs[0]["frame"] == _run("7", "ns")["unit"]
    assert _run("0", "us")["unit"] == outs[0]["frame"]
    assert outs[0]["ds"].startswith("dataset-v2:") and outs[0]["af"].startswith("artifact-frame-v1:")


def test_hash_values_are_pinned_golden_vectors():
    """Regression pins (frame/dataset: recorded from the module; canonical_hash: independently derived); a change to any canonical rule must change the scheme string, so these must never move silently."""
    df = pd.DataFrame({"a": np.array([1, 2], dtype="int64"), "b": [0.5, np.nan], "c": ["x", None]}, index=pd.Index([10, 20], name="k"))
    assert I.frame_hash(df) == GOLDEN_FRAME
    assert I.dataset_hash({"x": df, "n": 3}) == GOLDEN_DS
    assert I.canonical_hash({"a": [1, 2.5]}, "d") == GOLDEN_CH


GOLDEN_FRAME = "767c4ae842500b1b1c54561808e709eee938696e139a1ab891730c42b21c078d"          # regression pins: recorded from the module at the verified commit (not an independent derivation)
GOLDEN_DS = "dataset-v2:94c81fde8c7af93007f39382c55814ef814d29250cd814526f77ce7707841d1b"
GOLDEN_CH = hashlib.sha256(b'd:v1\n{"a":[1,2.5]}').hexdigest()                                 # derived independently from the documented rule


# ---------------------------------------------------------------------------------------------------------------- artifacts
def test_artifact_hash_is_plain_sha256_detects_flip_and_truncation_and_refuses_text(tmp_path):
    data = os.urandom(5000)
    p = tmp_path / "a.bin"
    p.write_bytes(data)
    h = I.artifact_hash(p)
    assert h == "artifact-v1:" + hashlib.sha256(data).hexdigest() == I.artifact_hash(data) == I.artifact_hash(bytearray(data)) == I.artifact_hash(memoryview(data))
    out = subprocess.run(["sha256sum", str(p)], capture_output=True, text=True).stdout.split()[0]
    assert h == "artifact-v1:" + out
    assert I.read_verified(p, h) == data
    flipped = bytearray(data)
    flipped[2500] ^= 1
    p.write_bytes(bytes(flipped))
    with pytest.raises(I.ArtifactMismatch):
        I.read_verified(p, h)
    p.write_bytes(data[:-1])
    with pytest.raises(I.ArtifactMismatch):
        I.verify_artifact(p, h)
    p.write_bytes(data + b"\0")
    with pytest.raises(I.ArtifactMismatch):
        I.verify_artifact(p, h)
    for bad in ("abc", 5, None, [b"a"]):
        with pytest.raises(TypeError):
            I.artifact_hash(bad)
    assert I.artifact_hash(b"") == "artifact-v1:" + hashlib.sha256(b"").hexdigest()
    df = f1(a=[1, 2])
    assert I.artifact_frame_hash(df) != I.frame_hash(df) and I.artifact_frame_hash(df).startswith("artifact-frame-v1:")
    # large file chunking
    big = tmp_path / "big"
    big.write_bytes(os.urandom(3_000_000))
    assert I.artifact_hash(big, chunk=7919) == I.artifact_hash(big) == "artifact-v1:" + hashlib.sha256(big.read_bytes()).hexdigest()
    with pytest.raises(FileNotFoundError):
        I.artifact_hash(tmp_path / "missing")


# ---------------------------------------------------------------------------------------------------------------- spec_hash untouched, nothing consumes the hashes
# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. src/framework/experiments.py gained the S14.0.27 benchmark label and a migration; the corrected test pins spec_hash itself in test_verify_phase2_gatestage5_identity.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_spec_hash_and_experiment_manager_are_byte_identical_to_the_pre_phase2_commit():
    for path in ("src/framework/experiments.py", "src/framework/pipeline.py", "src/framework/data.py"):
        d = subprocess.run(["git", "diff", "16d55c5", "HEAD", "--", path], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        assert d == "", f"{path} changed since 16d55c5"
    # and since the first commit that contains it
    first = subprocess.run(["git", "log", "--reverse", "--format=%h", "--", "src/framework/experiments.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()[0]
    last_before = subprocess.run(["git", "log", "-1", "--format=%h", "16d55c5", "--", "src/framework/experiments.py"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    assert last_before
    from src.framework import experiments
    import inspect
    assert "identity" not in inspect.getsource(experiments)


# RETIRED (gate stage round 5, Dec 25): superseded premise, assertion left untouched. src/experiment/identity_v2.py and src/dataplatform/identity_v3.py now exist (Wave 2); corrected in test_verify_phase2_gatestage5_identity.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_nothing_in_src_consumes_the_identity_hashes_yet():
    hits = []
    for p in (ROOT / "src").rglob("*.py"):
        rel = p.relative_to(ROOT).as_posix()
        if rel in ("src/dataplatform/identity.py",) or "__pycache__" in rel:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        in_dp = rel.startswith("src/dataplatform/")
        if re.search(r"dataplatform\.identity|dataplatform import .*\bidentity\b|bundle_dataset_hash|artifact_frame_hash", text) or (in_dp and re.search(r"from \.identity|from \. import .*identity", text)):
            hits.append(rel)
    assert hits == [] or all(h.startswith("src/dataplatform/") for h in hits), hits
    assert hits == [], hits


def test_demo_script_reproduces_its_claims(tmp_path):
    out = subprocess.run([sys.executable, "scripts/dataplatform_identity_demo.py", "--json"], cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"})
    assert out.returncode == 0, out.stderr[-500:]
    rows = json.loads(out.stdout)
    assert len(rows) == 7 and all(r["dataset_hash_correct"] for r in rows)
    changed = [r for r in rows if "renamed" not in r["edit"]]
    assert all(r["legacy_key_unchanged"] for r in changed), "the demo's premise: the legacy key misses all six edits"
    rename = next(r for r in rows if "renamed" in r["edit"])
    assert rename["dataset_hash_unchanged"] and not rename["legacy_key_unchanged"]
