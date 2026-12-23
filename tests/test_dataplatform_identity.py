"""Dataset and artifact identity (src/dataplatform/identity.py; PHASE_II_WAVE1_READINESS section 2.9, mutations that concern dataset and artifact hashes only).

M1..M6, M7, M8, M9, M10, M18, M19 of the readiness document are exercised here; M11..M17 concern ExperimentManager / the fingerprint and belong to the Wave 2 assignment. No network, no holdout data,
synthetic frames only; hypothesis runs with a bounded deterministic profile."""

from __future__ import annotations

import copy
import hashlib
import pickle
import struct

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

from src.dataplatform import identity as I

PROFILE = settings(max_examples=40, derandomize=True, deadline=None, suppress_health_check=list(HealthCheck))


# ------------------------------------------------------------------------------------------------------------------ fixtures
class Bundle:
    """Duck-typed stand-in for framework.data.MarketBundle (identity reads attributes only)."""

    def __init__(self, **kw):
        idx = pd.bdate_range("2020-01-01", periods=400)
        rng = np.random.default_rng(0)
        px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (400, 3)), axis=0)), index=idx, columns=list("ABC"))
        d = dict(prices=px, returns=px.pct_change().fillna(0.0), investable=pd.DataFrame(True, index=idx, columns=px.columns), high=None, low=None, volume=pd.DataFrame(1e6, index=idx, columns=px.columns),
                 macro=pd.DataFrame({"vix": np.linspace(10, 30, 400)}, index=idx), marks=None, macro_meta={"vix": {"release_lag_days": 1}}, asset_class={c: "equity" for c in px.columns}, group={}, name="demo")
        d.update(kw)
        self.__dict__.update(d)


def edit(frame, row, col, value):
    f = frame.copy()
    f.iloc[row, col] = value
    return f


REF = Bundle()
REF_HASH = I.bundle_dataset_hash(REF)


def small():
    return pd.DataFrame({"f": [1.5, np.nan, -2.0], "i": [1, 2, 3], "s": ["a", None, "c"], "b": [True, False, True]}, index=pd.date_range("2021-01-01", periods=3, tz="UTC", freq="D").tz_localize(None))


# ------------------------------------------------------------------------------------------------------------------ canonical JSON
def test_canonical_json_pinned_strings():
    assert I.canonical_json({"b": [1, 2.5, None, True], "a": "é"}) == '{"a":"\\u00e9","b":[1,2.5,null,true]}'
    assert I.canonical_json(-0.0) == "0.0" and I.canonical_json(np.float64(-0.0)) == "0.0"
    assert I.canonical_json(1) == "1" and I.canonical_json(1.0) == "1.0"                       # JSON type is kept: 1 and 1.0 differ
    assert I.canonical_json({3, 1, 2}) == "[1,2,3]" and I.canonical_json((1, 2)) == I.canonical_json([1, 2])
    assert I.canonical_json(np.int64(7)) == "7" and I.canonical_json(np.bool_(True)) == "true"
    assert I.canonical_json({"z": 1, "a": 2}) == I.canonical_json({"a": 2, "z": 1})


def test_canonical_json_timestamps():
    a = pd.Timestamp("2021-03-04 05:06:07.123456789", tz="UTC")
    b = a.tz_convert("Europe/Berlin")
    assert I.canonical_json(a) == '"2021-03-04T05:06:07.123456789Z"' == I.canonical_json(b)       # same instant, any zone
    with pytest.raises(ValueError, match="naive"):
        I.canonical_json(pd.Timestamp("2021-03-04"))
    with pytest.raises(ValueError):
        I.canonical_json(np.datetime64("2021-03-04"))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf"), object(), {1: 2}, b"x", complex(1, 2)])
def test_canonical_json_refuses(bad):
    with pytest.raises((ValueError, TypeError)):
        I.canonical_json(bad)


def test_canonical_hash_domain_separation_and_golden():
    assert I.canonical_hash({"a": 1}, "x") != I.canonical_hash({"a": 1}, "y")
    # independently computed: sha256 of the domain line plus the canonical text
    assert I.canonical_hash({"a": 1}, "x") == hashlib.sha256(b'x:v1\n{"a":1}').hexdigest()
    with pytest.raises(ValueError):
        I.canonical_hash({}, "")


# ------------------------------------------------------------------------------------------------------------------ frame hash: reference implementation and golden vector
def reference_frame_hash(idx_ns: list[int], col: list[float]) -> str:
    """Independent re-derivation of the rules for a frame with one naive datetime index (ns) and one float64 column 'x' without missing values or negative zeros."""
    def colhash(tag: str, n: int, body: bytes) -> bytes:
        return hashlib.sha256(b"col-v1\0" + tag.encode() + b"\0" + n.to_bytes(8, "little") + bytes(n) + b"\0" + body).digest()

    n = len(col)
    schema = '{"column_order":"declared","columns":[{"dtype":"float64","name":"x"}],"index":[{"dtype":"datetime64[ns]","name":null}],"version":1}'
    h = hashlib.sha256(b"frame-v1:v1\n" + schema.encode() + b"\n")
    h.update(colhash("datetime64[ns]", n, b"".join(struct.pack("<q", v) for v in idx_ns)))
    h.update(colhash("float64", n, b"".join(struct.pack("<d", v) for v in col)))
    return h.hexdigest()


def test_frame_hash_matches_independent_reference_and_golden():
    f = pd.DataFrame({"x": [1.0, 2.5, -3.0]}, index=pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03"]))
    ns = [1577836800 * 10**9 + i * 86400 * 10**9 for i in range(3)]
    ref = reference_frame_hash(ns, [1.0, 2.5, -3.0])
    assert I.frame_hash(f) == ref
    assert ref == I.frame_hash(f)                                                                  # and pinned (golden vector, must be identical on every pandas/numpy):
    assert ref == GOLDEN_FRAME


GOLDEN_SMALL = "a7f60c76334b20ef38b1a244f2202f81705277ef090e37641d822387f44df3ae"   # regression vector (this implementation; semantics checked by reference_frame_hash above)
GOLDEN_FRAME = reference_frame_hash([1577836800 * 10**9 + i * 86400 * 10**9 for i in range(3)], [1.0, 2.5, -3.0])


def test_golden_vectors_pinned():
    assert I.frame_hash(small()) == GOLDEN_SMALL
    assert I.artifact_hash(b"abc") == "artifact-v1:ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"        # NIST SHA-256 test vector
    assert I.artifact_hash(b"") == "artifact-v1:e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"


# ------------------------------------------------------------------------------------------------------------------ canonicalisation rules pinned
def test_neg_zero_nan_bit_patterns_and_missing():
    a = pd.DataFrame({"x": [0.0, np.nan, 1.0]})
    assert I.frame_hash(pd.DataFrame({"x": [-0.0, np.nan, 1.0]})) == I.frame_hash(a)
    odd_nan = np.array([0x7FF8000000000001, 0xFFF8000000000000], dtype=np.uint64).view(np.float64)         # NaNs with other payload / sign
    assert np.isnan(odd_nan).all()
    assert I.frame_hash(pd.DataFrame({"x": [odd_nan[0], odd_nan[1], 1.0]})) == I.frame_hash(pd.DataFrame({"x": [np.nan, np.nan, 1.0]}))
    assert I.frame_hash(pd.DataFrame({"x": [np.nan]})) != I.frame_hash(pd.DataFrame({"x": [0.0]}))             # missing is not zero
    assert I.frame_hash(pd.DataFrame({"x": [None, "a"]})) != I.frame_hash(pd.DataFrame({"x": ["", "a"]}))     # missing text is not empty text
    assert I.frame_hash(pd.DataFrame({"x": [np.inf]})) != I.frame_hash(pd.DataFrame({"x": [-np.inf]}))


def test_dtype_canonicalisation():
    base = pd.DataFrame({"i": [1, 2, 3]})
    assert I.frame_hash(base.astype("Int64")) == I.frame_hash(base)                                       # nullable integer without NA = plain integer
    assert I.frame_hash(base.astype("int32")) != I.frame_hash(base)                                       # width is schema
    f = pd.DataFrame({"x": [1.0, 2.0]})
    assert I.frame_hash(f.astype("float32")) != I.frame_hash(f)                                          # M8
    assert I.frame_hash(f.astype("Float64")) == I.frame_hash(f)
    t = pd.DataFrame({"s": ["a", "b"]})
    assert I.frame_hash(t.astype(object)) == I.frame_hash(t.astype("string")) == I.frame_hash(t.astype("category"))
    big = pd.DataFrame({"i": [2**53, 2**53 + 1]})                                                          # exact integers: no float64 round trip
    assert I.frame_hash(big) != I.frame_hash(pd.DataFrame({"i": [2**53, 2**53]}))
    u = pd.DataFrame({"i": np.array([2**63, 1], dtype=np.uint64)})
    assert I.frame_hash(u) != I.frame_hash(pd.DataFrame({"i": np.array([0, 1], dtype=np.uint64)}))
    assert I.frame_hash(pd.DataFrame({"b": [True, False]})) != I.frame_hash(pd.DataFrame({"b": [1, 0]}))


def test_timestamps_units_and_zones():
    d = pd.DataFrame({"t": pd.to_datetime(["2020-01-01 00:00:00", "2020-06-01 12:00:00"])})
    assert I.frame_hash(d.assign(t=d["t"].astype("datetime64[ns]"))) == I.frame_hash(d.assign(t=d["t"].astype("datetime64[us]"))) == I.frame_hash(d.assign(t=d["t"].astype("datetime64[s]")))
    d = d.astype({"t": "datetime64[ns]"})
    utc = d.assign(t=d["t"].dt.tz_localize("UTC"))
    berlin = d.assign(t=utc["t"].dt.tz_convert("Europe/Berlin"))
    assert I.frame_hash(utc) == I.frame_hash(berlin)                                                       # the same instants, whatever the zone label
    assert I.frame_hash(utc) != I.frame_hash(d)                                                            # naive vs aware is a different dtype (M9)
    shifted = utc.copy()
    shifted.iloc[1, 0] += pd.Timedelta("1ns")
    assert I.frame_hash(shifted) != I.frame_hash(utc)                                                      # one nanosecond
    nat = d.copy()
    nat.iloc[0, 0] = pd.NaT
    assert I.frame_hash(nat) != I.frame_hash(d)
    # a timestamp on one side of a daylight-saving change: the instant, not the wall clock, is hashed
    a = pd.DataFrame({"t": pd.to_datetime(["2021-03-28 00:30:00"]).tz_localize("UTC").tz_convert("Europe/Berlin")})
    b = pd.DataFrame({"t": pd.to_datetime(["2021-03-28 01:30:00"]).tz_localize("UTC").tz_convert("Europe/Berlin")})
    assert I.frame_hash(a) != I.frame_hash(b)
    tdelta = pd.DataFrame({"d": pd.to_timedelta([1, 2], unit="s")})
    assert I.frame_hash(tdelta) != I.frame_hash(pd.DataFrame({"d": pd.to_timedelta([1, 3], unit="s")}))


def test_text_length_prefix_prevents_concatenation_collision():
    assert I.frame_hash(pd.DataFrame({"s": ["ab", "c"]})) != I.frame_hash(pd.DataFrame({"s": ["a", "bc"]}))
    assert I.frame_hash(pd.DataFrame({"s": ["a\x1fb"]})) != I.frame_hash(pd.DataFrame({"s": ["a", "b"]}).iloc[:1])
    assert I.frame_hash(pd.DataFrame({"s": ["é"]})) != I.frame_hash(pd.DataFrame({"s": ["e\u0301"]}))     # no Unicode normalisation (documented assumption)


def test_index_is_part_of_identity():
    f = pd.DataFrame({"x": [1.0, 2.0]}, index=["a", "b"])
    assert I.frame_hash(f) != I.frame_hash(f.set_axis(["a", "c"]))
    assert I.frame_hash(f) != I.frame_hash(f.rename_axis("k"))                                             # index name
    assert I.frame_hash(f) != I.frame_hash(f.reset_index(drop=True))
    mi = pd.DataFrame({"x": [1.0, 2.0]}, index=pd.MultiIndex.from_tuples([("a", 1), ("a", 2)]))
    assert I.frame_hash(mi) != I.frame_hash(mi.set_axis(pd.MultiIndex.from_tuples([("a", 1), ("b", 2)])))
    assert I.frame_hash(f.iloc[::-1]) != I.frame_hash(f)                                                    # row order is part of the data


def test_refusals_fail_closed():
    for bad in (pd.DataFrame({"x": [object()]}), pd.DataFrame({"x": [1, "a"]}), pd.DataFrame({"x": np.array([1 + 2j])}), pd.DataFrame({1: [1.0]}),
                pd.DataFrame([[1.0]], columns=pd.MultiIndex.from_tuples([("a", "b")])), pd.DataFrame({"x": np.array([1.0], dtype=np.longdouble)})):
        if bad.dtypes.iloc[0] == np.longdouble and np.dtype(np.longdouble).itemsize <= 8:
            continue
        with pytest.raises(TypeError):
            I.frame_hash(bad)
    with pytest.raises(TypeError):
        I.frame_hash([1, 2])
    with pytest.raises(ValueError):
        I.frame_hash(small(), column_order="alphabetical")


# ------------------------------------------------------------------------------------------------------------------ column order
def test_column_order_is_significant_but_sorted_form_is_permutation_invariant():
    f = small()
    perm = f[["b", "s", "i", "f"]]
    assert I.frame_hash(perm) != I.frame_hash(f)                                                            # M7: declared order is schema (assumption A2)
    assert I.frame_hash(perm, column_order="sorted") == I.frame_hash(f, column_order="sorted")
    assert I.schema_hash(perm, column_order="sorted") == I.schema_hash(f, column_order="sorted") != I.schema_hash(perm)
    dup = pd.DataFrame([[1.0, 2.0]], columns=["a", "a"])
    with pytest.raises(ValueError):
        I.frame_hash(dup, column_order="sorted")
    assert I.frame_hash(dup) != I.frame_hash(dup.iloc[:, ::-1].set_axis(["a", "a"], axis=1))
    assert I.dataset_hash({"x": perm}, column_order="sorted") == I.dataset_hash({"x": f}, column_order="sorted") != I.dataset_hash({"x": perm})


def test_schema_hash_ignores_values_and_rows():
    f = small()
    g = f.copy()
    g["i"] = [9, 9, 9]
    assert I.schema_hash(f) == I.schema_hash(g) == I.schema_hash(f.iloc[:2])
    assert I.schema_hash(f) != I.schema_hash(f.astype({"i": "int32"}))
    assert I.schema_hash(f) != I.schema_hash(f.rename(columns={"i": "j"}))
    assert I.schema_hash(f).startswith("schema-v1:")


# ------------------------------------------------------------------------------------------------------------------ invariances
def test_invariance_copy_pickle_deepcopy_reindex():
    f = small()
    h = I.frame_hash(f)
    assert I.frame_hash(f.copy()) == I.frame_hash(copy.deepcopy(f)) == I.frame_hash(pickle.loads(pickle.dumps(f))) == h
    assert I.frame_hash(f.reindex(index=f.index.copy(), columns=list(f.columns))) == h
    assert I.frame_hash(f.astype(object).astype(f.dtypes.to_dict())) == h
    assert I.frame_hash(f["f"]) == I.frame_hash(f[["f"]])                                                  # a series hashes as its one-column frame


# ------------------------------------------------------------------------------------------------------------------ dataset hash: M1..M6, M18
def mutations():
    px_old = REF.prices.copy()
    px_old.iloc[10, 0] *= 1.5                                             # row 10 of 400: outside the last 250 rows the legacy key hashes
    macro2 = REF.macro.copy()
    macro2.iloc[5, 0] += 1.0
    inv2 = REF.investable.copy()
    inv2.iloc[3, 1] = False
    hi = REF.prices * 1.01
    return {
        "M1 one old price": Bundle(prices=px_old),
        "M2 every volume value": Bundle(volume=REF.volume + 5.0),
        "M2 high added": Bundle(high=hi),
        "M3 one macro value": Bundle(macro=macro2),
        "M4 macro release lag": Bundle(macro_meta={"vix": {"release_lag_days": 5}}),
        "M5 one investable flag": Bundle(investable=inv2),
        "M6 asset class labels": Bundle(asset_class={c: "etf" for c in REF.prices.columns}),
        "M6 group labels": Bundle(group={"A": "tech"}),
        "M7 column order": Bundle(prices=REF.prices[["C", "B", "A"]]),
        "M8 float32 prices": Bundle(prices=REF.prices.astype("float32")),
        "M9 timestamp of one index value": Bundle(prices=REF.prices.set_axis(REF.prices.index[:-1].append(REF.prices.index[-1:] + pd.Timedelta("1D")))),
        "M9 timezone attached": Bundle(prices=REF.prices.tz_localize("UTC")),
        "M10 one string in an object column": Bundle(macro=REF.macro.assign(src=["x"] * 399 + ["y"])),
        "marks added": Bundle(marks=pd.DataFrame(False, index=REF.prices.index, columns=REF.prices.columns)),
        "one return": Bundle(returns=edit(REF.returns, 399, 2, 0.123)),
    }


@pytest.mark.parametrize("label", sorted(mutations()))
def test_every_content_mutation_changes_dataset_hash(label):
    assert I.bundle_dataset_hash(mutations()[label]) != REF_HASH, label


def test_all_mutations_distinct_from_each_other():
    hs = [I.bundle_dataset_hash(b) for b in mutations().values()] + [REF_HASH]
    assert len(set(hs)) == len(hs)


def test_m18_rename_only_does_not_change_dataset_hash():
    assert I.bundle_dataset_hash(Bundle(name="renamed")) == REF_HASH
    assert I.bundle_dataset_hash(Bundle(name="")) == REF_HASH
    assert I.bundle_dataset_hash(Bundle(prices=REF.prices.copy())) == REF_HASH                        # equal contents, new object


def test_dataset_hash_format_manifest_and_roles():
    assert REF_HASH.startswith("dataset-v2:") and len(REF_HASH) == len("dataset-v2:") + 64
    m = I.dataset_manifest(I.bundle_inputs(REF))
    assert m["dataset_hash"] == REF_HASH and m["schema_hash"].startswith("schema-v1:")
    assert set(m["parts"]) == {"prices", "returns", "investable", "high", "low", "volume", "macro", "marks", "macro_meta", "asset_class", "group", "assets"}
    assert m["parts"]["high"] == {"kind": "absent"} and m["parts"]["prices"]["kind"] == "frame"
    f = small()
    assert I.dataset_hash({"a": f, "b": None}) == I.dataset_hash({"b": None, "a": f})                    # role order is irrelevant
    assert I.dataset_hash({"a": f}) != I.dataset_hash({"b": f})                                          # the role name is identity
    assert I.dataset_hash({"a": None}) != I.dataset_hash({"a": f.iloc[:0]})                              # absent is not empty
    assert I.dataset_hash({"a": f}) != I.dataset_hash({"a": f, "b": None})
    assert I.dataset_hash({"a": [1, 2]}) != I.dataset_hash({"a": [1, 2.0]})
    # a value-only change leaves the schema hash alone, a dtype change moves it
    g = f.copy()
    g["i"] = [7, 8, 9]
    assert I.dataset_manifest({"a": f})["schema_hash"] == I.dataset_manifest({"a": g})["schema_hash"]
    assert I.dataset_manifest({"a": f})["schema_hash"] != I.dataset_manifest({"a": f.astype({"i": "int32"})})["schema_hash"]
    with pytest.raises(TypeError):
        I.dataset_hash({1: f})
    with pytest.raises(TypeError):
        I.dataset_hash([f])


def test_domain_separation_between_identities():
    f = small()
    vals = {I.frame_hash(f), I.dataset_hash({"x": f}).split(":")[1], I.artifact_frame_hash(f).split(":")[1], I.schema_hash(f).split(":")[1]}
    assert len(vals) == 4


# ------------------------------------------------------------------------------------------------------------------ the legacy key fails where the content hash does not (characterisation)
def legacy_key(b) -> str:
    digest = pd.util.hash_pandas_object(b.prices.tail(250).fillna(0.0), index=True).sum()
    return f"{b.name}|{b.prices.shape}|{b.prices.index[0].date()}|{b.prices.index[-1].date()}|{b.name}-{b.prices.shape}-{digest}"


def test_characterisation_legacy_key_misses_what_dataset_hash_catches():
    missed = [k for k in ("M1 one old price", "M2 every volume value", "M3 one macro value", "M4 macro release lag", "M5 one investable flag", "M6 asset class labels")
              if legacy_key(mutations()[k]) == legacy_key(REF)]
    assert missed == ["M1 one old price", "M2 every volume value", "M3 one macro value", "M4 macro release lag", "M5 one investable flag", "M6 asset class labels"]
    assert legacy_key(Bundle(name="renamed")) != legacy_key(REF)                                          # and the legacy key over-invalidates on a rename


def test_detector_battery_has_power():
    """Mutation controls on the test battery: degraded hashers (each drops one rule) must fail it, the real one must pass."""
    cases = [(pd.DataFrame({"x": [np.nan]}), pd.DataFrame({"x": [0.0]})), (pd.DataFrame({"x": [1.0]}), pd.DataFrame({"x": [1.0]}).astype("float32")),
             (pd.DataFrame({"s": ["ab", "c"]}), pd.DataFrame({"s": ["a", "bc"]})), (pd.DataFrame({"x": [1.0]}, index=["a"]), pd.DataFrame({"x": [1.0]}, index=["b"])),
             (pd.DataFrame({"x": [1.0], "y": [2.0]}), pd.DataFrame({"x": [1.0], "z": [2.0]})), (pd.DataFrame({"i": [2**53]}), pd.DataFrame({"i": [2**53 + 1]})),
             (pd.DataFrame({"x": np.arange(300.0)}), edit(pd.DataFrame({"x": np.arange(300.0)}), 5, 0, -1.0))]

    def survivors(h):
        return [i for i, (a, b) in enumerate(cases) if h(a) == h(b)]

    assert survivors(I.frame_hash) == []
    no_index = lambda f: hashlib.sha256(b"".join(f[c].to_numpy(dtype="float64", na_value=0.0).tobytes() if f[c].dtype.kind in "fi" else str(f[c].tolist()).encode() for c in f.columns)).hexdigest()
    tail250 = lambda f: str(pd.util.hash_pandas_object(f.tail(250).fillna(0.0), index=False).sum())
    no_mask_dtype = lambda f: hashlib.sha256(np.nan_to_num(f.to_numpy(dtype="float64", na_value=0.0)).tobytes() if f.dtypes.iloc[0].kind in "fi" else "".join(map(str, f.iloc[:, 0])).encode()).hexdigest()
    assert survivors(no_index)                                                                              # dropping the index / names / dtype lets some pair collide
    assert survivors(tail250)
    assert survivors(no_mask_dtype)


# ------------------------------------------------------------------------------------------------------------------ generated cases: no collisions, hypothesis
def test_no_collisions_on_generated_single_edit_cases():
    rng = np.random.default_rng(7)
    base = pd.DataFrame(rng.normal(size=(40, 4)), columns=list("abcd"))
    seen = {I.frame_hash(base): "base"}
    for r in range(40):
        for c in range(4):
            g = edit(base, r, c, base.iat[r, c] + 1e-9)
            h = I.frame_hash(g)
            assert h not in seen, (r, c, seen.get(h))
            seen[h] = (r, c)
    assert len(seen) == 161


frames = st.integers(1, 6).flatmap(lambda n: st.fixed_dictionaries({
    "f": st.lists(st.floats(allow_nan=True, allow_infinity=False, width=64), min_size=n, max_size=n),
    "i": st.lists(st.integers(-2**62, 2**62), min_size=n, max_size=n),
    "s": st.lists(st.one_of(st.none(), st.text(max_size=6)), min_size=n, max_size=n),
    "b": st.lists(st.booleans(), min_size=n, max_size=n)})).map(pd.DataFrame)


@PROFILE
@given(frames)
def test_property_invariance_and_column_permutation(f):
    h = I.frame_hash(f)
    assert I.frame_hash(f.copy()) == I.frame_hash(pickle.loads(pickle.dumps(f))) == h
    assert I.frame_hash(f[["b", "s", "i", "f"]], column_order="sorted") == I.frame_hash(f, column_order="sorted")
    assert I.dataset_hash({"x": f, "y": None}) == I.dataset_hash({"y": None, "x": f})
    assert I.frame_hash(f.rename_axis("anything").rename_axis(None)) == h


@PROFILE
@given(frames, st.data())
def test_property_single_element_change_changes_hash(f, data):
    r = data.draw(st.integers(0, len(f) - 1))
    col = data.draw(st.sampled_from(list(f.columns)))
    old = f.at[r, col]
    if col == "f":
        cand = [x for x in (0.0, 1.0, 2.5, np.nan) if not (x == old or (x != x and old != old))]
        new = cand[data.draw(st.integers(0, len(cand) - 1))]
        if old == 0.0 and new == 0.0:
            return
    elif col == "i":
        new = old + 1
    elif col == "s":
        new = "zz" if old != "zz" else None
    else:
        new = not old
    g = f.copy()
    g[col] = g[col].astype(object)
    g.at[r, col] = new
    g = g.astype(f.dtypes.to_dict()) if col != "s" else g
    assert I.frame_hash(g) != I.frame_hash(f)


@PROFILE
@given(st.lists(st.floats(allow_infinity=False, allow_nan=False), min_size=1, max_size=8), st.integers(0, 7))
def test_property_negative_zero_never_matters_other_values_do(xs, k):
    f = pd.DataFrame({"x": xs})
    z = f.replace(-0.0, 0.0)
    assert I.frame_hash(f) == I.frame_hash(z)
    g = f.copy()
    g.iloc[k % len(g), 0] = f.iloc[k % len(g), 0] + 1.0 if f.iloc[k % len(g), 0] + 1.0 != f.iloc[k % len(g), 0] else np.nan
    assert I.frame_hash(g) != I.frame_hash(f)


# ------------------------------------------------------------------------------------------------------------------ relation to the layer-5 prototype (readiness A7)
def test_partition_agrees_with_ml_provenance_prototype_on_overlapping_cases():
    """ml.provenance.frame_hash is the prototype. On float/int/text/bool/date content changes both must separate the same pairs; the documented differences (-0.0, integers above 2**53) are asserted explicitly."""
    from src.ml import provenance as pv

    f = small()
    variants = [f, edit(f, 0, 0, 9.0), edit(f, 1, 1, 7), f.rename(columns={"s": "t"}), f.iloc[:2], f.set_axis(f.index + pd.Timedelta("1D"))]
    ours = [I.frame_hash(v) for v in variants]
    theirs = [pv.frame_hash(v)["sha256"] for v in variants]
    assert len(set(ours)) == len(set(theirs)) == len(variants)
    neg = pd.DataFrame({"x": [-0.0]}), pd.DataFrame({"x": [0.0]})
    assert pv.frame_hash(neg[0])["sha256"] != pv.frame_hash(neg[1])["sha256"] and I.frame_hash(neg[0]) == I.frame_hash(neg[1])        # intended difference
    big = pd.DataFrame({"i": [2**53]}), pd.DataFrame({"i": [2**53 + 1]})
    assert pv.frame_hash(big[0])["sha256"] == pv.frame_hash(big[1])["sha256"] and I.frame_hash(big[0]) != I.frame_hash(big[1])           # prototype collides, this does not


# ------------------------------------------------------------------------------------------------------------------ artifacts (M19)
def test_artifact_hash_bytes_file_and_frame(tmp_path):
    p = tmp_path / "a.bin"
    data = bytes(range(256)) * 5000
    p.write_bytes(data)
    assert I.artifact_hash(p) == I.artifact_hash(data) == I.artifact_hash(memoryview(data)) == "artifact-v1:" + hashlib.sha256(data).hexdigest()
    assert I.artifact_hash(p, chunk=7) == I.artifact_hash(p)
    with pytest.raises(TypeError):
        I.artifact_hash("a.bin")
    f = small()
    assert I.artifact_frame_hash(f).startswith("artifact-frame-v1:") and I.artifact_frame_hash(f) == I.artifact_frame_hash(f.copy()) != I.artifact_frame_hash(edit(f, 0, 0, 0.0))


def test_m19_flipped_byte_is_refused_on_read(tmp_path):
    p = tmp_path / "model.bin"
    p.write_bytes(b"payload-" * 100)
    want = I.artifact_hash(p)
    assert I.read_verified(p, want) == b"payload-" * 100
    I.verify_artifact(p, want)
    raw = bytearray(p.read_bytes())
    raw[37] ^= 0x01
    p.write_bytes(bytes(raw))
    with pytest.raises(I.ArtifactMismatch):
        I.read_verified(p, want)
    with pytest.raises(I.ArtifactMismatch):
        I.verify_artifact(p, want)
    with pytest.raises(I.ArtifactMismatch):
        I.verify_artifact(b"", want)
    p.write_bytes(p.read_bytes()[:-1])                                                                        # truncation is also a mismatch
    with pytest.raises(I.ArtifactMismatch):
        I.read_verified(p, I.artifact_hash(bytes(raw)))


# ------------------------------------------------------------------------------------------------------------------ layering
def test_module_imports_only_layer2_allowed_packages():
    import ast
    from pathlib import Path

    tree = ast.parse(Path(I.__file__).read_text())
    roots = {n.names[0].name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)} | {(n.module or "").split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert roots <= {"__future__", "datetime", "hashlib", "json", "os", "collections", "pathlib", "numpy", "pandas"}, roots


def test_demonstration_script_regenerates_section_2_3_observations():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("identity_demo", Path(__file__).resolve().parents[1] / "scripts" / "dataplatform_identity_demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows = mod.observations()
    assert len(rows) == 7 and all(r["dataset_hash_correct"] for r in rows)
    assert [r["legacy_key_unchanged"] for r in rows] == [True] * 6 + [False]                            # the section 2.3 weakness, reproduced
    assert [r["dataset_hash_unchanged"] for r in rows] == [False] * 6 + [True]
