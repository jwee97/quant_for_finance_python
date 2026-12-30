"""INDEPENDENT VERIFICATION round 4 (temporal v3 round-4 fixes), content-addressed node cache (P25.03.01): exact persisted round-trip, refusal of non-round-trippable payloads, stale-cache mutation matrix, formal ledger rule,
exec-v3 keys, crash safety. The verifier wrote none of the code. Synthetic payloads only."""
from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import pytest

from src.experiment import cache as cc
from src.experiment import identity_v2 as iv
from src.experiment.verdict import EnvironmentRestrictions
from tests.test_verify_phase2_temporal_v3_cache import BASE, DS, ENF, LEDGER, LEDGER2, PERM, POL, art, key, put
from tests.phase2_v3_helpers import formal_artifact


def _exact(a, b):
    return cc._exact(a, b)


def roundtrip(tmp_path, payload, name="c"):
    c = cc.ArtifactCache(tmp_path / name)
    k = key()
    c.put(k, payload, art(payload))
    c2 = cc.ArtifactCache(tmp_path / name)                      # a NEW instance: only the disk is shared
    got, a = c2.get(k, env=PERM)
    return got, a


SHAPES = [
    {"a": (1, 2, (3, [4, (5,)]))},
    {1: "a", 2: "b"},
    {(1, 2): "t", ("x", 3): [1]},
    {"k": {1: {"z": (1,)}}},
    b"\x00\xffbytes",
    {"b": b""},
    [b"a", (b"b",)],
    np.int64(2**40), np.int8(-3), np.uint64(2**63 + 5), np.float32(0.1), np.float64(1 / 3), np.float16(0.5), np.bool_(True),
    np.arange(6, dtype=np.int32).reshape(2, 3), np.array([0.1, -0.0, 1e30], dtype=np.float32), np.array([[True, False]]), np.zeros((0, 3)), np.array(5.0), np.array([1, 2], dtype=np.uint8),
    np.array([1.5, 2.5], dtype=">f8"),
    -0.0, 10**40, -(10**40), 1e308, 5e-324,
    {"é": 1, "日本": [2], "": 3, "a\u0000b": 4, "😀": 5},
    {"__t__": "tuple", "v": [1]}, {"__t__": "dict", "items": []}, {"__t__": 1}, {"__t__": "bytes", "v": "00"}, {"x": {"__t__": "np", "dtype": "<i8", "v": 1}},
    {1: "a", "1": "b"}, {True: "x"}, {None: 1}, {1.5: "f"}, {-0.0: "z"},
    [], {}, (), [[]], [()], "", "text",
    {"deep": [[[[[[[[1]]]]]]]]},
]


@pytest.mark.parametrize("i", range(len(SHAPES)))
def test_a_persisted_hit_is_exactly_the_stored_object(tmp_path, i):
    p = SHAPES[i]
    try:
        got, a = roundtrip(tmp_path, p)
    except cc.CacheRefusal:
        pytest.fail(f"payload shape {i} {p!r:.80} is JSON-faithful under the tagged encoding but was refused")
    assert _exact(got, p), (got, p)
    # NOTE (limitation, not a criterion): dict insertion order is not preserved by a persisted hit (keys are sorted on disk); equality and types are
    if isinstance(p, float) and p == 0:
        assert math.copysign(1, got) == math.copysign(1, p)
    if isinstance(p, np.ndarray):
        assert got.dtype == p.dtype and got.shape == p.shape and got.tobytes() == p.tobytes()
    if isinstance(p, np.generic):
        assert type(got) is type(p) and got.tobytes() == p.tobytes()


REFUSED = [
    {1, 2}, frozenset([1]), object(), lambda: 1, complex(1, 2), float("nan"), {"a": float("nan")}, [float("nan")], np.float64("nan"), np.array([np.nan]), np.datetime64("2020-01-01"), np.array(["a"]), np.array([1], dtype=object),
    np.array([1 + 2j]), bytearray(b"x"), range(3), {"a": {1, 2}}, slice(1), Path("x"), type, Exception("x"), float("inf"), -float("inf"), np.float32("inf"), np.array([np.inf]), np.timedelta64(1, "s"), memoryview(b"x"),
]


@pytest.mark.parametrize("i", range(len(REFUSED)))
def test_a_non_round_trippable_payload_is_refused_on_put_and_nothing_is_stored(tmp_path, i):
    p = REFUSED[i]
    c = cc.ArtifactCache(tmp_path / "r")
    with pytest.raises((cc.CacheRefusal, Exception)) as e:
        c.put(key(), p, art({"placeholder": 1}))
    assert isinstance(e.value, cc.CacheRefusal), f"{type(p).__name__}: refused with {type(e.value).__name__}: {e.value}"
    assert len(c) == 0 and not list((tmp_path / "r").glob("*.json"))
    assert c.get(key(), env=PERM) is None


def test_pandas_frame_and_series_are_refused(tmp_path):
    import pandas as pd
    for p in (pd.DataFrame({"a": [1]}), pd.Series([1.0]), pd.Timestamp("2020-01-01")):
        with pytest.raises(cc.CacheRefusal):
            cc._payload_hash(p)


def test_int_key_and_text_key_dicts_have_different_hashes_and_plain_json_hash_is_unchanged():
    assert cc._payload_hash({1: "a"}) != cc._payload_hash({"1": "a"})
    assert cc._payload_hash((1, 2)) != cc._payload_hash([1, 2])
    assert cc._payload_hash(b"ab") != cc._payload_hash("6162")
    import hashlib
    p = {"w": [1, 2.5, "x", None, True]}
    legacy = "artifact-v1:" + hashlib.sha256(("cache-payload/v1\n" + json.dumps(p, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)).encode("ascii")).hexdigest()
    assert cc._payload_hash(p) == legacy                                                  # old plain-JSON identities are not reinterpreted
    assert cc._payload_hash({"__t__": "tuple", "v": [1]}) != cc._payload_hash((1,))      # a collision key cannot impersonate a tagged tuple
    assert cc._payload_hash({"__t__": "bytes", "v": "00"}) != cc._payload_hash(b"\x00")
    assert cc._payload_hash(np.int64(1)) != cc._payload_hash(1) and cc._payload_hash(np.float32(1)) != cc._payload_hash(np.float64(1))
    assert cc._payload_hash(np.array([1, 2], dtype=np.int32)) != cc._payload_hash(np.array([1, 2], dtype=np.int64))
    assert cc._payload_hash(np.array([[1, 2]])) != cc._payload_hash(np.array([1, 2]))
    assert cc._payload_hash(-0.0) != cc._payload_hash(0.0)


def test_dict_insertion_order_does_not_change_the_hash_for_mixed_keys():
    a = {1: "a", "z": 2, (1, 2): 3}
    b = {(1, 2): 3, "z": 2, 1: "a"}
    assert cc._payload_hash(a) == cc._payload_hash(b)


def test_in_memory_cache_returns_the_stored_object_and_mutation_after_put_is_detected():
    c = cc.ArtifactCache()
    p = {"w": [1, 2]}
    k = key()
    c.put(k, p, art(p))
    got, _ = c.get(k, env=PERM)
    assert got is p or got == p
    p["w"].append(3)
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM)


def test_a_persisted_entry_hit_does_not_alias_the_callers_object(tmp_path):
    c = cc.ArtifactCache(tmp_path / "a")
    p = {"w": [1, 2]}
    k = key()
    c.put(k, p, art(p))
    p["w"].append(99)                                                                      # mutate the caller's object after put
    got, _ = c.get(k, env=PERM)
    assert got == {"w": [1, 2]}


def test_a_tampered_encoded_payload_is_detected_and_logged(tmp_path):
    c = cc.ArtifactCache(tmp_path / "t")
    p = {"w": (1, 2)}
    k = key()
    c.put(k, p, art(p))
    f = next((tmp_path / "t").glob("exec-v*_*.json"))
    e = json.loads(f.read_text())
    e["payload"]["w"]["v"][0] = 5
    f.write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM)
    assert ("corrupt", k) in c.events


@pytest.mark.parametrize("mut", [
    lambda e: e["payload"].__setitem__("w", {"__t__": "weird", "v": 1}),
    lambda e: e.__setitem__("payload", {"__t__": "ndarray", "dtype": "|O", "shape": [1], "v": [1]}),
    lambda e: e.__setitem__("payload", {"__t__": "ndarray", "dtype": "<i8", "shape": [-1], "v": [1]}),
    lambda e: e.__setitem__("payload", {"__t__": "ndarray", "dtype": "<i8", "shape": [2], "v": [1]}),
    lambda e: e.__setitem__("payload", {"__t__": "bytes", "v": "zz"}),
    lambda e: e.__setitem__("payload", {"__t__": "np", "dtype": "nonsense", "v": 1}),
    lambda e: e.__setitem__("payload", {"__t__": "dict", "items": [[1]]}),
    lambda e: e.__setitem__("payload", {"__t__": "dict", "items": [[[1], 2]]}),
    lambda e: e.__setitem__("payload", {"__t__": "tuple", "v": 5}),
])
def test_a_malformed_tagged_payload_on_disk_is_a_refusal_never_a_crash(tmp_path, mut):
    c = cc.ArtifactCache(tmp_path / "m")
    p = {"w": [1]}
    k = key()
    c.put(k, p, art(p))
    f = next((tmp_path / "m").glob("exec-v*_*.json"))
    e = json.loads(f.read_text())
    mut(e)
    f.write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM)


def test_decode_of_a_hostile_ndarray_cannot_allocate_unboundedly(tmp_path):
    import resource
    c = cc.ArtifactCache(tmp_path / "h")
    p = {"w": [1]}
    k = key()
    c.put(k, p, art(p))
    f = next((tmp_path / "h").glob("exec-v*_*.json"))
    e = json.loads(f.read_text())
    e["payload"] = {"__t__": "ndarray", "dtype": "<f8", "shape": [10**12], "v": [1.0]}
    f.write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM)


# ------------------------------------------------------------------------------------------------ stale-cache mutation matrix
def test_every_key_part_change_misses_and_exec_v3_vintage_changes_the_key(tmp_path):
    c = cc.ArtifactCache(tmp_path / "s")
    k = key()
    put(c, k)
    assert c.get(k, env=PERM) is not None
    variants = [dict(dataset_hashes={"prices": "dataset-v3:" + "d" * 64}), dict(semantic_hash="dag-v2:" + "d" * 64), dict(code_revision="rev2"), dict(seed=2), dict(dependency_versions={"numpy": "2.5.4", "pandas": "3.0.5"}),
                dict(research_tier="formal"), dict(policy_version=bp_next()), dict(effective_policy=ENF.as_dict()), dict(node_id="other"), dict(input_hashes={"features": "artifact-v1:" + "e" * 64})]
    for v in variants:
        k2 = key(**v)
        assert k2 != k and c.get(k2, env=PERM) is None, v
    kv = lambda vin: iv.execution_identity_v3(**{kk: BASE[kk] for kk in BASE}, data_vintage=vin)     # noqa: E731
    a, b = kv({"prices": "point_in_time"}), kv({"prices": "latest_vintage"})
    assert a != b and a.startswith("exec-v3:") and a != k
    put(c, a)
    assert c.get(a, env=PERM) is not None and c.get(b, env=PERM) is None
    assert iv.execution_identity(**BASE) == k                                          # exec-v2 value unchanged by the new scheme


def bp_next():
    from src.benchmarks import policy as bp
    return bp.VERSION + "x" if isinstance(bp.VERSION, str) else bp.VERSION + 1


def test_a_cached_exploratory_result_is_never_served_to_a_formal_request_and_floor_refuses(tmp_path):
    c = cc.ArtifactCache(tmp_path / "x")
    k = key()
    put(c, k, tier="exploratory")
    kf = key(research_tier="formal")
    assert c.get(kf, env=PERM, holdout_ledger=LEDGER) is None                              # a different research_tier is a different key: miss
    assert c.get(k, env=PERM) is not None
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=ENF)                                                                  # the operator floor refuses a cached exploratory artifact


# ------------------------------------------------------------------------------------------------ formal tier needs the ledger both ways
def test_formal_put_without_ledger_is_refused_and_get_without_ledger_is_refused(tmp_path):
    c = cc.ArtifactCache(tmp_path / "f")
    p = {"w": [1]}
    fa = formal_artifact(p)
    k = key(research_tier="formal")
    with pytest.raises(cc.CacheRefusal):
        c.put(k, p, fa)
    c.put(k, p, fa, holdout_ledger=LEDGER, assets=["ZZZ"], window=("2019-01-01T00:00:00Z", "2019-06-01T00:00:00Z"))
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=ENF)
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=ENF, holdout_ledger=LEDGER2)                                      # a different ledger state
    got, a = c.get(k, env=ENF, holdout_ledger=LEDGER)
    assert got == p and a.label.tier == "formal"
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=ENF, holdout_ledger=LEDGER, assets=["AAA"], window=("2020-03-01T00:00:00Z", "2020-04-01T00:00:00Z"))   # caller scope overlaps a consumed holdout


def test_formal_in_memory_cache_follows_the_same_ledger_rule():
    c = cc.ArtifactCache()
    p = {"w": [1]}
    fa = formal_artifact(p)
    k = key(research_tier="formal")
    with pytest.raises(cc.CacheRefusal):
        c.put(k, p, fa)
    c.put(k, p, fa, holdout_ledger=LEDGER, assets=["ZZZ"], window=("2019-01-01T00:00:00Z", "2019-06-01T00:00:00Z"))
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=ENF)


@pytest.mark.parametrize("bad", [None, {}, {"schema": "x", "holdouts": [1]}, {"schema": "consumed-holdouts-v1", "holdouts": []}, {"schema": "consumed-holdouts-v1", "holdouts": "x"}, [LEDGER]])
def test_a_malformed_or_empty_ledger_fails_closed_for_formal_get(tmp_path, bad):
    c = cc.ArtifactCache(tmp_path / "g")
    p = {"w": [1]}
    fa = formal_artifact(p)
    k = key(research_tier="formal")
    c.put(k, p, fa, holdout_ledger=LEDGER, assets=["ZZZ"], window=("2019-01-01T00:00:00Z", "2019-06-01T00:00:00Z"))
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=ENF, holdout_ledger=bad)


def test_a_ledger_tamper_by_adding_or_removing_a_holdout_is_a_miss_refusal(tmp_path):
    c = cc.ArtifactCache(tmp_path / "l")
    p = {"w": [1]}
    fa = formal_artifact(p)
    k = key(research_tier="formal")
    c.put(k, p, fa, holdout_ledger=LEDGER, assets=["ZZZ"], window=("2019-01-01T00:00:00Z", "2019-06-01T00:00:00Z"))
    import copy
    l2 = copy.deepcopy(LEDGER)
    l2["holdouts"][0]["assets"] = ["AAA"]
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=ENF, holdout_ledger=l2)
    l3 = copy.deepcopy(LEDGER)
    l3["holdouts"][0]["covers_through"] = "2020-12-30"
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=ENF, holdout_ledger=l3)


def test_editing_the_stored_tier_label_in_the_file_is_detected(tmp_path):
    c = cc.ArtifactCache(tmp_path / "e")
    k = key()
    put(c, k, tier="exploratory")
    f = next((tmp_path / "e").glob("exec-v*_*.json"))
    e = json.loads(f.read_text())
    e["artifact"]["label"]["tier"] = "formal"
    f.write_text(json.dumps(e))
    with pytest.raises((cc.CacheRefusal, Exception)):
        r = c.get(k, env=ENF, holdout_ledger=LEDGER)
        assert r is None or r[1].label.tier != "formal" or pytest.fail("a rewritten tier label was served as formal")


# ------------------------------------------------------------------------------------------------ bound, cleanup, concurrency
def test_size_bound_and_no_temp_files_left(tmp_path):
    c = cc.ArtifactCache(tmp_path / "b", max_entries=3)
    for i in range(10):
        put(c, key(seed=i), payload={"i": i})
    assert len(c) == 3 and len(list((tmp_path / "b").glob("exec-v*_*.json"))) == 3
    assert not list((tmp_path / "b").glob("*.tmp"))


def test_a_crash_during_replace_leaves_no_temp_file_and_the_old_entry_intact(tmp_path, monkeypatch):
    c = cc.ArtifactCache(tmp_path / "k")
    k = key()
    put(c, k, payload={"v": 1})
    real = os.replace

    def boom(a, b):
        raise OSError("disk gone")
    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        put(c, k, payload={"v": 2})
    monkeypatch.setattr(os, "replace", real)
    assert not list((tmp_path / "k").glob("*.tmp"))
    got, _ = cc.ArtifactCache(tmp_path / "k").get(k, env=PERM)
    assert got == {"v": 1}


def _w(args):
    root, i = args
    c = cc.ArtifactCache(root, max_entries=8)
    p = {"i": i, "t": (i, i)}
    for j in range(6):
        c.put(key(seed=(i * 10 + j) % 12), p, art(p))
    return True


def test_concurrent_writers_never_corrupt_or_exceed_the_bound(tmp_path):
    root = tmp_path / "cw"
    with mp.get_context("spawn").Pool(4) as pool:
        assert all(pool.map(_w, [(str(root), i) for i in range(4)]))
    c = cc.ArtifactCache(root, max_entries=8)
    files = list(root.glob("exec-v*_*.json"))
    assert len(files) <= 8 and not list(root.glob("*.tmp"))
    for f in files:
        e = json.loads(f.read_text())
        got, _ = c.get(e["key"], env=PERM)
        assert isinstance(got["t"], tuple)


def test_a_cache_hit_equals_a_recomputation_cache_transparency(tmp_path):
    rng = np.random.default_rng(3)

    def compute(seed):
        r = np.random.default_rng(seed)
        return {"mean": np.float64(r.standard_normal(50).mean()), "w": r.standard_normal(4), "n": (50, int(seed)), "id": {1: "a"}}
    c = cc.ArtifactCache(tmp_path / "tr")
    for s in range(5):
        p = compute(s)
        k = key(seed=s)
        c.put(k, p, art(p))
    c2 = cc.ArtifactCache(tmp_path / "tr")
    for s in range(5):
        got, _ = c2.get(key(seed=s), env=PERM)
        assert _exact(got, compute(s))


@pytest.mark.xfail(strict=True, reason="PIN T4-C1 (low): a payload holding a LONE-SURROGATE pair as text ('\\ud83d\\ude00', two code points) is stored as JSON with ensure_ascii escapes and read back as ONE code point (the emoji): the persisted hit is not the stored object, and "
                                       "the two strings share one payload hash. encode_payload does not run the JSON text through a parse, and put()'s exactness check compares decode(encode(x)) (no JSON text step), so it cannot see it")
def test_pin_a_lone_surrogate_pair_in_text_does_not_round_trip_exactly(tmp_path):
    p = {"k": "\ud83d\ude00"}
    try:
        got, _ = roundtrip(tmp_path, p, "surr")
    except cc.CacheRefusal:
        return                                                                               # refusing is also acceptable
    assert got == p, (got, p)


@pytest.mark.xfail(strict=True, reason="PIN T4-C2 (low): np.longdouble (float128) scalars and arrays escape as RecursionError (item() returns another longdouble, encode recurses), not as the named CacheRefusal; nothing is stored, but the refusal type is wrong")
@pytest.mark.parametrize("p", [np.longdouble(1), np.array([1.0], dtype=np.longdouble)])
def test_pin_longdouble_is_refused_by_name(tmp_path, p):
    c = cc.ArtifactCache(tmp_path / "ld")
    with pytest.raises(cc.CacheRefusal):
        c.put(key(), p, art({"x": 1}))
