"""INDEPENDENT VERIFICATION round 3 (temporal v3), the content-addressed node cache (P25.03.01, P25.03.02) and the retirement of the premise-changed round-2 cache controls.

The verifier wrote none of the code. Synthetic payloads and a SYNTHETIC consumed-holdout ledger built in this file (no real ledger, holdout, NVDA/MU or mllab data is read). Concurrency probes use spawned processes.

RETIRED (premise fixed by the implementer's per-directory bound, judged legitimate, replaced below):
  test_verify_phase2_temporal_v2r2_identity.py::test_documented_limitation_a_pin_lives_in_one_instance_and_is_not_persisted   -> test_a_pin_is_persisted_and_honoured_by_a_second_instance
  test_verify_phase2_temporal_v2r2_identity.py::test_the_recency_of_gets_is_not_persisted_so_a_restart_forgets_it            -> test_recency_survives_a_restart
  test_verify_phase2_temporal_v2r2_identity.py::test_two_instances_on_one_root_each_respect_the_bound_in_their_own_view_only -> test_two_instances_on_one_root_respect_one_bound
  test_verify_phase2_temporal_v2r2_identity.py::test_holdout_ledger_state_is_recorded_on_put_and_checked_on_get_with_a_synthetic_ledger -> the fail-closed matrix below (an entry stored with a ledger and no scope is now
      refused when the caller supplies none; the old test expected it to be served)
  XFAIL test_pin_a_ledger_alone_detects_nothing_about_the_consumed_assets (PIN C6): its body ends in an unconditional AssertionError so it cannot pass by construction; the behaviour it described is fixed and is
      tested for real below (test_a_ledger_alone_refuses_an_entry_with_unknown_scope_and_an_entry_with_a_consumed_scope).
"""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import threading
from pathlib import Path

import pytest

from src.benchmarks import policy as bp
from src.experiment import cache as cc
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment.verdict import EnvironmentRestrictions, judge

PERM = EnvironmentRestrictions.from_environ({})
ENF = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "enforce"})
FLAG = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "flag"})
DS = {"prices": "dataset-v3:" + "a" * 64}
DEPS = {"numpy": "2.5.3", "pandas": "3.0.5"}
POL = "ml.forward_return.neural"
SEM = "dag-v2:" + "c" * 64
BASE = dict(semantic_hash=SEM, dataset_hashes=DS, code_revision="rev1", dependency_versions=DEPS, seed=1, research_tier="exploratory", policy_version=bp.VERSION, effective_policy=PERM.as_dict(),
            node_id="fc", input_hashes={"features": "artifact-v1:" + "b" * 64})
LEDGER = {"schema": "consumed-holdouts-v1", "holdouts": [{"holdout_id": "SYN-1", "assets": ["AAA", "BBB"], "covers_from": "2020-01-01", "covers_through": "2020-12-31"}]}
LEDGER2 = {"schema": "consumed-holdouts-v1", "holdouts": LEDGER["holdouts"] + [{"holdout_id": "SYN-2", "assets": ["CCC"], "covers_from": "2021-01-01", "covers_through": "2021-12-31"}]}


def key(**kw):
    return cc.ArtifactCache.key(**{**BASE, **kw})


def art(payload, tier="exploratory", node="fc"):
    ph = cc._payload_hash(payload)
    _, snap = judge("snap", "data.snapshot", [], ph, None, env=PERM)
    v, a = judge(node, "forecast.ml_neural", [snap], ph, tier, policy_id=POL, env=PERM)
    assert a is not None, v.reasons
    return a


def put(c, k, payload=None, tier="exploratory", **kw):
    payload = {"w": [1, 2, 3]} if payload is None else payload
    c.put(k, payload, art(payload, tier), **kw)
    return payload


# ------------------------------------------------------------------------------------------------------------------ P25.03.01: hit/miss over EVERY key part (independent mutation table)
PARTS = {
    "code_revision": dict(code_revision="rev2"),
    "config(semantic spec)": dict(semantic_hash="dag-v2:" + "d" * 64),
    "input artifact hash": dict(input_hashes={"features": "artifact-v1:" + "e" * 64}),
    "input artifact set": dict(input_hashes={"features": "artifact-v1:" + "b" * 64, "extra": "artifact-v1:" + "f" * 64}),
    "dataset hash": dict(dataset_hashes={"prices": "dataset-v3:" + "9" * 64}),
    "dataset role renamed": dict(dataset_hashes={"px": "dataset-v3:" + "a" * 64}),
    "dataset engine scheme": dict(dataset_hashes={"prices": "dataset-v2:" + "a" * 64}),
    "seed": dict(seed=2),
    "dependency version": dict(dependency_versions={**DEPS, "numpy": "2.5.4"}),
    "dependency added": dict(dependency_versions={**DEPS, "scipy": "1.18.0"}),
    "research tier": dict(research_tier="formal"),
    "policy version": dict(policy_version=bp.VERSION + 1),
    "operator floor (enforce)": dict(effective_policy=ENF.as_dict()),
    "gate lowered (flag)": dict(effective_policy=FLAG.as_dict()),
    "invalid gate value": dict(effective_policy=EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "ENFORCE"}).as_dict()),
    "node id": dict(node_id="fc2"),
}


@pytest.mark.parametrize("name", sorted(PARTS))
def test_every_key_part_changes_the_key_and_a_stored_entry_misses(name):
    c = cc.ArtifactCache()
    k0 = key()
    put(c, k0)
    assert c.get(k0, env=PERM) is not None
    k1 = key(**PARTS[name])
    assert k1 != k0
    assert c.get(k1, env=PERM) is None, name


def test_the_key_is_stable_across_dict_order_and_pure():
    a = key()
    b = cc.ArtifactCache.key(**{**BASE, "dataset_hashes": dict(reversed(list(DS.items()))), "dependency_versions": dict(reversed(list(DEPS.items())))})
    assert a == b == key()
    assert len({key(seed=s) for s in range(50)}) == 50


def test_hit_returns_the_stored_payload_and_a_verified_label_and_a_second_get_is_equal():
    c = cc.ArtifactCache()
    k = key()
    p = put(c, k)
    got, a = c.get(k, env=PERM)
    assert got == p and a.payload_hash == cc._payload_hash(p) and a.label.tier == "exploratory" and a.node_id == "fc"
    assert c.get(k, env=PERM)[0] == p


def test_non_exec_v2_keys_are_a_miss_on_get_and_an_error_on_put():
    c = cc.ArtifactCache()
    for bad in ("dag-v1:" + "a" * 64, "dataset-v3:" + "a" * 64, "artifact-v1:" + "a" * 64):
        assert c.get(bad, env=PERM) is None
        with pytest.raises(iv.IdentityError):
            put(c, bad)
    for bad in ("", "x", None, 5, "exec-v2:", "exec-v2:xyz", "exec-v2:" + "A" * 64):
        with pytest.raises((iv.IdentityError, ValueError, TypeError, AttributeError)):
            c.get(bad, env=PERM)


# ------------------------------------------------------------------------------------------------------------------ corruption, torn writes, tampering, copy between keys
def _file(root, k):
    return Path(root) / (k.replace(":", "_") + ".json")


def test_every_single_byte_flip_of_a_persisted_entry_is_refused_or_changes_nothing_served(tmp_path):
    root = tmp_path / "c"
    c = cc.ArtifactCache(root)
    k = key()
    p = put(c, k, {"w": [1, 2, 3], "name": "abc"})
    f = _file(root, k)
    raw = f.read_bytes()
    served_wrong = []
    for i in range(0, len(raw), 3):
        mut = bytearray(raw)
        mut[i] ^= 0x01
        f.write_bytes(bytes(mut))
        fresh = cc.ArtifactCache(root)
        try:
            r = fresh.get(k, env=PERM)
        except (cc.CacheRefusal, ValueError):
            continue
        if r is not None and r[0] != p:
            served_wrong.append(i)
    f.write_bytes(raw)
    assert served_wrong == [], f"a modified payload was served at byte offsets {served_wrong[:5]}"


@pytest.mark.parametrize("cut", [0, 1, 10, 50, "half", "minus1"])
def test_a_torn_write_truncated_file_is_logged_and_never_served(tmp_path, cut):
    root = tmp_path / "c"
    c = cc.ArtifactCache(root)
    k = key()
    put(c, k)
    f = _file(root, k)
    raw = f.read_bytes()
    n = len(raw) // 2 if cut == "half" else (len(raw) - 1 if cut == "minus1" else cut)
    f.write_bytes(raw[:n])
    fresh = cc.ArtifactCache(root)
    assert fresh.get(k, env=PERM) is None                                                                  # a miss: the caller recomputes
    assert any(e[0] == "corrupt" for e in fresh.events)
    put(fresh, k)                                                                                          # the recompute rewrites the entry atomically
    assert fresh.get(k, env=PERM) is not None


def test_a_forged_payload_with_a_recomputed_payload_hash_is_refused_by_the_label_binding(tmp_path):
    root = tmp_path / "c"
    c = cc.ArtifactCache(root)
    k = key()
    put(c, k, {"w": [1]})
    f = _file(root, k)
    e = json.loads(f.read_text())
    e["payload"] = {"w": [999]}
    e["payload_hash"] = cc._payload_hash(e["payload"])
    f.write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal):
        cc.ArtifactCache(root).get(k, env=PERM)


def test_an_entry_file_copied_to_another_key_is_refused_a_stale_artifact_cannot_be_replayed_under_a_new_key(tmp_path):
    root = tmp_path / "c"
    c = cc.ArtifactCache(root)
    k0, k1 = key(), key(seed=2)
    put(c, k0)
    _file(root, k1).write_bytes(_file(root, k0).read_bytes())
    fresh = cc.ArtifactCache(root)
    with pytest.raises(cc.CacheRefusal):
        fresh.get(k1, env=PERM)


def test_a_formal_label_forged_into_an_exploratory_entry_is_refused_by_the_seal(tmp_path):
    root = tmp_path / "c"
    c = cc.ArtifactCache(root)
    k = key()
    put(c, k)
    f = _file(root, k)
    e = json.loads(f.read_text())
    e["artifact"]["label"]["tier"], e["artifact"]["label"]["taint"] = "formal", []
    f.write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal):
        cc.ArtifactCache(root).get(k, env=PERM)
    e["artifact"]["label"] = {k_: v for k_, v in e["artifact"]["label"].items() if k_ != "tier"}                # a dropped tier field
    f.write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal):
        cc.ArtifactCache(root).get(k, env=PERM)


def test_put_refuses_a_label_for_another_payload_and_non_json_payloads(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    a = art({"w": 1})
    with pytest.raises(cc.CacheRefusal):
        c.put(key(), {"w": 2}, a)
    for bad in ({"w": float("nan")}, {"w": float("inf")}, {"w": object()}, {1, 2}):
        with pytest.raises((ValueError, TypeError)):
            cc._payload_hash(bad)


def test_failed_put_leaves_no_temporary_file(tmp_path, monkeypatch):
    c = cc.ArtifactCache(tmp_path / "c")
    monkeypatch.setattr(os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        put(c, key())
    monkeypatch.undo()
    assert list((tmp_path / "c").glob("*.tmp")) == [] and list((tmp_path / "c").glob("exec-v2_*.json")) == []


def test_a_stray_tmp_file_from_a_killed_writer_is_never_read_as_an_entry(tmp_path):
    root = tmp_path / "c"
    c = cc.ArtifactCache(root)
    k = key()
    put(c, k)
    (root / "tmpdeadbeef.tmp").write_text('{"key": "x", "payload": {"w": 666}')
    fresh = cc.ArtifactCache(root)
    assert fresh.get(k, env=PERM)[0] == {"w": [1, 2, 3]} and len(fresh) == 1


# ------------------------------------------------------------------------------------------------------------------ concurrency
def _same_key_writer(root, wid):
    c = cc.ArtifactCache(root, max_entries=50)
    for i in range(15):
        payload = {"w": wid, "i": i}
        c.put(key(), payload, art(payload))
        got = c.get(key(), env=PERM)
        assert got is None or (cc._payload_hash(got[0]) == got[1].payload_hash)


def test_four_processes_writing_the_SAME_key_never_leave_a_corrupt_or_mismatched_entry(tmp_path):
    root = tmp_path / "c"
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_same_key_writer, args=(str(root), w)) for w in range(4)]
    [p.start() for p in ps]
    [p.join(180) for p in ps]
    assert all(p.exitcode == 0 for p in ps), [p.exitcode for p in ps]
    fresh = cc.ArtifactCache(root, max_entries=50)
    got = fresh.get(key(), env=PERM)
    assert got is not None and cc._payload_hash(got[0]) == got[1].payload_hash
    assert list(root.glob("*.tmp")) == [] and not [e for e in fresh.events if e[0] == "corrupt"]


def _bound_writer(root, wid):
    c = cc.ArtifactCache(root, max_entries=5)
    for i in range(12):
        p = {"w": wid, "i": i}
        c.put(key(seed=wid * 100 + i), p, art(p))


def test_the_per_directory_bound_holds_under_four_processes_and_two_instances(tmp_path):
    root = tmp_path / "c"
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_bound_writer, args=(str(root), w)) for w in range(4)]
    [p.start() for p in ps]
    [p.join(180) for p in ps]
    assert all(p.exitcode == 0 for p in ps)
    assert len(list(root.glob("exec-v2_*.json"))) <= 5


def test_threads_sharing_one_instance_keep_the_bound(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c", max_entries=4)
    errs = []

    def work(w):
        try:
            for i in range(10):
                p = {"w": w, "i": i}
                c.put(key(seed=w * 100 + i), p, art(p))
        except Exception as exc:                                                                            # noqa: BLE001
            errs.append(exc)
    ts = [threading.Thread(target=work, args=(w,)) for w in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errs == [] and len(list((tmp_path / "c").glob("exec-v2_*.json"))) <= 4


# ------------------------------------------------------------------------------------------------------------------ bound, eviction determinism, pins (replacements of the retired premise-changed controls)
def test_two_instances_on_one_root_respect_one_bound(tmp_path):
    a, b = cc.ArtifactCache(tmp_path / "c", max_entries=3), cc.ArtifactCache(tmp_path / "c", max_entries=3)
    for i in range(3):
        put(a, key(seed=i))
    for i in range(3, 6):
        put(b, key(seed=i))
    assert len(a) == len(b) == 3 == len(list((tmp_path / "c").glob("exec-v2_*.json")))


def test_a_pin_is_persisted_and_honoured_by_a_second_instance(tmp_path):
    a, b = cc.ArtifactCache(tmp_path / "c", max_entries=2), cc.ArtifactCache(tmp_path / "c", max_entries=2)
    k0 = key(seed=0)
    put(a, k0)
    a.pin(k0)
    for i in range(1, 6):
        put(b, key(seed=i))
    assert cc.ArtifactCache(tmp_path / "c", max_entries=2).get(k0, env=PERM) is not None                    # the other instance never evicted the pinned entry
    a.unpin(k0)
    for i in range(10, 14):
        put(b, key(seed=i))
    assert cc.ArtifactCache(tmp_path / "c", max_entries=2).get(k0, env=PERM) is None                         # unpinned, it ages out like any other


def test_recency_survives_a_restart(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c", max_entries=3)
    ks = [key(seed=i) for i in range(4)]
    for k in ks[:3]:
        put(c, k)
    c.get(ks[0], env=PERM)                                                                                  # ks[0] most recent, ks[1] least
    r = cc.ArtifactCache(tmp_path / "c", max_entries=3)                                                     # restart
    put(r, ks[3])
    got = {k: r.get(k, env=PERM) is not None for k in ks}
    assert got == {ks[0]: True, ks[1]: False, ks[2]: True, ks[3]: True}


def test_eviction_is_deterministic_across_independent_directories_and_processes(tmp_path):
    def run(root):
        c = cc.ArtifactCache(root, max_entries=4)
        ks = [key(seed=i) for i in range(10)]
        order = []
        for i, k in enumerate(ks):
            put(c, k)
            if i % 3 == 0 and i:
                c.get(ks[i - 2], env=PERM)
            if i == 5:
                c.pin(ks[5])
            order.append(sorted(x[1] for x in c.events if x[0] == "evicted"))
        return order, sorted(p.name for p in Path(root).glob("exec-v2_*.json"))
    assert run(tmp_path / "a") == run(tmp_path / "b")


def test_a_pinned_entry_is_never_evicted_and_a_full_pinned_cache_refuses_the_put_without_evicting(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    k0, k1 = key(seed=0), key(seed=1)
    put(c, k0)
    put(c, k1)
    c.pin(k0)
    c.pin(k1)
    with pytest.raises(cc.CacheRefusal, match="pinned"):
        put(c, key(seed=2))
    assert c.get(k0, env=PERM) is not None and c.get(k1, env=PERM) is not None
    assert c.evict(5) == [] and len(c) == 2


def test_pin_manifest_pins_exactly_the_execution_identity_and_protects_it_from_pressure(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    k0 = key()
    put(c, k0)
    assert c.pin_manifest({"identities": {"execution_identity": k0}}) == k0
    for i in range(1, 8):
        put(c, key(seed=i))
    assert c.get(k0, env=PERM) is not None
    with pytest.raises(KeyError):
        c.pin_manifest({"identities": {}})


def test_overwriting_an_existing_key_does_not_count_against_the_bound_nor_evict_a_neighbour(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    k0, k1 = key(seed=0), key(seed=1)
    put(c, k0)
    put(c, k1)
    put(c, k0, {"w": [9]})
    assert len(c) == 2 and c.get(k1, env=PERM) is not None and c.get(k0, env=PERM)[0] == {"w": [9]}


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, "3", None])
def test_max_entries_is_a_whole_number_of_at_least_one(bad, tmp_path):
    with pytest.raises(cc.CacheRefusal):
        cc.ArtifactCache(tmp_path / "c", max_entries=bad)


# ------------------------------------------------------------------------------------------------------------------ P25.03.02: tier, policy version, operator floor, holdout ledger
def test_same_spec_under_exploratory_then_formal_misses_and_the_exploratory_entry_is_never_served_to_the_formal_request():
    c = cc.ArtifactCache()
    ke, kf = key(research_tier="exploratory"), key(research_tier="formal")
    put(c, ke)
    assert c.get(kf, env=PERM) is None and c.get(ke, env=PERM) is not None


def test_a_policy_version_bump_invalidates_the_formal_entry(monkeypatch):
    c = cc.ArtifactCache()
    k = key(research_tier="formal", policy_version=bp.VERSION)
    put(c, k, tier="exploratory")
    monkeypatch.setattr(bp, "VERSION", bp.VERSION + 1)
    assert c.get(key(research_tier="formal", policy_version=bp.VERSION), env=PERM) is None
    assert c.get(k, env=PERM) is not None                                                                   # the old key still addresses the old entry (it is a different identity, not an overwrite)


@pytest.mark.parametrize("raw", ["enforce", "ENFORCE", "off", "", "garbage"])
def test_the_operator_floor_refuses_a_cached_exploratory_entry_even_if_the_key_is_known(raw):
    c = cc.ArtifactCache()
    k = key()
    put(c, k)
    env = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": raw})
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=env)
    assert ("floor", k) in c.events
    assert c.get(k, env=PERM) is not None


def test_a_lowered_gate_refuses_a_cached_formal_entry():
    c = cc.ArtifactCache()
    k = key(research_tier="formal")
    # a formal artifact needs a stored record: the cache only reads the label, so build the label through the public judge with a monkeypatched record is NOT used; derive a formal LABEL with the real judge via a
    # non-gated claim-bearing component (portfolio.construct over formal-eligible lineage cannot exist without a record), so build it from the real benchmark store instead.
    from tests.phase2_v3_helpers import formal_artifact
    p = {"w": [1]}
    a = formal_artifact(p)
    c.put(k, p, a)
    assert c.get(k, env=ENF)[1].label.tier == "formal"
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=FLAG)
    assert ("gate_lowered", k) in c.events


def test_the_environment_variable_drives_the_cache_gate_without_an_explicit_env(monkeypatch):
    c = cc.ArtifactCache()
    k = key()
    put(c, k)
    monkeypatch.delenv("QUANT_BENCHMARK_GATE", raising=False)
    assert c.get(k) is not None
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    with pytest.raises(cc.CacheRefusal):
        c.get(k)
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "flag")
    assert c.get(k) is not None


def test_an_entry_stored_under_a_ledger_state_is_not_served_after_the_ledger_changes():
    c = cc.ArtifactCache()
    k = key()
    put(c, k, holdout_ledger=LEDGER, assets=["ZZZ"], window=("2022-01-01T00:00:00Z", "2022-02-01T00:00:00Z"))
    assert c.get(k, env=PERM, holdout_ledger=LEDGER) is not None
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM, holdout_ledger=LEDGER2)                                                           # a plan was consumed since
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM)                                                                                   # omitting the ledger never skips the check


def test_a_ledger_alone_refuses_an_entry_with_unknown_scope_and_an_entry_with_a_consumed_scope():
    c = cc.ArtifactCache()
    k_unknown, k_consumed, k_clear = key(seed=1), key(seed=2), key(seed=3)
    put(c, k_unknown, holdout_ledger=LEDGER)                                                                 # no scope stored
    put(c, k_consumed, holdout_ledger=LEDGER, assets=["aaa"], window=("2020-06-01T00:00:00Z", "2020-07-01T00:00:00Z"))
    put(c, k_clear, holdout_ledger=LEDGER, assets=["AAA"], window=("2022-01-01T00:00:00Z", "2022-02-01T00:00:00Z"))
    with pytest.raises(cc.CacheRefusal):
        c.get(k_unknown, env=PERM, holdout_ledger=LEDGER)
    with pytest.raises(cc.CacheRefusal):
        c.get(k_consumed, env=PERM, holdout_ledger=LEDGER)
    assert c.get(k_clear, env=PERM, holdout_ledger=LEDGER) is not None


@pytest.mark.parametrize("window,hit", [(("2020-01-01T00:00:00Z", "2020-01-01T00:00:00Z"), True), (("2019-12-31T23:59:59Z", "2019-12-31T23:59:59Z"), False), (("2020-12-31T12:00:00Z", "2021-06-01T00:00:00Z"), True),
                                        (("2021-01-01T00:00:00Z", "2021-01-02T00:00:00Z"), True),                          # the exclusive end of the last covered day is treated as covered: conservative (documented in the source), not a defect
                                        (("2021-01-01T00:00:01Z", "2021-01-02T00:00:00Z"), False), (("2019-01-01T00:00:00Z", "2022-01-01T00:00:00Z"), True),
                                        (("2020-06-01T00:00:00+08:00", "2020-06-02T00:00:00+08:00"), True)])
def test_window_boundaries_of_the_consumed_ledger_overlap(window, hit):
    c = cc.ArtifactCache()
    k = key()
    put(c, k, holdout_ledger=LEDGER, assets=["ZZZ"], window=("2022-01-01T00:00:00Z", "2022-02-01T00:00:00Z"))
    if hit:
        with pytest.raises(cc.CacheRefusal):
            c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["AAA"], window=window)
    else:
        assert c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["AAA"], window=window) is not None


@pytest.mark.parametrize("bad", [None, {}, {"schema": "consumed-holdouts-v1"}, {"schema": "consumed-holdouts-v1", "holdouts": []}, {"schema": "v2", "holdouts": [{}]}, [], "x",
                                 {"schema": "consumed-holdouts-v1", "holdouts": [{"holdout_id": "a"}]}, {"schema": "consumed-holdouts-v1", "holdouts": [{"holdout_id": "a", "assets": ["A"], "covers_from": "x", "covers_through": "y"}]}])
def test_a_malformed_ledger_fails_closed_on_get(bad):
    c = cc.ArtifactCache()
    k = key()
    put(c, k)
    if bad is None:
        return
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM, holdout_ledger=bad, assets=["A"], window=("2020-01-01T00:00:00Z", "2020-01-02T00:00:00Z"))


def test_the_ledger_digest_changes_with_any_ledger_change_and_is_order_independent_in_keys():
    d = cc.holdout_ledger_digest
    assert d(LEDGER) != d(LEDGER2)
    changed = json.loads(json.dumps(LEDGER))
    changed["holdouts"][0]["covers_through"] = "2020-12-30"
    assert d(changed) != d(LEDGER)
    reordered = {"holdouts": LEDGER["holdouts"], "schema": LEDGER["schema"]}
    assert d(reordered) == d(LEDGER)


def test_the_cache_module_never_opens_or_writes_a_holdout_ledger_or_protected_data():
    import ast
    src = Path(cc.__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not any("prereg" in m or "mllab" in m or "holdout" in m for m in imports), imports
    called = {getattr(n.func, "attr", getattr(n.func, "id", "")) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not ({"load_consumed", "begin_evaluation"} & called), called
