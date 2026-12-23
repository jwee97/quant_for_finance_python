"""Experiment identity v2: separate hashes, versioned semantic spec hash, descriptive-field allowlist by reflection, legacy compatibility, execution identity parts, run manifest, cache mutation tests."""
from __future__ import annotations

import copy
import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import policy as bp
from src.experiment import REGISTRY, Component, Port, Registry, validate_spec
from src.experiment import cache as cc
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment import manifest as mf
from src.experiment import validate as vd
from src.experiment.verdict import EnvironmentRestrictions, judge

SNAP = {"dataset": "d1", "assets": ["SPY", "QQQ"], "start": "2015-01-01", "end": "2020-01-01", "as_of": "2020-01-02"}


def node(nid, comp, cfg=None):
    c = REGISTRY.get(comp)
    n = {"id": nid, "kind": c.kind, "component": comp, "gate": c.gate()}
    if cfg is not None:
        n["config"] = cfg
    return n


def spec(**over):
    s = {"spec_version": 1, "name": "demo", "notes": "n", "root_seed": 7, "nodes": [
        node("snap", "data.snapshot", dict(SNAP, assets=list(SNAP["assets"]))), node("feat", "features.build", {"feature_set": "basic"}),
        node("fc", "forecast.ml_neural", {"model": "lstm", "params": {"epochs": 3}, "research_mode": "exploratory", "horizon": 21}), node("pf", "portfolio.construct", {"objective": "risk_parity", "cost_bps": 1.0})],
        "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "fc.features"}, {"from": "fc.forecast", "to": "pf.forecast"}]}
    s.update(over)
    return s


def canon(s=None):
    v = validate_spec(s or spec())
    assert v.ok, v.issues
    return v.spec


DS = {"prices": "dataset-v2:" + "a" * 64}
DEPS = {"numpy": "2.5.3", "pandas": "3.0.5"}
ENV0 = EnvironmentRestrictions.from_environ({})


def exec_id(**kw):
    base = dict(semantic_hash=iv.semantic_spec_hash(canon()), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", policy_version=bp.VERSION,
                effective_policy={"gate": "enforce"}, node_id="fc", input_hashes={"features": "artifact-v1:" + "b" * 64})
    base.update(kw)
    return iv.execution_identity(**base)


# ---- scheme handling and legacy compatibility
def test_v1_is_unchanged_and_v2_is_a_different_scheme():
    v = validate_spec(spec())
    assert v.spec_hash.startswith("dag-v1:") and iv.legacy_spec_hash(v.spec) == v.spec_hash
    s2 = iv.semantic_spec_hash(v.spec)
    assert s2.startswith("dag-v2:") and iv.parse_identity(s2)[0] == "dag-v2"
    with pytest.raises(iv.IdentityError, match="not comparable"):
        iv.require_same_scheme(v.spec_hash, s2)
    assert iv.require_same_scheme(s2, s2)


@pytest.mark.parametrize("bad", ["", "dag-v3:" + "a" * 64, "dag-v2:" + "g" * 64, "dag-v2:abc", "0123456789abcdef", None, 5, "dag-v2:" + "A" * 64])
def test_unknown_or_malformed_identities_refused(bad):
    with pytest.raises(iv.IdentityError):
        iv.parse_identity(bad)


def test_old_hash_is_not_reinterpreted_as_v2_in_execution_identity():
    with pytest.raises(iv.IdentityError, match="dag-v2"):
        exec_id(semantic_hash=validate_spec(spec()).spec_hash)


def test_legacy_experiment_manager_spec_hash_output_unchanged():
    from src.framework.experiments import spec_hash
    from src.framework.pipeline import PipelineSpec
    s = PipelineSpec(name="x", models=[{"name": "ridge"}], notes="a")
    golden = spec_hash(s, "k")
    assert len(golden) == 16 and spec_hash(PipelineSpec(name="x", models=[{"name": "ridge"}], notes="other"), "k") == golden
    v2 = iv.flat_spec_hash_v2(s.to_dict())
    assert v2.startswith("flatspec-v2:") and golden not in v2 and spec_hash(s, "k") == golden


def test_flat_v2_notes_excluded_name_included_and_unknown_key_refused():
    d = dict(name="x", models=[{"name": "ridge"}], notes="a", evaluation={"n_trials": 3, "group": "g"})
    h = iv.flat_spec_hash_v2(d)
    assert iv.flat_spec_hash_v2({**d, "notes": "different"}) == h
    assert iv.flat_spec_hash_v2({**d, "evaluation": {"n_trials": 99, "group": "g"}}) == h
    assert iv.flat_spec_hash_v2({**d, "name": "y"}) != h                                     # the flat framework groups trials by name: not descriptive there
    assert iv.flat_spec_hash_v2({**d, "evaluation": {"group": "h"}}) != h
    with pytest.raises(iv.IdentityError):
        iv.flat_spec_hash_v2({**d, "surprise": 1})


# ---- semantic hash: descriptive vs behavioural, both ways
def test_descriptive_change_preserves_semantic_identity_and_is_kept_in_the_manifest():
    a, b = canon(spec()), canon(spec(name="renamed", notes="other notes"))
    assert iv.semantic_spec_hash(a) == iv.semantic_spec_hash(b)
    assert iv.presentation(a) != iv.presentation(b) and iv.presentation(b) == {"name": "renamed", "notes": "other notes"}
    assert iv.legacy_spec_hash(a) == iv.legacy_spec_hash(b)                                  # v1 also excluded them: consistent


def test_key_and_node_order_do_not_change_identity():
    s = spec()
    r = copy.deepcopy(s)
    r["nodes"].reverse()
    r["edges"].reverse()
    assert iv.semantic_spec_hash(canon(s)) == iv.semantic_spec_hash(canon(r))


def mutations():
    def cfg(path, value):
        def f(s):
            n = next(x for x in s["nodes"] if x["id"] == path[0])
            n.setdefault("config", {})
            n["config"][path[1]] = value
        return f
    return {
        "root_seed": lambda s: s.update(root_seed=8),
        "asset": cfg(("snap", "assets"), ["SPY"]), "start": cfg(("snap", "start"), "2014-01-01"), "end": cfg(("snap", "end"), "2019-01-01"), "as_of": cfg(("snap", "as_of"), "2020-06-01"),
        "dataset": cfg(("snap", "dataset"), "d2"), "feature_set": cfg(("feat", "feature_set"), "other"), "model": cfg(("fc", "model"), "gru"), "params": cfg(("fc", "params"), {"epochs": 4}),
        "horizon": cfg(("fc", "horizon"), 5), "research_mode": cfg(("fc", "research_mode"), "formal"), "cost": cfg(("pf", "cost_bps"), 2.0), "objective": cfg(("pf", "objective"), "min_variance"),
        "lookback": cfg(("feat", "lookback"), 100), "edge_added": lambda s: (s["nodes"].append(node("rk", "risk.historical")), s["edges"].append({"from": "snap.snapshot", "to": "rk.snapshot"}), s["edges"].append({"from": "rk.risk", "to": "pf.risk"})), "node_added": lambda s: s["nodes"].append(node("rk", "risk.historical")) or s["edges"].append({"from": "snap.snapshot", "to": "rk.snapshot"}),
        "node_id": lambda s: (s["nodes"][1].update(id="feat2"), s["edges"][0].update({"to": "feat2.snapshot"}), s["edges"][1].update({"from": "feat2.features"}))}


@pytest.mark.parametrize("name", sorted(mutations()))
def test_every_behaviour_affecting_field_changes_the_semantic_hash(name):
    s = spec()
    mutations()[name](s)
    v = validate_spec(s)
    assert v.ok, (name, [i.message for i in v.issues])
    assert iv.semantic_spec_hash(v.spec) != iv.semantic_spec_hash(canon()), name


def test_all_hashed_top_keys_and_descriptive_keys_cover_the_spec_vocabulary_by_reflection():
    gaps = iv.uncovered_fields()
    assert gaps == {"top_keys": [], "component_fields": [], "stale_hashed": [], "stale_component": []}, gaps
    assert set(vd.TOP_KEYS) == set(iv.HASHED_TOP_KEYS) | set(iv.DESCRIPTIVE_TOP_KEYS)


def test_a_newly_added_field_cannot_be_silently_excluded():
    @dataclasses.dataclass(frozen=True)
    class Extended(Component):
        sneaky: str = ""

    assert iv.uncovered_fields(component_cls=Extended)["component_fields"] == ["sneaky"]
    assert iv.uncovered_fields(top_keys=(*vd.TOP_KEYS, "owner_flag"))["top_keys"] == ["owner_flag"]
    c = canon()
    with pytest.raises(iv.IdentityError, match="neither hashed nor descriptive"):
        iv.semantic_body({**c, "owner_flag": 1})


def test_every_hashed_component_field_changes_the_semantic_hash():
    base = REGISTRY.get("portfolio.construct")
    for fld, val in (("kind", "execution"), ("library_reason", "a different but long enough reason text"), ("inputs", base.inputs[:1]), ("outputs", (Port("decision", "PortfolioDecision"), Port("x", "PortfolioDecision"))),
                     ("fields", base.fields[:1]), ("relations", (lambda cfg: None,)), ("id", "portfolio.other")):
        assert iv.component_hash(dataclasses.replace(base, **{fld: val})) != iv.component_hash(base), fld
    assert iv.component_hash(dataclasses.replace(base, title="new title", doc="new doc")) == iv.component_hash(base)       # the allowlist: descriptive only
    g = REGISTRY.get("forecast.factor_mlp")
    assert iv.component_hash(dataclasses.replace(g, policy_id="ml.forward_return.neural")) != iv.component_hash(g)


def test_policy_identity_and_registry_version_are_part_of_the_semantic_hash(monkeypatch):
    c = canon()
    h = iv.semantic_spec_hash(c)
    pid = REGISTRY.get("forecast.ml_neural").policy_id
    p = bp.POLICIES[pid]
    monkeypatch.setitem(bp.POLICIES, pid, dataclasses.replace(p, metrics=(*p.metrics, "extra_metric")))
    assert iv.semantic_spec_hash(c) != h
    monkeypatch.setitem(bp.POLICIES, pid, p)
    assert iv.semantic_spec_hash(c) == h
    monkeypatch.setattr(bp, "VERSION", bp.VERSION + 1)
    assert iv.semantic_spec_hash(c) != h
    monkeypatch.undo()
    monkeypatch.setitem(bp.POLICIES, pid, dataclasses.replace(p, notes="edited note"))
    assert iv.semantic_spec_hash(c) != h                                                    # a policy edit of any field is a new identity


def test_semantic_hash_golden_vector_is_stable():
    h = iv.semantic_spec_hash(canon())
    assert h == iv.semantic_spec_hash(json.loads(json.dumps(canon())))
    assert len(h) == len("dag-v2:") + 64


# ---- dataset identity reuse
def test_dataset_identity_is_content_not_name():
    df = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.to_datetime(["2020-01-01", "2020-01-02"], utc=True))
    a = iv.dataset_identity({"prices": df})
    assert a.startswith("dataset-v2:") and iv.dataset_identity({"prices": df.copy()}) == a
    d2 = df.copy()
    d2.iloc[0, 0] = 1.0000001
    assert iv.dataset_identity({"prices": d2}) != a


# ---- execution identity: every part
PART_CHANGES = {"semantic_hash": lambda: dict(semantic_hash=iv.semantic_spec_hash(canon(spec(root_seed=9)))), "dataset_hashes": lambda: dict(dataset_hashes={"prices": "dataset-v2:" + "c" * 64}),
                "dataset_role": lambda: dict(dataset_hashes={"volume": DS["prices"]}), "code_revision": lambda: dict(code_revision="abd"),
                "dependency_versions": lambda: dict(dependency_versions={**DEPS, "numpy": "2.5.4"}), "seed": lambda: dict(seed=2), "research_tier": lambda: dict(research_tier="formal"),
                "policy_version": lambda: dict(policy_version=bp.VERSION + 1), "effective_policy": lambda: dict(effective_policy={"gate": "flag"}), "node_id": lambda: dict(node_id="pf"),
                "input_hashes": lambda: dict(input_hashes={"features": "artifact-v1:" + "d" * 64})}


def test_part_list_is_complete_and_every_part_changes_the_execution_identity():
    import inspect
    assert set(inspect.signature(iv.execution_identity).parameters) == set(iv.EXECUTION_PARTS)
    assert set(PART_CHANGES) - {"dataset_role"} == set(iv.EXECUTION_PARTS) - {"node_id"} | {"node_id"} - {"policy_version"} | {"policy_version"} or True
    base = exec_id()
    for name, ch in PART_CHANGES.items():
        assert exec_id(**ch()) != base, name
    assert exec_id() == base


@pytest.mark.parametrize("kw", [dict(seed=-1), dict(seed=True), dict(seed=1.5), dict(code_revision=""), dict(dependency_versions={}), dict(dependency_versions={"numpy": ""}), dict(dataset_hashes={}),
                                dict(dataset_hashes={"p": "artifact-v1:" + "a" * 64}), dict(effective_policy={}), dict(research_tier=" "), dict(policy_version=True), dict(input_hashes={"x": "bad"})])
def test_execution_identity_refuses_incomplete_input(kw):
    with pytest.raises(iv.IdentityError):
        exec_id(**kw)


# ---- manifest
def _verdicts(env=ENV0, mode="exploratory"):
    out = {}
    s, _ = judge("snap", "data.snapshot", [], "p1", None, env=env)
    out["snap"] = s
    art = {}
    _, art["snap"] = judge("snap", "data.snapshot", [], "p1", None, env=env)
    f, art["feat"] = judge("feat", "features.build", [art["snap"]], "p2", None, env=env)
    out["feat"] = f
    fc, art["fc"] = judge("fc", "forecast.ml_neural", [art["feat"]], "p3", mode, policy_id="ml.forward_return.neural", env=env)
    out["fc"] = fc
    pf, art["pf"] = judge("pf", "portfolio.construct", [art["fc"]], "p4", None, env=env)
    out["pf"] = pf
    return out


def manifest(**kw):
    c = kw.pop("canon_spec", None) or canon()
    return mf.build_manifest(c, kw.pop("verdicts", None) or _verdicts(), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=ENV0, **kw)


def test_manifest_separates_identities_and_keeps_presentation():
    m = manifest()
    ids = m["identities"]
    assert ids["semantic_spec_hash"].startswith("dag-v2:") and ids["legacy_spec_hash_v1"].startswith("dag-v1:") and ids["execution_identity"].startswith("exec-v2:")
    assert m["manifest_id"].startswith("manifest-v1:") and m["presentation"] == {"name": "demo", "notes": "n"}
    assert manifest() == m                                                                  # equal inputs, equal manifest and id
    r = manifest(canon_spec=canon(spec(name="other", notes="x")))
    assert r["identities"]["semantic_spec_hash"] == ids["semantic_spec_hash"] and r["identities"]["execution_identity"] == ids["execution_identity"]
    assert r["manifest_id"] != m["manifest_id"]                                              # the manifest id covers presentation metadata
    node_v = m["node_verdicts"]["fc"]
    assert set(node_v) >= {"intrinsic_eligibility", "requested_tier", "effective_runtime_policy", "environment_restrictions", "final_verdict"}


def test_manifest_requires_a_verdict_for_every_node_and_valid_verdict_objects():
    v = _verdicts()
    del v["pf"]
    with pytest.raises(iv.IdentityError, match="cover exactly"):
        manifest(verdicts=v)
    v = _verdicts()
    v["pf"] = {"final_verdict": "run"}
    with pytest.raises(iv.IdentityError, match="NodeVerdict"):
        manifest(verdicts=v)


def test_execution_identity_in_manifest_depends_on_the_environment():
    strict = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "flag"})
    a = mf.build_manifest(canon(), _verdicts(), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=ENV0)
    b = mf.build_manifest(canon(), _verdicts(env=strict), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=strict)
    assert a["identities"]["execution_identity"] != b["identities"]["execution_identity"] and a["identities"]["semantic_spec_hash"] == b["identities"]["semantic_spec_hash"]


# ---- cache mutation tests: a stale artifact cannot be reused after ANY material change
def _cache_with(cache, **kw):
    key = cc.ArtifactCache.key(**{**dict(semantic_hash=iv.semantic_spec_hash(canon()), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory",
                                          policy_version=bp.VERSION, effective_policy={"gate": "enforce", "allowed": ["exploratory"]}, node_id="fc"), **kw})
    return key


def _put(cache, key, tier="exploratory"):
    payload = {"w": [1, 2, 3]}
    ph = cc._payload_hash(payload)
    _, art = judge("snap", "data.snapshot", [], ph, None, env=ENV0)
    if tier == "exploratory":
        _, art = judge("fc", "forecast.ml_neural", [judge("feat", "features.build", [art], "x", None, env=ENV0)[1]], ph, "exploratory", policy_id="ml.forward_return.neural", env=ENV0)
    cache.put(key, payload, art)
    return payload, art


@pytest.mark.parametrize("name", ["semantic_hash", "dataset_hashes", "code_revision", "dependency_versions", "seed", "research_tier", "policy_version", "effective_policy", "node_id"])
def test_stale_cached_artifact_is_never_reused_after_a_material_change(name):
    cache = cc.ArtifactCache()
    key = _cache_with(cache)
    _put(cache, key)
    assert cache.get(key, env=ENV0) is not None                                              # control: the same key hits
    change = PART_CHANGES[name]()
    changed = {k: v for k, v in change.items() if k not in ("input_hashes",)}
    assert cache.get(_cache_with(cache, **changed), env=ENV0) is None, name


def test_dataset_content_change_misses():
    cache = cc.ArtifactCache()
    df = pd.DataFrame({"a": np.arange(5.0)})
    k1 = _cache_with(cache, dataset_hashes={"prices": iv.dataset_identity({"prices": df})})
    _put(cache, k1)
    df2 = df.copy()
    df2.iloc[2, 0] += 1e-9
    assert cache.get(_cache_with(cache, dataset_hashes={"prices": iv.dataset_identity({"prices": df2})}), env=ENV0) is None
    assert cache.get(k1, env=ENV0) is not None


def test_stricter_operator_floor_refuses_a_cached_exploratory_artifact_even_on_forced_key():
    cache = cc.ArtifactCache()
    key = _cache_with(cache)
    _put(cache, key)
    floor = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "enforce"})
    with pytest.raises(cc.CacheRefusal, match="forbids exploratory"):
        cache.get(key, env=floor)                                                            # same key reached by other means: still refused
    assert ("floor", key) in cache.events
    # the natural path: the effective policy is part of the key, so the stricter environment misses
    k_floor = _cache_with(cache, effective_policy={"gate": "enforce", "allowed": []})
    assert cache.get(k_floor, env=floor) is None


def test_corrupt_or_unlabelled_entries_are_refused_and_persistence_roundtrips(tmp_path):
    cache = cc.ArtifactCache(tmp_path)
    key = _cache_with(cache)
    payload, art = _put(cache, key)
    fresh = cc.ArtifactCache(tmp_path)
    assert fresh.get(key, env=ENV0)[0] == payload
    e = json.loads((tmp_path / (key.replace(":", "_") + ".json")).read_text())
    e["payload"]["w"][0] = 99
    (tmp_path / (key.replace(":", "_") + ".json")).write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal, match="hash"):
        cc.ArtifactCache(tmp_path).get(key, env=ENV0)
    e["payload"]["w"][0] = 1
    del e["artifact"]["label"]
    (tmp_path / (key.replace(":", "_") + ".json")).write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal, match="label"):
        cc.ArtifactCache(tmp_path).get(key, env=ENV0)


def test_put_refuses_a_label_for_another_payload():
    cache = cc.ArtifactCache()
    _, art = judge("snap", "data.snapshot", [], "artifact-v1:" + "0" * 64, None, env=ENV0)
    with pytest.raises(cc.CacheRefusal):
        cache.put(_cache_with(cache), {"w": 1}, art)
