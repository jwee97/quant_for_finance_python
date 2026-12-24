"""INDEPENDENT VERIFICATION of src/experiment/identity_v2.py, run_manifest.py and cache.py: five identities reproduced independently, field coverage by reflection (mutants), collision tests, legacy byte-identity at
the base commit, dataset identity across pandas/Arrow/DuckDB/Polars, execution-identity mutation matrix, cache poisoning / concurrency / torn writes. Verifier wrote none of the code. Synthetic data only."""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import inspect
import json
import math
import os
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.benchmarks import policy as bp
from src.dataplatform import identity as di
from src.experiment import REGISTRY, validate_spec
from src.experiment import cache as cc
from src.experiment import config as cfg
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment import validate as vd
from src.experiment.verdict import EnvironmentRestrictions, judge

REPO = Path(__file__).resolve().parents[1]
BOUNDED = settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow], derandomize=True)
SNAP = {"dataset": "d1", "assets": ["SPY", "QQQ"], "start": "2015-01-01", "end": "2020-01-01", "as_of": "2020-01-02"}
PERM = EnvironmentRestrictions.from_environ({})
ENF = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "enforce"})
FLAG = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "flag"})
DS = {"prices": "dataset-v2:" + "a" * 64}
DEPS = {"numpy": "2.5.3", "pandas": "3.0.5"}


def node(nid, comp, cfgd=None):
    c = REGISTRY.get(comp)
    n = {"id": nid, "kind": c.kind, "component": comp, "gate": c.gate()}
    if cfgd is not None:
        n["config"] = cfgd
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


def own_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True)


def own_hash(domain: str, obj) -> str:
    return hashlib.sha256(f"{domain}/v{cfg.CANONICAL_VERSION}\n{own_json(obj)}".encode("ascii")).hexdigest()


def exec_kw(**kw):
    base = dict(semantic_hash=kw.get("semantic_hash") or iv.semantic_spec_hash(canon()), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", policy_version=bp.VERSION,
                effective_policy={"gate": "enforce"}, node_id="fc", input_hashes={"features": "artifact-v1:" + "b" * 64})
    base.update(kw)
    return base


def exec_id(**kw):
    return iv.execution_identity(**exec_kw(**kw))


# ------------------------------------------------------------------------------------------------------------------ the five identities, reproduced independently
def test_semantic_hash_is_reproduced_with_an_independent_canonical_json_and_sha256():
    c = canon()
    body = iv.semantic_body(c)
    assert iv.semantic_spec_hash(c) == "dag-v2:" + own_hash("experiment-dag-semantic", body)
    assert {k for k in body} == {"semantic_version", "spec_version", "root_seed", "nodes", "edges"}                              # name and notes are NOT in the hashed body
    assert all("component_definition" in n and "policy_identity" in n for n in body["nodes"])
    by = {n["id"]: n for n in body["nodes"]}
    assert by["fc"]["policy_identity"]["id"] == "ml.forward_return.neural" and by["snap"]["policy_identity"] is None


def test_execution_identity_is_reproduced_independently_and_covers_every_declared_part():
    kw = exec_kw()
    want = "exec-v2:" + own_hash("experiment-execution-v2", {k: kw[k] for k in ("semantic_hash", "dataset_hashes", "code_revision", "dependency_versions", "seed", "research_tier", "policy_version", "effective_policy",
                                                                                "node_id", "input_hashes")})
    assert iv.execution_identity(**kw) == want
    assert set(inspect.signature(iv.execution_identity).parameters) == set(iv.EXECUTION_PARTS)


def test_manifest_id_and_dataset_identity_and_artifact_identity_are_reproduced_independently():
    m = mf.build_manifest(canon(), _verdicts(), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)
    body = {k: v for k, v in m.items() if k != "manifest_id"}
    assert m["manifest_id"] == "manifest-v1:" + own_hash("experiment-manifest", body)
    df = pd.DataFrame({"a": [1.0, 2.5], "b": ["x", None]})
    man = di.dataset_manifest({"prices": df})
    assert iv.dataset_identity({"prices": df}) == man["dataset_hash"] and man["dataset_hash"].startswith("dataset-v2:")
    payload = b"abc"
    assert di.artifact_hash(payload) == di.artifact_hash(payload) and di.artifact_hash(payload) != di.artifact_hash(b"abd")


def _verdicts(env=PERM, mode="exploratory"):
    _, snap = judge("snap", "data.snapshot", [], "p1", None, env=env)
    out = {"snap": judge("snap", "data.snapshot", [], "p1", None, env=env)[0]}
    v, feat = judge("feat", "features.build", [snap], "p2", None, env=env)
    out["feat"] = v
    v, fc = judge("fc", "forecast.ml_neural", [feat], "p3", mode, policy_id="ml.forward_return.neural", env=env)
    out["fc"] = v
    v, _ = judge("pf", "portfolio.construct", [fc], "p4", None, env=env)
    out["pf"] = v
    return out


# ------------------------------------------------------------------------------------------------------------------ descriptive allowlist and field coverage by reflection
def test_name_and_notes_do_not_change_the_semantic_hash_but_every_other_top_key_does():
    h = iv.semantic_spec_hash(canon())
    assert iv.semantic_spec_hash(canon(spec(name="another", notes="completely different notes\nline2"))) == h
    assert iv.semantic_spec_hash(canon(spec(root_seed=8))) != h
    s = spec()
    s["nodes"][2]["config"]["params"]["epochs"] = 4
    assert iv.semantic_spec_hash(canon(s)) != h
    s = spec()
    s["edges"] = s["edges"][:2] + [{"from": "feat.features", "to": "pf.forecast"}] if False else s["edges"]
    s["nodes"][0]["id"] = "snap2"
    s["edges"][0]["from"] = "snap2.snapshot"
    assert iv.semantic_spec_hash(canon(s)) != h                                                                                  # node ids are hashed: a rename is a different spec (conservative)


def test_reflection_reports_a_new_component_field_and_a_new_top_key_so_they_cannot_be_silently_excluded():
    assert iv.uncovered_fields() == {"top_keys": [], "component_fields": [], "stale_hashed": [], "stale_component": []}
    comp_cls = type(REGISTRY.get("forecast.ml_neural"))

    @dataclasses.dataclass(frozen=True)
    class Mutant(comp_cls):                                                                                                      # type: ignore[valid-type,misc]
        extra_behaviour: str = "x"

    assert iv.uncovered_fields(component_cls=Mutant)["component_fields"] == ["extra_behaviour"]
    assert iv.uncovered_fields(top_keys=vd.TOP_KEYS + ("budget",))["top_keys"] == ["budget"]
    assert iv.uncovered_fields(top_keys=vd.TOP_KEYS[:-1])["stale_hashed"] == [vd.TOP_KEYS[-1]]
    with pytest.raises(iv.IdentityError, match="neither hashed nor descriptive"):
        iv.semantic_body({**canon(), "budget": 5})
    with pytest.raises(iv.IdentityError, match="lacks"):
        iv.semantic_body({k: v for k, v in canon().items() if k != "edges"})


@pytest.mark.parametrize("fld", iv.COMPONENT_HASHED_FIELDS)
def test_every_hashed_component_field_changes_the_component_hash_when_mutated(fld):
    c = REGISTRY.get("forecast.ml_neural")
    base = iv.component_hash(c)
    m = copy.copy(c)
    cur = getattr(c, fld)
    new = {"id": "x.y", "kind": "adapter", "inputs": (), "outputs": (), "fields": (), "relations": ("zz",), "policy_id": "other.policy", "library_reason": "a different reason text for the test", "adapter": "other",
           "bound": None}[fld]
    if new == cur:
        new = "zzz-different"
    object.__setattr__(m, fld, new)
    assert iv.component_hash(m) != base, fld


@pytest.mark.parametrize("fld", iv.COMPONENT_DESCRIPTIVE_FIELDS)
def test_descriptive_component_fields_do_not_change_the_hash(fld):
    c = REGISTRY.get("forecast.ml_neural")
    m = copy.copy(c)
    object.__setattr__(m, fld, "something else entirely")
    assert iv.component_hash(m) == iv.component_hash(c)


def test_a_role_change_changes_the_component_hash_and_policy_edits_change_the_semantic_hash(monkeypatch):
    c = REGISTRY.get("features.build")
    base = iv.component_hash(c)
    monkeypatch.setitem(inh.ROLE_TABLE, "features.build", "neutral_library_utility")
    assert iv.component_hash(c) != base
    h = iv.semantic_spec_hash(canon())
    monkeypatch.setattr(bp, "VERSION", bp.VERSION + 1)
    assert iv.semantic_spec_hash(canon()) != h


def test_name_and_notes_are_used_by_no_logic_in_the_experiment_package_beyond_validation_and_hashing():
    """Strict-descriptive audit (no executor exists yet): outside validate/identity/config nothing in src/experiment reads a spec 'name' or 'notes'; selection/ordering/eligibility ignore them."""
    for f in sorted((REPO / "src" / "experiment").glob("*.py")):
        if f.name in ("validate.py", "identity_v2.py", "config.py", "__init__.py", "__main__.py"):
            continue
        text = f.read_text(encoding="utf-8")
        assert '"notes"' not in text and "['notes']" not in text, f.name
        assert '["name"]' not in text and ".get(\"name\")" not in text, f.name
    a, b = validate_spec(spec(name="a")), validate_spec(spec(name="zzz", notes="other"))
    assert a.schedule == b.schedule and a.tiers == b.tiers and [i for i in a.issues] == [i for i in b.issues]
    ra = [judge("fc", "forecast.ml_neural", [], "h", "exploratory", policy_id="ml.forward_return.neural", env=PERM)[0].as_dict() for _ in range(2)]
    assert ra[0] == ra[1]


# ------------------------------------------------------------------------------------------------------------------ collisions
@BOUNDED
@given(st.integers(0, 10 ** 6), st.integers(1, 12), st.floats(0.0, 1e6, allow_nan=False, allow_infinity=False))
def test_distinct_specs_have_distinct_semantic_hashes_5000_random_draws_overall(seed, epochs, cost):
    s = spec(root_seed=seed)
    s["nodes"][2]["config"]["params"]["epochs"] = epochs
    s["nodes"][3]["config"]["cost_bps"] = cost
    v = validate_spec(s)
    if not v.ok:
        return
    h1 = iv.semantic_spec_hash(v.spec)
    s2 = copy.deepcopy(s)
    s2["root_seed"] = seed + 1
    assert iv.semantic_spec_hash(validate_spec(s2).spec) != h1
    assert iv.semantic_spec_hash(validate_spec(copy.deepcopy(s)).spec) == h1                                                      # deterministic


def test_5000_distinct_random_specs_give_5000_distinct_hashes():
    seen = {}
    base = canon()
    for i in range(5000):
        c = copy.deepcopy(base)
        by = {n["id"]: n for n in c["nodes"]}
        c["root_seed"] = i
        by["pf"]["config"]["cost_bps"] = (i % 97) / 7.0
        by["fc"]["config"]["params"]["epochs"] = 1 + i % 13
        h = iv.semantic_spec_hash(c)
        key = (i, by["pf"]["config"]["cost_bps"], by["fc"]["config"]["params"]["epochs"])
        assert h not in seen, (key, seen[h])
        seen[h] = key
    assert len(seen) == 5000


def test_numeric_text_and_container_confusions_in_a_spec_config():
    h = iv.semantic_spec_hash(canon())
    s = spec()
    s["nodes"][3]["config"]["cost_bps"] = 1                                                                                      # int 1 vs float 1.0: one canonical value (documented), one hash
    assert iv.semantic_spec_hash(canon(s)) == h
    s = spec()
    s["nodes"][3]["config"]["cost_bps"] = 0.1 + 0.2
    h3 = iv.semantic_spec_hash(canon(s))
    s["nodes"][3]["config"]["cost_bps"] = 0.3
    assert iv.semantic_spec_hash(canon(s)) != h3                                                                                 # 0.30000000000000004 != 0.3: not merged
    for bad in (float("nan"), float("inf"), -float("inf")):
        s = spec()
        s["nodes"][3]["config"]["cost_bps"] = bad
        assert not validate_spec(s).ok
    s = spec()
    s["nodes"][0]["config"]["assets"] = ("SPY", "QQQ")
    assert not validate_spec(s).ok                                                                                               # a tuple is not JSON data for the strict spec validator (refused, never merged with a list)
    s = spec()
    s["nodes"][0]["config"][1] = "x"                                                                                             # an int key is refused, not merged with '1'
    assert not validate_spec(s).ok
    s = spec(root_seed=True)
    assert not validate_spec(s).ok
    s = spec(root_seed=7.0)
    assert not validate_spec(s).ok


def test_duplicate_keys_in_spec_text_are_refused_by_the_strict_loader_and_dict_order_is_irrelevant():
    with pytest.raises(cfg.ConfigError, match="duplicate"):
        cfg.loads_strict('{"spec_version":1,"spec_version":1}')
    a, b = spec(), json.loads(json.dumps(spec()))
    b = {k: b[k] for k in reversed(list(b))}
    b["nodes"] = [{k: n[k] for k in reversed(list(n))} for n in reversed(b["nodes"])]
    assert iv.semantic_spec_hash(canon(a)) == iv.semantic_spec_hash(canon(b))


@pytest.mark.xfail(strict=True, reason="PIN I1: execution_identity('effective_policy') goes through _jsonable which str()-casts mapping keys, so {1:'x'} and {'1':'x'} (and {1:..,'1':..}, silently dropping one entry) collide; every other mapping refuses non-text keys")
def test_pin_effective_policy_key_type_confusion_does_not_collide():
    a = exec_id(effective_policy={"a": {1: "x"}})
    b = exec_id(effective_policy={"a": {"1": "x"}})
    assert a != b


def test_execution_identity_is_otherwise_strict_about_types_and_values():
    base = exec_id()
    assert exec_id(effective_policy={"gate": "enforce"}) == base
    assert exec_id(effective_policy={"gate": 1}) != exec_id(effective_policy={"gate": 1.0})                                      # strict: a type difference is a miss, never a false hit
    for kw in (dict(seed=True), dict(seed=-1), dict(seed=1.0), dict(seed=np.int64(1)), dict(policy_version=True), dict(code_revision=""), dict(code_revision="  "), dict(research_tier=""),
               dict(dependency_versions={}), dict(dependency_versions={"numpy": ""}), dict(dependency_versions={"numpy": 2}), dict(dataset_hashes={}), dict(dataset_hashes={"p": "artifact-v1:" + "a" * 64}),
               dict(effective_policy={}), dict(effective_policy=None), dict(effective_policy={"x": float("nan")}), dict(semantic_hash=vd.HASH_PREFIX + "a" * 64), dict(semantic_hash="dag-v2:xyz"),
               dict(input_hashes={"a": "nothex"}), dict(input_hashes={1: "artifact-v1:" + "b" * 64})):
        with pytest.raises(iv.IdentityError):
            exec_id(**kw)
    assert exec_id(dataset_hashes={"a": "dataset-v2:" + "a" * 64, "b": "dataset-v2:" + "b" * 64}) == exec_id(dataset_hashes={"b": "dataset-v2:" + "b" * 64, "a": "dataset-v2:" + "a" * 64})


# ------------------------------------------------------------------------------------------------------------------ legacy identities are byte-identical to the base commit
BASE = "ed7136e"


def _fixtures():
    out = []
    for i in range(200):
        s = spec(root_seed=i, name=f"n{i % 7}", notes=("" if i % 3 else "note " + str(i)))
        s["nodes"][2]["config"]["params"]["epochs"] = 1 + i % 11
        s["nodes"][3]["config"]["cost_bps"] = float(i % 13) / 4.0
        if i % 5 == 0:
            s["nodes"][2]["config"]["research_mode"] = "formal"
        if i % 4 == 0:
            s["nodes"].reverse()
        out.append(s)
    return out


SCRIPT = textwrap.dedent('''
    import json, sys
    sys.path.insert(0, sys.argv[1])
    from src.experiment import validate_spec
    from src.framework.experiments import spec_hash
    from src.framework.pipeline import PipelineSpec
    specs = json.load(open(sys.argv[2]))
    res = {"dag": [], "flat": []}
    for s in specs:
        v = validate_spec(s)
        res["dag"].append(v.spec_hash if v.ok else "INVALID")
    for i in range(200):
        ps = PipelineSpec(name=f"x{i % 5}", models=[{"name": "ridge", "alpha": float(i % 9) / 3}], notes="n" * (i % 4))
        res["flat"].append(spec_hash(ps, f"k{i % 6}"))
    print(json.dumps(res))
''')


def test_legacy_dag_v1_and_experiment_manager_spec_hash_are_byte_identical_at_the_base_commit_on_200_fixtures(tmp_path):
    arch = subprocess.run(["git", "archive", BASE, "src"], cwd=REPO, capture_output=True)
    if arch.returncode != 0:
        pytest.skip(f"base commit {BASE} not available: {arch.stderr[:100]!r}")
    root = tmp_path / "base"
    root.mkdir()
    subprocess.run(["tar", "-x", "-C", str(root)], input=arch.stdout, check=True)
    (tmp_path / "specs.json").write_text(json.dumps(_fixtures()))
    (tmp_path / "run.py").write_text(SCRIPT)
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONPATH="")
    outs = []
    for r in (str(root), str(REPO)):
        p = subprocess.run([sys.executable, "-I", str(tmp_path / "run.py"), r, str(tmp_path / "specs.json")], capture_output=True, text=True, env=env, cwd=str(tmp_path), timeout=300)
        assert p.returncode == 0, p.stderr[-800:]
        outs.append(json.loads(p.stdout.strip().splitlines()[-1]))
    assert outs[0] == outs[1]
    assert len(set(outs[1]["dag"])) > 50 and "INVALID" not in outs[1]["dag"] and len(set(outs[1]["flat"])) > 20
    assert all(h.startswith("dag-v1:") for h in outs[1]["dag"]) and all(len(h) == 16 for h in outs[1]["flat"])


def test_legacy_source_files_are_unchanged_since_the_base_commit():
    for f in ("src/framework/experiments.py", "src/experiment/validate.py", "src/experiment/config.py", "src/benchmarks/policy.py"):
        p = subprocess.run(["git", "diff", "--quiet", BASE, "--", f], cwd=REPO)
        assert p.returncode == 0, f"{f} differs from {BASE}"


def test_cross_scheme_comparison_and_use_is_refused():
    v = validate_spec(spec())
    v2 = iv.semantic_spec_hash(v.spec)
    with pytest.raises(iv.IdentityError, match="not comparable"):
        iv.require_same_scheme(v.spec_hash, v2)
    with pytest.raises(iv.IdentityError):
        iv.require_same_scheme(v2, "exec-v2:" + "a" * 64)
    with pytest.raises(iv.IdentityError):
        iv.require_same_scheme(v2, "0123456789abcdef")                                                                          # a flat 16-hex legacy value has no scheme
    with pytest.raises(iv.IdentityError):
        exec_id(semantic_hash=v.spec_hash)
    assert iv.legacy_spec_hash(v.spec) == v.spec_hash
    cache = cc.ArtifactCache(Path(__import__("tempfile").mkdtemp()) / "c")
    assert cache.get(v.spec_hash) is None                                                                                         # a legacy value is a MISS (no entry), see PIN C4 for put


# ------------------------------------------------------------------------------------------------------------------ dataset identity across engines
def _frame():
    ts = pd.DatetimeIndex([pd.Timestamp(x, tz="UTC") for x in ("2024-01-01T00:00:00", "2024-01-02T12:30:00.123456", "2024-03-01T00:00:00")])
    return pd.DataFrame({"t": ts, "f": [1.5, -0.0, 2.0], "i": [1, 2, 3], "s": ["a", "é", None], "b": [True, False, True], "c": pd.Categorical(["x", "y", "x"])})


def _engines(df):
    pl = pytest.importorskip("polars")
    pa = pytest.importorskip("pyarrow")
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    con.register("v", df)
    return {"arrow": pa.Table.from_pandas(df, preserve_index=False).to_pandas(), "polars": pl.from_pandas(df).to_pandas(), "duckdb": con.execute("select * from v").df()}


@pytest.mark.parametrize("col", ["t", "f", "i", "s", "b", "c"])
def test_one_dataset_identity_per_column_across_arrow_polars_and_duckdb_round_trips(col):
    df = _frame()[[col]]
    h = di.frame_hash(df)
    for name, back in _engines(df).items():
        assert di.frame_hash(back) == h, (col, name, str(back.dtypes.iloc[0]))
    full = _frame()
    for name, back in _engines(full).items():
        assert iv.dataset_identity({"x": back}) == iv.dataset_identity({"x": full}), name


def test_column_order_negative_zero_and_nan_semantics_are_as_documented():
    df = pd.DataFrame({"a": [0.0, 1.0], "b": [1, 2]})
    assert di.frame_hash(df) != di.frame_hash(df[["b", "a"]])                                                                   # declared order is part of the identity
    assert di.frame_hash(df, column_order="sorted") == di.frame_hash(df[["b", "a"]], column_order="sorted")
    assert di.frame_hash(pd.DataFrame({"a": [-0.0]})) == di.frame_hash(pd.DataFrame({"a": [0.0]}))                               # documented: -0.0 -> 0.0
    pa = pytest.importorskip("pyarrow")
    nan = pd.DataFrame({"a": [1.0, float("nan")]})
    null = pa.table({"a": pa.array([1.0, None])}).to_pandas()
    assert di.frame_hash(nan) == di.frame_hash(null)                                                                             # documented: NaN and null share one mask bit
    assert di.frame_hash(pd.DataFrame({"a": np.array([1], dtype="int8")})) != di.frame_hash(pd.DataFrame({"a": np.array([1], dtype="int64")}))   # documented: width is part of the schema


def test_arrow_backed_dtypes_and_tz_spelling_hash_like_numpy_backed():
    pa = pytest.importorskip("pyarrow")
    df = _frame()[["t", "f", "i", "s", "b"]]
    arrow_backed = pa.Table.from_pandas(df, preserve_index=False).to_pandas(types_mapper=pd.ArrowDtype)
    assert di.frame_hash(arrow_backed) == di.frame_hash(df)
    duck = pytest.importorskip("duckdb")
    con = duck.connect()
    con.register("v", df[["t"]])
    back = con.execute("select * from v").df()
    assert str(back["t"].dtype).endswith("Etc/UTC]") and di.frame_hash(back) == di.frame_hash(df[["t"]])                          # 'Etc/UTC' and 'UTC' are one identity


@pytest.mark.xfail(strict=True, reason="PIN E1 (OD-13 'one dataset identity across engines'): a nullable integer column read through Polars->pandas (default) becomes float64, so the SAME logical dataset hashes differently from pandas Int64")
def test_pin_nullable_integer_column_has_one_identity_across_pandas_and_polars():
    pl = pytest.importorskip("polars")
    df = pd.DataFrame({"i": pd.array([1, None, 3], dtype="Int64")})
    via_polars = pl.from_pandas(df).to_pandas()
    assert str(via_polars["i"].dtype) == "float64"
    assert di.frame_hash(via_polars) == di.frame_hash(df)


@pytest.mark.xfail(strict=True, reason="PIN E2: dataset_hash accepts pandas objects only; a Polars / Arrow / DuckDB object is refused (TypeError) instead of being hashed to the same identity as its pandas twin")
def test_pin_dataset_hash_accepts_polars_and_arrow_objects_directly():
    pl = pytest.importorskip("polars")
    df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    assert di.dataset_hash({"p": pl.from_pandas(df)}) == di.dataset_hash({"p": df})


def test_dictionary_encoded_arrow_columns_are_refused_not_silently_mismatched():
    pa = pytest.importorskip("pyarrow")
    df = pd.DataFrame({"c": pd.Categorical(["x", "y"])})
    back = pa.Table.from_pandas(df).to_pandas(types_mapper=pd.ArrowDtype)
    with pytest.raises(TypeError):
        di.frame_hash(back)


# ------------------------------------------------------------------------------------------------------------------ execution identity mutation matrix and the cache
def _key(**kw):
    return cc.ArtifactCache.key(**exec_kw(**kw))


def _entry(cache, key, tier="exploratory", payload=None):
    payload = payload or {"w": [1, 2, 3]}
    ph = cc._payload_hash(payload)
    _, snap = judge("snap", "data.snapshot", [], ph, None, env=PERM)
    _, art = judge("fc", "forecast.ml_neural", [snap], ph, tier, policy_id="ml.forward_return.neural", env=PERM)
    cache.put(key, payload, art)
    return payload, art


def test_a_stale_entry_is_a_miss_after_each_material_change(tmp_path):
    cache = cc.ArtifactCache(tmp_path / "c")
    k0 = _key()
    payload, _ = _entry(cache, k0)
    assert cache.get(k0, env=PERM)[0] == payload                                                                                # hit on identical parts
    df = pd.DataFrame({"a": np.arange(10.0)})
    h_a = iv.dataset_identity({"prices": df})
    flipped = df.copy()
    flipped.iloc[3, 0] = np.nextafter(flipped.iloc[3, 0], 1e9)                                                                    # one ULP of one cell
    h_b = iv.dataset_identity({"prices": flipped})
    assert h_a != h_b
    s2 = spec()
    s2["nodes"][2]["config"]["params"]["epochs"] = 9
    changes = {"semantic_hash": iv.semantic_spec_hash(canon(s2)), "dataset_hashes": {"prices": h_b}, "code_revision": "abd", "dependency_versions": {**DEPS, "numpy": "2.5.4"}, "seed": 2,
               "research_tier": "formal", "policy_version": bp.VERSION + 1, "effective_policy": {"gate": "flag"}, "node_id": "pf", "input_hashes": {"features": "artifact-v1:" + "c" * 64}}
    assert set(changes) == set(iv.EXECUTION_PARTS)
    keys = {_key(**{k: v}) for k, v in changes.items()}
    assert k0 not in keys and len(keys) == len(changes)
    for part, v in changes.items():
        assert cache.get(_key(**{part: v}), env=PERM) is None, part


def test_semantic_hash_bump_from_a_policy_version_change_makes_formal_entries_miss(monkeypatch, tmp_path):
    cache = cc.ArtifactCache(tmp_path / "c")
    k0 = _key(research_tier="formal")
    _entry(cache, k0, tier="formal")
    monkeypatch.setattr(bp, "VERSION", bp.VERSION + 1)
    k1 = _key(research_tier="formal", semantic_hash=iv.semantic_spec_hash(canon()), policy_version=bp.VERSION)
    assert k1 != k0 and cache.get(k1, env=PERM) is None


def test_same_spec_exploratory_then_formal_misses_and_a_forced_key_never_serves_a_stricter_environment(tmp_path, monkeypatch):
    cache = cc.ArtifactCache(tmp_path / "c")
    ke = _key(research_tier="exploratory")
    _entry(cache, ke, tier="exploratory")
    assert cache.get(_key(research_tier="formal"), env=PERM) is None
    eff_perm = {"environment": PERM.as_dict()}
    sem = iv.semantic_spec_hash(canon())
    monkeypatch.setenv("QUANT_BENCHMARK_GATE", "enforce")
    eff_strict = {"environment": EnvironmentRestrictions.from_environ().as_dict()}
    assert _key(semantic_hash=sem, effective_policy=eff_perm) != _key(semantic_hash=sem, effective_policy=eff_strict)
    with pytest.raises(cc.CacheRefusal):
        cache.get(ke)                                                                                                            # forced key + default (process) environment


def test_manifest_identities_react_to_each_input_and_to_the_environment():
    base = mf.build_manifest(canon(), _verdicts(), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)
    again = mf.build_manifest(copy.deepcopy(canon()), _verdicts(), dataset_hashes=dict(DS), code_revision="abc", dependency_versions=dict(DEPS), seed=1, research_tier="exploratory", env=PERM)
    assert again == base
    for kw in (dict(code_revision="abd"), dict(seed=2), dict(dependency_versions={**DEPS, "numpy": "9"}), dict(dataset_hashes={"prices": "dataset-v2:" + "f" * 64}), dict(research_tier="formal")):
        full = dict(dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)
        full.update(kw)
        m = mf.build_manifest(canon(), _verdicts(), **full)
        assert m["identities"]["execution_identity"] != base["identities"]["execution_identity"], kw
        assert m["identities"]["semantic_spec_hash"] == base["identities"]["semantic_spec_hash"]
    strict = mf.build_manifest(canon(), _verdicts(env=FLAG), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=FLAG)
    assert strict["identities"]["execution_identity"] != base["identities"]["execution_identity"]
    assert strict["node_verdicts"]["fc"]["environment_restrictions"] == FLAG.as_dict()
    assert set(base["node_verdicts"]["fc"]) >= {"intrinsic_eligibility", "requested_tier", "effective_runtime_policy", "environment_restrictions", "final_verdict"}
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), {"snap": _verdicts()["snap"]}, dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)


@pytest.mark.xfail(strict=True, reason="PIN M1: build_manifest accepts node verdicts judged under a PERMISSIVE environment while recording QUANT_BENCHMARK_GATE=enforce (a node that ran 'exploratory' next to a manifest that says exploratory was refused): the five verdict fields are not checked for consistency with the manifest environment")
def test_pin_manifest_refuses_verdicts_judged_under_another_environment():
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), _verdicts(env=PERM), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=ENF)


@pytest.mark.xfail(strict=True, reason="PIN M2: build_manifest accepts a verdict whose component differs from the spec node's component (the manifest then describes a node that is not the one in the hashed spec)")
def test_pin_manifest_refuses_a_verdict_for_another_component():
    v = _verdicts()
    v["fc"], _ = judge("fc", "execution.simulate", [], "x", None, env=PERM)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), v, dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)


@pytest.mark.xfail(strict=True, reason="PIN M3: the manifest's declared research_tier is free text: 'formal' is recorded next to an exploratory node verdict (the run tier is not bounded by the weakest claim-bearing node)")
def test_pin_manifest_research_tier_cannot_exceed_the_weakest_claim_bearing_node():
    assert _verdicts()["fc"].final_verdict == "run_exploratory"
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), _verdicts(), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="formal", env=PERM)


@pytest.mark.xfail(strict=True, reason="PIN C4: ArtifactCache.put/get accept an identity of ANY known scheme as a key (a legacy dag-v1 value, a dataset-v2 value ...), although the module states the key is the exec-v2 execution identity and a legacy value is never served as a v2 hit")
def test_pin_cache_keys_must_be_execution_identities(tmp_path):
    cache = cc.ArtifactCache(tmp_path / "c")
    legacy = validate_spec(spec()).spec_hash
    payload = {"w": 1}
    ph = cc._payload_hash(payload)
    _, art = judge("fc", "forecast.ml_neural", [], ph, "exploratory", policy_id="ml.forward_return.neural", env=PERM)
    with pytest.raises(iv.IdentityError):
        cache.put(legacy, payload, art)


@pytest.mark.xfail(strict=True, reason="PIN C1 (P25.03.02 criterion 'a consumed holdout plan refuses cached results'): the holdout-ledger state is not a part of the execution identity or of ArtifactCache.get")
def test_pin_holdout_ledger_state_is_part_of_the_cache_key():
    names = set(inspect.signature(iv.execution_identity).parameters) | set(inspect.signature(cc.ArtifactCache.get).parameters)
    assert any("holdout" in n or "ledger" in n for n in names), sorted(names)


@pytest.mark.xfail(strict=True, reason="PIN C2 (P25.03.01 criterion 'cache size bounded with documented eviction that never evicts a manifest-referenced artifact'): ArtifactCache has no size bound and no eviction")
def test_pin_cache_has_a_bounded_size_and_an_eviction_policy():
    assert any(hasattr(cc.ArtifactCache, n) for n in ("evict", "gc", "max_entries", "max_bytes", "prune"))


# ------------------------------------------------------------------------------------------------------------------ cache poisoning, torn writes, concurrency
def test_get_verifies_payload_hash_label_and_key_binding_on_every_read(tmp_path):
    root = tmp_path / "c"
    cache = cc.ArtifactCache(root)
    k = _key()
    payload, art = _entry(cache, k)
    f = root / (k.replace(":", "_") + ".json")
    good = json.loads(f.read_text())

    def reload(mut):
        d = copy.deepcopy(good)
        mut(d)
        f.write_text(json.dumps(d))
        return cc.ArtifactCache(root)                                                                                              # fresh instance: nothing in memory

    assert cc.ArtifactCache(root).get(k, env=PERM)[0] == payload
    for mut in (lambda d: d["payload"].update(w=[9]),                                                                              # payload edited, hash stale
                lambda d: d.update(key="exec-v2:" + "9" * 64),                                                                       # entry copied from another key
                lambda d: d["artifact"]["label"].update(tier="formal", taint=[]),                                                    # tier flipped, seal stale
                lambda d: d["artifact"].update(payload_hash="artifact-v1:" + "0" * 64),
                lambda d: d["artifact"].pop("seal"),
                lambda d: d.pop("artifact")):
        c = reload(mut)
        with pytest.raises(cc.CacheRefusal):
            c.get(k, env=PERM)
    f.write_text(json.dumps(good))
    assert cc.ArtifactCache(root).get(k, env=PERM)[0] == payload
    # a consistent edit of payload AND hash AND label by an attacker who can recompute the unkeyed hashes is NOT detected: recorded limitation (integrity check, not authentication)
    new_payload = {"w": [9]}
    ph = cc._payload_hash(new_payload)
    d = copy.deepcopy(good)
    d["payload"], d["payload_hash"], d["artifact"]["payload_hash"] = new_payload, ph, ph
    d["artifact"]["seal"] = inh._seal(ph, art.node_id, art.label)
    f.write_text(json.dumps(d))
    assert cc.ArtifactCache(root).get(k, env=PERM)[0] == new_payload


def test_corrupt_and_truncated_files_are_misses_with_a_logged_event_never_a_crash(tmp_path):
    root = tmp_path / "c"
    cache = cc.ArtifactCache(root)
    k = _key()
    _entry(cache, k)
    f = root / (k.replace(":", "_") + ".json")
    raw = f.read_bytes()
    for torn in (raw[: len(raw) // 2], b"", b"\x00\xff garbage", raw[:-1]):
        f.write_bytes(torn)
        c = cc.ArtifactCache(root)
        try:
            r = c.get(k, env=PERM)
        except cc.CacheRefusal:
            r = "refused"
        assert r in (None, "refused") and any(e[0] in ("corrupt",) for e in c.events) or r == "refused"
    f.write_bytes(raw)
    assert cc.ArtifactCache(root).get(k, env=PERM) is not None


def test_a_symlink_at_the_entry_path_cannot_serve_another_keys_entry(tmp_path):
    root = tmp_path / "c"
    cache = cc.ArtifactCache(root)
    ka, kb = _key(seed=1), _key(seed=2)
    _entry(cache, ka)
    fa, fb = (root / (k.replace(":", "_") + ".json") for k in (ka, kb))
    fb.symlink_to(fa)
    with pytest.raises(cc.CacheRefusal):
        cc.ArtifactCache(root).get(kb, env=PERM)                                                                                   # the stored 'key' field does not match the requested key


def test_keys_cannot_escape_the_root_and_non_identity_keys_are_refused(tmp_path):
    cache = cc.ArtifactCache(tmp_path / "c")
    for bad in ("../../etc/passwd", "exec-v2:" + "a" * 63 + "/", "exec-v2:" + "a" * 64 + "\n", "", None, "exec-v9:" + "a" * 64):
        with pytest.raises(iv.IdentityError):
            cache.get(bad)
    assert [p for p in (tmp_path).rglob("*") if p.is_file()] == []


def test_put_refuses_a_label_that_does_not_describe_the_payload_and_non_json_payloads(tmp_path):
    cache = cc.ArtifactCache(tmp_path / "c")
    _, art = judge("fc", "forecast.ml_neural", [], "artifact-v1:" + "1" * 64, "exploratory", policy_id="ml.forward_return.neural", env=PERM)
    with pytest.raises(cc.CacheRefusal):
        cache.put(_key(), {"w": 1}, art)
    for bad in ({"w": float("nan")}, {"w": np.arange(3)}, {1: "x"} if False else {"w": {1, 2}}):
        with pytest.raises((ValueError, TypeError)):
            cc._payload_hash(bad)


def test_concurrent_writers_to_the_same_and_to_distinct_keys_never_corrupt_an_entry(tmp_path):
    root = tmp_path / "c"
    errors: list = []
    payload = {"w": list(range(200))}
    ph = cc._payload_hash(payload)
    _, art = judge("fc", "forecast.ml_neural", [], ph, "exploratory", policy_id="ml.forward_return.neural", env=PERM)
    same = _key()
    keys = [_key(seed=100 + i) for i in range(8)]

    def writer(i):
        try:
            c = cc.ArtifactCache(root)
            for r in range(25):
                c.put(same, payload, art)
                c.put(keys[i], payload, art)
                got = cc.ArtifactCache(root).get(same, env=PERM)
                assert got is not None and got[0] == payload
        except BaseException as exc:                                                                                              # noqa: BLE001
            errors.append(exc)

    ts = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert errors == []
    fresh = cc.ArtifactCache(root)
    assert all(fresh.get(k, env=PERM)[0] == payload for k in [same, *keys])
    assert not list(root.glob("*.tmp"))


def test_multi_process_writers_do_not_corrupt_an_entry(tmp_path):
    root = tmp_path / "c"
    code = textwrap.dedent('''
        import sys
        from src.experiment import cache as cc
        from src.experiment.verdict import EnvironmentRestrictions, judge
        root, key = sys.argv[1], sys.argv[2]
        payload = {"w": list(range(500))}
        ph = cc._payload_hash(payload)
        _, art = judge("fc", "forecast.ml_neural", [], ph, "exploratory", policy_id="ml.forward_return.neural", env=EnvironmentRestrictions.from_environ({}))
        c = cc.ArtifactCache(root)
        for _ in range(40):
            c.put(key, payload, art)
            assert cc.ArtifactCache(root).get(key, env=EnvironmentRestrictions.from_environ({})) is not None
    ''')
    k = _key()
    env = dict(os.environ, OMP_NUM_THREADS="1", PYTHONHASHSEED="0", PYTHONPATH=str(REPO))
    ps = [subprocess.Popen([sys.executable, "-c", code, str(root), k], env=env, cwd=str(REPO), stderr=subprocess.PIPE) for _ in range(4)]
    outs = [p.communicate(timeout=240) for p in ps]
    assert [p.returncode for p in ps] == [0, 0, 0, 0], [o[1][-300:] for o in outs]
    assert cc.ArtifactCache(root).get(k, env=PERM)[0] == {"w": list(range(500))} and not list(root.glob("*.tmp"))


@pytest.mark.xfail(strict=True, reason="PIN C3: a failed atomic replace leaves its temporary file behind (put creates it with mkstemp and never removes it on error), so failed writes leak files in an unbounded cache directory")
def test_pin_failed_put_leaves_no_temporary_file(tmp_path, monkeypatch):
    root = tmp_path / "c"
    cache = cc.ArtifactCache(root)
    payload = {"w": [1]}
    ph = cc._payload_hash(payload)
    _, art = judge("fc", "forecast.ml_neural", [], ph, "exploratory", policy_id="ml.forward_return.neural", env=PERM)
    monkeypatch.setattr(os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        cache.put(_key(), payload, art)
    assert list(root.glob("*.tmp")) == []


def test_cache_transparency_a_hit_returns_exactly_what_was_stored_and_in_memory_mode_writes_nothing(tmp_path):
    mem = cc.ArtifactCache()
    k = _key()
    payload, art = _entry(mem, k, payload={"a": [1.5, None, "é"], "n": {"k": 1}})
    got, tagged = mem.get(k, env=PERM)
    assert got == payload and tagged == art and mem.get(_key(seed=99), env=PERM) is None
    assert not list(Path(tmp_path).iterdir())
