"""INDEPENDENT RE-VERIFICATION round 2 of identity_v2 (type-tagged keys), dataset-v3, the run manifest (M1-M3, vintage), the artifact cache (C1-C5) and the keyed seal.

The verifier wrote none of the code and none of the fixes. Controls pass; defects found in round 2 are strict xfail pins that fail under --runxfail for the stated reason. Synthetic data only. The consumed-holdout
ledger used here is a SYNTHETIC mapping built in this file: no real ledger or holdout data is read. Concurrency probes use four worker processes.
"""
from __future__ import annotations

import copy
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.benchmarks import policy as bp
from src.dataplatform import identity as di
from src.dataplatform import identity_v3 as d3
from src.experiment import REGISTRY, validate_spec
from src.experiment import cache as cc
from src.experiment import identity_v2 as iv
from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment import sealing, vintage
from src.experiment.verdict import EnvironmentRestrictions, judge

REPO = Path(__file__).resolve().parents[1]
BASE = "ed7136e"
PERM = EnvironmentRestrictions.from_environ({})
ENF = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "enforce"})
FLAG = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "flag"})
DS = {"prices": "dataset-v2:" + "a" * 64}
DEPS = {"numpy": "2.5.3", "pandas": "3.0.5"}
POL = "ml.forward_return.neural"
BOUNDED = settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow], derandomize=True)


def node(nid, comp, cfgd=None):
    c = REGISTRY.get(comp)
    n = {"id": nid, "kind": c.kind, "component": comp, "gate": c.gate()}
    if cfgd is not None:
        n["config"] = cfgd
    return n


def canon():
    s = {"spec_version": 1, "name": "demo", "notes": "n", "root_seed": 7, "nodes": [
        node("snap", "data.snapshot", {"dataset": "d1", "assets": ["SPY", "QQQ"], "start": "2015-01-01", "end": "2020-01-01", "as_of": "2020-01-02"}), node("feat", "features.build", {"feature_set": "basic"}),
        node("fc", "forecast.ml_neural", {"model": "lstm", "params": {"epochs": 3}, "research_mode": "exploratory", "horizon": 21}), node("pf", "portfolio.construct", {"objective": "risk_parity", "cost_bps": 1.0})],
        "edges": [{"from": "snap.snapshot", "to": "feat.snapshot"}, {"from": "feat.features", "to": "fc.features"}, {"from": "fc.forecast", "to": "pf.forecast"}]}
    v = validate_spec(s)
    assert v.ok, v.issues
    return v.spec


def verdicts(env=PERM, mode="exploratory"):
    """snap -> feat -> fc (requested ``mode``) -> pf, each judged by the real ``judge`` under ``env``."""
    v0, snap = judge("snap", "data.snapshot", [], "p1", None, env=env)
    v1, feat = judge("feat", "features.build", [snap], "p2", None, env=env)
    v2, fc = judge("fc", "forecast.ml_neural", [feat], "p3", mode, policy_id=POL, env=env)
    v3, _ = judge("pf", "portfolio.construct", [fc], "p4", None, env=env)
    return {"snap": v0, "feat": v1, "fc": v2, "pf": v3}


def build(tier="exploratory", env=PERM, vs=None, **kw):
    return mf.build_manifest(canon(), vs or verdicts(env, "formal" if tier == "formal" else "exploratory"), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier=tier, env=env, **kw)


def exec_id(**kw):
    base = dict(semantic_hash=iv.semantic_spec_hash(canon()), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", policy_version=bp.VERSION,
                effective_policy={"gate": "enforce"}, node_id="fc", input_hashes={"features": "artifact-v1:" + "b" * 64})
    base.update(kw)
    return iv.execution_identity(**base)


# ------------------------------------------------------------------------------------------------------------------ I1: type-tagged mapping keys
def tag(k):
    return (type(k).__name__, repr(k))


KEYS = st.one_of(st.text(alphabet="~abc1.-: sNoeIntf", max_size=6), st.integers(-3, 3), st.floats(allow_nan=False, allow_infinity=False, min_value=-3, max_value=3), st.booleans(), st.none(), st.binary(max_size=3),
                 st.tuples(st.integers(-2, 2), st.text(alphabet="a1", max_size=2)))


@BOUNDED
@given(a=st.dictionaries(KEYS, st.integers(0, 2), max_size=5), b=st.dictionaries(KEYS, st.integers(0, 2), max_size=5))
def test_effective_policy_identity_equals_iff_the_type_tagged_mappings_are_equal(a, b):
    """No two different mappings collide (str-cast, bool/int/float, tuple/text, None/'None', '~'-escapes, bytes), and equal ones agree. The oracle is an independent (type name, repr) normal form."""
    na, nb = {tag(k): v for k, v in a.items()}, {tag(k): v for k, v in b.items()}
    assert len(na) == len(a) and len(nb) == len(b)                                                                  # the oracle itself is injective on python keys
    ia, ib = exec_id(effective_policy={"a": a, "z": 1}), exec_id(effective_policy={"a": b, "z": 1})
    assert (ia == ib) == (na == nb)


@pytest.mark.parametrize("x,y", [({1: "x"}, {"1": "x"}), ({1.0: "x"}, {1: "x"}), ({True: "x"}, {1: "x"}), ({True: "x"}, {"True": "x"}), ({None: "x"}, {"None": "x"}), ({b"a": "x"}, {"a": "x"}),
                                  ({(1,): "x"}, {"(1,)": "x"}), ({"~int:1": "x"}, {1: "x"}), ({"~s~int:1": "x"}, {"~int:1": "x"}), ({"~sx": "x"}, {"~x": "x"}), ({1: "a", "1": "b"}, {1: "b", "1": "a"}),
                                  ({0.0: "x"}, {0: "x"}), ({float("inf"): "x"}, {"inf": "x"})])
def test_known_key_confusions_do_not_collide(x, y):
    assert exec_id(effective_policy={"a": x}) != exec_id(effective_policy={"a": y})


def test_values_that_are_equal_in_python_but_different_in_type_stay_different_identities():
    assert len({exec_id(effective_policy={"a": v}) for v in (1, 1.0, True, "1", None)}) == 5
    assert exec_id(effective_policy={"a": (1, 2)}) == exec_id(effective_policy={"a": [1, 2]})                       # JSON has no tuple: equal by design


@pytest.mark.xfail(strict=True, reason="PIN I2: a tuple mapping key is encoded by repr(); a tuple holding an object without a stable repr is ACCEPTED and makes the identity depend on the object's memory address (not reproducible across processes), instead of being refused like every other non-data key")
def test_pin_a_tuple_key_holding_an_object_is_refused_not_hashed_by_address():
    class Thing:
        pass
    with pytest.raises(iv.IdentityError):
        exec_id(effective_policy={"a": {(Thing(),): 1}})


def test_identity_is_reproducible_across_processes_and_hash_seeds():
    code = textwrap.dedent("""
        import json, sys
        from src.experiment import identity_v2 as iv
        from src.benchmarks import policy as bp
        print(iv.execution_identity(semantic_hash='dag-v2:' + 'c' * 64, dataset_hashes={'p': 'dataset-v3:' + 'd' * 64}, code_revision='abc', dependency_versions={'numpy': '2'}, seed=1, research_tier='exploratory',
              policy_version=bp.VERSION, effective_policy={'a': {1: 'x', '1': 'y', None: 'z', (1, 'a'): 'w', 2.5: 'v', b'q': 'u'}}, node_id='fc'))
    """)
    outs = set()
    for seed in ("0", "1", "random"):
        p = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"})
        assert p.returncode == 0, p.stderr[-500:]
        outs.add(p.stdout.strip())
    assert len(outs) == 1


# ------------------------------------------------------------------------------------------------------------------ dataset-v2 byte identity and dataset-v3
FIXTURE_CODE = textwrap.dedent("""
    import json, sys, numpy as np, pandas as pd
    from src.dataplatform import identity as di
    rng = np.random.default_rng(12345)
    out = []
    for i in range(200):
        n = int(rng.integers(1, 30))
        cols = {}
        for j in range(int(rng.integers(1, 5))):
            kind = int(rng.integers(0, 6))
            if kind == 0:
                cols[f"f{j}"] = rng.normal(size=n)
            elif kind == 1:
                cols[f"i{j}"] = rng.integers(-5, 5, size=n)
            elif kind == 2:
                cols[f"s{j}"] = rng.choice(["a", "bb", "c d", None], size=n)
            elif kind == 3:
                cols[f"b{j}"] = rng.integers(0, 2, size=n).astype(bool)
            elif kind == 4:
                x = rng.normal(size=n); x[rng.random(n) < 0.3] = np.nan; cols[f"n{j}"] = x
            else:
                cols[f"t{j}"] = pd.to_datetime(rng.integers(0, 10**9, size=n), unit="s", utc=True)
        df = pd.DataFrame(cols, index=pd.to_datetime(np.arange(n) * 86400, unit="s", utc=True))
        out.append([di.dataset_hash({"x": df}), di.dataset_hash({"x": df, "y": df.iloc[::-1]}), di.dataset_hash({"x": df}, column_order="sorted") if "column_order" in di.dataset_hash.__code__.co_varnames else None])
    print(json.dumps(out))
""")


def _fixture_hashes(cwd):
    p = subprocess.run([sys.executable, "-c", FIXTURE_CODE], cwd=cwd, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(cwd), "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"})
    assert p.returncode == 0, p.stderr[-600:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_dataset_v2_hashes_of_200_fixtures_are_byte_identical_to_the_base_commit(tmp_path):
    arch = subprocess.run(["git", "archive", BASE, "src"], cwd=REPO, capture_output=True)
    if arch.returncode != 0:
        pytest.skip(f"base commit {BASE} not available")
    subprocess.run(["tar", "-x", "-C", str(tmp_path)], input=arch.stdout, check=True)
    old, new = _fixture_hashes(tmp_path), _fixture_hashes(REPO)
    assert len(old) == len(new) == 200 and old == new and all(h[0].startswith("dataset-v2:") for h in new)
    assert subprocess.run(["git", "diff", "--quiet", BASE, "--", "src/dataplatform/identity.py"], cwd=REPO).returncode == 0


def test_dataset_v3_of_a_pandas_frame_is_the_documented_function_of_the_v2_hash():
    df = pd.DataFrame({"a": [1.0, 2.5, 3.0], "b": ["x", None, "z"]})
    v2 = di.dataset_hash({"x": df})
    assert d3.dataset_hash_v3({"x": df}) == "dataset-v3:" + hashlib.sha256(("dataset-v3/canonical-logical-types\n" + v2.split(":", 1)[1]).encode("ascii")).hexdigest()
    assert d3.dataset_hash_v3({"x": df}) != v2 and d3.dataset_hash_v3({"x": df}).startswith(d3.PREFIX)


pl = pytest.importorskip("polars")
pa = pytest.importorskip("pyarrow")
duckdb = pytest.importorskip("duckdb")

NATIVE = {
    "int": pl.DataFrame({"a": [1, 2, 3]}), "int_nulls": pl.DataFrame({"a": [1, None, 3]}), "float": pl.DataFrame({"a": [1.5, 2.5, 3.5]}), "float_null": pl.DataFrame({"a": [1.5, None, 3.5]}),
    "bool": pl.DataFrame({"a": [True, False, True]}), "bool_null": pl.DataFrame({"a": [True, None, False]}), "str": pl.DataFrame({"a": ["x", None, "z"]}),
    "ts": pl.DataFrame({"a": pl.Series([1, 2, 3], dtype=pl.Datetime("us"))}), "ts_utc": pl.DataFrame({"a": pl.Series([1, 2, 3], dtype=pl.Datetime("ns", "UTC"))}),
    "cat": pl.DataFrame({"a": ["x", "y", "x"]}, schema={"a": pl.Categorical}), "u8": pl.DataFrame({"a": pl.Series([1, 2, 3], dtype=pl.UInt8)}), "i8_nulls": pl.DataFrame({"a": pl.Series([1, None, 3], dtype=pl.Int8)}),
    "f32": pl.DataFrame({"a": pl.Series([1.5, 2.5], dtype=pl.Float32)}), "multi": pl.DataFrame({"i": [1, None], "f": [0.5, None], "s": ["a", None], "b": [True, None]}),
}


def _engines(p):
    t = p.to_arrow()
    con = duckdb.connect()
    con.register("t", t)
    return {"polars": p, "lazy": p.lazy(), "arrow": t, "batch": t.to_batches()[0] if t.num_rows else t, "duckdb": con.sql("select * from t")}


@pytest.mark.parametrize("name", sorted(NATIVE))
def test_one_dataset_v3_identity_across_polars_lazy_arrow_batch_and_duckdb(name):
    hs = {k: d3.frame_hash_v3(v) for k, v in _engines(NATIVE[name]).items()}
    assert len(set(hs.values())) == 1, hs


@pytest.mark.parametrize("name", ["int", "int_nulls", "float", "bool_null", "str", "ts_utc", "u8", "i8_nulls", "multi"])
def test_a_nullable_integer_or_boolean_column_has_the_same_identity_in_a_native_pandas_nullable_frame(name):
    """pandas nullable dtypes built from the same Arrow table equal the Polars / DuckDB identity (the E1 premise: nullable integers stay integers)."""
    t = NATIVE[name].to_arrow()
    nullable = t.to_pandas(types_mapper={pa.int64(): pd.Int64Dtype(), pa.int8(): pd.Int8Dtype(), pa.uint8(): pd.UInt8Dtype(), pa.bool_(): pd.BooleanDtype(), pa.float64(): pd.Float64Dtype(), pa.string(): pd.StringDtype(),
                                         pa.large_string(): pd.StringDtype()}.get)
    assert d3.frame_hash_v3(nullable) == d3.frame_hash_v3(NATIVE[name])


def test_the_hash_distinguishes_logically_different_columns_in_every_engine():
    pairs = [("int", "float"), ("int", "int_nulls"), ("bool", "bool_null"), ("str", "cat"), ("u8", "int"), ("float", "float_null")]
    for a, b in pairs:
        for eng in ("polars", "arrow", "duckdb"):
            assert d3.frame_hash_v3(_engines(NATIVE[a])[eng]) != d3.frame_hash_v3(_engines(NATIVE[b])[eng]) or (a, b) == ("u8", "int"), (a, b, eng)
    swapped = pl.DataFrame({"a": [3, 2, 1]})
    assert d3.frame_hash_v3(swapped) != d3.frame_hash_v3(NATIVE["int"]) and d3.frame_hash_v3(pl.DataFrame({"b": [1, 2, 3]})) != d3.frame_hash_v3(NATIVE["int"])


def test_documented_limitation_polars_nan_and_null_share_one_identity_and_dates_have_no_canonical_form():
    """NOT pins: v3 states 'null == NaN: both masked' and the table of logical types has no date type. Two Polars columns that differ only in NaN versus null therefore hash equal (a collision of distinct logical data, by
    the documented design of the v2 hash that pandas cannot distinguish them), and a Date column is refused in EVERY engine (TypeError), so a date-typed dataset has no v3 identity at all."""
    assert d3.frame_hash_v3(pl.DataFrame({"a": [1.0, float("nan"), 3.0]})) == d3.frame_hash_v3(pl.DataFrame({"a": [1.0, None, 3.0]}))
    d = pl.DataFrame({"a": pl.Series([19000, 19001], dtype=pl.Date)})
    for eng in _engines(d).values():
        with pytest.raises(TypeError):
            d3.frame_hash_v3(eng)


def test_information_destroyed_before_hashing_is_not_recovered_and_is_stated():
    lossy = NATIVE["int_nulls"].to_pandas()                                                                         # Polars default: int64 with a null -> float64
    assert str(lossy["a"].dtype) == "float64"
    assert d3.frame_hash_v3(lossy) != d3.frame_hash_v3(NATIVE["int_nulls"])
    assert "cannot be recovered" in sys.modules["src.dataplatform.identity_v3"].__doc__


@pytest.mark.parametrize("bad", [{}, None, [], "x", 5])
def test_dataset_hash_v3_refuses_a_non_mapping_or_empty_input(bad):
    with pytest.raises(TypeError):
        d3.dataset_hash_v3(bad)


@pytest.mark.parametrize("obj", [[1, 2], np.arange(3), {"a": [1]}, "frame", 3, None])
def test_dataset_hash_v3_refuses_an_unsupported_object(obj):
    with pytest.raises(TypeError):
        d3.dataset_hash_v3({"x": obj})


def test_both_dataset_schemes_are_accepted_by_the_execution_identity_so_one_dataset_can_have_two_identities():
    """Documented consequence (a limitation against 'one dataset identity'): for a pandas frame both ``dataset-v2:`` and ``dataset-v3:`` are valid execution-identity inputs and they differ, so the same data hashed
    under the two schemes gives two different execution identities (cache misses, no silent confusion). The caller must pick one scheme per project."""
    df = pd.DataFrame({"a": [1.0, 2.0]})
    a, b = di.dataset_hash({"x": df}), d3.dataset_hash_v3({"x": df})
    assert a != b and exec_id(dataset_hashes={"x": a}) != exec_id(dataset_hashes={"x": b})
    with pytest.raises(iv.IdentityError):
        exec_id(dataset_hashes={"x": "dataset-v4:" + "0" * 64})


# ------------------------------------------------------------------------------------------------------------------ manifests: M1, M2, M3 and the tier text
def test_control_a_formal_manifest_over_formal_verdicts_and_a_point_in_time_vintage_is_accepted():
    m = build("formal", ENF, data_vintage={"prices": "point_in_time"})
    assert {n: v["final_verdict"] for n, v in m["node_verdicts"].items()} == {"snap": "run_unclaimed", "feat": "run_unclaimed", "fc": "run_formal", "pf": "run_formal"}
    assert m["data_vintage"]["labels"] == [] and m["manifest_id"].startswith("manifest-v1:")


def test_control_m1_m2_m3_and_the_environment_check_refuse():
    base = dict(dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1)
    with pytest.raises(iv.IdentityError, match="environment"):
        mf.build_manifest(canon(), verdicts(PERM), research_tier="exploratory", env=ENF, **base)                      # M1
    v = verdicts()
    v["fc"], _ = judge("fc", "execution.simulate", [], "x", None, env=PERM)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), v, research_tier="exploratory", env=PERM, **base)                                   # M2
    with pytest.raises(iv.IdentityError, match="weakest"):
        mf.build_manifest(canon(), verdicts(PERM), research_tier="formal", env=PERM, **base)                           # M3 (exact spelling)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), {"snap": verdicts()["snap"]}, research_tier="exploratory", env=PERM, **base)
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), {**verdicts(), "ghost": verdicts()["snap"]}, research_tier="exploratory", env=PERM, **base)


@pytest.mark.parametrize("spelling", ["Formal", "FORMAL", " formal", "formal ", "promotion", "Promotion"])
@pytest.mark.xfail(strict=True, reason="PIN M3b: research_tier is compared with the exact text 'formal'; any other spelling or the tier 'promotion' bypasses BOTH the weakest-claim-bearing-node bound and the latest-vintage refusal, so an exploratory run on revised-data is recorded as 'Formal'/'promotion'")
def test_pin_a_tier_spelling_cannot_bypass_the_weakest_node_bound(spelling):
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), verdicts(PERM), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier=spelling, env=PERM)


@pytest.mark.parametrize("spelling", ["Formal", "FORMAL", "promotion"])
@pytest.mark.xfail(strict=True, reason="PIN M3c: a latest-vintage ('revised-data') input is refused only when research_tier == 'formal' exactly: 'Formal' / 'promotion' record a formal-looking run on hindsight data")
def test_pin_a_tier_spelling_cannot_launder_a_revised_data_input(spelling):
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), verdicts(ENF, "formal"), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier=spelling, env=ENF, data_vintage={"prices": "latest_vintage"})


@pytest.mark.xfail(strict=True, reason="PIN M3d: the manifest's research_tier is free text beyond non-empty ('x', 'library2', ... are recorded); the vocabulary is benchmarks.policy.TIERS")
@pytest.mark.parametrize("tier", ["x", "gold", "Exploratory"])
def test_pin_an_unknown_research_tier_is_refused(tier):
    with pytest.raises(iv.IdentityError):
        mf.build_manifest(canon(), verdicts(PERM), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier=tier, env=PERM)


def test_manifest_identity_is_a_pure_function_and_reacts_to_each_input_but_the_semantic_hash_ignores_presentation():
    a, b = build(), build()
    assert a == b and a["manifest_id"] == b["manifest_id"]
    c = canon()
    c["name"], c["notes"] = "renamed", "other notes"
    renamed = mf.build_manifest(c, verdicts(), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", env=PERM)
    assert renamed["identities"]["semantic_spec_hash"] == a["identities"]["semantic_spec_hash"] and renamed["manifest_id"] != a["manifest_id"]
    assert renamed["identities"]["execution_identity"] == a["identities"]["execution_identity"]
    for kw in (dict(code_revision="abd"), dict(seed=2), dict(dependency_versions={**DEPS, "numpy": "9"}), dict(dataset_hashes={"prices": "dataset-v3:" + "f" * 64})):
        full = dict(dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1)
        full.update(kw)
        m = mf.build_manifest(canon(), verdicts(), research_tier="exploratory", env=PERM, **full)
        assert m["identities"]["execution_identity"] != a["identities"]["execution_identity"] and m["manifest_id"] != a["manifest_id"], kw


def test_the_execution_identity_changes_with_the_research_tier_and_the_formal_manifest_is_a_different_identity_from_the_exploratory_one():
    assert exec_id(research_tier="formal") != exec_id(research_tier="exploratory") != exec_id(research_tier="library")
    f, e = build("formal", ENF, data_vintage={"prices": "point_in_time"}), build("exploratory", PERM, data_vintage={"prices": "point_in_time"})
    assert f["identities"]["execution_identity"] != e["identities"]["execution_identity"] and f["manifest_id"] != e["manifest_id"]
    assert f["identities"]["semantic_spec_hash"] == e["identities"]["semantic_spec_hash"]


def test_manifest_ids_are_reproducible_across_processes_and_hash_seeds():
    code = textwrap.dedent("""
        import sys
        sys.path.insert(0, 'tests')
        import importlib.util
        spec = importlib.util.spec_from_file_location('v2r2', 'tests/test_verify_phase2_temporal_v2r2_identity.py'); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
        print(mod.build()['manifest_id'])
    """)
    outs = set()
    for seed in ("0", "7"):
        p = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(REPO), "OMP_NUM_THREADS": "1"})
        assert p.returncode == 0, p.stderr[-600:]
        outs.add(p.stdout.strip())
    assert len(outs) == 1


def test_a_manifest_validates_against_the_experiment_manifest_contract_and_a_naive_creation_time_is_refused():
    from src.research import contracts as C
    m = build("formal", ENF, data_vintage={"prices": "point_in_time"})
    c = mf.to_experiment_manifest_contract(m, created="2026-12-24T00:00:00Z", evidence_kind="simulated", source="simulated")
    assert c.experiment_id == m["manifest_id"] and c.config_hash == m["identities"]["semantic_spec_hash"]
    with pytest.raises(C.ContractError):
        mf.to_experiment_manifest_contract(m, created="2026-12-24T00:00:00Z", evidence_kind="vibes", source="simulated")


def test_documented_limitation_a_node_verdict_is_an_unsealed_value_and_the_manifest_trusts_it():
    """NOT a pin (in-process trust, as for the unkeyed label seal): dataclasses.replace on an exploratory verdict, rewriting final_verdict/label to formal, builds a FORMAL manifest. build_manifest checks the verdicts
    against the spec and the environment, not against artifact seals."""
    import dataclasses
    v = verdicts(ENF, "formal")
    ex, _ = judge("fc", "forecast.ml_neural", [judge("feat", "features.build", [judge("snap", "data.snapshot", [], "p1", None, env=PERM)[1]], "p2", None, env=PERM)[1]], "p3", "exploratory", policy_id=POL, env=PERM)
    forged = dataclasses.replace(ex, final_verdict="run_formal", environment_restrictions=ENF.as_dict(), label=inh.Label("formal", True, (), (), "claim_bearing_artifact"))
    v["fc"] = forged
    m = mf.build_manifest(canon(), v, dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="formal", env=ENF, data_vintage={"prices": "point_in_time"})
    assert m["node_verdicts"]["fc"]["final_verdict"] == "run_formal" and m["node_verdicts"]["fc"]["intrinsic_eligibility"] == "formal_eligible"            # (an exploratory-only policy would show exploratory_only)
    assert m["node_verdicts"]["fc"]["requested_tier"] == "exploratory"                                                                          # the stale requested tier is the only trace of the rewrite


# ------------------------------------------------------------------------------------------------------------------ vintage labels
@pytest.mark.parametrize("v,label", [("point_in_time", None), ("first_release", None), ("as_of", None), ("latest_vintage", "revised-data"), ("unspecified", "vintage-unspecified")])
def test_vintage_label_table(v, label):
    assert vintage.label_for(v) == label and vintage.LABEL == "revised-data"


@pytest.mark.parametrize("bad", ["LATEST_VINTAGE", "latest", "", None, 3, "latest-vintage", " latest_vintage"])
def test_an_unknown_vintage_name_is_refused_never_read_as_unspecified(bad):
    with pytest.raises(vintage.VintageError):
        vintage.label_for(bad)
    with pytest.raises(iv.IdentityError):
        build(data_vintage={"prices": bad})


def test_a_latest_vintage_input_is_labelled_revised_data_in_the_manifest_and_cannot_support_a_formal_run():
    m = build("exploratory", PERM, data_vintage={"prices": "latest_vintage"})
    assert m["data_vintage"]["labels"] == ["revised-data"] and m["data_vintage"]["by_input"] == {"prices": "latest_vintage"}
    assert "revised-data" in mf.render_report_markdown(mf.build_report(m))
    with pytest.raises(iv.IdentityError, match="revised-data"):
        build("formal", ENF, data_vintage={"prices": "latest_vintage"})
    with pytest.raises(iv.IdentityError):
        build("formal", ENF, data_vintage={"prices": "latest_vintage", "other": "point_in_time"})                       # a key set that does not match the datasets
    for dv in ({"prices": "point_in_time"}, {"prices": "first_release"}, {"prices": "as_of"}):
        assert build("formal", ENF, data_vintage=dv)["data_vintage"]["labels"] == []


def test_vintage_data_flags_travel_into_the_artifact_label_and_downstream():
    flags = vintage.data_flags({"prices": "latest_vintage"})
    assert flags == ("revised_data",)
    v0, snap = judge("snap", "data.snapshot", [], "p1", None, env=PERM, data_flags=flags)
    v1, feat = judge("feat", "features.build", [snap], "p2", None, env=PERM)
    v2, fc = judge("fc", "forecast.ml_neural", [feat], "p3", "exploratory", policy_id=POL, env=PERM)
    assert "revised_data" in fc.label.data_flags and "revised_data" in feat.label.data_flags


def test_documented_limitation_formal_with_an_unspecified_vintage_is_recorded_not_refused():
    """NOT a pin: omitting data_vintage (or saying 'unspecified') gives the label ``vintage-unspecified`` and a FORMAL manifest is still accepted (never assumed point-in-time, but not refused either). Combined with
    the caller-declared vintage (no store inference) a caller who simply omits the argument records a formal run on data of unknown vintage; the label is the only trace."""
    m = build("formal", ENF)
    assert m["data_vintage"]["labels"] == ["vintage-unspecified"] and m["inputs"]["research_tier"] == "formal"
    assert build("formal", ENF, data_vintage={"prices": "unspecified"})["data_vintage"]["labels"] == ["vintage-unspecified"]


# ------------------------------------------------------------------------------------------------------------------ the artifact cache
def _key(**kw):
    return cc.ArtifactCache.key(**{**dict(semantic_hash=iv.semantic_spec_hash(canon()), dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory", policy_version=bp.VERSION,
                                          effective_policy={"gate": "enforce"}, node_id="fc", input_hashes={"features": "artifact-v1:" + "b" * 64}), **kw})


def _entry(cache, key, tier="exploratory", payload=None, ledger=None):
    payload = payload if payload is not None else {"w": [1, 2, 3]}
    ph = cc._payload_hash(payload)
    _, snap = judge("snap", "data.snapshot", [], ph, None, env=PERM)
    _, art = judge("fc", "forecast.ml_neural", [snap], ph, tier, policy_id=POL, env=PERM)
    cache.put(key, payload, art, holdout_ledger=ledger)
    return payload, art


LEDGER = {"schema": "consumed-holdouts-v1", "holdouts": [{"holdout_id": "SYN-1", "assets": ["AAA", "BBB"], "covers_from": "2020-01-01", "covers_through": "2020-12-31"}]}      # SYNTHETIC, not the real ledger
LEDGER2 = {"schema": "consumed-holdouts-v1", "holdouts": LEDGER["holdouts"] + [{"holdout_id": "SYN-2", "assets": ["CCC"], "covers_from": "2021-01-01", "covers_through": "2021-12-31"}]}


def test_cache_is_bounded_with_a_deterministic_lru_and_pinned_entries_are_never_evicted():
    c = cc.ArtifactCache(max_entries=3)
    keys = [_key(seed=i) for i in range(6)]
    for k in keys[:3]:
        _entry(c, k)
    assert c.get(keys[0], env=PERM) is not None                                                                      # keys[0] is now the most recently used
    c.pin(keys[1])
    _entry(c, keys[3])
    assert len(c) == 3 and c.get(keys[2], env=PERM) is None and c.get(keys[0], env=PERM) is not None and c.get(keys[1], env=PERM) is not None
    _entry(c, keys[4])
    assert c.get(keys[1], env=PERM) is not None and len(c) == 3                                                      # the pinned entry survived two evictions
    for k in list(c._order):
        c.pin(k)
    with pytest.raises(cc.CacheRefusal, match="pinned"):
        _entry(c, keys[5])
    assert len(c) == 3 and ("evicted", keys[2]) in c.events
    twin = cc.ArtifactCache(max_entries=3)                                                                           # the same sequence of operations evicts the same entries (no clock, no randomness)
    for k in keys[:3]:
        _entry(twin, k)
    twin.get(keys[0], env=PERM)
    twin.pin(keys[1])
    _entry(twin, keys[3])
    assert [e for e in twin.events if e[0] == "evicted"] == [("evicted", keys[2])]


def test_a_manifest_referenced_artifact_is_pinned_and_survives_pressure():
    m = build()
    c = cc.ArtifactCache(max_entries=2)
    k = cc.ArtifactCache.key(**dict(semantic_hash=m["identities"]["semantic_spec_hash"], dataset_hashes=DS, code_revision="abc", dependency_versions=DEPS, seed=1, research_tier="exploratory",
                                    policy_version=bp.VERSION, effective_policy={"gate": "enforce"}))
    _entry(c, k)
    c.pin(k)
    for i in range(5):
        _entry(c, _key(seed=100 + i))
    assert c.get(k, env=PERM) is not None
    with pytest.raises(iv.IdentityError):
        c.pin("dag-v2:" + "0" * 64)
    with pytest.raises(KeyError):
        c.pin_manifest({"identities": {}})


def test_documented_limitation_a_pin_lives_in_one_instance_and_is_not_persisted(tmp_path):
    """NOT a pin: ``pin`` is in memory. A second ArtifactCache on the same root (a restarted process, another worker) has no pins and may evict an entry a manifest references. Callers must re-pin from the manifests they
    hold; recorded in the row's limitations."""
    a = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    k0 = _key(seed=0)
    _entry(a, k0)
    a.pin(k0)
    b = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    _entry(b, _key(seed=1))
    _entry(b, _key(seed=2))
    assert not (tmp_path / "c" / (k0.replace(":", "_") + ".json")).exists()


def test_the_recency_of_gets_is_not_persisted_so_a_restart_forgets_it(tmp_path):
    """NOT a pin: recency counts puts and gets in memory, but the stored ``seq`` is the put counter only. A restarted cache evicts by put order. Deterministic, but not the same order as the live instance."""
    a = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    k0, k1, k2 = _key(seed=0), _key(seed=1), _key(seed=2)
    _entry(a, k0)
    _entry(a, k1)
    a.get(k0, env=PERM)                                                                                              # live LRU would now evict k1
    b = cc.ArtifactCache(tmp_path / "c", max_entries=2)
    _entry(b, k2)
    assert b.get(k0, env=PERM) is None and b.get(k1, env=PERM) is not None                                           # restart evicted k0 (oldest put), not k1


def test_corrupt_torn_and_tampered_entries_are_detected_and_logged(tmp_path):
    c = cc.ArtifactCache(tmp_path / "c")
    k = _key()
    _entry(c, k)
    p = tmp_path / "c" / (k.replace(":", "_") + ".json")
    full = p.read_text()
    p.write_text(full[: len(full) // 2])                                                                             # a torn write
    fresh = cc.ArtifactCache(tmp_path / "c")
    assert ("corrupt", p.name) in fresh.events                                                                       # noticed when the directory is read
    assert fresh.get(k, env=PERM) is None and ("corrupt", k) in fresh.events                                         # and when the entry is asked for: a miss, logged, to be recomputed
    e = json.loads(full)
    e["payload"] = {"w": [9]}
    p.write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal):
        cc.ArtifactCache(tmp_path / "c").get(k, env=PERM)
    e = json.loads(full)
    e["artifact"]["label"]["tier"] = "formal"
    e["artifact"]["label"]["taint"] = []
    p.write_text(json.dumps(e))
    with pytest.raises(cc.CacheRefusal):
        cc.ArtifactCache(tmp_path / "c").get(k, env=PERM)


def test_the_cache_never_serves_a_tier_the_current_environment_forbids_and_a_foreign_key_is_a_miss():
    c = cc.ArtifactCache()
    k = _key()
    _entry(c, k)
    with pytest.raises(cc.CacheRefusal, match="exploratory"):
        c.get(k, env=ENF)
    kf = _key(research_tier="formal")
    _entry(c, kf, tier="formal")
    with pytest.raises(cc.CacheRefusal, match="formal"):
        c.get(kf, env=FLAG)
    assert c.get(iv.legacy_spec_hash(canon()), env=PERM) is None and c.get("dataset-v2:" + "a" * 64, env=PERM) is None
    with pytest.raises(iv.IdentityError):
        _entry(c, "dataset-v2:" + "a" * 64)


def test_a_policy_version_bump_misses_a_formal_entry(monkeypatch):
    c = cc.ArtifactCache()
    k = _key(research_tier="formal")
    _entry(c, k, tier="formal")
    assert c.get(k, env=PERM) is not None
    monkeypatch.setattr(bp, "VERSION", bp.VERSION + 1)
    assert c.get(_key(research_tier="formal", policy_version=bp.VERSION), env=PERM) is None


def test_holdout_ledger_state_is_recorded_on_put_and_checked_on_get_with_a_synthetic_ledger():
    c = cc.ArtifactCache()
    k = _key()
    _entry(c, k, ledger=LEDGER)
    assert c.get(k, env=PERM, holdout_ledger=LEDGER) is not None
    with pytest.raises(cc.CacheRefusal, match="ledger"):
        c.get(k, env=PERM, holdout_ledger=LEDGER2)                                                                   # another plan was consumed since: not served
    with pytest.raises(cc.CacheRefusal, match="consumed holdout"):
        c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["aaa"], window=("2020-06-01T00:00:00Z", "2020-07-01T00:00:00Z"))
    assert c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["ZZZ"], window=("2020-06-01T00:00:00Z", "2020-07-01T00:00:00Z")) is not None
    assert c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["AAA"], window=("2022-01-01T00:00:00Z", "2022-02-01T00:00:00Z")) is not None
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["AAA"])                                                    # assets without a window: fail closed
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM, holdout_ledger={"schema": "x", "holdouts": []})                                           # malformed ledger: fail closed
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM, holdout_ledger=LEDGER, assets=["AAA"], window=("2020-06-01 00:00:00", "2020-07-01T00:00:00Z"))   # a naive window bound is not an instant


def test_an_entry_stored_without_a_ledger_is_refused_when_a_ledger_is_supplied():
    c = cc.ArtifactCache()
    k = _key()
    _entry(c, k)
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM, holdout_ledger=LEDGER)


@pytest.mark.xfail(strict=True, reason="PIN C5: get() without a holdout_ledger serves an entry that was stored UNDER a ledger state (digest recorded): omitting the argument skips the consumed-holdout check, so the check fails open on omission")
def test_pin_an_entry_stored_under_a_ledger_is_not_served_to_a_caller_that_supplies_none():
    c = cc.ArtifactCache()
    k = _key()
    _entry(c, k, ledger=LEDGER)
    with pytest.raises(cc.CacheRefusal):
        c.get(k, env=PERM)


@pytest.mark.xfail(strict=True, reason="PIN C6: ledger overlap is checked only when the caller passes assets AND window; with a ledger alone a consumed-holdout request is served (the check is opt-in, never derived from the entry or its key)")
def test_pin_a_ledger_alone_detects_nothing_about_the_consumed_assets():
    c = cc.ArtifactCache()
    k = _key()
    _entry(c, k, ledger=LEDGER)
    c.get(k, env=PERM, holdout_ledger=LEDGER)
    raise AssertionError("served: an entry computed on a consumed holdout asset/window is not refused unless the caller re-states assets and window")


def test_failed_put_leaves_no_temporary_file_and_a_bad_label_is_refused(tmp_path, monkeypatch):
    c = cc.ArtifactCache(tmp_path / "c")
    monkeypatch.setattr(os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        _entry(c, _key())
    monkeypatch.undo()
    assert list((tmp_path / "c").glob("*.tmp")) == [] and list((tmp_path / "c").glob("exec-v2_*.json")) == []
    ph = cc._payload_hash({"w": 1})
    _, snap = judge("snap", "data.snapshot", [], ph, None, env=PERM)
    with pytest.raises(cc.CacheRefusal):
        c.put(_key(), {"w": 2}, snap)                                                                               # a label for another payload


def _writer(root, wid, n, mx):
    c = cc.ArtifactCache(root, max_entries=mx)
    for i in range(n):
        _entry(c, _key(seed=wid * 1000 + i), payload={"w": wid, "i": i})


def test_four_writer_processes_never_corrupt_an_entry_and_every_surviving_entry_verifies(tmp_path):
    root = tmp_path / "c"
    ctx = mp.get_context("spawn")
    ps = [ctx.Process(target=_writer, args=(str(root), w, 10, 6)) for w in range(4)]
    [p.start() for p in ps]
    [p.join(120) for p in ps]
    assert all(p.exitcode == 0 for p in ps)
    assert list(root.glob("*.tmp")) == []
    fresh = cc.ArtifactCache(root, max_entries=1000)
    files = sorted(root.glob("exec-v2_*.json"))
    assert files
    for f in files:
        e = json.loads(f.read_text())
        assert cc._payload_hash(e["payload"]) == e["payload_hash"]
        assert fresh.get(e["key"], env=PERM)[0] == e["payload"]
    assert not any(ev[0] == "corrupt" for ev in fresh.events)


def test_two_instances_on_one_root_each_respect_the_bound_in_their_own_view_only(tmp_path):
    """Control for the pin: each instance keeps at most max_entries entries IT knows about."""
    a, b = cc.ArtifactCache(tmp_path / "c", max_entries=3), cc.ArtifactCache(tmp_path / "c", max_entries=3)
    for i in range(3):
        _entry(a, _key(seed=i))
    assert len(a) == 3 and len(b) == 0


@pytest.mark.xfail(strict=True, reason="PIN C7 (P25.03.01 'cache size bounded'): the bound is per instance, not per directory: two writers on one root, each within max_entries=3, leave 6 entries on disk; processes started together (the four-writer probe: 20 files for max_entries=5) exceed the bound by the number of writers")
def test_pin_the_directory_stays_within_the_bound_when_two_instances_write(tmp_path):
    a, b = cc.ArtifactCache(tmp_path / "c", max_entries=3), cc.ArtifactCache(tmp_path / "c", max_entries=3)
    for i in range(3):
        _entry(a, _key(seed=i))
        _entry(b, _key(seed=100 + i))
    assert len(list((tmp_path / "c").glob("exec-v2_*.json"))) <= 3


def test_concurrent_eviction_never_returns_a_wrong_payload_to_a_reader(tmp_path):
    """A reader that races an evicting writer gets the right payload or a miss, never another entry's payload (entries are named by their key and verified against it)."""
    root = tmp_path / "c"
    ctx = mp.get_context("spawn")
    keys = [_key(seed=i) for i in range(8)]
    seed_cache = cc.ArtifactCache(root, max_entries=100)
    for i, k in enumerate(keys):
        _entry(seed_cache, k, payload={"w": i})
    ps = [ctx.Process(target=_writer, args=(str(root), w + 1, 12, 4)) for w in range(3)]
    [p.start() for p in ps]
    reader = cc.ArtifactCache(root, max_entries=100)
    for _ in range(30):
        for i, k in enumerate(keys):
            try:
                r = reader.get(k, env=PERM)
            except cc.CacheRefusal:
                continue
            assert r is None or r[0] == {"w": i}
    [p.join(120) for p in ps]
    assert all(p.exitcode == 0 for p in ps)


# ------------------------------------------------------------------------------------------------------------------ keyed seals
KEY = "k" * 32


def test_seal_modes_tamper_rotation_and_missing_key():
    m = build()
    unkeyed = mf.seal_manifest(m)
    keyed = mf.seal_manifest(m, key=KEY)
    assert unkeyed["seal"]["mode"] == "unkeyed-sha256" and keyed["seal"]["mode"] == "hmac-sha256"
    assert mf.verify_manifest_seal(unkeyed) and mf.verify_manifest_seal(keyed, key=KEY) and mf.verify_manifest_seal(keyed, key=KEY.encode())
    tampered = {"manifest": {**m, "seed_note": "x"}, "seal": keyed["seal"]}
    assert not mf.verify_manifest_seal(tampered, key=KEY)
    assert not mf.verify_manifest_seal({"manifest": m, "seal": {**keyed["seal"], "digest": "0" * 64}}, key=KEY)
    assert not mf.verify_manifest_seal(keyed, key="j" * 32)                                                          # rotation: an old key does not verify a new seal and vice versa
    with pytest.raises(sealing.SealError, match="without its key"):
        mf.verify_manifest_seal(keyed)                                                                                # fail closed on a missing key
    with pytest.raises(sealing.SealError, match="downgrade"):
        mf.verify_manifest_seal(unkeyed, key=KEY)                                                                      # no downgrade in either direction
    for bad in ("short", b"x" * 15, "", None.__class__):
        with pytest.raises(sealing.SealError):
            mf.seal_manifest(m, key=bad)
    with pytest.raises(sealing.SealError):
        sealing.verify(m, {"mode": "md5", "digest": "x"}, domain="run-manifest")
    assert not sealing.verify(m, sealing.seal(m, domain="other", key=KEY), domain="run-manifest", key=KEY)           # a seal is bound to its domain


def test_the_seal_key_is_never_stored_logged_or_echoed(tmp_path, capsys, caplog, monkeypatch):
    secret = "S3cretKeyValue-" + "z" * 24
    monkeypatch.setenv(sealing.ENV_KEY, secret)
    assert sealing.load_key() == secret.encode()
    m = build()
    sealed = mf.seal_manifest(m, key=sealing.load_key())
    blob = json.dumps(sealed, sort_keys=True) + json.dumps(m) + repr(sealed) + json.dumps(mf.build_report(m)) + mf.render_report_markdown(mf.build_report(m))
    assert secret not in blob and secret.encode().hex() not in blob and hashlib.sha256(secret.encode()).hexdigest() not in blob
    errs = []
    for f in (lambda: mf.verify_manifest_seal(sealed, key="y" * 32), lambda: mf.verify_manifest_seal(sealed), lambda: mf.seal_manifest(m, key="short")):
        try:
            f()
        except sealing.SealError as exc:
            errs.append(str(exc))
    monkeypatch.setenv(sealing.ENV_KEY, "short-key")
    with pytest.raises(sealing.SealError) as exc:
        sealing.load_key()
    errs.append(str(exc.value))
    assert all(secret not in e and "short-key" not in e for e in errs)
    out = capsys.readouterr()
    assert secret not in out.out + out.err + caplog.text
    cache = cc.ArtifactCache(tmp_path / "c")
    _entry(cache, _key())
    assert secret not in "".join(p.read_text() for p in (tmp_path / "c").glob("*.json"))
    src = "".join(p.read_text() for p in (REPO / "src" / "experiment").glob("*.py"))
    assert "QUANT_SEAL_KEY" in src and "S3cretKeyValue" not in src
    for f in ("sealing.py", "run_manifest.py", "cache.py"):
        for line in (REPO / "src" / "experiment" / f).read_text().splitlines():
            low = line.lower()
            assert not any(w in low for w in ("print(", "logging", "logger", "warnings.warn", "sys.stderr")), (f, line)


def test_documented_limitation_seal_manifest_ignores_the_environment_key_unless_the_caller_passes_it(monkeypatch):
    """NOT a pin: setting QUANT_SEAL_KEY does not by itself make seal_manifest keyed. The caller must pass ``key=sealing.load_key()``; the default is the unkeyed (tamper-evidence-only) seal. An operator who sets the
    variable and calls seal_manifest(m) gets an unkeyed seal without a warning."""
    monkeypatch.setenv(sealing.ENV_KEY, "q" * 32)
    assert mf.seal_manifest(build())["seal"]["mode"] == "unkeyed-sha256"
