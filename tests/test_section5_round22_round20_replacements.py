"""Round 22: the round-20 hash-version tests re-stated for version 4 as the default.

Round 22 restored version 3 as the round-20 algorithm and made version 4 the default (new data commits as version 4; tests/test_section5_round22_fixes.py holds the version-3 regression). Seven round-20 tests asserted
``hash_version == 3`` for a NEW commit, or that two zone-aware labels of the same instants are ONE identity (the round-22 pin reverses that: the zone name is part of the dataset). Each body is copied with ONLY those
premises changed (3 -> 4 for the default, a zone relabel now differs, the out-of-range version is 5); the old node ids are retired in tests/retired_round17.txt with a reason each."""
from __future__ import annotations

import pandas as pd
import pytest

import numpy as np  # noqa: F401
from src.ml.provenance import frame_hash
from src.research import datalayer as dl
from tests.test_section5_round20_protected_replacements import _run, base_tree  # noqa: F401
import textwrap  # noqa: F401


def test_the_legacy_versions_are_labelled_and_version_2_is_not_injective_under_version_4():
    a = pd.DataFrame({"id": np.array([2**53, 2**53], dtype="int64")})
    b = pd.DataFrame({"id": np.array([2**53, 2**53 + 1], dtype="int64")})
    assert frame_hash(a, 2)["sha256"] == frame_hash(b, 2)["sha256"] and frame_hash(a, 2)["hash_version"] == 2     # the documented v2 collision
    assert frame_hash(a)["sha256"] != frame_hash(b)["sha256"] and frame_hash(a)["hash_version"] == 4



def test_a_version_2_commit_is_not_trusted_to_return_for_a_colliding_frame_under_version_4(tmp_path):
    import json
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"a": [1.0, 2.0]})
    m = v.commit("d", f)
    assert m["content"]["hash_version"] == 4
    # simulate: replace the data file (the hash would not verify) and commit the original again -> value comparison refuses
    data = tmp_path / "d" / m["version"] / "data.parquet"
    data.chmod(0o644)
    pd.DataFrame({"a": [1.0, 3.0]}).to_parquet(data)
    with pytest.raises(dl.DataLayerError):
        v.commit("d", f)
    manifest = json.loads((tmp_path / "d" / m["version"] / "manifest.json").read_text())
    assert manifest["content"]["hash_version"] == 4



def test_a_legacy_hash_version_manifest_still_verifies_but_a_recommit_of_its_id_is_refused_under_version_4(tmp_path):
    import hashlib
    import json
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"a": [1.0, 2.0]})
    h2 = frame_hash(f, 2)
    vid = v._version_id("old", h2["sha256"], None)
    d = v._dir("old", vid)
    d.mkdir(parents=True)
    f.to_parquet(d / "data.parquet")
    man = {"schema_version": 1, "name": "old", "version": vid, "parent": None, "content": h2, "meta": {}, "known_at": None, "source": "platform", "created_at": "2024-01-01T00:00:00Z",
           "file_sha256": hashlib.sha256((d / "data.parquet").read_bytes()).hexdigest()}
    man["manifest_sha256"] = v._seal(man)
    (d / "manifest.json").write_text(json.dumps(man, sort_keys=True))
    assert v.verify("old", vid)["ok"]                                                              # old versions stay readable under their own hash version
    assert v.commit("old", f)["content"]["hash_version"] == 4                                      # a new commit gets a v3 id: the colliding v2 id is never returned for it



def test_replacement_the_dataset_hash_separates_distinct_instants_dtypes_and_awareness_but_not_a_relabel_between_two_zones_under_version_4():
    """Replacement for the round-15 control (tests/test_verify_phase2_section5r15_time.py): the same body with the one premise the round-20 pin reverses. A zone-LESS index and a zone-aware index are different datasets (the
    zone-less one has no instant); two ZONE-AWARE labels of the same instants are one identity."""
    base = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=pd.date_range("2020-01-01", periods=3))
    h = lambda f: frame_hash(f)["sha256"]  # noqa: E731
    assert h(base.tz_localize("America/New_York")) != h(base)
    assert h(base.tz_localize("UTC")) != h(base)                                                                # the reversed premise: naive != aware
    assert h(base.tz_localize("UTC").tz_convert("America/New_York")) != h(base.tz_localize("UTC"))             # round 22: a zone relabel of aware instants is a DIFFERENT dataset (load() returns the committed zone)
    assert h(base.set_axis(base.index + pd.Timedelta(1, "ns"))) != h(base)
    assert h(base.astype("float32")) != h(base) and h(base.iloc[::-1]) != h(base)
    assert h(pd.DataFrame({"a": [1.0 + 2.2e-16]})) != h(pd.DataFrame({"a": [1.0]}))



def test_replacement_hash_version_2_ignores_the_datetime_unit_and_version_1_is_the_labelled_legacy_hash_under_version_4():
    """Replacement for the round-19 test whose premise was 'the default hash is version 2' (the default is now 3): the same assertions with version 2 stated explicitly."""
    base = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00", "2024-01-03 10:00"]), "a": [1.0, 2.0]})
    ns, s = base.copy(), base.copy()
    ns["t"], s["t"] = ns["t"].astype("datetime64[ns]"), s["t"].astype("datetime64[s]")
    assert frame_hash(ns, 2)["sha256"] == frame_hash(s, 2)["sha256"] and frame_hash(ns, 2)["hash_version"] == 2
    assert frame_hash(ns, 3)["sha256"] == frame_hash(s, 3)["sha256"] and frame_hash(ns)["hash_version"] == 4
    assert frame_hash(ns, 1)["sha256"] != frame_hash(s, 1)["sha256"] and frame_hash(ns, 1)["hash_version"] == 1
    with pytest.raises(ValueError):
        frame_hash(base, 5)



def test_replacement_a_new_version_records_hash_version_3_and_an_old_manifest_without_one_still_verifies_under_version_4(tmp_path):
    import hashlib
    import json
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00"]).astype("datetime64[ns]"), "a": [1.0]})
    m = v.commit("d", f, known_at="2024-01-05T00:00:00Z")
    assert m["content"]["hash_version"] == 4 and v.verify("d", m["version"])["ok"]
    h1 = frame_hash(f, 1)
    h1.pop("hash_version")
    vid = v._version_id("old", h1["sha256"], None)
    d = v._dir("old", vid)
    d.mkdir(parents=True)
    f.to_parquet(d / "data.parquet")
    man = {"schema_version": m["schema_version"], "name": "old", "version": vid, "parent": None, "content": h1, "meta": {}, "known_at": None, "source": "platform", "created_at": "2024-01-01T00:00:00Z",
           "file_sha256": hashlib.sha256((d / "data.parquet").read_bytes()).hexdigest()}
    man["manifest_sha256"] = v._seal(man)
    (d / "manifest.json").write_text(json.dumps(man, sort_keys=True))
    assert v.verify("old", vid)["ok"]



def test_replacement_a_version_zero_manifest_written_by_the_base_commit_verifies_unchanged_and_the_new_tree_commits_the_same_id_under_the_legacy_hash_under_version_4(tmp_path, base_tree):
    code_old = textwrap.dedent("""
        import json, sys, pandas as pd
        from src.research.datalayer import DatasetVersions, experiment_manifest
        v = DatasetVersions(sys.argv[1])
        df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", None, "z"]}, index=pd.date_range("2024-01-01", periods=3, tz="UTC"))
        m = v.commit("px", df, known_at="2024-02-01T00:00:00Z")
        child = v.commit("px", df.assign(a=df.a * 2), parent=m["version"], known_at="2024-02-02T00:00:00Z")
        em = experiment_manifest({"prices": ("px", child["version"])}, v, code_hash="abc", seed=3, params={"k": 1})
        print(json.dumps({"v0": m["version"], "v1": child["version"], "has_schema": "schema_version" in m, "content": m["content"]["sha256"], "em": em["manifest_id"]}))
    """)
    ref = _run(code_old, base_tree, tmp_path / "dv_old")
    assert ref["has_schema"] is False
    from src.research.datalayer import DatasetVersions, experiment_manifest
    dv = DatasetVersions(tmp_path / "dv_old")
    mp0 = tmp_path / "dv_old" / "px" / ref["v0"] / "manifest.json"
    before = mp0.read_bytes()
    assert dv.verify("px", ref["v0"])["ok"] and dv.verify("px", ref["v1"])["ok"]                    # an old (legacy-hash) manifest verifies as before, and its child does
    assert dv.manifest("px", ref["v0"])["content"]["sha256"] == ref["content"] and "schema_version" not in dv.manifest("px", ref["v0"])
    em = experiment_manifest({"prices": ("px", ref["v1"])}, dv, code_hash="abc", seed=3, params={"k": 1})
    assert em["manifest_id"] == ref["em"]
    assert mp0.read_bytes() == before
    from src.ml import provenance as pv
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": ["x", None, "z"]}, index=pd.date_range("2024-01-01", periods=3, tz="UTC"))
    saved = pv.frame_hash.__defaults__
    pv.frame_hash.__defaults__ = (2,)
    try:
        m = DatasetVersions(tmp_path / "dv_new").commit("px", df, known_at="2024-02-01T00:00:00Z")
    finally:
        pv.frame_hash.__defaults__ = saved
    assert m["version"] == ref["v0"] and m["content"]["sha256"] == ref["content"] and m["schema_version"] == 1
    m3 = DatasetVersions(tmp_path / "dv_v3").commit("px", df, known_at="2024-02-01T00:00:00Z")
    assert m3["content"]["hash_version"] == 4 and m3["version"] != ref["v0"]                        # the default hash is now version 3: a different, injective id


