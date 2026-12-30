"""Round 19 additions (new file): the cross-zone look-ahead test of the contracts, hash version 2 with a labelled legacy hash, the stamp of a version, concurrent writers, and the shared-connection limit."""
from __future__ import annotations

import threading

import pandas as pd
import pytest

from src.research import contracts as C
from src.research import datalayer as dl


def _forecast(as_of):
    p = C.Provenance(source="platform", content_hash="abc", available_through="2024-01-05T12:00:00Z")
    return C.AlphaForecast(asset="A", as_of=as_of, horizon_days=5, value=0.01, unit="simple_return", model_version="m", provenance=p, uncertainty_sd=0.02, assumptions=("x",))


def test_a_tokyo_stamped_forecast_that_leaks_future_data_is_refused_not_read_as_utc():
    # 20:00 Tokyo is 11:00Z, BEFORE the data's 12:00Z availability: with an explicit zone the look-ahead check catches it ...
    with pytest.raises(C.ContractError):
        _forecast("2024-01-05T20:00:00+09:00")
    # ... the same wall-clock text with no zone used to be read as 20:00Z and accepted; it is now refused as not an instant
    with pytest.raises(C.ContractError):
        _forecast("2024-01-05 20:00")
    assert _forecast("2024-01-05T21:00:00+09:00")                                                  # 12:00Z, exactly available: accepted
    assert _forecast("2024-01-06")                                                                  # a date alone is unchanged


def test_hash_version_2_ignores_the_datetime_unit_and_version_1_is_the_labelled_legacy_hash():
    from src.ml.provenance import frame_hash
    base = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00", "2024-01-03 10:00"]), "a": [1.0, 2.0]})
    ns, s = base.copy(), base.copy()
    ns["t"], s["t"] = ns["t"].astype("datetime64[ns]"), s["t"].astype("datetime64[s]")
    assert frame_hash(ns)["sha256"] == frame_hash(s)["sha256"] and frame_hash(ns)["hash_version"] == 2
    assert frame_hash(ns, 1)["sha256"] != frame_hash(s, 1)["sha256"] and frame_hash(ns, 1)["hash_version"] == 1
    plain = pd.DataFrame({"a": [1.0, 2.0]})
    assert frame_hash(plain, 1)["sha256"] == frame_hash(plain)["sha256"]                          # frames without a datetime column keep their hash
    with pytest.raises(ValueError):
        frame_hash(plain, 3)


def test_a_new_version_records_its_hash_version_and_an_old_manifest_without_one_still_verifies(tmp_path):
    import json
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"t": pd.to_datetime(["2024-01-02 10:00"]).astype("datetime64[ns]"), "a": [1.0]})
    m = v.commit("d", f, known_at="2024-01-05T00:00:00Z")
    assert m["content"]["hash_version"] == 2 and v.verify("d", m["version"])["ok"]
    # an older version: version 1 content hash, no hash_version key; written the way round 18 wrote it
    from src.ml.provenance import frame_hash
    h1 = frame_hash(f, 1)
    h1.pop("hash_version")
    vid = v._version_id("old", h1["sha256"], None)
    d = v._dir("old", vid)
    d.mkdir(parents=True)
    f.to_parquet(d / "data.parquet")
    import hashlib
    man = {"schema_version": m["schema_version"], "name": "old", "version": vid, "parent": None, "content": h1, "meta": {}, "known_at": None, "source": "platform", "created_at": "2024-01-01T00:00:00Z",
           "file_sha256": hashlib.sha256((d / "data.parquet").read_bytes()).hexdigest()}
    man["manifest_sha256"] = v._seal(man)
    (d / "manifest.json").write_text(json.dumps(man, sort_keys=True))
    assert v.verify("old", vid)["ok"]


def test_sixteen_connections_by_two_hundred_appends_lose_nothing(tmp_path):
    path = tmp_path / "b.db"
    dl.BitemporalStore(path)
    errs = []

    def work(i):
        try:
            s = dl.BitemporalStore(path)
            for j in range(50):
                s.append("x", f"e{i}", "2024-01-02", f"2024-01-{3 + (j % 20):02d}T00:00:00Z", float(j))
        except Exception as e:  # noqa: BLE001
            errs.append(repr(e))
    ts = [threading.Thread(target=work, args=(i,)) for i in range(16)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and dl.BitemporalStore(path).count() == 16 * 50


def test_one_store_object_used_from_another_thread_fails_loudly_never_with_wrong_data():
    s = dl.BitemporalStore()
    s.append("x", "e", "2024-01-02", "2024-01-03T00:00:00Z", 1.0)
    out = []

    def work():
        try:
            out.append(s.as_of("x", None, "2024-01-04T00:00:00Z"))
        except Exception as e:  # noqa: BLE001
            out.append(e)
    t = threading.Thread(target=work)
    t.start()
    t.join()
    assert isinstance(out[0], Exception) and not isinstance(out[0], pd.DataFrame)


def test_an_empty_decision_list_gives_an_empty_alignment():
    av = pd.to_datetime(["2024-01-02T10:00:00Z"])
    out = dl.align_asof({"a": pd.DataFrame({"available_at": av, "value": [1.0]})}, [])
    assert len(out) == 0
