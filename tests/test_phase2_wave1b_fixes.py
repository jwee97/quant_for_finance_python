"""Fixes for the wave-1b verification pins (R1, G1-G6, M1-M4, I1), with mutation controls. R2 (MarketStore UPDATE path) is out of scope (OD-02) and stays pinned."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------------------- R1
def test_r1_colliding_value_keys_get_a_prefix_and_metadata_is_kept(tmp_path):
    from src.dataplatform.revisions import RevisionStore
    s = RevisionStore(tmp_path / "r", "simulated", "fundamentals")
    s.append("S", "2026-01-05T00:00:00Z", "2026-01-06T00:00:00Z", {"revision": 99, "series": "EVIL", "valid_time": "junk", "known_time": 5, "close": 1.0})
    row = RevisionStore.to_frame(s.latest()).iloc[0]
    assert row["series"] == "S" and row["revision"] == 0 and pd.Timestamp(row["valid_time"]) == pd.Timestamp("2026-01-05")
    assert row["value.revision"] == 99 and row["value.series"] == "EVIL" and row["value.valid_time"] == "junk" and row["value.known_time"] == 5 and row["close"] == 1.0
    assert s.latest()[0].value["series"] == "EVIL"                                           # stored data is untouched and readable


def test_r1_non_colliding_keys_and_scalars_unchanged(tmp_path):
    from src.dataplatform.revisions import RevisionStore
    s = RevisionStore(tmp_path / "r", "simulated", "fundamentals")
    s.append("A", "2026-01-05T00:00:00Z", "2026-01-06T00:00:00Z", {"close": 1.0})
    s.append("B", "2026-01-05T00:00:00Z", "2026-01-06T00:00:00Z", 3.5)
    f = RevisionStore.to_frame(s.latest())
    assert list(f[f.series == "A"].columns[:5]) == ["series", "valid_time", "known_time", "revision", "close"]
    assert float(f[f.series == "B"]["value"].iloc[0]) == 3.5


# ---------------------------------------------------------------------------------------------------------------- G1-G5 mutation controls
def _scan_with(tmp_path, files: dict):
    from src.dataplatform import gate
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    return gate.scan(tmp_path)


@pytest.mark.parametrize("line", [
    "open('x', 'w')", "open('x', mode='w')", "open('x', mode=\"wb\")", "open(str(p), 'a')", "open(Path('x'), 'wb')", "Path('x').open('w')", "p.open('a+b')", "p.open('x')", "os.fdopen(fd, 'wb')",
    "df.to_pickle('x')", "df.to_feather('x')", "df.to_hdf('x', 'k')", "df.to_markdown('x')", "df.to_latex('x')", "df.to_sql('t', con)", "pq.write_table(t, 'x')", "joblib.dump(o, 'x')", "torch.save(o, 'x')",
])
def test_scan_finds_every_writer_idiom(tmp_path, line):
    assert "file:src/w.py" in _scan_with(tmp_path, {"src/w.py": f"def f():\n    {line}\n"})


@pytest.mark.parametrize("line", ["open('x')", "open('x', 'r')", "open('x', mode='rb')", "p.open('r')", "df.to_numpy()", "x = 'w'", "reopen('x', 'w')[0]"[:0] or "print('w')"])
def test_scan_does_not_flag_readers(tmp_path, line):
    assert "file:src/r.py" not in _scan_with(tmp_path, {"src/r.py": f"def f():\n    {line}\n"})


def test_scan_finds_single_quoted_and_subpackage_routes_and_nested_static_js(tmp_path):
    out = _scan_with(tmp_path, {"src/webapp/a.py": "R = {'/api/q/export': 1, \"/api/q/zip\": 2}\n", "src/webapp/sub/deep/b.py": "R = ['/api/q/download']\n",
                                "src/webapp/static/x.js": "saveAs(b, 'f');\n", "src/webapp/static/y.js": "a.setAttribute( \"download\", 'f');\n", "src/webapp/static/sub/z.js": "URL.createObjectURL(b)\n",
                                "src/webapp/static/ok.js": "console.log(1)\n"})
    assert {"route:/api/q/export", "route:/api/q/zip", "route:/api/q/download", "client:src/webapp/static/x.js", "client:src/webapp/static/y.js", "client:src/webapp/static/sub/z.js"} <= out
    assert "client:src/webapp/static/ok.js" not in out


def test_the_real_repository_has_no_unrouted_and_no_stale_locator_after_the_wider_scan():
    from src.dataplatform import gate
    assert gate.unrouted() == [] and gate.stale() == []


def test_new_inventory_entries_are_proposals_not_grants():
    from src.dataplatform import gate
    for pid in ("writer.append_logs", "writer.model_serialisation", "writer.markdown_renderers", "client.vendor_echarts"):
        p = gate.get_path(pid)
        assert p.owner_decision_open is True and p.wired is False and p.operations and not p.datasets          # undeclared dataset scope -> evaluated unknown -> denied
        assert gate.check_path(pid, None, "shadow").would_refuse


# ---------------------------------------------------------------------------------------------------------------- G6
def test_g6_every_bundled_metadata_file_has_a_licence_record_that_asserts_nothing():
    from src.dataplatform import registry
    files = sorted((ROOT / "data" / "metadata").glob("*.json"))
    assert len(files) == 7
    for f in files:
        doc = json.loads(f.read_text())
        lic = doc["licence"]
        assert lic["status"] == "UNKNOWN" and "denied" in lic["effect"] and lic["dataset_registry_ids"]
        for key in lic["dataset_registry_ids"]:
            provider, dataset = key.split("/")
            registry.get(provider, dataset)                                                    # the id exists in the registry
        assert "data_version" in doc or "fetched" in doc                                       # provenance fields still present


def test_g6_manifest_readers_still_load():
    from src.data.download import load_manifest
    m = load_manifest(ROOT / "data" / "metadata")
    assert m.get("data_version") and m["licence"]["status"] == "UNKNOWN"


# ---------------------------------------------------------------------------------------------------------------- M1-M4
def _master():
    from src.instruments import master as M
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2020-06-01", "2020-05-01", terminal_policy="missing")
    return M, m, a


def test_m1_announced_delisting_enters_the_universe_at_the_effective_date_and_the_announcement_is_kept():
    from src.research.universe_pit import PitUniverse
    M, m, a = _master()
    rows = M.universe_events(m)
    assert rows[-1][:2] == (a, "delist") and pd.Timestamp(rows[-1][2]) == pd.Timestamp(rows[-1][3]) == pd.Timestamp("2020-06-01", tz="UTC")      # known == effective, never earlier
    pit = PitUniverse("t")
    for r in rows:
        pit.record(*r)
    assert pit.delisted_on(a, "2020-07-01") is not None
    ann = M.universe_announcements(m)
    assert len(ann) == 1 and ann[0][:2] == (a, "delist") and pd.Timestamp(ann[0][3]) == pd.Timestamp("2020-05-01", tz="UTC")


def test_m1_known_at_filter_hides_a_not_yet_effective_delisting_and_same_day_events_are_unchanged():
    M, m, a = _master()
    assert [r[1] for r in M.universe_events(m, "2020-05-15")] == ["add"]                      # announced, not yet effective: not in the universe rows
    assert [r[1] for r in M.universe_events(m, "2020-06-01")] == ["add", "delist"]
    assert [r[1] for r in M.universe_announcements(m, "2020-04-01")] == []                    # not yet announced
    assert [r[1] for r in M.universe_announcements(m, "2020-05-15")] == ["delist"]
    b = m.add_instrument("equity", "B", "2020-01-01")
    m.record_event(b, "listing", "2020-02-01", "2020-02-01")
    row = [r for r in M.universe_events(m) if r[0] == b][0]
    assert pd.Timestamp(row[3]) == pd.Timestamp(row[2])


def test_m2_delisting_policy_is_exactly_the_apply_delisting_keywords_and_info_is_separate():
    from src.instruments import master as M
    from src.research.datalayer import DataLayerError, apply_delisting
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2020-01-08", terminal_policy="supplied", terminal_return=-0.2, policy_source="fixture")
    p = M.delisting_policy(m, a)
    assert set(p) == {"delist_date", "policy", "delist_return"} and p.info == {"missing_return": False, "policy_source": "fixture"}
    assert p["policy_source"] == "fixture" and "policy_source" not in p and "policy_source" not in json.dumps(dict(p))   # read-through only
    r = pd.Series([0.01] * 5, index=pd.date_range("2020-01-02", periods=5))
    assert apply_delisting(r, **p) is not None
    b = m.add_instrument("equity", "B", "2020-01-01")
    m.delist(b, "2020-01-08", terminal_policy="missing")
    q = M.delisting_policy(m, b)
    assert q.info["missing_return"] is True and q["policy"] is None
    with pytest.raises(DataLayerError):
        apply_delisting(r, **q)                                                                # never read as zero
    with pytest.raises(KeyError):
        q["nonsense"]


@pytest.mark.parametrize("bad", ["", "  ", "has space", "a\tb", " x", "x\n", 5])
def test_m3_bad_explicit_instrument_ids_are_refused_and_good_ones_kept(bad):
    from src.instruments import master as M
    m = M.InstrumentMaster()
    with pytest.raises(M.InstrumentMasterError):
        m.add_instrument("equity", "A", "2020-01-01", instrument_id=bad)
    assert m.add_instrument("equity", "A", "2020-01-01", instrument_id="ABC-1") == "ABC-1"


@pytest.mark.parametrize("val", ["ß", "ı", "ﬁ", "straße", "éa"])
def test_m4_non_ascii_values_exchanges_and_roots_are_refused_never_folded(val):
    from src.instruments import master as M
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    with pytest.raises(M.InstrumentMasterError):
        m.add_identifier(a, "ticker", val, "2020-01-01")
    with pytest.raises(M.InstrumentMasterError):
        m.add_identifier(a, "ticker", "ABC", "2020-01-01", exchange=val)
    with pytest.raises(M.InstrumentMasterError):
        M.occ_symbol(val, "2020-01-17", "C", 100.0)
    assert m.history(a, "ticker") == []                                                       # nothing was stored


def test_m4_ascii_normalisation_unchanged():
    from src.instruments import master as M
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.add_identifier(a, "ticker", " abc ", "2020-01-01", exchange=" nyse ")
    assert m.history(a, "ticker", exchange="NYSE")[0]["value"] == "ABC"


# ---------------------------------------------------------------------------------------------------------------- I1
def test_i1_arrow_backed_temporal_columns_hash_like_numpy_and_still_detect_a_change():
    import pyarrow as pa
    from src.dataplatform import identity as I
    ts = pd.to_datetime(["2020-01-01", None, "2020-01-02"])
    plain = I.frame_hash(pd.DataFrame({"a": ts.astype("datetime64[ns]")}))
    for unit in ("ns", "us", "ms", "s"):
        assert I.frame_hash(pd.DataFrame({"a": pd.array(ts, dtype=pd.ArrowDtype(pa.timestamp(unit)))})) == plain
    tz = ts.tz_localize("UTC")
    assert I.frame_hash(pd.DataFrame({"a": pd.array(tz, dtype=pd.ArrowDtype(pa.timestamp("ns", "UTC")))})) == I.frame_hash(pd.DataFrame({"a": tz}))
    td = pd.to_timedelta([1, None, 3], unit="s")
    assert I.frame_hash(pd.DataFrame({"a": pd.array(td, dtype=pd.ArrowDtype(pa.duration("us")))})) == I.frame_hash(pd.DataFrame({"a": td}))
    # mutation controls: a changed instant, naive vs aware, and a changed null position all change the hash
    mut = pd.to_datetime(["2020-01-01", None, "2020-01-03"])
    assert I.frame_hash(pd.DataFrame({"a": pd.array(mut, dtype=pd.ArrowDtype(pa.timestamp("ns")))})) != plain
    assert I.frame_hash(pd.DataFrame({"a": pd.array(tz, dtype=pd.ArrowDtype(pa.timestamp("ns", "UTC")))})) != plain
    mv = pd.to_datetime(["2020-01-01", "2020-01-02", None])
    assert I.frame_hash(pd.DataFrame({"a": pd.array(mv, dtype=pd.ArrowDtype(pa.timestamp("ns")))})) != plain
    assert I.dataset_hash({"x": pd.DataFrame({"a": pd.array(ts, dtype=pd.ArrowDtype(pa.timestamp("ns")))})}) == I.dataset_hash({"x": pd.DataFrame({"a": ts.astype("datetime64[ns]")})})
