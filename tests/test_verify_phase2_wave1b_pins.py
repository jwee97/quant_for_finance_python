"""Strict xfail pins (wave 1b verification): each documents ONE defect or unmet criterion, with a minimal reproduction. When the defect is fixed the pin XPASSes (strict -> failure), which forces its removal and a re-verification.
Confirm the stated reason with:  python -m pytest tests/test_verify_phase2_wave1b_pins.py --runxfail -q -o addopts=''.   PIN4 (licence attribution) is tracked elsewhere and is NOT pinned here."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)


# ---------------------------------------------------------------------------------------------------------------- revisions
@strict("W1B-R1: RevisionStore.to_frame builds {**base, **value}: a value key named series/valid_time/known_time/revision silently OVERWRITES the metadata column (or crashes on the date parse)")
def test_pin_r1_to_frame_value_keys_must_not_overwrite_metadata(tmp_path):
    from src.dataplatform.revisions import RevisionStore
    s = RevisionStore(tmp_path / "r", "simulated", "fundamentals")
    s.append("S", "2026-01-05T00:00:00Z", "2026-01-06T00:00:00Z", {"revision": 99, "series": "EVIL", "close": 1.0})
    row = RevisionStore.to_frame(s.latest()).iloc[0]
    assert row["series"] == "S" and row["revision"] == 0


@strict("W1B-R2 (P24.02.02 unmet criterion, out of scope by OD-02): MarketStore.upsert_bars still UPDATEs bars in place; after a re-download with a different close only the new value is in MarketStore")
def test_pin_r2_marketstore_keeps_both_values_after_a_revision(tmp_path):
    from src.marketdata.storage import MarketStore
    ms = MarketStore(tmp_path)
    key = ms.key("massive", "stocks", "AAA")
    idx = pd.to_datetime(["2026-01-05"])
    f = lambda c: pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0}, index=idx)
    ms.upsert_bars(key, f(10.0))
    ms.upsert_bars(key, f(12.0))
    import sqlite3
    con = sqlite3.connect(ms.path)
    closes = {r[0] for r in con.execute("SELECT close FROM bars WHERE symbol='AAA'")}
    assert closes == {10.0, 12.0}


# ---------------------------------------------------------------------------------------------------------------- gate scan evasions
@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("pintree") / "r"
    root.mkdir()
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src", root / "src", ignore=ign)
    shutil.copytree(ROOT / "scripts", root / "scripts", ignore=ign)
    shutil.copy(ROOT / "pyproject.toml", root / "pyproject.toml")
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "metadata").mkdir(parents=True)
    for p in (ROOT / "data" / "raw").iterdir():
        (root / "data" / "raw" / p.name).mkdir() if p.is_dir() else (root / "data" / "raw" / p.name).write_text("x")
    return root


def _plant(tree, rel, text, locator):
    from src.dataplatform import gate
    f = tree / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    try:
        return locator in gate.unrouted(tree)
    finally:
        f.unlink()
        if f.parent != tree / "src" and f.parent.name == "zzsub":
            shutil.rmtree(f.parent)


@strict("W1B-G1: the writer pattern only knows open(path, 'w') with a POSITIONAL mode; open(path, mode='w'), open(path, mode=\"wb\") and Path.open('w') are not found, so a new writer is unrouted-invisible")
@pytest.mark.parametrize("line", ["open('x', mode='w')", "open('x', mode=\"wb\")", "Path('x').open('w')"])
def test_pin_g1_scan_finds_keyword_mode_and_path_open_writers(tree, line):
    assert _plant(tree, "src/zz_pin_g1.py", f"from pathlib import Path\ndef f():\n    {line}\n", "file:src/zz_pin_g1.py")


@strict("W1B-G2: the writer pattern lists to_csv/to_parquet/to_json/... but not to_pickle, to_feather, to_hdf, to_markdown, to_latex, to_sql, pq.write_table, joblib.dump, torch.save: a new exporter using them is not found")
@pytest.mark.parametrize("line", ["df.to_pickle('x')", "df.to_feather('x')", "df.to_hdf('x', 'k')", "df.to_markdown('x')", "df.to_latex('x')", "pq.write_table(t, 'x')", "joblib.dump(o, 'x')", "torch.save(o, 'x')"])
def test_pin_g2_scan_finds_other_common_table_and_object_writers(tree, line):
    assert _plant(tree, "src/zz_pin_g2.py", f"def f():\n    {line}\n", "file:src/zz_pin_g2.py")


@strict("W1B-G3: the route pattern matches only DOUBLE-quoted strings; a route registered with single quotes ('/api/zz/export') is not found")
def test_pin_g3_scan_finds_a_single_quoted_export_route(tree):
    assert _plant(tree, "src/webapp/zz_pin_g3.py", "ROUTES = {'/api/zz/export': 1}\n", "route:/api/zz/export")


@strict("W1B-G4: only src/webapp/*.py is scanned for routes; an export route defined in a sub-package of src/webapp is not found")
def test_pin_g4_scan_finds_a_route_in_a_webapp_subpackage(tree):
    assert _plant(tree, "src/webapp/zzsub/r.py", 'ROUTES = {"/api/zz/export": 1}\n', "route:/api/zz/export")


@strict("W1B-G5: the client pattern is download( | .download = | createObjectURL in src/webapp/static/*.js only; saveAs(blob), a.setAttribute('download', ...) and a script in a static sub-directory are not found")
@pytest.mark.parametrize("rel,text", [("src/webapp/static/zz_pin_g5.js", "saveAs(blob, 'x.csv');\n"), ("src/webapp/static/zz_pin_g5.js", "a.setAttribute('download', 'x.csv');\n"), ("src/webapp/static/zzsub/x.js", "const u = URL.createObjectURL(b);\n")])
def test_pin_g5_scan_finds_other_client_download_idioms(tree, rel, text):
    assert _plant(tree, rel, text, "client:" + rel)


@strict("W1B-G6 (P24.14.01 unmet criterion): bundled data carries source, retrieval date and hash but no licence field in data/metadata/*.json; the criterion asks for a licence record per bundled dataset")
def test_pin_g6_bundled_metadata_carries_a_licence_record():
    files = sorted((ROOT / "data" / "metadata").glob("*.json"))
    assert files
    for f in files:
        doc = json.loads(f.read_text())
        assert any("licen" in k.lower() for k in doc), f"{f.name} has no licence field"


# ---------------------------------------------------------------------------------------------------------------- instrument master
@strict("W1B-M1: universe_events() yields (id, 'delist', effective, known) with known < effective for an advance-announced delisting; the documented consumer PitUniverse.record refuses it (known < effective), so the adapter cannot feed the universe for the normal case")
def test_pin_m1_universe_events_rows_are_accepted_by_pit_universe_for_an_announced_delisting():
    from src.instruments import master as M
    from src.research.universe_pit import PitUniverse
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2020-06-01", "2020-05-01", terminal_policy="missing")                    # announced a month ahead
    pit = PitUniverse("t")
    for row in M.universe_events(m):
        pit.record(*row)


@strict("W1B-M2: delisting_policy() is documented as the keywords of apply_delisting but returns two extra keys (missing_return, policy_source): apply_delisting(r, **policy) raises TypeError")
def test_pin_m2_delisting_policy_can_be_splatted_into_apply_delisting():
    from src.instruments import master as M
    from src.research.datalayer import apply_delisting
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    m.record_event(a, "listing", "2020-01-01")
    m.delist(a, "2020-01-08", terminal_policy="supplied", terminal_return=-0.2, policy_source="fixture")
    r = pd.Series([0.01] * 5, index=pd.date_range("2020-01-02", periods=5))
    apply_delisting(r, **M.delisting_policy(m, a))


@strict("W1B-M3: add_instrument(instrument_id='') (and whitespace ids) are accepted: an empty id is a 'stable internal id' that no consumer (PitUniverse, manifests) can use")
def test_pin_m3_empty_explicit_instrument_id_is_refused():
    from src.instruments import master as M
    m = M.InstrumentMaster()
    for bad in ("", "  ", "has space"):
        with pytest.raises(M.InstrumentMasterError):
            m.add_instrument("equity", "A", "2020-01-01", instrument_id=bad)


@strict("W1B-M4: identifier values are normalised with str.upper(): 'ß' is stored as 'SS' and 'ı' as 'I' (silent alteration of the asserted value; 'no guessing')")
def test_pin_m4_non_ascii_ticker_is_refused_or_kept_verbatim():
    from src.instruments import master as M
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2020-01-01")
    try:
        m.add_identifier(a, "ticker", "ß", "2020-01-01")
    except M.InstrumentMasterError:
        return
    assert m.history(a, "ticker")[0]["value"] == "ß"


# ---------------------------------------------------------------------------------------------------------------- identity
@strict("W1B-I1: a pyarrow-timestamp column makes frame_hash raise AttributeError ('ArrowExtensionArray has no as_unit') instead of hashing like the equivalent numpy datetime column or raising the documented TypeError")
def test_pin_i1_arrow_backed_timestamp_column_hashes_like_numpy_or_raises_typeerror():
    import pyarrow as pa
    from src.dataplatform import identity as I
    ts = pd.to_datetime(["2020-01-01", "2020-01-02"])
    arrow = pd.DataFrame({"a": pd.array(ts, dtype=pd.ArrowDtype(pa.timestamp("ns")))})
    plain = pd.DataFrame({"a": ts.astype("datetime64[ns]")})
    try:
        h = I.frame_hash(arrow)
    except TypeError:
        return
    assert h == I.frame_hash(plain)
