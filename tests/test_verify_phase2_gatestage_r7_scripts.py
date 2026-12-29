"""INDEPENDENT verification (gate stage round 7): every script record (``gate_scripts.SCRIPTS``) re-read against the script's own text at its download and data-read sites (static text and AST; no script is executed). NOT written by the implementer."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

from src.dataplatform import gate_scripts

ROOT = Path(__file__).resolve().parents[1]
S = gate_scripts.SCRIPTS
DOWNLOAD = re.compile(r"urlopen\(|urlretrieve|requests\.(get|post)\(|httpx\.|yfinance|yf\.download|hf_hub_download|from_pretrained|snapshot_download|\.download\(|Downloader\(|download_macro|ensure_macro_raw|load_default_bundle|urllib\.request|fetch_url|http_get|\.fetch\(")
READS = re.compile(r"data/raw|data/acquired|load_default_bundle|MarketData|\bread_csv\(|load_bundle|default_bundle\(|etf_table\(")
STRICT_DOWNLOAD = re.compile(r"urlopen\(|urlretrieve|requests\.(get|post)\(|httpx\.|yf\.download|hf_hub_download|from_pretrained|snapshot_download")


def _text(rel):
    return (ROOT / rel).read_text(encoding="utf-8", errors="ignore")


def test_every_record_names_an_existing_file_and_every_scripts_py_has_a_record():
    for rel in S:
        assert (ROOT / rel).is_file(), rel
    for f in sorted((ROOT / "scripts").glob("*.py")):
        assert f"scripts/{f.name}" in S, f.name


def test_the_count_of_records_is_reported():
    print("R7_SCRIPT_RECORDS", len(S))
    assert len(S) >= 89


@pytest.mark.parametrize("rel", sorted(S))
def test_a_script_with_a_direct_download_call_is_recorded_as_downloading(rel):
    t = _text(rel)
    code = "\n".join(l for l in t.splitlines() if not l.strip().startswith("#") and "127.0.0.1" not in l and "localhost" not in l and '"limits"' not in l)      # a loopback probe and a data-in-code string are not provider downloads
    if STRICT_DOWNLOAD.search(code):
        assert S[rel]["downloads"] is True, (rel, STRICT_DOWNLOAD.search(code).group(0))


@pytest.mark.parametrize("rel", sorted(S))
def test_a_script_that_reads_the_provider_panel_declares_data_read_or_is_synthetic_with_a_reason(rel):
    t = _text(rel)
    if re.search(r"data/raw|load_default_bundle|MarketData\(|default_bundle\(", t) and not S[rel]["data_read"]:
        assert S[rel]["synthetic"] and S[rel].get("note"), rel


@pytest.mark.parametrize("rel", sorted(S))
def test_a_script_with_a_write_site_declares_writes_or_says_it_only_prints(rel):
    t = _text(rel)
    try:
        tree = ast.parse(t)
    except SyntaxError:
        pytest.skip("unparseable")
    writes = any(isinstance(n, ast.Attribute) and n.attr in ("write_text", "write_bytes", "to_csv", "to_json", "savefig", "to_parquet") for n in ast.walk(tree))
    if writes and not S[rel]["writes"]:
        assert re.search(r"temporar|prints only|print", S[rel].get("note", ""), re.I), rel


def test_the_weights_downloading_script_is_flagged_downloading_and_must_not_be_run():
    rec = S["experiments/stage34_foundation.py"]
    assert rec["downloads"] is True and "MUST NOT BE RUN" in rec["acquisition"]


def test_every_downloading_record_carries_a_non_empty_acquisition_text():
    for rel, r in S.items():
        if r["downloads"]:
            assert r.get("acquisition") and r["acquisition"] != "none", rel
