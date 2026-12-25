"""INDEPENDENT verification (round 4) of the 25 per-script records (src/dataplatform/gate_scripts.py): each script was read at its read, download and write sites and the record compared. Not written by the implementer;
the records are the implementer's and are not edited here. Strict xfail pins fail under --runxfail for the stated reason."""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from src.dataplatform import gate_scripts as GS

ROOT = Path(__file__).resolve().parents[1]
FRED = "fred/macro_series_csv"


def test_control_there_are_25_records_and_every_listed_file_exists_and_none_is_marked_independently_verified():
    assert len(GS.SCRIPTS) == 25 and all((ROOT / f).is_file() for f in GS.SCRIPTS)
    assert GS.summary()["independently_verified"] == 0


def test_control_the_write_sites_named_by_the_records_exist_in_the_files():
    pat = re.compile(r"write_text|write_bytes|to_csv|save_table|savefig|save_figure|np\.save|pickle|json\.dump|open\([^)]*[\"'][wa]|rmtree|copytree|write_figure|\.write\(")
    quiet = [f for f, r in GS.SCRIPTS.items() if r["writes"] and not pat.search((ROOT / f).read_text())]
    assert quiet == []


@pytest.mark.xfail(strict=True, reason="V4-R1: experiments/timing_world.py is recorded synthetic=True with data_read=() ('no provider data'), but etf_table() calls load_default_bundle on the platform's 15 real ETFs and the FRED macro series (docstring: 'real prices and point-in-time macro series'); the record understates what it reads")
def test_timing_world_record_names_the_provider_data_it_reads():
    r = GS.SCRIPTS["experiments/timing_world.py"]
    assert r["data_read"] and not (r["synthetic"] and not r["data_read"])


@pytest.mark.xfail(strict=True, reason="V4-R2: library_survey, stage30_library and timing_world call load_default_bundle(config) with macro enabled (the default), which reads the FRED series and calls ensure_macro_raw / the framework FRED downloader (a missing series is downloaded); their records list only the ETF dataset and downloads=False")
def test_scripts_that_load_the_default_bundle_with_macro_record_the_fred_read_and_the_download_capability():
    bad = []
    for f, r in GS.SCRIPTS.items():
        t = (ROOT / f).read_text()
        m = re.search(r"load_default_bundle\(([^)]*)\)", t)
        if m and "with_macro=False" not in m.group(1) and not (FRED in r["data_read"] and r["downloads"]):
            bad.append(f)
    assert bad == [], bad


@pytest.mark.xfail(strict=True, reason="V4-R3: experiments/run_all.py orchestrates stages 15, 16, 23, 28 and 32 (FRED macro, CFTC/altdata, Deribit crypto, Federal Reserve texts) but its record lists only the ETF dataset and 'stage 1 --download only'; stage 15 (--download/--force) writes into the TRACKED data/raw/macro (V4-Q5), contradicting the stated acquisition rule")
def test_run_all_record_covers_the_datasets_of_the_stages_it_runs():
    r = GS.SCRIPTS["experiments/run_all.py"]
    assert FRED in r["data_read"] and any(k in r["data_read"] for k in ("cftc/commitments_of_traders", "deribit/perpetual_daily_funding")) and "stage15" in r["acquisition"]


def test_control_downloads_false_records_for_the_other_scripts_hold_up_on_the_network_and_downloader_markers():
    marks = re.compile(r"requests\.(get|post)|urlopen|yfinance|yf\.download|Downloader\(|ensure_(macro|alt|crypto)_raw|ensure_fomc_corpus|from_pretrained|hf_hub")
    wrong = [f for f, r in GS.SCRIPTS.items() if not r["downloads"] and marks.search((ROOT / f).read_text())]
    assert wrong == []


def test_control_synthetic_only_records_have_no_data_raw_or_loader_markers_except_the_named_exceptions():
    marks = re.compile(r"data/raw|load_raw_panel|market_data\(|MarketData|path\(.raw.\)")
    wrong = [f for f, r in GS.SCRIPTS.items() if r["synthetic"] and not r["data_read"] and marks.search((ROOT / f).read_text())]
    assert wrong == []
