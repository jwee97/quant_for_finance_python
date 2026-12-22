"""Independent verification of scripts/run_research_architecture_studies.py and the numbers quoted in docs/research_architecture.md: reproducibility, checked-in report equals a fresh run, docs equal the script output, simulated-only labelling, effect direction over several seeds."""
from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("studies5", ROOT / "scripts" / "run_research_architecture_studies.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
DOC = (ROOT / "docs" / "research_architecture.md").read_text()


@pytest.fixture(scope="module")
def run2026():
    return S.run(2026)


def test_two_runs_with_one_seed_are_identical_and_match_the_checked_in_report(run2026):
    again = S.run(2026)
    assert json.dumps(run2026, sort_keys=True, default=float) == json.dumps(again, sort_keys=True, default=float)
    stored = json.loads((ROOT / "reports" / "research_architecture_studies.json").read_text())
    assert json.dumps(stored, sort_keys=True) == json.dumps(json.loads(json.dumps(run2026, default=float)), sort_keys=True)


def test_a_different_seed_changes_the_numbers():
    a, b = S.survivorship_study(1), S.survivorship_study(2)
    assert a["survivorship_overstatement"] != b["survivorship_overstatement"]


def test_docs_numbers_equal_script_output(run2026):
    sv, fx, ct = run2026["survivorship"], run2026["fx"], run2026["controls"]
    assert f"**{sv['survivors_only_annual_return'] * 100:.2f}%/yr**" in DOC and f"**{sv['universe_with_history_annual_return'] * 100:.2f}%/yr**" in DOC
    assert f"**{sv['survivorship_overstatement'] * 100:.2f} points**" in DOC.replace("\n", " ")
    assert "2.9e-16" in DOC and "1.7e-16" in DOC
    assert round(fx["worst_relative_roundtrip_error"] / 1e-16, 1) == 2.9 and round(fx["worst_relative_reconciliation_difference"] / 1e-16, 1) == 1.7
    assert f"**{ct['n']}**" in DOC and f"**{ct['planted']} planted defects, all {ct['planted_caught']} caught; {ct['clean']} clean controls, all {ct['clean_passed']} passed**" in DOC
    assert ct["planted_caught"] == ct["planted"] and ct["clean_passed"] == ct["clean"]


def test_everything_is_labelled_simulated_and_docs_do_not_claim_real_data(run2026):
    assert run2026["label"] == "all simulated" and "simulated" in run2026["survivorship"]["label"] and "simulated" in run2026["fx"]["label"]
    assert "not measured on real data" in DOC and "Not available" in DOC
    for bad in ("proves", "validated on real", "alpha is"):
        assert bad not in DOC.lower()


def test_us_trading_day_counts_quoted_in_docs_match_independent_nyse_counts():
    from src.instruments.calendars import get_calendar
    quoted = re.search(r"2019-2024 \(([\d, ]+)\)", DOC)
    assert quoted
    counts = [int(x) for x in quoted.group(1).split(",")]
    got = [len(get_calendar("US").business_days(f"{y}-01-01", f"{y}-12-31")) for y in range(2019, 2025)]
    assert counts == got == [252, 253, 252, 251, 250, 252]            # NYSE published trading-day counts


def test_survivorship_bias_direction_and_size_over_seeds():
    import numpy as np
    xs = [S.survivorship_study(s, n_names=120, n_years=6)["survivorship_overstatement"] for s in range(5)]
    assert all(x > 0 for x in xs) and 0.005 < float(np.mean(xs)) < 0.06
