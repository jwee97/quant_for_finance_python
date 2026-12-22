"""The committed simulation report, the generated block of docs/sequential_evidence.md and the hand-quoted numbers in the docs must agree (the docs cannot drift from reports/sequential_simulations.json)."""

from __future__ import annotations

import json
from pathlib import Path

from src.validation import sequential_sim as ss

ROOT = Path(__file__).resolve().parents[1]
REP = json.loads((ROOT / "reports" / "sequential_simulations.json").read_text())
DOC = (ROOT / "docs" / "sequential_evidence.md").read_text()


def test_generated_block_equals_the_rendering_of_the_report():
    a, b = DOC.index("<!-- SIM-GENERATED-START -->") + len("<!-- SIM-GENERATED-START -->"), DOC.index("<!-- SIM-GENERATED-END -->")
    assert DOC[a:b].strip("\n") == ss.render_docs_section(REP)


def test_hand_quoted_numbers_match_the_report():
    pk = REP["peeking_type1"]
    for key in ("t_test_with_peeking", "fixed_sample_t_test_read_once"):
        assert f"{100 * pk[key]['rate']:.1f}%" in DOC
    assert f"{100 * REP['assumption_violations']['ar1_positive']['rate']:.1f}%" in DOC
    assert f"{100 * REP['assumption_violations']['negative_skew_clipped']['rate']:.0f}%" in DOC


def test_report_has_the_required_studies_with_intervals_and_the_honest_saffron_failure():
    for k in ("confidence_sequence_coverage", "sharpe_coverage", "forecast_comparison", "online_fdr_dependence", "online_e_bh_stopping"):
        assert k in REP
    d = REP["online_fdr_dependence"]
    assert all("fdr_ci95" in v for sc in ("rho_0.9", "copied_nulls") for v in d[sc]["procedures"].values())
    assert d["rho_0.9"]["procedures"]["saffron"]["fdr_ci95"][0] > d["alpha"]                       # SAFFRON's failure under strong dependence is reported, and distinguishable from noise
    assert d["copied_nulls"]["procedures"]["saffron"]["fdr_ci95"][0] > d["alpha"]
    for k in ("e_lond", "online_e_bh"):
        for sc in ("rho_0.9", "copied_nulls"):
            assert d[sc]["procedures"][k]["fdr_ci95"][1] <= d["alpha"]
    assert d["copied_nulls"]["dependence_screen_flagged"]["rate"] == 1.0
    o = REP["online_e_bh_stopping"]
    for kind in ("independent", "equicorrelated_0.5", "comonotone"):
        assert all(v["fdr_ci95"][1] <= o["alpha"] for v in o[kind].values())
    assert o["tightness_worst_case"]["ci95"][0] <= o["alpha"] <= o["tightness_worst_case"]["ci95"][1]
    for k, v in REP["confidence_sequence_coverage"].items():
        if isinstance(v, dict):
            assert v["ever_missed"]["ci95"][0] <= REP["confidence_sequence_coverage"]["alpha"]
    assert REP["sharpe_coverage"]["ever_missed"]["ci95"][0] <= REP["sharpe_coverage"]["alpha"]
    fc = REP["forecast_comparison"]["equal_forecasters"]
    assert fc["e_process_a_better"]["ci95"][1] + fc["e_process_b_better"]["ci95"][1] <= REP["forecast_comparison"]["alpha"]
    assert fc["t_test_peeking_any_rejection"]["ci95"][0] > REP["forecast_comparison"]["alpha"]
    assert REP["elapsed_seconds"] < 300
