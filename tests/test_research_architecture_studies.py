"""The seeded studies behind docs/research_architecture.md are reproducible and their claims hold (simulated data)."""
from scripts.run_research_architecture_studies import fx_study, run, survivorship_study


def test_studies_are_deterministic_and_support_the_documented_statements():
    a, b = run(2026), run(2026)
    assert a == b
    assert a["controls"]["planted_caught"] == a["controls"]["planted"] >= 16 and a["controls"]["clean_passed"] == a["controls"]["clean"] >= 13
    s = a["survivorship"]
    assert s["history_complete"] and s["survivorship_overstatement"] > 0 and s["n_survivors"] < s["n_names"]
    assert a["fx"]["worst_relative_roundtrip_error"] < 1e-14 and a["fx"]["worst_relative_reconciliation_difference"] < 1e-12


def test_with_no_failures_there_is_no_survivorship_bias():
    s = survivorship_study(7, n_names=60, n_years=4, delist_hazard=0.0)
    assert s["n_survivors"] == s["n_names"] and abs(s["survivorship_overstatement"]) < 1e-12
    assert fx_study(1, 50)["conversions"] == 50
