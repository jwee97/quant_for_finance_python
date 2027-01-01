"""Independent verification (Wave 3v) of P28.3.08 / P28.8.01 after Wave 3h: badge honesty of the registry classes, and the literal gaps that remain. Synthetic data only; no network."""
from __future__ import annotations

import csv
import pathlib

import pytest

from src.validation import assumption_registry as reg
from src.validation import testing_frontdoor as tf


def _methods():
    return {m["method_id"]: m for m in reg.catalogue()["methods"]}


@pytest.mark.xfail(strict=True, reason="BADGE DISHONESTY (P28.8.01, Wave 3v): entries with evidence_class 'simulation' and NO simulation study: simulation_harness, mt_romano_wolf and mt_knockoff_selection (whose own empirical_observation says 'no simulation exists'). "
                                       "The class vocabulary has only theorem / simulation / empirical, so an unsimulated pass-through is filed under 'simulation'; the card for the knockoff entry shows its separate badge, the class field and the API catalogue do not.")
def test_no_entry_is_classed_simulation_without_naming_a_simulation_study():
    bad = [k for k, m in _methods().items() if m["evidence_class"] == "simulation" and not m.get("simulation_studies")]
    assert not bad, bad


def test_the_mcs_and_knockoff_badges_are_the_documented_ones_and_no_guarantee_is_claimed_for_knockoffs():
    ms = _methods()
    assert ms["model_confidence_set"]["evidence_class"] == "simulation" and "below nominal" in ms["model_confidence_set"]["badge"]
    assert ms["mt_knockoff_selection"]["badge"] == "externally supplied selection" and ms["mt_knockoff_selection"]["guarantee_claimed"] is False


def test_the_knockoff_entry_point_refuses_an_omitted_design_and_has_no_knockoff_code_in_the_repository():
    with pytest.raises(Exception):
        tf.multiple_testing("knockoff_selection", selection=[True, False, True])
    src = pathlib.Path(__file__).resolve().parents[1] / "src"
    hits = sorted(str(p.relative_to(src)) for p in src.rglob("*.py") if "knockoff" in p.read_text(encoding="utf-8").lower())
    assert hits == ["validation/assumption_registry.py", "validation/testing_frontdoor.py", "webapp/inference_api.py"], hits       # read by the verifier: labels and a pass-through, no construction


def test_FACT_24_of_34_counted_P28_rows_are_not_started_so_every_S28_method_cannot_have_an_entry_and_knockoffs_cannot_delegate():
    rows = [r for r in csv.DictReader(open(pathlib.Path(__file__).resolve().parents[1] / "tracking" / "phase_ii_requirements.csv")) if r["id"].startswith("P28.")]
    assert len(rows) == 34 and sum(r["status"] == "Not started" for r in rows) == 24
