"""Wave 4r: replacement for the retired formal-tier exposure test of P29.2.04 (D7: the multiplicity count is the candidate-vs-baseline hypotheses tested). Reuses the fixture and helpers of the Wave 4e exposure file."""
from __future__ import annotations

from tests.test_verify_phase2_wave4e_garch_exposure import BODY, live, post  # noqa: F401


def test_formal_tier_with_garch_counts_the_four_candidate_vs_baseline_hypotheses(live):  # noqa: F811
    st, r = post(live, {**BODY, "n_origins": 30, "tier": "formal"})
    assert st == 200 and {"random_walk", "ar_bic"} <= set(r["baselines"]) and sorted(r["candidates"]) == ["garch"]
    assert r["report"]["candidates_compared"] == 1
    assert r["report"]["search_size"] == len(r["candidates"]) * len(r["baselines"]) == 4             # 1 candidate x 4 baselines = 4 hypotheses tested (not the candidate count 1)
    assert r["status"]["promotion_eligible"] is False and r["report"]["negative_results"]
