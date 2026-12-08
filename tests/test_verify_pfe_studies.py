"""Independent verification of the studies behind docs/portfolio_engine.md: determinism of the seeded studies, independent recomputation of study numbers, and a claim-by-claim check of the prose of
section 3 against the committed JSON (negative results kept; overstatements pinned)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_portfolio_studies_v", ROOT / "scripts" / "run_portfolio_studies.py")
studies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(studies)
DOC = (ROOT / "docs" / "portfolio_engine.md").read_text()
DATA = json.loads((ROOT / "reports" / "portfolio_studies.json").read_text())
S = DATA["studies"]


def test_seeded_studies_are_deterministic_bit_for_bit():
    a = json.dumps(studies.study_multiperiod(3), sort_keys=True, default=str)
    b = json.dumps(studies.study_multiperiod(3), sort_keys=True, default=str)
    assert a == b
    assert json.dumps(studies.study_alpha(2), sort_keys=True, default=str) == json.dumps(studies.study_alpha(2), sort_keys=True, default=str)


def test_the_quick_historical_walk_forward_reads_only_train_and_validation_rows():
    d = studies.study_walk_forward(6)
    assert d["data"]["last"] < d["data"]["protected_segments_start"]
    import pandas as pd
    assert pd.Timestamp(d["data"]["last"]) < pd.Timestamp(d["data"]["protected_segments_start"])
    for r in d["results"].values():
        assert not any(c["outperforms"] for c in r["comparisons"].values())


def test_the_committed_json_is_one_run_or_says_otherwise():
    """The brief for this verification asked whether the committed JSON mixes runs: it does if `rerun_only` is non-empty. The document discloses it (the sentence 'last invocation re-ran only'), which is honest
    but means the file is not the output of ONE invocation of the documented command."""
    if DATA["rerun_only"]:
        assert "last invocation re-ran only" in DOC


@pytest.mark.xfail(strict=True, reason="DEFECT (documentation): section 3 says of the historical walk-forward that 'the intervals include zero'; three of the eight 95% bootstrap intervals of the Sharpe difference "
                   "(risk_parity, mean_variance_bayes_stein, cvar) exclude zero before the Holm adjustment, and the percentile interval of min_variance includes zero while its unadjusted bootstrap p is 0.047.")
def test_every_bootstrap_interval_of_the_historical_walk_forward_includes_zero_as_the_document_says():
    assert "the intervals include zero" in DOC
    for r in S["walk_forward_historical"]["results"].values():
        for c in r["comparisons"].values():
            lo, hi = c["sharpe_diff_ci"]
            assert lo <= 0 <= hi


def test_the_adjusted_p_values_are_all_far_from_significance_as_the_document_says():
    for r in S["walk_forward_historical"]["results"].values():
        assert min(c["p_bootstrap_holm"] for c in r["comparisons"].values()) > 0.2


@pytest.mark.xfail(strict=True, reason="DEFECT (documentation, minor): section 3 says optimisers using an estimated mean 'beat 1/N' in worlds with different true means; at the shortest window (126 days) the paired "
                   "loss difference of mean_variance_sample_mu and mean_variance_bayes_stein has a 95% interval that includes zero (and the share of worlds better than 1/N has a Wilson interval including 0.5).")
def test_estimated_mean_optimisers_beat_one_over_n_with_a_clear_margin_at_every_window():
    for k, rows in S["estimation_loss"]["by_window"].items():
        if k.startswith("means_differ"):
            for m in ("mean_variance_sample_mu", "mean_variance_bayes_stein"):
                assert rows[m]["paired_loss_minus_equal_weight"]["hi"] < 0, (k, m)


def test_the_negative_control_numbers_recomputed_from_the_json_means_and_intervals_are_consistent():
    for k, rows in S["estimation_loss"]["by_window"].items():
        for m, v in rows.items():
            p = v["paired_loss_minus_equal_weight"]
            assert p["lo"] <= p["mean"] <= p["hi"]
            assert 0 <= v["share_better_than_equal_weight"] <= 1
    reg = S["regime"]
    for world in ("positive_control_regimes_exist", "negative_control_no_regimes"):
        for mode in ("mixture", "blend", "current"):
            v = reg[world][mode]
            assert v["vol_ratio"]["lo"] <= v["vol_ratio"]["mean"] <= v["vol_ratio"]["hi"]
    # the document's own sentence: no benefit claimed. The positive control's upper bounds are all above 1 or the claim would have to change
    assert all(reg["positive_control_regimes_exist"][m]["vol_ratio"]["hi"] >= 1.0 for m in ("mixture", "blend", "current"))
    assert "No claim of benefit is made" in DOC
