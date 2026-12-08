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


def test_the_document_no_longer_says_every_interval_includes_zero_and_names_those_that_do_not():
    """The verifier found the sentence 'the intervals include zero' false (three of the eight unadjusted 95% intervals exclude zero). The document now says what is measured: the generated lines name the
    methods whose unadjusted interval excludes zero, and the conclusion rests on the Holm-adjusted p-values (pinned by the next test)."""
    assert "the intervals include zero" not in DOC
    for r in S["walk_forward_historical"]["results"].values():
        excluding = [k for k, c in r["comparisons"].items() if c["sharpe_diff_ci"][0] > 0 or c["sharpe_diff_ci"][1] < 0]
        assert excluding, "the verifier's finding: at least one unadjusted interval excludes zero"
        assert "Unadjusted 95% bootstrap intervals of the Sharpe difference that exclude zero: " + ", ".join(excluding) in DOC
    assert "Smallest Holm-adjusted bootstrap p over the family" in DOC and "include it with an unadjusted p near 0.05" in DOC
    mv = S["walk_forward_historical"]["results"]["zero"]["comparisons"]["min_variance"]
    assert mv["sharpe_diff_ci"][0] <= 0 <= mv["sharpe_diff_ci"][1] and 0.04 < mv["p_bootstrap"] < 0.06


def test_the_adjusted_p_values_are_all_far_from_significance_as_the_document_says():
    for r in S["walk_forward_historical"]["results"].values():
        assert min(c["p_bootstrap_holm"] for c in r["comparisons"].values()) > 0.2


def test_the_estimated_mean_claim_is_restricted_to_the_windows_where_the_study_shows_it():
    """The verifier found 'optimisers using an estimated mean beat 1/N' unsupported at the 126-day window (paired intervals include zero). The document now says the advantage is established only where the
    interval excludes zero, lists those optimisers per window in the generated block, and says explicitly that the sample-mean and Bayes-Stein optimisers are not clearly better at 126 days."""
    rows = {k: v for k, v in S["estimation_loss"]["by_window"].items() if k.startswith("means_differ")}
    short = rows["means_differ (daily sd of the true means 3e-4) | window 126"]
    for m in ("mean_variance_sample_mu", "mean_variance_bayes_stein"):
        assert short[m]["paired_loss_minus_equal_weight"]["hi"] >= 0
    assert "at the shortest window (126 days) the sample-mean and Bayes-Stein optimisers are **not** clearly better" in " ".join(DOC.split()).replace("At the shortest", "at the shortest")
    for k, rws in rows.items():
        better = [m for m, v in rws.items() if m != "equal_weight" and v["paired_loss_minus_equal_weight"]["hi"] < 0]
        assert f"clearly better than 1/N): {', '.join(better)}." in DOC
    for k, rws in rows.items():                                                              # where the document says the advantage is established (longer windows) it is
        if not k.endswith("126"):
            for m in ("mean_variance_sample_mu", "mean_variance_bayes_stein"):
                assert rws[m]["paired_loss_minus_equal_weight"]["hi"] < 0, (k, m)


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
