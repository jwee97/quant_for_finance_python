"""RETIRED-premise replacements (S14.0.27 round 8 fixer), alpha ledger. Six tests committed signals with ``model_created`` before the decision and NO fit cutoff, which ``alphalab.lifecycle.commit_signal`` defaults to the
decision date. The ledger's prospective-order rule (Section 5 round 18, commit 8eac5c1: a model cannot be fitted on data that arrived after it was created) therefore classifies every such commitment as a REPLAY.
ROOT CAUSE (shared with the two ML governance tests, tests/test_s14027_governance_prospective_order.py): that ordering rule, not the zone-less clock refusal of round 19 (commit 97cac13), which these naive-timestamp
callers never reach. Each original body is run here UNCHANGED under a wrapper that supplies the missing, explicit fit cutoff (equal to the stated model creation: the signal is a rule fixed at creation time and nothing is
fitted afterwards). Every assertion of the originals stays; the ordering rule is not relaxed (its own tests: tests/test_s14027_governance_prospective_order.py and the round-18 files)."""
import pandas as pd
import pytest

from src.alphalab import lifecycle as lc
from src.ml import prospective as pr


@pytest.fixture
def explicit_fit_cutoff(monkeypatch):
    real = lc.commit_signal

    def commit_signal(*a, fit_cutoff=None, model_created=None, **k):
        return real(*a, fit_cutoff=model_created if fit_cutoff is None and model_created is not None else fit_cutoff, model_created=model_created, **k)

    monkeypatch.setattr(lc, "commit_signal", commit_signal)


def test_a_commitment_cannot_become_prospective_by_declaring_a_later_label_start_with_a_valid_model_timeline():
    created = pd.Timestamp("2026-12-01 10:00")
    dec = pd.Timestamp("2024-03-01")
    fit, made = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-01")                                           # fit cutoff = model creation, both before the decision
    for claimed in (dec + pd.offsets.BDay(1), dec + pd.offsets.BDay(2), pd.Timestamp("2035-01-01")):
        cls, why = pr.classify(created, dec, claimed, dec, fit, made)
        assert cls == "replay", (claimed, why)
    soon = pd.Timestamp("2024-03-01 20:00")
    assert pr.classify(soon, dec, dec + pd.offsets.BDay(1), dec, fit, made)[0] == "prospective"
    assert pr.classify(soon, dec, pd.Timestamp("2035-01-01"), dec, fit, made)[0] == "prospective"


def test_the_ordering_rule_itself_still_makes_a_fit_after_model_creation_a_replay():
    dec = pd.Timestamp("2024-03-01")
    assert pr.classify(pd.Timestamp("2024-03-01 20:00"), dec, dec + pd.offsets.BDay(1), dec, dec, pd.Timestamp("2024-01-01"))[0] == "replay"


def test_legitimate_prospective_commitments_still_count_sixty_on_time_and_forty_replays(tmp_path, explicit_fit_cutoff):
    from tests import test_verify_alpha_round2 as m
    m.test_legitimate_prospective_commitments_still_count_sixty_on_time_and_forty_replays(tmp_path)


def test_ledger_evidence_thins_by_the_largest_of_the_stored_and_the_passed_horizon_and_says_so(tmp_path, explicit_fit_cutoff):
    from tests import test_verify_alpha_round2 as m
    m.test_ledger_evidence_thins_by_the_largest_of_the_stored_and_the_passed_horizon_and_says_so(tmp_path)


def test_the_cap_is_one_business_day_after_the_decision_and_closes_the_two_round_2_cases(tmp_path, explicit_fit_cutoff):
    from tests import test_verify_alpha_round3 as m
    m.test_the_cap_is_one_business_day_after_the_decision_and_closes_the_two_round_2_cases(tmp_path)


def test_random_search_for_a_replay_that_counts_every_commitment_whose_outcome_was_observable_is_a_replay(tmp_path, explicit_fit_cutoff):
    from tests import test_verify_alpha_round3 as m
    m.test_random_search_for_a_replay_that_counts_every_commitment_whose_outcome_was_observable_is_a_replay(tmp_path)


def test_the_sixty_on_time_commitments_still_count_and_one_business_day_commitments_count_but_not_after_the_first_return_day_starts(tmp_path, explicit_fit_cutoff):
    from tests import test_verify_alpha_round3 as m
    m.test_the_sixty_on_time_commitments_still_count_and_one_business_day_commitments_count_but_not_after_the_first_return_day_starts(tmp_path)


# ---- round 9: five more tests of the same class, run under the REAL production call shape (rule_based=True through lc.commit_signal; the fixture only supplies that argument the old bodies omit)
@pytest.fixture
def rule_based_commits(monkeypatch):
    real = lc.commit_signal
    monkeypatch.setattr(lc, "commit_signal", lambda *a, **k: real(*a, **{"rule_based": True, **k}))


from tests.test_alpha_ml_lifecycle import reg, world  # noqa: E402,F401


def test_commit_before_the_outcome_is_prospective_and_after_is_a_replay(reg, world, rule_based_commits):
    from tests import test_alpha_ml_lifecycle as m
    m.test_commit_before_the_outcome_is_prospective_and_after_is_a_replay(reg, world)


def test_prospective_evidence_counts_only_prospective_and_finds_planted_skill(reg, world, rule_based_commits):
    from tests import test_alpha_ml_lifecycle as m
    m.test_prospective_evidence_counts_only_prospective_and_finds_planted_skill(reg, world)


def test_ledger_only_counts_commitments_made_before_the_outcome_and_a_replay_never_counts_however_it_is_labelled(tmp_path, rule_based_commits):
    from tests import test_verify_alpha_evidence as m
    m.test_ledger_only_counts_commitments_made_before_the_outcome_and_a_replay_never_counts_however_it_is_labelled(tmp_path)


def test_evidence_thins_by_the_horizon_of_the_commitments_not_by_whatever_horizon_the_reader_passes(tmp_path, rule_based_commits):
    from tests import test_verify_alpha_evidence as m
    m.test_evidence_thins_by_the_horizon_of_the_commitments_not_by_whatever_horizon_the_reader_passes(tmp_path)
