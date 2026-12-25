"""Round-17 legacy-policy replacement (NEW file): one more OLD test whose premise the strict scalar-time gate legitimately changed (its fixture feeds the zone-less clock '2030-01-01 12:00' to the pipeline route, which now
refuses it); the unchanged body runs under the explicit legacy policy ``naive_clock='utc'`` exactly as in tests/test_section5_round16_legacy_policy.py."""
from __future__ import annotations

from tests.test_section5_round16_legacy_policy import _wrap, legacy_naive_clock  # noqa: F401  (the fixture must be visible to this module)

CASES = [("test_datalayer_api", "test_pipeline_route_validates_and_names_problems")] + [("test_research_pipeline", n) for n in ['test_complete_batch_chain_validates_and_digest_is_content_defined', 'test_child_may_not_describe_an_earlier_instant_than_its_parent', 'test_outcomes_must_follow_the_decision_and_retraining_must_follow_monitoring', 'test_prospective_run_must_be_recorded_before_its_first_outcome', 'test_ledger_commitment_becomes_a_prospective_run']]
for _m, _n in CASES:
    globals()[f"test_legacy_{_m}__{_n}"] = _wrap(_m, _n)
