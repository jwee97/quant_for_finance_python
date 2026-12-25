"""Round-17 legacy-policy replacement (NEW file): one more OLD test whose premise the strict scalar-time gate legitimately changed (its fixture feeds the zone-less clock '2030-01-01 12:00' to the pipeline route, which now
refuses it); the unchanged body runs under the explicit legacy policy ``naive_clock='utc'`` exactly as in tests/test_section5_round16_legacy_policy.py."""
from __future__ import annotations

from tests.test_section5_round16_legacy_policy import _wrap, legacy_naive_clock  # noqa: F401  (the fixture must be visible to this module)

CASES = [("test_datalayer_api", "test_pipeline_route_validates_and_names_problems")]
for _m, _n in CASES:
    globals()[f"test_legacy_{_m}__{_n}"] = _wrap(_m, _n)
