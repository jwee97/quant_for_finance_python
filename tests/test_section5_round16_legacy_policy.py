"""Round-16 legacy-policy replacements (NEW file; the older tests are untouched). The strict scalar-time gate refuses a zone-less clock time in any representation by default; the legacy reading
(zone-less = UTC) is the explicit policy ``naive_clock='utc'``. Each wrapper below runs an OLDER test body UNCHANGED under that explicit policy (stores, PipelineRun and the prospective ledger), so every
assertion those tests made still holds under the documented legacy policy. The older tests themselves stay red under the strict default until their retirement is authorised (listed in KNOWN_LIMITATIONS.md)."""
from __future__ import annotations

import importlib
import inspect

import pytest

from src.ml import prospective as pr
from src.research import datalayer as dl
from src.research import pipeline as pl
from src.research import units as un
from src.dataplatform import revisions as rv


@pytest.fixture
def legacy_naive_clock(monkeypatch):
    for cls in (dl.BitemporalStore, dl.DatasetVersions, pl.PipelineRun):
        orig = cls.__init__

        def init(self, *a, __o=orig, **k):
            k.setdefault("naive_clock", "utc")
            __o(self, *a, **k)
        monkeypatch.setattr(cls, "__init__", init)
    for cls, meth in ((un.FxRateBook, "add"), (rv.RevisionStore, "append"), (rv.RevisionStore, "append_many")):          # round 17: these writes are gated too; the legacy policy is explicit
        orig_m = getattr(cls, meth)
        monkeypatch.setattr(cls, meth, lambda self, *a, __o=orig_m, **k: __o(self, *a, **{"naive_clock": "utc", **k}))
    orig_commit = pr.commit
    monkeypatch.setattr(pr, "commit", lambda *a, **k: orig_commit(*a, **{"naive_clock": "utc", **k}))


def _wrap(module: str, name: str):
    old = getattr(importlib.import_module(f"tests.{module}"), name)
    names = list(inspect.signature(old).parameters)
    ns = {"old": old}
    exec(f"def t(legacy_naive_clock, {', '.join(names)}):\n    old({', '.join(names)})\n", ns)
    t = ns["t"]
    for m in getattr(old, "pytestmark", []):
        if m.name != "skip":
            t = pytest.MarkDecorator(m)(t)
    return t


CASES = [
    ("test_section5_round2_fixes", "test_the_accepted_time_forms_still_work"),
    ("test_section5_round2_fixes", "test_property_pipeline_never_laxer_than_the_ledger_for_any_declared_label_start"),
    ("test_verify_section5_datalayer_pipeline", "test_bitemporal_as_of_matches_brute_force_over_random_revisions"),
    ("test_verify_section5_round2_api", "test_garbage_fuzz_every_route_stays_inside_the_400_contract"),
    ("test_verify_section5_round2_contracts", "test_lag_weekdays_weekends_and_month_edges_follow_the_ledger_cap_decision_plus_one_business_day"),
    ("test_verify_section5_round2_contracts", "test_pipeline_is_never_laxer_than_the_ledger_cap"),
    ("test_verify_section5_round2_contracts", "test_pipeline_accepts_exactly_what_the_ledger_classifies_prospective_property"),
    ("test_verify_section5_round2_contracts", "test_pipeline_is_never_stricter_than_the_ledger_for_next_day_midnight_boundary_sanity"),
    ("test_verify_section5_round2_universe", "test_all_revisions_equals_a_python_model_and_as_of_is_unchanged"),
    ("test_verify_section5_round3_api", "test_every_seed_is_a_valid_request"),
    ("test_verify_section5_round3_time", "test_pipeline_and_ledger_classify_give_identical_verdicts_on_random_decisions_and_record_times"),
    ("test_verify_section5_round3_time", "test_pipeline_and_ledger_agree_at_the_boundary_for_every_weekday_and_time_of_day"),
    ("test_verify_section5_round3_time", "test_through_a_real_registry_commit_the_class_matches_the_pipeline_verdict"),
    ("test_verify_section5_round3_time", "test_deadline_with_a_dst_zone_is_taken_in_utc_by_the_pipeline_documented"),
    ("test_verify_section5_round4_time", "test_prospective_tz_aware_agrees_with_pipeline_run_problems"),
    ("test_verify_section5_round6_rows", "test_bitemporal_sub_millisecond_knowledge_order_is_respected"),
    ("test_verify_phase2_section5r15_time", "test_pin_a_prospective_run_cannot_record_an_outcome_before_it_was_realised"),
    ("test_verify_phase2_section5r15_universe", "test_timezone_aware_effective_dates_are_converted_to_utc")
]
for _m, _n in CASES:
    globals()[f"test_legacy_{_m}__{_n}"] = _wrap(_m, _n)
