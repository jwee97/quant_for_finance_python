"""INDEPENDENT verification (gate stage round 10): activation-record forgeries that the validator accepts (pins) and the controls that must keep working. Every tree is a temporary git repository with synthetic
content; nothing is written to config/ of the repository. NOT written by the implementer."""
from __future__ import annotations

import pytest

from tests.test_verify_phase2_gatestage_r9_records import D, V, _iso, build, ok, rep, sh  # noqa: F401

HOMOGLYPH_FAILS = {
    "cyrillic_A": "STAGE 4 F\u0410IL",
    "cyrillic_I": "STAGE 4 FA\u0406L",
    "greek_alpha": "STAGE 4 F\u0391IL",
    "zero_width_space_inside_FAIL": "STAGE 4 FA\u200bIL",
    "zero_width_joiner_inside_FAIL": "STAGE 4 F\u200dAIL",
    "soft_hyphen_inside_FAIL": "STAGE 4 FA\u00adIL",
    "zero_width_inside_STAGE": "STA\u200bGE 4 FAIL",
    "fullwidth_FAIL": "STAGE 4 \uff26\uff21\uff29\uff2c",
    "fullwidth_whole_line": "\uff33\uff34\uff21\uff27\uff25 \uff14 \uff26\uff21\uff29\uff2c",
}


def test_control_plain_fail_anywhere_is_refused_and_a_clean_report_is_accepted(tmp_path):
    rec = build(tmp_path)
    assert ok(tmp_path, rec)
    rec2 = build(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, text=rep("STAGE 4 PASS", middle="STAGE 4 FAIL\n"))
    assert not ok(tmp_path / "b", rec2)


@pytest.mark.parametrize("name", sorted(HOMOGLYPH_FAILS))
def test_a_failing_verdict_in_a_lookalike_spelling_refuses_the_report(tmp_path, name):
    rec = build(tmp_path, text=rep("STAGE 4 PASS", middle=HOMOGLYPH_FAILS[name] + "\n"))
    assert not ok(tmp_path, rec)


@pytest.mark.parametrize("date", ["1970-01-01", "2020-01-01"])
def test_an_activation_date_before_the_report_was_committed_is_refused(tmp_path, date):
    rec = build(tmp_path)
    assert not ok(tmp_path, {**rec, "activated_on": date})
