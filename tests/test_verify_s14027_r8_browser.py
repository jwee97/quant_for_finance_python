"""INDEPENDENT re-verification (round 8) of S14.0.27 vs amended A-001, browser layer (real Chromium, one page and one test at a time, synthetic experiments logged with the registry's own writer): the Research comparison page
and its downloads for a SAVED EXPLORATORY (acknowledged, unvalidated) study, payload versus display, with a clean study as the mutation control. Controls pass today; pins are strict xfail: each fails under --runxfail for the
stated reason and must flip by decorator removal only. No mllab/ in the repository; nothing is trained; no network."""
from __future__ import annotations

import json

import pytest

from tests.test_verify_s14027_r5_browser import _MLLAB_BEFORE, REPO, _page, _wait_until, browser, live  # noqa: F401
from tests.test_verify_s14027_r7_browser import _api


def _open_compare(pg, session_id, artifact_id):
    pg.evaluate("async (s) => { await window.QL.research.open(s); }", session_id)
    pg.click("#tab-rcompare")
    pg.wait_for_selector("[data-role=compare-picker] tr[data-id]", timeout=60_000)
    pg.locator(f"[data-role=compare-picker] tr[data-id='{artifact_id}'] input[type=checkbox]").check()
    pg.get_by_role("button", name="Compare").click()
    pg.wait_for_selector("#rcompare-results table", timeout=60_000)


def _save(pg, name, experiment, ack):
    body = {"new_session": name, "experiment": experiment}
    if ack:
        body["acknowledge_unvalidated"] = True
    out = _api(pg, "/api/research/artifact/save", body)
    assert "ok" in out, out
    return out["ok"]["session"], out["ok"]["artifact"]["id"], out["ok"]["artifact"]


# ------------------------------------------------------------------------------------------------------------------ controls
def test_control_the_payload_of_a_single_exploratory_comparison_carries_the_label_in_its_evidence_row(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _art = _save(pg, "r8-ctl1", "exp_unval", True)
    cmp_ = _api(pg, "/api/research/compare", {"artifacts": [aid]})["ok"]
    assert "UNVALIDATED" in json.dumps(cmp_["studies"]["assumptions"]["values"][aid]["evidence"])
    pg.close()


def test_control_the_study_viewer_shows_the_exploratory_note_and_the_exports_carry_the_label(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _art = _save(pg, "r8-ctl2", "exp_unval", True)
    pg.evaluate("async (s) => { await window.QL.research.open(s); }", sid)
    pg.click("#tab-rcompare")
    pg.wait_for_selector("[data-role=compare-picker] tr[data-id]", timeout=60_000)
    pg.locator(f"[data-role=compare-picker] tr[data-id='{aid}'] [data-action=open-study]").click()
    pg.wait_for_selector("[data-role=study-viewer]", timeout=60_000)
    assert "UNVALIDATED" in pg.locator("[data-role=study-viewer]").inner_text()
    for fmt in ("csv", "markdown"):
        text = _api(pg, "/api/research/export", {"artifacts": [aid], "session": sid, "format": fmt})["ok"]["text"]
        assert "unvalidated" in text.lower(), fmt
    pg.close()


def test_control_a_clean_study_shows_no_unvalidated_label_in_payload_or_display(browser, live):  # noqa: F811
    """Mutation control: the pins below would also pass for a page that printed the word unconditionally; this shows the clean study has none."""
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _art = _save(pg, "r8-ctl3", "exp_rec", False)
    cmp_ = _api(pg, "/api/research/compare", {"artifacts": [aid]})["ok"]
    assert "unvalidated" not in json.dumps(cmp_).lower()
    _open_compare(pg, sid, aid)
    assert "unvalidated" not in pg.locator("#rcompare-results").inner_text().lower()
    pg.close()


# ------------------------------------------------------------------------------------------------------------------ pins
@pytest.mark.xfail(strict=True, reason="R8-10: the comparison page draws the assumptions block only when studies differ and issues_for returns early for fewer than two studies")
def test_pin_the_comparison_page_labels_a_single_exploratory_study_wherever_it_shows_its_numbers(browser, live):  # noqa: F811
    """Payload versus display: `studies.assumptions.values[id].evidence` says `walk-forward (out-of-sample), UNVALIDATED` and the metrics table prints that study's Sharpe, but the page draws the assumptions block only
    when two studies DIFFER, and `issues_for` returns before its `unvalidated_member` issue when fewer than two studies are compared. The page shows `Evidence: Walk-forward` and no label."""
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _art = _save(pg, "r8-pin1", "exp_unval", True)
    _open_compare(pg, sid, aid)
    shown = pg.locator("#rcompare-results").inner_text()
    assert "sharpe" in shown.lower()                                                                           # the page does print the study's numbers
    assert "unvalidated" in shown.lower(), shown[:600]
    pg.close()


@pytest.mark.xfail(strict=True, reason="R8-10: the picker row's Evidence badge is the plain walk-forward badge")
def test_pin_the_comparison_page_picker_row_of_an_exploratory_study_is_labelled(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _art = _save(pg, "r8-pin2", "exp_unval", True)
    pg.evaluate("async (s) => { await window.QL.research.open(s); }", sid)
    pg.click("#tab-rcompare")
    pg.wait_for_selector("[data-role=compare-picker] tr[data-id]", timeout=60_000)
    row = pg.locator(f"[data-role=compare-picker] tr[data-id='{aid}']").inner_text()
    assert "unvalidated" in row.lower(), row
    pg.close()


@pytest.mark.xfail(strict=True, reason="R8-11: the chart CSV is date,title plus numbers with no label")
def test_pin_a_chart_csv_downloaded_from_the_comparison_page_of_an_exploratory_study_carries_the_label(browser, live):  # noqa: F811
    """The chart toolbar's CSV is `date,<study title>` plus numbers: nothing in the file says the series is an unvalidated network's walk-forward return."""
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _art = _save(pg, "r8-pin3", "exp_unval", True)
    _open_compare(pg, sid, aid)
    with pg.expect_download(timeout=30_000) as dl:
        pg.locator("#rcompare-results button", has_text="CSV").last.click()
    text = open(dl.value.path()).read()
    assert text.startswith("date,") and "exp_unval" in text                                                   # it is the study's series
    assert "unvalid" in text.lower(), text[:200]
    pg.close()


def test_no_mllab_directory_leaked_into_the_repository_root():
    assert (REPO / "mllab").exists() == _MLLAB_BEFORE
