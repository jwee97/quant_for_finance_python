"""INDEPENDENT re-verification (round 9) of S14.0.27 vs amended A-001, browser layer (real Chromium, one page and one test at a time, synthetic experiments logged with the registry's own writer): the Research comparison page
for exploratory studies: label in the picker row, the metrics Evidence row, the banner (single study, two studies, mixed with a clean one), the chart CSV header, payload versus display for every number, and honest empty and error
states. Clean-study mutation controls included. No mllab/ in the repository; nothing is trained; no network."""
from __future__ import annotations

import json
import re

import pytest

from tests.test_verify_s14027_r5_browser import _MLLAB_BEFORE, REPO, _page, _wait_until, browser, live  # noqa: F401
from tests.test_verify_s14027_r7_browser import _api
from tests.test_verify_s14027_r8_browser import _open_compare, _save


def _save_into(pg, sid, experiment, ack):
    body = {"session": sid, "experiment": experiment}
    if ack:
        body["acknowledge_unvalidated"] = True
    out = _api(pg, "/api/research/artifact/save", body)
    assert "ok" in out, out
    return out["ok"]["artifact"]["id"]


def _open_two(pg, sid, a, b):
    pg.evaluate("async (s) => { await window.QL.research.open(s); }", sid)
    pg.click("#tab-rcompare")
    pg.wait_for_selector("[data-role=compare-picker] tr[data-id]", timeout=60_000)
    for x in (a, b):
        pg.locator(f"[data-role=compare-picker] tr[data-id='{x}'] input[type=checkbox]").check()
    pg.get_by_role("button", name="Compare").click()
    pg.wait_for_selector("#rcompare-results table", timeout=60_000)


def _num(s):
    return float(re.sub(r"[^0-9eE+\-.]", "", s.replace("\u2212", "-")))


def _metrics_table(pg):
    """{row label: [cell text per study column]} of the metrics table of the comparison page."""
    tables = pg.locator("#rcompare-results table.data")
    tbl = next(tables.nth(i) for i in range(tables.count()) if tables.nth(i).locator("th").first.inner_text().strip() == "Metric")
    rows = tbl.locator("tbody tr")
    out = {}
    for i in range(rows.count()):
        cells = [c.inner_text().strip() for c in rows.nth(i).locator("td").all()]
        out[cells[0]] = cells[1:]
    return out


def _payload(pg, ids):
    return _api(pg, "/api/research/compare", {"artifacts": ids})["ok"]


def _check_numbers_equal_payload(pg, ids, cmp_):
    shown = _metrics_table(pg)
    m = cmp_["metrics"]
    spec = {"CAGR": ("cagr", 100, 1), "Volatility (annual)": ("ann_vol", 100, 1), "Sharpe": ("sharpe", 1, 2), "Sortino": ("sortino", 1, 2), "Max drawdown": ("max_drawdown", 100, 1), "Calmar": ("calmar", 1, 2),
            "Total return": ("total_return", 100, 1), "Days": ("n_days", 1, 0)}
    for label, (key, scale, nd) in spec.items():
        assert label in shown, (label, list(shown))
        for col, i in enumerate(ids):
            assert abs(_num(shown[label][col]) - round(m[i][key] * scale, nd)) < 1.01 * 10 ** (-nd) / 2 + 1e-9, (label, shown[label][col], m[i][key])


# ------------------------------------------------------------------------------------------------------------------ controls: the clean study (mutation control) carries no label anywhere
def test_control_a_clean_study_has_no_label_in_picker_banner_evidence_or_csv_and_its_numbers_equal_the_payload(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _ = _save(pg, "r9-clean", "exp_rec", False)
    cmp_ = _payload(pg, [aid])
    _open_compare(pg, sid, aid)
    page = pg.locator("#rcompare-results").inner_text().lower()
    assert "unvalidated" not in page and "exploratory" not in page
    assert pg.locator("[data-role=compare-exploratory]").count() == 0 and pg.locator("[data-role=unvalidated-label]").count() == 0
    _check_numbers_equal_payload(pg, [aid], cmp_)
    pg.close()


# ------------------------------------------------------------------------------------------------------------------ the four label sites, one exploratory study
def test_single_exploratory_study_picker_row_evidence_row_and_banner_are_labelled_and_numbers_equal_the_payload(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    sid, aid, art = _save(pg, "r9-single", "exp_unval", True)
    assert art.get("validation_status") == "unvalidated" or (art.get("refs") or {}).get("validation_status") == "unvalidated"
    pg.evaluate("async (s) => { await window.QL.research.open(s); }", sid)
    pg.click("#tab-rcompare")
    pg.wait_for_selector("[data-role=compare-picker] tr[data-id]", timeout=60_000)
    assert "unvalidated" in pg.locator(f"[data-role=compare-picker] tr[data-id='{aid}']").inner_text().lower()                 # picker row
    pg.locator(f"[data-role=compare-picker] tr[data-id='{aid}'] input[type=checkbox]").check()
    pg.get_by_role("button", name="Compare").click()
    pg.wait_for_selector("#rcompare-results table", timeout=60_000)
    banner = pg.locator("[data-role=compare-exploratory]")
    assert banner.count() == 1 and "exp_unval" in banner.inner_text() and "not formal evidence" in banner.inner_text()          # banner, single study
    assert _metrics_table(pg)["Evidence"][0].lower().count("unvalidated") == 1                                                     # evidence row
    _check_numbers_equal_payload(pg, [aid], _payload(pg, [aid]))
    pg.close()


def test_every_csv_button_on_the_comparison_page_of_an_exploratory_study_downloads_a_labelled_file(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _ = _save(pg, "r9-csv", "exp_unval", True)
    _open_compare(pg, sid, aid)
    btns = pg.locator("#rcompare-results button", has_text="CSV")
    n = btns.count()
    assert n >= 2, n
    seen = []
    for i in range(n):
        with pg.expect_download(timeout=30_000) as dl:
            btns.nth(i).click()
        text = open(dl.value.path()).read()
        seen.append((dl.value.suggested_filename, "unvalid" in text.lower(), text[:80].replace("\n", " | ")))
    unlabelled = [s for s in seen if not s[1]]
    assert not unlabelled, seen
    pg.close()


def test_the_series_in_the_chart_csv_equals_the_payload_series_value_for_value(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _ = _save(pg, "r9-csvnum", "exp_unval", True)
    cmp_ = _payload(pg, [aid])
    _open_compare(pg, sid, aid)
    with pg.expect_download(timeout=30_000) as dl:
        pg.locator("#rcompare-results button", has_text="CSV").last.click()
    lines = open(dl.value.path()).read().strip().splitlines()
    dates, vals = [], []
    for ln in lines[1:]:
        d, v = ln.split(",")[:2]
        dates.append(d); vals.append(float(v) if v != "" else None)
    kinds = [k for k, v in cmp_["series"].items() if isinstance(v, dict) and aid in v]
    assert dates == cmp_["series"]["dates"] and any(all((a is None and b is None) or (a is not None and b is not None and abs(a - b) < 1e-9) for a, b in zip(vals, cmp_["series"][k][aid])) for k in kinds), (kinds, vals[:3])
    pg.close()


def test_the_metrics_and_markdown_downloads_of_an_exploratory_comparison_carry_the_label_and_the_payload_numbers(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _ = _save(pg, "r9-dl", "exp_unval", True)
    cmp_ = _payload(pg, [aid])
    _open_compare(pg, sid, aid)
    for name in ("Download metrics (CSV)", "Download report (Markdown)"):
        with pg.expect_download(timeout=30_000) as dl:
            pg.get_by_role("button", name=name).click()
        text = open(dl.value.path()).read()
        assert "unvalid" in text.lower(), (name, text[:300])
        assert f"{cmp_['metrics'][aid]['sharpe']:.2f}" in text or f"{cmp_['metrics'][aid]['sharpe']:.4f}" in text or str(round(cmp_["metrics"][aid]["sharpe"], 3)) in text, (name, text[:600])
    pg.close()


# ------------------------------------------------------------------------------------------------------------------ two studies
def test_a_mixed_comparison_labels_only_the_exploratory_column_and_never_ranks_it_as_formal(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    sid, aid, _ = _save(pg, "r9-mixU", "exp_unval", True)
    bid = _save_into(pg, sid, "exp_rec", False)
    pg.evaluate("async (s) => { await window.QL.research.open(s); }", sid)
    pg.click("#tab-rcompare")
    pg.wait_for_selector("[data-role=compare-picker] tr[data-id]", timeout=60_000)
    rows = {r: pg.locator(f"[data-role=compare-picker] tr[data-id='{r}']").inner_text().lower() for r in (aid, bid)}
    assert "unvalidated" in rows[aid] and "unvalidated" not in rows[bid], rows
    _open_two(pg, sid, aid, bid)
    cmp_ = _payload(pg, [aid, bid])
    ev = _metrics_table(pg)["Evidence"]
    assert "unvalidated" in ev[0].lower() and "unvalidated" not in ev[1].lower(), ev
    banner = pg.locator("[data-role=compare-exploratory]").inner_text()
    assert "exp_unval" in banner and "exp_rec" not in banner
    _check_numbers_equal_payload(pg, [aid, bid], cmp_)
    assert cmp_["rankable"] is False and cmp_["ranking"] is None and "UNVALIDATED" in cmp_["reason"], (cmp_.get("rankable"), cmp_.get("ranking"))
    assert "not ranked" in pg.locator("#rcompare-results").inner_text().lower()
    pg.close()


def test_two_exploratory_studies_are_both_named_in_one_banner(browser, live):  # noqa: F811
    running, app = live
    from tests.test_verify_s14027_r4_browser import _exp
    _exp(app.research.ml.registry, "exp_unval2", "lstm", "flag", 4.0)
    pg = _page(browser, running)
    sid, aid, _ = _save(pg, "r9-two", "exp_unval", True)
    bid = _save_into(pg, sid, "exp_unval2", True)
    _open_two(pg, sid, aid, bid)
    banner = pg.locator("[data-role=compare-exploratory]")
    assert banner.count() == 1 and "exp_unval" in banner.inner_text() and "exp_unval2" in banner.inner_text()
    ev = _metrics_table(pg)["Evidence"]
    assert all("unvalidated" in e.lower() for e in ev), ev
    pg.close()


# ------------------------------------------------------------------------------------------------------------------ honest empty and error states
def test_an_empty_session_shows_an_honest_empty_state_and_comparing_nothing_does_not_draw_a_table(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    out = _api(pg, "/api/research/session/create", {"name": "r9-empty"})
    sid = ((out.get("ok") or {}).get("session") or {}).get("id")
    assert sid, out
    pg.evaluate("async (s) => { await window.QL.research.open(s); }", sid)
    pg.click("#tab-rcompare")
    pg.wait_for_timeout(1500)
    text = pg.locator("#rcompare").inner_text().lower()
    assert pg.locator("[data-role=compare-picker] tr[data-id]").count() == 0
    assert "unvalidated" not in text and "sharpe" not in text, text[:400]
    pg.close()


def test_comparing_an_unknown_artifact_returns_an_error_and_not_numbers(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    out = _api(pg, "/api/research/compare", {"artifacts": ["does-not-exist"]})
    assert "error" in out or "error" in (out.get("ok") or {}) or not (out.get("ok") or {}).get("metrics"), json.dumps(out)[:300]
    pg.close()


def test_no_mllab_directory_leaked_into_the_repository_root():
    assert (REPO / "mllab").exists() == _MLLAB_BEFORE
