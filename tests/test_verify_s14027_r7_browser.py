"""INDEPENDENT re-verification (round 7) of S14.0.27, browser layer (real Chromium, one page at a time, synthetic experiments logged with the registry's own writer): hostile acknowledgement values and a duplicate-key body sent by the
page's own fetch, the label surviving a save -> export through the page, and the research save dialog refusal. The sequential-evidence refusal / exploratory banner after the tick are exercised by the round-6 browser file, which this
round re-runs unchanged. No mllab/ in the repository; nothing is trained; no network."""
from __future__ import annotations

import json

import pytest

from tests.test_verify_s14027_r5_browser import _MLLAB_BEFORE, REPO, _page, _wait_until, browser, live  # noqa: F401


def _raw(pg, running, path, raw_body):
    return pg.evaluate("async ([p, b, t]) => { const r = await fetch(p, { method: 'POST', headers: { 'X-Token': t, 'Content-Type': 'application/json' }, body: b }); let d = null; try { d = await r.json(); } catch (e) { d = null; } return { status: r.status, data: d }; }",
                       [path, raw_body, running.token])


def _api(pg, path, body):
    return pg.evaluate("async ([p, b]) => { try { return { ok: await window.QL.api(p, b) }; } catch (e) { return { error: String(e.message || e) }; } }", [path, body])


def test_the_page_sent_hostile_acknowledgements_are_refused_and_only_the_literal_true_passes(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    for v in ("true", 1, [True], {"v": True}, "yes"):
        out = _api(pg, "/api/evidence/sequential/risk", {"experiment": "exp_unval", "acknowledge_unvalidated": v})
        assert "error" in out and "UNVALIDATED" in out["error"].upper(), (v, out)
    ok = _api(pg, "/api/evidence/sequential/risk", {"experiment": "exp_unval", "acknowledge_unvalidated": True})
    assert "ok" in ok or "UNVALIDATED" not in (ok.get("error") or "").upper(), ok                       # the literal true passes the status gate (a data error afterwards is not a refusal)
    pg.close()


def test_a_duplicate_key_body_cannot_smuggle_a_true_acknowledgement(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    for raw in ('{"experiment": "exp_unval", "acknowledge_unvalidated": false, "acknowledge_unvalidated": true}',
                '{"experiment": "exp_unval", "acknowledge_unvalidated": true, "acknowledge_unvalidated": false}',
                '{"experiment": "exp_rec", "experiment": "exp_unval"}'):
        out = _raw(pg, running, "/api/evidence/sequential/risk", raw)
        assert out["status"] >= 400, (raw, out)                                                           # rejected at the HTTP boundary (duplicate keys), never evaluated with the last value
    pg.close()


def test_the_label_survives_a_save_and_a_csv_export_made_through_the_page(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    saved = _api(pg, "/api/research/artifact/save", {"new_session": "r7b", "experiment": "exp_unval", "acknowledge_unvalidated": True})
    assert "ok" in saved, saved
    aid, sid = saved["ok"]["artifact"]["id"], saved["ok"]["session"]
    out = _api(pg, "/api/research/export", {"artifacts": [aid], "session": sid, "format": "csv"})
    assert "ok" in out and any(l.startswith("validation,") and "unvalidated" in l for l in out["ok"]["text"].splitlines()), out
    pg.close()


def test_the_page_cannot_save_an_unvalidated_study_without_the_tick_even_with_a_string_flag(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    out = _api(pg, "/api/research/artifact/save", {"new_session": "r7c", "experiment": "exp_unval", "acknowledge_unvalidated": "true"})
    assert "error" in out and "UNVALIDATED" in out["error"].upper(), out
    pg.close()


def test_no_mllab_directory_leaked_into_the_repository_root():
    assert (REPO / "mllab").exists() == _MLLAB_BEFORE
