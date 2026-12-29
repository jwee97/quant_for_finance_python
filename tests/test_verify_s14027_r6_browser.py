"""INDEPENDENT re-verification (round 6) of S14.0.27, browser layer (real Chromium, one page at a time): the Sequential Evidence exploratory checkbox end to end through the DOM, and the governance approval with the operator
gate PASSED (so the validation refusal, not the gate, must hold). Synthetic data only; isolated roots; no mllab/ in the repository."""
from __future__ import annotations

import pytest

from tests.test_verify_s14027_r5_browser import _MLLAB_BEFORE, REPO, _page, _wait_until, browser, live  # noqa: F401


def _api(pg, path, body):
    return pg.evaluate("async ([p, b]) => { try { return { ok: await window.QL.api(p, b) }; } catch (e) { return { error: String(e.message || e) }; } }", [path, body])


def _open_sequential(pg):
    pg.click("#tab-evidence")
    pg.wait_for_selector("[data-role=sequential-card] select[data-key=exp] option", state="attached", timeout=60_000)
    pg.select_option("[data-role=sequential-card] select[data-key=exp]", value="exp_unval")


def test_the_sequential_page_refuses_then_labels_through_the_exploratory_checkbox(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    _open_sequential(pg)
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "document.querySelector('[data-role=sequential-card]').innerText.toUpperCase().includes('UNVALIDATED')", timeout=60.0)       # the refusal reaches the visible card, nothing is computed
    assert not pg.locator("[data-role=validation-status]").count()
    box = pg.locator("[data-role=sequential-card] input[data-key=ack]")
    box.check()
    pg.click("[data-role=seq-run]")
    pg.wait_for_selector("[data-role=validation-status]", timeout=90_000)
    txt = pg.locator("[data-role=validation-status]").first.inner_text()
    assert "EXPLORATORY" in txt and "UNVALIDATED" in txt.upper() and "not formal evidence" in txt.lower(), txt
    pg.close()


def test_the_exploratory_checkbox_does_not_leak_to_another_page_visit_as_a_silent_default(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    _open_sequential(pg)
    assert not pg.locator("[data-role=sequential-card] input[data-key=ack]").is_checked()             # a fresh page load starts with the box unticked
    pg.close()


def test_the_governance_approve_action_refuses_an_unvalidated_version_after_the_operator_gate_passes(browser, live, monkeypatch):  # noqa: F811
    from src.ml import governance as gv

    running, app = live
    r = app.research.ml.registry
    monkeypatch.setenv("QUANT_LAB_LEDGER_POLICY", "local_dev")                                         # the operator gate is satisfied by the documented local development policy
    try:
        made = gv.register_version(r, "exp_unval", actor="t", acknowledge_unvalidated=True)
    except Exception:                                                                                   # the minimal fixture may lack the settings the real identity reads: use the same stand-in as the round-5 fixer test
        monkeypatch.setattr(gv, "identity", lambda registry, eid, lh=None: {"schema": "x", "experiment_id": eid, "settings": {}})
        made = gv.register_version(r, "exp_unval", actor="t", acknowledge_unvalidated=True)
    pg = _page(browser, running)
    out = _api(pg, "/api/ml/governance/action", {"version": made["version_id"], "action": "approve", "actor": "t", "note": "n", "stage": "production"})
    err = out.get("error") or ""
    assert "UNVALIDATED" in err.upper() and "event_seq" not in str(out.get("ok") or ""), out        # the gate passed (no 'operator' refusal): the validation refusal itself holds
    pg.close()


def test_no_mllab_directory_leaked_into_the_repository_root():
    assert (REPO / "mllab").exists() == _MLLAB_BEFORE
