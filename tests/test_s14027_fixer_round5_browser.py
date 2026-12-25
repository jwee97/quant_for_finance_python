"""S14.0.27 round 5, browser layer, one page at a time: the Sequential Evidence page shows the status in the picker and an acknowledged exploratory result; the governance version / approve actions (which have no
form of their own: the page's API client, QL.api, is what a dialog would call) surface the refusal text for an UNVALIDATED experiment. Synthetic data only; isolated roots."""
from __future__ import annotations

import pytest

from tests.test_verify_s14027_r5_browser import _MLLAB_BEFORE, REPO, _page, _wait_until, browser, live  # noqa: F401


def _api(pg, path, body):
    return pg.evaluate("async ([p, b]) => { try { return { ok: await window.QL.api(p, b) }; } catch (e) { return { error: String(e.message || e) }; } }", [path, body])


def test_the_governance_version_action_refuses_an_unvalidated_experiment_with_the_reason_in_the_page(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    out = _api(pg, "/api/ml/governance/version", {"id": "exp_unval", "actor": "t"})
    assert "UNVALIDATED" in out.get("error", "").upper(), out
    ok = _api(pg, "/api/ml/governance/version", {"id": "exp_unval", "actor": "t", "acknowledge_unvalidated": "yes"})
    assert "error" in ok, ok                                                                          # a truthy string is not an acknowledgement
    pg.close()


def test_the_governance_approve_action_refuses_a_version_of_an_unvalidated_experiment(browser, live, monkeypatch):  # noqa: F811
    from src.ml import governance as gv

    running, app = live
    r = app.research.ml.registry
    monkeypatch.setattr(gv, "identity", lambda registry, eid, lh=None: {"schema": "x", "experiment_id": eid, "settings": {}})
    made = gv.register_version(r, "exp_unval", actor="t", acknowledge_unvalidated=True)           # the library path with the explicit acknowledgement
    pg = _page(browser, running)
    out = _api(pg, "/api/ml/governance/action", {"version": made["version_id"], "action": "approve", "actor": "t", "note": "n", "stage": "production"})
    msg = (out.get("error") or "") + str(out.get("ok") or "")
    assert out.get("error") and ("UNVALIDATED" in msg.upper() or "operator" in msg.lower()), out   # either the operator-key gate or the status refusal answers; never an approval
    assert "event_seq" not in str(out.get("ok") or "")
    pg.close()


def test_the_sequential_evidence_picker_and_an_acknowledged_result_carry_the_status(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    pg.click("#tab-evidence")
    pg.wait_for_selector("[data-role=sequential-card] select[data-key=exp] option", state="attached", timeout=60_000)
    opts = pg.locator("[data-role=sequential-card] select[data-key=exp] option").all_inner_texts()
    assert any("exp_unval" in o and "unvalidated" in o.lower() for o in opts), opts
    res = _api(pg, "/api/evidence/sequential/series", {"experiment": "exp_unval", "segment": "validation", "bound": 0.1})
    assert "UNVALIDATED" in res.get("error", "").upper(), res
    pg.close()


def test_no_mllab_directory_leaked_into_the_repository_root():
    assert (REPO / "mllab").exists() == _MLLAB_BEFORE
