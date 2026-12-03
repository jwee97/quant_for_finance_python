"""Changepoint evidence in the retraining procedure: an optional, default-off, informational input (``ml/adaptive_retrain.evaluate_triggers(changepoint=...)``); nothing else about the existing
behaviour changes."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.ml import adaptive_retrain as ar
from src.models import regime_policy as rp


@pytest.fixture
def stub(monkeypatch):
    days = pd.bdate_range("2024-01-01", periods=300)
    monkeypatch.setattr(ar, "run_context", lambda reg, exp: {"dates": days, "last_fit": days[100], "rows_since_fit": 199, "train_days": 101, "data_end": days[-1]})
    monkeypatch.setattr(ar, "diagnostic", lambda reg, exp, kind, **kw: {"kind": kind, "fired": False, "state": "not_computed", "detail": {}, "reason": "stub"})


def test_default_behaviour_is_unchanged_when_no_changepoint_input_is_given(stub):
    out = ar.evaluate_triggers(None, "exp")
    assert [r["kind"] for r in out["triggers"]] == ["drift_alert", "performance_alert", "calibration_alert", "schedule", "manual"]
    assert out["fired"] == ["schedule"]


def test_a_changepoint_proposal_is_reported_but_can_never_fire_a_trigger(stub):
    rec = rp.retrain_signal(np.concatenate([np.full(20, 0.02), [0.9, 0.9, 0.9]]))
    assert rec.action == "propose"
    base = ar.evaluate_triggers(None, "exp")
    out = ar.evaluate_triggers(None, "exp", changepoint=rec.to_dict())
    extra = [r for r in out["triggers"] if r["kind"] == "changepoint_alert"]
    assert len(extra) == 1 and extra[0]["enabled"] is False and extra[0]["informational"] is True and extra[0]["state"] == "propose" and extra[0]["fired"] is False
    assert out["fired"] == base["fired"] and [r for r in out["triggers"] if r["kind"] != "changepoint_alert"] == base["triggers"]
    assert out["policy_hash"] == base["policy_hash"]


def test_a_malformed_changepoint_input_is_refused(stub):
    for bad in ({"action": "retrain"}, {"action": "propose"}, "propose"):
        with pytest.raises(ar.AdaptiveError):
            ar.evaluate_triggers(None, "exp", changepoint=bad)
