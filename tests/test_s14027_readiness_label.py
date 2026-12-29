"""S14.0.27 round 7: replacement for the retired exact-equality readiness test. The original four keys are unchanged; the reply additionally carries the status label of a `label` route."""
from __future__ import annotations

import pytest

from src.webapp.api import ApiError
from tests.test_ml_portfolio_allocation_api import _safe, app, parent  # noqa: F401


def test_a_return_forecast_is_ready_and_carries_the_validation_label(app, parent):  # noqa: F811
    out = _safe(app.extra_get["/api/ml/allocation/readiness"]({"id": parent["id"]}))
    assert {k: out[k] for k in ("ok", "target", "model")} == {"ok": True, "target": "fwd_ret_5", "model": "ridge"}
    assert set(out) == {"ok", "target", "model", "validation", "validation_status"}                    # only the additive label keys were added
    assert out["validation_status"] == "not_applicable"
    v = out["validation"]
    assert set(v["member_status"].values()) == {"not_applicable"} and v["exploratory"] is False and v["formal_evidence"] is False
    with pytest.raises(ApiError, match="forecast_kind must be one of"):
        app.extra_get["/api/ml/allocation/readiness"]({"id": parent["id"], "forecast_kind": "magic"})
