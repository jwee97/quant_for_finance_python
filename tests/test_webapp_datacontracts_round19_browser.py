"""Round-19 replacement (NEW file) of the browser test whose last step typed a zone-less clock time into the FX card's `at` box: the FX route now refuses it (a zone-less clock is not an instant), so the same step is
made with an explicit zone, and the refusal of the zone-less text is asserted in the card. Needs Playwright (skipped without)."""
from __future__ import annotations

import pytest

from tests.test_webapp_datacontracts_browser import CARD, _run, _tool, live, pg  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401

pytest.importorskip("playwright.sync_api")


def test_fx_valuation_reconciles_the_stale_policy_refuses_and_a_zone_less_at_is_refused(pg):
    _tool(pg, "fx")
    out = _run(pg)
    assert "reconciles: true" in out and "stale rate was carried forward" in out
    pg.select_option(CARD + "select[data-key=mode]", "refuse")
    out = _run(pg)
    assert "refuses a rate older than" in out
    pg.fill(CARD + "input[data-key=at]", "2024-01-02T12:00:00Z")
    assert "usable" in _run(pg)                                                              # the rate is public only from 17:00
    pg.fill(CARD + "input[data-key=at]", "2024-01-02 12:00")
    assert "explicit zone" in _run(pg)                                                       # a zone-less clock time is not an instant
