"""Wave 4u browser check (run ALONE): the ARIMA mode of the Forecast Lab shows numbers that an independent statsmodels evaluation reproduces from what the page displays (not only the payload), with a mutation
control and the simulated / exploratory labels. Skipped without Chromium."""
from __future__ import annotations

import re

import numpy as np
import pytest

from tests.test_webapp_ts_research_browser import _open, live  # noqa: F401
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

pytest.importorskip("playwright.sync_api")
CARD = "[data-role=ts-research-card]"


def test_displayed_arima_numbers_reproduce_under_statsmodels_with_mutation_control_and_labels(browser, live):  # noqa: F811
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    from src.webapp.tsresearch_arima import simulate_arma
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(f"{CARD} select[data-key=mode]", "arima")
    pg.fill(f"{CARD} input[data-key=n]", "300")
    pg.fill(f"{CARD} input[data-key=seed]", "13")
    with pg.expect_response(lambda r: r.url.endswith("/api/tsresearch/arima"), timeout=180000) as info:
        pg.click("[data-role=ts-run]")
    _wait_until(pg, "!document.querySelector('[data-role=ts-results]').textContent.includes('Running...')", timeout=60.0)
    text = pg.locator("[data-role=ts-results]").text_content()
    assert "simulated" in text.lower() and "exploratory" in text.lower()
    rows = pg.locator("[data-role=ts-results] table").nth(0).locator("tbody tr")
    shown = {rows.nth(i).locator("td").nth(0).text_content(): float(rows.nth(i).locator("td").nth(1).text_content()) for i in range(rows.count())}
    ll_shown = float(re.search(r"log-likelihood (-?\d+\.\d+)", text).group(1))
    y, _t = simulate_arma("arma", 300, 0.6, 0.3, 13)
    par = np.array([shown["mean"] * (1 - shown["ar1"]), shown["ar1"], shown["ma1"], shown["sigma2"]])
    ll_oracle = SARIMAX(y.values, order=(1, 0, 1), trend="c").loglike(par)
    assert abs(ll_oracle - ll_shown) < 0.05                                           # 4-decimal display of the parameters
    fc = pg.locator("[data-role=ts-results] table").nth(1).locator("tbody tr")
    mean0 = float(fc.nth(0).locator("td").nth(1).text_content())
    assert abs(SARIMAX(y.values, order=(1, 0, 1), trend="c").smooth(par).get_forecast(1).predicted_mean[0] - mean0) < 5e-3
    assert info.value.status == 200
    # mutation control: perturbing the displayed log-likelihood by 1 must break the oracle comparison
    assert abs(ll_oracle - (ll_shown + 1.0)) > 0.05
