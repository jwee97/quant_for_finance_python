"""Independent browser check (Wave 4e) of the Forecast Lab time-series card, diagnostics mode (P29.2.05): the numbers on the page are the backend's numbers for the control values entered, the
origin / evidence labels are visible, and changing the AR(1) control changes the answer. One browser test (run it alone)."""
from __future__ import annotations

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.tsresearch_api import TsResearchApi
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    bundle = make_bundle(n_assets=2, n=300, seed=9, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("vp"), fetch=_fetch), default_loader=lambda c: bundle), root=isolated_root(tmp_path_factory.mktemp("vr"), config))
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def test_diagnostics_card_shows_backend_numbers_origin_evidence_labels_and_reacts_to_the_control(browser, live):  # noqa: F811
    pg = _page(browser, live)
    pg.click("#tab-forecast")
    pg.wait_for_selector("[data-role=ts-research-card]", timeout=60000)
    card = "[data-role=ts-research-card]"
    pg.select_option(card + " select[data-key=mode]", "diagnostics")
    pg.select_option(card + " select[data-key=dgp]", "ar1_returns")
    pg.fill(card + " input[data-key=phi]", "0.4")
    pg.fill(card + " input[data-key=seed]", "7")
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Ljung-Box')", timeout=180.0)
    text = pg.locator("[data-role=ts-results]").text_content()
    want = TsResearchApi().diagnostics({"dgp": "ar1_returns", "phi": 0.4, "seed": 7})                      # same body the card sends (n is the API default)
    lb = next(t for t in want["tests"] if t["test"].startswith("Ljung-Box"))
    assert "simulated" in text.lower() and "Evidence" in text and "not real" in text.lower()
    assert "autocorrelated returns" in text                                                                 # the truth line for this process
    stat_txt = f"{lb['statistic']:.2f}"
    assert stat_txt in text or f"{lb['statistic']:.3f}" in text or f"{lb['statistic']:.1f}" in text, (stat_txt, text[:400])
    assert pg.locator("[data-role=ts-results] [data-role=ts-source]").count() == 1
    assert pg.locator("[data-role=ts-results]").evaluate("e => e.dataset.originClass") == "synthetic_simulation"
    pg.fill(card + " input[data-key=phi]", "0")
    pg.click("[data-role=ts-run]")
    _wait_until(pg, f"(() => {{ const t = document.querySelector('[data-role=ts-results]').textContent; return t.includes('Ljung-Box') && !t.includes({stat_txt!r}); }})()", timeout=180.0)
    again = pg.locator("[data-role=ts-results]").text_content()
    want0 = TsResearchApi().diagnostics({"dgp": "ar1_returns", "phi": 0.0, "seed": 7})
    lb0 = next(t for t in want0["tests"] if t["test"].startswith("Ljung-Box"))
    assert lb0["p_value"] > 1e-3 > lb["p_value"]
    assert any(f"{lb0['statistic']:.{d}f}" in again for d in (1, 2, 3)), (lb0, again[:600])
