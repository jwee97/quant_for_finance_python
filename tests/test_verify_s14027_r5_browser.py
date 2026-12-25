"""INDEPENDENT re-verification (round 5) of S14.0.27 vs amended A-001, browser layer, one page at a time, against an UNVALIDATED experiment next to a benchmark-recorded one: the research-workspace Save dialog (refusal),
the Strategy Explorer detail page (banner), the Sequential Evidence page (experiment picker and result). Synthetic data only; isolated roots; no mllab/ in the repository."""
from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.mllab import gate
from src.utils.config import load_config

sync_api = pytest.importorskip("playwright.sync_api")
from src.webapp import server  # noqa: E402
from src.webapp.api import App  # noqa: E402
from src.webapp.universe import TickerStore, UniverseBuilder  # noqa: E402
from tests.app_roots import isolated_root  # noqa: E402
from tests.test_webapp import _default, _fetch  # noqa: E402
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_workspaces_browser import _page, _wait_until  # noqa: E402
from tests.test_verify_s14027_r4_browser import _exp  # noqa: E402

ENV = "QUANT_BENCHMARK_GATE"
REPO = Path(__file__).resolve().parents[1]
_MLLAB_BEFORE = (REPO / "mllab").exists()


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = tmp_path_factory.mktemp("r5b_root")
    old = {k: os.environ.get(k) for k in (ENV, "QUANT_APP_ROOT")}
    os.environ["QUANT_APP_ROOT"] = str(root)
    prior = gate.ROOT
    gate.configure(root)
    try:
        app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("r5b_prices"), fetch=_fetch), default_loader=_default), root=isolated_root(root / "app", config))
        warnings.filterwarnings("ignore")
        r = app.research.ml.registry
        for eid, kind, mode, sh in (("exp_unval", "lstm", "flag", 9.0), ("exp_rec", "lstm", "enforce", 3.0)):
            _exp(r, eid, kind, mode, sh)
        os.environ[ENV] = "enforce"
        running = server.start(app, "127.0.0.1", 0)
        yield running, app
        running.stop()
    finally:
        gate.ROOT = prior
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def test_control_research_save_dialog_refuses_an_unvalidated_experiment_with_a_visible_error(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    pg.evaluate("() => { window.__r = window.QL.research.saveStudy({ experiment: 'exp_unval' }, { title: 'x', sessionName: 'r5' }).catch(() => null); }")
    pg.wait_for_selector("[data-role=save-confirm]", timeout=30_000)
    pg.click("[data-role=save-confirm]")
    _wait_until(pg, "(document.querySelector('[data-role=save-error]')||{}).textContent && document.querySelector('[data-role=save-error]').textContent.length > 0", timeout=60.0)
    msg = pg.locator("[data-role=save-error]").inner_text()
    assert "Not saved" in msg and "UNVALIDATED" in msg.upper(), msg
    assert pg.locator("[data-role=save-confirm]").is_enabled()                                         # the dialog stays usable, nothing was saved
    pg.close()


def test_control_research_save_dialog_accepts_the_benchmark_recorded_experiment_or_fails_for_data_reasons_only(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    pg.evaluate("() => { window.__r = window.QL.research.saveStudy({ experiment: 'exp_rec' }, { title: 'y', sessionName: 'r5' }).catch(() => null); }")
    pg.wait_for_selector("[data-role=save-confirm]", timeout=30_000)
    pg.click("[data-role=save-confirm]")
    _wait_until(pg, "!document.querySelector('[data-role=save-confirm]') || ((document.querySelector('[data-role=save-error]')||{}).textContent||'').length > 0", timeout=60.0)
    if pg.locator("[data-role=save-error]").count():
        assert "UNVALIDATED" not in pg.locator("[data-role=save-error]").inner_text().upper()           # a recorded run is not refused for validation
    pg.close()


def test_control_strategy_explorer_detail_page_shows_the_unvalidated_banner(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    pg.click("#tab-strategy")
    pg.wait_for_selector("#strategy [data-role=strategy-picker] option", state="attached", timeout=90_000)
    pg.select_option("#strategy [data-role=strategy-picker] select[data-key=run]", label=[o for o in pg.locator("#strategy [data-role=strategy-picker] option").all_inner_texts() if "exp_unval" in o][0])
    pg.wait_for_selector("#strategy .banner.err, #strategy [data-role=validation-banner]", timeout=60_000)
    assert "UNVALIDATED" in pg.locator("#strategy .banner.err, #strategy [data-role=validation-banner]").first.inner_text().upper()
    pg.close()


@pytest.mark.xfail(strict=True, reason="PIN R5-7: the Sequential Evidence page (Research Evidence tab) offers an UNVALIDATED experiment in its experiment picker with no status in the option text and shows the anytime-valid result for it with no "
                   "validation label (sequential_api reads returns.parquet and never consults the status, see PIN R5-3): the page that publishes e-values / confidence sequences for a strategy is status-blind")
def test_pin_sequential_evidence_page_labels_an_unvalidated_experiment(browser, live):  # noqa: F811
    running, _ = live
    pg = _page(browser, running)
    pg.click("#tab-evidence")
    pg.wait_for_selector("[data-role=sequential-card] select[data-key=exp] option", state="attached", timeout=60_000)
    opts = pg.locator("[data-role=sequential-card] select[data-key=exp] option").all_inner_texts()
    unval = [o for o in opts if "exp_unval" in o]
    assert unval and "nvalidated" in unval[0], opts
    pg.close()


def test_no_mllab_directory_leaked_into_the_repository_root():
    assert (REPO / "mllab").exists() == _MLLAB_BEFORE
