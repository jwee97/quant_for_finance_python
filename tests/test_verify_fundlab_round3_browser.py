"""Round-3 browser verification at 390 px in both themes: the typed nowcast ('My own series') and the typed customer-momentum controls, with every result compared with an independent computation of the same typed series."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.fundamentals.lab import graph as G
from src.webapp import server
from tests.test_fund_api import make_app
from tests.test_verify_fundlab_round2_browser import _err, _numbers, _open, _pick, _run, _set
from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_fundamentals_browser import live_real  # noqa: F401


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    app = make_app(tmp_path_factory.mktemp("vfl3_browser"))
    running = server.start(app, "127.0.0.1", 0)
    running.app = app
    yield running
    running.stop()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_typed_nowcast_control_runs_the_users_series_and_labels_it_typed(browser, live, theme):  # noqa: F811
    pg = _open(browser, live, theme)
    _pick(pg, "nowcast")
    _set(pg, "mode", "typed")
    pg.wait_for_selector("[data-role=lab15-inputs] [data-key=y]")
    y = json.loads(pg.input_value("[data-role=lab15-inputs] [data-key=y]"))
    ind = json.loads(pg.input_value("[data-role=lab15-inputs] [data-key=indicator]"))
    assert len(y) == len(ind) == 60                                                                            # the invented example the page offers, to be replaced
    _run(pg)
    assert _err(pg) == "" and pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "user_file"
    assert "your 60 quarters" in pg.locator("[data-role=lab15-description]").inner_text()
    n = _numbers(pg)
    # independent expanding-window OLS of the same series (min_train 20, season 4): the ratio of the two RMSEs shown on the page
    ly, li = np.log(y), np.log(ind)
    g, gi = ly[4:] - ly[:-4], li[4:] - li[:-4]
    ea, em = [], []
    for t in range(4 + 20, len(y)):
        j = t - 4
        rows = np.arange(1, j)
        b, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(rows)), g[rows - 1]]), g[rows], rcond=None)
        bm, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(rows)), gi[rows], g[rows - 1]]), g[rows], rcond=None)
        ea.append(g[j] - (b[0] + b[1] * g[j - 1]))
        em.append(g[j] - (bm[0] + bm[1] * gi[j] + bm[2] * g[j - 1]))
    ratio = math.sqrt(np.mean(np.square(em))) / math.sqrt(np.mean(np.square(ea)))
    assert float(n["ratio"]) == pytest.approx(ratio, abs=1e-4) and float(n["n forecasts"]) == len(ea)
    assert "typed or simulated" in " ".join(pg.locator("[data-role=lab15-warning]").all_inner_texts())
    _set(pg, "y", "[1, 2, 3]")                                                                                 # a malformed series is refused on the page
    _run(pg)
    assert "20 to 400" in _err(pg) or "must be a list" in _err(pg)
    _set(pg, "mode", "simulated")
    _run(pg)
    assert pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "simulated"
    assert not [p for p in pg.problems if "status of 400" not in p], pg.problems
    pg.close()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_typed_customer_momentum_control_computes_the_signal_from_the_typed_relations_and_returns(browser, live, theme):  # noqa: F811
    pg = _open(browser, live, theme)
    _pick(pg, "graph")
    _set(pg, "mode", "typed")
    pg.wait_for_selector("[data-role=lab15-inputs] [data-key=edges]")
    _set(pg, "op", "customer_momentum")
    pg.wait_for_selector("[data-role=lab15-inputs] [data-key=returns]")
    edges = json.loads(pg.input_value("[data-role=lab15-inputs] [data-key=edges]"))
    rets = json.loads(pg.input_value("[data-role=lab15-inputs] [data-key=returns]"))
    _run(pg)
    assert _err(pg) == "" and pg.locator("[data-role=lab15-source]").get_attribute("data-source") == "user_file"
    text = pg.locator("#fundamentals").inner_text()
    assert "TYPED" in text and "not evidence of an alpha" in text
    n = _numbers(pg)
    dates = pd.DatetimeIndex(rets["dates"])
    R = pd.DataFrame(rets["series"], index=dates)
    kg = G.KnowledgeGraph().add(edges)
    sup = [c for c in R.columns if c.startswith("S")]
    sig = pd.DataFrame(np.nan, index=dates, columns=sup)
    for d in dates:
        A = kg.adjacency(d)
        for s in A.index:
            w = A.loc[s][A.loc[s] > 0]
            if s in sup and len(w):
                sig.loc[d, s] = float((w * R.loc[d, w.index]).sum() / w.sum())
    ic = []
    for k in range(len(dates) - 1):
        x, y = sig.iloc[k], R[sup].iloc[k + 1]
        m = x.notna() & y.notna()
        if m.sum() >= 5 and x[m].nunique() > 1:
            ic.append(stats.spearmanr(x[m], y[m]).statistic)
    ic = np.array(ic)
    assert float(n["mean ic"]) == pytest.approx(ic.mean(), abs=1e-4) and float(n["n dates"]) == len(ic)
    assert float(n["ic t"]) == pytest.approx(ic.mean() / ic.std(ddof=1) * math.sqrt(len(ic)), abs=1e-3)
    assert float(n["n suppliers with signal"]) == len(sup)
    # the planted lead of the page's invented example (suppliers copy their customers' previous returns): a strong positive IC
    assert ic.mean() > 0.3
    _set(pg, "returns", '{"dates": ["2021-03-01"], "series": {}}')                                            # malformed: refused on the page
    _run(pg)
    assert "20 to 600 dates" in _err(pg)
    assert not [p for p in pg.problems if "status of 400" not in p], pg.problems
    pg.close()


def test_the_report_import_page_shows_the_dropped_fact_note_for_an_inline_filing_at_phone_width(browser, live_real):  # noqa: F811
    """S15.1.03 at the page: a filing with a parenthesised number inside a fact is dropped into Report import; the review shows the note and does not offer the equity figure."""
    from tests.test_verify_fundlab_reused_import import doc, nf
    from tests.test_webapp_fundamentals_browser import _page
    page = _page(browser, live_real)
    try:
        page.click("#tab-fundamentals")
        page.wait_for_selector("#fundamentals .panel")
        page.click("#fundamentals .labtop button[data-mode=import]")
        page.wait_for_selector("[data-role=import-drop]")
        data = doc(nf("Revenues", "FY23", "USD", "1,234", scale=3) + nf("Assets", "I23", "USD", "5", scale=6) + nf("StockholdersEquity", "I23", "USD", "(300)", scale=3))
        page.set_input_files("[data-role=import-file]", files=[{"name": "0000000009-24-000001.htm", "mimeType": "text/html", "buffer": data}])
        page.wait_for_selector("[data-role=import-items] tbody tr", timeout=30_000)
        page.click("#fundamentals .runbar button.btn.primary")
        page.wait_for_selector("[data-role=import-items] tbody tr[data-status=extracted], [data-role=import-items] tbody tr[data-status=needs_review]", timeout=60_000)
        page.locator("[data-role=import-items] tbody tr").first.click()
        page.wait_for_selector("[data-role=import-review]")
        text = page.locator("[data-role=import-review]").inner_text()
        assert "parenthes" in text and "StockholdersEquity" in text and "Inline XBRL filing" in text
        page.set_viewport_size({"width": 390, "height": 900})                                                    # the same review at phone width: no horizontal overflow
        page.wait_for_timeout(300)
        assert page.evaluate("document.documentElement.scrollWidth") <= 392 and "parenthes" in page.locator("[data-role=import-review]").inner_text()
        assert not [p for p in getattr(page, "problems", []) if "status of 400" not in p]
    finally:
        page.close()
