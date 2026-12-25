"""Follow-up verification (Wave 4e) of the EXPOSURE of the GARCH family (P29.2.04) through POST /api/tsresearch/compare and the Forecast Lab card: numbers recomputed by fresh code, strict bodies,
error/empty states, an inventory of what is and is not reachable, and ONE browser test (run alone). Synthetic data only."""
from __future__ import annotations

import http.client
import json
import math
from urllib.parse import urlparse

import numpy as np
import pytest

from src.forecast.evaluate import _rng
from src.forecast.montecarlo import GarchMC
from src.forecast.registry import METHODS
from src.webapp import tsresearch_api as T
from src.webapp.api import ApiError
from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch

BODY = {"dgp": "garch", "n": 1000, "methods": ["garch"], "horizon": 5, "n_origins": 25, "n_paths": 100, "seed": 3}


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    bundle = make_bundle(n_assets=2, n=300, seed=4, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("gp"), fetch=_fetch), default_loader=lambda c: bundle), root=isolated_root(tmp_path_factory.mktemp("gr"), config))
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def post(running, body, path="/api/tsresearch/compare"):
    u = urlparse(running.url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=300)
    raw = body if isinstance(body, bytes) else json.dumps(body).encode()
    c.request("POST", path, body=raw, headers={"Content-Type": "application/json", "X-Token": running.token})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, json.loads(data)


def fair_crps(x, y):
    m = len(x)
    d = np.abs(x[:, None] - x[None, :]).sum()
    return float(np.abs(x - y).mean() - d / (2 * m * (m - 1)))


def recompute(body, metric):
    """fresh pipeline: simulate the history, walk the origins, fit the GJR-t model on the information set up to the origin (refit every 63 days), score the draws with my own loss."""
    h = T.simulate(body["dgp"], body["n"], body["seed"], 0.0)
    hz = body["horizon"]
    hs = sorted({1, hz} | set(range(1, hz + 1)) & {1, 5, 10, 21})                          # the protocol scores the registered horizons; only hz is used
    from src.forecast.evaluate import scored_horizons
    hs = scored_horizons(hz)
    last = h.n - 1 - max(hs)
    origins = list(range(last - (body["n_origins"] - 1) * 10, last + 1, 10))
    m, state, fitted, losses = GarchMC(), None, None, []
    for i in origins:
        past = h.upto(i)
        if state is None or i - fitted >= 63:
            state, fitted = m.fit(past.tail(m.window), hs), i
        fc = m.predict(state, past.tail(m.lookback), hs, body["n_paths"], _rng(body["seed"], "garch", i))
        x = np.asarray(fc.at(hz), float).ravel()
        y = math.log(h.close[i + hz] / h.close[i])
        losses.append(fair_crps(x, y) if metric == "crps" else math.log(x.var(ddof=1)) + y * y / x.var(ddof=1))
    return float(np.mean(losses)), len(origins)


@pytest.mark.parametrize("metric", ["crps", "qlike"])
def test_compare_with_garch_candidate_matches_fresh_recomputation_over_real_http(live, metric):
    st, r = post(live, {**BODY, "metric": metric, "tier": "exploratory"})
    assert st == 200 and r["source"] == "simulated" and "not empirical" in r["evidence_class"] and r["candidates"] == ["garch"] and r["primary_metric"] == metric
    want, n_or = recompute(BODY, metric)
    assert r["n_origins"] == n_or and r["failures"]["garch"] == 0
    assert r["mean_loss"]["garch"] == pytest.approx(want, rel=1e-9, abs=1e-12)
    assert r["status"]["validation_status"] != "benchmark_passed" and r["status"]["promotion_eligible"] is False and "UNVALIDATED" in r["status"]["label"]
    st2, r2 = post(live, {**BODY, "metric": metric, "tier": "exploratory"})
    assert r2["mean_loss"] == r["mean_loss"]                                                # seeded and reproducible


# RETIRED (Wave 4r): premise changed by Wave 4c D7 (search_size now counts every hypothesis tested, candidate-vs-baseline hypotheses = 4 here, not the candidate count 1); replaced by
# tests/test_verify_phase2_wave4r_garch_exposure.py::test_formal_tier_with_garch_counts_the_four_candidate_vs_baseline_hypotheses.
@pytest.mark.skip(reason="RETIRED: premise changed by D7; see tests/test_verify_phase2_wave4r_garch_exposure.py")
def test_formal_tier_with_garch_adds_baselines_report_and_never_promotes(live):
    st, r = post(live, {**BODY, "n": 1000, "n_origins": 30, "tier": "formal"})
    assert st == 200 and {"random_walk", "ar_bic"} <= set(r["baselines"]) and r["report"]["candidates_compared"] == 1 and r["report"]["search_size"] == 1
    assert r["status"]["promotion_eligible"] is False and r["report"]["negative_results"]


@pytest.mark.parametrize("body", [{"garch": {"alpha": 0.1}}, {"model": "egarch"}, {"dist": "normal"}, {"methods": ["egarch"]}, {"methods": ["garch", "garch"]}, {"methods": ["garch", 3]}, {"methods": "garch"}, {"methods": []},
                                  {"n_paths": 10 ** 6}, {"metric": "bogus"}, {"tier": "x"}, {"horizon": 0}, {"n": 100}, {"seed": -1}])
def test_garch_bodies_with_params_or_bad_values_are_refused_with_400(live, body):
    st, r = post(live, {**BODY, **body})
    assert st == 400 and "error" in r


def test_error_states_are_clean_api_errors_not_tracebacks(live):
    st, r = post(live, {**BODY, "n": 900, "n_origins": 60})                                  # too little history for 60 origins after 600 learning days
    assert st == 400 and "too short" in r["error"].lower() or st == 400
    st, r = post(live, b'{"methods": ["garch"], "methods": ["garch"]}')
    assert st == 400 and "repeats" in r["error"]
    st, r = post(live, b"[]")
    assert st == 400


def test_garch_dgp_diagnostics_detect_arch_and_match_a_fresh_recomputation(live):
    from src.stats.timeseries import arch_lm
    st, r = post(live, {"dgp": "garch", "n": 1500, "seed": 2}, "/api/tsresearch/diagnostics")
    row = next(t for t in r["tests"] if t["test"].startswith("ARCH-LM"))
    ret = T.simulate("garch", 1500, 2, 0.0).r
    e = ret - ret.mean()
    e2 = e ** 2
    y = e2[5:]
    X = np.column_stack([np.ones(len(y))] + [e2[5 - j: len(e2) - j] for j in range(1, 6)])
    u = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    stat = len(y) * (1 - u @ u / ((y - y.mean()) ** 2).sum())
    assert st == 200 and row["statistic"] == pytest.approx(stat, rel=1e-9) and row["reject_5pct"] is True


# RETIRED in Wave 4d: the last assertion fixed the route set at three routes; the VAR, Johansen, VECM and BVAR routes were added (replacement: tests/test_ts_wave4d_exposure.py::test_route_inventory_after_wave4d).
@pytest.mark.skip(reason="RETIRED (Wave 4d): premise changed, the route set grew by four routes; see tests/test_ts_wave4d_exposure.py")
def test_inventory_of_what_the_api_and_card_expose_of_the_garch_family():
    """Honest inventory (a documentation test): through /api/tsresearch/* only the forecaster named 'garch' (GJR-GARCH, Student-t, zero mean, fixed window; its parameters are not user-settable) is reachable,
    scored by CRPS/QLIKE/pinball/squared-error on SIMULATED histories; the econometrics.garch API (EGARCH, TGARCH, Normal innovations, parameter table, news-impact curve, walk-forward volatility,
    econometrics.garch.qlike) is not routed anywhere in the web app."""
    assert "garch" in T.CANDIDATES and "egarch" not in T.CANDIDATES and METHODS["garch"].model == "gjr" and METHODS["garch"].dist == "t"
    assert "egarch" in METHODS                                                               # exists in the registry but is not a compare candidate
    import pathlib, re
    root = pathlib.Path(__file__).resolve().parents[1] / "src" / "webapp"
    hits = [p.name for p in list(root.glob("*.py")) + list((root / "static").glob("*.js")) if re.search(r"news_impact|walk_forward_volatility|econometrics\.garch|fit_garch", p.read_text(errors="ignore"))]
    assert hits == [] or all(h not in ("tsresearch_api.py", "ts_research.js") for h in hits), hits
    assert set(T.TsResearchApi().post_routes()) == {"/api/tsresearch/compare", "/api/tsresearch/causality", "/api/tsresearch/diagnostics"}


# ------------------------------------------------------------------------------------------------------------------------ browser (one test)
sync_api = pytest.importorskip("playwright.sync_api")
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_workspaces_browser import _page, _wait_until  # noqa: E402


def test_card_with_garch_selected_shows_the_payload_numbers_and_labels_and_reports_errors(browser, live):  # noqa: F811
    pg = _page(browser, live)
    pg.click("#tab-forecast")
    pg.wait_for_selector("[data-role=ts-research-card]", timeout=60000)
    card = "[data-role=ts-research-card]"
    pg.select_option(card + " select[data-key=dgp]", "garch")
    pg.select_option(card + " select[data-key=tier]", "exploratory")
    pg.fill(card + " input[data-key=horizon]", "5")
    for m in ("riskmetrics", "hull_white"):
        if pg.locator(f"{card} input[data-method={m}]").is_checked():
            pg.uncheck(f"{card} input[data-method={m}]")
    pg.check(f"{card} input[data-method=garch]")
    with pg.expect_response(lambda r: "/api/tsresearch/compare" in r.url, timeout=600000) as info:
        pg.click("[data-role=ts-run]")
    payload = info.value.json()
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('UNVALIDATED')", timeout=300.0)
    text = pg.locator("[data-role=ts-results]").text_content()
    assert payload["candidates"] == ["garch"] and "simulated" in text.lower() and "Evidence" in text and "UNVALIDATED" in text
    rows = pg.locator("[data-role=ts-results] table tr").all_text_contents()
    g = next(r for r in rows if r.startswith("garch"))
    shown = float(next(tok for tok in g.replace("candidate", " candidate ").split() if tok.replace(".", "", 1).replace("-", "", 1).replace("e", "", 1).isdigit() and "." in tok))
    assert shown == pytest.approx(payload["mean_loss"]["garch"], abs=6e-6) and "candidate" in g
    assert pg.locator("[data-role=ts-results]").evaluate("e => e.dataset.originClass") == "synthetic_simulation"
    pg.uncheck(f"{card} input[data-method=garch]")                                          # empty state: no candidate selected
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Could not run')", timeout=60.0)
    assert "distinct names" in pg.locator("[data-role=ts-results]").text_content()
