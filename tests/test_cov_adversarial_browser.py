"""Browser verification of the Covariance research card by the independent verifier: every control must change the request the card sends (the request bodies are captured with Playwright and answered with a stub
400, which also exercises the error state), and the failure / empty states must render. One test runs against the real server. Skipped when Playwright or Chromium is missing."""

from __future__ import annotations

import json

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_browser import browser  # noqa: F401  (the module's Chromium fixture)
from tests.test_webapp_workspaces_browser import _page, _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
CARD = "[data-role=cov-card]"


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("covadv_root"), config)
    bundle = make_bundle(n_assets=4, n=1500, seed=5, alpha=0.5, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("covadv_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def _open(browser, running, stub=True):  # noqa: F811
    pg = _page(browser, running)
    pg.sent = []

    def handler(route, request):
        if request.method == "POST" and "/api/covariance/" in request.url:
            pg.sent.append((request.url.rsplit("/", 1)[1], json.loads(request.post_data or "{}")))
            route.fulfill(status=400, content_type="application/json", body=json.dumps({"error": "stub refusal"}))
        else:
            route.continue_()

    if stub:
        pg.route("**/api/covariance/*", handler)
    pg.click("#tab-universe")
    pg.wait_for_selector(f"{CARD} [data-role=cov-form]", timeout=60000)
    return pg


def _tab(pg, key):
    pg.click(f"{CARD} button[data-tab={key}]")
    pg.wait_for_selector(f"{CARD} [data-role=cov-run]")


def _send(pg):
    """Click Run and return the body of the request the card sent (retrying the click: the card redraws after each answer, and a click that lands on the replaced button is lost)."""
    import time

    n = len(pg.sent)
    for _attempt in range(4):
        _wait_until(pg, "!document.querySelector('[data-role=cov-run]').disabled", 20)
        pg.click(f"{CARD} [data-role=cov-run]")
        for _ in range(40):
            if len(pg.sent) > n:
                break
            time.sleep(0.1)
        if len(pg.sent) > n:
            pg.wait_for_selector(f"{CARD} .banner.err", timeout=20000)
            return pg.sent[-1][1]
    raise AssertionError("no request was sent; the card said: " + (pg.locator(f"{CARD} .banner.err").first.text_content() if pg.locator(f"{CARD} .banner.err").count() else pg.locator(f"{CARD} [data-role=cov-status]").text_content()))


def _set(pg, key, value):
    pg.fill(f"{CARD} [data-key={key}]", str(value))


def test_estimator_tab_every_control_changes_the_request(browser, live):  # noqa: F811
    pg = _open(browser, live)
    body = _send(pg)
    assert pg.sent[-1][0] == "estimate" and body["source"] == "simulated" and body["n_obs"] == 750 and body["n_assets"] == 20 and body["seed"] == 0 and body["sparse_pairs"] is False
    for key, val, expect in (("n_obs", 321, 321), ("n_assets", 17, 17), ("n_factors", 2, 2), ("seed", 9, 9)):
        _set(pg, key, val)
        assert _send(pg)[key] == expect, key
    pg.select_option(f"{CARD} select[data-key=tails]", "student")
    _set(pg, "nu", 7.5)
    b = _send(pg)
    assert b["tails"] == "student" and b["nu"] == 7.5
    pg.check(f"{CARD} input[data-key=sparse_pairs]")
    assert _send(pg)["sparse_pairs"] is True
    _set(pg, "window", 150)
    assert _send(pg)["window"] == 150
    pg.select_option(f"{CARD} select[data-key=method]", "tyler")
    pg.select_option(f"{CARD} select[data-key=center]", "mean")
    pg.select_option(f"{CARD} select[data-key=scale]", "median")
    b = _send(pg)
    assert b["method"] == "tyler" and b["params"] == {"center": "mean", "scale": "median"}
    pg.select_option(f"{CARD} select[data-key=method]", "huber")
    _set(pg, "c2_quantile", 0.8)
    b = _send(pg)
    assert b["method"] == "huber" and b["params"]["c2_quantile"] == 0.8                    # (the stale tyler parameters are also sent: see the xfail test below)
    assert "stub refusal" in pg.locator(f"{CARD} .banner.err").text_content() and not pg.locator(f"{CARD} [data-role=cov-source]").count()
    pg.close()


def test_data_source_controls_change_the_request(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option(f"{CARD} select[data-key=source]", "platform")
    _set(pg, "tickers", "aaa, bbb")
    _set(pg, "rows", 640)
    b = _send(pg)
    assert b["source"] == "platform" and b["tickers"] == ["aaa", "bbb"] and b["rows"] == 640
    pg.select_option(f"{CARD} select[data-key=source]", "user")
    rows = "x1 x2\n" + "\n".join(f"{0.01 * (i % 5):.4f}, {0.01 * (i % 3):.4f}" for i in range(40))
    pg.fill(f"{CARD} textarea[data-key=text]", rows)
    b = _send(pg)
    assert b["source"] == "user" and len(b["returns"]) == 40 and b["columns"] == ["x1", "x2"] and b["returns"][1] == [0.01, 0.01]
    pg.fill(f"{CARD} textarea[data-key=text]", "0.1 0.2\n0.2 abc")
    pg.click(f"{CARD} [data-role=cov-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=20000)
    assert "not a number" in pg.locator(f"{CARD} .banner.err").text_content()
    pg.fill(f"{CARD} textarea[data-key=text]", "")
    pg.click(f"{CARD} [data-role=cov-run]")
    _wait_until(pg, "document.querySelector('[data-role=cov-results]').textContent.includes('at least 30 rows')", 20)
    pg.close()


def test_compare_study_and_geometry_controls_change_the_request(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "compare")
    boxes = pg.locator(f"{CARD} [data-key=methods] input[type=checkbox]")
    assert boxes.count() >= 20
    for i in range(boxes.count()):
        boxes.nth(i).uncheck()
    pg.click(f"{CARD} [data-role=cov-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=10000)
    assert "Choose at least one estimator" in pg.locator(f"{CARD} .banner.err").text_content() and not pg.sent             # empty state refused client-side
    for m in ("sample", "tyler", "rmt_clipping"):
        pg.check(f"{CARD} [data-key=methods] input[value={m}]")
    _set(pg, "window", 130)
    _set(pg, "step", 30)
    _set(pg, "max_dates", 7)
    _set(pg, "perturb", 2)
    pg.check(f"{CARD} input[data-key=long_only]")
    b = _send(pg)
    assert pg.sent[-1][0] == "compare" and sorted(b["methods"]) == ["rmt_clipping", "sample", "tyler"]
    assert (b["window"], b["step"], b["max_dates"], b["perturb"], b["long_only"]) == (130, 30, 7, 2, True)
    pg.select_option(f"{CARD} select[data-key=baseline]", "tyler")
    assert _send(pg)["baseline"] == "tyler"
    _tab(pg, "study")
    boxes = pg.locator(f"{CARD} [data-key=methods] input[type=checkbox]")
    for i in range(boxes.count()):
        boxes.nth(i).uncheck()
    pg.check(f"{CARD} [data-key=methods] input[value=poet]")
    _set(pg, "n_assets", 25)
    _set(pg, "n_obs", 90)
    _set(pg, "n_rep", 5)
    pg.select_option(f"{CARD} select[data-key=tails]", "student")
    b = _send(pg)
    assert pg.sent[-1][0] == "study" and b == {"methods": ["poet"], "n_assets": 25, "n_obs": 90, "n_rep": 5, "tails": "student", "sparse_pairs": False}
    _tab(pg, "geometry")
    boxes = pg.locator(f"{CARD} [data-key=methods] input[type=checkbox]")
    for i in range(boxes.count()):
        boxes.nth(i).uncheck()
    pg.click(f"{CARD} [data-role=cov-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=10000)
    assert "at least two" in pg.locator(f"{CARD} .banner.err").text_content()
    for m in ("sample", "tyler", "huber"):
        pg.check(f"{CARD} [data-key=methods] input[value={m}]")
    pg.close()


def test_mixture_dependence_and_realised_controls_change_the_request(browser, live):  # noqa: F811
    pg = _open(browser, live)
    _tab(pg, "mixture")
    pg.fill(f"{CARD} textarea[data-key=probs]", "")
    pg.click(f"{CARD} [data-role=cov-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=10000)
    assert "regime probabilities" in pg.locator(f"{CARD} .banner.err").text_content()
    pg.fill(f"{CARD} textarea[data-key=probs]", "0.2 0.8\n0.9 0.1")
    pg.select_option(f"{CARD} select[data-key=kind]", "affine_invariant")
    b = _send(pg)
    assert pg.sent[-1][0] == "mixture" and b["probabilities"] == [[0.2, 0.8], [0.9, 0.1]] and b["kind"] == "affine_invariant"
    _tab(pg, "dependence")
    pg.fill(f"{CARD} input[data-key=pair]", "S3, S5")
    _set(pg, "window", 350)
    _set(pg, "step", 40)
    _set(pg, "q", 0.1)
    _set(pg, "min_train", 600)
    pg.uncheck(f"{CARD} input[data-key=evaluate]")
    b = _send(pg)
    assert pg.sent[-1][0] == "dependence" and b["pair"] == ["S3", "S5"] and (b["window"], b["step"], b["q"], b["min_train"], b["evaluate"]) == (350, 40, 0.1, 600, False)
    _tab(pg, "realised")
    _set(pg, "n", 1200)
    _set(pg, "n_days", 3)
    _set(pg, "noise_sd", 0.0005)
    _set(pg, "daily_vol", 0.02)
    _set(pg, "correlation", 0.3)
    pg.select_option(f"{CARD} select[data-key=kernel]", "bartlett")
    b = _send(pg)
    assert pg.sent[-1][0] == "realised" and b == {"simulate": True, "n": 1200, "n_days": 3, "noise_sd": 0.0005, "daily_vol": 0.02, "correlation": 0.3, "kernel": "bartlett"}
    pg.select_option(f"{CARD} select[data-key=simulate]", "false")
    pg.fill(f"{CARD} textarea[data-key=text]", "0.001 0.002\n0.002 0.001")
    pg.click(f"{CARD} [data-role=cov-run]")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=10000)
    assert "at least 60 intraday returns" in pg.locator(f"{CARD} .banner.err").text_content()
    pg.fill(f"{CARD} textarea[data-key=text]", "\n".join(f"{0.001 * (i % 4):.4f} {0.001 * (i % 3):.4f}" for i in range(80)))
    b = _send(pg)
    assert len(b["returns"]) == 80 and b["kernel"] == "bartlett" and "simulate" not in b
    pg.close()


def test_the_card_reports_an_unavailable_service_instead_of_hanging(browser, live):  # noqa: F811
    pg = _page(browser, live)
    pg.route("**/api/covariance/catalog", lambda route, request: route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "down"})))
    pg.click("#tab-universe")
    pg.wait_for_selector(f"{CARD} .banner.err", timeout=60000)
    assert "covariance service is not available" in pg.locator(f"{CARD} .banner.err").text_content()
    pg.close()


@pytest.mark.parametrize("kernel", ["quadratic_spectral", "bartlett"])
@pytest.mark.xfail(strict=True, reason="the realised tab's own QS / Bartlett options reach choose_bandwidth (Parzen only) and the server answers 500")
def test_realised_tab_runs_every_weight_function_it_offers_against_the_real_server(browser, live, kernel):  # noqa: F811
    pg = _open(browser, live, stub=False)
    _tab(pg, "realised")
    _set(pg, "n_days", 1)
    pg.select_option(f"{CARD} select[data-key=kernel]", kernel)
    pg.click(f"{CARD} [data-role=cov-run]")
    _wait_until(pg, "document.querySelector('[data-role=cov-results]').textContent.includes('Realised kernel') || !!document.querySelector('[data-role=cov-card] .banner.err')", 120)
    assert pg.locator(f"{CARD} .banner.err").count() == 0
    pg.close()


@pytest.mark.xfail(strict=True, reason="the estimator tab keeps the previous method's parameters (S.est.params is never cleared on a method change) and sends them: the server refuses 'huber has no parameter center'")
def test_switching_the_estimator_after_a_parameterised_one_still_runs_against_the_real_server(browser, live):  # noqa: F811
    pg = _open(browser, live, stub=False)
    pg.fill(f"{CARD} input[data-key=n_obs]", "300")
    pg.fill(f"{CARD} input[data-key=n_assets]", "12")
    pg.select_option(f"{CARD} select[data-key=method]", "tyler")               # renders tyler's parameter selects and stores their defaults
    pg.select_option(f"{CARD} select[data-key=method]", "huber")
    pg.click(f"{CARD} [data-role=cov-run]")
    _wait_until(pg, "document.querySelector('[data-role=cov-results]').textContent.includes('Validity of the matrix') || !!document.querySelector('[data-role=cov-card] .banner.err')", 120)
    assert pg.locator(f"{CARD} .banner.err").count() == 0, pg.locator(f"{CARD} .banner.err").text_content()
    pg.close()
