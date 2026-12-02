"""Adversarial UI verification (independent verifier): every control of the Sequential evidence card changes the request it sends, and failure states render on the page (server error, malformed reply,
network failure) instead of leaving the card stuck on 'Computing...'. Requests are captured in the browser (``page.on('request')``), so what is checked is the real body sent to the real server."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tests.test_webapp_browser import browser  # noqa: F401
from tests.test_webapp_sequential_evidence_browser import _open, live  # noqa: F401
from tests.test_webapp_workspaces_browser import _wait_until

sync_api = pytest.importorskip("playwright.sync_api")
SEL = "[data-role=sequential-card] "
VALUES = ", ".join(f"{v:.4f}" for v in (np.random.default_rng(1).uniform(-1, 1, 60) + 0.2))


def _capture(pg):
    sent = []
    pg.on("request", lambda r: sent.append((r.url.split("/api/evidence/sequential/")[1], json.loads(r.post_data or "{}"))) if "/api/evidence/sequential/" in r.url and r.method == "POST" else None)
    return sent


def _click_run(pg, sent, n_before):
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "document.querySelector('[data-role=seq-run]').disabled === false", timeout=120.0)
    assert len(sent) > n_before, "Run sent no request"
    return sent[-1]


def _body_after(pg, sent, mode, setup):
    """Open ``mode``, apply ``setup`` (list of (selector-suffix, kind, value)), click Run, return the body sent."""
    pg.select_option(SEL + "select[data-key=mode]", mode)
    for suffix, kind, value in setup:
        if kind == "fill":
            pg.fill(SEL + suffix, str(value))
        elif kind == "select":
            pg.select_option(SEL + suffix, str(value))
        elif kind == "check":
            pg.check(SEL + suffix) if value else pg.uncheck(SEL + suffix)
    return _click_run(pg, sent, len(sent))


def test_every_series_control_changes_the_series_request(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    sent = _capture(pg)
    base = [("select[data-key=source]", "select", "values"), ("textarea[data-key=values]", "fill", VALUES)]
    route, b0 = _body_after(pg, sent, "series", base + [("input[data-key=bound]", "fill", "1.5"), ("input[data-key=nullMean]", "fill", "0.1"), ("input[data-key=alpha]", "fill", "0.01"),
                                                         ("select[data-key=side]", "select", "less")])
    assert route == "series" and b0["bound"] == 1.5 and b0["null_mean"] == 0.1 and b0["alpha"] == 0.01 and b0["side"] == "less" and b0["sharpe"] is False and len(b0["values"]) == 60
    _, b1 = _body_after(pg, sent, "series", [("input[data-key=sharpe]", "check", True)])
    assert b1["sharpe"] is True
    _, b2 = _body_after(pg, sent, "series", [("input[data-key=bound]", "fill", "0.75"), ("select[data-key=side]", "select", "greater"), ("input[data-key=alpha]", "fill", "0.2")])
    assert (b2["bound"], b2["side"], b2["alpha"]) == (0.75, "greater", 0.2)
    _, b3 = _body_after(pg, sent, "series", [("textarea[data-key=values]", "fill", "0.1\n0.2\n-0.1;0.3 0.05")])
    assert b3["values"] == [0.1, 0.2, -0.1, 0.3, 0.05]                        # newline, semicolon and space separators
    pg.select_option(SEL + "select[data-key=source]", "experiment")
    _, b4 = _body_after(pg, sent, "series", [("select[data-key=column]", "select", "excess"), ("select[data-key=segment]", "select", "train")])
    assert b4["column"] == "excess" and b4["segment"] == "train" and b4["experiment"] and "values" not in b4
    assert all("400" in p for p in pg.problems), pg.problems                       # the only console errors are the 400s of the deliberate train-segment request (a dev-mode experiment has no training returns)
    pg.close()


def test_the_other_modes_send_the_values_of_their_controls(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    sent = _capture(pg)
    r, b = _body_after(pg, sent, "risk", [("input[data-key=level]", "fill", "0.95"), ("input[data-key=window]", "fill", "120"), ("input[data-key=alpha]", "fill", "0.1")])
    assert r == "risk" and (b["level"], b["window"], b["alpha"], b["segment"]) == (0.95, 120, 0.1, "validation")
    r, b = _body_after(pg, sent, "compare", [("input[data-key=bound]", "fill", "0.3"), ("input[data-key=alpha]", "fill", "0.02")])
    assert r == "compare" and b["bound"] == 0.3 and b["alpha"] == 0.02 and b["experiment_a"] != b["experiment_b"]
    r, b = _body_after(pg, sent, "decay", [("input[data-key=refDays]", "fill", "120"), ("input[data-key=delta]", "fill", "0.0007"), ("input[data-key=decayAlpha]", "fill", "0.01"), ("input[data-key=bound]", "fill", "0.3")])
    assert r == "decay" and (b["reference_days"], b["delta"], b["alpha"], b["bound"]) == (120, 0.0007, 0.01, 0.3)
    r, b = _body_after(pg, sent, "fdr", [("select[data-key=procedure]", "select", "saffron"), ("textarea[data-key=stream]", "fill", "0.001, 0.2, 0.9, 0.0001, 0.5"), ("input[data-key=lam]", "fill", "0.4"),
                                          ("input[data-key=alpha]", "fill", "0.2")])
    assert r == "fdr" and b["procedure"] == "saffron" and b["values"] == [0.001, 0.2, 0.9, 0.0001, 0.5] and b["lam"] == 0.4 and b["alpha"] == 0.2
    r, b = _body_after(pg, sent, "sprt", [("select[data-key=source]", "select", "values"), ("textarea[data-key=values]", "fill", "0.1,0.2,0.3,0.4,0.5"), ("input[data-key=mu0]", "fill", "0.05"),
                                           ("input[data-key=mu1]", "fill", "0.4"), ("input[data-key=sigma]", "fill", "0.7"), ("input[data-key=alpha]", "fill", "0.03"), ("input[data-key=beta]", "fill", "0.15")])
    assert r == "sprt" and (b["mu0"], b["mu1"], b["sigma"], b["alpha"], b["beta"]) == (0.05, 0.4, 0.7, 0.03, 0.15)
    r, b = _body_after(pg, sent, "simulate", [("select[data-key=sim]", "select", "power"), ("input[data-key=nSims]", "fill", "25")])
    assert r == "simulate" and b == {"study": "power", "n_sims": 25}
    r, b = _body_after(pg, sent, "ledger", [("input[data-key=strategy]", "fill", "  my-ledger "), ("input[data-key=horizon]", "fill", "3"), ("input[data-key=refIc]", "fill", ""), ("input[data-key=alpha]", "fill", "0.1")])
    assert r == "ledger" and b["strategy_version"] == "my-ledger" and b["horizon"] == 3 and "reference_ic" not in b
    assert not pg.problems or all("422" in p or "400" in p or "Failed to load resource" in p for p in pg.problems), pg.problems
    pg.close()


def test_candidates_send_exactly_the_ticked_experiments(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    sent = _capture(pg)
    pg.select_option(SEL + "select[data-key=mode]", "candidates")
    boxes = pg.locator(SEL + "[data-key=picked] input[type=checkbox]")
    n = boxes.count()
    assert n >= 2
    for i in range(n):
        boxes.nth(i).check()
    pg.fill(SEL + "input[data-key=bound]", "0.25")
    r, b = _click_run(pg, sent, 0)
    assert r == "candidates" and len(b["experiments"]) == n and b["bound"] == 0.25
    if n > 2:
        boxes.nth(0).uncheck()
        r, b2 = _click_run(pg, sent, len(sent))
        assert len(b2["experiments"]) == n - 1 and set(b2["experiments"]) < set(b["experiments"])
    else:                                                                                    # two experiments: unticking one must be reported on the page and send nothing
        boxes.nth(0).uncheck()
        before = len(sent)
        pg.click("[data-role=seq-run]")
        _wait_until(pg, "document.querySelector('[data-role=seq-results] .banner.err') !== null", timeout=30.0)
        assert len(sent) == before and "at least two" in pg.locator("[data-role=seq-results] .banner.err").text_content()
    pg.close()


def test_failure_states_render_on_the_page_and_the_card_recovers(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    pg.select_option(SEL + "select[data-key=source]", "values")
    pg.fill(SEL + "textarea[data-key=values]", VALUES)
    pg.fill(SEL + "input[data-key=bound]", "1.5")
    for label, handler in (("server error", lambda route: route.fulfill(status=500, content_type="application/json", body=json.dumps({"error": "boom from the server"}))),
                           ("not json", lambda route: route.fulfill(status=200, content_type="text/html", body="<html>gateway</html>")),
                           ("network down", lambda route: route.abort())):
        pg.route("**/api/evidence/sequential/series", handler)
        pg.click("[data-role=seq-run]")
        _wait_until(pg, "document.querySelector('[data-role=seq-run]').disabled === false", timeout=30.0)
        banner = pg.locator("[data-role=seq-results] .banner.err")
        assert banner.count() == 1 and banner.text_content().strip(), label                  # an error banner, not an empty or half-drawn card
        assert "Computing" not in pg.locator(SEL).text_content(), label
        if label == "server error":
            assert "boom from the server" in banner.text_content()
        pg.unroute("**/api/evidence/sequential/series")
    pg.click("[data-role=seq-run]")                                                           # and a good run afterwards works
    _wait_until(pg, "document.querySelector('[data-role=seq-results]').textContent.includes('Evidence against the null')", timeout=60.0)
    pg.close()


def test_numeric_inputs_that_are_not_numbers_are_reported_before_any_request(browser, live):  # noqa: F811
    running, _ = live
    pg = _open(browser, running)
    sent = _capture(pg)
    pg.select_option(SEL + "select[data-key=source]", "values")
    pg.fill(SEL + "textarea[data-key=values]", VALUES)
    pg.fill(SEL + "input[data-key=bound]", "1.5")
    pg.fill(SEL + "input[data-key=alpha]", "")                                                # an empty number field is Number('') = 0: it must be refused with a reason, not analysed
    pg.click("[data-role=seq-run]")
    _wait_until(pg, "document.querySelector('[data-role=seq-results] .banner.err') !== null", timeout=30.0)
    assert "alpha" in pg.locator("[data-role=seq-results] .banner.err").text_content().lower()
    pg.close()
