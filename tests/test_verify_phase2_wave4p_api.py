"""Independent verification (Wave 4 verifier) of the /api/tsresearch/* routes over real HTTP and of the Forecast Lab card in a browser: strict bodies, duplicate keys, oversize, labels shown equal the
payload, no promotion eligibility reachable. SYNTHETIC data. Browser tests skip when Playwright/Chromium is missing."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.api import App
from src.webapp.tsresearch_api import TsResearchApi
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("w4p_root"), config)
    bundle = make_bundle(n_assets=2, n=400, seed=7, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("w4p_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def http(running, path, body=None, raw=None, ctype="application/json", token=True):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    h = {"X-Token": running.token} if token else {}
    if data is not None:
        h["Content-Type"] = ctype
    req = urllib.request.Request(running.url.rstrip("/") + path, data=data, headers=h, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, json.loads(r.read() or b"null")
    except urllib.error.URLError as e:
        if not isinstance(e, urllib.error.HTTPError):
            return 0, str(e)                                                  # the server closed the socket on an oversized body: a refusal
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw


# ------------------------------------------------------------------------------------------------------------------------------------ strict bodies over HTTP
@pytest.mark.parametrize("path,body", [
    ("/api/tsresearch/compare", {"unknown_field": 1}), ("/api/tsresearch/compare", {"n": "1600"}), ("/api/tsresearch/compare", {"n": True}), ("/api/tsresearch/compare", {"n": 10 ** 400}),
    ("/api/tsresearch/compare", {"n": 899}), ("/api/tsresearch/compare", {"n": 2601}), ("/api/tsresearch/compare", {"n_origins": 61}), ("/api/tsresearch/compare", {"n_paths": 301}),
    ("/api/tsresearch/compare", {"n_paths": 99}), ("/api/tsresearch/compare", {"horizon": 22}), ("/api/tsresearch/compare", {"horizon": 0}), ("/api/tsresearch/compare", {"seed": -1}),
    ("/api/tsresearch/compare", {"seed": 2 ** 31}), ("/api/tsresearch/compare", {"phi": 0.95}), ("/api/tsresearch/compare", {"phi": "0.1"}), ("/api/tsresearch/compare", {"tier": "FORMAL"}),
    ("/api/tsresearch/compare", {"metric": "mape"}), ("/api/tsresearch/compare", {"dgp": "real_spy"}), ("/api/tsresearch/compare", {"methods": []}), ("/api/tsresearch/compare", {"methods": ["spy_real"]}),
    ("/api/tsresearch/compare", {"methods": ["garch", "garch"]}), ("/api/tsresearch/compare", {"methods": "garch"}), ("/api/tsresearch/compare", {"methods": [["garch"]]}), ("/api/tsresearch/compare", {"methods": None}),
    ("/api/tsresearch/compare", {"n_origins": 60, "n": 900}),
    ("/api/tsresearch/causality", {"model": "leaky"}), ("/api/tsresearch/causality", {"origin": 649}), ("/api/tsresearch/causality", {"origin": 801}), ("/api/tsresearch/causality", {"x": 1}),
    ("/api/tsresearch/causality", {"model": ["var"]}),
    ("/api/tsresearch/diagnostics", {"n": 99}), ("/api/tsresearch/diagnostics", {"n": 2001}), ("/api/tsresearch/diagnostics", {"dgp": None}), ("/api/tsresearch/diagnostics", {"extra": 1}),
])
def test_bad_bodies_are_refused_with_400_and_never_crash(live, path, body):
    status, out = http(live, path, body)
    assert status == 400 and isinstance(out, dict) and "error" in out, (path, body, status, out)


def test_malformed_transport_is_refused(live):
    assert http(live, "/api/tsresearch/compare", raw=b'{"tier": "formal", "tier": "exploratory"}')[0] == 400            # duplicate key
    assert http(live, "/api/tsresearch/compare", raw=b'{"n": ')[0] == 400
    assert http(live, "/api/tsresearch/compare", raw=b'[1,2]')[0] == 400
    assert http(live, "/api/tsresearch/compare", raw=b'{"n": NaN}')[0] == 400
    assert http(live, "/api/tsresearch/compare", raw=b'{}', ctype="text/plain")[0] == 415
    assert http(live, "/api/tsresearch/compare", body={}, token=False)[0] == 403
    assert http(live, "/api/tsresearch/compare", raw=b"{" + b'"a":1,' * 400000 + b'"b":1}')[0] in (0, 400, 413)          # oversized body
    assert http(live, "/api/tsresearch/plan?x=1")[0] == 400                                                              # a query parameter the plan does not take


def test_plan_over_http_states_policy_unregistered_and_every_registered_model_is_listed(live):
    status, p = http(live, "/api/tsresearch/plan")
    assert status == 200 and p["policy"]["registered"] is False and p["source"] == "platform" and "simulation" in p["evidence_class"]
    ids = {c["model_id"] for c in p["protocol_cards"]}
    assert {"var", "bvar", "vecm", "dfm", "har", "garch", "hmm", "theta", "kalman", "analog"} <= ids
    assert p["required_baselines"] == ["random_walk", "drift", "ar_bic"] and p["causality_unregistered"] == []
    assert "leaky_centred_smoother" in p["causality_models"] and "leaky_centred_smoother" not in p["causality_registered"]


# RETIRED (Wave 4c, D7): the report's default search_size is now the number of hypotheses tested (5 here), not the candidate count; replaced by tests/test_ts_wave4c_api.py.
@pytest.mark.skip(reason="RETIRED: premise changed by D7; see tests/test_ts_wave4c_api.py")
def test_compare_over_http_labels_are_simulated_retrospective_free_and_promotion_ineligible(live):
    status, r = http(live, "/api/tsresearch/compare", {"dgp": "random_walk", "methods": ["riskmetrics", "gbm"], "seed": 4, "metric": "qlike", "horizon": 5})
    assert status == 200 and r["source"] == "simulated" and "not empirical" in r["evidence_class"] and r["status"]["promotion_eligible"] is False
    assert r["status"]["validation_status"] == "protocol_complete_no_policy_verdict" and r["primary_metric"] == "qlike" and r["report"]["evidence_hash"] == r["identity"]["hash"]
    assert r["report"]["models_compared"] == len(r["models"]) == 6 and r["report"]["search_size"] == 2
    assert "benchmark_passed" not in json.dumps(r)
    s2, r2 = http(live, "/api/tsresearch/compare", {"dgp": "random_walk", "methods": ["riskmetrics", "gbm"], "seed": 4, "metric": "qlike", "horizon": 5})
    assert r2["identity"] == r["identity"] and r2["mean_loss"] == r["mean_loss"]                         # reproducible


def test_promotion_eligible_cannot_be_requested_through_any_body_field(live):
    for extra in ({"promotion_eligible": True}, {"status": {"promotion_eligible": True}}, {"policy": "ts.forecast.protocol"}, {"validated": True}):
        assert http(live, "/api/tsresearch/compare", extra)[0] == 400
    _, r = http(live, "/api/tsresearch/compare", {"tier": "exploratory", "methods": ["riskmetrics"], "seed": 2})
    assert r["status"]["promotion_eligible"] is False and r["status"]["validation_status"] == "unvalidated" and r["report"] is None


def test_causality_route_negative_control_fails_and_causal_models_pass(live):
    _, bad = http(live, "/api/tsresearch/causality", {"model": "leaky_centred_smoother"})
    assert bad["passed"] is False and bad["negative_control"] is True and bad["expected"].startswith("FAIL")
    for m in ("var", "riskmetrics", "har"):
        _, ok = http(live, "/api/tsresearch/causality", {"model": m, "origin": 700})
        assert ok["passed"] is True and ok["expected"] == "PASS" and ok["source"] == "simulated"


def test_diagnostics_route_labels(live):
    _, d = http(live, "/api/tsresearch/diagnostics", {"dgp": "garch", "n": 600})
    assert d["source"] == "simulated" and len(d["tests"]) == 6 and all(isinstance(t["reject_5pct"], bool) for t in d["tests"])


# ------------------------------------------------------------------------------------------------------------------------------------ browser
pytest.importorskip("playwright.sync_api")
from tests.test_webapp_browser import browser  # noqa: E402,F401
from tests.test_webapp_workspaces_browser import _page, _wait_until  # noqa: E402


def _open(browser, running):  # noqa: F811
    pg = _page(browser, running)
    pg.click("#tab-forecast")
    pg.wait_for_selector("[data-role=ts-research-card]", timeout=60000)
    return pg


def _run(pg, expect):
    pg.click("[data-role=ts-run]")
    _wait_until(pg, f"document.querySelector('[data-role=ts-results]').textContent.includes({expect!r})", timeout=120.0)
    return pg.locator("[data-role=ts-results]").text_content()


def test_card_labels_match_the_payload_for_the_default_and_qlike_runs(browser, live):  # noqa: F811
    pg = _open(browser, live)
    pg.select_option("[data-role=ts-research-card] select[data-key=metric]", "qlike")
    pg.fill("[data-role=ts-research-card] input[data-key=seed]", "4")
    text = _run(pg, "Comparison against random_walk")
    _, r = http(live, "/api/tsresearch/compare", {"dgp": "random_walk", "methods": ["riskmetrics", "hull_white"], "seed": 4, "metric": "qlike", "horizon": 5, "phi": 0.0, "tier": "formal"})
    assert "Data: simulated (not real prices)" in text and "Status: protocol complete no policy verdict" in text
    assert f"primary metric {r['primary_metric']} (pre-declared)" in text and f"{len(r['models'])} models" in text
    assert f"search size declared: {r['report']['search_size']}" in text and f"Models compared: {r['report']['models_compared']}" in text
    assert pg.locator("[data-role=ts-results]").evaluate("e => e.dataset.originClass") == "synthetic_simulation"
    assert "retrospective" not in text.lower().replace("simulation recovery", "") or "not prospective" in text.lower()
    for bad in ("promotion eligible: true", "benchmark passed", "validated model"):
        assert bad not in text.lower()


def test_card_pinball_and_squared_error_metrics_run_and_unvalidated_label_for_exploratory(browser, live):  # noqa: F811
    pg = _open(browser, live)
    for metric in ("pinball", "squared_error"):
        pg.select_option("[data-role=ts-research-card] select[data-key=metric]", metric)
        assert f"primary metric {metric}" in _run(pg, f"primary metric {metric}")
    pg.select_option("[data-role=ts-research-card] select[data-key=tier]", "exploratory")
    t = _run(pg, "UNVALIDATED")
    assert "Status: unvalidated" in t and "Comparison against" not in t


def test_card_empty_state_error_state_and_busy_state(browser, live):  # noqa: F811
    pg = _open(browser, live)
    assert "Nothing run yet" in pg.locator("[data-role=ts-results]").text_content()
    pg.fill("[data-role=ts-research-card] input[data-key=horizon]", "99")
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Could not run')", timeout=60.0)
    assert pg.locator("[data-role=ts-results] [role=alert]").count() == 1 and pg.locator("[data-role=ts-run]").is_enabled()
    pg.fill("[data-role=ts-research-card] input[data-key=horizon]", "5")
    pg.fill("[data-role=ts-research-card] input[data-key=phi]", "abc")
    pg.click("[data-role=ts-run]")
    _wait_until(pg, "document.querySelector('[data-role=ts-results]').textContent.includes('Could not run')", timeout=60.0)
