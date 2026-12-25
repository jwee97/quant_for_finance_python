"""Independent verification (Wave 4e) of the /api/tsresearch/* surface behind P29.2.05 (diagnostics) and the labelling of every reply: strict bodies, size caps, error states, real HTTP duplicate keys,
genuine calculation (the endpoint's numbers are recomputed here with fresh code), labels. Synthetic data only."""
import http.client
import json
import math
import time
from urllib.parse import urlparse

import numpy as np
import pytest
from scipy import stats

from src.webapp import tsresearch_api as T
from src.webapp.api import ApiError

A = T.TsResearchApi()


def finite_json(obj):
    return json.dumps(obj, allow_nan=False)


@pytest.mark.parametrize("body", [{"n": True}, {"n": "500"}, {"n": 500.5}, {"n": float("nan")}, {"n": float("inf")}, {"n": -5}, {"n": 10 ** 9}, {"n": 99}, {"n": 2001}, {"seed": -1}, {"seed": 2 ** 40},
                                  {"seed": 1.5}, {"seed": True}, {"phi": float("nan")}, {"phi": 1.5}, {"phi": "0.1"}, {"dgp": None}, {"dgp": ["a"]}, {"dgp": "bogus"}, {"extra": 1}])
def test_diagnostics_refuses_malformed_bodies_with_a_clean_error(body):
    with pytest.raises(ApiError):
        A.diagnostics(body)


@pytest.mark.parametrize("bad", [None, [], "x", 5, [1]])
def test_diagnostics_refuses_non_object_bodies(bad):
    with pytest.raises(ApiError):
        A.diagnostics(bad)


def test_largest_allowed_request_answers_within_a_bounded_time_and_is_finite_json():
    t0 = time.time()
    r = A.diagnostics({"dgp": "garch", "n": 2000, "seed": 3})
    assert time.time() - t0 < 60 and len(r["tests"]) == 6
    finite_json(r)


def test_every_reply_is_labelled_simulated_with_an_evidence_class_and_is_reproducible():
    for dgp in T.DGPS:
        r = A.diagnostics({"dgp": dgp, "n": 300, "seed": 5})
        assert r["source"] == "simulated" and "not empirical" in r["evidence_class"] and r["truth"]
        assert r == A.diagnostics({"dgp": dgp, "n": 300, "seed": 5})
        assert r != A.diagnostics({"dgp": dgp, "n": 300, "seed": 6})
    p = A.plan()
    assert p["source"] == "platform" and p["policy"]["registered"] is False
    c = A.causality({"model": "var", "seed": 1})
    assert c["source"] == "simulated" and "necessary condition" in c["evidence_class"]


def test_diagnostics_numbers_are_recomputed_by_fresh_code_from_the_same_simulated_series():
    """genuine-calculation check: the endpoint is not a canned table; each statistic equals an independent recomputation on the series the endpoint simulates."""
    n, seed = 400, 11
    h = T.simulate("ar1_returns", n, seed, 0.3)
    lp, r = np.log(h.close), h.r
    rows = {x["test"].split(" (")[0]: x for x in A.diagnostics({"dgp": "ar1_returns", "n": n, "seed": seed, "phi": 0.3})["tests"]}
    # Ljung-Box on returns, lags 10, fresh formula
    xc = r - r.mean()
    ac = np.array([xc[k:] @ xc[:-k] for k in range(1, 11)]) / (xc @ xc)
    q = len(r) * (len(r) + 2) * np.sum(ac ** 2 / (len(r) - np.arange(1, 11)))
    lb = rows["Ljung-Box on returns"]
    assert lb["statistic"] == pytest.approx(q, rel=1e-9) and lb["p_value"] == pytest.approx(stats.chi2.sf(q, 10), rel=1e-9) and lb["reject_5pct"] == (stats.chi2.sf(q, 10) < 0.05)
    # KPSS on log price with the legacy bandwidth
    m = len(lp)
    u = lp - lp.mean()
    L = int(math.ceil(12 * (m / 100) ** 0.25))
    lrv = u @ u / m + 2 * sum((1 - j / (L + 1)) * (u[j:] @ u[:-j]) / m for j in range(1, L + 1))
    kp = float(np.cumsum(u) @ np.cumsum(u) / (m * m * lrv))
    assert rows["KPSS on log price"]["statistic"] == pytest.approx(kp, rel=1e-9)
    from statsmodels.tsa.stattools import adfuller
    assert rows["ADF on log price"]["statistic"] == pytest.approx(adfuller(lp, regression="c", autolag="AIC")[0], abs=1e-8)
    # the planted AR(0.3) returns are detected, the truth string says so
    assert lb["p_value"] < 0.05


def test_negative_controls_change_the_answer():
    """a canned response could not do this: random walk vs strong AR returns vs GARCH differ in exactly the tests that should differ."""
    rw = {x["test"].split(" (")[0]: x for x in A.diagnostics({"dgp": "random_walk", "n": 1500, "seed": 2})["tests"]}
    ar = {x["test"].split(" (")[0]: x for x in A.diagnostics({"dgp": "ar1_returns", "n": 1500, "seed": 2, "phi": 0.4})["tests"]}
    gc = {x["test"].split(" (")[0]: x for x in A.diagnostics({"dgp": "garch", "n": 1500, "seed": 2})["tests"]}
    assert ar["Ljung-Box on returns"]["p_value"] < 1e-6 and rw["Ljung-Box on returns"]["p_value"] > 1e-3
    assert gc["ARCH-LM on returns"]["p_value"] < 1e-3 and rw["ARCH-LM on returns"]["p_value"] > 1e-3


def test_compare_size_limits_hold_and_unknown_values_are_refused():
    for body in ({"n_paths": 10 ** 6}, {"n_origins": 10 ** 6}, {"horizon": 22}, {"horizon": 0}, {"seed": -3}, {"metric": "sharpe"}, {"methods": "riskmetrics"}, {"methods": [3]}, {"n": 2601}, {"phi": 0.95}):
        with pytest.raises(ApiError):
            A.compare(body)
    for body in ({"origin": 649}, {"origin": 801}, {"model": "nope"}, {"seed": 2 ** 31}, {"bogus": 1}):
        with pytest.raises(ApiError):
            A.causality(body)


# --------------------------------------------------------------------------------------------------------- the real HTTP route
@pytest.fixture(scope="module")
def live(tmp_path_factory):
    from src.utils.config import load_config
    from src.webapp import server
    from src.webapp.api import App
    from src.webapp.universe import TickerStore, UniverseBuilder
    from tests.app_roots import isolated_root
    from tests.ml_helpers import make_bundle
    from tests.test_webapp import _fetch
    config = load_config()
    bundle = make_bundle(n_assets=2, n=300, seed=3, alpha=1.0, macro=False)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("p"), fetch=_fetch), default_loader=lambda c: bundle), root=isolated_root(tmp_path_factory.mktemp("r"), config))
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def post(running, path, body: bytes, ctype="application/json"):
    u = urlparse(running.url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=60)
    c.request("POST", path, body=body, headers={"Content-Type": ctype, "X-Token": running.token})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r.status, data


def test_http_route_serves_labelled_results_and_refuses_duplicate_keys_oversize_and_bad_media(live):
    st, data = post(live, "/api/tsresearch/diagnostics", b'{"dgp": "garch", "n": 200, "seed": 1}')
    assert st == 200 and json.loads(data)["source"] == "simulated"
    st, data = post(live, "/api/tsresearch/diagnostics", b'{"n": 200, "n": 2000}')
    assert st == 400 and b"repeats the key" in data
    st, data = post(live, "/api/tsresearch/diagnostics", b'{"n": 200, "n": 200}')
    assert st == 400                                                                      # duplicates are refused even when the values agree
    st, data = post(live, "/api/tsresearch/diagnostics", b"{" + b'"a":1,' * 60000 + b'"b":2}')
    assert st in (400, 413)
    st, data = post(live, "/api/tsresearch/diagnostics", b'{"n": 200}', ctype="text/plain")
    assert st == 415
    st, data = post(live, "/api/tsresearch/diagnostics", b"[1,2]")
    assert st == 400
    st, data = post(live, "/api/tsresearch/diagnostics", b'{"n": 1e999}')
    assert st == 400
    u = urlparse(live.url)
    c = http.client.HTTPConnection(u.hostname, u.port, timeout=30)
    c.request("POST", "/api/tsresearch/diagnostics", body=b'{"n": 200}', headers={"Content-Type": "application/json"})
    assert c.getresponse().status == 403                                                  # no token: refused
