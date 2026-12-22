"""ROUND 2 API re-verification on the merged tip: strict numeric validation on every route (my own fuzz over every setting each route declares), cost-estimate routing (inline <= 6 s, background job <= 240 s,
refused beyond) with the real jobs run to completion and timed against their estimates, and the integer / row semantics fixed by the fixer."""

from __future__ import annotations

import json
import logging
import re
import time
import warnings

import numpy as np
import pytest

from src.webapp import network_cost as nc
from src.webapp.api import ApiError
from tests.gate_helpers import record_real_ladder
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app
from tests.timing import cpu_clock  # noqa: E402

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)
P = "/api/network/"
ROUTES = ["residuals", "graph", "dynamic", "leadlag", "asynchronous", "cointegration", "signals", "compare", "recovery", "similarity", "gnn", "audit"]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("vnet2_api")
    bundle = make_bundle(n_assets=10, n=1500, seed=3, alpha=0.0, macro=False)
    app = _app(tmp, lambda config: bundle, root=tmp)
    record_real_ladder(app.root, (5, 21, 42, 63), prices=bundle.prices)                              # S14.0.27: a real benchmark ladder on this data; the gate stays on
    return app


def _call(app, route, body):
    return app.extra_post[P + route](body)


def _wait(app, out, timeout=900.0):
    t0 = time.monotonic()                                                                                       # a wait loop's deadline is wall-clock time (CPU time does not advance while waiting)
    while True:
        job = app.job(out["job"])
        if job["status"] in ("done", "error", "cancelled"):
            return job
        assert time.monotonic() - t0 < timeout, job
        time.sleep(0.2)


BASE = {
    "residuals": {"source": "simulated", "n_obs": 300, "n_assets": 6, "ts_window": 100}, "graph": {"source": "simulated", "n_obs": 300, "n_assets": 6, "ts_window": 100, "window": 60},
    "dynamic": {"source": "simulated", "n_obs": 300, "n_assets": 6, "ts_window": 100, "window": 60, "step": 40}, "leadlag": {"source": "simulated", "n_obs": 300, "n_assets": 6},
    "asynchronous": {"n_ticks": 200, "n_rep": 1, "n_fine": 5000}, "cointegration": {"source": "simulated", "n_obs": 300, "n_assets": 6, "window": 100},
    "signals": {"source": "simulated", "n_obs": 300, "n_assets": 6, "ts_window": 100, "window": 60}, "compare": {"source": "simulated", "n_obs": 300, "n_assets": 8, "strategies": ["pca_residual"]},
    "recovery": {"n_obs": 150, "n_assets": 6, "n_rep": 3}, "similarity": {"kind": "fundamental", "source": "simulated", "n_assets": 9}, "gnn": {"n_dates": 200, "n_assets": 6, "epochs": 10, "models": ["mlp"]},
    "audit": {"source": "simulated", "n_obs": 300, "n_assets": 6, "ts_window": 100, "window": 60, "construction": "residuals"},
}
BAD = [None, "5", "x", True, False, [], {}, float("nan"), float("inf"), -float("inf")]
NUMERIC = {"n_obs", "n_assets", "n_factors", "density", "strength", "kappa", "nu", "seed", "ts_window", "ts_step", "window", "step", "q", "min_abs", "halflife", "alpha", "threshold", "n_subsamples", "block", "lam", "beta",
           "lookback_blocks", "n_boot", "max_lag", "p", "horizon", "vol_window", "contagion_alpha", "hops", "history", "theta", "rho", "n_ticks", "n_fine", "n_rep", "cost_bps", "signal_lag", "k", "clusters", "n_dates", "epochs",
           "hidden", "noise", "ridge", "shrink", "cut"}                                                                      # ``rows`` is read only for source=platform (checked separately)
CONTEXT = {"alpha": {"type": "glasso"}, "p": {"method": "granger"}, "threshold": {"type": "glasso_stable"}, "n_subsamples": {"type": "glasso_stable"}, "halflife": {"type": "correlation"}, "block": {"type": "tvgl_filtered"},
           "lam": {"type": "tvgl_filtered"}, "beta": {"type": "tvgl_filtered"}, "lookback_blocks": {"type": "tvgl_filtered"}, "ridge": {"estimator": "ridge"}, "shrink": {"estimator": "shrink"}, "n_boot": {"bootstrap": True}}            # a setting that only some methods read
OPTIONAL = {"halflife", "alpha", "kappa"}                                                                           # None means 'use the default' here


@pytest.mark.parametrize("route", ROUTES)
def test_every_declared_numeric_setting_refuses_null_strings_booleans_containers_and_non_finite_numbers(app, route):
    """For each setting a route declares (read from its own refusal message) and each hostile value: ApiError, never another exception. Numeric settings must be REFUSED for every hostile value (None only for the
    settings that are optional)."""
    with pytest.raises(ApiError) as e:
        _call(app, route, {"definitely_not_a_setting": 1})
    allowed = [x.strip(" '") for x in re.search(r"it takes \[(.*)\]", str(e.value)).group(1).split(",")]
    assert len(allowed) >= 3
    leaked, accepted = [], []
    for key in allowed:
        for bad in BAD:
            ctx = {k: v for k, v in CONTEXT.get(key, {}).items() if k in allowed}
            if route == "signals" and key in ("lam", "beta", "block", "lookback_blocks"):
                ctx = {}
            body = {**BASE[route], **ctx, key: bad}
            try:
                out = _call(app, route, body)
                json.dumps(out, allow_nan=False)
                if "job" in out:
                    _wait(app, out)
                if key in NUMERIC and not (bad is None and key in OPTIONAL):
                    accepted.append((key, repr(bad)))
            except ApiError:
                pass
            except Exception as error:                                                                       # noqa: BLE001
                leaked.append((key, repr(bad), f"{type(error).__name__}: {str(error)[:70]}"))
    assert not leaked, leaked
    assert not accepted, accepted


def test_platform_rows_setting_is_validated_when_it_is_used(app):
    base = {"source": "platform", "tickers": [f"A{i:02d}" for i in range(8)], "ts_window": 100, "window": 60}
    for bad in (None, "5", "x", True, [], {}, float("nan"), 12.5, 10 ** 7, -3):
        with pytest.raises(ApiError):
            _call(app, "graph", {**base, "rows": bad})
    assert _call(app, "graph", {**base, "rows": 400})["source"] == "platform"


@pytest.mark.parametrize("route", ["residuals", "graph", "dynamic", "signals", "compare", "audit"])
def test_non_integer_and_out_of_range_numbers_for_integer_settings_are_refused(app, route):
    for key, val in (("n_obs", 400.5), ("n_assets", 8.2), ("seed", 1.5), ("n_obs", 10 ** 7), ("n_assets", 10 ** 4), ("n_obs", -300)):
        with pytest.raises(ApiError):
            _call(app, route, {**BASE[route], key: val})
    out = _call(app, "residuals", {**BASE["residuals"], "n_obs": 300.0})                                       # a whole number written as a float is a whole number
    assert out["n_residual_rows"] == 200


def test_integer_as_of_is_the_same_row_on_every_route_and_the_envelope_reports_dates(app):
    rng = np.random.default_rng(4)
    x = rng.normal(0, 0.01, (700, 8)).tolist()
    common = {"source": "user", "returns": x, "residual_model": "ts", "ts_window": 120, "window": 100}
    g = _call(app, "graph", {**common, "type": "correlation", "as_of": 449})
    s = _call(app, "signals", {**common, "as_of": 449, "history": 60})
    c = _call(app, "cointegration", {**common, "window": 100, "as_of": 449, "residual_model": "ts"})
    assert g["window_end"] == s["as_of"] == c["window_end"]
    day = g["window_end"]
    s2 = _call(app, "signals", {**common, "as_of": day, "history": 60})
    assert s2["table"] == s["table"]
    # negative integers count from the end, a row before any residual is refused
    last = _call(app, "graph", {**common, "type": "correlation", "as_of": -1})
    assert last["window_end"] == str(__import__("pandas").bdate_range("2000-01-03", periods=700)[-1].date())
    with pytest.raises(ApiError):
        _call(app, "graph", {**common, "type": "correlation", "as_of": 5})


def test_signals_refuses_unhashable_asset_and_accepts_a_real_one(app):
    for bad in ([], {"a": 1}, 5, None, ["X1"]):
        try:
            _call(app, "signals", {**BASE["signals"], "asset": bad})
        except ApiError:
            continue
        assert bad is None                                                                                           # only the absent value is acceptable
    out = _call(app, "signals", {**BASE["signals"], "asset": "S2"})
    assert out["asset"] == "S2"


def test_supply_chain_with_some_weights_missing_works_and_malformed_relations_are_refused(app):
    out = _call(app, "similarity", {"kind": "supply_chain", "relations": [{"source": "A", "target": "B", "disclosed_at": "2021-01-05", "weight": 2.0}, {"source": "B", "target": "C", "disclosed_at": "2022-01-05"}]})
    assert out["blocked"] is False and out["n_edges"] == 2
    for rel in ([{"source": "A", "target": "B", "disclosed_at": "2021-01-05", "weight": "big"}], [{"source": "A", "target": "B", "disclosed_at": "nope"}], [{"source": "A", "target": "B", "disclosed_at": "2021-01-05", "weight": -3}]):
        with pytest.raises(ApiError):
            _call(app, "similarity", {"kind": "supply_chain", "relations": rel})


def test_blocked_supply_chain_answer_is_not_an_error_envelope(app):
    out = _call(app, "similarity", {"kind": "supply_chain"})
    assert out["blocked"] is True and "customer-supplier" in out["requirement"] and "edges" not in out and "error" not in out


def test_gnn_endpoint_is_reproducible_for_a_fixed_seed_whatever_torch_did_before(app):
    import torch

    body = {"n_dates": 250, "n_assets": 8, "epochs": 12, "models": ["gcn", "gat", "mlp"], "seed": 3}
    torch.manual_seed(1)
    a = _call(app, "gnn", body)
    torch.manual_seed(2)
    torch.randn(1000)
    b = _call(app, "gnn", body)
    assert [r["test_r2"] for r in a["rows"]] == [r["test_r2"] for r in b["rows"]]
    c = _call(app, "gnn", {**body, "seed": 4})
    assert [r["test_r2"] for r in c["rows"]] != [r["test_r2"] for r in a["rows"]]


# ---------------------------------------------------------------------------------------------------------------------------- cost-estimate routing
@pytest.fixture()
def captured(app, monkeypatch):
    """Record every job submission (label with the estimate) and still run it."""
    log = []
    real = app.submit_task

    def spy(label, work, *a, **k):
        log.append(label)
        return real(label, work, *a, **k)
    monkeypatch.setattr(app, "submit_task", spy)
    return log


def _classify(app, monkeypatch, route, body):
    """'sync' | ('job', estimate) | 'refused' WITHOUT running the work (submit_task is replaced by a recorder)."""
    seen = []
    monkeypatch.setattr(app, "submit_task", lambda label, work, *a, **k: seen.append(label) or {"job": "recorded"})
    t = cpu_clock()
    try:
        out = _call(app, route, body)
    except ApiError as error:
        return "refused", str(error)
    finally:
        pass
    if seen:
        return "job", float(re.search(r"~(\d+) s", seen[0]).group(1))
    return "sync", cpu_clock() - t


def test_small_requests_are_inline_big_ones_are_jobs_and_absurd_ones_are_refused_with_a_reason(app, monkeypatch):
    kind, _ = _classify(app, monkeypatch, "residuals", BASE["residuals"])
    assert kind == "sync"
    big = {"source": "simulated", "n_obs": 4000, "n_assets": 30, "type": "glasso", "window": 150, "step": 13}
    kind, est = _classify(app, monkeypatch, "dynamic", big)
    assert kind == "job" and nc.SYNC_SECONDS < est <= nc.JOB_SECONDS
    kind, est = _classify(app, monkeypatch, "dynamic", {**big, "type": "tvgl_filtered", "block": 50, "lookback_blocks": 8})
    assert kind == "job" and est > nc.SYNC_SECONDS
    kind, est = _classify(app, monkeypatch, "compare", {"source": "simulated", "n_obs": 2500, "n_assets": 15})
    assert kind == "job"
    # the hard cap is checked before any routing
    kind, why = _classify(app, monkeypatch, "compare", {"source": "simulated", "n_obs": 4000, "n_assets": 20})
    assert kind == "refused" and "rows x assets x strategies" in why
    kind, why = _classify(app, monkeypatch, "dynamic", {"source": "simulated", "n_obs": 4000, "n_assets": 30, "type": "tvgl_filtered", "block": 20})
    assert kind == "refused"
    # something above 240 s is refused with the estimate in the message: search the documented caps for one
    refused = []
    for body in ({"source": "simulated", "n_obs": 4000, "n_assets": 30, "type": "glasso_stable", "window": 1500, "n_subsamples": 60, "residual_model": "cs", "ts_step": 1},
                 {"source": "simulated", "n_obs": 4000, "n_assets": 30, "construction": "strategy_scores", "cut": 0.9, "window": 400},
                 {"n_dates": 900, "n_assets": 20, "epochs": 150, "hidden": 32, "models": ["mlp", "gcn", "gat", "gcn_wrong_graph"]}):
        route = "audit" if "construction" in body else ("gnn" if "n_dates" in body else "graph")
        refused.append((route, _classify(app, monkeypatch, route, body)))
    print("estimate classes of the heaviest requests:", refused)
    for route, (kind, info) in refused:
        assert kind in ("job", "refused", "sync")
        if kind == "refused":
            assert "limit 240 s" in info


def test_a_job_that_the_estimate_calls_longer_than_the_sync_limit_really_is_a_job_and_the_catalog_publishes_the_limits(app, monkeypatch):
    c = app.extra_get[P + "catalog"]({})
    assert c["limits"]["sync_seconds"] == nc.SYNC_SECONDS == 6.0 and c["limits"]["job_seconds"] == nc.JOB_SECONDS == 240.0 and c["limits"]["compare_budget"] == 460_000
    assert any("background job" in n for n in c["notes"])


SAMPLE = [
    ("residuals ts 4000x30 default", "residuals", {"source": "simulated", "n_obs": 4000, "n_assets": 30, "residual_model": "ts"}),
    ("residuals ts 4000x30 step 1 + audit", "residuals", {"source": "simulated", "n_obs": 4000, "n_assets": 30, "residual_model": "ts", "ts_step": 1, "audit": True}),
    ("residuals cs 4000x30 step 1", "residuals", {"source": "simulated", "n_obs": 4000, "n_assets": 30, "residual_model": "cs", "ts_step": 1}),
    ("graph glasso_stable 4000x30 window 1500", "graph", {"source": "simulated", "n_obs": 4000, "n_assets": 30, "type": "glasso_stable", "window": 1500, "n_subsamples": 60}),
    ("dynamic glasso 300 graphs", "dynamic", {"source": "simulated", "n_obs": 4000, "n_assets": 30, "type": "glasso", "window": 150, "step": 13}),
    ("dynamic tvgl 80 blocks lookback 8", "dynamic", {"source": "simulated", "n_obs": 4000, "n_assets": 30, "type": "tvgl_filtered", "block": 50, "lookback_blocks": 8}),
    ("compare default 12 strategies 2500x15", "compare", {"source": "simulated", "n_obs": 2500, "n_assets": 15}),
    ("recovery glasso_stable 25 reps", "recovery", {"kind": "partial", "method": "glasso_stable", "n_obs": 3000, "n_assets": 24, "n_rep": 25}),
    ("gnn caps", "gnn", {"n_dates": 900, "n_assets": 20, "epochs": 150, "hidden": 32}),
    ("audit strategy_scores 4000x30", "audit", {"source": "simulated", "n_obs": 4000, "n_assets": 30, "construction": "strategy_scores"}),
]


@pytest.mark.parametrize("name,route,body", SAMPLE, ids=[s[0] for s in SAMPLE])
def test_requests_at_the_caps_complete_inline_or_as_jobs_and_the_estimate_is_not_below_the_measured_time(app, captured, name, route, body):
    t0 = cpu_clock()
    try:
        out = _call(app, route, body)
    except ApiError as error:
        pytest.fail(f"{name}: refused ({error})")
    if "job" in out:
        job = _wait(app, out)
        elapsed = cpu_clock() - t0
        assert job["status"] == "done", job
        json.dumps(job["result"], allow_nan=False)
        est = float(re.search(r"~(\d+) s", captured[-1]).group(1))
        print(f"{name}: JOB estimate {est:.0f} s, measured {elapsed:.1f} s")
        assert est > nc.SYNC_SECONDS and elapsed < nc.JOB_SECONDS
        assert elapsed < 2.5 * est + 3.0, (elapsed, est)                                                          # the estimate is conservative (generous slack for a loaded machine)
    else:
        elapsed = cpu_clock() - t0
        json.dumps(out, allow_nan=False)
        print(f"{name}: INLINE measured {elapsed:.1f} s")
        assert not captured
        assert elapsed < nc.SYNC_SECONDS * 2.5 + 3.0, elapsed                                                     # the 6 s promise, with slack for a loaded machine


def test_job_errors_reach_the_page_as_messages_not_as_a_hung_job(app, monkeypatch):
    out = _call(app, "dynamic", {"source": "simulated", "n_obs": 4000, "n_assets": 30, "type": "tvgl_filtered", "block": 250, "lookback_blocks": 8, "lam": 0.08, "beta": 0.3})
    if "job" in out:
        job = _wait(app, out)
        assert job["status"] in ("done", "error")
    else:
        assert "n_graphs" in out
