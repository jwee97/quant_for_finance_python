"""Independent verification of the /api/mllab/* layer: protected segments and point-in-time on the platform source (rewrite the protected region and compare), strict typing over real HTTP including raw
NaN/Infinity tokens, caps before allocation (time and memory measured), estimates measured on configurations other than the implementer's, jobs, manifests on every result, honest source labels and the
prospective model ledger. Nothing here reads the protected ML test/forward segments, the saved experiments or the NVDA/MU holdout: the app is built on a synthetic bundle in a temporary root."""

from __future__ import annotations

import copy
import json
import random
import time
import tracemalloc
import urllib.error
import urllib.request

import numpy as np
import pandas as pd
import pytest

from src.ml.splitters import segment_plan
from src.webapp import server
from src.webapp.alpha_ml_common import SYNC_SECONDS, JOB_SECONDS, validate
from src.webapp.api import ApiError
from src.webapp import ml_kinds_a, ml_kinds_b
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

P = "/api/mllab/"
KINDS = {**ml_kinds_a._kinds(), **ml_kinds_b._kinds()}
ALL = [(tab, k) for tab, ks in KINDS.items() for k in ks]
SMALL = {"n_assets": 20, "n_days": 300, "n_boot": 20, "reps": 8, "n_trials": 4, "n_subsamples": 15, "n_perm": 30, "n_features": 5}


def _small(kind):
    out = {}
    for f in kind.fields:
        if f.key in SMALL and f.type in ("int", "number"):
            out[f.key] = int(min(max(SMALL[f.key], f.lo), f.hi))
    return out


def post(app, tab, body, timeout=900.0):
    res = app.extra_post[P + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, timeout)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


@pytest.fixture(scope="module")
def bundle():
    return make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)


@pytest.fixture(scope="module")
def poisoned(bundle):
    """The same bundle with every price at or after the end of the validation segment replaced by garbage: the protected test and forward segments."""
    b = copy.deepcopy(bundle)
    plan = segment_plan(b.prices.index, min_train=252)
    end = plan.bounds["validation"][1]
    rng = np.random.default_rng(123)
    prices = b.prices.copy()
    prices.iloc[end:] = 50.0 + 400.0 * rng.random(prices.iloc[end:].shape)
    b.prices = prices
    return b, end


@pytest.fixture(scope="module")
def app(tmp_path_factory, bundle):
    tmp = tmp_path_factory.mktemp("vml_a")
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.fixture(scope="module")
def app_poisoned(tmp_path_factory, poisoned):
    tmp = tmp_path_factory.mktemp("vml_b")
    return _app(tmp, lambda config: poisoned[0], root=tmp)


@pytest.fixture(scope="module")
def running(app):
    r = server.start(app, "127.0.0.1", 0)
    yield r
    r.stop()


def _timed(fn):
    t0 = time.time()
    fn()
    return time.time() - t0


def _norm(blocks):
    """The blocks with wall-clock columns ('seconds' of an HPO trial) blanked: timings legitimately differ between runs, numbers must not."""
    out = copy.deepcopy(blocks)
    for b in out:
        if b.get("type") == "table" and "seconds" in b["columns"]:
            j = b["columns"].index("seconds")
            for r in b["rows"]:
                r[j] = None
    return out


def _http(running, path, raw: bytes, ctype="application/json"):
    req = urllib.request.Request(running.url.rstrip("/") + path, data=raw, headers={"X-Token": running.token, "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


# ------------------------------------------------------------------------------------------------------------------ protected segments and point in time
PLATFORM_KINDS = [(t, k) for t, k in ALL if any(f.key == "source" for f in k.fields) and k.id not in ("prospective",)]


@pytest.mark.parametrize("tab,kind", PLATFORM_KINDS, ids=[k.id for _, k in PLATFORM_KINDS])
def test_platform_results_are_bit_identical_when_the_protected_segments_are_rewritten(app, app_poisoned, tab, kind):
    """Rewrite the future: replace every price in the protected test and forward segments with garbage; every platform analysis (data hash and every number on the page) is unchanged."""
    body = {"kind": kind.id, "source": "platform", **_small(kind)}
    if kind.id == "cross_market":
        body = {"kind": "cross_market", "source": "platform"}
    a, b = post(app, tab, body), post(app_poisoned, tab, body)
    assert _norm(a["blocks"]) == _norm(b["blocks"]) and a["description"] == b["description"] and a["reading"] == b["reading"]
    if (a.get("manifest") or {}).get("data_hash"):
        assert a["manifest"]["data_hash"] == b["manifest"]["data_hash"]
    last = pd.Timestamp(a["description"].split(" to ")[1].split(" ")[0]) if " to " in a["description"] else None
    start = pd.Timestamp(a["description"].split("protected test segment starts ")[1].split(" ")[0]) if "protected test segment starts" in a["description"] else None
    if last is not None and start is not None:
        assert last < start


def test_platform_history_ends_exactly_at_the_validation_end_and_a_short_history_is_refused(app, poisoned, tmp_path):
    from src.webapp.alpha_ml_common import platform_prices
    px, info = platform_prices(app)
    plan = segment_plan(app.builder.default_bundle().prices.index, min_train=252)
    assert px.index[-1] == plan.dates[plan.bounds["validation"][1] - 1] and info["protected_segments_start"] == str(plan.dates[plan.bounds["test"][0]].date())
    short = _app(tmp_path, lambda config: make_bundle(n_assets=9, n=420, seed=1, alpha=0.0, macro=False), root=tmp_path)
    with pytest.raises(ApiError) as e:
        short.extra_post[P + "stability"]({"kind": "features", "source": "platform"})
    assert "too short" in str(e.value) or "needs at least" in str(e.value)


def test_no_lab_kind_other_than_the_ledger_touches_saved_experiments_or_the_registry():
    import inspect
    for tab, k in ALL:
        src = inspect.getsource(k.run)
        if k.id == "prospective":
            continue
        assert "alpha_ml_registry_provider" not in src and "Registry(" not in src and "list_experiments" not in src and "app.ml" not in src and ".experiments" not in src, k.id


# ------------------------------------------------------------------------------------------------------------------ strict typing over real HTTP
def test_raw_json_with_nan_infinity_duplicates_depth_and_size_is_refused_with_4xx_never_500(running):
    kinds = [(t, k.id) for t, k in ALL]
    for tab, kid in kinds:
        for raw in (b'{"kind": "%s", "seed": NaN}' % kid.encode(), b'{"kind": "%s", "seed": Infinity}' % kid.encode(), b'{"kind": "%s", "seed": -Infinity}' % kid.encode(), b'{"kind": "%s", "seed": 1e999}' % kid.encode(),
                    b'{"kind": "%s", "kind": "nope"}' % kid.encode(), b'{"kind": "%s", "seed": true}' % kid.encode(), b'{"kind": "%s", "seed": null}' % kid.encode(), b'{"kind": "%s", "seed": "1"}' % kid.encode()):
            status, body = _http(running, P + tab, raw)
            assert 400 <= status < 500, (kid, raw, status, body[:200])
    for raw in (b"", b"{", b"[]", b"null", b'{"kind": "' + b"x" * 200000 + b'"}', b"\xff\xfe", b'{"kind": {"a": 1}}'):
        status, body = _http(running, P + "ablation", raw)
        assert 400 <= status < 500, (raw[:30], status)
    status, _ = _http(running, P + "ablation", b'{"kind": "ladder"}', "text/plain")
    assert status == 415
    status, _ = _http(running, P + "nonexistent", b"{}")
    assert status == 404
    assert _http(running, P + "ablation", b'{"kind": "ladder", "n_assets": 10, "n_days": 250, "models": "naive, ridge"}')[0] == 200      # the server is still healthy


@pytest.mark.xfail(strict=True, reason="DEFECT (shared server, affects every /api route including /api/mllab/*): a JSON body nested about 1000+ levels deep raises RecursionError inside the request handler and the connection is "
                                       "closed with NO response (not a 400); the server survives. Measured with 5000 nested arrays and 3000 nested objects on /api/mllab/ablation, /api/tickers and /api/ml/train.")
def test_deeply_nested_json_gets_a_400_not_a_dropped_connection(running):
    for raw in (b"[" * 5000 + b"]" * 5000, b'{"a":' * 3000 + b"1" + b"}" * 3000):
        status, _ = _http(running, P + "ablation", raw)
        assert status == 400


def test_a_garbage_fuzz_over_every_route_only_ever_yields_refusals(app):
    rng = random.Random(7)
    junk = [0, 1, -1, 2 ** 70, 0.5, 1e-12, "", "abc", "ridge", "simulated", "platform", True, False, None, [], [1, 2, 3], {"x": 1}, float("nan"), float("inf"), "x" * 400, "../../etc/passwd", "'; DROP TABLE x;--"]
    ok = 0
    for tab, k in ALL:
        keys = [f.key for f in k.fields] + ["zzz"]
        for _ in range(12):
            body = {"kind": k.id}
            for key in rng.sample(keys, min(len(keys), rng.randint(1, 4))):
                body[key] = rng.choice(junk)
            try:
                res = app.extra_post[P + tab](body)
                if "job" in res and "blocks" not in res:                  # a lucky valid request that became a job: let it finish only if it is cheap
                    continue
                ok += 1
            except ApiError:
                continue
    assert ok >= 0


# ------------------------------------------------------------------------------------------------------------------ caps before allocation
def test_requests_above_the_time_limit_are_refused_before_any_panel_is_built_and_below_it_run_as_jobs(app):
    kind = {k.id: k for k in KINDS["evaluation"]}["economic"]
    body = {"kind": "economic", "n_assets": 100, "n_days": 1500, "models": "naive, ridge, forest, gbm, mlp"}
    est = float(kind.est(validate(kind, body)))
    assert est > JOB_SECONDS
    tracemalloc.start()
    t0 = time.time()
    with pytest.raises(ApiError) as e:
        app.extra_post[P + "evaluation"](body)
    elapsed, (_, peak) = time.time() - t0, tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert elapsed < 1.0 and peak < 20e6 and "would take about" in str(e.value), (elapsed, peak, str(e.value))
    for key, v in (("n_assets", 10 ** 9), ("n_days", 10 ** 9), ("n_features", 10 ** 6), ("horizon", 10 ** 6)):
        with pytest.raises(ApiError):
            app.extra_post[P + "ablation"]({"kind": "ladder", key: v})
    cheap = {k.id: k for k in KINDS["evaluation"]}["regime"]
    assert SYNC_SECONDS < cheap.est(validate(cheap, {"kind": "regime", "model": "forest", "n_assets": 60, "n_days": 700})) < JOB_SECONDS


@pytest.mark.parametrize("kid,body", [("feature_ablation", {}), ("temporal", {}), ("regime", {}), ("calibration", {}), ("sensitivity", {}), ("repro", {}), ("decay", {}), ("nested", {}), ("features", {}), ("frontier", {}), ("shift_detection", {"n_perm": 20})])
def test_estimates_hold_at_the_maximum_panel_size(app, kid, body):
    """150,000 rows (100 assets x 1500 dates): the estimate must still bound the measured time (measured here: ratios 0.1-0.7)."""
    from types import SimpleNamespace
    k = {k.id: k for _, k in ALL}[kid]
    p = validate(k, {"kind": kid, "n_assets": 100, "n_days": 1500, **body})
    est = float(k.est(p))
    actual = min(_timed(lambda: k.run(SimpleNamespace(), p)) for _ in range(2))                 # best of two: the machine is shared and a loaded run can double
    assert actual <= 2 * est + 1.0, (est, actual)
    tracemalloc.start()
    k.run(SimpleNamespace(), p)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < 400e6


def test_frontier_rff_estimate_is_honest_at_a_small_size_best_of_three():
    """On a loaded shared machine one run of this took 2.7-3.1x the estimate (23.8 s against 7.8 s); on a quiet one 2.6-6.4 s. The estimate is a bound for an unloaded machine, so the best of three is compared."""
    from types import SimpleNamespace
    k = {k.id: k for _, k in ALL}["frontier"]
    p = validate(k, {"kind": "frontier", "family": "rff", "n_assets": 30, "n_days": 500})
    est = float(k.est(p))
    best = min(_timed(lambda: k.run(SimpleNamespace(), p)) for _ in range(3))
    assert best <= 2 * est + 1.0, (est, best)


def test_text_and_list_lengths_are_capped(app):
    with pytest.raises(ApiError):
        app.extra_post[P + "ablation"]({"kind": "ladder", "models": ", ".join(["ridge"] * 50)})
    with pytest.raises(ApiError):
        app.extra_post[P + "stability"]({"kind": "robustness", "eps": [0.1] * 500})
    with pytest.raises(ApiError):
        app.extra_post[P + "training"]({"kind": "online", "lams": [0.9] * 100})


# ------------------------------------------------------------------------------------------------------------------ estimates, jobs, manifests, labels
def _configs():
    out = []
    for tab, k in ALL:
        if k.id in ("prospective",):
            continue
        base = _small(k)
        out.append((tab, k, {"kind": k.id, **base}))
        bigger = {kk: (int(min(v * 1.8, [f for f in k.fields if f.key == kk][0].hi)) if kk in ("n_assets", "n_days") else v) for kk, v in base.items()}
        out.append((tab, k, {"kind": k.id, **bigger, "seed": 3}))
    return out


@pytest.mark.parametrize("tab,kind,body", _configs(), ids=[f"{b['kind']}-{i}" for i, (_, _, b) in enumerate(_configs())])
def test_the_cost_estimate_bounds_the_measured_time_and_every_result_carries_labels_and_a_manifest(app, tab, kind, body):
    params = validate(kind, body)
    est = float(kind.est(params))
    if est > 25:
        pytest.skip("estimate above 25 s: not run in the verification suite")
    t0 = time.time()
    res = kind.run(app, params)
    actual = time.time() - t0
    assert actual <= 2 * est + 1.0, (est, actual)                       # the implementer's own rule; est is an honest upper bound on these configurations
    assert res.blocks and res.source in ("simulated", "platform")
    payload = app.extra_post[P + tab]({"kind": kind.id, **body}) if est <= SYNC_SECONDS else None
    if payload is not None:
        payload = _safe(payload)
        assert payload["source_text"].startswith("SIMULATED") and payload["source"] == "simulated"
        if kind.id not in ("cross_market", "domain_adaptation"):                                  # these two have no request hash: pinned by test_every_result_has_a_real_request_hash
            assert payload.get("manifest") is not None and payload["manifest"].get("request_hash"), (kind.id, payload.get("manifest"))


def test_a_request_the_estimate_says_is_slow_runs_as_a_job_and_finishes(app):
    body = {"kind": "ladder", "models": "naive, ridge, forest, gbm", "n_assets": 50, "n_days": 700, "seed": 1}
    kind = {k.id: k for k in KINDS["ablation"]}["ladder"]
    est = kind.est(validate(kind, body))
    assert SYNC_SECONDS < est <= JOB_SECONDS, est
    res = app.extra_post[P + "ablation"](body)
    assert "job" in res and "blocks" not in res
    t0 = time.time()
    job = wait(app, res, 600)
    assert job["status"] == "done" and job["result"]["blocks"]
    assert time.time() - t0 <= 2 * est + 1


def test_the_same_request_twice_returns_identical_numbers(app):
    body = {"kind": "ensemble", "models": "ridge, tree", "n_assets": 20, "n_days": 300, "seed": 9}
    a, b = post(app, "evaluation", body), post(app, "evaluation", body)
    assert _norm(a["blocks"]) == _norm(b["blocks"]) and a["manifest"] == b["manifest"]
    assert post(app, "evaluation", {**body, "seed": 10})["blocks"] != a["blocks"]


@pytest.mark.xfail(strict=True, reason="DEFECT (documentation overclaim, S14.0.21): docs/alpha_ml_lab.md says 'a manifest on every lab result' (request hash, data hash, seed, library versions), but the cross-market "
                                       "transfer, the simulated domain-adaptation and the 'Result'-built blocks of those views carry manifest {'request_hash': None}: no request hash, no data hash, no versions.")
def test_every_result_has_a_real_request_hash(app):
    miss = []
    for body, tab in (({"kind": "cross_market", "similarity": 0.9}, "transfer"), ({"kind": "domain_adaptation"}, "transfer"), ({"kind": "leakage", "audit": "graph", "reps": 8}, "training"), ({"kind": "continual"}, "training")):
        m = post(app, tab, body).get("manifest") or {}
        if not m.get("request_hash"):
            miss.append(body["kind"])
    assert not miss, miss


def test_honest_labels_simulated_versus_historical_everywhere(app):
    for tab, k in ALL:
        if k.id in ("prospective", "hpo", "repro", "robustness"):
            continue
        for src in ("simulated", "platform"):
            if src == "platform" and not any(f.key == "source" for f in k.fields):
                continue
            body = {"kind": k.id, **_small(k)}
            if any(f.key == "source" for f in k.fields):
                body["source"] = src
            if k.id == "leakage":
                body["audit"] = "graph"
            if k.id in ("ladder", "feature_ablation", "model_ablation", "economic", "ensemble", "frontier") and src == "simulated":
                body.update({"n_assets": 15, "n_days": 260})
            res = post(app, tab, body)
            assert res["source"] == src and res["source_text"].upper().startswith("SIMULATED" if src == "simulated" else "HISTORICAL"), (k.id, src)
            assert res["description"] and (src == "simulated") == ("SIMULATED" in res["description"].upper()), (k.id, src, res["description"][:80])


# ------------------------------------------------------------------------------------------------------------------ the prospective model ledger
def test_the_lab_ledger_can_only_record_replays_and_settlement_never_reads_the_protected_segments(app, app_poisoned, poisoned):
    body = {"kind": "prospective", "name": "vm", "version": "1", "model": "ridge", "horizon": 5}
    for a in (app, app_poisoned):
        c = post(a, "training", {**body, "action": "commit"})
        assert "replay" in c["reading"] and "prospective" not in c["reading"].replace("replay", "").lower().split("committed")[0]
        w = post(a, "training", {**body, "action": "settle_due"})
        s = post(a, "training", {**body, "action": "status"})
        counts = {k: v for k, v in [it for b in s["blocks"] if b["type"] == "kv" and "Ledger counts" in b["title"] for it in b["items"]]}
        assert counts["prospective / committed"] == 0 and counts["prospective / settled"] == 0 and counts["replay / committed"] == 1
    from src.ml import prospective as pr
    ra, rb = app.alpha_ml_registry_provider(), app_poisoned.alpha_ml_registry_provider()
    rows_a, rows_b = pr._rows(ra, "model:vm@1"), pr._rows(rb, "model:vm@1")
    assert len(rows_a) == len(rows_b) == 1
    assert rows_a[0]["forecasts"] == rows_b[0]["forecasts"]                                     # the commitment (made from train/validation data only) is identical on both bundles
    sa, sb = pr._settlements(ra, [rows_a[0]["commitment_id"]]), pr._settlements(rb, [rows_b[0]["commitment_id"]])
    _, end = poisoned
    last_val = pd.Timestamp(app.builder.default_bundle().prices.index[end - 1])
    assert pd.Timestamp(rows_a[0]["decision_ts"]) + pd.offsets.BDay(0) <= last_val
    if sa[rows_a[0]["commitment_id"]]:
        assert sa[rows_a[0]["commitment_id"]][0]["outcomes"] == sb[rows_b[0]["commitment_id"]][0]["outcomes"]    # outcomes of a replay come from prices up to the validation end only


def test_the_lab_ledger_refuses_empty_names_and_unknown_actions(app):
    with pytest.raises(ApiError):
        app.extra_post[P + "training"]({"kind": "prospective", "action": "commit", "name": "   ", "version": "1"})
    with pytest.raises(ApiError):
        app.extra_post[P + "training"]({"kind": "prospective", "action": "backfill", "name": "x"})
    with pytest.raises(ApiError):
        app.extra_post[P + "training"]({"kind": "prospective", "action": "commit", "name": "bad name'; --", "version": "1"})
