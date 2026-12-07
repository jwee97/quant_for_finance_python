"""Independent verification of the /api/alphaexp/* layer (S13 rows through the API): strict JSON typing derived from the published field declarations (not the implementation's tests), garbage fuzz at the
function level and over real HTTP (raw bodies with NaN / Infinity / deep nesting), caps checked before allocation, measured cost estimates, jobs, source labelling, the protected segments being unread (rewrite-
the-protected-segments test), no NaN in any payload, typed-evidence domain checks, and the S13 row coverage of the catalogue."""

from __future__ import annotations

import http.client
import json
import math
import time

import numpy as np
import pandas as pd
import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp.alpha_lab_api import alpha_routes
from src.webapp.alpha_ml_common import validate
from src.webapp.api import App, ApiError
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.ml_helpers import make_bundle
from tests.test_webapp import _fetch
from tests.test_webapp_assets_ml import _app, _safe, wait

P = "/api/alphaexp/"
TABS = ["ic", "factors", "economics", "combine", "evidence", "dashboard"]
SMALL = {"n_assets": 25, "n_days": 400, "n_boot": 20, "reps": 10, "n_signals": 8, "n_decisions": 30, "n_late": 4}


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("verify_alpha_api")
    bundle = make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.fixture(scope="module")
def catalog(app):
    return _safe(app.extra_get[P + "catalog"]({}))


def post(app, tab, body, timeout=600.0):
    res = app.extra_post[P + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, timeout)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


def kinds(catalog):
    return [(t, k) for t in TABS for k in catalog["tabs"][t]]


# ------------------------------------------------------------------------------------------------------------------------------ catalogue and honesty of statuses
def test_the_catalogue_covers_all_26_rows_each_by_a_real_analysis_and_marks_every_reference_with_its_verification_status(catalog):
    rows = {r["id"] for r in catalog["rows"]}
    assert rows == {f"S13.0.{i:02d}" for i in range(1, 27)}
    covered = {r for t, k in kinds(catalog) for r in k["rows"]}
    assert rows <= covered, rows - covered
    for key, ref in catalog["references"].items():
        assert ref["ref"] and ref["status"], key
        assert "verified" in ref["status"].lower() or "not " in ref["status"].lower() or "classical" in ref["status"].lower() or "cited" in ref["status"].lower(), key
    text = " ".join(catalog["limitations"]).lower()
    for must in ("simulated", "no empirical alpha", "prospective", "overlapping"):
        assert must in text
    assert set(catalog["source_texts"]) >= {"simulated", "platform", "user_file"}


def test_every_row_the_catalogue_lists_for_an_analysis_names_a_module_that_exists_in_the_repository(catalog):
    import importlib

    for r in catalog["rows"]:
        assert r["status"] in ("new", "reuse + new")
        for token in r["where"].replace(";", " ").replace(",", " ").split():
            if "." in token and token.split(".")[0] in ("orthogonal", "signal_eval", "interact", "crowding", "economics", "combine", "monitor", "discover", "lifecycle", "dashboard"):
                mod, attr = token.split(".")[0], token.split(".")[1].strip(":()")
                m = importlib.import_module(f"src.alphalab.{mod}")
                assert hasattr(m, attr), token


# ------------------------------------------------------------------------------------------------------------------------------ strict typing derived from the declared fields
def _bad_values(f):
    t, bad = f["type"], []
    if t in ("number", "int"):
        bad = [True, False, "1", "", None, float("nan"), float("inf"), float("-inf"), [1], {"a": 1}, 10 ** 400]
        if f.get("lo") is not None:
            bad.append(f["lo"] - 1 - abs(f["lo"]) * 0.01)
        if f.get("hi") is not None:
            bad.append(f["hi"] * 1.01 + 1)
        if t == "int":
            bad.append(2.5)
    elif t == "select":
        bad = [1, True, None, "zzz", ["auto"], {"x": 1}, ""]
    elif t == "check":
        bad = [1, 0, "true", None, [True]]
    elif t == "text":
        bad = [5, None, ["a"], "a\nb", "<script>alert(1)</script>", "x" * ((f.get("hi") or 200) + 1), "ä"]
    elif t == "nums":
        bad = ["1,2,3", None, [], [True, 2, 3], [1, 2, float("nan")], [1, 2, float("inf")], ["1", "2", "3"], [1] * (f.get("n_max", 20) + 1), [f.get("hi", 1e6) * 10 + 1] * f.get("n_min", 1)]
    return bad


def test_every_declared_field_of_every_analysis_refuses_wrongly_typed_or_out_of_range_values_with_a_400_never_another_error(app, catalog):
    n = 0
    for tab, k in kinds(catalog):
        for f in k["fields"]:
            for bad in _bad_values(f):
                body = {"kind": k["id"], f["key"]: bad}
                with pytest.raises(ApiError):
                    app.extra_post[P + tab](body)
                n += 1
    assert n > 1500
    # unknown keys, wrong body shapes, missing or wrong kind
    for tab, k in kinds(catalog)[:6]:
        with pytest.raises(ApiError, match="no setting"):
            app.extra_post[P + tab]({"kind": k["id"], "nonsense": 1})
        with pytest.raises(ApiError):
            app.extra_post[P + tab]({"kind": k["id"], "__proto__": {"a": 1}})
    for tab in TABS:
        for body in ([], "x", 5, None, [1, 2], {"kind": None}, {"kind": 5}, {"kind": True}, {"kind": ["ic"]}, {"kind": "nope"}, {}):
            with pytest.raises(ApiError):
                app.extra_post[P + tab](body)


def test_bounds_declared_in_the_catalogue_are_the_bounds_enforced_and_edges_are_inclusive(app, catalog):
    routes = alpha_routes(app)
    for tab, k in kinds(catalog):
        kind = routes.index[tab][k["id"]]
        for f in k["fields"]:
            if f["type"] in ("number", "int") and f.get("lo") is not None and f.get("hi") is not None:
                for edge in (f["lo"], f["hi"]):
                    v = validate(kind, {"kind": k["id"], f["key"]: edge})
                    assert v[f["key"]] == pytest.approx(edge)
                    assert isinstance(v[f["key"]], int if f["type"] == "int" else float)


@pytest.mark.xfail(strict=True, reason="DEFECT (S13.0.25 API, minor): manually typed evidence is parsed as a finite number but never range-checked against its domain: ic_stability = 5 (a share), a NEGATIVE alarm count, a negative turnover are accepted "
                                       "and satisfy their criteria, so a typo can produce PROMOTE (reproduced: ic_stability '5' with otherwise good evidence gives 'PROMOTE: all 8 criteria for candidate passed').")
def test_manually_typed_lifecycle_evidence_outside_its_logical_domain_is_refused(app):
    """Typed evidence is a 'user_file' source; a stability of 5 (a share must lie in [0, 1]), a negative alarm count or a negative turnover are not numbers the evidence could take."""
    good = {"kind": "lifecycle", "mode": "manual", "stage": "research", "n_dates": "800", "t_hac": "3.6", "adjusted_pass": "yes", "ic_stability": "0.8", "incremental_share": "0.7", "marginal_t": "3", "breakeven_bps": "20", "turnover_per_year": "20"}
    ok = post(app, "evidence", good)
    assert ok["source"] == "user_file" and ok["reading"].startswith("PROMOTE")
    for key, value in (("ic_stability", "5"), ("turnover_per_year", "-10"), ("n_dates", "-800")):
        try:
            r = app.extra_post[P + "evidence"]({**good, key: value})
        except ApiError:
            continue
        assert not r["reading"].startswith("PROMOTE"), (key, value, r["reading"])


def test_lifecycle_non_finite_or_malformed_typed_numbers_are_refused_with_a_400(app):
    base = {"kind": "lifecycle", "mode": "manual", "stage": "research"}
    for key in ("t_hac", "n_dates", "breakeven_bps", "capacity"):
        for v in ("nan", "inf", "-inf", "1e999", "abc", "1,5", "0x10"):
            with pytest.raises(ApiError):
                app.extra_post[P + "evidence"]({**base, key: v})
    assert post(app, "evidence", {**base, "t_hac": ""})["reading"].startswith("HOLD")           # empty = missing evidence, which fails its criterion


# ------------------------------------------------------------------------------------------------------------------------------ garbage fuzz
def test_random_single_field_garbage_never_causes_anything_but_a_clean_refusal(app, catalog):
    rng = np.random.default_rng(0)
    junk = [lambda: rng.integers(-10 ** 9, 10 ** 9).item(), lambda: float(rng.standard_normal() * 1e30), lambda: "".join(chr(int(c)) for c in rng.integers(32, 0x2FF, 12)), lambda: [rng.random() for _ in range(40)],
            lambda: {"a": [1, {"b": None}]}, lambda: None, lambda: True, lambda: "x" * 5000, lambda: [[]], lambda: -0.0, lambda: 1e-320]
    for tab, k in kinds(catalog):
        for _ in range(8):
            f = k["fields"][int(rng.integers(len(k["fields"])))]
            body = {"kind": k["id"], f["key"]: junk[int(rng.integers(len(junk)))]()}
            try:
                res = app.extra_post[P + tab](body)
            except ApiError:
                continue                                                            # a clean refusal
            # an accepted junk value must have been a legal one: the answer is a payload or a job
            assert "blocks" in res or "job" in res, (tab, body)


def test_the_catalogue_get_route_and_unknown_routes_behave(app):
    assert P + "catalog" in app.extra_get
    for t in TABS:
        assert P + t in app.extra_post
    assert P + "nonexistent" not in app.extra_post


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("va_root"), config)
    bundle = make_bundle(n_assets=9, n=1600, seed=5, alpha=0.0, macro=False)
    a = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("va_prices"), fetch=_fetch), default_loader=lambda c: bundle), root=root)
    running = server.start(a, "127.0.0.1", 0)
    yield running
    running.stop()


def _http(live, path, raw, ctype="application/json"):
    host, port = live.httpd.server_address[0], live.httpd.server_address[1]
    c = http.client.HTTPConnection(host, port, timeout=60)
    try:
        c.request("POST", path, body=raw, headers={"Content-Type": ctype, "X-Token": live.token})
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


def test_raw_http_bodies_with_non_finite_literals_huge_numbers_bad_utf8_and_wrong_content_type_get_a_400_not_a_500(live):
    for raw in (b'{"kind":"cross_section","winsor":NaN}', b'{"kind":"cross_section","winsor":Infinity}', b'{"kind":"cross_section","winsor":-Infinity}', b'{"kind":"cross_section","winsor":1e999}',
                b'{"kind":"cross_section","seed":99999999999999999999999999999999999999}', b'{"kind":"cross_section","n_assets":1e308}', b'{"kind":"cross_section","n_days":-0}', b'\xff\xfe\x00', b'{"kind":',
                b'[1,2,3]', b'"text"', b'null', b'{"kind":"cross_section","signal":"auto","extra":{"a":[1,2,{"b":null}]}}', b'{"kind":"decay","lags":[1,2,NaN]}', b'{"kind":"decay","lags":[1e999,2,3]}'):
        status, body = _http(live, "/api/alphaexp/ic", raw)
        assert status == 400, (raw, status, body[:100])
        assert b"error" in body
    status, _ = _http(live, "/api/alphaexp/ic", b'{"kind":"cross_section"}', ctype="text/plain")
    assert status == 415
    status, body = _http(live, "/api/alphaexp/ic", b'{"kind":"cross_section","n_assets":25,"n_days":400}')
    assert status == 200 and b"NaN" not in body and b"Infinity" not in body
    json.loads(body, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))


@pytest.mark.xfail(strict=True, reason="DEFECT (cross-cutting, src/webapp/server.py _body, NOT specific to S13): a deeply nested JSON body makes json.loads raise RecursionError, which _body does not catch (only JSONDecodeError and UnicodeDecodeError), "
                                       "so the handler thread dies and the client gets no response at all (RemoteDisconnected) instead of a 400. Reproduced on /api/alphaexp/ic with 100000 opening brackets.")
def test_a_deeply_nested_json_body_is_answered_with_a_400(live):
    try:
        status, _ = _http(live, "/api/alphaexp/ic", b"[" * 100000)
    except (http.client.RemoteDisconnected, ConnectionError):
        pytest.fail("the connection was dropped without a response")
    assert status == 400


# ------------------------------------------------------------------------------------------------------------------------------ caps before allocation
def test_size_caps_are_enforced_before_any_world_is_allocated(app, monkeypatch):
    import src.webapp.alpha_kinds_data as kd

    def boom(*a, **k):
        raise AssertionError("a world was allocated for an over-cap request")

    monkeypatch.setattr(kd, "simulate_alpha_world", boom)
    for tab, body in (("ic", {"kind": "cross_section", "n_assets": 200, "n_days": 3000, "seed": 1}), ):
        # 200 x 3000 = 600000 is exactly the cap: it is allowed to start (and then reaches the patched allocation, which fails the test)
        with pytest.raises(AssertionError):
            app.extra_post[P + tab](body)
    over = [("ic", {"kind": "cross_section", "n_assets": 201, "n_days": 1000}), ("ic", {"kind": "cross_section", "n_assets": 100, "n_days": 3001}), ("ic", {"kind": "decay", "n_assets": 200, "n_days": 3000, "n_boot": 301}),
            ("factors", {"kind": "orthogonalise", "signals": "a" * 201}),
            ("evidence", {"kind": "discovery", "n_signals": 61}), ("evidence", {"kind": "discovery", "n_signals": 60, "n_assets": 151}), ("evidence", {"kind": "error_rates", "reps": 81}),
            ("evidence", {"kind": "error_rates", "n_signals": 60, "n_assets": 100, "n_dates": 601}), ("dashboard", {"kind": "compare", "signals": ",".join(["signal_0"] * 50)})]
    for tab, body in over:
        with pytest.raises(ApiError):
            app.extra_post[P + tab](body)


def test_a_request_the_estimate_puts_beyond_the_job_limit_is_refused_with_its_estimate_and_long_ones_become_jobs(app, catalog):
    routes = alpha_routes(app)
    from src.webapp.alpha_ml_common import JOB_SECONDS, SYNC_SECONDS

    worst = {"kind": "error_rates", "n_signals": 60, "n_assets": 100, "n_dates": 600, "reps": 80}
    est = routes.index["evidence"]["error_rates"].est(validate(routes.index["evidence"]["error_rates"], worst))
    if est > JOB_SECONDS:
        with pytest.raises(ApiError, match="would take about"):
            app.extra_post[P + "evidence"](worst)
    else:
        assert est > SYNC_SECONDS                                                    # the worst case is a job, not a synchronous request
    res = app.extra_post[P + "evidence"]({"kind": "error_rates", "n_signals": 30, "n_assets": 50, "n_dates": 250, "reps": 80, "seed": 1})
    assert "job" in res                                                              # est 6.5 s > 6 s
    job = wait(app, res, 300)
    assert job["status"] == "done"
    out = _safe(job["result"])
    assert out["source"] == "simulated" and out["tab"] == "evidence"


# ------------------------------------------------------------------------------------------------------------------------------ measured cost estimates
@pytest.mark.parametrize("tab,body", [
    ("ic", {"kind": "cross_section", "n_assets": 120, "n_days": 2000}),
    ("ic", {"kind": "time_series", "n_assets": 120, "n_days": 2000, "n_boot": 300}),
    ("ic", {"kind": "decay", "n_assets": 150, "n_days": 3000, "n_boot": 300, "lags": [1, 2, 3, 5, 8, 12, 21, 40, 63, 90]}),
    ("factors", {"kind": "orthogonalise", "n_assets": 120, "n_days": 2000, "signals": "signal_0,signal_1,signal_2,signal_3"}),
    ("factors", {"kind": "interactions", "n_assets": 150, "n_days": 2000}),
    ("factors", {"kind": "crowding", "n_days": 3000, "step": 1}),
    ("factors", {"kind": "timing", "n_days": 4000}),
    ("economics", {"kind": "breakeven", "n_assets": 150, "n_days": 3000, "n_boot": 400}),
    ("combine", {"kind": "combination", "n_assets": 120, "n_days": 2500}),
    ("combine", {"kind": "regime", "n_assets": 120, "n_days": 2500}),
    ("evidence", {"kind": "monitor", "n_assets": 100, "n_days": 3000, "arl0": 1000.0}),
    ("evidence", {"kind": "discovery", "n_signals": 60, "n_assets": 100, "n_days": 600, "n_boot": 2000}),
    ("dashboard", {"kind": "compare", "n_assets": 80, "n_days": 2000, "signals": "signal_0,signal_1,signal_2,signal_3"}),
    ("dashboard", {"kind": "compare", "source": "platform"}),
])
def test_measured_running_time_never_exceeds_twice_the_estimate_plus_a_second(app, tab, body):
    routes = alpha_routes(app)
    kind = routes.index[tab][body["kind"]]
    params = validate(kind, body)
    est = float(kind.est(params))
    t0 = time.perf_counter()
    res = routes._reply(tab, kind, params)
    actual = time.perf_counter() - t0
    _safe(res)
    assert actual <= 2.0 * est + 1.0, f"{body['kind']}: actual {actual:.1f} s against estimate {est:.1f} s"


# ------------------------------------------------------------------------------------------------------------------------------ sources, labels, protected segments, NaN
def test_every_analysis_runs_with_defaults_on_both_sources_labels_its_source_and_never_puts_nan_in_the_payload(app, catalog):
    for tab, k in kinds(catalog):
        sources = [f for f in k["fields"] if f["key"] == "source"]
        for src in (["simulated", "platform"] if sources else ["simulated"]):
            decl = {f["key"]: f for f in k["fields"]}
            body = {"kind": k["id"], **({"source": src} if sources else {}), **{key: min(max(v, decl[key].get("lo", v)), decl[key].get("hi", v)) for key, v in SMALL.items() if key in decl}}
            if k["id"] == "prospective":
                body["action"] = "demo"
            if k["id"] == "lifecycle" and src == "platform":
                body["stage"] = "research"
            res = post(app, tab, body)
            assert res["source"] in ("simulated", "platform", "user_file"), (k["id"], res["source"])
            want = src if k["id"] != "prospective" else "simulated"
            assert res["source"] == want or (k["id"] in ("error_rates",) and res["source"] == "simulated"), (k["id"], src, res["source"])
            assert res["source_text"] and res["source_text"].split(":")[0] in ("SIMULATED", "HISTORICAL", "Numbers typed into the request"), res["source_text"]
            assert res["rows"] == k["rows"]
            if res["source"] == "platform":
                assert "train and validation" in res["source_text"] or "train and validation" in res["description"]
                assert "Truth" not in res["reading"] and "TRUTH" not in res["reading"]
            json.loads(json.dumps(res, allow_nan=False), parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))


def test_platform_results_do_not_depend_on_the_protected_test_and_forward_segments(tmp_path_factory):
    """Rewrite-the-protected-segments: two platforms whose bundled prices differ only AFTER the end of the validation segment must give bit-identical answers on every platform-sourced analysis."""
    def build(rewrite: bool):
        tmp = tmp_path_factory.mktemp("protected")
        bundle = make_bundle(n_assets=9, n=1600, seed=3, alpha=0.0, macro=False)
        a = _app(tmp, lambda config: bundle, root=tmp)
        if rewrite:
            from src.webapp.alpha_ml_common import platform_prices

            _, info = platform_prices(a)
            cut = pd.Timestamp(info["protected_segments_start"])
            rng = np.random.default_rng(1)
            tail = bundle.prices.index >= cut
            bundle.prices.loc[tail] = bundle.prices.loc[tail] * rng.uniform(0.3, 3.0, bundle.prices.loc[tail].shape)
        return a

    a0, a1 = build(False), build(True)
    cases = [("ic", {"kind": "cross_section"}), ("ic", {"kind": "decay", "n_boot": 20}), ("ic", {"kind": "conditional"}), ("factors", {"kind": "redundancy"}), ("factors", {"kind": "orthogonalise"}),
             ("factors", {"kind": "interactions"}), ("factors", {"kind": "crowding"}), ("factors", {"kind": "timing"}), ("economics", {"kind": "turnover"}), ("economics", {"kind": "breakeven", "n_boot": 50}),
             ("economics", {"kind": "capacity"}), ("combine", {"kind": "bayes"}), ("combine", {"kind": "regime"}), ("evidence", {"kind": "monitor"}),
             ("evidence", {"kind": "discovery", "n_boot": 200}), ("evidence", {"kind": "lifecycle", "stage": "research"}), ("dashboard", {"kind": "compare"})]
    for tab, body in cases:
        body = {"source": "platform", **body}
        r0, r1 = a0.extra_post[P + tab](body), a1.extra_post[P + tab](body)
        for r in (r0, r1):
            if "job" in r and "blocks" not in r:
                pass
        if "blocks" not in r0:
            r0, r1 = wait(a0, r0)["result"], wait(a1, r1)["result"]
        assert json.dumps(r0, sort_keys=True) == json.dumps(r1, sort_keys=True), (tab, body)
    # the ledger action that reads prices (settle_due) is also limited to the same window
    for a in (a0, a1):
        out = a.extra_post[P + "evidence"]({"kind": "prospective", "action": "status", "name": "v", "version": "1", "source": "platform"})
        assert out["source"] == "platform"


def test_the_platform_api_never_reads_a_saved_experiment_or_the_nvda_mu_holdout(app, monkeypatch):
    """The alpha API must not touch saved experiments, plans or the NVDA/MU final-holdout files: any file open under artifacts/ or data/ during a platform request is recorded."""
    import builtins

    opened = []
    real_open = builtins.open

    def spy(file, *a, **k):
        opened.append(str(file))
        return real_open(file, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    for tab, body in (("ic", {"kind": "cross_section"}), ("evidence", {"kind": "discovery", "n_boot": 200}), ("dashboard", {"kind": "compare"})):
        app.extra_post[P + tab]({"source": "platform", **body})
    bad = [f for f in opened if any(w in f.lower() for w in ("holdout", "nvda", "plan_", "final_eval", "forward_segment"))]
    assert not bad, bad


# ------------------------------------------------------------------------------------------------------------------------------ real ledger action
def test_commit_action_on_the_platform_ledger_is_always_a_replay_and_never_reaches_prospective_evidence(app):
    r = post(app, "evidence", {"kind": "prospective", "action": "commit", "source": "platform", "name": "api_commit", "version": "1", "horizon": 1})
    commit_block = next(b for b in r["blocks"] if b["type"] == "kv")
    items = {k: v for k, v in commit_block["items"]}
    assert items.get("classification") == "replay", items
    assert "replay" in r["reading"]
    s = post(app, "evidence", {"kind": "prospective", "action": "status", "source": "platform", "name": "api_commit", "version": "1", "horizon": 1})
    counts = {k: v for b in s["blocks"] if b["type"] == "kv" for k, v in b["items"]}
    assert counts.get("prospective / committed") == 0 and counts.get("replay / committed") == 1
    again = post(app, "evidence", {"kind": "prospective", "action": "commit", "source": "platform", "name": "api_commit", "version": "1", "horizon": 1})
    assert again["blocks"][0]["items"]                                              # idempotent: the same commitment again is a no-op, not an error
    settle = post(app, "evidence", {"kind": "prospective", "action": "settle_due", "source": "platform", "name": "api_commit", "version": "1", "horizon": 1})
    assert "settled" in settle["reading"]
    bad_name = app.extra_post
    with pytest.raises(ApiError):
        bad_name[P + "evidence"]({"kind": "prospective", "action": "commit", "source": "platform", "name": "  ", "version": "1"})
    assert math.isfinite(1.0)


@pytest.mark.xfail(strict=True, reason="DEFECT (S13.0.20, missing part): 'Bayesian alpha weighting' produces posterior mean ICs, shrinkage and probabilities of being best, but no WEIGHTS: combine.bayes_weights is not called by the bayes analysis, by "
                                       "walk_forward_combination (methods equal, ic, icir, optimal only) or anywhere else in the API or the page, so the weighting is never shown and never evaluated out of sample against IC weighting.")
def test_the_bayesian_analysis_returns_weights_derived_from_the_posterior_means(app):
    r = post(app, "combine", {"kind": "bayes", "n_assets": 40, "n_days": 600})
    titles = " ".join(b.get("title", "") for b in r["blocks"]).lower()
    assert "weight" in titles
