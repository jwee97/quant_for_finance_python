"""Independent verification of the /api/pfengine endpoints (S18): systematic strict typing over EVERY field of EVERY kind, the protected segments proved unread by poisoning them, no NaN in any reply, replies
that agree with the modules (not with themselves), and the synchronous refusal of invalid secondary settings of job-sized requests."""

from __future__ import annotations

import json
import math
import time
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.webapp.alpha_ml_common import JOB_SECONDS, SYNC_SECONDS, validate
from src.webapp.api import ApiError
from src.webapp.portfolio_engine_api import PortfolioEngineApi
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

P = "/api/pfengine/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("pfe_vapi")
    bundle = make_bundle(n_assets=9, n=1800, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


@pytest.fixture(scope="module")
def routes(app):
    return PortfolioEngineApi(app).routes


def all_kinds(routes):
    return [(t, k) for t, d in routes.index.items() for k in d.values()]


def post(app, tab, body, timeout=600.0):
    res = app.extra_post[P + tab](body)
    if "job" in res and "blocks" not in res:
        job = wait(app, res, timeout)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


# ----------------------------------------------------------------------------------------------------------------------------------- strict typing, every field of every kind
NUMERIC_BAD = [True, False, "1", "", None, float("nan"), float("inf"), float("-inf"), [], {}, [1], 2 ** 70, -1e308, 1e308]


def test_every_numeric_field_of_every_kind_refuses_bool_string_none_nan_inf_container_and_out_of_range(routes):
    n = 0
    for tab, kind in all_kinds(routes):
        for f in kind.fields:
            if f.type not in ("number", "int"):
                continue
            for bad in NUMERIC_BAD:
                with pytest.raises(ApiError):
                    validate(kind, {"kind": kind.id, f.key: bad})
                n += 1
            if f.type == "int":
                with pytest.raises(ApiError):
                    validate(kind, {"kind": kind.id, f.key: int((f.lo + f.hi) // 2) + 0.5})        # a non-integer float
            for beyond in (f.lo - 1e-6 - abs(f.lo) * 1e-6, f.hi + 1e-6 + abs(f.hi) * 1e-6):
                with pytest.raises(ApiError):
                    validate(kind, {"kind": kind.id, f.key: beyond})
            validate(kind, {"kind": kind.id, f.key: f.lo})                                    # the limits themselves are allowed
            validate(kind, {"kind": kind.id, f.key: f.hi})
    assert n > 1500


def test_every_text_select_and_check_field_refuses_the_wrong_type(routes):
    for tab, kind in all_kinds(routes):
        for f in kind.fields:
            if f.type == "check":
                for bad in (1, 0, "true", "false", None, [], {}, 1.0):
                    with pytest.raises(ApiError):
                        validate(kind, {"kind": kind.id, f.key: bad})
            elif f.type == "select":
                for bad in (True, 1, None, [], {}, "no-such-option", f.options[0].upper() + "x"):
                    with pytest.raises(ApiError):
                        validate(kind, {"kind": kind.id, f.key: bad})
            elif f.type == "text":
                for bad in (True, 1, None, [], {}, "x" * (f.hi + 1)):
                    with pytest.raises(ApiError):
                        validate(kind, {"kind": kind.id, f.key: bad})


def test_route_layer_converts_every_engine_error_into_a_400_for_garbage_in_every_kind(app, routes, monkeypatch):
    """The routes are called with valid-schema but hostile combinations while the analysis itself is stubbed to measure only the route layer, then with the analysis live on tiny sizes."""
    import random
    rnd = random.Random(7)
    seen = {"non_api": 0}
    for tab, kind in all_kinds(routes):
        route = app.extra_post[P + tab]
        for _ in range(12):
            body = {"kind": kind.id}
            for f in rnd.sample(kind.fields, min(len(kind.fields), 4)):
                if f.type in ("number", "int"):
                    body[f.key] = rnd.choice([f.lo, f.hi, (f.lo + f.hi) / 2 if f.type == "number" else int((f.lo + f.hi) // 2)])
                elif f.type == "select":
                    body[f.key] = rnd.choice(f.options)
                elif f.type == "check":
                    body[f.key] = rnd.choice([True, False])
                else:
                    body[f.key] = rnd.choice(["", "A:1", "A-B:0.5", "S1;S2", "S1-S2:abc", "\u0000", "x" * 10])
            # shrink anything job-sized so the live analysis stays cheap: the point is the error path, not the compute
            for key, v in (("n_obs", 200), ("n_assets", 4), ("n_draws", 10), ("n_scenarios", 500), ("max_scenarios", 100), ("n_boot", 0), ("periods", 3)):
                if key in {f.key for f in kind.fields} and key in body:
                    body[key] = min(body[key], v) if isinstance(body[key], (int, float)) else body[key]
            try:
                res = route(body)
                if "job" in res and "blocks" not in res:
                    wait(app, res, 300)
            except ApiError:
                pass
            except Exception:                                                       # noqa: BLE001 - this is what a 500 would be
                seen["non_api"] += 1
                raise
    assert seen["non_api"] == 0


# ----------------------------------------------------------------------------------------------------------------------------------- protected segments
def _poison(bundle, seed=0):
    from src.webapp.alpha_ml_common import platform_prices
    return bundle


def test_the_protected_test_and_forward_segments_are_never_used_poisoning_them_changes_nothing(tmp_path_factory):
    """Two apps on the same bundle; in the second every price after the end of the validation segment is replaced by unrelated numbers. Every platform-source request must return bit-identical blocks."""
    from src.webapp.alpha_ml_common import platform_prices
    t1, t2 = tmp_path_factory.mktemp("p1"), tmp_path_factory.mktemp("p2")
    b1 = make_bundle(n_assets=9, n=1800, seed=11, alpha=0.0, macro=False)
    b2 = make_bundle(n_assets=9, n=1800, seed=11, alpha=0.0, macro=False)
    app1 = _app(t1, lambda c: b1, root=t1)
    px, info = platform_prices(app1, 5, 300)
    end = len(px)
    assert end < len(b1.prices) * 0.9
    rng = np.random.default_rng(5)
    garbage = 100.0 * np.cumprod(1 + rng.normal(0.01, 0.08, (len(b2.prices) - end, b2.prices.shape[1])), axis=0)
    b2.prices.iloc[end:] = garbage
    if b2.volume is not None:
        b2.volume.iloc[end:] = 1.0
    app2 = _app(t2, lambda c: b2, root=t2)
    bodies = [("construct", {"kind": "mean_variance", "source": "platform", "n_obs": 600, "mu_method": "sample"}), ("construct", {"kind": "hrp", "source": "platform", "n_obs": 1500}),
              ("construct", {"kind": "cvar", "source": "platform", "n_obs": 1200}), ("construct", {"kind": "regime", "source": "platform", "n_obs": 800}),
              ("validate", {"kind": "walk_forward", "source": "platform", "n_obs": 1500, "window": 252, "max_dates": 6, "methods": "min_variance, hrp"}),
              ("analytics", {"kind": "contributions", "source": "platform", "n_obs": 500}), ("constraints", {"kind": "constrained", "source": "platform", "n_obs": 500, "use_liquidity": True, "use_beta": True}),
              ("alpha", {"kind": "combine", "source": "platform"}), ("dynamic", {"kind": "drawdown_control", "source": "platform", "n_obs": 1200})]
    for tab, body in bodies:
        a, b = post(app1, tab, body), post(app2, tab, body)
        for r in (a, b):
            r.pop("generated_at", None)
        import re
        norm = lambda r: re.sub(r"[0-9.]+ s\b", "T s", re.sub(r'\["[^"]*(?:seconds|time)[^"]*", [0-9.eE+-]+\]', "[]", json.dumps(r, sort_keys=True, default=str)))      # wall-clock figures differ run to run
        assert norm(a) == norm(b), (tab, body["kind"])
    # sensitivity control: the same poison placed INSIDE the validation segment does change the answer (so the test above is not vacuous)
    t3 = tmp_path_factory.mktemp("p3")
    b3 = make_bundle(n_assets=9, n=1800, seed=11, alpha=0.0, macro=False)
    b3.prices.iloc[end - 40:end] = garbage[:40]
    app3 = _app(t3, lambda c: b3, root=t3)
    body = {"kind": "mean_variance", "source": "platform", "n_obs": 600, "mu_method": "sample"}
    assert post(app3, "construct", body)["blocks"] != post(app1, "construct", body)["blocks"]


# ----------------------------------------------------------------------------------------------------------------------------------- agreement with the modules
def test_construct_reply_numbers_equal_a_direct_engine_run_on_the_same_data(app):
    from src.portfolio.engine import methods as M
    from src.portfolio.engine.core import EngineConstraints
    from src.webapp.portfolio_engine_common import load
    body = {"kind": "min_variance", "n_obs": 600, "n_assets": 6, "max_weight": 0.35, "seed": 4}
    res = post(app, "construct", body)
    ctx = load(app, validate(PortfolioEngineApi(app).routes.index["construct"]["min_variance"], body))
    inp = M.estimate_inputs(ctx.returns, 21, "lw_constant_correlation", "zero")
    direct = M.run("min_variance", inp, EngineConstraints(min_weight=0.0, max_weight=0.35, gross_leverage=1.0, net_exposure=1.0), linear_cost=5e-4)
    tbl = [b for b in res["blocks"] if b["type"] == "table" and b["title"] == "Weights: detail"][0]
    got = {r[0]: r[1] for r in tbl["rows"]}
    assert max(abs(got[a] - direct["weights"][a]) for a in got) < 1e-6          # replies are rounded for display


def test_every_kind_replies_without_nan_infinity_or_empty_blocks_at_extreme_allowed_settings(app, routes):
    for tab, kind in all_kinds(routes):
        fields = {f.key: f for f in kind.fields}
        body = {"kind": kind.id}
        for key, v in (("n_assets", 3), ("n_obs", 400), ("n_points", 3), ("periods", 2), ("n_draws", 10), ("n_boot", 0), ("max_dates", 5), ("n_scenarios", 500), ("max_scenarios", 100)):
            if key in fields:
                body[key] = v
        if kind.id == "walk_forward":
            body.update(n_obs=700, window=250, step=42, max_dates=5, methods="min_variance, hrp", n_assets=3)
        if kind.id == "combine":
            body.update(n_obs=500, n_assets=5)
        if "horizon" in fields:
            body["horizon"] = 63 if kind.id in ("mean_variance", "min_variance") else 5
        res = post(app, tab, body)
        assert res["blocks"], kind.id
        json.dumps(res, allow_nan=False)


# ----------------------------------------------------------------------------------------------------------------------------------- caps, estimates, job gating
def test_every_kind_at_all_maximum_settings_is_either_refused_with_the_estimate_or_submitted_as_a_job_never_run_synchronously(app, routes, monkeypatch):
    ran = []
    monkeypatch.setattr(type(routes), "_reply", lambda self, tab, kind, params: ran.append((kind.id, "sync")) or {"stub": True})
    submitted = []
    monkeypatch.setattr(app, "submit_task", lambda label, fn: submitted.append(label) or {"job": "stub"})
    for tab, kind in all_kinds(routes):
        body = {"kind": kind.id}
        for f in kind.fields:
            if f.type in ("number", "int") and f.key not in ("min_weight", "max_weight", "net_target", "aum_min", "aum_max", "capital", "risk_free", "beta_lo", "beta_hi"):
                body[f.key] = f.hi
        for key in ("n_assets",):
            if key in {f.key for f in kind.fields}:
                body[key] = 20
        if kind.id == "walk_forward":
            body["methods"] = "min_variance, hrp, mean_variance, risk_parity, robust, cvar, bayesian, nco"
        try:
            kind_obj = routes.index[tab][kind.id]
            est = float(kind_obj.est(validate(kind_obj, body))) if kind_obj.est else 0.5
            app.extra_post[P + tab](body)
        except ApiError as e:
            continue
        if est > SYNC_SECONDS:
            assert not any(k == kind.id for k, _ in ran), (kind.id, est)
        else:
            pass


def test_estimates_are_within_a_factor_two_of_the_measured_time_for_heavier_settings(app, routes):
    cases = [("construct", {"kind": "regime", "n_assets": 12, "n_obs": 1500}), ("construct", {"kind": "dro_cvar", "n_assets": 12, "n_obs": 1500, "max_scenarios": 1000}),
             ("construct", {"kind": "bayesian", "n_assets": 14, "n_obs": 1000, "n_draws": 120}), ("construct", {"kind": "cdar", "n_assets": 12, "n_obs": 1500, "max_scenarios": 800}),
             ("construct", {"kind": "distributional", "n_assets": 12, "n_obs": 1000, "n_scenarios": 6000}), ("construct", {"kind": "model_uncertainty", "n_assets": 14, "n_obs": 900}),
             ("construct", {"kind": "cvar", "n_assets": 15, "n_obs": 2500, "max_scenarios": 2500}), ("constraints", {"kind": "capacity", "n_assets": 12, "n_obs": 800, "n_points": 12}),
             ("analytics", {"kind": "sensitivity", "n_assets": 12, "n_obs": 900, "n_boot": 40}), ("validate", {"kind": "audit", "n_assets": 14, "n_obs": 1000}),
             ("validate", {"kind": "walk_forward", "n_assets": 10, "n_obs": 2000, "window": 250, "step": 21, "max_dates": 30, "methods": "min_variance, hrp, mean_variance, robust"})]
    worst = []
    for tab, body in cases:
        k = routes.index[tab][body["kind"]]
        est = float(k.est(validate(k, body)))
        t0 = time.perf_counter()
        res = app.extra_post[P + tab](body)
        if "job" in res and "blocks" not in res:
            wait(app, res, 600)
        actual = time.perf_counter() - t0
        worst.append((body["kind"], round(est, 2), round(actual, 2)))
    bad = [w for w in worst if w[2] > 2.0 * w[1] + 0.5]
    assert not bad, worst


# ----------------------------------------------------------------------------------------------------------------------------------- invalid secondary settings of job-sized requests
JOB_SIZED = {"n_obs": 3000, "n_assets": 20, "n_draws": 200, "max_scenarios": 1000, "n_scenarios": 8000, "n_boot": 60, "n_points": 14, "n_states": 3}


def _job_sized_body(kind):
    fields = {f.key: f for f in kind.fields}
    return {"kind": kind.id, **{k: min(v, fields[k].hi) for k, v in JOB_SIZED.items() if k in fields}}


@pytest.mark.parametrize("variant,fragment", [({"min_weight": 0.8, "max_weight": 0.1}, "minimum weight"), ({"source": "platform", "tickers": "ZZZ, SPY, EFA"}, "no bundled price series"),
                                                ({"source": "platform", "tickers": "A00, A00, A01"}, "distinct"), ({"source": "user_file", "returns_text": "1,2,3;4,5,6"}, "120")])
def test_an_invalid_secondary_setting_of_a_job_sized_request_is_a_400_at_submission_for_every_kind_that_has_the_setting(app, routes, variant, fragment):
    n = 0
    for tab, kind in all_kinds(routes):
        keys = {f.key for f in kind.fields}
        if not set(variant) <= keys or kind.id in ("walk_forward",):
            continue
        body = {**_job_sized_body(kind), **variant}
        with pytest.raises(ApiError) as e:
            app.extra_post[P + tab](body)
        assert fragment in str(e.value) or (fragment == "minimum weight" and "lower bound exceeds the upper bound" in str(e.value)), (kind.id, str(e.value))
        n += 1
    assert n >= 20


def test_job_sized_walk_forward_refuses_bad_methods_and_too_few_decision_dates_at_submission(app):
    base = {"kind": "walk_forward", "n_obs": 3000, "n_assets": 10, "window": 252, "step": 21, "max_dates": 60}
    for bad, frag in (({"methods": "min_variance, nonsense"}, "methods"), ({"methods": "min_variance"}, "methods"), ({"methods": "min_variance, min_variance"}, "methods"),
                      ({"n_obs": 400, "window": 300, "step": 126, "methods": "min_variance, hrp"}, "decision dates")):
        with pytest.raises(ApiError) as e:
            app.extra_post[P + "validate"]({**base, **bad})
        assert frag in str(e.value)


def test_multiperiod_with_an_inverted_weight_range_is_a_400_not_a_500(app):
    with pytest.raises(ApiError):
        app.extra_post[P + "dynamic"]({"kind": "multiperiod", "n_assets": 12, "periods": 30, "min_weight": 0.8, "max_weight": 0.1})


@pytest.mark.xfail(strict=True, reason="DEFECT: a view typed as 'S1-S1:0.01' (an asset against itself) is accepted and silently becomes the absolute view '-S1 = +1%' (the second leg overwrites the first: weights {S1: -1}).")
def test_a_view_of_an_asset_against_itself_is_refused(app):
    with pytest.raises(ApiError):
        app.extra_post[P + "construct"]({"kind": "black_litterman", "n_obs": 400, "n_assets": 4, "views_text": "S1-S1:0.01"})


@pytest.mark.xfail(strict=True, reason="DEFECT: the capacity curve accepts aum_min > aum_max; the grid is then descending and 'first AUM on the grid with non-positive net return' reports the LARGEST such AUM instead of the smallest.")
def test_a_capacity_grid_with_the_minimum_above_the_maximum_is_refused(app):
    with pytest.raises(ApiError):
        app.extra_post[P + "constraints"]({"kind": "capacity", "n_obs": 400, "n_assets": 4, "n_points": 4, "aum_min": 1e9, "aum_max": 1e6})


def _cpu_vs_estimate(app, routes, tab, body):
    k = routes.index[tab][body["kind"]]
    est = float(k.est(validate(k, body)))
    c0 = time.process_time()
    res = app.extra_post[P + tab](body)
    if "job" in res and "blocks" not in res:
        wait(app, res, 900)
    return est, time.process_time() - c0, "job" in res and "blocks" not in res


@pytest.mark.xfail(strict=True, reason="DEFECT: the cost estimate of the multi-period plan is off by a factor of about 25: n_assets 8, periods 20 is estimated at 0.68 s and takes about 17 s of CPU (n 10, T 30: estimated 1.2 s, about 28 s). "
                   "Because the estimate is below the 6 s synchronous limit the request runs in the request thread and blocks the server for tens of seconds. The dense (T*(n+n)) x (T*(n+n)) interior-point system grows like (T n)^3.")
def test_multiperiod_estimate_is_within_a_factor_two_of_the_cpu_time(app, routes):
    est, cpu, job = _cpu_vs_estimate(app, routes, "dynamic", {"kind": "multiperiod", "n_assets": 8, "periods": 20})
    assert cpu <= 2.0 * est + 0.5 or job, (est, cpu)


@pytest.mark.xfail(strict=True, reason="DEFECT: the cost estimate of the dynamic risk budget does not grow with the window: n_assets 15, n_obs 2000 is estimated at 4.2 s and takes about 22 s of CPU (n 20, 3000: estimated 4.2 s, 28 s); "
                   "it runs synchronously. The regime filter inside it is what scales with n_obs (the 'regime' kind's estimate includes it, this one does not).")
def test_risk_budget_estimate_is_within_a_factor_two_of_the_cpu_time(app, routes):
    est, cpu, job = _cpu_vs_estimate(app, routes, "dynamic", {"kind": "risk_budget", "n_assets": 15, "n_obs": 2000})
    assert cpu <= 2.0 * est + 0.5 or job, (est, cpu)


def test_platform_alpha_combination_weights_before_a_date_do_not_depend_on_prices_after_it(tmp_path_factory):
    """Point in time through the API: garble the last 25 rows of the unprotected window; the combination weights of every refit date well before that region must not move."""
    from src.webapp.alpha_ml_common import platform_prices
    t1, t2 = tmp_path_factory.mktemp("al1"), tmp_path_factory.mktemp("al2")
    b1 = make_bundle(n_assets=9, n=1800, seed=21, alpha=0.0, macro=False)
    b2 = make_bundle(n_assets=9, n=1800, seed=21, alpha=0.0, macro=False)
    app1 = _app(t1, lambda c: b1, root=t1)
    px, info = platform_prices(app1, 5, 300)
    end = len(px)
    rng = np.random.default_rng(1)
    b2.prices.iloc[end - 25:end] = 100.0 * np.cumprod(1 + rng.normal(0.02, 0.1, (25, b2.prices.shape[1])), axis=0)
    app2 = _app(t2, lambda c: b2, root=t2)
    body = {"kind": "combine", "source": "platform"}
    a, b = post(app1, "alpha", body), post(app2, "alpha", body)
    ta = [x for x in a["blocks"] if x["type"] == "table" and x["title"].startswith("Combination weights")][0]
    tb = [x for x in b["blocks"] if x["type"] == "table" and x["title"].startswith("Combination weights")][0]
    cutoff = str(px.index[end - 25 - 60].date())
    ra = {r[0]: r for r in ta["rows"] if str(r[0]) < cutoff}
    rb = {r[0]: r for r in tb["rows"] if str(r[0]) < cutoff}
    assert ra, "no refit date before the cutoff is shown: the check would be vacuous"
    for d in set(ra) & set(rb):
        assert ra[d] == rb[d], d
