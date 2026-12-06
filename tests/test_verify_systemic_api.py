"""Independent verification of the /api/systemic endpoints (S12): strict JSON typing on EVERY numeric key of every route (bool, string, null, NaN, infinity are refused with a client error, never accepted, never a crash), garbage
fuzz on every key, caps checked before allocation, long requests become jobs, no NaN in any reply, honest source labels, the platform-calibration labelling, catalog and reference honesty."""

from __future__ import annotations

import copy
import json
import math
import signal
import time

import numpy as np
import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait

P = "/api/systemic/"
GARBAGE = [None, "x", "", [], {}, True, False, float("nan"), float("inf"), -float("inf"), 1e308, -1e308, 10 ** 30, "NaN", [1, 2, 3], {"a": 1}, [None], [[1, 2], [3]], [float("nan")], "\x00", -1, 0, 2.5, [[]], [[1]]]
NOT_NUMBERS = [True, False, "1", "", None, float("nan"), float("inf"), -float("inf"), [1], {"a": 1}]


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("sys_verify_api")
    bundle = make_bundle(n_assets=6, n=500, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


class Timeout(Exception):
    pass


def call(app, name, body, seconds=40):
    def handler(signum, frame):
        raise Timeout(f"{name} {str(body)[:120]} did not answer in {seconds}s")
    old = signal.signal(signal.SIGALRM, handler)
    signal.alarm(seconds)
    try:
        return app.extra_post[P + name](body)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


# a valid body per (route, view): every numeric leaf is then mutated
BASES = {
    "measure/covar": ("measure", {"kind": "covar", "n_obs": 300, "rho": 0.5, "sd_x": 0.01, "sd_y": 0.02, "mu_x": 0.0, "mu_y": 0.0, "nu": 5.0, "seed": 1, "q": 0.05, "method": "quantreg", "n_boot": 12, "block": 1, "family": "normal", "source": "simulated"}),
    "measure/mes": ("measure", {"kind": "mes", "n_obs": 300, "rho": 0.5, "q": 0.05, "n_boot": 5, "block": 2, "seed": 1}),
    "measure/rolling": ("measure", {"kind": "rolling_covar", "n_obs": 400, "window": 150, "step": 50, "q": 0.05, "method": "empirical"}),
    "measure/lrmes": ("measure", {"kind": "lrmes", "sd_m": 0.02, "sd_i": 0.025, "rho": 0.6, "h": 30, "decline": 0.2, "n_sim": 5000, "seed": 1}),
    "measure/srisk": ("measure", {"kind": "srisk", "k": 0.08, "firms": [{"name": "A", "equity": 100.0, "debt": 900.0, "lrmes": 0.5}]}),
    "liquidity/lvar": ("liquidity", {"kind": "lvar", "mode": "exogenous", "values": [1e6, 2e6], "vols": [0.01, 0.02], "correlation": 0.3, "alpha": 0.99, "spread_mean": 0.001, "spread_sd": 0.0005, "horizon": 1, "spread_correlation": 1.0}),
    "liquidity/lvar_endo": ("liquidity", {"kind": "lvar", "mode": "endogenous", "values": [3e6, 2e6], "vols": [0.01, 0.02], "adv": [1e6, 2e6], "participation": 0.1, "adv_haircut": 0.2, "eta": 0.142, "beta": 0.6, "gamma": 0.3, "vol_multiplier": 1.0}),
    "liquidity/horizon": ("liquidity", {"kind": "horizon", "values": [1e6, 2e6], "adv": [1e6, 5e6], "participation": 0.1, "shares": [0.5, 0.9], "adv_haircut": 0.1, "cost_budget_bps": 15.0, "sigma_daily": [0.01, 0.02]}),
    "stress/reverse": ("stress", {"kind": "reverse", "exposures": [1e6, -2e5], "vols": [0.01, 0.02], "correlation": 0.3, "loss": 5e4, "seed": 1}),
    "stress/quad": ("stress", {"kind": "reverse", "mode": "quadratic", "exposures": [1e6, -2e5], "vols": [0.01, 0.02], "correlation": 0.3, "loss": 5e4, "gamma": [[-1e7, 0], [0, -1e7]], "delta": [1e6, -2e5], "seed": 1}),
    "stress/correlation": ("stress", {"kind": "correlation", "n_obs": 800, "rho": 0.6, "q": 0.05, "seed": 2}),
    "stress/copula": ("stress", {"kind": "copula", "rho": 0.5, "nu": 4.0, "qs": [0.05, 0.01]}),
    "stress/mixture": ("stress", {"kind": "mixture", "weights": [0.8, 0.2], "regimes": [{"vols": [0.01, 0.01], "correlation": 0.2}, {"vols": [0.03, 0.03], "correlation": 0.7}]}),
    "stress/fr": ("stress", {"kind": "forbes_rigobon", "rho_conditional": 0.6, "variance_ratio": 3.0}),
    "firesale/linear": ("firesale", {"kind": "linear", "system": {"n_agents": 10, "n_assets": 3, "seed": 1, "position": 100.0, "depth_total": 20000.0, "margin_low": 0.15, "margin_high": 0.3}, "shock_first": -0.05}),
    "firesale/equilibrium": ("firesale", {"kind": "equilibrium", "system": {"n_agents": 10, "n_assets": 3, "seed": 1}, "shock_first": -0.05, "margin_sensitivity": 0.5}),
    "firesale/overlap": ("firesale", {"kind": "overlap", "system": {"n_agents": 10, "n_assets": 3, "seed": 1}, "max_overlap_rows": 5}),
    "firesale/spiral": ("firesale", {"kind": "spiral", "n_agents": 10, "position": 100.0, "margin": 0.25, "depth": 4000.0, "shock": -0.05, "margin_sensitivity": 0.0, "rounds": 20}),
    "firesale/endogenous": ("firesale", {"kind": "endogenous", "B0": 0.5, "phi": 2.0, "x0": 0.05, "k": 0.2}),
    "firesale/funding": ("firesale", {"kind": "funding_market", "n_agents": 10, "position": 100.0, "margin": 0.25, "depth": 8000.0, "shock": -0.02, "margin_increase": 0.02, "depth_factor": 0.5}),
    "firesale/induced": ("firesale", {"kind": "induced", "B": [[0.1, 0.05], [0.05, 0.1]], "sigma0": [[1e-4, 0], [0, 1e-4]]}),
    "clearing/clearing": ("clearing", {"kind": "clearing", "network": {"n": 6, "density": 0.5, "seed": 1, "liability_scale": 10.0, "external_share": 0.5, "asset_cover": 1.0}, "node": 0, "shock": 4.0, "alpha": 1.0, "beta": 1.0}),
    "clearing/gy": ("clearing", {"kind": "gy", "network": {"n": 6, "seed": 1}, "node": 0, "shock": 4.0}),
    "clearing/furfine": ("clearing", {"kind": "furfine", "exposures": [[0, 0, 0], [3, 0, 0], [0, 3, 0]], "capital": [2, 2, 2], "initial_failures": [0], "lgd": 1.0}),
    "clearing/debtrank": ("clearing", {"kind": "debtrank", "exposures": [[0, 0, 0], [3, 0, 0], [0, 3, 0]], "capital": [2, 2, 2], "distress": [1, 0, 0]}),
    "agents/clearing": ("agents", {"n_agents": 10, "n_assets": 2, "seed": 1, "depth_total": 8000.0, "shock": -0.05, "mode": "clearing", "rounds": 20, "position": 100.0, "size_sigma": 0.5, "margin_low": 0.15, "margin_high": 0.3, "maintenance_gap": 0.0, "concentration": 2.0}),
    "collateral/forced": ("collateral", {"kind": "forced", "value": 100.0, "debt": 90.0, "haircut": 0.2, "penalty": 0.05}),
    "collateral/call": ("collateral", {"kind": "margin_call", "units": 10.0, "debt": 700.0, "haircut": 0.3}),
    "collateral/state": ("collateral", {"kind": "state", "values": [100.0, 50.0], "haircuts": [0.2, 0.3], "debt": 90.0}),
    "collateral/cashflow": ("collateral", {"kind": "cashflow", "values": [1e6, 2e6], "adv": [1e6, 5e6], "sigma": [0.01, 0.02], "demands": [5e5, 5e5], "cash": 1e5, "participation": 0.1, "policy": "pro_rata", "adv_haircut": 0.0, "spread": 0.0004, "eta": 0.142, "beta": 0.6}),
    "collateral/redemption": ("collateral", {"kind": "redemption", "weights": [0.5, 0.5], "aum": 1e7, "redemption": 0.1, "adv": [1e6, 5e6], "sigma": [0.01, 0.02], "cash": 0.0, "participation": 0.1}),
    "scenario": ("scenario", {"values": {"n_agents": 12, "n_assets": 3, "depth_total": 20000.0}, "include_engine": False}),
}


def leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, path + (i,))
    else:
        yield path, obj


def put(obj, path, value):
    o = copy.deepcopy(obj)
    t = o
    for p in path[:-1]:
        t = t[p]
    t[path[-1]] = value
    return o


@pytest.mark.parametrize("key", sorted(BASES))
def test_base_bodies_are_valid_json_safe_and_labelled(app, key):
    name, body = BASES[key]
    r = call(app, name, body)
    r = wait(app, r)["result"] if isinstance(r, dict) and "job" in r else r
    _safe(r)
    assert r["source"] in ("simulated", "platform", "user_file", "user") and r.get("kind", "").startswith("systemic")
    assert r.get("warnings") or r.get("notes")


@pytest.mark.parametrize("key", sorted(BASES))
def test_every_numeric_leaf_refuses_bool_string_null_nan_and_infinity_with_a_client_error(app, key):
    """Strict typing: a boolean, a string, null, NaN or infinity must never be read as a number. (Exemptions: settings documented as nullable.)"""
    name, body = BASES[key]
    nullable = {"cost_budget_bps", "half_width", "spread_quantile", "nu"}
    accepted = []
    for path, v in leaves(body):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            continue
        for bad in NOT_NUMBERS:
            if bad is None and (path[-1] in nullable or (name, path[-1]) == ("clearing", "shock")):          # clearing: a null shock means 'no shock' (optional key)
                continue
            mutated = put(body, path, bad)
            try:
                r = call(app, name, mutated)
                accepted.append((path, repr(bad)))
            except ApiError:
                pass
            except Timeout:
                raise
    assert not accepted, accepted


@pytest.mark.parametrize("key", sorted(BASES))
def test_garbage_for_every_key_is_a_client_error_or_a_safe_reply_never_a_crash_or_a_hang(app, key):
    name, body = BASES[key]
    crashes = []
    t0 = time.time()
    for path, v in list(leaves(body)):
        for g in GARBAGE:
            mutated = put(body, path, g)
            try:
                r = call(app, name, mutated)
                if isinstance(r, dict) and "job" in r:
                    r = wait(app, r)
                    assert r["status"] in ("done", "error")
                    r = r.get("result")
                if r is not None:
                    _safe(r)
            except ApiError:
                pass
            except Exception as e:                                 # anything else would be an HTTP 500
                crashes.append((path, repr(g)[:30], type(e).__name__, str(e)[:100]))
    # whole-body garbage and unknown keys
    for g in GARBAGE:
        try:
            call(app, name, g)
        except ApiError:
            pass
        except Exception as e:
            crashes.append(("<body>", repr(g)[:30], type(e).__name__, str(e)[:100]))
    with pytest.raises(ApiError):
        call(app, name, {**body, "no_such_setting": 1})
    assert not crashes, crashes[:10]
    assert time.time() - t0 < 600


def test_caps_are_enforced_before_allocation_with_a_fast_refusal(app):
    t0 = time.time()
    big = [
        ("measure", {"kind": "covar", "n_obs": 10 ** 9}), ("measure", {"kind": "covar", "n_obs": 5000, "n_boot": 10 ** 6}), ("measure", {"kind": "lrmes", "n_sim": 10 ** 10}), ("measure", {"kind": "rolling_covar", "n_obs": 5000, "window": 100, "step": 0}),
        ("liquidity", {"kind": "lvar", "values": [1.0] * 61, "vols": [0.01] * 61}), ("liquidity", {"kind": "horizon", "values": [1e6] * 100000, "adv": [1e6] * 100000}),
        ("liquidity", {"kind": "lvar", "mode": "endogenous", "values": [1e12], "vols": [0.01], "adv": [1e3]}),
        ("stress", {"kind": "reverse", "exposures": [1.0] * 31, "vols": [0.01] * 31, "loss": 1.0}), ("firesale", {"system": {"n_agents": 10 ** 6, "n_assets": 3}}), ("firesale", {"system": {"n_agents": 5000, "n_assets": 20}}),
        ("firesale", {"kind": "spiral", "n_agents": 10 ** 12}), ("clearing", {"network": {"n": 10 ** 6}}), ("clearing", {"kind": "furfine", "exposures": [[0] * 301] * 301, "capital": [1] * 301, "initial_failures": [0]}),
        ("agents", {"n_agents": 10 ** 7}), ("agents", {"n_agents": 2000, "n_assets": 21}), ("agents", {"rounds": 10 ** 6}), ("collateral", {"kind": "cashflow", "values": [1.0] * 201, "adv": [1.0] * 201, "sigma": [0.0] * 201, "demands": [1.0]}),
        ("collateral", {"kind": "cashflow", "values": [1.0], "adv": [1.0], "sigma": [0.0], "demands": [1.0] * 501}), ("scenario", {"values": {"n_agents": 10 ** 6}}),
    ]
    for name, body in big:
        with pytest.raises(ApiError):
            call(app, name, body, seconds=10)
    assert time.time() - t0 < 30


def test_a_long_request_is_a_job_not_a_blocked_request(app):
    t0 = time.time()
    r = call(app, "agents", {"n_agents": 2000, "n_assets": 20, "rounds": 500})
    assert isinstance(r, dict) and "job" in r and time.time() - t0 < 5                                      # returned immediately with a job id
    job = wait(app, r)
    assert job["status"] == "done"
    res = _safe(job["result"])
    assert res["source"] == "simulated" and res["conservation"]["units_max_relative_error"] < 1e-12
    m = call(app, "measure", {"kind": "covar", "n_obs": 5000, "n_boot": 200, "method": "quantreg"})
    assert "job" in m                                                                                        # estimated above the synchronous limit


# ------------------------------------------------------------------------------------------------------------------------------------ labelling, honesty
@pytest.mark.xfail(strict=True, reason="DEFECT (honest labelling, S12.0.21): with calibrate_from_platform the platform evidence is attached by evidence.setdefault even when the user supplied a different value (vol_daily 0.1 vs the estimate 0.0115): the user's number is reported CALIBRATED")
def test_calibration_from_platform_prices_does_not_relabel_a_value_the_user_chose(app):
    """A user-chosen vol_daily must stay 'hypothetical (value chosen by the user)'; the platform's estimate is evidence for the platform's number, not for a different one."""
    r = _safe(call(app, "scenario", {"values": {"vol_daily": 0.1}, "calibrate_from_platform": True, "include_engine": False}))
    row = next(p for p in r["parameters"] if p["name"] == "vol_daily")
    cal = r["calibration"]["vol_daily"]
    assert row["value"] == 0.1 and abs(cal - 0.1) > 1e-3
    assert row["status"] == "hypothetical", f"the user's 0.1 was labelled {row['status']!r} with the evidence of a platform estimate of {cal:.4f}"


def test_calibration_from_platform_labels_the_estimate_as_calibrated_with_evidence_and_the_scenario_stays_hypothetical(app):
    r = _safe(call(app, "scenario", {"calibrate_from_platform": True, "include_engine": False}))
    rows = {p["name"]: p for p in r["parameters"]}
    for k in ("vol_daily", "correlation"):
        assert rows[k]["status"] == "calibrated" and rows[k]["evidence"]["source"] and rows[k]["value"] == pytest.approx(r["calibration"][k])
    assert r["presentation"]["claim_level"] == "hypothetical" and r["presentation"]["is_prediction"] is False
    assert any("not a forecast" in w or "illustration" in w for w in r["warnings"])
    # the estimate is of the past sample: recompute from the bundled prices independently
    frame = app.builder.default_bundle().prices.pct_change().iloc[1:]
    sub = frame[list(frame.columns[:6])].dropna().iloc[-750:]
    assert r["calibration"]["vol_daily"] == pytest.approx(float(sub.std(ddof=1).mean()), rel=1e-9)


def test_scenario_refuses_bad_tickers_and_bad_evidence_shapes(app):
    for body in ({"calibrate_from_platform": True, "tickers": ["ZZZ", "A00"]}, {"calibrate_from_platform": True, "tickers": ["A00"]}, {"calibrate_from_platform": "yes"}, {"evidence": {"depth_total": {"source": "x", "unknown": 1}}},
                 {"evidence": {"depth_total": "text"}}, {"values": []}, {"calibrate_from_platform": True, "rows": 10}):
        with pytest.raises(ApiError):
            call(app, "scenario", {**body, "include_engine": False})


def test_hypothetical_scenario_reply_says_it_is_not_a_forecast_in_every_channel(app):
    r = _safe(call(app, "scenario", {"include_engine": False}))
    text = json.dumps([r["warnings"], r["notes"], r["presentation"]["statement"], r["caveats"]])
    assert "not a forecast" in text or "not a prediction" in text
    assert r["presentation"]["is_prediction"] is False and r["presentation"]["claim_level"] == "hypothetical"
    assert not any(p["status"] == "calibrated" for p in r["parameters"])


def test_lrmes_underflow_never_reaches_json_as_nan(app):
    """lrmes_static_normal returns NaN beyond ~38 sd (a defect, see test_verify_systemic_measures): through the API it must still be a refusal and never NaN in a reply."""
    with pytest.raises(ApiError):
        call(app, "measure", {"kind": "lrmes", "sd_m": 0.0005, "sd_i": 0.01, "rho": 0.5, "h": 1, "decline": 0.4, "n_sim": 1000})
    with pytest.raises(ApiError) as e:
        call(app, "measure", {"kind": "srisk", "lrmes_method": "static_normal", "sd_m": 0.01, "h": 1, "decline": 0.4, "firms": [{"name": "C", "equity": 50, "debt": 800, "sd_i": 0.02, "rho": 0.7}]})
    assert str(e.value)


def test_source_labels_distinguish_simulated_historical_and_user_numbers(app):
    sim = call(app, "measure", {"kind": "covar", "n_obs": 300})
    plat = call(app, "measure", {"kind": "mes", "source": "platform", "x_ticker": "EW", "y_ticker": "A00"})
    x = list(np.random.default_rng(0).standard_normal(120) * 0.01)
    usr = call(app, "measure", {"kind": "covar", "source": "user", "x": x, "y": x, "method": "empirical_band"})
    assert (sim["source"], plat["source"], usr["source"]) == ("simulated", "platform", "user_file")
    assert "SIMULATED" in sim["description"] and "HISTORICAL" in plat["description"] and "your" in usr["description"]
    assert call(app, "firesale", {"kind": "linear"})["source"] == "simulated" and call(app, "firesale", {"kind": "linear", "system": {"holdings": [[1.0, 2.0], [2.0, 1.0]], "debt": [1.0, 1.0], "depth": [10.0, 10.0]}})["source"] == "user_file"


def test_point_in_time_through_the_api_rolling_platform_series_future_rewritten(app):
    rng = np.random.default_rng(6)
    x = rng.standard_normal(600) * 0.01
    y = 0.4 * x + rng.standard_normal(600) * 0.01
    body = {"kind": "rolling_covar", "source": "user", "x": list(x), "y": list(y), "window": 200, "step": 20, "method": "quantreg"}
    a = call(app, "measure", body)
    x2, y2 = x.copy(), y.copy()
    x2[400:], y2[400:] = 0.5, -0.5 + rng.standard_normal(200)
    b = call(app, "measure", {**body, "x": list(x2), "y": list(y2)})
    keep = [i for i, t in enumerate(a["result"]["index"]) if t <= 399]
    assert len(keep) >= 8 and [a["result"]["covar"][i] for i in keep] == [b["result"]["covar"][i] for i in keep]


def test_catalog_rows_parameters_references_and_no_overclaim(app):
    c = _safe(app.extra_get[P + "catalog"]({}))
    assert [r["id"] for r in c["rows"]] == [f"S12.0.{i:02d}" for i in range(1, 22)]
    refs = c["references"]
    bad = [k for k, v in refs.items() if not (v["status"].startswith("verified") or "not verified" in v["status"].lower())]
    assert not bad
    assert all("replicat" not in v["status"].lower() or "not replicat" in v["status"].lower() or "NOT" in v["status"] for v in refs.values())
    assert {p["name"] for p in c["parameters"]} == {"n_agents", "n_assets", "seed", "position", "size_sigma", "margin_low", "margin_high", "concentration", "dollar_scale", "depth_total", "shock", "haircut", "penalty", "vol_daily", "correlation",
                                                    "adv_dollars", "participation", "adv_haircut", "redemption_share", "cash_buffer", "engine_leverage", "engine_maintenance"}
    assert any("No empirical validation" in x for x in c["limitations"])


@pytest.mark.xfail(strict=True, reason="DEFECT (minor): n_boot between 1 and 9 is accepted by the range check (0..200) but bootstrap_covar then refuses with 'the bootstrap failed on most resamples' although every resample worked (the threshold max(10, n_boot//2) exceeds n_boot)")
def test_a_small_bootstrap_count_is_either_refused_up_front_or_answered(app):
    r = call(app, "measure", {"kind": "covar", "n_obs": 300, "method": "empirical_band", "n_boot": 5, "seed": 1})
    assert "bootstrap" in r["estimates"]
