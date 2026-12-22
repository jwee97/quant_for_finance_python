"""The /api/optionslab endpoints: strict typing (no bool/str/None/NaN as numbers), caps before work, no 500 on garbage, labelled sources, no NaN in JSON, jobs for long requests, honest cost estimates,
numbers that agree with the closed forms and identities the backend is tested against, and a catalog that lists every S16 requirement with verified-or-not references."""

from __future__ import annotations

import json

import numpy as np
import pytest

from src.webapp.api import ApiError
from tests.ml_helpers import make_bundle
from tests.test_webapp_assets_ml import _app, _safe, wait
from tests.timing import cpu_clock  # noqa: E402

P = "/api/optionslab/"


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("optionslab_api")
    bundle = make_bundle(n_assets=5, n=700, seed=3, alpha=0.0, macro=False)
    return _app(tmp, lambda config: bundle, root=tmp)


def post(app, name, body, timeout=600.0):
    res = app.extra_post[P + name](body)
    if "job" in res and set(res) <= {"job", "label", "status", "id"} | {"job"}:
        job = wait(app, res, timeout)
        assert job["status"] == "done", job.get("error")
        return _safe(job["result"])
    return _safe(res)


def refused(app, name, body, fragment=None):
    with pytest.raises(ApiError) as e:
        app.extra_post[P + name](body)
    if fragment:
        assert fragment in str(e.value), str(e.value)
    return str(e.value)


# -------------------------------------------------------------------------------------------------------------------- catalog
def test_catalog_lists_all_28_rows_with_references_limits_and_the_platform_tickers(app):
    c = _safe(app.extra_get[P + "catalog"]({}))
    assert [r["id"] for r in c["rows"]] == [f"S16.0.{i:02d}" for i in range(1, 29)]
    assert c["platform_tickers"] == ["A00", "A01", "A02", "A03", "A04"] and c["vogt_example"]["b"] == 0.1331
    assert {"gatheral_jacquier_2014", "hendriks_martini_2019", "bayer_friz_gatheral_2016", "el_euch_rosenbaum_2019", "beiglboeck_henry_labordere_penkner_2013", "kolm_ritter_2019"} <= set(c["references"])
    assert all(("verified" in r["status"]) or ("not" in r["status"].lower()) for r in c["references"].values())
    assert "abstract level" in c["references"]["bayer_friz_gatheral_2016"]["status"] and "RESTATED" in c["references"]["hendriks_martini_2019"]["status"]
    assert any("SEEDED SYNTHETIC" in x for x in c["limitations"]) and any("bias" in x.lower() for x in c["limitations"]) and len(c["limitations"]) >= 10


# ------------------------------------------------------------------------------------------------------------------ surface
def test_the_vogt_smile_is_arbitrageable_the_penalty_fit_misses_it_and_the_constrained_fit_removes_it(app):
    r = post(app, "surface", {"kind": "svi", "source": "vogt", "n_starts": 2, "n_points": 31})
    assert r["source"] == "simulated" and "Vogt" in r["description"]
    assert r["constrained"]["constraints_met"] and min(r["constrained"]["g"]) >= -1e-6 and r["constrained"]["rmse_vol"] > 1e-4
    assert r["penalty_fit"]["min_g_dense"] < -1e-3 and len(r["grid"]) == len(r["constrained"]["iv"])
    again = post(app, "surface", {"kind": "svi", "source": "vogt", "n_starts": 2, "n_points": 31})
    assert again["constrained"]["params"] == r["constrained"]["params"]
    u = post(app, "surface", {"kind": "svi", "source": "user", "k": list(np.linspace(-0.5, 0.5, 11)), "iv": [0.25 + 0.1 * x * x for x in np.linspace(-0.5, 0.5, 11)], "T": 0.5, "n_starts": 1})
    assert u["source"] == "user_file" and u["constrained"]["constraints_met"]


def test_ssvi_diagnostics_use_the_theorem_and_the_brute_force_and_the_localvol_pde_reprices_the_surface(app):
    d = post(app, "surface", {"kind": "diagnose", "rho": -0.6, "eta": 0.8, "gamma": 0.5, "theta_scale": 0.2, "expiries": [0.1, 0.25, 0.5, 1.0]})
    assert d["diagnosis"]["arbitrage_free_on_grid"] and d["theorem_4_1"]["free"] and set(d["existing_check_surface_py"]) == {"butterfly", "calendar", "free"}
    bad = post(app, "surface", {"kind": "diagnose", "rho": -0.9, "eta": 4.9, "gamma": 0.3, "theta_scale": 0.5, "expiries": [0.25, 1.0]})
    assert not bad["diagnosis"]["butterfly_free_on_grid"] and not all(bad["sufficient_butterfly"]["theta_phi_1_plus_abs_rho"][i] < 4 for i in range(2))
    lv = post(app, "surface", {"kind": "localvol", "rho": -0.6, "eta": 1.0, "gamma": 0.5, "theta_scale": 0.08, "T": 0.5})
    assert lv["max_abs_error"] < 3e-4 and lv["n_nan_local_vol"] == 0 and len(lv["pde"]) == len(lv["black_scholes"])


def test_essvi_route_fits_and_checks_the_stated_conditions_against_brute_force(app):
    r = post(app, "surface", {"kind": "essvi", "expiries": [0.1, 0.25, 0.5], "n_pairs": 400, "seed": 1})
    assert r["source"] == "simulated" and len(r["params"]) == 3 and r["conditions"]["calendar_sufficient"] and not r["infeasible_expiries"]
    assert r["condition_check"]["sufficient_but_arbitrage"] == 0 and r["condition_check"]["necessary_violated_but_free"] == 0


def test_density_route_shows_noise_turning_into_negative_probabilities(app):
    clean = post(app, "surface", {"kind": "density", "rho": -0.6, "eta": 0.8, "gamma": 0.5, "theta_scale": 0.12, "T": 0.5, "noise": 0.0})
    noisy = post(app, "surface", {"kind": "density", "rho": -0.6, "eta": 0.8, "gamma": 0.5, "theta_scale": 0.12, "T": 0.5, "noise": 2e-4})
    assert abs(clean["mass"] - 1.0) < 3e-3 and abs(clean["forward_mean"] - 1.0) < 3e-3 and clean["n_negative"] == 0 and clean["breeden_litzenberger"]["n_negative"] == 0
    assert noisy["breeden_litzenberger"]["n_negative"] > 10
    vg = post(app, "surface", {"kind": "density", "source": "vogt"})
    assert vg["n_negative"] > 0


# --------------------------------------------------------------------------------------------------------------------- rough
def test_forward_variance_route_recovers_a_flat_forward_curve_and_flags_calendar_arbitrage(app):
    flat = post(app, "rough", {"kind": "forward_variance", "source": "user", "expiries": [0.25, 0.5, 1.0, 2.0], "total_variance": [0.01, 0.02, 0.04, 0.08]})
    assert not flat["repaired"] and np.allclose(flat["xi0"], 0.04, atol=2e-3)
    bad = post(app, "rough", {"kind": "forward_variance", "source": "user", "expiries": [0.25, 0.5, 1.0], "total_variance": [0.02, 0.05, 0.04]})
    assert bad["repaired"] and bad["negative_intervals"] and any("calendar arbitrage" in w for w in bad["warnings"])
    ss = post(app, "rough", {"kind": "forward_variance", "source": "ssvi", "expiries": [0.25, 0.5, 1.0], "theta_scale": 0.04})
    assert ss["source"] == "simulated" and np.all(np.array(ss["xi0"]) > 0)


def test_rbergomi_route_reports_standard_errors_and_the_skew_scaling(app):
    r = post(app, "rough", {"kind": "rbergomi", "H": 0.1, "eta": 1.5, "rho": -0.7, "xi0": 0.04, "T": 0.5, "n_steps": 40, "n_paths": 20000, "seed": 1, "k": [-0.1, 0.0, 0.1]})
    assert r["source"] == "simulated" and len(r["iv"]) == 3 and all(s > 0 for s in r["iv_se"]) and r["iv"][0] > r["iv"][2]            # a negative skew
    assert r["skew_term_structure"]["theory_slope"] == pytest.approx(-0.4) and len(r["skew_term_structure"]["T"]) >= 4
    assert np.allclose(r["mean_V_check"]["mean"], r["mean_V_check"]["xi0"], rtol=0.15)
    again = post(app, "rough", {"kind": "rbergomi", "H": 0.1, "eta": 1.5, "rho": -0.7, "xi0": 0.04, "T": 0.5, "n_steps": 40, "n_paths": 20000, "seed": 1, "k": [-0.1, 0.0, 0.1]})
    assert again["iv"] == r["iv"]


def test_rough_heston_route_equals_heston_at_h_half_and_is_steeper_when_rough(app):
    half = post(app, "rough", {"kind": "rough_heston", "H": 0.5, "lam": 2.0, "nu": 0.5, "T": 1.0, "n_steps": 200, "k": list(np.linspace(-0.2, 0.2, 9))})
    assert np.allclose(half["iv"], half["heston_iv"], atol=2e-4)
    rough = post(app, "rough", {"kind": "rough_heston", "H": 0.1, "lam": 1.0, "nu": 0.35, "T": 0.25, "n_steps": 300, "n_u": 200, "u_max": 200, "k": list(np.linspace(-0.2, 0.2, 9))})
    assert rough["iv"][0] > rough["iv"][-1] and rough["mean_variance"]["m"][0] == pytest.approx(0.04)


def test_vol_of_vol_hurst_and_platform_routes_are_labelled_and_warn_about_noise(app):
    h = post(app, "rough", {"kind": "vol_of_vol", "source": "heston_smile", "T": 0.05})
    assert h["source"] == "simulated" and h["result"]["valid"] and h["result"]["vol_of_vol"] < h["result"]["heston_xi_over_2_sqrt_v0"]
    s = post(app, "rough", {"kind": "vol_of_vol", "source": "simulated_ou", "nu": 1.2, "n": 20000, "n_boot": 50, "seed": 2})
    assert s["result"]["vol_of_vol"] == pytest.approx(2.4, rel=0.25) and s["result"]["naive"] > s["result"]["vol_of_vol"]
    p = post(app, "rough", {"kind": "vol_of_vol", "source": "platform", "ticker": "A00", "n_boot": 30})
    assert p["source"] == "platform" and "HISTORICAL" in p["description"] and any("noisy" in w for w in p["warnings"])
    hu = post(app, "rough", {"kind": "hurst", "H": 0.3, "noise": 2.0, "n": 1500})
    assert hu["noisy"]["H"] < 0.5 * hu["clean"]["H"] and hu["clean"]["H"] == pytest.approx(0.3, abs=0.07)


# ------------------------------------------------------------------------------------------------------------------ volstrat
def test_heston_swap_route_agrees_with_its_monte_carlo(app):
    r = post(app, "volstrat", {"kind": "heston_swaps", "n_paths": 40000, "seed": 1})
    assert abs(r["monte_carlo"]["volatility_strike"] - r["volatility_swap_strike"]) < 4 * r["monte_carlo"]["volatility_strike_se"] + 3e-4
    assert r["convexity_gap"] > 0 and r["xi_grid"][0]["convexity_gap"] < r["xi_grid"][-1]["convexity_gap"]


def test_replication_route_on_flat_and_merton_worlds(app):
    r = post(app, "volstrat", {"kind": "replication", "source": "flat_bs", "sigma": 0.25, "lo": 0.1, "hi": 6.0, "n_strikes": 400})
    assert abs(r["result"]["with_flat_wings"] - r["truth"]) < 6e-4 and r["source"] == "simulated"          # 400 strikes over [0.1, 6] F: spacing error
    n = post(app, "volstrat", {"kind": "replication", "source": "merton", "n_strikes": 400, "lo": 0.1, "hi": 6.0})
    assert abs(n["result"]["with_flat_wings"] - n["truth"]) / n["truth"] < 0.01
    u = post(app, "volstrat", {"kind": "replication", "source": "user", "F": 100, "T": 0.5, "r": 0.0, "strikes": [60, 80, 90, 95, 100, 105, 110, 120, 140], "prices": [0.1, 0.6, 1.5, 2.5, 4.0, 2.4, 1.3, 0.4, 0.05]})
    assert u["source"] == "user_file" and u["result"]["strike_variance"] > 0
    val = post(app, "volstrat", {"kind": "swap_value", "T": 1.0, "t": 1.0, "realised_var": 0.09, "forward_var": 0.0, "strike_var": 0.04, "notional": 2.0})
    assert val["value"] == pytest.approx(0.1)


def test_vrp_route_recovers_the_premium_put_in_and_is_labelled_simulated(app):
    r = post(app, "volstrat", {"kind": "vrp", "n_days": 1500, "premium": 0.01, "seed": 3, "n_boot": 50})
    e = r["estimates"]["ex_post"]
    assert r["source"] == "simulated" and "put in by construction" in r["description"] and abs(e["mean"] - 0.01) < 4 * e["se"] + 2e-3
    assert e["ci95_bootstrap"][0] < e["mean"] < e["ci95_bootstrap"][1] and set(r["series"]) == {"t", "implied", "realised_forward", "har"}


def test_signals_route_reports_predictiveness_and_an_optional_backtest(app):
    r = post(app, "volstrat", {"kind": "signals", "market_days": 140, "every": 3, "backtest": True, "seed": 4})
    assert r["source"] == "simulated" and set(r["predictiveness"]) == {"rr", "term_slope", "atm_front"} and len(r["series"]["rr"]) > 20
    assert set(r["backtest"]["rows"]) == {"risk_reversal_untimed", "risk_reversal_rr_timed", "calendar_untimed", "calendar_slope_timed"} and "not evidence about a market" in r["backtest"]["note"]
    assert all(x < 0 for x in [v for v in r["series"]["rr"] if v is not None])                       # negative skew built in


def test_dispersion_and_crossasset_routes(app):
    d = post(app, "volstrat", {"kind": "dispersion", "n_worlds": 3, "n_days": 700, "corr_premium": 0.1, "seed": 1})
    assert d["result"]["recovered_corr_premium"] == pytest.approx(0.1, abs=0.04) and "INPUT" in d["reading"]
    c = post(app, "volstrat", {"kind": "crossasset", "source": "simulated", "n_obs": 1500, "n_boot": 40, "seed": 1})
    assert c["source"] == "simulated" and c["connectedness"]["total"] > 1.0 and len(c["lead_lag"]["corr"]) == 21 and len(c["connectedness"]["total_ci95"]) == 2
    pl = post(app, "volstrat", {"kind": "crossasset", "source": "platform", "tickers": ["A00", "A01", "A02"], "pair": ["A00", "A01"]})
    assert pl["source"] == "platform" and "HISTORICAL" in pl["description"] and any("no implied-volatility" in w for w in pl["warnings"])


# ------------------------------------------------------------------------------------------------------------------- hedging
def test_hedging_static_and_dynamic_and_costs_routes(app):
    s = post(app, "hedging", {"kind": "static", "vol_shock_ratio": 0.0, "shocks": [0.0025, 0.005, 0.01, 0.02]})
    assert s["result"]["levels"]["delta"]["order"] == pytest.approx(2.0, abs=0.3) and s["result"]["levels"]["delta_gamma"]["order"] > 2.7
    d = post(app, "hedging", {"kind": "dynamic", "n_paths": 2500, "seed": 1})
    assert set(d["levels"]) == {"delta", "delta_gamma", "delta_gamma_vega"} and d["levels"]["delta_gamma_vega"]["std"] < 0.3 * d["levels"]["delta"]["std"]
    assert sum(d["hist"]["delta"]["counts"]) == 2500 and "not zero" in d["reading"]
    c = post(app, "hedging", {"kind": "costs", "n_paths": 3000, "steps": 21, "cost_bps": 10})
    rows = {r["strategy"]: r for r in c["rows"]}
    assert set(rows) == {"none", "delta", "leland", "band"} and rows["delta"]["std"] < rows["none"]["std"] and rows["band"]["trades"] < rows["delta"]["trades"]


def test_rl_route_compares_the_learner_with_dynamic_programming(app):
    r = post(app, "hedging", {"kind": "rl", "n_dates": 5, "n_nodes": 21, "n_hold": 5, "n_rounds": 120, "batch": 2000, "seed": 2})
    res = r["result"]
    assert abs(res["value_error"]) < 0.1 * abs(res["value_dp"]) + 0.02 and set(res["rules"]) == {"dp", "q_learning", "delta", "no_hedge"} and "no claim" in r["warnings"][0]


def test_deep_route_is_a_job_and_returns_three_rules(app):
    pytest.importorskip("torch")
    res = app.extra_post[P + "hedging"]({"kind": "deep", "iterations": 12, "batch": 256, "steps": 8, "cost_bps": 20})
    assert "job" in res                                                                             # training is always a background job
    job = wait(app, res, 600)
    assert job["status"] == "done", job.get("error")
    rows = _safe(job["result"])["rows"]
    assert set(rows) == {"delta", "band", "deep"} and all("certainty_equivalent" in v for v in rows.values())


# ------------------------------------------------------------------------------------------------------------------ modelrisk
def test_stability_scenarios_mot_and_attribution_routes(app):
    s = post(app, "modelrisk", {"kind": "stability", "model": "merton", "n_boot": 6, "n_starts": 3, "noise": 0.002, "seed": 1})
    assert s["source"] == "simulated" and s["result"]["n_boot_ok"] >= 4 and s["result"]["true_params"]["lam"] == 0.6 and s["result"]["multi_start"]["n"] >= 2
    sc = post(app, "modelrisk", {"kind": "scenarios", "mc": {"n": 800, "horizon_days": 10, "seed": 1}})
    assert sc["result"]["worst"] < 0 and sc["result"]["monte_carlo"]["label"].startswith("HYPOTHETICAL") and len(sc["result"]["spot_vol"]) == 5
    m = post(app, "modelrisk", {"kind": "mot", "payoff": "squared_increment", "n": 31})
    assert m["lower"] == pytest.approx(m["identity_check"]["variance_difference"], abs=1e-4) and m["upper"] == pytest.approx(m["lower"], abs=1e-5)
    f = post(app, "modelrisk", {"kind": "mot", "payoff": "forward_start_call", "n": 41})
    assert f["lower"] < f["independent_increment_model_value"] < f["upper"] and f["dual_violation"] < 1e-6
    a = post(app, "modelrisk", {"kind": "attribution", "S1": 102.0, "sigma1_": 0.22, "dt_days": 2.0, "shares": 0.4})
    assert abs(a["result"]["actual"] - sum(a["result"]["components"].values()) - a["result"]["unexplained"]) < 1e-12
    p = post(app, "modelrisk", {"kind": "attribution", "simulate": True, "steps": 21, "seed": 3})
    assert p["totals"]["actual"] == pytest.approx(sum(v for k, v in p["totals"].items() if k not in ("actual", "unexplained")) + p["totals"]["unexplained"], abs=1e-9) and len(p["daily"]) == 21


def test_disagreement_route_is_a_job_and_reports_a_reserve(app):
    res = app.extra_post[P + "modelrisk"]({"kind": "disagreement", "product": "vanilla", "models": ["merton", "heston", "vg"], "market_days": 4})
    assert "job" in res
    job = wait(app, res, 600)
    assert job["status"] == "done", job.get("error")
    r = _safe(job["result"])["result"]
    assert r["n_models"] == 3 and r["reserve_half_range"] == pytest.approx(r["range"] / 2)


def test_validation_route_runs_the_suite(app):
    r = post(app, "validation", {"groups": ["limiting", "no-arbitrage"]})
    assert r["result"]["failed"] == 0 and {c["group"] for c in r["result"]["checks"]} == {"limiting", "no-arbitrage"}
    full = post(app, "validation", {})
    assert full["result"]["n"] >= 25 and full["result"]["failed"] == 0


# ------------------------------------------------------------------------------------------------------ strictness, garbage, caps
GARBAGE = [
    ("surface", {"kind": "svi", "b": True}), ("surface", {"kind": "svi", "b": "0.1"}), ("surface", {"kind": "svi", "b": None}), ("surface", {"kind": "svi", "n_points": 20.5}), ("surface", {"kind": "svi", "rho": 1.0}),
    ("surface", {"kind": "svi", "source": "user", "k": [1, 2], "iv": [1, 2]}), ("surface", {"kind": "svi", "source": "user", "k": [0.1] * 6, "iv": [True] * 6}), ("surface", {"kind": "svi", "bogus": 1}), ("surface", {"kind": "nope"}), ("surface", {"kind": "density", "source": "x"}), ("surface", {"kind": "svi", "source": "x"}), ("surface", {"kind": "svi", "source": True}),
    ("surface", {"kind": "essvi", "expiries": [1.0, 0.5]}), ("surface", {"kind": "essvi", "expiries": [0.1] * 20}), ("surface", {"kind": "localvol", "n_space": 100000}), ("surface", {"kind": "diagnose", "expiries": [1.0, 0.5]}),
    ("rough", {"kind": "rbergomi", "H": 1.5}), ("rough", {"kind": "rbergomi", "n_paths": 10 ** 9}), ("rough", {"kind": "rbergomi", "n_steps": 100000}), ("rough", {"kind": "rbergomi", "eta": float("inf")}), ("rough", {"kind": "rbergomi", "k": []}),
    ("rough", {"kind": "rbergomi", "skew_term": "yes"}), ("rough", {"kind": "rough_heston", "H": 0.7}), ("rough", {"kind": "rough_heston", "n_steps": 10 ** 6}), ("rough", {"kind": "rough_heston", "rho": 1}), ("rough", {"kind": "rough_heston", "k": [0.1, 0.2]}),
    ("rough", {"kind": "forward_variance", "source": "user", "expiries": [0.5, 0.25], "total_variance": [0.01, 0.02]}), ("rough", {"kind": "forward_variance", "source": "user", "expiries": [0.5, 1.0], "total_variance": [0.01]}),
    ("rough", {"kind": "vol_of_vol", "source": "platform", "ticker": "NOPE"}), ("rough", {"kind": "vol_of_vol", "source": "user", "k": [0.1] * 6, "iv": [0.2] * 6}), ("rough", {"kind": "hurst", "n": 10 ** 7}),
    ("volstrat", {"kind": "heston_swaps", "xi": 0}), ("volstrat", {"kind": "heston_swaps", "n_paths": 10 ** 9}), ("volstrat", {"kind": "replication", "source": "user", "strikes": [1, 2], "prices": [1, 2]}), ("volstrat", {"kind": "swap_value", "T": 1, "t": 2}),
    ("volstrat", {"kind": "vrp", "n_days": 10 ** 7}), ("volstrat", {"kind": "vrp", "horizon": 2}), ("volstrat", {"kind": "signals", "market_days": 10 ** 6}), ("volstrat", {"kind": "signals", "every": 1}), ("volstrat", {"kind": "signals", "backtest": "yes"}),
    ("volstrat", {"kind": "dispersion", "n_worlds": 10 ** 6}), ("volstrat", {"kind": "crossasset", "tickers": ["A00"]}), ("volstrat", {"kind": "crossasset", "tickers": ["A00", "A00"]}), ("volstrat", {"kind": "crossasset", "source": "platform", "pair": ["A00", "ZZ"]}),
    ("hedging", {"kind": "static", "shocks": [0.5, 0.6, 0.7]}), ("hedging", {"kind": "static", "shocks": [0.01]}), ("hedging", {"kind": "dynamic", "horizon": 5}), ("hedging", {"kind": "dynamic", "levels": ["x"]}), ("hedging", {"kind": "dynamic", "levels": []}),
    ("hedging", {"kind": "dynamic", "n_paths": 10 ** 9}), ("hedging", {"kind": "dynamic", "call": "yes"}), ("hedging", {"kind": "dynamic", "cost_bps": -1}), ("hedging", {"kind": "costs", "steps": 10 ** 6}), ("hedging", {"kind": "rl", "n_nodes": 10 ** 5}),
    ("hedging", {"kind": "rl", "n_dates": 1}), ("hedging", {"kind": "deep", "iterations": 10 ** 6}), ("hedging", {"kind": "dynamic", "S": 0}), ("hedging", {"kind": "dynamic", "sigma": None}),
    ("modelrisk", {"kind": "stability", "model": "nope"}), ("modelrisk", {"kind": "stability", "n_boot": 10 ** 6}), ("modelrisk", {"kind": "stability", "noise": 5}), ("modelrisk", {"kind": "disagreement", "models": ["merton"]}),
    ("modelrisk", {"kind": "disagreement", "models": ["merton", "merton"]}), ("modelrisk", {"kind": "disagreement", "paths": 10 ** 9}), ("modelrisk", {"kind": "scenarios", "legs": []}), ("modelrisk", {"kind": "scenarios", "legs": [{"K": 100, "T": 1}]}),
    ("modelrisk", {"kind": "scenarios", "legs": [{"K": 100, "T": 1, "qty": 0}]}), ("modelrisk", {"kind": "scenarios", "legs": [{"K": 100, "T": 1, "qty": 1, "x": 1}]}), ("modelrisk", {"kind": "scenarios", "legs": [{"K": True, "T": 1, "qty": 1}]}),
    ("modelrisk", {"kind": "scenarios", "legs": [{"K": 100, "T": 1, "qty": 1}] * 100}), ("modelrisk", {"kind": "scenarios", "spot_shocks": [-2.0, 0, 1]}), ("modelrisk", {"kind": "scenarios", "mc": {"n": 10 ** 9}}),
    ("modelrisk", {"kind": "scenarios", "mc": {"corr": [[1, 2, 0], [2, 1, 0], [0, 0, 1]]}}), ("modelrisk", {"kind": "scenarios", "mc": {"corr": [[1, 0.9, 0.9], [0.9, 1, -0.9], [0.9, -0.9, 1]]}}), ("modelrisk", {"kind": "scenarios", "mc": {"df": 1.0}}),
    ("modelrisk", {"kind": "scenarios", "mc": "x"}), ("modelrisk", {"kind": "mot", "T2": 0.1}), ("modelrisk", {"kind": "mot", "sigma2": 0.05}), ("modelrisk", {"kind": "mot", "n": 10 ** 6}), ("modelrisk", {"kind": "mot", "payoff": "nope"}),
    ("modelrisk", {"kind": "attribution", "dt_days": 10 ** 6}), ("modelrisk", {"kind": "attribution", "sigma0": [0.2, 0.2]}), ("modelrisk", {"kind": "attribution", "S0": float("nan")}), ("modelrisk", {"kind": "attribution", "simulate": True, "steps": 10 ** 6}),
    ("validation", {"groups": ["x"]}), ("validation", {"groups": []}), ("validation", {"bogus": 1}),
]


@pytest.mark.parametrize("name,body", GARBAGE)
def test_garbage_is_refused_with_a_message_never_an_internal_error(app, name, body):
    refused(app, name, body)


@pytest.mark.parametrize("name", ["surface", "rough", "volstrat", "hedging", "modelrisk", "validation"])
@pytest.mark.parametrize("body", [[], "x", 5, None])
def test_a_non_object_body_is_refused(app, name, body):
    refused(app, name, body, "JSON object")


def test_random_fuzz_of_every_route_never_raises_anything_but_apierror(app):
    rng = np.random.default_rng(0)
    junk = [None, True, False, "", "x", -1, 0, 1, 2.5, 1e300, float("nan"), [], [1, 2], {}, {"a": 1}, [[1, 2], [3]], [None], [{"K": "a"}]]
    keys = ["kind", "source", "H", "eta", "rho", "T", "n_steps", "n_paths", "k", "iv", "legs", "models", "payoff", "n", "n_boot", "levels", "shocks", "mc", "expiries", "tickers", "pair", "total_variance", "strikes", "prices", "noise"]
    small = {"surface": {"n_starts": 1, "n_points": 9, "n_pairs": 200, "n_space": 101, "n_time": 20}, "rough": {"n_paths": 1000, "n_steps": 20, "n_boot": 0, "n": 200, "n_u": 40},
             "volstrat": {"n_worlds": 2, "n_days": 400, "market_days": 120, "every": 10, "n_boot": 0}, "hedging": {"n_paths": 200, "steps": 2, "n_rounds": 20, "batch": 500, "n_dates": 3, "n_nodes": 15, "iterations": 10},
             "modelrisk": {"n_boot": 0, "n_starts": 0, "n": 11, "market_days": 3, "paths": 5000, "steps": 2}, "validation": {}}
    for name in ("surface", "rough", "volstrat", "hedging", "modelrisk", "validation"):
        for _ in range(40):
            body = dict(small[name])
            body.update({keys[int(rng.integers(len(keys)))]: junk[int(rng.integers(len(junk)))] for _ in range(int(rng.integers(1, 4)))})
            try:
                res = app.extra_post[P + name](body)
                if "job" not in res:
                    json.dumps(res, allow_nan=False)
            except ApiError:
                pass


def test_over_cap_requests_are_refused_before_any_work_is_done(app):
    t = cpu_clock()
    refused(app, "rough", {"kind": "rbergomi", "n_paths": 10 ** 8, "n_steps": 200})
    refused(app, "modelrisk", {"kind": "mot", "n": 5000})
    refused(app, "volstrat", {"kind": "dispersion", "n_worlds": 500})
    refused(app, "hedging", {"kind": "rl", "n_nodes": 500})
    refused(app, "surface", {"kind": "localvol", "n_space": 10 ** 6, "n_time": 10 ** 6})
    assert cpu_clock() - t < 2.0


def test_long_requests_run_as_jobs_with_an_honest_label_and_short_ones_do_not(app):
    long = app.extra_post[P + "rough"]({"kind": "rbergomi", "n_paths": 150_000, "n_steps": 150, "seed": 1, "skew_term": False})
    assert "job" in long
    job = wait(app, long, 600)
    assert job["status"] == "done", job.get("error")
    quick = app.extra_post[P + "rough"]({"kind": "rbergomi", "n_paths": 2000, "n_steps": 20, "seed": 1})
    assert "job" not in quick


def test_cost_estimates_are_not_wildly_optimistic(app):
    """The estimate decides sync versus job: a request that takes much longer than estimated would block the server. Measured on this machine (shared, so allow a factor)."""
    from src.webapp.options_lab_api import OptionsLabApi
    lab = OptionsLabApi(app)
    cases = [("rough", {"kind": "rbergomi", "n_paths": 30_000, "n_steps": 60, "seed": 1}), ("rough", {"kind": "rough_heston", "n_steps": 300, "n_u": 200, "H": 0.2}), ("hedging", {"kind": "dynamic", "n_paths": 4000, "steps": 21, "seed": 1}),
             ("hedging", {"kind": "rl", "n_dates": 6, "n_nodes": 25, "n_rounds": 150, "batch": 2000}), ("modelrisk", {"kind": "mot", "n": 41}), ("volstrat", {"kind": "dispersion", "n_worlds": 3, "n_days": 700}),
             ("modelrisk", {"kind": "stability", "model": "merton", "n_boot": 6, "seed": 1}), ("surface", {"kind": "svi", "source": "vogt", "n_starts": 2}), ("surface", {"kind": "localvol", "n_space": 701, "n_time": 200})]
    for name, body in cases:
        est = getattr(lab, "_est_" + name)(body)
        t0 = cpu_clock()
        getattr(lab, "_run_" + name)(body)
        took = cpu_clock() - t0
        assert took < 2.5 * est + 1.0, (name, body, est, took)


def test_every_response_is_strict_json_with_a_source_label(app):
    for name, body in (("surface", {"kind": "svi", "source": "vogt", "n_starts": 1}), ("rough", {"kind": "hurst"}), ("volstrat", {"kind": "swap_value"}), ("hedging", {"kind": "static"}), ("modelrisk", {"kind": "mot", "n": 21}), ("validation", {"groups": ["limiting"]})):
        r = post(app, name, body)
        assert r["source"] in ("simulated", "platform", "user_file", "mixed") and isinstance(r["warnings"], list) and isinstance(r["notes"], list)
