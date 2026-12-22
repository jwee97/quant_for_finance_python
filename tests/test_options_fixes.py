"""Fixes after the independent verification of section 16 (round 1): submission-time validation of job-sized requests, the cross-asset and eSSVI cost estimates measured against the run time, the closed-form
variance of the integrated Heston variance, the eSSVI boundary, the strict boolean of the attribution view, the paths range of the pricing-model disagreement and the displayed tolerance of the validation rows."""

from __future__ import annotations


import numpy as np
import pytest

from src.derivatives import arbfree, pricing_validation, volstrat
from src.webapp import options_lab_api
from tests.test_options_lab_api import P, app, refused  # noqa: F401
from tests.timing import cpu_clock  # noqa: E402


# ------------------------------------------------------------------------------------------------------------------ submission-time validation
LONG = {
    "surface": [{"kind": "svi", "n_starts": 8}, {"kind": "svi", "n_starts": 8, "source": "user"}],
    "rough": [{"kind": "rbergomi", "n_steps": 200, "n_paths": 200000}, {"kind": "rough_heston", "n_steps": 600, "n_u": 400, "compare_heston": True}],
    "volstrat": [{"kind": "signals", "market_days": 400, "every": 2, "backtest": True}, {"kind": "dispersion", "n_worlds": 30, "n_days": 2000}, {"kind": "crossasset", "source": "simulated", "n_boot": 300, "p": 5, "n_obs": 5000}],
    "hedging": [{"kind": "costs", "n_paths": 40000, "steps": 252}, {"kind": "rl", "n_rounds": 600, "batch": 8000, "n_dates": 20, "n_nodes": 61}],
    "modelrisk": [{"kind": "stability", "model": "heston", "n_boot": 40, "n_starts": 10}],
}


def test_the_long_requests_used_below_really_are_jobs(app):
    api = options_lab_api.OptionsLabApi(app)
    for name, bodies in LONG.items():
        for body in bodies:
            assert getattr(api, "_est_" + name)(dict(body)) > options_lab_api.SYNC_SECONDS, (name, body)


@pytest.mark.parametrize("name,body,bad", [
    ("rough", {"kind": "rbergomi", "n_steps": 200, "n_paths": 200000}, {"H": "rough"}),
    ("rough", {"kind": "rbergomi", "n_steps": 200, "n_paths": 200000}, {"eta": True}),
    ("rough", {"kind": "rough_heston", "n_steps": 600, "n_u": 400, "compare_heston": True}, {"lam": None}),
    ("rough", {"kind": "rough_heston", "n_steps": 600, "n_u": 400, "compare_heston": True}, {"nu": float("nan")}),
    ("surface", {"kind": "svi", "n_starts": 8}, {"rho": "x"}),
    ("surface", {"kind": "svi", "n_starts": 8}, {"noise": 5.0}),
    ("volstrat", {"kind": "dispersion", "n_worlds": 30, "n_days": 2000}, {"n_assets": 1000}),
    ("volstrat", {"kind": "dispersion", "n_worlds": 30, "n_days": 2000}, {"cost": "high"}),
    ("volstrat", {"kind": "crossasset", "source": "simulated", "n_boot": 300, "p": 5, "n_obs": 5000}, {"pair": ["A", "A"]}),
    ("volstrat", {"kind": "crossasset", "source": "simulated", "n_boot": 300, "p": 5, "n_obs": 5000}, {"pair": ["A", "Z"]}),
    ("volstrat", {"kind": "signals", "market_days": 400, "every": 2, "backtest": True}, {"seed": -1}),
    ("hedging", {"kind": "costs", "n_paths": 40000, "steps": 252}, {"sigma": "high"}),
    ("hedging", {"kind": "costs", "n_paths": 40000, "steps": 252}, {"cost_bps": float("inf")}),
    ("hedging", {"kind": "rl", "n_rounds": 600, "batch": 8000, "n_dates": 20, "n_nodes": 61}, {"cost_bps": -5}),
    ("hedging", {"kind": "rl", "n_rounds": 600, "batch": 8000, "n_dates": 20, "n_nodes": 61}, {"n_hold": 2}),
    ("modelrisk", {"kind": "stability", "model": "heston", "n_boot": 40, "n_starts": 10}, {"noise": 5.0}),
])
def test_an_invalid_secondary_setting_of_a_long_request_is_a_400_at_submission_and_no_job_is_created(app, monkeypatch, name, body, bad):
    submitted = []
    monkeypatch.setattr(app, "submit_task", lambda *a, **k: submitted.append(a) or {"job": "never"})
    t0 = cpu_clock()
    refused(app, name, {**body, **bad})
    assert cpu_clock() - t0 < 6.0                                                                  # refused quickly, not after the job
    assert not submitted


def test_a_valid_long_request_is_still_submitted_as_a_job_and_the_shrunk_check_does_not_change_its_result(app):
    res = app.extra_post[P + "rough"]({"kind": "rbergomi", "n_steps": 200, "n_paths": 200000, "seed": 1})
    assert "job" in res
    from tests.test_webapp_assets_ml import wait
    job = wait(app, res, 300)
    assert job["status"] == "done" and len(job["result"]["data"]["iv"] if "data" in job["result"] else job["result"]["iv"]) == 7


def test_an_engine_failure_on_the_shrunk_check_is_not_reported_as_a_bad_request(app, monkeypatch):
    api = options_lab_api.OptionsLabApi(app)
    calls = []

    def run(body):
        calls.append(body)
        raise RuntimeError("engine failed on a tiny size")
    api._validate_before_job("rough", {"kind": "rbergomi", "n_steps": 200, "n_paths": 200000}, run, api._est_rough)
    assert calls and calls[0]["n_steps"] == 10 and calls[0]["n_paths"] == 1000


# ------------------------------------------------------------------------------------------------------------------ cost estimates
def test_the_cross_asset_estimate_grows_with_the_bootstrap_the_var_order_and_the_sample_and_is_not_below_the_run_time(app):
    api = options_lab_api.OptionsLabApi(app)
    base = {"kind": "crossasset", "source": "simulated", "n_boot": 100, "p": 1, "n_obs": 1500}
    e = api._est_volstrat
    assert e({**base, "p": 5}) > e(base) and e({**base, "n_obs": 5000}) > e(base) and e({**base, "n_boot": 200}) > e(base)
    for body in ({**base, "n_boot": 40, "p": 5, "n_obs": 3000}, {**base, "n_boot": 60, "p": 1, "n_obs": 5000}):
        t0 = cpu_clock()
        app.extra_post[P + "volstrat"](dict(body))
        assert cpu_clock() - t0 <= e(body) * 1.15 + 0.2, (body, e(body))
    assert e({"kind": "crossasset", "source": "simulated", "n_boot": 250, "p": 5, "n_obs": 5000}) > options_lab_api.SYNC_SECONDS            # measured 13 s: a job (it used to be estimated at 5.5 s)
    assert e({"kind": "crossasset", "source": "simulated", "n_boot": 300, "p": 5, "n_obs": 5000}) > options_lab_api.SYNC_SECONDS          # measured 17 s (it used to be 6.5 s)


def test_the_essvi_estimate_is_close_to_the_run_time_so_the_default_request_is_synchronous(app):
    api = options_lab_api.OptionsLabApi(app)
    for body in ({"kind": "essvi"}, {"kind": "essvi", "expiries": [0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 2.0], "n_pairs": 5000}):
        est = api._est_surface(dict(body))
        assert est <= options_lab_api.SYNC_SECONDS
        t0 = cpu_clock()
        res = app.extra_post[P + "surface"](dict(body))
        assert "job" not in res and cpu_clock() - t0 <= 2.0 * est + 0.5 and est <= 6.0 * (cpu_clock() - t0) + 0.5


def test_the_disagreement_paths_range_starts_at_the_engines_minimum(app):
    for paths in (2000, 4999):
        assert "paths must be between 5000" in refused(app, "modelrisk", {"kind": "disagreement", "models": ["merton", "vg"], "paths": paths, "market_days": 3})


def test_the_attribution_simulate_flag_is_a_strict_boolean(app):
    base = {"kind": "attribution", "legs": [{"K": 100.0, "T": 0.25, "qty": -1.0, "call": True}], "S0": 100.0, "S1": 101.0, "r0": 0.02, "r1": 0.02, "q": 0.0, "dt_days": 1.0, "sigma0": 0.2, "sigma1_": 0.2}
    for bad in ("yes", 1, "true", [1], {}, None):
        refused(app, "modelrisk", {**base, "simulate": bad})


# ------------------------------------------------------------------------------------------------------------------ numerical fixes
def test_the_integrated_variance_variance_is_nonnegative_continuous_and_matches_the_small_xi_and_small_kappa_limits():
    f = volstrat.heston_variance_of_integrated_variance
    assert f(1.0, 0.04, 2.0, 0.05, 0.0) == 0.0
    vals = [f(1.0, 0.04, 2.0, 0.05, xi) for xi in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1)]
    assert all(v >= 0 for v in vals) and all(b > a for a, b in zip(vals, vals[1:]))
    assert vals[2] / vals[3] == pytest.approx(1e-2, rel=1e-3)                                    # quadratic in xi to first order
    # kappa -> 0: v is a martingale with Var(v_s) = v0 xi^2 s, so Var(int v) = v0 xi^2 T^3 / 3
    assert f(0.7, 0.04, 1e-8, 0.05, 0.5) == pytest.approx(0.04 * 0.25 * 0.7 ** 3 / 3, rel=1e-6)
    # theta = v0: stationary mean; the closed form against a direct double quadrature of the covariance e^{-kappa|u-s|} Var(v_s)
    T, v0, k, th, xi = 0.8, 0.05, 1.5, 0.05, 0.4
    s = np.linspace(0.0, T, 1601)
    var_v = v0 * xi ** 2 / k * (np.exp(-k * s) - np.exp(-2 * k * s)) + th * xi ** 2 / (2 * k) * (1 - np.exp(-k * s)) ** 2
    kernel = np.exp(-k * np.abs(np.subtract.outer(s, s)))
    vm = var_v[np.minimum(np.arange(len(s))[:, None], np.arange(len(s))[None, :])]
    tot = np.trapezoid(np.trapezoid(vm * kernel, s, axis=1), s)
    assert f(T, v0, k, th, xi) == pytest.approx(tot, rel=2e-4)


def test_essvi_boundary_is_allowed_and_a_real_violation_is_still_reported():
    t1 = (0.1, -0.5, 1.0)
    assert arbfree.essvi_calendar_conditions(t1, (0.2, -0.5, 1.0))["necessary"]                 # same rho and psi, larger theta: arbitrage-free
    assert not arbfree.essvi_calendar_conditions(t1, (0.2, -0.5, 0.99))["necessary"]            # psi below the bound: violation
    assert not arbfree.essvi_calendar_conditions(t1, (0.1, -0.5, 1.0))["necessary"]             # theta must increase
    assert arbfree.essvi_calendar_numeric(t1, (0.2, -0.5, 1.0)) >= -1e-12


def test_the_validation_rows_show_the_tolerance_they_test():
    res = pricing_validation.run_validation(["analytical"])
    row = next(c for c in res["checks"] if c["name"] == "heston_fourier_vs_monte_carlo")
    assert row["passed"] == (abs(row["value"] - row["reference"]) < row["tolerance"]) and "0.01" in row["note"]
    cov = next(c for c in pricing_validation.run_validation(["convergence"])["checks"] if c["name"] == "convergence_monte_carlo_rate_and_coverage")
    assert cov["passed"] and "standard errors from the price" in cov["note"]
