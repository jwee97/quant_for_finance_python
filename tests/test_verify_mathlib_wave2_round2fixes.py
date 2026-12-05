"""Re-verification of the round-2 residual fixes (commit 20dc89d): typed cause codes, chance constraints against an INDEPENDENT grid optimiser (the single-asset path is now a closed form, so a check against the closed
form alone would be circular), the MLMC refusal message, the E-value limit check, the Cox separation warning (and its false positive on a legitimate large coefficient), and the kernel-ridge assumption text."""

from __future__ import annotations

import re

import numpy as np
import pytest
from scipy.stats import norm

from src.mathlib import calculus as ca
from src.mathlib import catalog
from src.mathlib import survival as sv
from src.webapp.api import ApiError
from src.webapp.mathlib_api import MathlibApi

POST = MathlibApi(None).post_routes()


def call(area, method, params):
    return POST[f"/api/mathlib/{area}"]({"method": method, "params": params})


def test_typed_cause_codes_are_validated_before_any_cast_and_valid_codes_still_work():
    x = np.random.default_rng(0).exponential(1, 40).tolist()
    for bad in ([1.5] * 40, [2.7, 1.0] * 20, [0.5] * 40, [-1] * 40, [0] * 40):
        with pytest.raises(ApiError):
            call("survival", "competing", {"x": x, "y": bad})
    for ok in ([1, 2] * 20, [1, 0] * 20, [0, 0, 0, 3] * 10):
        assert call("survival", "competing", {"x": x, "y": ok})["source"] == "user_file"
    with pytest.raises(ValueError):
        sv.cumulative_incidence(np.arange(1.0, 11.0), np.array([1.5] * 10))


def _grid_optimum_single(mu, sd, limit, eps):
    z = norm.ppf(1 - eps)
    ws = np.linspace(0.0, 1.0, 200001)
    feas = -mu * ws + z * sd * ws <= limit + 1e-15
    return ws[feas][np.argmax(mu * ws[feas])] if mu > 0 and feas.any() else 0.0


@pytest.mark.parametrize("mu", [-0.01, 0.0, 1e-12, 1e-9, 1e-6, 5e-4, 0.01])
@pytest.mark.parametrize("limit", [0.002, 0.03])
def test_single_asset_chance_constraint_equals_an_independent_grid_optimum_including_degenerate_and_tiny_means(mu, limit):
    out = call("optimisation", "chance", {"mu": mu, "limit": limit})
    w = out["summary"][0]["value"]
    assert w == pytest.approx(_grid_optimum_single(mu, 0.02, limit, 0.05), abs=2e-5) and all(c["ok"] for c in out["checks"])
    if mu <= 0:
        assert any("all cash" in n for n in out["notes"])                                                    # the degenerate case is stated, not hidden


def test_multi_asset_chance_constraint_slsqp_path_equals_a_brute_force_grid_and_the_constraint_holds():
    mu = np.array([0.0004, 0.0009]); cov = np.array([[0.0004, 0.0001], [0.0001, 0.0009]]); z = norm.ppf(0.95)
    for limit in (0.01, 0.03, 0.06):
        out = sv.gaussian_chance_portfolio(mu, cov, limit, 0.05)
        g = np.linspace(0, 1, 601); best = -1.0
        for a in g:
            for b in g[g <= 1 - a + 1e-12]:
                w = np.array([a, b])
                if -mu @ w + z * np.sqrt(w @ cov @ w) <= limit and mu @ w > best:
                    best = mu @ w
        assert out["expected_return"] == pytest.approx(best, abs=2e-6) and out["var_limit_lhs"] <= limit + 1e-6 and out["weights"].sum() <= 1 + 1e-9


def test_mlmc_refusal_message_reports_the_work_and_a_suggested_eps_that_the_request_limit_accepts():
    with pytest.raises(ValueError) as exc:
        ca.mlmc(100.0, 0.03, 0.25, 1.5, 105.0, 0.005, "european", seed=1)
    msg = str(exc.value)
    m = re.search(r"about (\d+) million Euler steps", msg)
    s = re.search(r"eps of about ([0-9.e-]+) or larger", msg)
    assert m and s and int(m.group(1)) > 250 and "250 million" in msg and "price units" in msg
    assert float(s.group(1)) > 0.005
    assert ca.mlmc(100.0, 0.03, 0.25, 1.5, 105.0, 1.5 * float(s.group(1)), "european", seed=1)["estimate"] == pytest.approx(12.0, abs=1.0)     # a larger eps than suggested is served
    with pytest.raises(ApiError, match="million Euler steps"):
        call("calculus", "mlmc", {"S0": 100.0, "K": 105.0, "r": 0.03, "sigma": 0.25, "T": 1.5, "eps": 0.005})


def test_e_value_confidence_limit_must_lie_on_the_null_side_of_the_estimate():
    assert sv.e_value(2.0, 1.4)["e_value_ci"] == pytest.approx(1.4 + np.sqrt(1.4 * 0.4)) and sv.e_value(0.5, 0.7)["e_value_ci"] == pytest.approx(1 / 0.7 + np.sqrt(1 / 0.7 * (1 / 0.7 - 1)))
    assert sv.e_value(2.0, 2.0)["e_value_ci"] == sv.e_value(2.0)["e_value"] and sv.e_value(2.0, 0.9)["e_value_ci"] == 1.0                      # interval containing the null: 1
    for rr, lim in ((2.0, 2.5), (0.5, 0.3), (3.9, 8.7)):
        with pytest.raises(ValueError):
            sv.e_value(rr, lim)
    with pytest.raises(ApiError):
        call("causal", "sensitivity", {"rr": 2.0, "rr_ci": 2.5})


def test_cox_separation_gives_a_warning_in_library_and_api_and_an_ordinary_fit_gives_none():
    r = np.random.default_rng(0)
    t = np.sort(r.exponential(1, 60)); z = np.sort(r.standard_normal(60)); ev = (r.random(60) < 0.7).astype(float)
    f = sv.cox_ph(t, ev, z)
    assert f["warnings"] and "not identified" in f["warnings"][0]
    assert any("not identified" in w for w in call("survival", "hazard", {"x": t.tolist(), "y": ev.tolist(), "z": z.tolist()})["warnings"])
    t2, e2, X2 = sv.simulate_cox(2000, [0.5], seed=3)
    assert sv.cox_ph(t2, e2, X2)["warnings"] == []
    assert not call("survival", "hazard", {}).get("warnings")


@pytest.mark.xfail(strict=True, reason="DEFECT (low): the Cox separation warning fires when |beta| > 15, so a perfectly identified fit with a covariate in small units (true beta 50, estimate 48.7, se 2.4, n = 3000) "
                   "is reported as 'not identified, do not read the numbers'. The criterion should be relative to the standard error / the covariate scale, not an absolute 15.")
def test_cox_warning_does_not_fire_for_a_well_identified_large_coefficient_of_a_small_scale_covariate():
    r = np.random.default_rng(5)
    n = 3000
    xs = 0.01 * r.standard_normal(n)
    T = -np.log(r.uniform(size=n)) / np.exp(50.0 * xs)
    C = r.uniform(0, 3, n)
    f = sv.cox_ph(np.minimum(T, C), (T <= C).astype(int), xs[:, None])
    assert abs(f["beta"][0] - 50.0) < 4 * f["se"][0] and f["se"][0] < 5
    assert f["warnings"] == []


def test_kernel_ridge_demo_assumption_names_the_fixed_centring_mean():
    text = " ".join(catalog.METHODS["dynamics.krr"]["assumptions"])
    assert "centring mean" in text and "fixed" in text and "leave-one-out" in text.lower()
