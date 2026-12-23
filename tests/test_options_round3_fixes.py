"""Round-3 fixes of the Options and Volatility Lab (S16.0.06, S16.0.18, S16.0.21, S16.0.24).

References independent of the code under test: an own Fang-Oosterlee COS pricer for Heston (written from the Riccati solution in the Albrecher et al. form, with its own truncation range), the
no-arbitrage bounds of a European call, and measured CPU time."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.derivatives import modelrisk, pricing
from tests.test_options_lab_api import _safe, app, post, wait  # noqa: F401


def _cos_call(F, K, T, v0, kappa, theta, xi, rho, df=1.0, N=8192, L=24.0):
    def cf(u):
        b = kappa - 1j * rho * xi * u
        d = np.sqrt(b * b + xi * xi * (u * u + 1j * u))
        g = (b - d) / (b + d)
        e = np.exp(-d * T)
        return np.exp(kappa * theta / xi ** 2 * ((b - d) * T - 2 * np.log((1 - g * e) / (1 - g))) + (b - d) / xi ** 2 * (1 - e) / (1 - g * e) * v0)

    ev = theta * T + (v0 - theta) * (1 - math.exp(-kappa * T)) / kappa
    x0 = math.log(F / K)
    c2 = ev + xi ** 2 * T * max(theta, v0) + 1e-3
    a, b = x0 - 0.5 * ev - L * math.sqrt(c2), x0 - 0.5 * ev + L * math.sqrt(c2)
    k = np.arange(N)
    u = k * math.pi / (b - a)
    ad, ac = u * (b - a), u * (0 - a)
    chi = (np.cos(ad) * math.exp(b) - np.cos(ac) + u * (np.sin(ad) * math.exp(b) - np.sin(ac))) / (1 + u ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        psi = np.where(k == 0, b, (np.sin(ad) - np.sin(ac)) / np.where(k == 0, 1.0, u))
    Vk = 2.0 / (b - a) * K * (chi - psi)
    w = np.ones(N)
    w[0] = 0.5
    return float(df * np.sum(w * np.real(cf(u) * np.exp(1j * u * x0) * np.exp(-1j * u * a)) * Vk))


# ------------------------------------------------------------------------------------------------------------- D1: Heston truncation
@pytest.mark.parametrize("pr,T,K", [((0.04, 2.0, 0.04, 1.0, -0.9), 0.02, 110.0), ((0.04, 2.0, 0.04, 1.0, -0.9), 0.02, 100.0), ((0.04, 2.0, 0.04, 2.0, -0.9), 1.0, 110.0),
                                    ((0.02, 0.3, 0.03, 2.0, -0.8), 1.0, 100.0), ((0.04, 2.0, 0.04, 0.5, -0.7), 0.1, 90.0), ((0.09, 1.0, 0.04, 1.5, 0.5), 0.05, 100.0)])
def test_default_heston_price_is_within_no_arbitrage_bounds_and_matches_the_cos_reference(pr, T, K):
    got = pricing.heston_price(100.0, K, T, 0.0, 0.0, *pr)
    assert max(100.0 - K, 0.0) - 1e-9 <= got <= 100.0 + 1e-9 and got >= 0.0
    assert abs(got - _cos_call(100.0, K, T, *pr)) < 1e-5 * max(1.0, got)                          # the COS reference itself is good to ~5e-6 at the extreme volatility of variance
    from src.derivatives import fourier, levy
    lew = float(fourier.price(levy.Heston(**dict(zip(("v0", "kappa", "theta", "xi", "rho"), pr))), 100.0, K, T, 0.0, 0.0, True))     # second reference: the adaptive Lewis path
    assert abs(got - lew) < 1e-8 * max(1.0, got)


def test_the_documented_failure_case_is_no_longer_negative():
    got = pricing.heston_price(100, 110, 0.02, 0, 0, 0.04, 2, 0.04, 1.0, -0.9)
    assert got >= 0.0 and got < 1e-8                                                              # true value 5.8e-11 (own COS pricer)


def test_well_behaved_parameters_are_unchanged_against_a_wide_explicit_cutoff_and_the_put_call_parity_holds():
    for pr in [(0.04, 2.0, 0.04, 0.5, -0.7), (0.09, 1.0, 0.04, 1.0, -0.5), (0.02, 3.0, 0.05, 0.3, 0.2)]:
        for T in (0.25, 1.0, 3.0):
            K = np.array([70.0, 100.0, 140.0])
            a = pricing.heston_price(100.0, K, T, 0.03, 0.01, *pr)
            legacy = pricing.heston_price(100.0, K, T, 0.03, 0.01, *pr, upper=200.0)               # the old fixed truncation, still reachable explicitly
            assert np.max(np.abs(a - legacy)) < 5e-8
            put = pricing.heston_price(100.0, K, T, 0.03, 0.01, *pr, call=False)
            assert np.max(np.abs(a - put - (100.0 * math.exp(-0.01 * T) - K * math.exp(-0.03 * T)))) < 1e-9


def test_a_non_converging_integral_is_refused_not_returned():
    with pytest.raises(ValueError, match="not converged"):
        pricing.heston_price(100.0, 100.0, 1.0, 0.0, 0.0, 0.02, 0.3, 0.03, 2.0, -0.8, max_upper=400.0, tol=1e-14)


def test_a_bound_violating_price_from_an_explicit_short_cutoff_is_refused():
    with pytest.raises(ValueError, match="no-arbitrage"):
        pricing.heston_price(100.0, 110.0, 0.02, 0.0, 0.0, 0.04, 2.0, 0.04, 1.0, -0.9, upper=200.0)


def test_calibration_with_the_fixed_pricer_still_recovers_parameters():
    true = (0.04, 2.0, 0.04, 0.5, -0.7)
    K = np.array([90.0, 100.0, 110.0])
    from src.derivatives.iv import implied_vol
    T = np.array([0.5, 1.0])
    ivs = np.array([implied_vol(pricing.heston_price(100.0, K, t, 0.0, 0.0, *true), 100.0, K, t, 0.0, 0.0, True) for t in T])
    fit = pricing.heston_calibrate(100.0, K, T, ivs)
    assert fit["rmse_vol"] < 5e-4


# ------------------------------------------------------------------------------------------------------------- D2: disagreement significance
def test_the_disagreement_output_flags_a_range_that_is_not_distinguishable_from_monte_carlo_noise():
    from src.derivatives import synthetic as sy
    m = sy.generate_market(sy.SyntheticMarketSpec(quote_noise=0.001), n_days=6, seed=0)
    o = modelrisk.pricing_disagreement(m.chain(m.dates()[-1]), "barrier", models=("merton", "heston"), paths=6000, seed=1)
    se = [o["se"]["merton"], o["se"]["heston"]]
    assert abs(o["mc_se_of_range"] - math.hypot(*se)) < 1e-12 or o["mc_se_of_range"] >= max(se)
    assert o["range_over_mc_se"] == pytest.approx(o["range"] / o["mc_se_of_range"])
    assert o["range_distinguishable_from_mc_noise"] is bool(o["range"] > 2 * o["mc_se_of_range"])
    if not o["range_distinguishable_from_mc_noise"]:
        assert any("simulation noise" in w for w in o["warnings"])
    assert not any("less noisy" in n and "does not" not in n for n in o["notes"])


def test_the_less_noisy_claim_is_gone_from_the_code_and_the_ui():
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[1]
    for f in ("src/assets/option_models.py", "src/webapp/static/options.js"):
        text = (root / f).read_text()
        assert "makes their differences less noisy than their levels" not in text and "which makes their differences less noisy" not in text


# ------------------------------------------------------------------------------------------------------------- S16.0.21: deep hedging label
def test_the_deep_hedging_response_carries_the_benchmark_policy_label_and_the_training_negative_result(app):
    pytest.importorskip("torch")
    res = app.extra_post["/api/optionslab/hedging"]({"kind": "deep", "iterations": 12, "batch": 256, "steps": 8, "cost_bps": 20})
    job = wait(app, res, 600)
    assert job["status"] == "done", job.get("error")
    r = _safe(job["result"])
    assert r["benchmark_policy"]["policy"] == "hedging.deep" and r["validation_status"] == r["benchmark_policy"]["validation_status"] and r["benchmark_label"]
    t = r["training"]
    assert set(t) >= {"objective_first", "objective_last", "change", "improved"} and abs(t["change"] - (t["objective_last"] - t["objective_first"])) < 1e-9
    if not t["improved"]:
        assert any("did not improve" in w for w in r["warnings"])
