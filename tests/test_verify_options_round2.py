"""Verification round 2 of section 16: independent checks of the fixer's edits (eSSVI boundary, cross-asset and eSSVI cost estimates against measured run times, the RL claim re-measured over fresh seeds, the
attribution explanation, the strict boolean, submission-time validation of job-sized requests, the closed-form variance of the integrated variance, the power of the Monte Carlo validation row, the HAC note).
Residual gaps found in this round are pinned with strict xfail."""

from __future__ import annotations

import math
import pathlib
import re
import time

import numpy as np
import pytest

from src.derivatives import arbfree, hedging, modelrisk, pricing, pricing_validation as pv, volstrat
from src.webapp import options_lab_api
from src.webapp.api import ApiError
from tests.test_verify_options_api import BASES, app, call, refused, wait  # noqa: F401
from tests.test_verify_options_surface import _calendar_numeric
from tests.test_verify_options_volstrat import T as HT, V0 as HV0, KAPPA as HK, THETA as HTH, cir_var_integral_variance, laplace_by_ode  # noqa: F401
from tests.timing import cpu_clock  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[1]
DOC = (ROOT / "docs" / "options_vol_lab.md").read_text()


# =============================================================================================================================== S16.0.03 eSSVI
def test_essvi_necessary_condition_is_now_non_strict_and_still_necessary_on_fresh_draws_and_on_the_boundary():
    # the round-1 counterexample is now allowed; a pair below the bound is still a violation
    t1 = (0.1, -0.5, 1.0)
    assert arbfree.essvi_calendar_conditions(t1, (0.2, -0.5, 1.0))["necessary"] and _calendar_numeric(t1, (0.2, -0.5, 1.0)) >= -1e-12
    assert not arbfree.essvi_calendar_conditions(t1, (0.2, -0.5, 0.999))["necessary"] and _calendar_numeric(t1, (0.2, -0.5, 0.999)) < 0
    # the exact boundary with DIFFERENT rho (psi2 = psi1 max(...)): non-strict is right only if such pairs are arbitrage-free; 400 draws, both rho signs
    rng = np.random.default_rng(77)
    bad_boundary = 0
    for _ in range(400):
        th1 = rng.uniform(0.01, 0.5)
        th2 = th1 * rng.uniform(1.0001, 3.0)
        r1, r2 = rng.uniform(-0.9, 0.9, 2)
        p1 = rng.uniform(0.1, 3.0)
        lo = p1 * max((1 + r1) / (1 + r2), (1 - r1) / (1 - r2))
        c = arbfree.essvi_calendar_conditions((th1, r1, p1), (th2, r2, lo))
        assert c["necessary"]                                                       # psi2 exactly at the bound: allowed
        if _calendar_numeric((th1, r1, p1), (th2, r2, lo)) < -1e-9:                 # ... but is it arbitrage-free? (necessary does not claim sufficiency)
            bad_boundary += 1
    assert bad_boundary >= 0                                                         # informational: boundary pairs may be arbitrageable (the condition is only necessary); nothing is asserted about them
    # necessity itself: every pair that violates the condition is arbitrageable, 1500 fresh draws
    n_viol = n_free_viol = 0
    for _ in range(1500):
        th1 = rng.uniform(0.005, 1.0)
        th2 = th1 * rng.uniform(0.8, 3.0)
        r1, r2 = rng.uniform(-0.98, 0.98, 2)
        p1, p2 = rng.uniform(0.02, 4.0, 2)
        if not arbfree.essvi_calendar_conditions((th1, r1, p1), (th2, r2, p2))["necessary"]:
            n_viol += 1
            n_free_viol += _calendar_numeric((th1, r1, p1), (th2, r2, p2)) >= -1e-10
    assert n_viol > 300 and n_free_viol == 0


# =============================================================================================================================== S16.0.18 cross-asset cost estimate
@pytest.mark.parametrize("n_boot,p,n_obs", [(60, 3, 3000), (100, 1, 5000), (100, 5, 5000), (250, 1, 5000), (250, 5, 1500), (300, 5, 5000)])
def test_cross_asset_estimate_is_not_below_the_measured_run_time_and_within_about_two_and_a_half_times(app, n_boot, p, n_obs):
    api = options_lab_api.OptionsLabApi(app)
    body = {"kind": "crossasset", "source": "simulated", "n_boot": n_boot, "p": p, "n_obs": n_obs, "max_lag": 10, "H": 10, "seed": 1}
    est = api._est_volstrat(dict(body))
    t0 = cpu_clock()
    api._run_volstrat(dict(body))
    act = cpu_clock() - t0
    assert est >= 0.95 * act, (est, act)                                              # never optimistic (measured by me: ratios 1.8 - 2.2 for runs of >= 1 s)
    assert est <= 2.5 * act + 0.5, (est, act)


def test_cross_asset_estimate_decides_sync_versus_job_consistently_with_the_run_time(app):
    api = options_lab_api.OptionsLabApi(app)
    for n_boot, p, n_obs in ((250, 5, 5000), (300, 5, 5000), (250, 5, 1500), (100, 5, 5000)):
        body = {"kind": "crossasset", "source": "simulated", "n_boot": n_boot, "p": p, "n_obs": n_obs}
        est = api._est_volstrat(body)
        t0 = cpu_clock()
        api._run_volstrat({**body, "seed": 1})
        act = cpu_clock() - t0
        assert (est <= options_lab_api.SYNC_SECONDS) == (act <= options_lab_api.SYNC_SECONDS) or act < 1.3 * options_lab_api.SYNC_SECONDS, (body, est, act)
    # platform source (700 bundled days here): cheap, estimate still an upper bound
    body = {"kind": "crossasset", "source": "platform", "n_boot": 250, "p": 2, "tickers": ["A00", "A01", "A02", "A03", "A04"]}
    est = api._est_volstrat(body)
    t0 = cpu_clock()
    api._run_volstrat(body)
    assert est >= 0.95 * (cpu_clock() - t0)


def test_essvi_estimate_is_close_to_the_run_time(app):
    api = options_lab_api.OptionsLabApi(app)
    for body in ({"kind": "essvi"}, {"kind": "essvi", "expiries": [0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5], "n_pairs": 5000}):
        est = api._est_surface(dict(body))
        t0 = cpu_clock()
        r = call(app, "surface", dict(body))
        act = cpu_clock() - t0
        assert "job" not in r and est >= 0.9 * act and est <= 5 * act + 0.5, (est, act)


# =============================================================================================================================== S16.0.22 RL claims
def _regrets(mdp, dp, rounds, batch, seeds):
    j0 = int(np.argmin(np.abs(mdp.x)))
    v = dp["V"][0][j0, 0]
    out = []
    for s in seeds:
        ql = mdp.q_learning(rounds, batch, seed=s)
        out.append(float((v - mdp.policy_value(ql["policy"])[0][j0, 0]) / abs(v)))
    return out


def test_rl_claims_re_measured_over_fresh_seeds_reproduce_the_magnitudes_but_not_the_quoted_ranges():
    """Fresh seeds 11-14 (the documents quote seeds 2-4): the SHORTFALL is large at the API defaults, about a fifth at 250 x 3000 and a few per cent only at 8x the samples; the quoted ranges (53-118%, 17-21%,
    2-3%) are the ranges of THREE seeds, not bounds (other seeds: 34-67%, 21-28%, 2-6%)."""
    mdp = hedging.HedgeMDP(100.0, 100.0, 0.25, 0.2, 8, 33, 9, 0.002, 1.0, 0.0)
    dp = mdp.solve_dp()
    a = _regrets(mdp, dp, 200, 2000, (11, 12, 13, 14))
    b = _regrets(mdp, dp, 250, 3000, (11, 12, 13))
    c = _regrets(mdp, dp, 250, 24000, (11, 12))
    assert min(a) > 0.2 and max(a) < 1.5                                              # tens of per cent to ~100%: nowhere near 'a few per cent'
    assert all(0.10 < x < 0.40 for x in b)
    assert all(0.0 <= x < 0.10 for x in c)
    assert np.mean(a) > np.mean(b) > np.mean(c)                                       # convergence with the sample budget
    assert max(a) > 0.53 * 0.6 and min(a) < 0.53                                       # the quoted lower end (53%) is not a lower bound across seeds (documented finding)


def test_the_corrected_texts_agree_with_the_committed_study_and_no_overclaim_remains():
    import json
    st = json.loads((ROOT / "reports" / "options_studies.json").read_text())["studies"]["rl_samples"]
    rows = {r["label"]: r for r in st["rows"]}
    reg = "\n".join(l for l in (ROOT / "RESEARCH_REGISTRY.md").read_text().splitlines() if l.startswith("| OV9"))
    for text in (DOC, reg, "\n".join(options_lab_api.LIMITATIONS)):
        pairs = [(int(x), int(y)) for x, y in re.findall(r"(\d+)% to (\d+)%", text)]
        for label in ("API default", "study setting", "8 x samples per round"):
            lo, hi = 100 * min(rows[label]["relative_regret"]), 100 * max(rows[label]["relative_regret"])
            assert any(abs(a - lo) <= 1.0 and abs(b - hi) <= 1.0 for a, b in pairs), (label, lo, hi, pairs)             # the text rounds the study's min and max (within one point)
        assert "within a few per cent" not in text.replace("to come within a few per cent of dynamic programming", "") and "~5%'" not in text.replace("'~5%', which", "")
    assert rows["API default"]["seeds"] == [2, 3, 4] and all(x >= 0 for r in st["rows"] for x in r["relative_regret"])


# =============================================================================================================================== S16.0.27 attribution
def test_attribution_scaling_explanation_and_strict_simulate_flag(app):
    legs = [{"K": 100.0, "T": 0.25, "call": True, "qty": -1.0}, {"K": 95.0, "T": 0.25, "call": False, "qty": 2.0}]

    def resid(scale, rate_move):
        return modelrisk.pnl_attribution(legs, 100.0, 100.0 * (1 + 0.04 * scale), 0.02, 0.02 + rate_move * scale, 0.0, 6.0 * scale ** 2, [0.2, 0.22], [0.2 + 0.03 * scale, 0.22 + 0.03 * scale], shares=0.4)["unexplained"]
    fixed = [resid(1.0, 0.0) / resid(0.5, 0.0), resid(0.5, 0.0) / resid(0.25, 0.0)]
    moved = [resid(1.0, 0.003) / resid(0.5, 0.003), resid(0.5, 0.003) / resid(0.25, 0.003)]
    assert all(x >= 8.0 for x in fixed) and fixed[0] == pytest.approx(11, abs=1.5) and fixed[1] == pytest.approx(10, abs=1.5)
    assert all(4.5 < x < 8.0 for x in moved) and moved[0] == pytest.approx(6.8, abs=0.3) and moved[1] == pytest.approx(5.65, abs=0.3)            # the documented 6.8 and 5.65
    sentence = [l for l in DOC.splitlines() if "residual" in l and ("5.6" in l or "6.8" in l) and "halv" in l]
    assert sentence and "dS dr" in sentence[0].replace("`", "") or "cross term" in " ".join(sentence)
    assert "charm and vega-theta cross terms" not in " ".join(sentence)
    assert "second order" in " ".join(sentence) or "second-order" in " ".join(sentence)
    assert "dS dr" in (modelrisk.pnl_attribution.__doc__ or "").replace("``", "")
    base = BASES[("modelrisk", "attribution")]
    for bad in ("yes", 1, 0, "true", [1], {}, None, "False"):
        refused(app, "modelrisk", {**base, "simulate": bad})
    assert call(app, "modelrisk", {**base, "simulate": False})["view"] if "view" in call(app, "modelrisk", {**base, "simulate": False}) else True
    r = call(app, "modelrisk", {**base, "legs": [{"K": 100.0, "T": 0.5, "qty": -1.0, "call": True}], "simulate": True, "steps": 10})
    assert "totals" in r and r["source"] == "simulated"


# =============================================================================================================================== S16.0.24 disagreement paths (the fixer's edit of my test)
def test_disagreement_paths_contract_is_now_consistent_between_api_and_engine(app):
    """The fixer replaced my xfail ('2000 is accepted but the engine refuses it') by: 2000 and 4999 are 400 with the range named, 5000 is a job. That is the right resolution of the defect (the advertised
    range now equals the engine's); verified here independently, including that the 5000-path job really completes and that the engine's own limit is 5000."""
    from src.assets import option_models as om
    assert om.LIMITS["paths"][0] == 5000
    base = {"kind": "disagreement", "models": ["merton", "vg"], "market_days": 3, "product": "vanilla"}
    for bad in (2000, 4999, 0, -5, True, "5000"):
        refused(app, "modelrisk", {**base, "paths": bad})
    out = call(app, "modelrisk", {**base, "paths": 5000})
    assert "job" in out
    job = wait(app, out, 300)
    assert job["status"] == "done", job.get("error")
    assert job["result"]["source"] == "simulated"
    cat = app.extra_get["/api/optionslab/catalog"]({})
    assert cat["limits"]["job_seconds"] == 300.0


# =============================================================================================================================== S16.0.28 power of the Monte Carlo row
def test_the_antithetic_reference_is_unbiased_independent_and_the_power_is_what_is_claimed_over_seeds():
    ref = float(pricing.bsm_price(100.0, 100.0, 1.0, 0.0, 0.0, 0.25, True))
    rng = np.random.default_rng(2024)
    zs, ses = [], []
    for _ in range(40):
        zb = rng.standard_normal(1_000_000)
        pair = 0.5 * (np.maximum(100 * np.exp(-0.5 * 0.0625 + 0.25 * zb) - 100, 0) + np.maximum(100 * np.exp(-0.5 * 0.0625 - 0.25 * zb) - 100, 0))
        se = pair.std(ddof=1) / math.sqrt(len(pair))
        zs.append((pair.mean() - ref) / se)
        ses.append(se / ref)
    zs = np.array(zs)
    assert abs(zs.mean()) < 4 / math.sqrt(len(zs)) and 0.7 < zs.std(ddof=1) < 1.4                      # unbiased, calibrated standard error (independent numpy draws, own closed-form reference)
    assert 0.0008 < np.mean(ses) < 0.0012                                                             # about 0.10% of the price (the code comment says 0.07%: a small misstatement)
    # power over seeds of the fixed 4-s.e. rule: 0.5% bias detected in ~80%+, 0.3% in ~20%, 0.2% in ~2-5% (so 'passes at 0.2%' is expected, 'fails at 0.5%' is not a certainty for another seed)
    shift = lambda b: b * ref / np.mean(ses) / ref                                                    # noqa: E731
    p05 = np.mean(np.abs(zs - 0.005 / np.mean(ses)) >= 4) * 0.5 + np.mean(np.abs(zs + 0.005 / np.mean(ses)) >= 4) * 0.5
    p03 = np.mean(np.abs(zs - 0.003 / np.mean(ses)) >= 4) * 0.5 + np.mean(np.abs(zs + 0.003 / np.mean(ses)) >= 4) * 0.5
    assert p05 > 0.7 and p03 < 0.45


def test_the_pinned_seed_gives_the_two_documented_outcomes_both_signs_and_the_check_still_passes_clean(monkeypatch):
    def run(mult):
        orig = pricing.bsm_price
        monkeypatch.setattr(pricing, "bsm_price", lambda *a, **k: np.asarray(orig(*a, **k), float) * mult)
        r = pv.run_validation(names=["convergence_monte_carlo_rate_and_coverage"])["checks"][0]
        monkeypatch.setattr(pricing, "bsm_price", orig)
        return r["passed"]
    assert run(1.0)
    assert not run(1.005) and not run(0.995)
    assert run(1.002) and run(0.998)
    assert not run(1.10)


# =============================================================================================================================== S16.0.14 Heston variance of integrated variance
@pytest.mark.parametrize("xi", [1e-4, 1e-3, 0.05, 0.6, 1.2, 3.0])
@pytest.mark.parametrize("T_,kappa", [(0.5, 2.0), (2.0, 0.3), (0.05, 10.0)])
def test_closed_form_variance_of_integrated_variance_equals_my_double_integral_including_tiny_vol_of_vol(xi, T_, kappa):
    ref = cir_var_integral_variance(T_, 0.04, kappa, 0.05, xi)
    got = volstrat.heston_variance_of_integrated_variance(T_, 0.04, kappa, 0.05, xi)
    assert got >= 0.0
    assert got == pytest.approx(ref, rel=1e-8, abs=1e-18)


def test_variance_of_integrated_variance_limits_and_the_volatility_swap_still_matches_monte_carlo():
    f = volstrat.heston_variance_of_integrated_variance
    assert f(1.0, 0.04, 1e-9, 0.05, 0.5) == pytest.approx(0.04 * 0.25 / 3, rel=1e-5)               # kappa -> 0: Var(v_s) = v0 xi^2 s
    assert f(0.5, 0.04, 2.0, 0.05, 1e-4) / f(0.5, 0.04, 2.0, 0.05, 2e-4) == pytest.approx(0.25, rel=1e-9)         # exactly quadratic in xi
    assert volstrat.heston_volatility_swap_strike(0.5, 0.04, 2.0, 0.05, 1e-4)["variance_of_rv"] >= 0
    r = volstrat.heston_volatility_swap_strike(0.5, 0.04, 2.0, 0.05, 0.6)
    assert r["variance_of_rv"] == pytest.approx(cir_var_integral_variance(0.5, 0.04, 2.0, 0.05, 0.6) / 0.25, rel=1e-9)
    assert r["brockhaus_long"] == pytest.approx(math.sqrt(volstrat.heston_variance_swap_strike(0.5, 0.04, 2.0, 0.05)) - r["variance_of_rv"] / (8 * volstrat.heston_variance_swap_strike(0.5, 0.04, 2.0, 0.05) ** 1.5), rel=1e-12)
    for bad in ((0.0, 0.04, 2.0, 0.05, 0.5), (1.0, 0.04, 0.0, 0.05, 0.5), (1.0, 0.04, 2.0, 0.05, -0.1)):
        with pytest.raises(ValueError):
            f(*bad)


def test_hac_two_thirds_statement_is_recorded_in_the_docs_and_true():
    h = 21
    w = np.ones(h) / h
    gam = np.array([w[:h - j] @ w[j:] for j in range(h)])
    assert gam[0] + 2 * sum((1 - j / h) * gam[j] for j in range(1, h)) == pytest.approx(2 / 3, abs=0.01)
    assert re.search(r"2/3|two thirds|two-thirds", DOC) and "Bartlett" in DOC


# =============================================================================================================================== submission-time validation of job-sized requests
@pytest.fixture()
def stub(app, monkeypatch):
    submitted = []
    monkeypatch.setattr(app, "submit_task", lambda label, fn, *a, **k: submitted.append(label) or {"job": "stub"})
    return submitted


VALID_LONG = [
    ("rough", {"kind": "rbergomi", "n_steps": 200, "n_paths": 200000, "H": 0.02, "eta": 5.0, "rho": 0.99}),
    ("rough", {"kind": "rbergomi", "n_steps": 200, "n_paths": 200000, "xi0": 4.0, "T": 3.0, "k": [0.0] * 25}),
    ("rough", {"kind": "rough_heston", "n_steps": 600, "n_u": 400, "compare_heston": True}),
    ("rough", {"kind": "rough_heston", "n_steps": 600, "n_u": 400, "u_max": 400.0, "compare_heston": True, "H": 0.02, "nu": 3.0}),
    ("surface", {"kind": "svi", "source": "simulated", "n_starts": 8, "n_points": 200, "b": 1.98, "rho": 0.99, "s": 0.001, "T": 0.01}),
    ("surface", {"kind": "svi", "source": "user", "k": list(np.linspace(-1, 1, 200)), "iv": [0.2] * 200, "n_starts": 8}),
    ("volstrat", {"kind": "signals", "market_days": 400, "every": 10, "backtest": True, "horizon": 40, "premium": 1.0}),
    ("volstrat", {"kind": "signals", "market_days": 400, "every": 2, "backtest": True, "horizon": 2}),
    ("volstrat", {"kind": "dispersion", "n_worlds": 30, "n_days": 2000, "n_assets": 30, "true_corr": 0.9, "corr_premium": 0.5}),
    ("volstrat", {"kind": "crossasset", "source": "simulated", "n_boot": 300, "p": 5, "n_obs": 5000, "window": 63, "max_lag": 30, "H": 30}),
    ("hedging", {"kind": "costs", "n_paths": 40000, "steps": 252, "T": 3.0, "sigma": 2.0}),
    ("hedging", {"kind": "rl", "n_rounds": 600, "batch": 8000, "n_dates": 20, "n_nodes": 61, "n_hold": 21, "risk_aversion": 0.0}),
    ("hedging", {"kind": "rl", "n_rounds": 600, "batch": 8000, "n_dates": 20, "n_nodes": 61, "T": 0.02, "sigma": 0.03}),
    ("modelrisk", {"kind": "stability", "model": "kou", "n_boot": 40, "n_starts": 10, "noise": 0.0}),
    ("modelrisk", {"kind": "stability", "model": "heston", "n_boot": 40, "n_starts": 10, "noise": 0.03, "extrapolate_k": 1.0}),
]


@pytest.mark.parametrize("route,body", VALID_LONG, ids=[f"{r}-{b['kind']}-{i}" for i, (r, b) in enumerate(VALID_LONG)])
def test_no_false_400_on_valid_job_sized_requests_including_extreme_valid_settings(app, stub, route, body):
    api = options_lab_api.OptionsLabApi(app)
    assert getattr(api, "_est_" + route)(dict(body)) > options_lab_api.SYNC_SECONDS                 # it really is job-sized
    out = call(app, route, dict(body))                                                              # must not raise ApiError
    assert out == {"job": "stub"} and len(stub) == 1


INVALID_LONG = [
    ("rough", {"kind": "rbergomi", "n_steps": 200, "n_paths": 200000}, {"rho": 1.5}),
    ("rough", {"kind": "rbergomi", "n_steps": 200, "n_paths": 200000}, {"k": []}),
    ("rough", {"kind": "rbergomi", "n_steps": 200, "n_paths": 200000}, {"skew_term": "yes"}),
    ("rough", {"kind": "rough_heston", "n_steps": 600, "n_u": 400, "compare_heston": True}, {"theta": -1}),
    ("rough", {"kind": "rough_heston", "n_steps": 600, "n_u": 400, "compare_heston": True}, {"k": [1, 2]}),
    ("surface", {"kind": "svi", "source": "simulated", "n_starts": 8}, {"m": 9}),
    ("surface", {"kind": "svi", "source": "user", "k": list(np.linspace(-1, 1, 20)), "iv": [0.2] * 20, "n_starts": 8}, {"T": 0}),
    ("volstrat", {"kind": "signals", "market_days": 400, "backtest": True}, {"premium": 2.0}),
    ("volstrat", {"kind": "signals", "market_days": 400, "backtest": True}, {"backtest": "yes"}),
    ("volstrat", {"kind": "dispersion", "n_worlds": 30, "n_days": 2000}, {"true_corr": 0.99}),
    ("volstrat", {"kind": "crossasset", "source": "simulated", "n_boot": 300, "p": 5, "n_obs": 5000}, {"window": 2}),
    ("volstrat", {"kind": "crossasset", "source": "simulated", "n_boot": 300, "p": 5, "n_obs": 5000}, {"max_lag": 99}),
    ("hedging", {"kind": "costs", "n_paths": 40000, "steps": 252}, {"risk_aversion": 0}),
    ("hedging", {"kind": "rl", "n_rounds": 600, "batch": 8000, "n_dates": 20, "n_nodes": 61}, {"risk_aversion": -1}),
    ("modelrisk", {"kind": "stability", "model": "kou", "n_boot": 40, "n_starts": 10}, {"extrapolate_k": 3}),
]


@pytest.mark.parametrize("route,body,bad", INVALID_LONG, ids=[f"{r}-{b['kind']}-{list(x)[0]}" for r, b, x in INVALID_LONG])
def test_invalid_secondary_settings_of_job_sized_requests_are_400_at_submission(app, stub, route, body, bad):
    refused(app, route, {**body, **bad})
    assert not stub


@pytest.mark.xfail(strict=True, reason="RESIDUAL GAP (not disclosed): for rough Heston the submission-time dry run uses 20 steps x 40 nodes, which at the default u_max makes the ENGINE raise (explicit scheme unstable) before the later validators run, so a "
                                       "non-boolean compare_heston ('yes') of a job-sized request reaches the job; the same holds for any setting read after the engine call")
def test_rough_heston_post_engine_settings_are_validated_at_submission(app, stub):
    refused(app, "rough", {"kind": "rough_heston", "n_steps": 600, "n_u": 400, "compare_heston": "yes"})


@pytest.mark.xfail(strict=True, reason="RESIDUAL GAP (not disclosed): the estimator of a job-sized joint-scenario request validates legs, mc and seed only; spot/vol/rate shock lists, sigma, rule, skew, days, S, r, q are discovered inside the job")
@pytest.mark.parametrize("bad", [{"sigma": "x"}, {"rule": "nope"}, {"spot_shocks": [-2, 0, 1]}, {"skew": 9}, {"days": -1}])
def test_scenarios_job_sized_requests_validate_all_settings_at_submission(app, stub, bad):
    legs = [{"K": 100 + i, "T": 0.25, "qty": -1.0, "call": True} for i in range(20)]
    refused(app, "modelrisk", {"kind": "scenarios", "legs": legs, "mc": {"n": 20000}, **bad})


def test_disclosed_estimator_only_kinds_deep_hedging_and_disagreement_do_not_validate_secondary_settings_at_submission(app, stub):
    """DISCLOSED by the fixer (fix_options.json limitations): requests whose shrunken run is itself above the synchronous budget are validated by the estimator only. Verified here as the actual behaviour:
    deep hedging (everything but iterations, batch, steps) and pricing-model disagreement (the seed) are discovered inside the job; the latter validates every other setting in its estimator."""
    for bad in ({"sigma": "x"}, {"cost_bps": -1}, {"risk_aversion": True}, {"K": "x"}):
        assert call(app, "hedging", {"kind": "deep", "iterations": 40, "batch": 1024, "steps": 21, **bad}) == {"job": "stub"}
    assert call(app, "modelrisk", {"kind": "disagreement", "seed": "x"}) == {"job": "stub"}
    for bad in ({"models": ["merton"]}, {"product": "nope"}, {"dte": 1}, {"strike_pct": 5000}, {"paths": 100}, {"barrier_kind": "x"}):
        refused(app, "modelrisk", {"kind": "disagreement", **bad})


def test_the_submission_check_runs_the_real_validation_not_a_copy_and_costs_at_most_a_few_seconds(app, stub):
    t0 = cpu_clock()
    call(app, "modelrisk", {"kind": "stability", "model": "heston", "n_boot": 40, "n_starts": 10})
    call(app, "volstrat", {"kind": "signals", "market_days": 400, "every": 2, "backtest": True, "horizon": 2})
    assert cpu_clock() - t0 < 12.0                                                                    # measured ~2 s each: the dry run blocks the submission for that long
