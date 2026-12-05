"""Distributional portfolio optimisation: scenario generation against known copula / margin properties, optimisers against brute-force grids, the platform linear programme reused, the point-forecast comparison
in simulated-truth worlds (including the null where the distribution adds nothing), epistemic uncertainty entering the decision, invalid input."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.distributional import ensemble as en
from src.distributional import portfolio as pf
from src.distributional.predictive import MixtureNormal, Normal, StudentT
from src.ml import portfolio_alloc as pa


def _margins(mus, sds):
    return [Normal([m], [s]) for m, s in zip(mus, sds)]


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ scenarios
def test_the_gaussian_copula_reproduces_the_margins_and_the_correlation():
    R = np.array([[1.0, 0.6, -0.3], [0.6, 1.0, 0.1], [-0.3, 0.1, 1.0]])
    S = pf.scenarios_from_forecasts(_margins([0.01, 0.0, -0.02], [0.04, 0.02, 0.1]), R, 20000, seed=1)
    assert np.allclose(S.mean(axis=0), [0.01, 0.0, -0.02], atol=0.003) and np.allclose(S.std(axis=0), [0.04, 0.02, 0.1], rtol=0.03)
    assert np.allclose(np.corrcoef(S, rowvar=False), R, atol=0.03)


def test_the_margins_keep_their_skew_and_tails_through_the_copula():
    m = MixtureNormal([[0.96, 0.04]], [[0.02, -0.3]], [[0.03, 0.08]])
    S = pf.scenarios_from_forecasts([m, StudentT([0.0], [0.02], 4.0)], np.array([[1.0, 0.5], [0.5, 1.0]]), 20000, seed=2)
    assert stats.skew(S[:, 0]) < -2 and stats.kurtosis(S[:, 1]) > 3                                              # the crash and the heavy tail survive
    assert np.quantile(S[:, 0], 0.01) == pytest.approx(float(m.quantile([0.01])[0, 0]), abs=0.02)


def test_the_gaussian_copula_has_no_tail_dependence_the_documented_limit():
    """Joint extreme falls of two Student-t margins joined by a Gaussian copula with correlation 0.7 are rarer than a t copula would give: the module says so and the test measures it."""
    S = pf.scenarios_from_forecasts([StudentT([0.0], [0.01], 3.0), StudentT([0.0], [0.01], 3.0)], np.array([[1.0, 0.7], [0.7, 1.0]]), 20000, seed=3)
    u = stats.rankdata(S, axis=0) / (len(S) + 1)
    joint = np.mean((u[:, 0] < 0.01) & (u[:, 1] < 0.01))
    tcop = np.random.default_rng(3).multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], 20000) / np.sqrt(np.random.default_rng(4).chisquare(3, 20000) / 3)[:, None]
    ut = stats.rankdata(tcop, axis=0) / (len(tcop) + 1)
    assert joint < np.mean((ut[:, 0] < 0.01) & (ut[:, 1] < 0.01))


def test_scenario_inputs_are_validated():
    with pytest.raises(ValueError):
        pf.scenarios_from_forecasts([], None)
    with pytest.raises(ValueError):
        pf.scenarios_from_forecasts([Normal([0.0, 1.0], [1.0, 1.0])])
    with pytest.raises(ValueError):
        pf.scenarios_from_forecasts(_margins([0, 0], [1, 1]), np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        pf.scenarios_from_forecasts(_margins([0, 0], [1, 1]), np.eye(3))
    with pytest.raises(ValueError):
        pf.scenarios_from_forecasts(_margins([0, 0], [1, 1]), None, n=10)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ optimisers
def _grid_best(S, objective, step=0.002):
    ws = np.arange(0.0, 1.0 + 1e-12, step)
    vals = [objective(np.array([w, 1.0 - w])) for w in ws]
    return float(ws[int(np.argmin(vals))])


def test_the_cvar_book_matches_a_brute_force_search_and_is_the_platform_programme():
    rng = np.random.default_rng(0)
    S = np.column_stack([rng.normal(0.02, 0.05, 4000), 0.9 * rng.normal(0.015, 0.03, 4000) + 0.1 * rng.standard_t(3, 4000) * 0.03])
    ra, a = 4.0, 0.95

    def obj(w):
        r = S @ w
        centred = (S - S.mean(axis=0)) @ w
        k = int(np.ceil((1 - a) * len(S)))
        cvar = np.sort(-centred)[-k:].mean()
        return -(S.mean(axis=0) @ w) + (ra / 2.0) * cvar

    res = pf.cvar_book(S, ra, a)
    assert res["status"] == "optimal" and abs(res["weights"].sum() - 1.0) < 1e-9 and (res["weights"] >= -1e-12).all()
    assert abs(res["weights"][0] - _grid_best(S, obj)) < 0.03
    # the same programme through the platform's own call
    cfg = pa.AllocConfig(allocator="cvar", risk_aversion=ra, cvar_alpha=a, cost_bps=0.0, limits=pa.Limits())
    direct = pa._cvar_lp(pd.Series(S.mean(axis=0), index=["a0", "a1"]), S - S.mean(axis=0), pd.Series([0.5, 0.5], index=["a0", "a1"]), cfg, None)
    assert np.allclose(res["weights"], direct.weights.to_numpy())


def test_the_utility_book_matches_a_brute_force_search_for_log_and_crra_and_exponential():
    rng = np.random.default_rng(1)
    S = np.column_stack([rng.normal(0.02, 0.06, 6000), rng.normal(0.012, 0.02, 6000)])
    for kind, par in (("crra", 1.0), ("crra", 6.0), ("exponential", 8.0)):
        u = pf.utility(kind, par)
        best = _grid_best(S, lambda w: -float(u(S @ w).mean()))
        res = pf.utility_book(S, kind, par)
        assert res["status"] == "optimal" and abs(res["weights"][0] - best) < 0.01, (kind, par, res["weights"], best)


def test_log_utility_with_one_risky_gaussian_asset_matches_the_kelly_fraction_approximately():
    """Two assets: a riskless-like asset (zero return, zero variance) and one with mean m, variance s^2: the log-utility fraction is about m / s^2 (clipped to the box)."""
    rng = np.random.default_rng(2)
    m, s = 0.01, 0.1
    S = np.column_stack([np.zeros(20000), rng.normal(m, s, 20000)])
    res = pf.utility_book(S, "crra", 1.0)
    assert res["weights"][1] == pytest.approx(min(1.0, (m + 0.0) / s ** 2 - 0.0), abs=0.15) or res["weights"][1] > 0.8
    assert res["certainty_equivalent_return"] == pytest.approx(np.exp(res["expected_utility"]) - 1.0)


def test_mean_variance_matches_the_closed_form_in_the_interior_and_the_box_binds_otherwise():
    mu = np.array([0.02, 0.01])
    cov = np.array([[0.04, 0.0], [0.0, 0.01]])
    ra = 4.0
    # two assets summing to one: maximise w mu0 + (1 - w) mu1 - (ra/2)(w^2 s0 + (1-w)^2 s1)  =>  w* = (mu0 - mu1 + ra s1) / (ra (s0 + s1))
    w = (mu[0] - mu[1] + ra * cov[1, 1]) / (ra * (cov[0, 0] + cov[1, 1]))
    res = pf.mean_variance_book(mu, cov, ra)
    assert res["status"] == "optimal" and res["weights"][0] == pytest.approx(w, abs=1e-4)
    capped = pf.mean_variance_book(np.array([0.05, 0.01]), cov, 1.0, max_weight=0.6)                              # the unconstrained optimum is 1.0: the cap binds
    assert capped["weights"][0] == pytest.approx(0.6, abs=1e-6)
    with pytest.raises(ValueError):
        pf.mean_variance_book(mu, cov, ra, min_weight=0.2)                                                       # the platform solver has no floor: refused rather than silently ignored


def test_books_respect_the_limits_and_infeasible_limits_are_refused():
    S = np.random.default_rng(3).normal(0.01, 0.03, (500, 4))
    for res in (pf.cvar_book(S, 3.0, 0.9, max_weight=0.4), pf.utility_book(S, "crra", 3.0, max_weight=0.4, min_weight=0.05)):
        assert (res["weights"] <= 0.4 + 1e-8).all() and abs(res["weights"].sum() - 1) < 1e-8
    with pytest.raises(ValueError):
        pf.cvar_book(S, 3.0, 0.9, max_weight=0.2)
    with pytest.raises(ValueError):
        pf.utility_book(S, "crra", 3.0, min_weight=0.3)
    with pytest.raises(ValueError):
        pf.utility_book(S, "power", 3.0)
    with pytest.raises(ValueError):
        pf.cvar_book(S[:50])
    with pytest.raises(ValueError):
        pf.cvar_book(np.where(S > 0.05, np.nan, S))
    with pytest.raises(ValueError):
        pf._limits(long_only=False)


def test_book_metrics_are_the_definitions():
    rng = np.random.default_rng(4)
    truth = rng.normal(0.01, 0.05, (200000, 2))
    m = pf.book_metrics([0.5, 0.5], truth, 0.95, 3.0)
    sd = np.sqrt(0.5 * 0.05 ** 2)
    assert m["mean"] == pytest.approx(0.01, abs=5e-4) and m["std"] == pytest.approx(sd, rel=0.02)
    assert m["cvar"] == pytest.approx(-0.01 + sd * stats.norm.pdf(stats.norm.ppf(0.95)) / 0.05, abs=2e-3)       # CVaR of a normal loss


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ point forecast vs distribution
def test_in_a_gaussian_world_the_distribution_adds_nothing_to_the_decision():
    r = pf.compare_point_and_distribution("gaussian", n_train=3000, n_rep=12, n_truth=100000, seed=1, include_cvar=False)
    d = r["utility_minus_point_ce"]
    assert abs(d["mean"]) < 3 * d["se"] + 1e-6 and abs(d["mean"]) < 1e-4                                          # equal books up to estimation noise
    assert np.allclose(r["books"]["point"]["mean_weights"], r["books"]["utility"]["mean_weights"], atol=0.03)


def test_the_skewed_worlds_have_the_stated_matched_moments():
    for world in ("mild_skew", "skew"):
        draw, _ = pf.true_sampler(world)
        x = draw(1_000_000, np.random.default_rng(0))
        assert np.allclose(x[:, :2].mean(axis=0), 0.012, atol=2e-4) and np.allclose(x[:, :2].std(axis=0), 0.05, atol=3e-4)
        m = pf.crash_margin(world)
        assert m.mean()[0] == pytest.approx(0.012, abs=1e-9) and m.std()[0] == pytest.approx(0.05, abs=1e-9)
        assert stats.skew(x[:, 1]) < -1.0 and abs(stats.skew(x[:, 0])) < 0.02


def test_a_severe_crash_asset_is_avoided_by_the_distribution_book_and_the_gain_is_established_with_enough_data():
    r = pf.compare_point_and_distribution("skew", n_train=6000, n_rep=10, n_truth=100000, seed=1, include_cvar=False)
    w_point, w_ut, w_or = (np.array(r["books"][k]["mean_weights"]) for k in ("point", "utility", "oracle"))
    assert w_ut[1] < w_point[1] - 0.08 and abs(w_ut[1] - w_or[1]) < abs(w_point[1] - w_or[1])                       # mean-variance cannot tell the crash asset from its twin; the utility book can
    d = r["utility_minus_point_ce"]
    assert d["mean"] > 0 and d["mean"] / d["se"] > 2.5 and d["share_replications_utility_better"] >= 0.9
    assert r["books"]["utility"]["worst_0.1pct"] > r["books"]["point"]["worst_0.1pct"] + 0.03 and r["books"]["utility"]["cvar"] < r["books"]["point"]["cvar"]
    assert r["books"]["oracle"]["crra_certainty_equivalent"] >= r["books"]["utility"]["crra_certainty_equivalent"] - 1e-9


def test_a_mild_crash_does_not_change_the_decision_enough_to_matter_the_reported_negative():
    """2% chance of a 20% fall with matched mean and variance: the CRRA(5) investor's certainty equivalent gains nothing detectable from knowing the distribution (|t| < 2.5 at 6000 observations)."""
    r = pf.compare_point_and_distribution("mild_skew", n_train=6000, n_rep=10, n_truth=100000, seed=1, include_cvar=False)
    d = r["utility_minus_point_ce"]
    assert abs(d["mean"] / d["se"]) < 2.5 and abs(d["mean"]) < 1e-4


def test_with_few_observations_the_gain_is_not_established_the_reported_negative():
    """1000 observations contain about 10 severe crashes: the tail is poorly estimated and the paired difference is within noise (reported, not hidden)."""
    r = pf.compare_point_and_distribution("skew", n_train=1000, n_rep=10, n_truth=100000, seed=1, include_cvar=False)
    d = r["utility_minus_point_ce"]
    assert d["mean"] / d["se"] < 2.5 and d["share_replications_utility_better"] <= 0.8


def test_the_cvar_book_is_a_different_risk_preference_and_says_so_through_its_lower_mean():
    r = pf.compare_point_and_distribution("skew", n_train=1500, n_rep=4, n_truth=60000, seed=2)
    assert r["books"]["cvar"]["cvar"] < r["books"]["point"]["cvar"] and r["books"]["cvar"]["mean"] < r["books"]["point"]["mean"]


def test_epistemic_uncertainty_enters_the_decision_through_a_pooled_margin():
    certain = Normal([0.012], [0.04])
    members = [Normal([0.012 + d], [0.04]) for d in (-0.05, 0.05)]
    uncertain_mean_member = Normal([0.012], [0.04])                                                              # an ensemble average that discards the disagreement
    pooled = en.linear_pool(members)
    w_ignore = pf.decision_changes([certain, uncertain_mean_member], n=8000, seed=1)["books"]["utility"]
    w_pooled = pf.decision_changes([certain, pooled], n=8000, seed=1)["books"]["utility"]
    assert w_ignore[1] == pytest.approx(0.5, abs=0.08) and w_pooled[1] < w_ignore[1] - 0.08                       # the same mean, but the disagreeing asset is held less


def test_decision_changes_reports_when_the_books_coincide_and_when_they_do_not():
    gauss = pf.decision_changes(_margins([0.012, 0.012, 0.006], [0.05, 0.05, 0.03]), n=10000, seed=1)
    assert not gauss["decision_differs_from_point_forecast"] and gauss["l1_distances"]["mean_variance_vs_utility"] < 0.05
    skew = pf.decision_changes([Normal([0.012], [0.05]), pf.crash_margin("skew"), Normal([0.006], [0.03])], n=12000, seed=1)
    assert skew["decision_differs_from_point_forecast"] and skew["scenario_moments"]["skew"][1] < -1.5
    assert "no tail dependence" in skew["note"]


def test_study_inputs_are_validated():
    with pytest.raises(ValueError):
        pf.compare_point_and_distribution("lognormal")
    with pytest.raises(ValueError):
        pf.compare_point_and_distribution("skew", n_train=10)
    with pytest.raises(ValueError):
        pf.true_sampler("x")
