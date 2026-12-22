"""Independent verification of distributional portfolio optimisation (S10.0.16) and the honest status of S10.0.18."""
from __future__ import annotations

import itertools
import math
import subprocess

import numpy as np
import pytest
from scipy import optimize, stats

from src.distributional import portfolio as pf
from src.distributional.predictive import MixtureNormal, Normal, StudentT


def simplex_grid(d, step):
    k = int(round(1 / step))
    for c in itertools.product(range(k + 1), repeat=d - 1):
        if sum(c) <= k:
            yield np.array(list(c) + [k - sum(c)]) / k


def cvar_frac(loss, alpha):
    """Fractional Rockafellar-Uryasev CVaR: the average of the worst (1-alpha) K losses with the fractional boundary weight."""
    x = np.sort(loss)[::-1]
    m = (1 - alpha) * len(x)
    full = int(math.floor(m + 1e-12))
    s = x[:full].sum() + (m - full) * (x[full] if full < len(x) else 0.0)
    return s / m


def test_cvar_book_equals_independent_brute_force_optimum_of_the_documented_objective():
    rng = np.random.default_rng(1)
    K = 400
    S = np.column_stack([rng.normal(0.010, 0.04, K), 0.01 + 0.02 * rng.standard_t(3, K), rng.normal(0.004, 0.02, K)])
    ra, alpha = 4.0, 0.9
    r = pf.cvar_book(S, risk_aversion=ra, alpha=alpha)
    mu, De = S.mean(0), S - S.mean(0)
    obj = lambda w: mu @ w - (ra / 2) * cvar_frac(-(De @ w), alpha)
    best = max(simplex_grid(3, 0.01), key=obj)
    assert obj(r["weights"]) >= obj(best) - 1e-9                         # LP optimum is at least as good as the best grid point
    assert obj(r["weights"]) - obj(best) < 5e-4                         # and not far above (grid resolution)
    assert abs(r["weights"].sum() - 1) < 1e-9 and (r["weights"] >= -1e-12).all()


def test_cvar_book_weight_cap_and_infeasible_caps():
    rng = np.random.default_rng(2)
    S = rng.normal(0.01, 0.03, (300, 4))
    r = pf.cvar_book(S, max_weight=0.3)
    assert r["weights"].max() <= 0.3 + 1e-9
    with pytest.raises(ValueError):
        pf.cvar_book(S, max_weight=0.2)                                  # 4 x 0.2 < 1: no fully invested book


def test_mean_variance_book_matches_independent_qp():
    rng = np.random.default_rng(3)
    A = rng.standard_normal((4, 4))
    cov = A @ A.T / 50 + np.eye(4) * 0.01
    mu = np.array([0.02, 0.01, 0.03, 0.005])
    g = 5.0
    r = pf.mean_variance_book(mu, cov, g)
    res = optimize.minimize(lambda w: -(mu @ w - g / 2 * w @ cov @ w), np.full(4, 0.25), method="SLSQP", bounds=[(0, 1)] * 4, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}], options={"ftol": 1e-14})
    assert np.allclose(r["weights"], res.x, atol=2e-3)
    with pytest.raises(ValueError):
        pf.mean_variance_book(mu, cov, g, min_weight=0.05)               # the solver would silently ignore a floor: the module refuses


def test_utility_book_equals_brute_force_grid_for_crra_and_exponential():
    rng = np.random.default_rng(4)
    S = np.column_stack([rng.normal(0.012, 0.05, 2000), np.where(rng.random(2000) < 0.03, rng.normal(-0.3, 0.05, 2000), rng.normal(0.02, 0.03, 2000)), rng.normal(0.006, 0.02, 2000)])
    for kind, par in (("crra", 5.0), ("crra", 1.0), ("exponential", 8.0)):
        u = pf.utility(kind, par)
        r = pf.utility_book(S, kind, par)
        f = lambda w: u(S @ w).mean()
        best = max(simplex_grid(3, 0.02), key=f)
        assert f(r["weights"]) >= f(best) - 1e-9, (kind, par)
        # certainty equivalent definition: u(CE) = EU
        ce = r["certainty_equivalent_return"]
        assert u(np.array([ce]))[0] == pytest.approx(r["expected_utility"], rel=1e-8, abs=1e-10)


def test_crra_floor_reported_and_utility_functions_values():
    S = np.column_stack([np.where(np.arange(300) % 100 == 0, -1.5, 0.01), np.full(300, 0.003)])
    r = pf.utility_book(S, "crra", 3.0)
    assert r["crra_floor_scenarios"] == 3 and r["weights"][1] > 0.9
    assert pf.utility("crra", 1.0)(np.array([0.1]))[0] == pytest.approx(math.log(1.1))
    assert pf.utility("crra", 3.0)(np.array([0.1]))[0] == pytest.approx((1.1 ** -2 - 1) / -2)
    with pytest.raises(ValueError):
        pf.utility("crra", 0.0)


def test_gaussian_copula_scenarios_preserve_margins_and_spearman_and_have_no_tail_dependence():
    margins = [StudentT([0.0], [1.0], 4.0), Normal([0.5], [2.0]), MixtureNormal([[0.7, 0.3]], [[0.0, -2.0]], [[0.5, 1.0]])]
    corr = np.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.0], [0.3, 0.0, 1.0]])
    S = pf.scenarios_from_forecasts(margins, corr, n=20000, seed=3)
    for j, m in enumerate(margins):
        pit = m.cdf(S[:, j].copy() if len(m) == 1 else S[:, j]) if False else None
    # margins: KS of the scenario column against the margin's cdf
    for j, m in enumerate(margins):
        cdfv = np.array([m.cdf(np.array([x]))[0] for x in S[::40, j]])
        assert stats.kstest(cdfv, "uniform").pvalue > 0.001
    # Gaussian copula: Spearman rho = (6/pi) asin(r/2)
    rho = stats.spearmanr(S[:, 0], S[:, 1])[0]
    assert rho == pytest.approx(6 / math.pi * math.asin(0.6 / 2), abs=0.02)
    # no lower-tail dependence: P(U2 < q | U1 < q) -> 0 as q -> 0 for a Gaussian copula; for 0.6 correlation and q=0.001 it is far below that of a t copula
    U = np.column_stack([stats.rankdata(S[:, 0]), stats.rankdata(S[:, 1])]) / (len(S) + 1)
    q = 0.01
    lam_g = np.mean((U[:, 0] < q) & (U[:, 1] < q)) / q
    rng = np.random.default_rng(5)
    Z = rng.multivariate_normal([0, 0], [[1, 0.6], [0.6, 1]], 200000) / np.sqrt(rng.chisquare(3, 200000) / 3)[:, None]
    Ut = stats.t.cdf(Z, 3)
    lam_t = np.mean((Ut[:, 0] < q) & (Ut[:, 1] < q)) / q
    assert lam_t > 1.5 * lam_g


def test_scenarios_reject_garbage_and_nonpsd_correlation_is_repaired_or_refused():
    m = Normal([0.0], [1.0])
    with pytest.raises(ValueError):
        pf.scenarios_from_forecasts([Normal([0.0, 1.0], [1.0, 1.0])])
    with pytest.raises(ValueError):
        pf.scenarios_from_forecasts([m, m], np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        pf.scenarios_from_forecasts([m, m], np.array([[1.0, 0.5], [0.4, 1.0]]))
    with pytest.raises(ValueError):
        pf.scenarios_from_forecasts([m], n=10)
    S = pf.scenarios_from_forecasts([m, m, m], np.array([[1, 0.99, -0.99], [0.99, 1, 0.99], [-0.99, 0.99, 1.0]]), n=500)    # not PSD: repaired
    assert np.isfinite(S).all()


def test_epistemic_disagreement_reduces_weight_of_the_pooled_asset():
    from src.distributional.ensemble import linear_pool

    agree = [Normal([0.01], [0.04]), Normal([0.01], [0.04])]
    disagree = [Normal([0.05], [0.04]), Normal([-0.03], [0.04])]            # same pooled mean 0.01, but members disagree
    calm = Normal([0.01], [0.04])
    w = {}
    for nm, ms in (("agree", agree), ("disagree", disagree)):
        pooled = linear_pool(ms)
        S = pf.scenarios_from_forecasts([pooled, calm], None, n=8000, seed=1)
        w[nm] = pf.utility_book(S, "crra", 5.0)["weights"][0]
    assert w["disagree"] < w["agree"] + 1e-6


# ------------------------------------------------------------------------------------------------------------ the simulated-truth decision study
def test_crash_worlds_match_mean_and_variance_exactly_and_crash_probability():
    for world in ("mild_skew", "skew"):
        p, m1, s1, m2, s2 = pf._crash_params(world)
        mean = (1 - p) * m1 + p * m2
        var = (1 - p) * s1 ** 2 + p * s2 ** 2 + p * (1 - p) * (m1 - m2) ** 2
        assert mean == pytest.approx(pf.MEAN0, abs=1e-12) and math.sqrt(var) == pytest.approx(pf.SD0, abs=1e-12)
    draw, _ = pf.true_sampler("skew")
    x = draw(2_000_000, np.random.default_rng(0))
    assert x[:, 1].mean() == pytest.approx(0.012, abs=3e-4) and x[:, 1].std() == pytest.approx(0.05, rel=0.01)
    assert np.mean(x[:, 1] < -0.3) == pytest.approx(0.01, abs=0.0005)


@pytest.mark.parametrize("seed", [201, 202, 203])
def test_severe_crash_world_utility_book_beats_point_book_at_n_6000_with_fresh_seeds(seed):
    """Claim: +5.6e-4 (se 1.4e-4), 12/12 replications at n = 6000. Fresh seeds, 12 replications each."""
    r = pf.compare_point_and_distribution("skew", n_train=6000, n_rep=12, seed=seed, include_cvar=False)
    d = r["utility_minus_point_ce"]
    assert d["mean"] > 0 and d["mean"] / d["se"] > 2.0 and d["share_replications_utility_better"] >= 0.75
    assert 1e-4 < d["mean"] < 2e-3
    assert r["books"]["utility"]["worst_0.1pct"] > r["books"]["point"]["worst_0.1pct"]
    assert r["books"]["utility"]["mean_weights"][1] < r["books"]["point"]["mean_weights"][1]


def test_gaussian_world_shows_no_difference_between_books():
    ds = []
    for seed in (301, 302, 303):
        d = pf.compare_point_and_distribution("gaussian", n_train=6000, n_rep=12, seed=seed, include_cvar=False)["utility_minus_point_ce"]
        ds.append(d["mean"] / d["se"])
    assert max(abs(x) for x in ds) < 3.5 and abs(np.mean(ds)) < 2.0


def test_oracle_book_is_an_estimate_from_20000_draws_and_a_1m_draw_oracle_dominates_every_book():
    """The study's 'oracle' book is maximised on min(n_truth, 20000) draws, so it is itself noisy (with n_truth=100000 the average utility book of 4 replications has a HIGHER true CE than the
    reported oracle: 0.008617 against 0.008581). A 1.5-million-draw oracle computed here dominates both."""
    r = pf.compare_point_and_distribution("skew", n_train=3000, n_rep=4, seed=7, n_truth=100000, include_cvar=False)
    draw, _ = pf.true_sampler("skew")
    big = draw(1_500_000, np.random.default_rng(99))
    u = pf.utility("crra", 5.0)
    res = optimize.minimize(lambda x: -u(big @ x).mean(), np.full(3, 1 / 3), method="SLSQP", bounds=[(0, 1)] * 3, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], options={"ftol": 1e-13})
    w = res.x
    ev = draw(400_000, np.random.default_rng(1234))
    ce = lambda wt: pf.book_metrics(wt, ev, 0.95, 5.0)["crra_certainty_equivalent"]
    assert ce(w) >= ce(np.array(r["books"]["utility"]["mean_weights"])) - 2e-5
    assert ce(w) >= ce(np.array(r["books"]["point"]["mean_weights"]))


def test_decision_changes_flags_and_does_not_flag_identical_assets():
    same = [Normal([0.01], [0.05]), Normal([0.01], [0.05])]
    r = pf.decision_changes(same, n=4000, seed=1)
    assert r["decision_differs_from_point_forecast"] is False
    crash = [pf.crash_margin("skew"), Normal([pf.MEAN0], [pf.SD0]), Normal([0.006], [0.03])]
    r2 = pf.decision_changes(crash, n=6000, seed=1)
    assert r2["decision_differs_from_point_forecast"] is True


# ------------------------------------------------------------------------------------------------------------ existing allocator unchanged, S10.0.18 honest
def test_existing_portfolio_alloc_and_scoring_files_are_byte_identical_to_the_original_commit():
    base = "4123a1c"
    for f in ("src/ml/portfolio_alloc.py", "src/forecast/scoring.py", "src/probability/evt.py", "src/ml/contracts.py"):
        out = subprocess.run(["git", "diff", "--stat", base, "HEAD", "--", f], capture_output=True, text=True).stdout
        assert out.strip() == "", f


def test_s10_0_18_is_honestly_not_verified_and_allocation_run_now_reads_distributions():
    """History: this test pinned that ``forecast_kind = 'distribution'`` was read as the mean and that no distributional input reached the optimiser. Round 3 (owner assignment) wired it: the status check is kept
    (the row may be anything short of Verified until an independent pass) and the two assertions about the old no-op are replaced by their TRUE OPPOSITES (the former source-text pins are inverted and a behavioural
    check is added: a distribution with the same mean and a fatter left tail gives a different, more defensive book)."""
    import csv
    import inspect

    import numpy as np
    import pandas as pd

    from src.ml import alloc_distribution as dist
    from src.ml import portfolio_alloc as pa
    from tests.test_portfolio_allocation import panel, score_of, signal

    rows = list(csv.DictReader(open("tracking/requirements.csv", encoding="utf-8")))
    row = [r for r in rows if r.get("id") == "S10.0.18" or r.get(list(r.keys())[0]) == "S10.0.18"][0]
    # originally "In progress or Not started" (the engine did not read distributions); the portfolio-engine route consumes a density model and, since round 3, the allocation run() consumes a distribution (not
    # independently verified yet), so the honest states are everything short of Verified.
    assert list(row.values())[4] in ("In progress", "Not started", "Implemented — unverified", "Failed verification")
    # former assertion: forecast_kind 'distribution' is accepted but handled exactly like 'return'. Now: it is no longer flattened, and the module that reads the distribution is wired in.
    src = inspect.getsource(pa)
    assert 'if kind == "return" or kind == "distribution":' not in src
    assert "alloc_distribution" in src and "distribution" in src
    with pytest.raises(pa.AllocationError, match="not a point forecast"):
        pa.to_expected_return(pd.DataFrame({"a": [0.01]}), "distribution")
    # former assertion: no distributional input reaches the optimiser. Now: same mean, fatter left tail in asset 0 -> a different, more defensive allocation.
    r = panel(vols=(0.01, 0.01, 0.01), seed=1, n=330)

    def book(tail):
        rng = np.random.default_rng(0)
        b = rng.standard_normal((len(r), 200, 3)) * 0.03
        if tail:
            b[..., 0] = np.where(rng.random((len(r), 200)) < 0.08, -0.20, b[..., 0])
        b = b - b.mean(axis=1, keepdims=True) + 0.01
        p = dist.DistributionPanel(r.index, tuple(r.columns), 5, b, "density-test", r.index)
        w, _ = pa.run(score_of(r, [0.01] * 3), r, None, signal("cvar", forecast_kind="distribution", risk_aversion=10.0), distribution=p)
        return w.iloc[-1]

    thin, fat = book(False), book(True)
    assert fat["S0"] < thin["S0"] - 0.10, (thin.to_dict(), fat.to_dict())
