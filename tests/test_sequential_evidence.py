"""The sequential evidence engine: analytical identities, predictability of the bets (no look-ahead), Ville's inequality and confidence-sequence coverage by simulation, online FDR control, e-backtests,
the change detector, invalid inputs and the documented behaviour under violated assumptions. Simulations are seeded; a rate is checked against the guarantee through its Wilson interval, so a failure
means the guarantee was contradicted, not that Monte Carlo noise was unlucky."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import integrate, stats

from src.validation import sequential as sq
from src.validation import sequential_sim as sim


def _ok(k, n, bound):
    """True unless the Wilson 95% interval lies entirely above the guaranteed bound."""
    return sim.wilson(k, n)[1] <= bound


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ betting e-processes
def test_fixed_bet_capital_equals_the_product_of_its_factors():
    x = np.array([0.2, -0.4, 0.9, 0.1, -0.7])
    ep = sq.betting_e_process(x, 0.0, -1.0, 1.0, bet="fixed", fixed_lambda=0.8)
    xs, m = (x + 1) / 2, 0.5
    assert np.allclose(ep.log_e, np.cumsum(np.log(1 + 0.8 * (xs - m))), atol=1e-12)


def test_the_two_sides_are_mirror_images():
    x = np.random.default_rng(1).uniform(-1, 1, 60)
    up = sq.betting_e_process(x, 0.0, -1, 1, side="greater", bet="fixed", fixed_lambda=0.5).log_e
    dn = sq.betting_e_process(-x, 0.0, -1, 1, side="less", bet="fixed", fixed_lambda=0.5).log_e
    assert np.allclose(up, dn)


def test_bets_are_predictable_changing_a_later_observation_never_changes_an_earlier_bet():
    rng = np.random.default_rng(2)
    x = rng.uniform(-1, 1, 80) + 0.1
    a = sq.betting_e_process(x, 0.0, -1.5, 1.5)
    y = x.copy()
    y[50:] = rng.uniform(-1, 1, 30)                                              # rewrite the future
    b = sq.betting_e_process(y, 0.0, -1.5, 1.5)
    assert np.array_equal(a.bets[:51], b.bets[:51]) and np.allclose(a.log_e[:50], b.log_e[:50])


def test_the_capital_is_positive_and_bets_respect_the_cap_whatever_the_data():
    x = np.r_[np.full(30, -1.0), np.full(30, 1.0), np.full(30, -1.0)]            # the harshest sequences for a bettor
    ep = sq.betting_e_process(x, 0.0, -1, 1, cap=0.9)
    assert np.all(np.isfinite(ep.log_e)) and ep.bets.max() <= 0.9 / 0.5 + 1e-12 and ep.bets.min() >= 0


def test_ville_inequality_holds_under_continuous_monitoring_for_the_mixture_and_the_plugin_bet():
    rng = np.random.default_rng(3)
    n_sims, alpha = 600, 0.05
    km = kb = 0
    for _ in range(n_sims):
        x = rng.uniform(-1, 1, 250)
        km += sq.mixture_e_process(x, 0.0, -1, 1, alpha_levels=(alpha,)).crossing(alpha) is not None
        kb += sq.betting_e_process(x, 0.0, -1, 1, alpha_levels=(alpha,)).crossing(alpha) is not None
    assert _ok(km, n_sims, alpha) and _ok(kb, n_sims, alpha), (km, kb)


def test_the_null_may_be_composite_a_true_mean_below_the_null_is_still_protected():
    rng = np.random.default_rng(4)
    k = sum(sq.mixture_e_process(rng.uniform(-1, 1, 250) - 0.1, 0.0, -1.5, 1.5, alpha_levels=(0.05,)).crossing(0.05) is not None for _ in range(400))
    assert k / 400 <= 0.05


def test_evidence_accumulates_against_a_false_null_and_stops_earlier_for_larger_effects():
    rng = np.random.default_rng(5)
    t = []
    for eff in (0.15, 0.4):
        c = [sq.mixture_e_process(rng.uniform(-1, 1, 1500) + eff, 0.0, -2, 2, alpha_levels=(0.05,)).crossing(0.05) for _ in range(30)]
        assert all(v is not None for v in c)
        t.append(np.median(c))
    assert t[1] < t[0]


def test_anytime_valid_p_is_the_reciprocal_of_the_running_maximum():
    x = np.random.default_rng(6).uniform(-1, 1, 200) + 0.2
    ep = sq.mixture_e_process(x, 0.0, -1.5, 1.5)
    assert ep.summary()["anytime_valid_p"] == pytest.approx(min(1.0, np.exp(-ep.log_e.max())))


@pytest.mark.parametrize("kwargs, text", [({"x": [0.0, np.nan], "lower": -1, "upper": 1}, "finite"), ({"x": [0.0, 2.0], "lower": -1, "upper": 1}, "outside"), ({"x": [0.0], "lower": 1, "upper": -1}, "upper > lower")])
def test_invalid_inputs_are_refused_with_the_reason(kwargs, text):
    with pytest.raises(ValueError, match=text):
        sq.betting_e_process(kwargs["x"], 0.0, kwargs["lower"], kwargs["upper"])


def test_a_null_mean_on_or_beyond_a_bound_is_refused_and_clipping_is_counted():
    with pytest.raises(ValueError, match="strictly inside"):
        sq.betting_e_process([0.0, 0.5], 1.0, -1, 1)
    ep = sq.betting_e_process([0.0, 3.0, -4.0], 0.0, -1, 1, clip=True)
    assert ep.n_clipped == 2 and any("clipped" in n for n in ep.notes)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ confidence sequences
def test_betting_confidence_sequence_covers_at_every_time_with_the_stated_probability():
    rng = np.random.default_rng(7)
    n_sims, alpha, miss = 400, 0.1, 0
    for _ in range(n_sims):
        x = rng.uniform(-1, 1, 120) + 0.05
        cs = sq.confidence_sequence_betting(x, -1.5, 1.5, alpha=alpha, grid=121)
        ok = np.isfinite(cs.lower) & (cs.lower <= 0.05) & (cs.upper >= 0.05)
        miss += not ok.all()
    assert _ok(miss, n_sims, alpha), miss


def test_betting_confidence_sequence_narrows_contains_the_estimate_and_is_nested_over_time():
    x = np.random.default_rng(8).uniform(-1, 1, 400) + 0.3
    cs = sq.confidence_sequence_betting(x, -1.5, 1.5, alpha=0.05, grid=201, every=20)
    w = cs.upper - cs.lower
    assert w[-1] < w[0] and np.all(cs.lower <= cs.estimate + 1e-9) and np.all(cs.estimate <= cs.upper + 1e-9)
    assert np.all(np.diff(cs.lower) >= -1e-12) and np.all(np.diff(cs.upper) <= 1e-12), "the intersection over time makes the sets nested"


def test_the_confidence_sequence_is_refused_when_the_grid_would_not_fit_in_memory():
    with pytest.raises(ValueError, match="cells"):
        sq.confidence_sequence_betting(np.zeros(100_000), -1, 1, grid=801)


def test_normal_mixture_boundary_matches_its_closed_form_and_is_valid_at_any_tuning():
    x = np.random.default_rng(9).normal(0.1, 1.0, 300)
    alpha, sigma = 0.05, 1.0
    cs = sq.confidence_sequence_subgaussian(x, sigma, alpha, t_opt=100)
    v = float(np.exp(__import__("scipy.optimize", fromlist=["minimize_scalar"]).minimize_scalar(
        lambda lv: np.sqrt((100 + 1 / np.exp(lv)) * (np.log1p(np.exp(lv) * 100) + 2 * np.log(2 / alpha))) / 100, bounds=(-30, 30), method="bounded").x))
    t = 250
    half = np.sqrt((sigma**2 * t + 1 / v) * (np.log1p(v * sigma**2 * t) + 2 * np.log(2 / alpha))) / t
    assert cs.upper[t - 1] - cs.estimate[t - 1] == pytest.approx(half, rel=1e-6)
    rng = np.random.default_rng(10)
    for t_opt in (20, 2000):                                                     # coverage whatever the tuning time
        miss = sum(bool(((lambda c: (c.lower > 0) | (c.upper < 0))(sq.confidence_sequence_subgaussian(rng.standard_normal(200), 1.0, 0.1, t_opt=t_opt))).any()) for _ in range(500))
        assert _ok(miss, 500, 0.1), (t_opt, miss)


def test_the_mixture_supermartingale_identity_behind_the_boundary():
    """E over lambda ~ N(0, v) of exp(lambda S - lambda^2 a / 2) equals (1 + v a)^(-1/2) exp(v S^2 / (2 (1 + v a))): checked by quadrature."""
    v, a, s = 0.7, 3.0, 1.9
    val, _ = integrate.quad(lambda lam: np.exp(lam * s - lam**2 * a / 2) * stats.norm.pdf(lam, 0, np.sqrt(v)), -40, 40)
    assert val == pytest.approx((1 + v * a) ** -0.5 * np.exp(v * s**2 / (2 * (1 + v * a))), rel=1e-7)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ SPRT
def test_sprt_boundaries_and_operating_characteristics():
    out = sq.sprt_gaussian(np.full(100, 1.0), 0.0, 1.0, 1.0, alpha=0.05, beta=0.2)
    assert out["upper_boundary"] == pytest.approx(np.log(0.8 / 0.05)) and out["lower_boundary"] == pytest.approx(np.log(0.2 / 0.95)) and out["decision"] == "accept_h1"
    rng = np.random.default_rng(11)
    wrong = right = 0
    for _ in range(600):
        wrong += sq.sprt_gaussian(rng.normal(0, 1, 300), 0.0, 0.5, 1.0, 0.05, 0.2)["decision"] == "accept_h1"
        right += sq.sprt_gaussian(rng.normal(0.5, 1, 300), 0.0, 0.5, 1.0, 0.05, 0.2)["decision"] == "accept_h0"
    assert _ok(wrong, 600, 0.05) and _ok(right, 600, 0.2)
    with pytest.raises(ValueError):
        sq.sprt_gaussian([0.0], 1.0, 1.0, 1.0)


def test_the_likelihood_ratio_is_a_test_martingale_under_the_null():
    rng = np.random.default_rng(12)
    final = np.array([np.exp(sq.sprt_gaussian(rng.normal(0, 1, 40), 0.0, 0.5, 1.0)["log_likelihood_ratio"][-1]) for _ in range(6000)])
    assert abs(final.mean() - 1.0) < 4 * final.std() / np.sqrt(len(final))


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ e-values and multiple testing
def test_the_calibrator_integrates_to_one_and_round_trips_into_a_valid_p_value():
    for kappa in (0.1, 0.5, 0.9):
        assert integrate.quad(lambda p: float(sq.p_to_e(p, kappa)), 0, 1, limit=200)[0] == pytest.approx(1.0, abs=1e-6)
    assert np.all(sq.e_to_p([0.5, 1.0, 20.0]) == np.array([1.0, 1.0, 0.05]))
    with pytest.raises(ValueError):
        sq.p_to_e(0.5, 1.5)


def test_merging_e_values_by_mean_is_valid_under_dependence_and_product_needs_conditionality():
    assert sq.merge_e_values([4.0, 0.0, 2.0]) == pytest.approx(2.0) and sq.merge_e_values([4.0, 0.5], "product") == pytest.approx(2.0)
    with pytest.raises(ValueError):
        sq.merge_e_values([-1.0])
    rng = np.random.default_rng(13)
    u = rng.uniform(size=20000)
    e1, e2 = sq.p_to_e(u, 0.5), sq.p_to_e(u, 0.2)                                  # perfectly dependent e-values for one null
    assert np.mean((e1 + e2) / 2) < 1.05 and np.mean(e1 * e2) > 1.5                # the mean stays an e-value; the product of dependent e-values is not one


def test_e_bh_known_example_and_fdr_control_under_dependence():
    r = sq.e_bh([100.0, 50.0, 1.0, 0.2, 30.0], 0.1)
    assert r["rejected"].tolist() == [True, True, False, False, True] and r["n_rejected"] == 3
    assert sq.e_bh([1.0, 1.0], 0.05)["n_rejected"] == 0 and sq.e_bonferroni([200.0, 1.0], 0.05)["rejected"].tolist() == [True, False]
    rng = np.random.default_rng(14)
    fdp = []
    for _ in range(600):                                                          # 100 hypotheses, 20 signals, strongly dependent z-scores (equicorrelation 0.8)
        c = rng.standard_normal()
        z = np.sqrt(0.8) * c + np.sqrt(0.2) * rng.standard_normal(100) + 3.5 * (np.arange(100) < 20)
        res = sq.e_bh(sq.p_to_e(stats.norm.sf(z), 0.1), 0.1)["rejected"]
        fdp.append((res[20:]).sum() / max(res.sum(), 1))
    assert np.mean(fdp) <= 0.1 * 80 / 100 + 3 * np.std(fdp) / np.sqrt(600)


def test_gamma_sequence_spends_a_budget_of_one():
    g = sq.gamma_sequence(5000)
    assert g[0] == 0 and g[1:].sum() == pytest.approx(1.0) and np.all(g[1:] > 0)


def test_the_first_levels_of_lord_and_saffron_are_their_initial_wealth_terms():
    p = np.full(5, 0.9)
    g = sq.gamma_sequence(1000)
    assert sq.lord_plus_plus(p, 0.1, w0=0.05, gamma=g)["levels"][0] == pytest.approx(g[1] * 0.05)
    assert sq.saffron(p, 0.1, lam=0.5, w0=0.02, gamma=g)["levels"][0] == pytest.approx(min(0.5, 0.02 * g[1]))


def test_online_procedures_reject_real_signals_and_control_fdr_on_independent_streams():
    r = sim.online_fdr(n_sims=80, n_tests=300, pi1=0.2, effect=3.5, alpha=0.1, rho=0.0, seed=21)["procedures"]
    for k in ("lord_pp", "saffron", "e_lond"):
        assert r[k]["fdr"] <= 0.1 + 3 * r[k]["fdr_se"], (k, r[k])
    assert r["lord_pp"]["power"] > 0.4 and r["saffron"]["power"] > 0.4 and r["uncorrected"]["fdr"] > 0.15, r


def test_e_lond_keeps_fdr_under_arbitrary_dependence():
    r = sim.online_fdr(n_sims=80, n_tests=300, pi1=0.2, effect=3.5, alpha=0.1, rho=0.8, seed=22)["procedures"]["e_lond"]
    assert r["fdr"] <= 0.1 + 3 * r["fdr_se"], r


def test_online_procedures_refuse_more_tests_than_the_budget_covers():
    with pytest.raises(ValueError):
        sq.lord_plus_plus(np.full(50, 0.5), gamma=sq.gamma_sequence(10))


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ applications
def test_compare_forecasters_finds_the_better_one_and_is_valid_when_they_are_equal():
    rng = np.random.default_rng(31)
    a, b = rng.uniform(0, 1, 800), rng.uniform(0, 1, 800)
    out = sq.compare_forecasters(a * 0.7, b, bound=1.0)
    assert out["verdict"] == "A better" and out["anytime_valid"] and out["mean_loss_difference"] < 0
    out = sq.compare_forecasters(b, a * 0.7, bound=1.0)
    assert out["verdict"] == "B better"
    false = 0
    for _ in range(400):
        la, lb = rng.uniform(0, 1, 200), rng.uniform(0, 1, 200)
        false += sq.compare_forecasters(la, lb, bound=1.0)["verdict"] != "no decision"
    assert _ok(false, 400, 0.05), false
    assert sq.compare_forecasters(a, b)["anytime_valid"] is False
    with pytest.raises(ValueError):
        sq.compare_forecasters([1.0], [1.0, 2.0])


def test_sharpe_bounds_cover_the_sharpe_ratio_itself_and_tighten():
    """S = mu / sigma = 0.02 / 0.1 = 0.2 (returns are clipped at five sigma: negligible). The interval bounds rho = mu / sqrt(E r^2) and maps it by the increasing function rho / sqrt(1 - rho^2)."""
    rng = np.random.default_rng(32)
    n_sims, miss = 200, 0
    for _ in range(n_sims):
        r = np.clip(rng.normal(0.02, 0.1, 400), -0.5, 0.5)
        out = sq.sequential_sharpe_bounds(r, -0.5, 0.5, alpha=0.1, grid=101, every=50)
        miss += not (np.all(out["lower"] <= 0.2 + 1e-9) and np.all(out["upper"] >= 0.2 - 1e-9))
    assert _ok(miss, n_sims, 0.1), miss
    w = out["upper"] - out["lower"]
    assert w[-1] < w[0] and any("Exact transformation" in n for n in out["notes"])
    rho = out["estimate"][-1] / np.sqrt(1 + out["estimate"][-1] ** 2)                  # the monotone map is its own inverse relation: S = rho / sqrt(1 - rho^2)
    assert abs(out["estimate"][-1] - rho / np.sqrt(1 - rho**2)) < 1e-9


def test_var_backtest_is_valid_for_a_correct_forecast_and_detects_an_understated_one():
    out = sim.var_es_backtests(n_sims=150, n=750, level=0.975, alpha=0.05, seed=41)
    for k in ("var", "es", "joint"):
        assert _ok(out["correct"][k]["k"], 150, 0.05), (k, out["correct"][k])
    for k in ("var", "es", "joint"):
        assert out["vol_understated_35pct"][k]["rate"] > 0.9 and out["vol_understated_20pct"][k]["rate"] > 0.5, (k, out)


def test_es_statistic_has_conditional_mean_one_under_the_true_var_and_es():
    """The Rockafellar-Uryasev identity: for N(0,1), E[(L - VaR)^+] = q (ES - VaR)."""
    level = 0.975
    q = 1 - level
    var, es = stats.norm.ppf(level), stats.norm.pdf(stats.norm.ppf(level)) / q
    ex, _ = integrate.quad(lambda x: (x - var) * stats.norm.pdf(x), var, 12)
    assert ex == pytest.approx(q * (es - var), rel=1e-7)
    z = np.maximum(np.random.default_rng(42).standard_normal(400000) - var, 0) / (q * (es - var))
    assert abs(z.mean() - 1.0) < 4 * z.std() / np.sqrt(len(z))


def test_var_and_es_backtests_refuse_inconsistent_inputs():
    with pytest.raises(ValueError, match="exceed"):
        sq.es_e_process([1.0, 2.0], [1.0, 1.0], [0.5, 1.0])
    with pytest.raises(ValueError):
        sq.var_e_process([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        sq.var_e_process([1.0], [1.0], level=1.5)


def test_the_previous_breach_bettor_has_more_power_against_clustering_than_the_default():
    out = sim.var_es_backtests(n_sims=100, n=300, seed=43)["clustered_breaches_correct_rate"]
    assert out["by_previous_breach"]["rate"] > out["default_bettor"]["rate"], out


def test_e_detector_has_the_stated_run_length_under_no_change_and_detects_a_decay():
    rng = np.random.default_rng(51)
    runs = []
    for _ in range(150):
        d = sq.e_detector(rng.uniform(-1, 1, 1500) + 0.2, 0.2, -1.5, 1.5, delta=0.2, alpha=0.01)
        runs.append(d["alarm_index"] + 1 if d["alarm_index"] is not None else 1500)
    assert np.mean(runs) >= 100 * 0.8, "run length under no change must be at least 1/alpha (censoring only makes the mean smaller than the truth)"
    delays, change = [], []
    for _ in range(60):
        x = np.r_[rng.uniform(-1, 1, 300) + 0.2, rng.uniform(-1, 1, 400) - 0.1]
        d = sq.e_detector(x, 0.2, -1.5, 1.5, delta=0.2, alpha=1e-4)
        if d["alarm_index"] is not None and d["alarm_index"] >= 300:
            delays.append(d["alarm_index"] - 300)
            change.append(d["estimated_change_index"])
    # expected delay ~ log(1/alpha) / g for the per-step log-growth g of the bet under the post-change mean (a Shiryaev-Roberts statistic is faster than this single-start bound)
    d_s, m_s, shift_s, var_s = 0.2 / 3, 0.2 / 3 + 0.5, 0.3 / 3, (1 / 3) / 9
    lam = d_s / ((0.5 + 0.2 / 3 + 0.0) * (1 - (0.5 + 0.2 / 3)) + d_s**2)
    g = lam * shift_s - 0.5 * lam**2 * var_s
    bound = np.log(1e4) / g
    assert len(delays) >= 55 and np.median(delays) < bound and abs(np.median(change) - 300) < 80, (np.median(delays), bound, np.median(change))
    with pytest.raises(ValueError):
        sq.e_detector([0.0], 0.0, -1, 1, delta=5.0)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ simulations of the guarantees and of their violation
def test_peeking_inflates_the_t_test_but_not_the_anytime_valid_procedures():
    r = sim.peeking_type1(n_sims=300, n_max=250, seed=61)
    assert r["t_test_with_peeking"]["ci95"][0] > 0.2, r["t_test_with_peeking"]
    assert r["betting_e_process"]["ci95"][0] <= 0.05 and r["normal_mixture_confidence_sequence"]["ci95"][0] <= 0.05
    assert r["fixed_sample_t_test_read_once"]["ci95"][0] <= 0.05 <= r["fixed_sample_t_test_read_once"]["ci95"][1] + 0.02


def test_assumption_violations_behave_as_documented():
    r = sim.assumption_violations(n_sims=250, n=300, seed=62)
    assert r["iid_bounded"]["ci95"][0] <= 0.05 and r["volatility_clustering"]["ci95"][0] <= 0.05 and r["heavy_tails_clipped"]["ci95"][0] <= 0.05
    assert r["ar1_positive"]["ci95"][0] > 0.05, "a conditional mean that is not the null mean breaks the guarantee"
    assert r["negative_skew_clipped"]["rate"] > 0.5, "clipping a skewed series changes the null being tested"


def test_power_curve_rows_are_monotone_in_the_effect():
    rows = sim.power_and_delay(effects=(0.05, 0.2), n_sims=60, n_max=500, seed=63)["rows"]
    assert rows[1]["power_e_process"]["rate"] >= rows[0]["power_e_process"]["rate"] and rows[1]["median_stopping_time"] < (rows[0]["median_stopping_time"] or 10**9)


def test_every_method_documents_its_assumptions():
    for key, doc in sq.METHOD_ASSUMPTIONS.items():
        for field in ("label", "guarantee", "null", "bounded", "dependence", "moments", "reference"):
            assert doc.get(field), (key, field)
    assert len(sq.METHOD_ASSUMPTIONS) >= 12


def test_results_are_reproducible():
    a = sim.peeking_type1(n_sims=40, n_max=100, seed=5)
    b = sim.peeking_type1(n_sims=40, n_max=100, seed=5)
    assert a == b
