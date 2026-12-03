"""Independent verification of Hawkes estimation: MLE recovery with honest (Wilson) coverage, the boundary case alpha = 0, near-critical behaviour, the stability constraint, the elastic-net solver (KKT
conditions checked with the verifier's own gradient), time-rescaling size and power, Ljung-Box against statsmodels, and the likelihood-ratio test of no cross-excitation under a Poisson null."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.stats.proportion import proportion_confint

from src.microstructure import hawkes as hk
from src.microstructure import hawkes_diag as hd
from src.microstructure import hawkes_sim as hs
from src.validation.sequential_sim import wilson

warnings.filterwarnings("ignore")


def _wilson_ok(k, n, target):
    lo, hi = proportion_confint(k, n, method="wilson")
    return lo <= target <= hi


# ============================================================================================================================================== helper correctness
@pytest.mark.parametrize("k,n", [(0, 20), (20, 20), (3, 40), (19, 20), (100, 300)])
def test_the_wilson_helper_equals_statsmodels(k, n):
    r = wilson(k, n)
    lo, hi = proportion_confint(k, n, method="wilson")
    assert r[0] == pytest.approx(k / n) and r[1] == pytest.approx(lo, abs=1e-4) and r[2] == pytest.approx(hi, abs=1e-4)      # the helper uses z = 1.96, statsmodels 1.959964


def test_ljung_box_equals_statsmodels():
    rng = np.random.default_rng(0)
    for x in (rng.standard_normal(200), np.cumsum(rng.standard_normal(200)) * 0.1 + rng.standard_normal(200), rng.exponential(1.0, 150)):
        mine = hd.ljung_box(x, 10)
        ref = acorr_ljungbox(x, lags=[10], return_df=True)
        assert mine["statistic"] == pytest.approx(float(ref["lb_stat"].iloc[0]), rel=1e-9)
        assert mine["p_value"] == pytest.approx(float(ref["lb_pvalue"].iloc[0]), rel=1e-7)


# ============================================================================================================================================== MLE recovery and honest coverage
def _fit_rep(p, T, seed, tie="shared"):
    ev = hs.simulate_cluster(p, T, seed=seed, max_events=100000)
    return ev, hk.fit_mle(ev, "exp", kernel_tie=tie, n_starts=3, std_errors=True, max_branching=None)


def test_univariate_mle_is_consistent_and_wald_intervals_cover_near_nominal_at_t_400():
    mu, a, b = 0.5, 0.4, 5.0
    p = hk.HawkesParams.simple([mu], [[a]], b)
    est, hits, n = [], 0, 0
    for r in range(160):
        ev, f = _fit_rep(p, 400.0, 31_000 + r)
        est.append((f.params.mu[0, 0], f.params.alpha[0, 0, 0], f.params.beta[0, 0]))
        se = f.standard_errors
        assert se["available"]
        hits += abs(f.params.alpha[0, 0, 0] - a) <= 1.959964 * se["alpha"][0][0][0]
        n += 1
    est = np.array(est)
    for k, truth in enumerate((mu, a, b)):
        m, s = est[:, k].mean(), est[:, k].std(ddof=1) / math.sqrt(len(est))
        assert abs(m - truth) < 4 * s + 0.05 * truth, (k, m, truth)                          # small-sample bias is allowed to be a few percent, not more
    assert _wilson_ok(hits, n, 0.95) or hits / n > 0.93, (hits, n)


def test_rmse_of_alpha_shrinks_roughly_like_one_over_root_t():
    p = hk.HawkesParams.simple([0.5], [[0.4]], 5.0)
    rm = []
    for T in (100.0, 400.0):
        e = np.array([_fit_rep(p, T, 61_000 + r)[1].params.alpha[0, 0, 0] for r in range(80)])
        rm.append(float(np.sqrt(((e - 0.4) ** 2).mean())))
    assert rm[1] < 0.75 * rm[0], rm                                                        # the ideal ratio is 0.5; anything above 0.75 would indicate non-consistency


def test_poisson_data_gives_a_boundary_alpha_without_a_wald_interval_and_unbiased_mu():
    rng = np.random.default_rng(3)
    T = 300.0
    ev = hk.EventData([np.sort(rng.uniform(0, T, rng.poisson(0.8 * T)))], T)
    f = hk.fit_mle(ev, "exp", n_starts=3, std_errors=True, max_branching=None)
    assert f.params.alpha[0, 0, 0] < 0.15
    lam = f.params.mu[0, 0] / (1 - f.params.alpha[0, 0, 0])                           # mu and alpha trade off on Poisson data: the identified quantity is the mean rate
    assert lam == pytest.approx(0.8, abs=0.1)
    se = f.standard_errors
    if f.params.alpha[0, 0, 0] < 1e-8:
        assert se["alpha_at_boundary"][0][0][0] is True and math.isnan(se["alpha"][0][0][0]) or se["alpha"][0][0][0] is None


def test_cross_excitation_lr_size_is_not_inflated_under_a_poisson_null():
    """700 replications (T = 200, run outside the suite) gave 37/700 = 5.3% rejections at 5% (Wilson [3.9%, 7.2%]) and 9.4% at 10%: nominal, NOT conservative as the docstring claims. Here a smaller run checks
    that the size is not inflated, with a 99.9% Wilson interval so that the test itself does not fail 5% of the time."""
    rej, n = 0, 0
    for r in range(120):
        rng = np.random.default_rng(1000 + r)
        ev = hk.EventData([np.sort(rng.uniform(0, 100.0, rng.poisson(0.9 * 100.0))) for _ in range(2)], 100.0)
        rej += hd.cross_excitation_lr(ev, None, "shared", 2)["p_value"] < 0.05
        n += 1
    lo, hi = proportion_confint(rej, n, alpha=0.001, method="wilson")
    assert lo <= 0.05, (rej, n, lo, hi)


def test_cross_excitation_lr_detects_a_true_edge_with_high_power():
    p = hk.HawkesParams.simple([0.5, 0.5], [[0.25, 0.0], [0.4, 0.25]], 5.0)
    rej = 0
    for r in range(40):
        ev = hs.simulate_cluster(p, 250.0, seed=2000 + r)
        rej += hd.cross_excitation_lr(ev, None, "shared", 2)["p_value"] < 0.05
    assert rej >= 36, rej


# ============================================================================================================================================== near-critical and the stability constraint
def test_near_critical_flag_is_consistent_with_the_estimate_and_the_constraint_is_never_violated():
    p = hk.HawkesParams.simple([0.2], [[0.97]], 5.0)
    n_flag = 0
    for r in range(20):
        ev = hs.simulate_cluster(p, 600.0, seed=3000 + r)
        f = hk.fit_mle(ev, "exp", n_starts=3, max_branching=0.99)
        assert f.branching_ratio <= 0.99 + 1e-6
        assert f.stability["near_critical"] == (f.branching_ratio > 0.95)
        n_flag += f.stability["near_critical"]
    assert n_flag >= 8, n_flag


def test_a_supercritical_unconstrained_estimate_is_refitted_under_the_constraint_and_the_note_says_so():
    rng = np.random.default_rng(1)
    T = 300.0
    cand = np.sort(rng.uniform(0, T, rng.poisson(4.0 * T)))
    ev = hk.EventData([cand[rng.random(len(cand)) < cand / T]], T)                       # Poisson with a linear trend: non-stationary, no excitation at all
    f = hk.fit_mle(ev, "exp", n_starts=3, max_branching=0.99)
    assert f.branching_ratio == pytest.approx(0.99, abs=1e-6)
    assert any("exceeds" in n for n in f.notes)
    f0 = hk.fit_mle(ev, "exp", n_starts=3, max_branching=None)
    assert f0.branching_ratio > 1.0 and not f0.stability["stable"] and f0.stability["stationary_mean_intensity"] is None


def test_marked_fit_recovers_the_mark_exponent():
    p = hk.HawkesParams.simple([0.5], [[0.35]], 5.0, gamma=[1.0])
    est = []
    for r in range(40):
        ev = hs.simulate_cluster(p, 500.0, seed=4000 + r, mark_sampler=hs.lognormal_marks(0.6))
        f = hk.fit_mle(ev, "exp", marked=True, n_starts=2, max_branching=None)
        est.append(f.params.gamma[0])
    est = np.array(est)
    assert abs(est.mean() - 1.0) < 4 * est.std(ddof=1) / math.sqrt(len(est)) + 0.1


def test_power_law_fit_recovers_the_kernel_mass_even_if_eta_and_c_are_individually_loose():
    p = hk.HawkesParams.simple([0.4], [[0.5]], 1.0, kernel="power", eta=2.5, c=0.5)
    ev = hs.simulate_cluster(p, 400.0, seed=77)
    f = hk.fit_mle(ev, "power", n_starts=2, max_branching=None)
    assert abs(f.params.alpha[0, 0, 0] - 0.5) < 0.2
    g_true = 1 - (0.5 / (2.0 + 0.5)) ** 1.5
    g_fit = 1 - (f.params.c / (2.0 + f.params.c)) ** (f.params.eta - 1.0)
    assert abs(g_fit - g_true) < 0.15                                                       # mass of the kernel within 2 time units


# ============================================================================================================================================== elastic net: the solver against its own KKT conditions
def _kkt_residuals(ev, f, l1, l2, penalise_diagonal=False):
    p = f.params
    n = sum(len(t) for t in ev.times)
    _, g = hk.loglik(ev, p, None, 0.0, grad=True)
    gm = -g["mu"][0] / n
    ga = -g["alpha"][0] / n
    D = p.D
    pen = np.full((D, D), l1)
    if not penalise_diagonal:
        np.fill_diagonal(pen, 0.0)
    pen2 = np.full((D, D), l2)
    if not penalise_diagonal:
        np.fill_diagonal(pen2, 0.0)
    a = p.alpha[0]
    r_alpha = np.where(a > 1e-9, ga + pen + pen2 * a, np.minimum(ga + pen, 0.0))              # stationarity on the support, dual feasibility off it
    r_mu = np.where(p.mu[0] > 1e-9, gm, np.minimum(gm, 0.0))
    return np.abs(r_alpha).max(), np.abs(r_mu).max()


def test_elastic_net_solution_satisfies_the_kkt_conditions_of_its_own_objective():
    p = hk.HawkesParams.simple([0.4, 0.4, 0.4], [[0.3, 0.0, 0.0], [0.0, 0.3, 0.2], [0.0, 0.0, 0.3]], 5.0)
    ev = hs.simulate_cluster(p, 300.0, seed=8)
    for l1, l2 in ((0.0, 0.0), (0.02, 0.0), (0.05, 0.05)):
        f = hk.fit_penalised(ev, l1, l2, beta=5.0, max_branching=0.95, maxiter=3000, tol=1e-12)
        assert f.stability["branching_ratio"] <= 0.95 + 1e-9
        ra, rm = _kkt_residuals(ev, f, l1, l2)
        assert ra < 5e-3 and rm < 5e-3, (l1, l2, ra, rm)


def test_elastic_net_with_zero_penalty_reproduces_the_mle_loglikelihood_at_the_same_decay_rate():
    p = hk.HawkesParams.simple([0.4, 0.5], [[0.3, 0.1], [0.05, 0.3]], 5.0)
    ev = hs.simulate_cluster(p, 300.0, seed=9)
    pen = hk.fit_penalised(ev, 0.0, 0.0, beta=5.0, maxiter=4000, tol=1e-13)
    init = hk.HawkesParams.simple([0.4, 0.5], [[0.3, 0.1], [0.05, 0.3]], 5.0)
    mle = hk.fit_mle(ev, "exp", kernel_tie="fixed", init=init, n_starts=1, max_branching=None)
    assert pen.loglik == pytest.approx(mle.loglik, abs=5e-3)
    assert pen.loglik <= mle.loglik + 1e-6                                                  # the penalised solver cannot beat the MLE it approximates


def test_support_recovery_improves_and_the_support_shrinks_monotonically_with_the_l1_penalty():
    p = hk.HawkesParams.simple([0.4] * 3, [[0.3, 0.0, 0.0], [0.0, 0.3, 0.25], [0.0, 0.0, 0.3]], 5.0)
    ev = hs.simulate_cluster(p, 400.0, seed=10)
    nz = []
    for l1 in (0.0, 0.02, 0.05, 0.1, 0.3):
        f = hk.fit_penalised(ev, l1, beta=5.0, maxiter=1500)
        off = f.params.alpha[0] * (1 - np.eye(3))
        nz.append(int((off > 1e-6).sum()))
    assert all(a >= b for a, b in zip(nz, nz[1:])), nz
    assert nz[-1] == 0 and nz[0] >= 3


def test_penalty_path_uses_only_the_training_segment_for_the_fit():
    p = hk.HawkesParams.simple([0.4, 0.4], [[0.3, 0.0], [0.2, 0.3]], 5.0)
    ev = hs.simulate_cluster(p, 300.0, seed=11)
    rows = hk.penalty_path(ev, [0.0, 0.05], split=0.7)
    # rewrite the validation segment: the fitted alpha must not change
    rng = np.random.default_rng(5)
    ev2 = hk.EventData([np.r_[t[t <= 210.0], np.sort(rng.uniform(210.0, 300.0, 120))] for t in ev.times], 300.0)
    rows2 = hk.penalty_path(ev2, [0.0, 0.05], split=0.7)
    assert np.allclose(np.array(rows[0]["alpha"]), np.array(rows2[0]["alpha"]), atol=1e-9)
    assert rows[0]["validation_loglik_per_event"] != rows2[0]["validation_loglik_per_event"]


# ============================================================================================================================================== goodness of fit: size and power
def test_time_rescaling_has_nominal_size_with_true_parameters_and_is_conservative_with_fitted_ones():
    p = hk.HawkesParams.simple([0.6, 0.5], [[0.3, 0.2], [0.15, 0.3]], 5.0)
    ks_t = lb_t = ks_f = lb_f = n = 0
    for r in range(100):
        ev = hs.simulate_cluster(p, 150.0, seed=5000 + r)
        t = hd.time_rescaling(ev, p)
        f = hk.fit_mle(ev, "exp", n_starts=2, max_branching=None)
        fi = hd.time_rescaling(ev, f.params)
        for c in t["components"]:
            ks_t += c["ks_p_value"] < 0.05
            lb_t += c["ljung_box"]["p_value"] < 0.05
        for c in fi["components"]:
            ks_f += c["ks_p_value"] < 0.05
            lb_f += c["ljung_box"]["p_value"] < 0.05
        n += 2
    assert _wilson_ok(ks_t, n, 0.05), ("KS true params", ks_t, n)
    assert _wilson_ok(lb_t, n, 0.05), ("LB true params", lb_t, n)
    assert ks_f / n <= 0.05 and lb_f / n <= 0.07, (ks_f, lb_f, n)                          # fitted parameters: the KS test is conservative (the docs say so)


def test_time_rescaling_has_power_against_a_poisson_fit_of_clustered_events():
    p = hk.HawkesParams.simple([0.5], [[0.5]], 4.0)
    rej_ks = rej_lb = 0
    for r in range(40):
        ev = hs.simulate_cluster(p, 200.0, seed=6000 + r)
        pois = hk.HawkesParams.simple([ev.n / 200.0], [[0.0]], 1.0)
        tr = hd.time_rescaling(ev, pois)
        rej_ks += tr["reject_ks"]
        rej_lb += tr["reject_independence"]
    assert rej_ks >= 36, rej_ks                                                              # KS is the powerful test here; Ljung-Box power is low (measured 7/40 at T = 200) and is not asserted


def test_time_rescaling_has_LOW_power_against_an_omitted_common_factor_characterisation():
    """Characterisation, not a claim of the docs: a plain Hawkes fit to common-factor Cox events passes the time-rescaling KS / Ljung-Box tests in most replications (measured 2/25 rejections at T = 300),
    so goodness of fit cannot be used to detect the spurious cross-excitation that the investigation exposes."""
    T = 300.0
    rej = 0
    for r in range(25):
        ev, cov, info = hs.simulate_cox_loggaussian(T, [1.0, 0.9], [1.0, 0.8], sd=0.8, theta=0.7, seed=7000 + r)
        f = hk.fit_mle(ev, "exp", n_starts=2, max_branching=None)
        tr = hd.time_rescaling(ev, f.params)
        rej += bool(tr["reject_ks"] or tr["reject_independence"])
    assert rej <= 10, rej


def test_rescaled_times_with_the_true_model_have_unit_mean_and_variance_pooled():
    p = hk.HawkesParams.simple([0.6, 0.5], [[0.3, 0.2], [0.15, 0.3]], 5.0)
    taus = []
    for r in range(40):
        ev = hs.simulate_cluster(p, 200.0, seed=8000 + r)
        taus += [t for t in hd.rescaled_times(ev, p) if len(t)]
    allt = np.concatenate(taus)
    se = allt.std() / math.sqrt(len(allt))
    assert abs(allt.mean() - 1.0) < 4 * se and abs(allt.var() - 1.0) < 0.1
    assert stats.kstest(allt, "expon").pvalue > 0.001
