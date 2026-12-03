"""Independent verification of the Hawkes simulators (Ogata thinning, branching/cluster construction, Cox benchmarks, order-book stream).

Everything is checked against closed forms written here (exact finite-T expectation of the univariate exponential Hawkes process, stationary mean ``(I - Phi)^-1 mu``, count variance
``lambda / (1 - n)^2``, time-rescaling to Exp(1) with the verifier's own compensator) with z-scores / Wilson intervals, never with a seed-tuned tolerance."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from src.microstructure import hawkes as hk
from src.microstructure import hawkes_sim as hs
from src.validation.sequential_sim import wilson
from tests.test_verify_hawkes_likelihood import Ref

SIMS = [("thinning", hs.simulate_hawkes), ("cluster", hs.simulate_cluster)]


def _uniform_ks_p(ps):
    return stats.kstest(ps, "uniform").pvalue


def _own_exp_compensator_taus(ev: hk.EventData, mu, alpha, beta):
    """Rescaled inter-event times for component i using the verifier's closed-form compensator of the (single-state, unmarked) exponential model."""
    D = ev.D
    out = []
    for i in range(D):
        t = ev.times[i]
        lam = []
        for q in t:
            tot = mu[i] * q
            for j in range(D):
                s = ev.times[j][ev.times[j] <= q]
                tot += alpha[i][j] * float((1.0 - np.exp(-beta[i][j] * (q - s))).sum())
            lam.append(tot)
        out.append(np.diff(np.r_[0.0, lam]))
    return out


# ============================================================================================================================================== seeds
@pytest.mark.parametrize("name,sim", SIMS)
def test_same_seed_gives_identical_events_and_a_different_seed_gives_different_events(name, sim):
    p = hk.HawkesParams.simple([0.6, 0.4], [[0.3, 0.1], [0.2, 0.3]], 4.0)
    a, b, c = sim(p, 60.0, seed=5), sim(p, 60.0, seed=5), sim(p, 60.0, seed=6)
    assert all(np.array_equal(x, y) for x, y in zip(a.times, b.times))
    assert not all(len(x) == len(y) and np.array_equal(x, y) for x, y in zip(a.times, c.times))
    assert a.source == "simulated"


def test_events_are_sorted_inside_the_window_and_marks_align():
    p = hk.HawkesParams.simple([0.6, 0.4], [[0.3, 0.1], [0.2, 0.3]], 4.0, gamma=[0.5, 0.5])
    for _, sim in SIMS:
        ev = sim(p, 80.0, seed=1, mark_sampler=hs.lognormal_marks(0.4))
        for t, m in zip(ev.times, ev.marks):
            assert np.all(np.diff(t) >= 0) and (len(t) == 0 or (t.min() >= 0 and t.max() <= 80.0)) and len(t) == len(m) and np.all(m > 0)


# ============================================================================================================================================== mean intensity, count variance
@pytest.mark.parametrize("name,sim", SIMS)
def test_univariate_exponential_expected_count_matches_the_exact_finite_horizon_formula(name, sim):
    mu, a, b, T, R = 1.0, 0.6, 5.0, 30.0, 700
    p = hk.HawkesParams.simple([mu], [[a]], b)
    lam_inf = mu / (1 - a)
    exact = lam_inf * T + (mu - lam_inf) * (1 - math.exp(-b * (1 - a) * T)) / (b * (1 - a))            # integral of E lambda(t) from an empty start
    n = np.array([sim(p, T, seed=1000 + r).n for r in range(R)])
    se = n.std(ddof=1) / math.sqrt(R)
    assert abs(n.mean() - exact) < 4 * se, (n.mean(), exact, se)


@pytest.mark.parametrize("name,sim", SIMS)
def test_count_variance_matches_lambda_over_one_minus_n_squared(name, sim):
    mu, a, b, T, R = 1.0, 0.5, 4.0, 150.0, 1200
    p = hk.HawkesParams.simple([mu], [[a]], b)
    lam = mu / (1 - a)
    n = np.array([sim(p, T, seed=5000 + r).n for r in range(R)], float)
    var_theory = T * lam / (1 - a) ** 2
    s2 = n.var(ddof=1)
    # sampling variance of the sample variance: (m4 - s^4)/R
    m4 = float(((n - n.mean()) ** 4).mean())
    se = math.sqrt(max(m4 - s2 ** 2, 1e-12) / R)
    assert abs(s2 - var_theory) < 4 * se + 0.01 * var_theory, (s2, var_theory, se)           # the 1% term covers the O(1/T) finite-horizon correction


@pytest.mark.parametrize("name,sim", SIMS)
def test_multivariate_stationary_mean_intensity_and_count_covariance(name, sim):
    mu = np.array([0.5, 0.8])
    al = np.array([[0.3, 0.2], [0.1, 0.35]])
    p = hk.HawkesParams.simple(mu, al, [[3.0, 5.0], [2.0, 4.0]])
    Phi = al
    lam = np.linalg.solve(np.eye(2) - Phi, mu)
    assert hs.theory_mean_intensity(p) == pytest.approx(lam, rel=1e-12)
    A = np.linalg.inv(np.eye(2) - Phi)
    Cth = A @ np.diag(lam) @ A.T
    assert hs.theory_count_covariance_rate(p) == pytest.approx(Cth, rel=1e-10)
    T, R = 120.0, 700
    cnt = np.array([sim(p, T, seed=9000 + r).counts for r in range(R)], float)
    se = cnt.std(axis=0, ddof=1) / math.sqrt(R)
    assert np.all(np.abs(cnt.mean(axis=0) - lam * T) < 4 * se + 0.01 * lam * T)
    emp = np.cov(cnt.T)
    # asymptotic covariance of counts is T * C (the O(1) boundary term is small relative to T = 120)
    assert np.allclose(emp, T * Cth, rtol=0.2)
    assert emp[0, 1] > 0 and Cth[0, 1] > 0


def test_thinning_and_cluster_agree_in_distribution_not_only_in_mean():
    p = hk.HawkesParams.simple([0.7], [[0.55]], 3.0)
    R = 500
    a = np.array([hs.simulate_hawkes(p, 40.0, seed=r).n for r in range(R)])
    b = np.array([hs.simulate_cluster(p, 40.0, seed=10_000 + r).n for r in range(R)])
    assert stats.ks_2samp(a, b).pvalue > 0.01
    assert stats.levene(a, b).pvalue > 0.01


def test_stationarity_second_half_rate_equals_stationary_rate_after_burn_in():
    p = hk.HawkesParams.simple([1.0], [[0.6]], 6.0)
    T, R = 100.0, 300
    first = np.array([((e := hs.simulate_hawkes(p, T, seed=r)).times[0] < 10).sum() for r in range(R)]) / 10.0
    late = np.array([((e := hs.simulate_hawkes(p, T, seed=r)).times[0] >= 50).sum() for r in range(R)]) / 50.0
    lam = 1.0 / 0.4
    se = late.std(ddof=1) / math.sqrt(R)
    assert abs(late.mean() - lam) < 4 * se
    assert first.mean() < late.mean()                                                         # the empty start is visible: the process warms up from mu to mu / (1 - n)


# ============================================================================================================================================== time-rescaling with the verifier's own compensator
@pytest.mark.parametrize("name,sim", SIMS)
def test_simulated_exponential_events_rescale_to_unit_exponentials(name, sim):
    mu, al, be = [0.6, 0.5], [[0.3, 0.2], [0.15, 0.3]], [[4.0, 2.0], [6.0, 3.0]]
    p = hk.HawkesParams.simple(mu, al, be)
    pv = []
    pooled = []
    for r in range(60):
        ev = sim(p, 80.0, seed=300 + r)
        for tau in _own_exp_compensator_taus(ev, mu, al, be):
            pv.append(stats.kstest(tau, "expon").pvalue)
            pooled.append(tau)
    pv = np.array(pv)
    rate = (pv < 0.05).mean()
    lo, hi = wilson(int((pv < 0.05).sum()), len(pv))[1:]
    assert lo <= 0.05 <= hi, (rate, lo, hi)                                                   # nominal size
    allt = np.concatenate(pooled)
    assert abs(allt.mean() - 1.0) < 4 * allt.std() / math.sqrt(len(allt))


@pytest.mark.parametrize("name,sim", SIMS)
@pytest.mark.parametrize("H", [math.inf, 6.0])
def test_power_law_events_rescale_to_unit_exponentials_with_an_independent_compensator(name, sim, H):
    p = hk.HawkesParams.simple([0.5], [[0.45]], 1.0, kernel="power", eta=2.4, c=0.6, H=H)
    pv = []
    for r in range(40):
        ev = sim(p, 40.0, seed=700 + r)
        ref = Ref(ev.times, 40.0, p.mu, p.alpha, "power", (p.eta, p.c), None, None, None, None, None, None, None, H)
        t = ev.times[0]
        if len(t) < 8:
            continue
        pts = np.r_[0.0, t]
        cum = np.cumsum([ref_comp_interval(ref, a, b) for a, b in zip(pts[:-1], pts[1:])])
        pv.append(stats.kstest(np.diff(np.r_[0.0, cum]), "expon").pvalue)
    pv = np.array(pv)
    assert len(pv) >= 30
    k = int((pv < 0.05).sum())
    lo, hi = wilson(k, len(pv))[1:]
    assert lo <= 0.05 <= hi or k <= 4, (k, len(pv))


def ref_comp_interval(ref: Ref, a: float, b: float) -> float:
    """Integral of lambda_0 over (a, b) for a single-component reference (events are breakpoints; the truncated kernel adds s + H)."""
    from scipy import integrate

    pts = [a, b]
    extra = [s + ref.H for s in ref.times[0]] if math.isfinite(ref.H) else []
    pts = sorted({x for x in pts + extra if a <= x <= b})
    tot = 0.0
    for lo, hi in zip(pts[:-1], pts[1:]):
        if hi - lo > 1e-13:
            tot += integrate.quad(lambda t: ref.lam(0, t), lo, hi, epsabs=1e-12, epsrel=1e-11, limit=100)[0]
    return tot


@pytest.mark.parametrize("name,sim", SIMS)
def test_power_law_mean_count_matches_mu_over_one_minus_n_including_truncation(name, sim):
    for H in (math.inf, 8.0):
        a, mu, T, R = 0.5, 0.6, 150.0, 250
        p = hk.HawkesParams.simple([mu], [[a]], 1.0, kernel="power", eta=2.6, c=0.5, H=H)
        n_eff = a * hk.kernel_integral(p)
        n = np.array([sim(p, T, seed=40_000 + r).n for r in range(R)], float)
        lam = mu / (1 - n_eff)
        # warm-up deficit of the empty start is O(1/(1 - n) times the memory): allow it explicitly
        deficit = lam * 2.0
        se = n.std(ddof=1) / math.sqrt(R)
        assert abs(n.mean() - lam * T) < 4 * se + deficit, (H, n.mean(), lam * T)


# ============================================================================================================================================== marks
@pytest.mark.parametrize("name,sim", SIMS)
def test_marked_branching_ratio_is_alpha_times_the_mean_mark_weight(name, sim):
    gamma, sig, a, mu, T, R = 1.5, 0.5, 0.5, 0.6, 120.0, 300
    p = hk.HawkesParams.simple([mu], [[a]], 5.0, gamma=[gamma])
    ew = math.exp(gamma * (gamma - 1) * sig ** 2 / 2)                                          # E[(m/1)^gamma] for m ~ LogNormal(-sig^2/2, sig)
    lam = mu / (1 - a * ew)
    n = np.array([sim(p, T, seed=60_000 + r, mark_sampler=hs.lognormal_marks(sig)).n for r in range(R)], float)
    se = n.std(ddof=1) / math.sqrt(R)
    assert abs(n.mean() - lam * T) < 4 * se + 2 * lam
    assert abs(n.mean() - mu / (1 - a) * T) > 3 * se                                          # the unmarked formula would be wrong: the marks matter


def test_theory_helpers_use_the_sample_mean_mark_weight_only_when_given_data():
    p = hk.HawkesParams.simple([0.6], [[0.5]], 5.0, gamma=[1.5])
    ev = hk.EventData([np.array([1.0, 2.0, 3.0])], 10.0, [np.array([0.5, 1.0, 1.4])])
    w = (np.array([0.5, 1.0, 1.4]) / 1.0) ** 1.5
    assert hs.theory_mean_intensity(p, ev)[0] == pytest.approx(0.6 / (1 - 0.5 * w.mean()), rel=1e-12)
    assert hs.theory_mean_intensity(p, None)[0] == pytest.approx(0.6 / (1 - 0.5), rel=1e-12)            # without data the marks are ignored (documented)


# ============================================================================================================================================== states, factors, supercritical
def test_state_dependent_thinning_and_cluster_agree_and_both_match_the_independent_likelihood_compensator():
    T = 60.0
    cov = hk.Covariates(np.array([0.0, 15.0, 30.0, 45.0, T]), np.array([0, 1, 0, 1]), np.zeros((4, 0)))
    p = hk.HawkesParams(np.array([[0.4], [1.0]]), np.array([[[0.2]], [[0.6]]]), 4.0)
    R = 300
    a = np.array([hs.simulate_hawkes(p, T, seed=r, cov=cov).n for r in range(R)], float)
    b = np.array([hs.simulate_cluster(p, T, seed=20_000 + r, cov=cov).n for r in range(R)], float)
    se = math.sqrt(a.var(ddof=1) / R + b.var(ddof=1) / R)
    assert abs(a.mean() - b.mean()) < 4 * se
    pv = []
    for r in range(25):
        for sim in (hs.simulate_hawkes, hs.simulate_cluster):
            ev = sim(p, T, seed=800 + r, cov=cov)
            ref = Ref(ev.times, T, p.mu, p.alpha, "exp", p.beta.tolist(), cov.edges, cov.state, None, None, None, None, None)
            t = ev.times[0]
            if len(t) < 8:
                continue
            pts = np.r_[0.0, t]
            taus = [ref_comp_interval(ref, a_, b_) for a_, b_ in zip(pts[:-1], pts[1:])]
            pv.append(stats.kstest(taus, "expon").pvalue)
    pv = np.array(pv)
    k = int((pv < 0.05).sum())
    assert wilson(k, len(pv))[1] <= 0.05 <= wilson(k, len(pv))[2] or k <= 3


def test_factor_driven_hawkes_rescales_correctly_under_both_simulators():
    T = 60.0
    rng = np.random.default_rng(3)
    edges = np.linspace(0, T, 31)
    cov = hk.Covariates(edges, np.zeros(30, int), rng.normal(size=(30, 1)) * 0.5)
    p = hk.HawkesParams.simple([0.6], [[0.3]], 4.0, kappa=[[0.8]])
    pv = []
    for sim in (hs.simulate_hawkes, hs.simulate_cluster):
        for r in range(12):
            ev = sim(p, T, seed=900 + r, cov=cov)
            t = ev.times[0]
            ref = Ref(ev.times, T, p.mu, p.alpha, "exp", p.beta.tolist(), cov.edges, cov.state, cov.factors, p.kappa, None, None, None)
            pts = np.r_[0.0, t]
            taus = [ref_comp_interval(ref, a_, b_) for a_, b_ in zip(pts[:-1], pts[1:])]
            pv.append(stats.kstest(taus, "expon").pvalue)
    pv = np.array(pv)
    k = int((pv < 0.05).sum())
    assert wilson(k, len(pv))[1] <= 0.05 <= wilson(k, len(pv))[2] or k <= 3


def test_supercritical_cluster_construction_refuses_and_thinning_stops_at_the_event_budget():
    p = hk.HawkesParams.simple([0.5], [[1.2]], 3.0)
    with pytest.raises(hs.SimulationError):
        hs.simulate_cluster(p, 50.0, seed=1)
    with pytest.raises(hs.SimulationError):
        hs.simulate_hawkes(p, 400.0, seed=1, max_events=3000)


def test_near_critical_cluster_mean_count_still_matches_theory():
    a, mu, T, R = 0.9, 0.5, 400.0, 200
    p = hk.HawkesParams.simple([mu], [[a]], 8.0)
    n = np.array([hs.simulate_cluster(p, T, seed=70_000 + r).n for r in range(R)], float)
    se = n.std(ddof=1) / math.sqrt(R)
    lam = mu / (1 - a)
    exact = lam * T + (mu - lam) * (1 - math.exp(-8.0 * (1 - a) * T)) / (8.0 * (1 - a))
    assert abs(n.mean() - exact) < 4 * se


# ============================================================================================================================================== Cox benchmarks and the order-book stream
def test_loggaussian_cox_has_the_stated_mean_rate_and_overdispersion_that_a_hawkes_mean_does_not_explain():
    T, R = 200.0, 120
    mu = np.array([1.0, 0.8])
    cnt, vals = [], []
    for r in range(R):
        ev, cov, info = hs.simulate_cox_loggaussian(T, mu, [1.0, 0.7], sd=0.7, theta=0.7, seed=r)
        cnt.append(ev.counts)
        vals.append(cov.factors[:, 0])
    cnt = np.array(cnt, float)
    se = cnt.std(axis=0, ddof=1) / math.sqrt(R)
    assert np.all(np.abs(cnt.mean(axis=0) - mu * T) < 4 * se)
    # Var N = E N + Var(Lambda), Var(Lambda) = mu^2 kappa-dependent: int int Cov(e^{k x_s - k^2 s2/2}, e^{k x_t - k^2 s2/2}) = mu^2 T 2 int_0^inf (exp(k^2 s2 exp(-theta u)) - 1) du
    from scipy import integrate
    sd, th = 0.7, 0.7
    var_th = []
    for m_, k_ in zip(mu, (1.0, 0.7)):
        w = 2 * integrate.quad(lambda u: math.exp(k_ ** 2 * sd ** 2 * math.exp(-th * u)) - 1.0, 0, 80)[0]
        var_th.append(m_ * T + m_ ** 2 * T * w)
    assert np.all(cnt.var(axis=0, ddof=1) > 1.5 * cnt.mean(axis=0))                          # over-dispersed relative to Poisson
    assert np.allclose(cnt.var(axis=0, ddof=1), var_th, rtol=0.3)                              # and with the right amount (sampling error of a variance with R=120 is ~13%)
    allx = np.concatenate(vals)
    assert abs(allx.std() - 0.7) < 0.05 and abs(allx.mean()) < 0.05                           # OU stationary distribution N(0, sd^2)


def test_loggaussian_cox_factor_autocorrelation_matches_the_ou_exp_minus_theta_lag():
    ev, cov, info = hs.simulate_cox_loggaussian(4000.0, [1.0], [1.0], sd=0.7, theta=1.0, dt=0.25, seed=2)
    x = cov.factors[:, 0]
    r1 = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    assert r1 == pytest.approx(math.exp(-0.25), abs=0.03)
    r4 = float(np.corrcoef(x[:-4], x[4:])[0, 1])
    assert r4 == pytest.approx(math.exp(-1.0), abs=0.05)


def test_shotnoise_cox_has_the_stated_average_rate():
    T, R = 150.0, 100
    cnt = np.array([hs.simulate_cox_shotnoise(T, [1.2], [0.8], seed=r)[0].counts[0] for r in range(R)], float)
    se = cnt.std(ddof=1) / math.sqrt(R)
    assert abs(cnt.mean() - 1.2 * T) < 4 * se


def test_book_stream_covariates_are_left_continuous_and_queue_never_below_one():
    ev, cov, info = hs.simulate_book_events(60.0, seed=4)
    t, ty, _ = ev.stream()
    q = np.exp(cov.factors)
    assert np.all(q >= 1.0 - 1e-9)
    # reconstruct the queue by replaying the stream; each event must see the queue in force before it
    qb, qa = 6.0, 6.0
    for tk, k in zip(t, ty):
        piece = cov.at(np.array([tk]))[0]
        seen = np.exp(cov.factors[piece])
        assert seen[0] == pytest.approx(qb) and seen[1] == pytest.approx(qa)
        if k == 0:
            qb += 1
        elif k == 1:
            qa += 1
        elif k in (2, 4):
            qb = max(qb - 1, 1)
        else:
            qa = max(qa - 1, 1)


def test_book_cancellation_rate_is_proportional_to_the_queue_in_the_generated_stream():
    ev, cov, info = hs.simulate_book_events(400.0, seed=1, alpha=np.zeros((6, 6)))               # no excitation: cancellations are a queue-dependent Poisson process
    p = hk.HawkesParams(np.array([[0.8, 0.8, 0.25, 0.25, 0.06, 0.06]]), np.zeros((1, 6, 6)), 1.0, kappa=np.zeros((6, 2)))
    # exposure of the bid queue: int q_bid(t) dt over the sample; events 4 are cancel_bid
    d = np.diff(cov.edges)
    exposure_bid = float((np.exp(cov.factors[:, 0]) * d).sum())
    n_c = len(ev.times[4])
    rate = n_c / exposure_bid
    se = rate / math.sqrt(max(n_c, 1))
    assert abs(rate - 0.06) < 4 * se
