"""Independent adversarial verification of the sequential evidence engine (MASTER_SPEC section 6): library level.

Written by the verifier, not the implementer, and deliberately NOT a re-read of ``test_sequential_evidence.py``: every function is re-implemented here from the published definitions as a slow loop and
compared with the vectorised code; guarantees are probed under nulls the author did not use (mass at the bounds, mean exactly on the boundary of a composite null, predictable variance and skew, a
trap that starts with low variance, many looks, extreme scales); confidence sequences are checked at several alphas and at the first observations; online-FDR procedures are run against adversarial
orderings of signal; every function that claims predictability is checked by rewriting the future; numerical edge cases and error messages are exercised.

Genuine defects found are pinned as ``xfail(strict=True)`` tests with the reason: the suite stays green, and the day the defect is fixed the strict xfail turns the run red so that the marker is removed.
Measured rates are recorded in the comments (seeded; Wilson 95% intervals). Statistical decisions use the Wilson lower bound against the guarantee, as in the author's ``_ok``: a failure means the
guarantee was contradicted, not that Monte Carlo noise was unlucky.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from src.validation import sequential as sq
from src.validation import sequential_sim as sim


def _ok(k, n, bound):
    """True unless the Wilson 95% interval lies entirely above the guaranteed bound."""
    return sim.wilson(int(k), int(n))[1] <= bound


# ===================================================================================================================================================================== independent re-implementations
def brute_agrapa_log_e(x, null_mean, lo, hi, cap=0.75, side="greater"):
    """The aGRAPA betting capital as a plain loop (Waudby-Smith and Ramdas 2024, predictable plug-in: mu_hat, sigma2_hat shrunk to 1/2 and 1/4)."""
    xs = [(v - lo) / (hi - lo) for v in x]
    m = (null_mean - lo) / (hi - lo)
    if side == "less":
        xs, m = [1.0 - v for v in xs], 1.0 - m
    log_k, out = 0.0, []
    for t in range(len(xs)):                                   # bet for observation t uses xs[0..t-1] only
        if t == 0:
            mu, var = 0.5, 0.25
        else:
            run_mu = [(0.5 + sum(xs[: j + 1])) / (j + 2.0) for j in range(t)]          # running mean INCLUDING observation j (WSR PrPl form)
            mu = run_mu[-1]
            var = (0.25 + sum((xs[j] - run_mu[j]) ** 2 for j in range(t))) / (t + 1.0)
        lam = min(max((mu - m) / (var + (mu - m) ** 2), 0.0), cap / m)
        log_k += math.log(1.0 + lam * (xs[t] - m))
        out.append(log_k)
    return np.array(out)


def brute_mixture_log_e(x, null_mean, lo, hi, n_lambda=41, cap=0.75):
    xs = [(v - lo) / (hi - lo) for v in x]
    m = (null_mean - lo) / (hi - lo)
    lams = [cap / m * i / (n_lambda - 1) for i in range(n_lambda)]
    out = []
    for t in range(1, len(xs) + 1):
        caps = [math.prod(1.0 + l * (v - m) for v in xs[:t]) for l in lams]
        out.append(math.log(sum(caps) / n_lambda))
    return np.array(out)


def brute_cs(x, lo, hi, alpha, grid, cap=0.75):
    """Hedged-capital confidence sequence by explicit loops over (time, candidate mean); intersection over time of the accepted sets; hull of the accepted grid points."""
    xs = [(v - lo) / (hi - lo) for v in x]
    ms = [(i + 1) / (grid + 1.0) for i in range(grid)]
    rejected = [False] * grid
    lows, highs = [], []
    capital = {}
    for gi, m in enumerate(ms):
        capital[gi] = [0.0, 0.0]                             # log K+, log K-
    for t in range(len(xs)):
        for gi, m in enumerate(ms):
            if t == 0:
                mu, var = 0.5, 0.25
            else:
                run_mu = [(0.5 + sum(xs[: j + 1])) / (j + 2.0) for j in range(t)]
                mu = run_mu[-1]
                var = (0.25 + sum((xs[j] - run_mu[j]) ** 2 for j in range(t))) / (t + 1.0)
            den = var + (mu - m) ** 2
            lam_up = min(max((mu - m) / den, 0.0), cap / m)
            lam_dn = min(max((m - mu) / den, 0.0), cap / (1.0 - m))
            capital[gi][0] += math.log(1.0 + lam_up * (xs[t] - m))
            capital[gi][1] += math.log(1.0 - lam_dn * (xs[t] - m))
            hedged = np.logaddexp(capital[gi][0], capital[gi][1]) - math.log(2.0)
            if hedged >= math.log(1.0 / alpha):
                rejected[gi] = True
        acc = [gi for gi in range(grid) if not rejected[gi]]
        lows.append(lo + ms[acc[0]] * (hi - lo) if acc else np.nan)
        highs.append(lo + ms[acc[-1]] * (hi - lo) if acc else np.nan)
    return np.array(lows), np.array(highs)


def _prefix_equal(fn, x, k, rewrite, n_out=None):
    """``fn`` maps a series to a dict of arrays/scalars; outputs at indices < k must not change when x[k:] is rewritten (no look-ahead)."""
    y = np.array(x, float).copy()
    y[k:] = rewrite
    a, b = fn(np.asarray(x, float)), fn(y)
    for key in a:
        va, vb = np.asarray(a[key]), np.asarray(b[key])
        if va.ndim == 0 or va.shape[0] < k:
            continue
        assert np.allclose(va[:k], vb[:k], atol=1e-12, equal_nan=True), key


# ===================================================================================================================================================================== (a) brute-force equivalence
@pytest.mark.parametrize("side", ["greater", "less"])
def test_agrapa_matches_an_independent_loop_including_the_first_bet(side):
    rng = np.random.default_rng(10)
    x = rng.uniform(-1, 1, 70) + 0.15
    x = np.clip(x, -1.5, 1.5)
    ep = sq.betting_e_process(x, 0.05, -1.5, 1.5, side=side)
    assert np.allclose(ep.log_e, brute_agrapa_log_e(x, 0.05, -1.5, 1.5, side=side), atol=1e-10)


def test_the_first_bet_is_a_constant_and_does_not_depend_on_the_first_observation():
    for first in (-1.0, 0.0, 1.0):
        ep = sq.betting_e_process(np.r_[first, np.zeros(10)], 0.2, -1.0, 1.0)
        ref = sq.betting_e_process(np.r_[0.77, np.zeros(10)], 0.2, -1.0, 1.0)
        assert ep.bets[0] == ref.bets[0]


def test_mixture_matches_an_independent_loop():
    rng = np.random.default_rng(11)
    x = rng.uniform(-1, 1, 45) + 0.1
    got = sq.mixture_e_process(x, -0.05, -1.5, 1.5, n_lambda=17).log_e
    assert np.allclose(got, brute_mixture_log_e(x, -0.05, -1.5, 1.5, n_lambda=17), atol=1e-10)


def test_betting_confidence_sequence_matches_an_independent_loop():
    rng = np.random.default_rng(12)
    x = np.clip(rng.normal(0.1, 0.5, 30), -1, 1)
    cs = sq.confidence_sequence_betting(x, -1, 1, alpha=0.1, grid=25)
    lo, hi = brute_cs(x, -1, 1, 0.1, 25)
    assert np.allclose(cs.lower, lo, atol=1e-10, equal_nan=True) and np.allclose(cs.upper, hi, atol=1e-10, equal_nan=True)


def test_lord_plus_plus_saffron_and_e_lond_match_the_published_definitions_written_independently():
    rng = np.random.default_rng(13)
    n, alpha = 120, 0.1
    p = np.where(rng.random(n) < 0.3, rng.beta(0.05, 1, n), rng.random(n))
    g = sq.gamma_sequence(1000)
    # LORD++ (Ramdas et al 2017): alpha_t = gamma_t W0 + (alpha - W0) gamma_{t - tau_1} + alpha sum_{j>=2} gamma_{t - tau_j}
    w0, taus, rej, lev = alpha / 2, [], [], []
    for t in range(1, n + 1):
        a = g[t] * w0 + (alpha - w0) * (g[t - taus[0]] if taus else 0.0) + alpha * sum(g[t - s] for s in taus[1:])
        lev.append(a)
        if p[t - 1] <= a:
            taus.append(t)
        rej.append(p[t - 1] <= a)
    got = sq.lord_plus_plus(p, alpha, w0=w0)
    assert np.allclose(got["levels"], lev, atol=1e-14) and np.array_equal(got["rejected"], rej)
    # SAFFRON (Ramdas, Zrnic, Wainwright, Jordan 2018, eq. for alpha_t): alpha_t = min{lam, (1-lam)[W0 g_{t-C0+} + (alpha-W0) g_{t-tau1-C1+} + alpha sum_{j>=2} g_{t-tau_j-Cj+}]}, W0 <= alpha
    lam, W0 = 0.5, 0.04
    taus, lev, rej = [], [], []
    for t in range(1, n + 1):
        cand = lambda lo_i: sum(1 for i in range(lo_i + 1, t) if p[i - 1] <= lam)             # candidates strictly after time lo_i and before t
        terms = W0 * g[t - cand(0)]
        for j, s in enumerate(taus):
            terms += ((alpha - W0) if j == 0 else alpha) * g[t - s - cand(s)]
        a = min(lam, (1 - lam) * terms)
        lev.append(a)
        if p[t - 1] <= a:
            taus.append(t)
        rej.append(p[t - 1] <= a)
    got = sq.saffron(p, alpha, lam=lam, w0=(1 - lam) * W0)          # the code's w0 is (1 - lam) W0 of the paper
    assert np.allclose(got["levels"], lev, atol=1e-14) and np.array_equal(got["rejected"], rej)
    # e-LOND (Xu and Ramdas 2024): reject iff e_t >= 1 / (alpha gamma_t (R_{t-1} + 1))
    e = np.exp(rng.normal(0, 2, n))
    r, rej = 0, []
    for t in range(1, n + 1):
        hit = e[t - 1] >= 1.0 / (alpha * g[t] * (r + 1))
        rej.append(hit)
        r += hit
    assert np.array_equal(sq.e_lond(e, alpha)["rejected"], rej)


def test_e_bh_equals_its_definition_by_enumeration():
    rng = np.random.default_rng(14)
    for _ in range(200):
        m = int(rng.integers(1, 12))
        e = np.exp(rng.normal(1.0, 2.0, m))
        alpha = float(rng.choice([0.01, 0.05, 0.2]))
        srt = np.sort(e)[::-1]
        kstar = max([k for k in range(1, m + 1) if k * srt[k - 1] >= m / alpha] or [0])      # Wang and Ramdas (2022): k e_[k] >= m / alpha
        got = sq.e_bh(e, alpha)
        assert got["n_rejected"] == kstar and int(got["rejected"].sum()) == kstar
        if 0 < kstar < m:                                                  # the rejected set is the set of the k* largest e-values
            assert e[got["rejected"]].min() >= e[~got["rejected"]].max()


# ===================================================================================================================================================================== (b) type I under additional nulls
def _crossed(ep, alpha):
    return ep.crossing(alpha) is not None


def test_type_i_bernoulli_with_mass_at_both_bounds_and_mean_exactly_on_the_null_boundary():
    # x in {0, 1}, E x = 0.3 = null mean (the boundary of the composite null E x <= 0.3); n = 400, alpha = 0.05, 1000 runs. MEASURED: agrapa 3.1% (31/1000) / mixture 3.5% (35/1000).
    rng = np.random.default_rng(20)
    n_sims, alpha = 1000, 0.05
    ka = km = 0
    for _ in range(n_sims):
        x = (rng.random(400) < 0.3).astype(float)
        ka += _crossed(sq.betting_e_process(x, 0.3, 0.0, 1.0, alpha_levels=(alpha,)), alpha)
        km += _crossed(sq.mixture_e_process(x, 0.3, 0.0, 1.0, alpha_levels=(alpha,)), alpha)
    assert _ok(ka, n_sims, alpha) and _ok(km, n_sims, alpha), (ka, km)


def test_type_i_rademacher_on_the_bounds_both_sides_and_a_mean_strictly_inside_the_null():
    rng = np.random.default_rng(21)
    n_sims, alpha = 800, 0.05
    k_g = k_l = k_in = 0
    for _ in range(n_sims):
        x = rng.choice([-1.0, 1.0], 300)
        k_g += _crossed(sq.betting_e_process(x, 0.0, -1, 1, side="greater", alpha_levels=(alpha,)), alpha)
        k_l += _crossed(sq.betting_e_process(x, 0.0, -1, 1, side="less", alpha_levels=(alpha,)), alpha)
        y = rng.choice([-1.0, 1.0], 300, p=[0.6, 0.4])                      # mean -0.2: strictly inside H0 : mean <= 0
        k_in += _crossed(sq.mixture_e_process(y, 0.0, -1, 1, alpha_levels=(alpha,)), alpha)
    assert _ok(k_g, n_sims, alpha) and _ok(k_l, n_sims, alpha) and _ok(k_in, n_sims, alpha), (k_g, k_l, k_in)
    assert k_in <= k_g + 5                                                  # a mean inside the null is never harder to protect than the boundary


def test_type_i_with_a_strongly_predictable_variance_and_skew_but_conditional_mean_exactly_zero():
    # x_t = c_t * s_t with c_t in {0.1, 1.0} chosen from x_{t-1} (volatility feedback) and s_t = +-1 w.p. 1/2: a martingale difference. 800 runs, n = 300.
    rng = np.random.default_rng(22)
    n_sims, alpha = 800, 0.05
    ka = km = kt = 0
    for _ in range(n_sims):
        x = np.zeros(300)
        prev = 0.0
        for t in range(300):
            c = 1.0 if prev > 0 else 0.1                                   # large moves only after an up move
            x[t] = c * rng.choice([-1.0, 1.0])
            prev = x[t]
        ka += _crossed(sq.betting_e_process(x, 0.0, -1, 1, alpha_levels=(alpha,)), alpha)
        km += _crossed(sq.mixture_e_process(x, 0.0, -1, 1, alpha_levels=(alpha,)), alpha)
        # skew trap: low variance for 100 days then a mean-zero two-point law with a long right tail (+0.9 w.p. 0.1, -0.1 w.p. 0.9)
        y = np.r_[rng.choice([-0.01, 0.01], 100), rng.choice([0.9, -0.1], 200, p=[0.1, 0.9])]
        kt += _crossed(sq.betting_e_process(y, 0.0, -1, 1, alpha_levels=(alpha,)), alpha)
    assert _ok(ka, n_sims, alpha) and _ok(km, n_sims, alpha) and _ok(kt, n_sims, alpha), (ka, km, kt)


def test_type_i_with_very_many_looks_and_with_the_worst_possible_stopping_time():
    # n = 3000 looks, anytime-valid p-value 1/max_t E_t is the p-value at the most favourable stopping time: P(p <= alpha) <= alpha.
    rng = np.random.default_rng(23)
    n_sims, alpha = 500, 0.05
    k = 0
    for _ in range(n_sims):
        x = rng.uniform(-1, 1, 3000)
        k += sq.betting_e_process(x, 0.0, -1, 1, alpha_levels=(alpha,)).summary()["anytime_valid_p"] <= alpha
    assert _ok(k, n_sims, alpha), k


def test_type_i_for_series_of_one_to_five_observations_and_extreme_scales():
    rng = np.random.default_rng(24)
    for n in (1, 2, 3, 5):
        k = sum(_crossed(sq.betting_e_process(rng.choice([-1.0, 1.0], n), 0.0, -1, 1, alpha_levels=(0.05,)), 0.05) for _ in range(2000))
        assert _ok(k, 2000, 0.05) and k == 0 or n > 3, (n, k)         # a +-1 series of length <= 3 cannot reach 20 with the capped bets
    # affine invariance: the same data scaled by 1e-8 and by 1e8 give the same log e-process
    x = rng.uniform(-1, 1, 200) + 0.1
    ref = sq.betting_e_process(x, 0.0, -1.5, 1.5).log_e
    for s in (1e-8, 1e8):
        got = sq.betting_e_process(x * s, 0.0, -1.5 * s, 1.5 * s).log_e
        assert np.allclose(got, ref, atol=1e-9), s


def test_e_values_are_valid_for_a_one_sided_composite_null_with_the_stated_mean_below_the_null():
    # Ville for p_to_e / e_to_p: e = kappa p^(kappa-1) has mean <= 1 for a super-uniform p (here p = min(1, 2U): P(p <= t) = t/2), and 1/e is a valid p-value.
    rng = np.random.default_rng(25)
    u = rng.random(400_000)
    for p in (u, np.minimum(1.0, 2 * u)):
        for kappa in (0.1, 0.5, 0.9):
            assert sq.p_to_e(p, kappa).mean() <= 1.0 + 5 * sq.p_to_e(p, kappa).std() / math.sqrt(len(p))
    e = sq.p_to_e(u, 0.3)                                                   # an e-value: its p-value min(1, 1/e) is super-uniform
    pv = sq.e_to_p(e)
    for t in (0.01, 0.05, 0.2, 0.5):
        assert (pv <= t).mean() <= t + 4e-3


# ===================================================================================================================================================================== (c) confidence-sequence coverage
@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2])
def test_betting_confidence_sequence_covers_at_every_time_for_several_alphas(alpha):
    # x ~ Bernoulli(0.5) and uniform on [0, 1] with a true mean off the grid (0.4999.. not a grid point): P(miss at SOME t <= 200) <= alpha. 400 runs each.
    rng = np.random.default_rng(30)
    n_sims = 400
    for gen, mean in ((lambda: (rng.random(200) < 0.5).astype(float), 0.5), (lambda: rng.uniform(0, 1, 200), 0.5), (lambda: rng.beta(2, 5, 200), 2 / 7)):
        miss = 0
        for _ in range(n_sims):
            cs = sq.confidence_sequence_betting(gen(), 0.0, 1.0, alpha=alpha, grid=201)
            miss += not np.all(cs.covers(mean))
        assert _ok(miss, n_sims, alpha), (alpha, mean, miss)


def test_betting_confidence_sequence_covers_at_the_first_few_observations():
    rng = np.random.default_rng(31)
    n_sims, alpha = 1500, 0.05
    miss = np.zeros(5)
    for _ in range(n_sims):
        cs = sq.confidence_sequence_betting((rng.random(5) < 0.5).astype(float), 0.0, 1.0, alpha=alpha, grid=101)
        assert len(cs.lower) == 5
        miss += ~cs.covers(0.5)
    assert all(_ok(m, n_sims, alpha) for m in miss), miss


@pytest.mark.parametrize("alpha", [0.01, 0.05, 0.2])
def test_subgaussian_confidence_sequence_covers_at_every_time_for_several_alphas(alpha):
    rng = np.random.default_rng(32)
    n_sims = 500
    miss_r = miss_u = 0
    for _ in range(n_sims):
        miss_r += not np.all(sq.confidence_sequence_subgaussian(rng.choice([-1.0, 1.0], 300), sigma=1.0, alpha=alpha).covers(0.0))
        u = rng.uniform(-1, 1, 300)                                          # bounded in [-1, 1]: (b - a)/2 = 1 sub-Gaussian
        miss_u += not np.all(sq.confidence_sequence_subgaussian(u, sigma=1.0, alpha=alpha, t_opt=50).covers(0.0))
    assert _ok(miss_r, n_sims, alpha) and _ok(miss_u, n_sims, alpha), (miss_r, miss_u)


def test_subgaussian_boundary_is_the_mixture_boundary_and_is_conservative_by_the_alpha_over_two():
    # Re-derive: M_t = (1+v s2 t)^(-1/2) exp(v S^2 / (2 (1+v s2 t))) >= 1/alpha  <=>  S^2 >= (s2 t + 1/v)(log(1 + v s2 t) + 2 log(1/alpha)). The code uses log(2/alpha): valid (a one-sided-split
    # bound) but wider than needed, because the mixture over lambda in R is already two-sided.
    t, sigma, alpha = np.arange(1, 400, dtype=float), 1.3, 0.05
    cs = sq.confidence_sequence_subgaussian(np.zeros(399), sigma=sigma, alpha=alpha, t_opt=100)
    v = float(cs.notes[0].split("v = ")[1].split(",")[0].replace(" ", ""))
    exact = np.sqrt((sigma**2 * t + 1 / v) * (np.log1p(v * sigma**2 * t) + 2 * np.log(1 / alpha))) / t
    code = cs.upper                                                          # mean is zero, so upper = half width
    assert np.all(code >= exact - 1e-12) and np.all(code / exact < 1.5)
    # and the exact boundary with log(1/alpha) is itself valid by simulation (two-sided single mixture): confirms the code is conservative, not wrong
    rng = np.random.default_rng(33)
    miss = 0
    for _ in range(600):
        s = np.cumsum(rng.choice([-sigma, sigma], 399))
        miss += np.any(np.abs(s) / t >= exact)
    assert _ok(miss, 600, alpha), miss


@pytest.mark.xfail(strict=True, reason="DEFECT: the betting confidence sequence is documented (METHOD_ASSUMPTIONS, docs, notes) to cover the AVERAGE of time-varying conditional means. Waudby-Smith and Ramdas (2024, "
                   "Section 2 and Appendix E.5) prove coverage only for a CONSTANT conditional mean (E[X_t | F_{t-1}] = mu for every t), and intersecting the accepted sets over time is invalid when the mean moves: "
                   "measured miss rate 97% (291/300) for a mean 0.3 then 0.7 (alpha = 0.05).")
def test_betting_cs_covers_the_running_average_of_a_time_varying_conditional_mean():
    rng = np.random.default_rng(34)
    n_sims, alpha, T = 300, 0.05, 300
    miss = 0
    for _ in range(n_sims):
        mu = np.where(np.arange(T) < T // 2, 0.3, 0.7)
        x = (rng.random(T) < mu).astype(float)
        cs = sq.confidence_sequence_betting(x, 0, 1, alpha=alpha, grid=201)
        avg = np.cumsum(mu) / np.arange(1, T + 1)
        miss += not np.all((cs.lower <= avg + 1e-12) & (avg - 1e-12 <= cs.upper))
    assert _ok(miss, n_sims, alpha), miss


@pytest.mark.xfail(strict=True, reason="DEFECT (grid hull): the grid excludes 0 and 1 and the interval is the hull of ACCEPTED GRID POINTS, so a true mean in (0, 1/(grid+1)) or (1 - 1/(grid+1), 1) is never covered "
                   "whatever alpha: all-zero data (mean exactly 0, e.g. a strategy that never trades) gives lower = 1/402 > 0 at every t. Proposed fix: widen the hull by one grid step, or add 0 and 1 to the grid.")
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_betting_cs_covers_a_mean_on_the_boundary_of_the_bounds(value):
    cs = sq.confidence_sequence_betting(np.full(200, value), 0.0, 1.0, grid=401)
    assert np.all(cs.covers(value))


@pytest.mark.xfail(strict=True, reason="DEFECT (grid hull, realistic regime): a true mean inside the first grid cell, here 0.001 with grid 401 (cell 0.0025), is never covered, whatever alpha: 100% miss. "
                   "The second-moment sequence of sequential_sharpe_bounds hits this at daily-return scales (E r^2 / max^2 ~ 1e-3).")
def test_betting_cs_covers_a_mean_closer_to_a_bound_than_the_grid_resolution():
    rng = np.random.default_rng(35)
    miss = sum(not np.all(sq.confidence_sequence_betting((rng.random(300) < 0.001).astype(float), 0.0, 1.0, grid=401).covers(0.001)) for _ in range(200))
    assert _ok(miss, 200, 0.05), miss


# ===================================================================================================================================================================== Sharpe composition
def _sharpe_runs(mu, sd, n_sims=100, T=400, lo=-0.5, hi=0.5, grid=121, seed=40):
    rng = np.random.default_rng(seed)
    sr, rms = mu / sd, mu / math.sqrt(mu**2 + sd**2)
    miss_sr = miss_rms = miss_lo_sr = miss_hi_sr = 0
    for _ in range(n_sims):
        r = np.clip(rng.normal(mu, sd, T), lo, hi)
        out = sq.sequential_sharpe_bounds(r, lo, hi, grid=grid)
        a, b = out["lower"], out["upper"]
        ok = np.isfinite(a) & np.isfinite(b)
        miss_sr += np.any(ok & ((sr < a) | (sr > b)))
        miss_rms += np.any(ok & ((rms < a) | (rms > b)))
        miss_lo_sr += np.any(ok & (sr < a))
        miss_hi_sr += np.any(ok & (sr > b))
    return dict(miss_sr=miss_sr, miss_rms=miss_rms, miss_lower_for_sr=miss_lo_sr, miss_upper_for_sr=miss_hi_sr, n=n_sims)


def test_sharpe_interval_is_a_valid_sequence_for_the_root_second_moment_ratio_not_for_the_sharpe_ratio():
    # mu = 0.06, sd = 0.05: Sharpe 1.2, S_rms = mu / sqrt(mu^2 + sd^2) = 0.768. MEASURED (100 runs, T = 400, alpha = 0.05): S_rms missed in 5, the Sharpe ratio missed in 100; the lower bound is valid for
    # a POSITIVE Sharpe ratio (as documented) and the upper bound is not.
    r = _sharpe_runs(0.06, 0.05)
    assert _ok(r["miss_rms"], r["n"], 0.05), r
    assert r["miss_lower_for_sr"] <= 5 and r["miss_upper_for_sr"] >= 90, r        # one-sided conservatism holds on the lower side only


@pytest.mark.xfail(strict=True, reason="DEFECT (over-statement): sequential_sharpe_bounds and METHOD_ASSUMPTIONS describe the interval as 'conservative for the Sharpe ratio', but it is an interval for "
                   "S_rms = E[r] / sqrt(E[r^2]) = SR / sqrt(1 + SR^2), and |S_rms| < |SR|. For SR = 1.2 the interval (about [0.5, 0.84] at T = 400) misses the Sharpe ratio in 100/100 runs: the UPPER "
                   "bound is not an upper bound of the Sharpe ratio, and for a NEGATIVE Sharpe ratio the LOWER bound fails. Proposed fix: return only the valid one-sided bound for the sign of the estimate, or "
                   "transform with SR = S / sqrt(1 - S^2) after bounding S_rms away from +-1, and relabel.")
def test_sharpe_interval_covers_the_sharpe_ratio_itself():
    r = _sharpe_runs(0.06, 0.05)
    assert _ok(r["miss_sr"], r["n"], 0.05), r


@pytest.mark.xfail(strict=True, reason="DEFECT (negative Sharpe): for SR = -1.2 the LOWER bound of the S_rms interval (about -0.9) is above the Sharpe ratio, so it is not a lower bound; the docstring's "
                   "'conservative' claim covers only positive Sharpe ratios.")
def test_sharpe_lower_bound_is_a_lower_bound_for_a_negative_sharpe_ratio():
    r = _sharpe_runs(-0.06, 0.05, seed=41)
    assert _ok(r["miss_lower_for_sr"], r["n"], 0.05), r


@pytest.mark.xfail(strict=True, reason="DEFECT (grid resolution at realistic scales, API setting grid = 121, bounds +-0.2): daily returns with sd 1% have E r^2 / 0.04 = 0.0025, below the first grid point "
                   "(1/122 = 0.0082). The second-moment sequence then excludes the truth with certainty and the composite interval is not valid. Proposed fix: choose the second-moment upper bound from the "
                   "declared bounds on a log grid, or add 0 to the grid.")
def test_sharpe_bounds_cover_the_root_second_moment_ratio_for_ordinary_daily_returns_at_the_api_grid():
    rng = np.random.default_rng(42)
    mu, sd = 0.0005, 0.01
    rms = mu / math.sqrt(mu**2 + sd**2)
    miss = 0
    for _ in range(60):
        r = np.clip(rng.normal(mu, sd, 500), -0.2, 0.2)
        out = sq.sequential_sharpe_bounds(r, -0.2, 0.2, grid=121)
        ok = np.isfinite(out["lower"]) & np.isfinite(out["upper"])
        sm = out["second_moment"]
        miss += not np.all(sm.covers(mu**2 + sd**2))                        # the underlying sequence for E r^2
    assert _ok(miss, 60, 0.05), (miss, rms)


# ===================================================================================================================================================================== (d) online FDR under adversarial alternatives
def _fdp_stream(rng, n, non_null_mask, effect):
    z = rng.standard_normal(n) + effect * non_null_mask
    return stats.norm.sf(z)


def _mean_fdp(proc, scenario, n_sims, n, alpha, seed, **kw):
    rng = np.random.default_rng(seed)
    fdps, powers = [], []
    for _ in range(n_sims):
        if scenario == "all_null":
            mask = np.zeros(n, bool)
        elif scenario == "early":
            mask = np.arange(n) < n // 5
        elif scenario == "late":
            mask = np.arange(n) >= n - n // 5
        elif scenario == "all_signal":
            mask = np.ones(n, bool)
        else:
            mask = rng.random(n) < 0.5
        p = _fdp_stream(rng, n, mask, 3.5)
        rej = proc(p, alpha, **kw)["rejected"]
        r = rej.sum()
        fdps.append(((rej & ~mask).sum() / max(r, 1)))
        powers.append((rej & mask).sum() / max(mask.sum(), 1) if mask.any() else np.nan)
    fdps = np.array(fdps)
    return fdps.mean(), fdps.std(ddof=1) / math.sqrt(n_sims), float(np.nanmean(powers)) if not np.all(np.isnan(powers)) else float("nan")


@pytest.mark.parametrize("scenario", ["all_null", "early", "late", "all_signal", "half"])
@pytest.mark.parametrize("name", ["lord", "saffron"])
def test_online_fdr_lord_and_saffron_with_independent_p_values_under_adversarial_orderings(name, scenario):
    # n = 300, alpha = 0.1, 400 runs per cell, signal z-shift 3.5. FDR = mean FDP; we require mean - 2.58 se <= alpha (99% one-sided). MEASURED values are in the comment block at the foot of the file.
    proc = sq.lord_plus_plus if name == "lord" else sq.saffron
    fdr, se, power = _mean_fdp(proc, scenario, 400, 300, 0.1, seed=50)
    assert fdr - 2.58 * se <= 0.1, (name, scenario, fdr, se)
    if scenario == "all_signal":
        assert power > 0.5, power


@pytest.mark.parametrize("scenario", ["all_null", "early", "late", "half"])
def test_e_lond_is_valid_under_arbitrary_dependence_with_perfectly_dependent_e_values(scenario):
    # Every hypothesis shares one random threshold: e_t = (1/a) 1{U <= a} for nulls (a valid e-value, mean 1), identical across t: the most dependent stream. Signals have e = 1e6.
    rng = np.random.default_rng(51)
    n, alpha, n_sims = 200, 0.1, 400
    fdps = []
    for _ in range(n_sims):
        mask = {"all_null": np.zeros(n, bool), "early": np.arange(n) < 40, "late": np.arange(n) >= 160, "half": rng.random(n) < 0.5}[scenario]
        u = rng.random()
        a = 0.05
        e = np.where(mask, 1e6, (1.0 / a) * (u <= a))
        rej = sq.e_lond(e, alpha)["rejected"]
        fdps.append((rej & ~mask).sum() / max(rej.sum(), 1))
    fdps = np.array(fdps)
    assert fdps.mean() - 2.58 * fdps.std(ddof=1) / math.sqrt(n_sims) <= alpha, fdps.mean()


def test_e_bh_is_tight_and_valid_under_the_most_dependent_null_e_values():
    # m identical null e-values e = (1/alpha) 1{U <= alpha}: e-BH rejects all or none, FDR = alpha exactly (the bound alpha m0/m is attained). 4000 runs. MEASURED 0.049.
    rng = np.random.default_rng(52)
    m, alpha, n_sims = 50, 0.05, 4000
    k = sum(sq.e_bh(np.full(m, (1 / alpha) * (rng.random() <= alpha)), alpha)["n_rejected"] > 0 for _ in range(n_sims))
    assert _ok(k, n_sims, alpha) and k > 0.5 * alpha * n_sims, k
    # with a non-null block of huge e-values the false-discovery bound is alpha * m0 / m
    m0, m1 = 30, 20
    k = 0
    for _ in range(2000):
        u = rng.random()
        e = np.r_[np.full(m0, (1 / alpha) * (u <= alpha)), np.full(m1, 1e9)]
        r = sq.e_bh(e, alpha)["rejected"]
        k += (r[:m0].sum() / max(r.sum(), 1))
    assert k / 2000 <= alpha * m0 / (m0 + m1) + 3 * 0.02


@pytest.mark.xfail(strict=True, reason="DEFECT (SAFFRON parameterisation): the code uses alpha_t = min(lam, w0 g + ((1-lam) alpha - w0) g + (1-lam) alpha sum g) with w0 <= lam*alpha, i.e. W0_paper = w0/(1-lam). "
                   "The published constraint is W0 <= alpha (Ramdas et al 2018, Sec. 2.3), i.e. w0 <= (1-lam) alpha. For lam > 2/3 the DEFAULT w0 = lam*alpha/2 violates it (the coefficient of the first-rejection "
                   "term goes negative and the total wealth spent on the null stream exceeds alpha). Measured all-null FDR (= P(any rejection)) at alpha = 0.05, n = 300, 300 runs: lam 0.5: 2.7%, 0.8: 5.7%, 0.9: 10.7% "
                   "(Wilson 7.7-14.7%), 0.95: 18.3% (14.4-23.1%). The API accepts lam up to 0.95. Proposed fix: w0 range [0, (1-lam) alpha], default (1-lam) alpha / 2.")
@pytest.mark.parametrize("lam", [0.9, 0.95])
def test_saffron_controls_fdr_under_the_global_null_for_every_lambda_the_api_accepts(lam):
    rng = np.random.default_rng(53)
    n_sims, alpha = 300, 0.05
    k = sum(sq.saffron(rng.random(300), alpha, lam=lam)["n_rejected"] > 0 for _ in range(n_sims))
    assert _ok(k, n_sims, alpha), (lam, k)


def test_saffron_is_valid_under_the_global_null_for_lambda_up_to_one_half_and_with_a_paper_consistent_w0():
    rng = np.random.default_rng(54)
    n_sims, alpha = 300, 0.05
    for lam in (0.25, 0.5):
        k = sum(sq.saffron(rng.random(300), alpha, lam=lam)["n_rejected"] > 0 for _ in range(n_sims))
        assert _ok(k, n_sims, alpha), (lam, k)
    lam = 0.9                                                                # the valid parameterisation of the same procedure: w0 = (1-lam) * alpha/2 (W0 = alpha/2 of the paper)
    k = sum(sq.saffron(rng.random(300), alpha, lam=lam, w0=(1 - lam) * alpha / 2)["n_rejected"] > 0 for _ in range(n_sims))
    assert _ok(k, n_sims, alpha), k


@pytest.mark.xfail(strict=True, reason="DEFECT (not online): gamma_sequence(max(n, 1000)) normalises the spending sequence over the number of hypotheses SUPPLIED, so for n > 1000 the level of hypothesis t "
                   "depends on how many hypotheses come after it: re-running the procedure on a longer stream changes earlier levels (max difference 2e-4 at alpha 0.05), i.e. decisions are not final. Valid for a "
                   "pre-specified horizon; a stream whose length is decided adaptively is not covered. Proposed fix: fix the gamma sequence once (e.g. normalised over 10^5 terms) independent of n.")
def test_online_levels_do_not_depend_on_the_length_of_the_stream():
    p = np.random.default_rng(55).random(1500)
    a = sq.lord_plus_plus(p, 0.05)["levels"][:1000]
    b = sq.lord_plus_plus(p[:1000], 0.05)["levels"]
    assert np.allclose(a, b, atol=1e-15)


# ===================================================================================================================================================================== (e) look-ahead: rewrite the future
def test_no_look_ahead_in_any_function_that_claims_predictability():
    rng = np.random.default_rng(60)
    n, k = 120, 70
    x = np.clip(rng.normal(0.1, 0.5, n), -1, 1)
    fut = rng.uniform(-1, 1, n - k)
    _prefix_equal(lambda v: {"log_e": sq.betting_e_process(v, 0.0, -1, 1).log_e, "bets": sq.betting_e_process(v, 0.0, -1, 1).bets}, x, k, fut)
    _prefix_equal(lambda v: {"log_e": sq.betting_e_process(v, 0.0, -1, 1, side="less").log_e}, x, k, fut)
    _prefix_equal(lambda v: {"log_e": sq.mixture_e_process(v, 0.0, -1, 1).log_e}, x, k, fut)
    _prefix_equal(lambda v: (lambda cs: {"lo": cs.lower, "hi": cs.upper, "est": cs.estimate})(sq.confidence_sequence_betting(v, -1, 1, grid=51)), x, k, fut)
    _prefix_equal(lambda v: (lambda cs: {"lo": cs.lower, "hi": cs.upper})(sq.confidence_sequence_subgaussian(v, 1.0, t_opt=60)), x, k, fut)
    _prefix_equal(lambda v: {"llr": sq.sprt_gaussian(v, 0.0, 0.2, 1.0)["log_likelihood_ratio"]}, x, k, fut)
    _prefix_equal(lambda v: (lambda o: {"lo": o["lower"], "hi": o["upper"], "est": o["estimate"]})(sq.sequential_sharpe_bounds(v, -1, 1, grid=41)), x, k, fut)
    _prefix_equal(lambda v: {"R": sq.e_detector(v, 0.3, -1, 1, delta=0.2, alpha=0.01)["statistic"]}, x, k, fut)
    y = np.clip(rng.normal(0, 0.5, n), -1, 1)
    _prefix_equal(lambda v: (lambda o: {"a": o["log_e_a_better"], "b": o["log_e_b_better"]})(sq.compare_forecasters(v, y, bound=2.0, grid=41)), x, k, fut)


def test_no_look_ahead_in_the_var_es_and_joint_e_processes_and_in_the_online_fdr_levels():
    rng = np.random.default_rng(61)
    n, k = 140, 80
    loss = rng.standard_t(5, n)
    var = np.full(n, 1.5)
    es = np.full(n, 2.2)
    for by in (False, True):
        a = sq.var_e_process(loss, var, 0.975, by_previous_breach=by)
        l2 = loss.copy(); l2[k:] = rng.standard_t(5, n - k) * 3
        b = sq.var_e_process(l2, var, 0.975, by_previous_breach=by)
        assert np.allclose(a.log_e[:k], b.log_e[:k]) and np.allclose(a.bets[:k + 1], b.bets[:k + 1])
    a, b = sq.es_e_process(loss, var, es), sq.es_e_process(l2, var, es)
    assert np.allclose(a.log_e[:k], b.log_e[:k]) and np.allclose(a.bets[:k + 1], b.bets[:k + 1])
    a, b = sq.joint_var_es_e_process(loss, var, es), sq.joint_var_es_e_process(l2, var, es)
    assert np.allclose(a.log_e[:k], b.log_e[:k])
    p = rng.random(n); p2 = p.copy(); p2[k:] = rng.random(n - k) * 1e-3
    for proc in (sq.lord_plus_plus, sq.saffron):
        assert np.allclose(proc(p, 0.1)["levels"][: k + 1], proc(p2, 0.1)["levels"][: k + 1], atol=1e-15)       # the level at k is set before p_k is seen (levels[:k+1] uses p[:k])
    e = np.exp(rng.normal(0, 2, n)); e2 = e.copy(); e2[k:] = 1e9
    assert np.allclose(sq.e_lond(e, 0.1)["levels"][: k + 1], sq.e_lond(e2, 0.1)["levels"][: k + 1])


def test_var_by_previous_breach_bet_at_t_uses_only_the_breach_state_known_before_t():
    # the state used at t is "was t-1 a breach" and the rate estimates come from days < t: flipping the outcome at day t changes the capital at t and later, never the bet at t.
    rng = np.random.default_rng(62)
    loss = rng.standard_t(4, 200)
    var = np.full(200, 1.2)
    base = sq.var_e_process(loss, var, 0.95, by_previous_breach=True)
    for t in (10, 50, 120):
        l2 = loss.copy()
        l2[t] = 100.0 if loss[t] <= 1.2 else -100.0
        alt = sq.var_e_process(l2, var, 0.95, by_previous_breach=True)
        assert alt.bets[t] == base.bets[t] and np.allclose(alt.log_e[:t], base.log_e[:t])


# ===================================================================================================================================================================== (f) numerical edge cases and messages
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_non_finite_observations_are_refused_by_every_bounded_constructor(bad):
    x = np.array([0.1, bad, 0.2, 0.3, 0.1])
    for call in (lambda: sq.betting_e_process(x, 0.0, -1, 1), lambda: sq.mixture_e_process(x, 0.0, -1, 1), lambda: sq.confidence_sequence_betting(x, -1, 1),
                 lambda: sq.confidence_sequence_subgaussian(x, 1.0), lambda: sq.sequential_sharpe_bounds(x, -1, 1), lambda: sq.e_detector(x, 0.0, -1, 1, 0.1)):
        with pytest.raises(ValueError, match="finite"):
            call()


_DEFECT = "DEFECT (input validation): silently accepted. NaN losses/forecasts in var_e_process are treated as 'no breach' (risk understated silently), NaN in es_e_process yields a NaN e-process, SPRT with NaN says 'continue' forever, e-BH accepts NaN/negative e-values, the online procedures accept p-values outside [0, 1]. Proposed fix: raise ValueError as the bounded constructors do. (The API guards user-facing paths.)"
_x = lambda: pytest.mark.xfail(strict=True, reason=_DEFECT)  # noqa: E731


@pytest.mark.parametrize("call", [
    pytest.param(lambda: sq.sprt_gaussian([0.1, np.nan, 0.3, 0.2], 0.0, 0.5, 1.0), marks=_x(), id="sprt_nan"),
    pytest.param(lambda: sq.var_e_process([1.0, np.nan, 1.0, 1.0], [0.5] * 4), marks=_x(), id="var_nan_loss"),
    pytest.param(lambda: sq.var_e_process([1.0, 1.0, 1.0, 1.0], [0.5, np.nan, 0.5, 0.5]), marks=_x(), id="var_nan_forecast"),
    pytest.param(lambda: sq.es_e_process([1.0, np.nan, 1.0, 1.0], [0.5] * 4, [1.0] * 4), marks=_x(), id="es_nan"),
    pytest.param(lambda: sq.e_bh([1.0, np.nan, 100.0], 0.1), marks=_x(), id="e_bh_nan"),
    pytest.param(lambda: sq.e_bh([-1.0, 5.0, 100.0], 0.1), marks=_x(), id="e_bh_negative"),
    pytest.param(lambda: sq.lord_plus_plus([0.1, 1.5, -2.0], 0.1), marks=_x(), id="lord_p_outside_unit_interval"),
    pytest.param(lambda: sq.saffron([0.1, np.nan, 0.01], 0.1), marks=_x(), id="saffron_nan"),
    pytest.param(lambda: sq.e_lond([1.0, -3.0, 5.0], 0.1), marks=_x(), id="e_lond_negative"),
    pytest.param(lambda: sq.compare_forecasters([1.0, np.nan, 1.0], [0.5, 0.5, 0.5], bound=1.0), id="compare_nan"),       # already refused (finite check inside the bounded e-process)
])
def test_library_functions_refuse_missing_or_impossible_inputs(call):
    with pytest.raises(ValueError):
        call()


def test_constant_and_degenerate_series_give_finite_sensible_output():
    for c in (-1.0, 0.0, 0.3, 1.0):
        x = np.full(60, c)
        for ep in (sq.betting_e_process(x, 0.0, -1.5, 1.5), sq.mixture_e_process(x, 0.0, -1.5, 1.5)):
            assert np.all(np.isfinite(ep.log_e)), c
        cs = sq.confidence_sequence_betting(x, -1.5, 1.5, grid=101)
        assert np.all(np.isfinite(cs.estimate)) and len(cs.lower) == 60
    a = sq.betting_e_process(np.zeros(100), 0.0, -1, 1)                       # mean exactly the null: no evidence, capital stays at 1
    assert np.allclose(a.log_e, 0.0)
    a = sq.sequential_sharpe_bounds(np.full(50, 0.01), -0.2, 0.2)             # zero variance
    assert np.all(np.isfinite(a["estimate"]))


def test_series_of_length_one_to_five_do_not_crash_and_never_reject_with_the_default_bets():
    for n in range(1, 6):
        x = np.linspace(-0.5, 0.5, n)
        ep = sq.betting_e_process(x, 0.0, -1, 1)
        assert ep.n == n and np.all(np.isfinite(ep.log_e)) and ep.summary()["n"] == n
        assert sq.mixture_e_process(x, 0.0, -1, 1).n == n
        cs = sq.confidence_sequence_betting(x, -1, 1, grid=21)
        assert len(cs.lower) == n
        sub = sq.confidence_sequence_subgaussian(x, 1.0)
        assert len(sub.lower) == n and np.all(sub.upper > sub.lower)
        sh = sq.sequential_sharpe_bounds(x, -1, 1, grid=21)
        assert len(sh["lower"]) == n
        assert sq.sprt_gaussian(x, 0.0, 0.3, 1.0)["decision"] in {"continue", "accept_h0", "accept_h1"}
        assert sq.e_detector(x, 0.0, -1, 1, 0.2)["statistic"].shape == (n,)


def test_empty_series_are_refused_or_empty_never_crash_with_an_opaque_error():
    with pytest.raises(ValueError, match="no observations|non-empty|same non-zero"):
        sq.confidence_sequence_betting(np.array([]), -1, 1)
    with pytest.raises(ValueError, match="non-empty|finite"):
        sq.confidence_sequence_subgaussian(np.array([]), 1.0)
    with pytest.raises(ValueError, match="non-zero"):
        sq.var_e_process([], [])
    assert sq.betting_e_process(np.array([]), 0.0, -1, 1).summary()["n"] == 0


def test_bounds_equal_to_the_data_range_are_accepted_and_one_epsilon_outside_is_refused_with_the_count():
    x = np.array([-1.0, 1.0, 0.0, 1.0, -1.0, 0.5])
    ep = sq.betting_e_process(x, 0.0, -1.0, 1.0)
    assert np.all(np.isfinite(ep.log_e)) and ep.n_clipped == 0
    with pytest.raises(ValueError, match=r"1 observation\(s\) lie outside \[-1.0, 1.0\]"):
        sq.betting_e_process(np.r_[x, 1.0 + 1e-12], 0.0, -1.0, 1.0)
    clipped = sq.betting_e_process(np.r_[x, 7.0, -9.0], 0.0, -1.0, 1.0, clip=True)
    assert clipped.n_clipped == 2 and any("clipped" in nt for nt in clipped.notes)


def test_informative_error_messages_name_the_parameter_and_the_remedy():
    cases = [(lambda: sq.betting_e_process([0.1] * 5, 5.0, -1, 1), "strictly inside"), (lambda: sq.betting_e_process([0.1] * 5, 0.0, 1, -1), "upper > lower"),
             (lambda: sq.betting_e_process([0.1] * 5, 0.0, -1, 1, side="up"), "side"), (lambda: sq.betting_e_process([0.1] * 5, 0.0, -1, 1, cap=1.5), "cap"),
             (lambda: sq.betting_e_process([0.1] * 5, 0.0, -1, 1, bet="fixed", fixed_lambda=5.0), "fixed_lambda"), (lambda: sq.confidence_sequence_betting([0.1] * 5, -1, 1, alpha=2.0), "alpha"),
             (lambda: sq.confidence_sequence_betting(np.zeros(100000), -1, 1, grid=1000), "grid"), (lambda: sq.sprt_gaussian([0.1] * 5, 0.0, 0.0, 1.0), "mu1"),
             (lambda: sq.sprt_gaussian([0.1] * 5, 0.0, 1.0, 1.0, alpha=0.6, beta=0.6), "alpha"), (lambda: sq.e_detector([0.1] * 5, 0.0, -1, 1, delta=5.0), "delta"),
             (lambda: sq.es_e_process([1.0] * 3, [2.0] * 3, [1.0] * 3), "exceed"), (lambda: sq.lord_plus_plus([0.5] * 5, 0.1, w0=0.5), "w0"), (lambda: sq.saffron([0.5] * 5, 0.1, lam=1.5), "lam")]
    for call, needle in cases:
        with pytest.raises(ValueError, match=needle):
            call()


def test_huge_series_are_fast_and_finite():
    import time

    rng = np.random.default_rng(70)
    x = rng.uniform(-0.99, 0.99, 1_000_000) + 0.001
    t0 = time.time()
    ep = sq.betting_e_process(x, 0.0, -1, 1)
    d = sq.e_detector(x[:200_000], 0.0, -1, 1, delta=0.01, alpha=1e-6)
    assert time.time() - t0 < 15 and np.all(np.isfinite(ep.log_e)) and np.all(np.isfinite(d["statistic"]))
    # an astronomically large e-process does not overflow the summary
    big = sq.betting_e_process(np.full(5000, 1.0), 0.0, -1, 1)
    s = big.summary()
    assert np.isfinite(s["final_log10_e"]) and s["anytime_valid_p"] == 0.0 or s["anytime_valid_p"] < 1e-300


# ===================================================================================================================================================================== SPRT, VaR/ES, detector, optional stopping
def test_sprt_error_rates_respect_wald_alpha_and_beta_including_a_negative_shift():
    rng = np.random.default_rng(80)
    n_sims, alpha, beta = 1500, 0.05, 0.1
    for mu0, mu1 in ((0.0, 0.3), (0.0, -0.3)):
        acc_h1_under_h0 = sum(sq.sprt_gaussian(rng.normal(mu0, 1.0, 1500), mu0, mu1, 1.0, alpha, beta)["decision"] == "accept_h1" for _ in range(n_sims))
        acc_h0_under_h1 = sum(sq.sprt_gaussian(rng.normal(mu1, 1.0, 1500), mu0, mu1, 1.0, alpha, beta)["decision"] == "accept_h0" for _ in range(n_sims))
        assert _ok(acc_h1_under_h0, n_sims, alpha) and _ok(acc_h0_under_h1, n_sims, beta), (mu1, acc_h1_under_h0, acc_h0_under_h1)


def test_var_e_process_type_i_for_correct_and_conservative_forecasts_and_power_when_liberal():
    # normal losses, 97.5% VaR = 1.96. n = 750, 300 runs, alpha = 0.05. conservative VaR (x1.2) must not reject; liberal (x0.8) must.
    rng = np.random.default_rng(81)
    n_sims, alpha = 300, 0.05
    rates = {}
    for name, mult in (("correct", 1.0), ("conservative", 1.2), ("liberal", 0.8)):
        k = sum(sq.var_e_process(rng.standard_normal(750), np.full(750, 1.959964 * mult), 0.975, alpha_levels=(alpha,)).crossing(alpha) is not None for _ in range(n_sims))
        rates[name] = k
    assert _ok(rates["correct"], n_sims, alpha) and _ok(rates["conservative"], n_sims, alpha) and rates["liberal"] > 0.9 * n_sims, rates


def test_es_e_statistic_is_the_published_one_valid_under_the_papers_null_and_NOT_for_a_merely_correct_es():
    # Wang, Wang and Ziegel (e-backtesting, Prop. 1): e = (L - z)^+ / ((1-p)(r - z)) is an e-variable under  z >= VaR and r - z >= ES - VaR  (VaR over-predicted AND the GAP over-predicted).
    # It is NOT necessarily an e-variable for "VaR over-predicted and ES >= true ES" (their eq. 11 discussion). The code's wording 'the ES forecast is not understated' (conditional on a true VaR) is
    # therefore too loose: a correct ES with a conservative VaR makes E[Z] > 1. Closed forms for N(0, 1):
    p = 0.975
    q = 1 - p
    var_true = stats.norm.ppf(p)
    es_true = stats.norm.pdf(var_true) / q
    def mean_z(v, es_forecast):
        tail = stats.norm.pdf(v) - v * stats.norm.sf(v)                       # E[(L - v)^+]
        return tail / (q * (es_forecast - v))
    assert mean_z(var_true, es_true) == pytest.approx(1.0, abs=1e-9)           # RU identity
    assert mean_z(var_true, es_true * 1.2) < 1.0                              # ES over-predicted: below one (valid)
    assert mean_z(var_true * 1.05, var_true * 1.05 + (es_true - var_true)) <= 1.0 + 1e-12     # paper's null (10): VaR and the gap over-predicted -> valid
    assert mean_z(var_true * 1.05, es_true) > 1.0                             # ES exactly correct, VaR 5% too high: E[Z] > 1: the e-process drifts up under a 'correct' ES


def test_es_and_joint_e_processes_type_i_under_the_papers_null_and_power_against_understated_es():
    rng = np.random.default_rng(82)
    p, q = 0.975, 0.025
    v0 = stats.norm.ppf(p)
    e0 = stats.norm.pdf(v0) / q
    n_sims, n, alpha = 300, 750, 0.05
    rates = {"es_correct": 0, "es_paper_null": 0, "joint_paper_null": 0, "es_understated": 0, "joint_understated": 0}
    for _ in range(n_sims):
        L = rng.standard_normal(n)
        v1 = np.full(n, v0 * 1.05)
        rates["es_correct"] += sq.es_e_process(L, np.full(n, v0), np.full(n, e0), p, alpha_levels=(alpha,)).crossing(alpha) is not None
        rates["es_paper_null"] += sq.es_e_process(L, v1, v1 + (e0 - v0), p, alpha_levels=(alpha,)).crossing(alpha) is not None
        rates["joint_paper_null"] += sq.joint_var_es_e_process(L, v1, v1 + (e0 - v0), p, alpha_levels=(alpha,)).crossing(alpha) is not None
        rates["es_understated"] += sq.es_e_process(L, np.full(n, v0), np.full(n, v0 + 0.5 * (e0 - v0)), p, alpha_levels=(alpha,)).crossing(alpha) is not None
        rates["joint_understated"] += sq.joint_var_es_e_process(L, np.full(n, v0 * 0.8), np.full(n, e0 * 0.8), p, alpha_levels=(alpha,)).crossing(alpha) is not None
    assert all(_ok(rates[k], n_sims, alpha) for k in ("es_correct", "es_paper_null", "joint_paper_null")), rates
    assert rates["es_understated"] > 0.2 * n_sims and rates["joint_understated"] > 0.5 * n_sims, rates


def test_var_clustering_is_found_by_the_breach_state_bettor_far_more_often_than_by_the_default_bettor():
    # breaches with the right long-run rate 5% (stationary: P(0->1) = 0.0263, P(1->1) = 0.5) but strongly clustered. n = 1500, 120 runs. The conditional null P(breach | past) <= 5% is FALSE
    # here (it is 50% after a breach), so a rejection is correct, not a type I error. MEASURED: default bettor rejects 22.5% of runs (27/120: it still sees the clustering through the counts),
    # the breach-state bettor rejects 100% (see the print in the comment block at the foot).
    rng = np.random.default_rng(83)
    n, n_sims, alpha = 1500, 120, 0.05
    k_def = k_state = 0
    rates_seen = []
    for _ in range(n_sims):
        state, hits = 0, np.zeros(n)
        for t in range(n):
            state = int(rng.random() < (0.5 if state else 0.05 * 0.5 / 0.95))
            hits[t] = state
        rates_seen.append(hits.mean())
        loss, var = np.where(hits > 0, 2.0, 0.0), np.ones(n)
        k_def += sq.var_e_process(loss, var, 0.95, alpha_levels=(alpha,)).crossing(alpha) is not None
        k_state += sq.var_e_process(loss, var, 0.95, alpha_levels=(alpha,), by_previous_breach=True).crossing(alpha) is not None
    assert 0.04 < np.mean(rates_seen) < 0.06                                    # the long-run breach rate is the stated 5%
    assert k_state > 0.8 * n_sims and k_state > 2 * k_def, (k_def, k_state)


def test_e_detector_average_run_length_is_at_least_one_over_alpha_with_a_known_reference():
    # x in {-1, +1}, reference mean 0 (true), delta = 0.5, alpha = 0.01: ARL must be >= 100. run length censored at 5000 (so the estimate is a lower bound of the ARL). 300 runs.
    rng = np.random.default_rng(84)
    runs = []
    for _ in range(300):
        d = sq.e_detector(rng.choice([-1.0, 1.0], 5000), 0.0, -1, 1, delta=0.5, alpha=0.01)
        runs.append(5000 if d["alarm_index"] is None else d["alarm_index"] + 1)
    runs = np.array(runs, float)
    lo = runs.mean() - 1.96 * runs.std(ddof=1) / math.sqrt(len(runs))
    assert lo >= 100.0 * 0.95, (runs.mean(), lo)                               # MEASURED: mean run length well above 100 (the guarantee is a lower bound)


def test_e_detector_finds_a_persistent_fall_and_locates_it():
    # mean 0 for 300 observations then -0.6 (x in {-1, 1}); delta = 0.4, alpha = 1e-3. Runs with a false alarm before the change (allowed: P <= n alpha = 0.3 over 300 steps) are excluded.
    rng = np.random.default_rng(85)
    err, found, eligible = [], 0, 0
    for _ in range(300):
        x = np.r_[rng.choice([-1.0, 1.0], 300), rng.choice([-1.0, 1.0], 400, p=[0.8, 0.2])]
        d = sq.e_detector(x, 0.0, -1, 1, delta=0.4, alpha=1e-3)
        if d["alarm_index"] is not None and d["alarm_index"] < 300:
            continue
        eligible += 1
        if d["alarm_index"] is not None:
            found += 1
            err.append(d["estimated_change_index"] - 300)
    assert eligible > 200 and found > 0.97 * eligible and abs(np.median(err)) < 25, (found, eligible, np.median(err))
    x = np.r_[rng.choice([-1.0, 1.0], 300), rng.choice([-1.0, 1.0], 300, p=[0.2, 0.8])]      # an increase is invisible to the 'decrease' detector but visible to direction='increase'
    assert sq.e_detector(x, 0.0, -1, 1, delta=0.4, alpha=1e-3, direction="decrease")["alarm_index"] is None
    assert sq.e_detector(x, 0.0, -1, 1, delta=0.4, alpha=1e-3, direction="increase")["alarm_index"] is not None


def test_compare_forecasters_type_i_when_the_forecasters_are_equal_and_power_and_the_undeclared_bound_flag():
    rng = np.random.default_rng(86)
    n_sims, alpha = 400, 0.05
    k_false = 0
    for _ in range(n_sims):
        a = rng.uniform(0, 1, 200)
        b = rng.uniform(0, 1, 200)
        r = sq.compare_forecasters(a, b, bound=1.0, alpha=alpha, grid=51)
        k_false += r["verdict"] != "no decision"
    assert _ok(k_false, n_sims, alpha), k_false                                # two one-sided tests at alpha/2 each: P(any decision) <= alpha
    a, b = rng.uniform(0, 1, 300), rng.uniform(0, 1, 300) + 0.3
    r = sq.compare_forecasters(a, b, bound=1.5, grid=51)
    assert r["verdict"] == "A better" and r["anytime_valid"] is True
    assert sq.compare_forecasters(a, b, grid=51)["anytime_valid"] is False


def test_merge_and_calibrators_edge_cases():
    assert sq.merge_e_values([2.0, 0.0, 1.0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        sq.merge_e_values([1.0, -1.0])
    assert np.isfinite(sq.p_to_e(0.0, 0.5)) and sq.p_to_e(1.0, 0.5) == pytest.approx(0.5)
    assert sq.e_to_p(0.0) == 1.0 and sq.e_to_p(np.inf) == 0.0 or sq.e_to_p(np.inf) < 1e-290


# ===================================================================================================================================================================== measured rates (seeded; verifier's runs)
# type I, alpha = 0.05: Bernoulli(0.3) on the null boundary, n = 400: agrapa 31/1000, mixture 35/1000; 3000 looks, anytime-valid p <= 0.05: 13/500 (2.6%).
# betting CS miss-at-some-t (n = 200, Bernoulli(0.5), grid 201): alpha 0.01: 2/400, 0.05: 12/400, 0.2: 42/400 (10.5%). Sub-Gaussian CS (Rademacher, n = 300): 2/500, 2/500, 32/500 (conservative, see the alpha/2).
# SPRT (alpha 0.05, beta 0.1, mu1 = 0.3): accept_h1 under H0 63/1500 (4.2%), accept_h0 under H1 120/1500 (8.0%). VaR e-process (n = 750, 97.5%): correct 3/300, conservative (x1.2) 0/300, liberal (x0.8) 295/300.
# ES e-process: correct ES/VaR 4/300 (1.3%), paper null (VaR x1.05, gap correct) 0/300, joint under the paper null 0/300, ES gap halved 89/300 (30%), joint with VaR and ES both 20% low 296/300.
# VaR clustering (long-run rate 5%, P(breach|breach) = 0.5, n = 1500): default bettor rejects 27/120 (the conditional null is false there), breach-state bettor 120/120.
# DEFECTS (xfail strict): time-varying mean CS miss 291/300; boundary mean CS never covers 0 or 1; SAFFRON all-null P(any rejection) at alpha 0.05: lam 0.5 2.7%, 0.8 5.7%, 0.9 10.7% (32/300), 0.95 18.3% (55/300);
# Sharpe interval misses the true Sharpe ratio (1.2) in 100/100 runs but S_rms in 5/100.
