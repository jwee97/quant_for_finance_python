"""Independent verification (section 6 re-verification) of the sequential evidence core: exact supermartingale checks by enumeration, numerical stability, confidence-sequence coverage and width,
and input validation of the library functions. References are written independently of ``src/validation/sequential.py``; real defects are pinned as strict xfails."""

from __future__ import annotations

import itertools
import math
import time
import warnings

import numpy as np
import pytest

from src.validation import sequential as sq
from src.validation.sequential_sim import wilson

warnings.filterwarnings("ignore")
VALS = np.array([0.0, 0.25, 1.0])                         # three-point support in [0, 1]


def _dist(mean):
    """A probability vector on VALS with the given mean (0.05 <= mean <= 0.9)."""
    # p2 = free parameter, p1 chosen to hit the mean, p0 the rest
    for p2 in np.linspace(0.0, 1.0, 1001):
        p1 = (mean - p2) / 0.25
        p0 = 1 - p1 - p2
        if p1 >= 0 and p0 >= 0 and p1 <= 1:
            return np.array([p0, p1, p2])
    raise AssertionError("no distribution")


def _enumerate(fn, T, probs):
    """All sequences of length T over VALS with probabilities; ``fn(seq) -> log_e array`` of length T. Returns arrays (n_seq, T) of e and the sequence probabilities and the index tuples."""
    seqs = list(itertools.product(range(3), repeat=T))
    e = np.array([np.exp(fn(VALS[list(s)])) for s in seqs])
    pr = np.array([np.prod([probs[i] for i in s]) for s in seqs])
    return seqs, e, pr


def _check_supermartingale(fn, T, probs, tight):
    seqs, e, pr = _enumerate(fn, T, probs)
    for t in range(T):
        # E[e_t | prefix of length t] <= e_{t-1}(prefix)  (equality for a martingale)
        groups = {}
        for s, row, p in zip(seqs, e, pr):
            groups.setdefault(s[:t], []).append((row, p))
        for pref, items in groups.items():
            ptot = sum(p for _, p in items)
            if ptot <= 0:
                continue                                                                                       # a prefix of probability zero
            cond = sum(r[t] * p for r, p in items) / ptot
            prev = 1.0 if t == 0 else items[0][0][t - 1]
            assert cond <= prev + 1e-10, (t, pref, cond, prev)
            if tight:
                assert abs(cond - prev) < 1e-9, (t, pref, cond, prev)
    return e, pr


@pytest.mark.parametrize("bet", ["agrapa", "fixed"])
@pytest.mark.parametrize("side", ["greater", "less"])
def test_betting_e_process_is_an_exact_test_martingale_by_enumeration(bet, side):
    m = 0.4
    probs = _dist(m)
    kw = {"fixed_lambda": 0.9} if bet == "fixed" else {}
    fn = lambda x: sq.betting_e_process(x, m, 0.0, 1.0, side=side, bet=bet, **kw).log_e                      # noqa: E731
    _check_supermartingale(fn, 6, probs, tight=True)


def test_mixture_e_process_is_an_exact_test_martingale_by_enumeration():
    m = 0.4
    fn = lambda x: sq.mixture_e_process(x, m, 0.0, 1.0, n_lambda=9).log_e                                    # noqa: E731
    _check_supermartingale(fn, 6, _dist(m), tight=True)


@pytest.mark.parametrize("side,true_mean", [("greater", 0.2), ("less", 0.6)])
def test_betting_is_a_strict_supermartingale_when_the_null_is_strictly_true_and_a_submartingale_when_false(side, true_mean):
    m = 0.4
    fn = lambda x: sq.betting_e_process(x, m, 0.0, 1.0, side=side).log_e                                      # noqa: E731
    _check_supermartingale(fn, 5, _dist(true_mean), tight=False)
    # power sanity: the wrong direction (true mean on the other side of m) makes E[e_T] > 1 (the test is not vacuous)
    wrong = 0.7 if side == "greater" else 0.1
    _, e, pr = _enumerate(fn, 5, _dist(wrong))
    assert float((e[:, -1] * pr).sum()) > 1.5


def test_var_e_process_is_an_exact_martingale_for_the_breach_indicator_both_bettors():
    q = 0.2
    probs = np.array([1 - q, q])
    for byp in (False, True):
        seqs = list(itertools.product(range(2), repeat=10))
        # losses 0 / 1 against VaR 0.5: a breach is loss 1
        logs = np.array([sq.var_e_process(np.array(s, float), np.full(10, 0.5), 1 - q, by_previous_breach=byp).log_e for s in seqs])
        pr = np.array([np.prod([probs[i] for i in s]) for s in seqs])
        e = np.exp(logs)
        for t in range(10):
            assert abs(float((e[:, t] * pr).sum()) - 1.0) < 1e-9, (byp, t)
        # conditional check on the prefix of length 4
        for pref in itertools.product(range(2), repeat=4):
            idx = [i for i, s in enumerate(seqs) if s[:4] == pref]
            cond = sum(e[i, 4] * pr[i] for i in idx) / sum(pr[i] for i in idx)
            assert abs(cond - e[idx[0], 3]) < 1e-9


def test_es_and_joint_e_processes_are_supermartingales_under_the_papers_null_by_enumeration():
    q, level = 0.1, 0.9                                        # L = 2 with prob 0.1 else 0; VaR forecast 0, ES forecast 2 -> Z = 10 w.p. 0.1, mean 1
    probs = np.array([0.9, 0.1])
    seqs = list(itertools.product(range(2), repeat=10))
    for fn in (lambda L: sq.es_e_process(L, np.zeros(10), np.full(10, 2.0), level).log_e,
               lambda L: sq.joint_var_es_e_process(L, np.zeros(10), np.full(10, 2.0), level).log_e):
        e = np.exp(np.array([fn(np.array(s, float) * 2.0) for s in seqs]))
        pr = np.array([np.prod([probs[i] for i in s]) for s in seqs])
        for t in range(10):
            assert float((e[:, t] * pr).sum()) <= 1.0 + 1e-9
        for pref in itertools.product(range(2), repeat=5):
            idx = [i for i, s in enumerate(seqs) if s[:5] == pref]
            cond = sum(e[i, 5] * pr[i] for i in idx) / sum(pr[i] for i in idx)
            assert cond <= e[idx[0], 4] + 1e-9


def test_e_detector_statistic_minus_t_is_a_supermartingale_under_the_reference_mean_by_enumeration():
    m, T = 0.4, 7
    probs = _dist(m)
    seqs = list(itertools.product(range(3), repeat=T))
    R = np.array([sq.e_detector(VALS[list(s)], m, 0.0, 1.0, delta=0.1, alpha=1e-9)["statistic"] for s in seqs])
    pr = np.array([np.prod([probs[i] for i in s]) for s in seqs])
    for t in range(T):
        assert abs(float((R[:, t] * pr).sum()) - (t + 1)) < 1e-6                                              # R_k = (R_{k-1} + 1) f_k with E f = 1: E[R after k obs] = k exactly under a mean-m law


def test_sprt_likelihood_ratio_has_mean_one_under_h0_by_quadrature():
    # LR_n = exp(sum a(x_i - c)); E0[LR_1] = 1 for N(mu0, s^2)
    mu0, mu1, s = 0.0, 0.3, 1.0
    z = np.linspace(-12, 12, 400001)
    dens = np.exp(-0.5 * ((z - mu0) / s) ** 2) / (s * math.sqrt(2 * math.pi))
    lr = np.exp((mu1 - mu0) / s**2 * (z - 0.5 * (mu0 + mu1)))
    assert abs(np.trapezoid(lr * dens, z) - 1.0) < 1e-8


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ numerics
def test_extreme_streams_constant_sequences_and_near_boundary_nulls_stay_finite():
    n = 2000
    for x, m in ((np.zeros(n), 0.0), (np.full(n, 0.5), 0.5), (np.full(n, 1.0), 0.0), (np.full(n, -1.0), 0.0)):
        for fn in (lambda: sq.betting_e_process(x, m, -1.0, 1.0), lambda: sq.mixture_e_process(x, m, -1.0, 1.0)):
            ep = fn()
            assert np.all(np.isfinite(ep.log_e)), "log e-process must be finite"
            s = ep.summary()
            assert np.isfinite(s["anytime_valid_p"]) and 0.0 <= s["anytime_valid_p"] <= 1.0
    flat = sq.betting_e_process(np.full(n, 0.5), 0.5, 0.0, 1.0)
    assert np.allclose(flat.log_e, 0.0)                                                                       # a constant sequence equal to the null: no evidence either way
    for eps in (1e-12, 1e-9):
        for side, null in (("greater", eps), ("less", 1 - eps)):
            x = np.random.default_rng(0).uniform(0, 1, 300)
            ep = sq.betting_e_process(x, null, 0.0, 1.0, side=side)
            assert np.all(np.isfinite(ep.log_e)) and np.all(np.isfinite(ep.bets))
            ep = sq.mixture_e_process(x, null, 0.0, 1.0, side=side)
            assert np.all(np.isfinite(ep.log_e))
    big = sq.betting_e_process(np.full(5000, 1.0), 0.0 + 1e-6, 0.0, 1.0)
    assert np.isfinite(big.summary()["max_log10_e"]) and big.e.max() <= math.exp(700) * 1.0001               # e saturates at exp(700) in the property, the log stays exact
    assert big.log_e[-1] > 700 and big.summary()["anytime_valid_p"] == 0.0


def test_a_stream_of_100000_matches_an_independent_scalar_loop_and_is_fast():
    rng = np.random.default_rng(3)
    x = rng.uniform(-1, 1, 100_000) + 0.01
    t0 = time.time()
    ep = sq.betting_e_process(x, 0.0, -1.5, 1.5)
    assert time.time() - t0 < 5.0
    xs, m = (x + 1.5) / 3.0, 0.5
    s_x, s_v = 0.0, 0.0
    mu, var = 0.5, 0.25
    logk = 0.0
    ref = np.empty(len(x))
    s1 = 0.0
    s2 = 0.0
    for t, v in enumerate(xs, 1):
        lam = min(max((mu - m) / (var + (mu - m) ** 2), 0.0), 0.75 / m)
        logk += math.log1p(lam * (v - m))
        ref[t - 1] = logk
        s1 += v
        mu = (0.5 + s1) / (t + 1.0)
        s2 += (v - mu) ** 2
        var = (0.25 + s2) / (t + 1.0)
    assert np.max(np.abs(ep.log_e - ref)) < 1e-6 * max(1.0, abs(ref).max()), "log capital deviates from the independent loop"
    mix = sq.mixture_e_process(x, 0.0, -1.5, 1.5)
    assert np.all(np.isfinite(mix.log_e)) and mix.log_e[-1] > 3


def test_mixture_is_the_average_of_the_fixed_bets_in_log_space_exactly():
    x = np.random.default_rng(4).uniform(0, 1, 200)
    m, cap, G = 0.3, 0.75, 7
    lams = np.linspace(0, cap / m, G)
    logk = np.array([np.sum(np.log1p(l * (x[:t] - m))) for t in range(1, 201) for l in lams]).reshape(200, G)
    ref = np.log(np.mean(np.exp(logk), axis=1))
    assert np.allclose(sq.mixture_e_process(x, m, 0.0, 1.0, n_lambda=G, cap=cap).log_e, ref, atol=1e-10)


def test_ville_bound_by_monte_carlo_with_wilson_intervals_for_several_nulls_and_alphas():
    rng = np.random.default_rng(10)
    for alpha in (0.05, 0.2):
        for draw in (lambda n: rng.binomial(1, 0.3, n).astype(float), lambda n: rng.beta(0.5, 1.2, n)):
            k, N, n = 0, 700, 300
            # beta(0.5,1.2) has mean 0.2941 <= 0.3: a strict null; binomial has mean exactly 0.3
            for _ in range(N):
                k += sq.mixture_e_process(draw(n), 0.3, 0.0, 1.0, alpha_levels=(alpha,)).crossing(alpha) is not None
            lo = wilson(k, N)[1]
            assert lo <= alpha, (alpha, k, N)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ confidence sequences
@pytest.mark.parametrize("name", ["bernoulli", "beta", "skew"])
def test_betting_confidence_sequence_covers_uniformly_over_time_and_under_optional_stopping(name):
    rng = np.random.default_rng(21)
    alpha, N, T = 0.1, 400, 150
    gens = {"bernoulli": (lambda: rng.binomial(1, 0.2, T).astype(float), 0.2), "beta": (lambda: rng.beta(2, 5, T), 2 / 7), "skew": (lambda: rng.choice([0.0, 1.0], T, p=[0.97, 0.03]), 0.03)}
    gen, mu = gens[name]
    miss_ever = miss_end = 0
    for _ in range(N):
        cs = sq.confidence_sequence_betting(gen(), 0.0, 1.0, alpha=alpha, grid=101)
        cov = cs.covers(mu)
        miss_ever += not cov.all()                                                                                # coverage at EVERY time at once: what optional stopping needs
        miss_end += not cov[-1]
        ok = np.isfinite(cs.lower)
        assert np.all(cs.lower[ok] <= cs.upper[ok])
    assert wilson(miss_ever, N)[1] <= alpha, (name, miss_ever, N)
    assert miss_end <= miss_ever


def test_subgaussian_confidence_sequence_covers_uniformly_with_a_known_proxy():
    rng = np.random.default_rng(22)
    alpha, N, T = 0.1, 500, 400
    miss = sum(not sq.confidence_sequence_subgaussian(rng.uniform(-1, 1, T), 1.0, alpha=alpha).covers(0.0).all() for _ in range(N))
    assert wilson(miss, N)[1] <= alpha


def test_confidence_sequence_widths_shrink_at_the_law_of_iterated_logarithm_rate():
    # closed-form normal-mixture boundary: width * sqrt(t) / sqrt(log log t scale) must be roughly flat over three decades; sqrt(t) shrinkage up to a slowly growing log factor
    x = np.zeros(100_000)
    cs = sq.confidence_sequence_subgaussian(x, 1.0, alpha=0.05, every=1)
    w = (cs.upper - cs.lower)
    t = cs.times.astype(float)
    ts = [200, 2000, 20000, 100000]
    ratios = [w[i - 1] * math.sqrt(i) / math.sqrt(math.log(max(math.log(i), 1.01)) + 5.0) for i in ts]               # sqrt(t) w / sqrt(loglog t + c)
    assert max(ratios) / min(ratios) < 1.6, ratios
    assert all(w[i] > w[i + 1000] for i in (200, 2000, 20000))                                                 # strictly shrinking
    # versus the iid CLT width: the price of uniformity is a bounded factor, not growing like sqrt(t)
    for i in ts:
        assert 1.0 < w[i - 1] / (2 * 1.96 / math.sqrt(i)) < 4.5
    # betting CS on Bernoulli(0.5): quadrupling n roughly halves the width
    rng = np.random.default_rng(1)
    b = rng.binomial(1, 0.5, 1600).astype(float)
    cb = sq.confidence_sequence_betting(b, 0.0, 1.0, alpha=0.05, grid=401, every=1)
    ww = cb.upper - cb.lower
    r = ww[99] / ww[399], ww[399] / ww[1599]
    assert all(1.4 < v < 3.0 for v in r), r
    assert t[-1] == 100_000


def test_confidence_sequence_degenerate_cases():
    with pytest.raises(ValueError):
        sq.confidence_sequence_betting([], 0.0, 1.0)
    with pytest.raises(ValueError):
        sq.confidence_sequence_subgaussian([], 1.0)
    cs = sq.confidence_sequence_betting(np.full(300, 0.5), 0.0, 1.0, grid=101)
    assert cs.lower[-1] <= 0.5 <= cs.upper[-1] and cs.upper[-1] - cs.lower[-1] < 0.25 and np.all(np.isfinite(cs.lower))
    cs1 = sq.confidence_sequence_betting([0.3], 0.0, 1.0, grid=101)
    assert cs1.lower[0] == 0.0 and cs1.upper[0] == 1.0 or (cs1.lower[0] <= 0.3 <= cs1.upper[0])
    # the whole [0,1] is returned at the first look: nothing can be excluded from one observation at alpha 0.05
    assert cs1.upper[0] - cs1.lower[0] > 0.8


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ validation
@pytest.mark.parametrize("call", [
    lambda: sq.betting_e_process([0.1] * 5, 0.0, -1, 1, cap=0.0), lambda: sq.betting_e_process([0.1] * 5, 0.0, 1, -1), lambda: sq.betting_e_process([0.1] * 5, 0.0, -1, 1, side="x"),
    lambda: sq.betting_e_process([0.1, 2.0], 0.0, -1, 1), lambda: sq.betting_e_process([0.1, float("nan")], 0.0, -1, 1), lambda: sq.betting_e_process([0.1] * 5, 1.0, -1, 1),
    lambda: sq.mixture_e_process([0.1] * 5, 0.0, -1, 1, n_lambda=1), lambda: sq.confidence_sequence_betting([0.1] * 5, -1, 1, alpha=1.0), lambda: sq.confidence_sequence_betting([0.1] * 5, -1, 1, spacing="x"),
    lambda: sq.var_e_process([1.0], [1.0, 2.0], 0.9), lambda: sq.var_e_process([1.0], [1.0], 1.0), lambda: sq.es_e_process([1.0], [1.0], [1.0], 0.9), lambda: sq.compare_forecasters([1.0], [1.0, 2.0]),
    lambda: sq.compare_forecasters([1.0], [1.0]), lambda: sq.e_bh([], 0.05), lambda: sq.e_bh([1.0], 1.5), lambda: sq.e_bh([-1.0], 0.05),
    lambda: sq.lord_plus_plus([1.5]), lambda: sq.lord_plus_plus([float("nan")]), lambda: sq.saffron([0.1], lam=1.0), lambda: sq.saffron([0.1], lam=0.5, w0=0.5), lambda: sq.e_lond([-1.0]),
    lambda: sq.sprt_gaussian([1.0], 0.0, 0.0, 1.0), lambda: sq.e_detector([0.1] * 5, 0.0, -1, 1, delta=2.0), lambda: sq.sequential_sharpe_bounds([0.1, 5.0], -1, 1)])
def test_invalid_inputs_are_refused_with_value_error(call):
    with pytest.raises(ValueError):
        call()


_D = "alpha / alpha_levels is not validated in (0, 1): a level of 2 rejects at once, 0 divides by zero in summary(); found by the section-6 re-verification"


@pytest.mark.xfail(strict=True, reason=_D)
@pytest.mark.parametrize("call", [
    lambda: sq.betting_e_process([0.1] * 5, 0.0, -1, 1, alpha_levels=(2.0,)), lambda: sq.mixture_e_process([0.1] * 5, 0.0, -1, 1, alpha_levels=(-1.0,)),
    lambda: sq.var_e_process([1.0] * 5, [0.5] * 5, 0.9, alpha_levels=(0.0,)), lambda: sq.lord_plus_plus(np.full(5, 0.9), alpha=2.0), lambda: sq.saffron(np.full(5, 0.9), alpha=3.0),
    lambda: sq.e_lond(np.full(5, 1.0), alpha=100.0), lambda: sq.e_detector([0.1] * 5, 0.0, -1, 1, delta=0.1, alpha=5.0), lambda: sq.confidence_sequence_subgaussian([0.1] * 5, 1.0, alpha=2.0)])
def test_alpha_outside_the_unit_interval_is_refused_by_every_procedure(call):
    with pytest.raises(ValueError):
        call()


@pytest.mark.xfail(strict=True, reason="p_to_e passes NaN through and e_to_p maps a negative e-value to p = 1; merge_e_values returns NaN: no finiteness / sign validation in the calibrators (library level; the API refuses them first)")
def test_calibrators_refuse_nan_and_negative_values():
    for call in (lambda: sq.p_to_e([float("nan")]), lambda: sq.e_to_p([-1.0]), lambda: sq.merge_e_values([float("nan"), 1.0])):
        with pytest.raises(ValueError):
            call()


@pytest.mark.xfail(strict=True, reason="grid=0 fails with an opaque 'argmax of an empty sequence' and every=0 / grid=1 are silently accepted: grid and every are not validated")
def test_confidence_sequence_grid_and_every_are_validated():
    for kw in ({"grid": 0}, {"grid": 1}, {"every": 0}):
        with pytest.raises(ValueError, match="grid|every"):
            sq.confidence_sequence_betting(np.random.default_rng(0).uniform(-1, 1, 20), -1, 1, **kw)
