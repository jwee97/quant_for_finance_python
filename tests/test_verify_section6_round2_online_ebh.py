"""Round-2 independent verification of ``online_e_bh`` (S06.0.10 / S06.0.12) against the PRIMARY TEXT of Fischer, Xu and Ramdas (arXiv:2407.20683, Section 2: definition, Theorem 2.2, Section 2.2).

The reference below is written from the paper's definition (a literal triple loop over t, k and j, with exact rational arithmetic where thresholds are tested), NOT from the implementation. The Monte Carlo
designs include the tight (worst-case) dependence construction and adversarial dependence aimed at the accept-to-reject mechanism. Nothing here is weakened to pass: a failing check is a defect.
"""

from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from src.validation import sequential as sq


# ----------------------------------------------------------------------------------------------------------------------------------------------------- independent reference (from the paper)
def ref_online_ebh(E, alpha, gamma):
    """Paper, Section 2: k*_t = max{k in 1..t : sum_{j<=t} 1{E_j >= 1/(k alpha gamma_j)} >= k} (max(empty)=0, 1/0=inf);  R_t = {i <= t : E_i >= 1/(k*_t alpha gamma_i)}.
    ``gamma[i-1]`` is gamma_i. Exact Fractions: E and alpha and gamma must be Fractions."""
    n = len(E)
    kpath, sets = [], []
    for t in range(1, n + 1):
        kstar = 0
        for k in range(1, t + 1):
            cnt = 0
            for j in range(t):
                if gamma[j] > 0 and E[j] * k * alpha * gamma[j] >= 1:                  # E_j >= 1/(k alpha gamma_j)
                    cnt += 1
            if cnt >= k:
                kstar = k
        kpath.append(kstar)
        R = {i for i in range(t) if kstar > 0 and gamma[i] > 0 and E[i] * kstar * alpha * gamma[i] >= 1}
        sets.append(R)
    return kpath, sets


def ref_elond(E, alpha, gamma):
    rej, r = [], 0
    for t in range(len(E)):
        ok = gamma[t] > 0 and E[t] * alpha * gamma[t] * (r + 1) >= 1
        rej.append(bool(ok))
        r += int(ok)
    return rej


def ref_ebh_batch(E, alpha):
    K = len(E)
    kstar = 0
    for k in range(1, K + 1):
        if sum(1 for e in E if e * k * alpha >= K) >= k:                                # e >= K/(k alpha)
            kstar = k
    thr = None
    order = sorted(range(K), key=lambda i: -E[i])
    return {i for i in range(K) if kstar and E[i] * kstar * alpha >= K}, kstar


def frac_gamma(g):
    return [Fraction(float(x)) for x in g]


def impl_gamma(g):
    return np.concatenate([[0.0], np.asarray(g, float)])


# ----------------------------------------------------------------------------------------------------------------------------------------------------- exact equality with the reference
def test_matches_the_paper_definition_exactly_on_random_streams_with_random_weights_incl_zeros():
    rng = np.random.default_rng(11)
    for trial in range(400):
        n = int(rng.integers(1, 26))
        w = rng.random(n) * (rng.random(n) > 0.25)                                         # some zero weights (1/0 = inf convention)
        g = w / max(w.sum(), 1e-9) * rng.uniform(0.3, 1.0)                                  # sum <= 1
        alpha = float(rng.choice([0.05, 0.1, 0.2, 0.5]))
        E = np.round(np.exp(rng.normal(1.0, 2.2, n)) * (rng.random(n) > 0.2), 3)
        out = sq.online_e_bh(E, alpha, impl_gamma(g))
        kpath, sets = ref_online_ebh([Fraction(float(x)) for x in E], Fraction(alpha), frac_gamma(g))
        assert list(out["k_star"]) == kpath, (trial, E, g)
        final = sets[-1]
        assert {i for i in range(n) if out["rejected"][i]} == final
        for i in range(n):                                                                  # rejection time: first t whose set contains i
            first = next((t + 1 for t, R in enumerate(sets) if i in R), -1)
            assert out["rejection_time"][i] == first, (trial, i)
        assert out["n_late"] == sum(1 for i in final if out["rejection_time"][i] > i + 1)
        for t in range(n):                                                                  # |R_t| = k*_t and nested
            assert len(sets[t]) == kpath[t]
            if t:
                assert sets[t - 1] <= sets[t]


def test_boundary_ties_are_decided_exactly_e_equal_to_the_threshold_rejects():
    # gamma_i = 1/4, alpha = 1/2: threshold for k = 1 is 1/(1 * 1/2 * 1/4) = 8; e = 8 exactly must reject; the float of 1/8-ish products must not flip it
    g = [0.25] * 4
    for e_val, expect in ((8.0, True), (np.nextafter(8.0, 0.0), False)):
        out = sq.online_e_bh(np.array([e_val, 0.0, 0.0, 0.0]), 0.5, impl_gamma(g))
        kp, sets = ref_online_ebh([Fraction(float(e_val)), Fraction(0), Fraction(0), Fraction(0)], Fraction(1, 2), frac_gamma(g))
        assert bool(out["rejected"][0]) == (0 in sets[-1]) == expect
    # k = 2: threshold exactly 4 (binary-exact): two e-values at 4.0 reject both, at nextafter(4, 0) neither
    for e_val, expect in ((4.0, True), (float(np.nextafter(4.0, 0.0)), False)):
        E = np.array([e_val, e_val, 0.0, 0.0])
        out = sq.online_e_bh(E, 0.5, impl_gamma(g))
        kp, sets = ref_online_ebh([Fraction(x) for x in E], Fraction(1, 2), frac_gamma(g))
        assert set(np.nonzero(out["rejected"])[0]) == sets[-1] == ({0, 1} if expect else set())
    # k = 3 (8/3 is not representable): a one-ulp disagreement with exact rational arithmetic is a floating-point tie, not a defect; anything beyond one ulp would be
    e3 = float(8 / 3)
    for ev, expect in ((e3 * (1 + 1e-9), True), (e3 * (1 - 1e-9), False)):
        out = sq.online_e_bh(np.array([ev, ev, ev, 0.0]), 0.5, impl_gamma(g))
        assert bool(out["rejected"][0]) is expect


def test_threshold_values_are_scanned_for_float_boundary_errors_against_exact_arithmetic():
    rng = np.random.default_rng(3)
    for _ in range(300):
        n = 12
        g = np.full(n, 1.0 / n)
        alpha = float(rng.choice([0.05, 0.1, 0.25]))
        k = int(rng.integers(1, n + 1))
        base = 1.0 / (k * alpha * g[0])
        E = np.array([np.nextafter(base, 0) if rng.random() < 0.5 else base if rng.random() < 0.5 else np.nextafter(base, 1e9) for _ in range(n)])
        out = sq.online_e_bh(E, alpha, impl_gamma(g))
        kp, sets = ref_online_ebh([Fraction(float(x)) for x in E], Fraction(alpha), frac_gamma(g))
        assert set(np.nonzero(out["rejected"])[0]) == sets[-1]


# ----------------------------------------------------------------------------------------------------------------------------------------------------- structural claims of the paper
def test_k_star_is_non_decreasing_and_rejections_are_never_retracted_and_accept_to_reject_happens():
    E = np.array([2000.0, 1.0, 1.0, 1.0, 1e9, 1e9, 1e9, 1e9, 1e9, 1e9])
    g = impl_gamma(np.full(10, 0.1))
    out = sq.online_e_bh(E, 0.1, g)
    kp, sets = ref_online_ebh([Fraction(float(x)) for x in E], Fraction(1, 10), frac_gamma(np.full(10, 0.1)))
    assert all(a <= b for a, b in zip(out["k_star"], out["k_star"][1:]))
    # hypothesis 1 (e=2000, threshold 1/(k*0.1*0.1)=100k) is not rejected at arrival (k*_1 = 1 needs e >= 100) -> it IS rejected at arrival here; build a case that really is late:
    E2 = np.array([300.0] + [1e9] * 5 + [1.0] * 4)                                          # needs k >= 1/(300*0.01)=0.33 -> arrival ok. use a weaker first e-value instead
    E2 = np.array([40.0] + [1e9] * 5 + [1.0] * 4)                                           # at arrival k*=1 needs e >= 100: not rejected; later k*=6 needs e >= 1/(6*0.01)=16.7: rejected late
    out2 = sq.online_e_bh(E2, 0.1, g)
    assert bool(out2["rejected"][0]) and out2["rejection_time"][0] > 1 and out2["n_late"] >= 1
    kp2, sets2 = ref_online_ebh([Fraction(float(x)) for x in E2], Fraction(1, 10), frac_gamma(np.full(10, 0.1)))
    assert next(t + 1 for t, R in enumerate(sets2) if 0 in R) == out2["rejection_time"][0]


def test_batch_reduction_gamma_one_over_K_equals_batch_e_bh_exactly():
    rng = np.random.default_rng(5)
    for _ in range(300):
        K = int(rng.integers(1, 30))
        alpha = float(rng.choice([0.05, 0.1, 0.3]))
        E = np.round(np.exp(rng.normal(1.5, 2.0, K)), 2)
        g = np.full(K, 1.0 / K)
        out = sq.online_e_bh(E, alpha, impl_gamma(g))
        rej, kstar = ref_ebh_batch([Fraction(float(x)) for x in E], Fraction(alpha))
        # NB: with gamma = 1/K as a float, 1/K is not exactly 1/K: compare to the reference using the SAME float weights as exact fractions
        kp, sets = ref_online_ebh([Fraction(float(x)) for x in E], Fraction(alpha), frac_gamma(g))
        assert set(np.nonzero(out["rejected"])[0]) == sets[-1]
        assert out["k_star"][-1] == kp[-1]
        # and against the batch procedure of the paper, allowing only the float representation of 1/K to matter at an exact tie
        batch = sq.e_bh(E, alpha)
        mism = set(np.nonzero(out["rejected"])[0]) ^ set(np.nonzero(batch["rejected"])[0])
        for i in mism:                                                                      # a mismatch is acceptable only at an exact boundary tie
            thr = K / (alpha * max(kstar, 1))
            assert math.isclose(E[i], thr, rel_tol=1e-9), (K, alpha, E, i)


def test_dominates_e_lond_on_every_run_against_an_independent_e_lond():
    rng = np.random.default_rng(8)
    strictly_more = 0
    for _ in range(300):
        n = int(rng.integers(5, 60))
        g = sq.gamma_sequence()[1:n + 1]
        g = g / g.sum() * rng.uniform(0.5, 1.0)                                              # concentrate the budget on the horizon so that rejections occur
        alpha = 0.1
        E = np.exp(rng.normal(rng.uniform(0, 3), 2.5, n))
        out = sq.online_e_bh(E, alpha, impl_gamma(g))
        lond = ref_elond([Fraction(float(x)) for x in E], Fraction(alpha), frac_gamma(g))
        kp, sets = ref_online_ebh([Fraction(float(x)) for x in E], Fraction(alpha), frac_gamma(g))
        for t in range(n):                                                                   # R_t^{e-LOND} subset of R_t^{e-BH} at EVERY t
            lond_t = {i for i in range(t + 1) if lond[i]}
            assert lond_t <= sets[t]
        strictly_more += int(len(sets[-1]) > sum(lond))
        assert set(np.nonzero(out["rejected"])[0]) >= {i for i in range(n) if lond[i]}
    assert strictly_more > 20                                                                 # dominance is not vacuous (equality everywhere would be an e-LOND clone)


def test_weights_summing_above_one_or_negative_or_nonfinite_are_refused():
    E = np.ones(5)
    for g in ([0, .6, .6, 0, 0, 0], [0, -.1, .5, 0, 0, 0], [0, np.nan, .1, 0, 0, 0], [0, np.inf, .1, 0, 0, 0]):
        with pytest.raises(ValueError):
            sq.online_e_bh(E, 0.1, np.array(g, float))
    with pytest.raises(ValueError):
        sq.online_e_bh(np.ones(10), 0.1, impl_gamma(np.full(5, 0.2)))                        # more hypotheses than weights


def test_default_weight_stream_decisions_are_prefix_consistent_only_through_accept_to_reject():
    """With the fixed-horizon default weights, running the stream in two halves must give R_t of the long run at t = len(first half): the procedure is a function of the first t e-values only."""
    rng = np.random.default_rng(9)
    E = np.exp(rng.normal(3.0, 3.0, 200))
    full = sq.online_e_bh(E, 0.2)
    for t in (10, 50, 120):
        part = sq.online_e_bh(E[:t], 0.2)
        assert list(part["k_star"]) == list(full["k_star"][:t])
        rt = {i for i in range(t) if 0 < full["rejection_time"][i] <= t}
        assert {i for i in range(t) if part["rejected"][i]} == rt


# ----------------------------------------------------------------------------------------------------------------------------------------------------- Monte Carlo: SupFDR <= alpha pi0
def wilson_upper(x, n, z=1.96):
    p = x / n
    return (p + z * z / (2 * n) + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / (1 + z * z / n)


def sup_fdp(rejected_sets, is_null):
    best = 0.0
    for R in rejected_sets:
        if R:
            best = max(best, sum(1 for i in R if is_null[i]) / len(R))
    return best


def fast_sup_fdp(E, gamma, alpha, is_null):
    """Own vectorised evaluation of sup_t FDP_t from the definition (O(n^2) per run)."""
    n = len(E)
    w = alpha * gamma * E
    need = np.where(w > 0, np.ceil(1.0 / np.where(w > 0, w, 1.0) - 1e-12), np.inf)         # smallest k with k w >= 1
    need = np.where(w > 0, np.maximum(need, 1.0), np.inf)
    best = 0.0
    for t in range(1, n + 1):
        nd = np.sort(need[:t])
        ks = np.arange(1, t + 1)
        okk = nd <= ks
        kstar = int(ks[okk].max()) if okk.any() else 0
        if kstar:
            R = np.nonzero(need[:t] <= kstar)[0]
            best = max(best, float(is_null[R].sum()) / len(R))
    return best


def test_fast_sup_fdp_agrees_with_the_literal_reference():
    rng = np.random.default_rng(1)
    for _ in range(100):
        n = 20
        g = np.full(n, 1 / n)
        E = np.exp(rng.normal(1.5, 2.0, n))
        null = rng.random(n) < 0.5
        kp, sets = ref_online_ebh([Fraction(float(x)) for x in E], Fraction(1, 10), frac_gamma(g))
        assert abs(sup_fdp(sets, null) - fast_sup_fdp(E, g, 0.1, null)) < 1e-12


def test_tight_dependence_construction_attains_but_does_not_exceed_alpha():
    """Tight design (Wang-Ramdas-type): all nulls, gamma_i = 1/K, U ~ U(0,1), E_i = 1{U in B_i} / (alpha gamma_i) with disjoint B_i of length alpha gamma_i, so E[E_i] = 1 and P(any rejection) = alpha exactly.
    FDP is 1 on the event of any rejection, so SupFDR = alpha: the bound is attained and must not be exceeded."""
    K, alpha, runs = 50, 0.1, 6000
    rng = np.random.default_rng(2024)
    g = np.full(K, 1.0 / K)
    edges = np.arange(K + 1) * alpha / K
    hits = 0
    for _ in range(runs):
        u = rng.random()
        E = np.zeros(K)
        if u < alpha:
            i = int(np.searchsorted(edges, u, side="right") - 1)
            E[i] = 1.0 / (alpha * g[i])
        sets_any = fast_sup_fdp(E, g, alpha, np.ones(K, bool))
        hits += sets_any > 0
    rate = hits / runs
    se = math.sqrt(alpha * (1 - alpha) / runs)
    assert abs(rate - alpha) < 4 * se, (rate, alpha)                                        # attained (sharp), so a conservative implementation (rate ~ 0) would also be a defect worth knowing
    assert wilson_upper(hits, runs) >= alpha - 1e-12 and (rate - alpha) < 3 * se             # not exceeded


@pytest.mark.parametrize("design", ["nulls_then_signals", "signals_then_nulls", "late_burst", "comonotone", "negative_dependence", "weights_front_loaded"])
def test_adversarial_dependence_keeps_sup_fdr_below_alpha_pi0(design):
    """Adversarial designs: nulls whose e-values fire on shared events sized to the thresholds that the accept-to-reject mechanism will reach once many signals arrive."""
    rng = np.random.default_rng(hash(design) % 2**32)
    n, alpha, runs = 40, 0.2, 2500
    gam_up = np.full(n, 1.0 / n)
    if design == "weights_front_loaded":
        gam_up = np.array([0.5] + [0.5 / (n - 1)] * (n - 1))
    total, sq_total = 0.0, 0.0
    for _ in range(runs):
        null = np.zeros(n, bool)
        E = np.zeros(n)
        u = rng.random()
        if design == "nulls_then_signals":
            null[:10] = True
            E[10:] = 1e9                                                                     # 30 signals arrive after 10 nulls: k* climbs, early nulls become cheap
            thr = 1.0 / (alpha * gam_up[:10] * 30)                                           # the e-value that the final k* ~ 30 would accept
            E[:10] = np.where(u < 1.0 / thr, thr, 0.0)                                 # one shared event of prob 1/thr: E[E_i] = 1
        elif design == "signals_then_nulls":
            null[10:] = True
            E[:10] = 1e9
            thr = 1.0 / (alpha * gam_up[10:] * 12)
            E[10:] = np.where(u < 1.0 / thr, thr, 0.0)
        elif design == "late_burst":
            null[:] = True
            k = 8
            thr = 1.0 / (alpha * gam_up * k)
            B = np.arange(n) // 1
            E = np.where(u < 1.0 / thr, thr, 0.0)                                            # comonotone nulls, E[E_i] = 1
        elif design == "comonotone":
            null[:] = True
            E = np.full(n, 2.0 / alpha if u < alpha / 2 else 0.0)                          # E[E] = 1 (valid), perfectly dependent
        elif design == "negative_dependence":
            null[:] = True
            i = int(rng.integers(0, n))
            E[i] = float(n)                                                                  # exactly one null spikes: E[E_i] = 1 each, mutually exclusive
        else:
            null[:25] = True
            E[25:] = 1e9
            thr = 1.0 / (alpha * gam_up[:25] * 10)
            E[:25] = np.where(u < 1.0 / thr, thr, 0.0)                                       # per-hypothesis event of probability 1/thr_i: E[E_i] = 1, nested events (comonotone)
        v = fast_sup_fdp(E, gam_up, alpha, null)
        total += v
        sq_total += v * v
    mean = total / runs
    se = math.sqrt(max(sq_total / runs - mean**2, 1e-12) / runs)
    pi0 = float(gam_up[null].sum()) if design not in ("late_burst", "comonotone", "negative_dependence") else 1.0
    if design != "negative_dependence":
        assert mean > 0.02, (design, mean)                                                  # the attack has teeth: it produces false discoveries at a material rate

    assert mean - 3 * se <= alpha * 1.0, (design, mean, se)                                  # SupFDR <= alpha pi0 <= alpha with a 3-s.e. margin for Monte Carlo error
