"""Online e-BH (Fischer, Xu and Ramdas, arXiv:2407.20683, Section 2): references are written here from the paper's definitions (brute force over k and t), independent of ``src/validation/sequential.py``.

Definitions used (paper, Section 2): R_t = {i <= t : E_i >= 1 / (k*_t alpha gamma_i)}, k*_t = max{k in 1..t : #{j <= t : E_j >= 1/(k alpha gamma_j)} >= k}; e-LOND rejects t when
E_t >= 1 / (alpha gamma_t (|R_{t-1}^{e-LOND}| + 1)). Theorem 2.2: E[sup_t FDP(R_t)] <= alpha * pi0 under arbitrary dependence (pi0 = sum of the null weights)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from src.validation import sequential as sq
from src.validation.sequential_sim import wilson


def ref_online_e_bh(e, alpha, g):
    """Brute force: for every t and every k, count the hypotheses j <= t that clear the k-level; g[j + 1] is gamma_{j+1} for 0-based j."""
    n = len(e)
    paths, sets = [], []
    for t in range(1, n + 1):
        best = 0
        for k in range(1, t + 1):
            cnt = sum(1 for j in range(t) if g[j + 1] > 0 and e[j] >= 1.0 / (k * alpha * g[j + 1]))
            if cnt >= k:
                best = k
        paths.append(best)
        sets.append({i for i in range(t) if best > 0 and g[i + 1] > 0 and e[i] >= 1.0 / (best * alpha * g[i + 1])})
    return paths, sets


def ref_e_lond(e, alpha, g):
    rej, r = [], 0
    for t in range(len(e)):
        hit = e[t] >= 1.0 / (alpha * g[t + 1] * (r + 1))
        rej.append(hit)
        r += hit
    return np.array(rej)


def _gamma(n, rng=None):
    if rng is None:
        return sq.gamma_sequence()
    g = np.concatenate([[0.0], rng.dirichlet(np.ones(n + 3))[: n + 2]])                                 # a random weight vector summing to < 1 over the indices it covers
    return g


def _stream(rng, n, pi1=0.3):
    non = rng.uniform(size=n) < pi1
    return np.where(non, np.exp(rng.normal(5.0, 3.0, n)), np.exp(rng.normal(-0.5, 1.0, n))), non


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ definition
@pytest.mark.parametrize("seed", range(12))
def test_matches_the_definition_on_random_streams_with_the_default_and_random_weights(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(5, 26))
    e, _ = _stream(rng, n)
    for g in (sq.gamma_sequence(), _gamma(n, rng)):
        alpha = float(rng.choice([0.05, 0.1, 0.3]))
        # make the weighted case informative: scale e-values so that several clear the thresholds
        ee = e * (1.0 / (alpha * g[1:n + 1].max())) * 1e-1 if g is not sq.gamma_sequence() else e * 1e3
        out = sq.online_e_bh(ee, alpha, g)
        paths, sets = ref_online_e_bh(ee, alpha, g)
        assert out["k_star"].tolist() == paths
        assert set(np.nonzero(out["rejected"])[0].tolist()) == sets[-1]
        for t in range(1, n + 1):                                                                       # the set at every time is recoverable from rejection_time
            assert {i for i in range(n) if 0 < out["rejection_time"][i] <= t} == sets[t - 1]


def test_the_rejection_set_after_t_has_exactly_k_star_t_members_and_is_nested_and_never_retracted():
    rng = np.random.default_rng(5)
    for _ in range(25):
        e, _ = _stream(rng, 60)
        out = sq.online_e_bh(e * 50, 0.1)
        k = out["k_star"]
        assert np.all(np.diff(k) >= 0)                                                                   # k*_t non-decreasing => R_t nested
        rt = out["rejection_time"]
        for t in range(1, 61):
            assert int(((rt > 0) & (rt <= t)).sum()) == k[t - 1]                                          # |R_t| = k*_t


def test_accept_to_reject_revision_semantics_on_a_hand_built_stream():
    """alpha = 0.1, gamma_1 = 0.5, gamma_2 = 0.25, gamma_3 = 0.125. Hypothesis 1 needs E >= 1/(k * 0.05) = 20/k: E_1 = 15 is NOT rejected at t = 1 (k*=0), and when hypotheses 2 and 3 arrive with large
    e-values k* becomes 3 and hypothesis 1 (needs 20/3 = 6.7 <= 15) is rejected LATE; a rejection is never retracted afterwards."""
    g = np.array([0.0, 0.5, 0.25, 0.125, 0.0625])
    e = np.array([15.0, 1000.0, 1000.0, 1.0])
    out = sq.online_e_bh(e, 0.1, g)
    assert out["k_star"].tolist() == ref_online_e_bh(e, 0.1, g)[0] == [0, 2, 3, 3]                       # by hand: at t=2 level 40/k for H2 and 20/k for H1 give k=2 (H1 needs 10 <= 15)
    assert out["rejection_time"].tolist() == [2, 2, 3, -1]                                                # H1 arrived at 1, was accepted then, rejected at 2: an accept-to-reject change
    assert out["n_late"] == 1 and out["rejected"].tolist() == [True, True, True, False]
    assert sq.e_lond(e, 0.1, g)["rejected"].tolist() == [False, True, True, False]                          # fully online e-LOND decides at arrival and never revisits H1


def test_is_never_below_e_lond_at_any_time_on_random_streams():
    rng = np.random.default_rng(6)
    g = sq.gamma_sequence()
    for _ in range(60):
        n = int(rng.integers(10, 150))
        e, _ = _stream(rng, n)
        e = e * float(rng.choice([1.0, 30.0, 1e3]))
        a = float(rng.choice([0.05, 0.1, 0.2]))
        out, lond = sq.online_e_bh(e, a), sq.e_lond(e, a)
        assert np.array_equal(lond["rejected"], ref_e_lond(e, a, g))                                      # the reference e-LOND agrees with the library's
        assert np.all(out["rejected"] | ~lond["rejected"])                                                # R^{e-LOND}_n is contained in R^{online e-BH}_n
        run_lond = np.cumsum(lond["rejected"])
        assert np.all(out["k_star"] >= run_lond)                                                          # and at every t


@settings(max_examples=150, deadline=None)
@given(st.lists(st.floats(min_value=0.0, max_value=1e6, allow_nan=False), min_size=1, max_size=80), st.sampled_from([0.05, 0.1, 0.25]))
def test_property_dominates_e_lond_and_equals_the_definition(vals, alpha):
    e = np.array(vals)
    out = sq.online_e_bh(e, alpha)
    lond = sq.e_lond(e, alpha)
    assert out["n_rejected"] >= lond["n_rejected"]
    assert np.all(out["rejected"] | ~lond["rejected"])
    if len(e) <= 14:
        assert out["k_star"].tolist() == ref_online_e_bh(e, alpha, sq.gamma_sequence())[0]


def test_reduces_to_batch_e_bh_with_uniform_weights_on_a_fixed_horizon():
    rng = np.random.default_rng(7)
    for _ in range(80):
        K = int(rng.integers(1, 60))
        e = np.exp(rng.normal(1.0, 2.5, K))
        alpha = float(rng.choice([0.05, 0.1, 0.3]))
        g = np.concatenate([[0.0], np.full(K, 1.0 / K)])
        on, bh = sq.online_e_bh(e, alpha, g), sq.e_bh(e, alpha)
        assert np.array_equal(on["rejected"], bh["rejected"]) and on["n_rejected"] == bh["n_rejected"]


def test_a_longer_stream_never_unrejects_and_prefix_decisions_do_not_depend_on_later_data():
    rng = np.random.default_rng(8)
    e, _ = _stream(rng, 120)
    e *= 20
    full = sq.online_e_bh(e, 0.1)
    for t in (10, 40, 90):
        part = sq.online_e_bh(e[:t], 0.1)
        assert np.array_equal(part["k_star"], full["k_star"][:t])                                          # the state at time t is a function of the first t e-values only
        assert np.all(full["rejected"][:t] | ~part["rejected"])                                            # later data only adds rejections


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ validation and numerics
@pytest.mark.parametrize("kw", [{"alpha": 0.0}, {"alpha": 1.0}, {"alpha": 2.0}, {"alpha": float("nan")}, {"gamma": np.array([0.0, 0.7, 0.7])}, {"gamma": np.array([0.0, -0.1, 0.5])},
                                {"gamma": np.array([0.0, np.nan])}, {"gamma": np.array([0.0, 0.5])}])
def test_invalid_alpha_and_weights_are_refused(kw):
    with pytest.raises(ValueError):
        sq.online_e_bh([1.0, 2.0, 3.0], **kw)


def test_invalid_e_values_are_refused():
    for bad in ([], [1.0, -1.0], [1.0, float("nan")], [1.0, float("inf")]):
        with pytest.raises(ValueError):
            sq.online_e_bh(bad)


def test_zero_weights_and_zero_e_values_never_reject_and_huge_values_stay_finite():
    g = np.array([0.0, 0.0, 0.5, 0.5])
    out = sq.online_e_bh([1e300, 1e300, 0.0], 0.1, g)
    assert out["rejected"].tolist() == [False, True, False]                                               # gamma_1 = 0 can never reject however large e_1 is; e_3 = 0 never rejects
    big = sq.online_e_bh(np.full(5, 1e308), 0.1)
    assert big["n_rejected"] == 5 and np.all(np.isfinite(big["levels"]))
    tiny = sq.online_e_bh(np.full(5, 1e-308), 0.1)
    assert tiny["n_rejected"] == 0


def test_a_hundred_thousand_hypotheses_run_fast_and_agree_with_e_lond_domination():
    import time
    rng = np.random.default_rng(9)
    n = 99_999
    e = np.where(rng.uniform(size=n) < 0.01, np.exp(rng.normal(14.0, 2.0, n)), np.exp(rng.normal(-0.5, 1.0, n)))
    t0 = time.time()
    out = sq.online_e_bh(e, 0.1)
    assert time.time() - t0 < 20
    assert out["n_rejected"] >= sq.e_lond(e, 0.1)["n_rejected"] > 0
    assert np.all(np.diff(out["k_star"]) >= 0) and out["k_star"][-1] == out["n_rejected"] and np.all(np.isfinite(out["levels"]))


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ Monte Carlo (Theorem 2.2)
def _run(kind, rng, n=150, pi1=0.2, alpha=0.1, sigma=1.5, effect=3.0, uniform=False):
    """e-values exp(sigma z - sigma^2/2) are valid (mean 1) for a N(0,1) null z; alternatives have z shifted by ``effect``. 'indep': independent z; 'pos': equicorrelated (rho 0.5) z (positive dependence);
    'comonotone': ONE z for every null (the worst-case dependence for a union of events); returns FDP paths."""
    non = rng.uniform(size=n) < pi1
    if kind == "indep":
        z = rng.standard_normal(n)
    elif kind == "pos":
        z = np.sqrt(0.5) * rng.standard_normal() + np.sqrt(0.5) * rng.standard_normal(n)
    else:
        z = np.full(n, rng.standard_normal())
    e = np.exp(sigma * (z + effect * non) - sigma**2 / 2)
    out = sq.online_e_bh(e, alpha, np.concatenate([[0.0], np.full(n, 1.0 / n)]) if uniform else None)                  # uniform = the e-BH weights for a horizon n known in advance
    rt = out["rejection_time"]
    fdp = np.zeros(n)
    for t in range(1, n + 1):
        in_r = (rt > 0) & (rt <= t)
        fdp[t - 1] = (in_r & ~non).sum() / max(in_r.sum(), 1)
    return fdp, rt, non


@pytest.mark.parametrize("uniform", [False, True])
@pytest.mark.parametrize("kind", ["indep", "pos", "comonotone"])
def test_fdr_is_controlled_at_fixed_and_data_adaptive_stopping_times_and_supfdr(kind, uniform):
    rng = np.random.default_rng({"indep": 21, "pos": 22, "comonotone": 23}[kind] + 10 * uniform)
    alpha, runs = 0.1, 600
    fixed, stop10, stop_adv, sup = [], [], [], []
    for _ in range(runs):
        fdp, rt, non = _run(kind, rng, alpha=alpha, uniform=uniform, effect=2.0 if uniform else 3.0)
        fixed.append(fdp[-1])
        tt = np.sort(rt[rt > 0])
        stop10.append(fdp[tt[9] - 1] if len(tt) >= 10 else fdp[-1])                                       # stop at the time of the 10th discovery (a data-adaptive stopping time)
        stop_adv.append(fdp[int(np.argmax(fdp))] if fdp.max() > 0 else 0.0)                               # stop when the FDP is highest (not a stopping time: an upper bound on any stopping rule)
        sup.append(fdp.max())
    for name, vals in (("fixed", fixed), ("stop at 10th discovery", stop10), ("sup_t FDP", sup)):
        m = float(np.mean(vals))
        _, lo, hi = wilson(round(m * runs), runs)                                                          # FDP in [0,1] has variance <= p(1-p): the Wilson interval for the mean is conservative
        print(kind, "uniform weights" if uniform else "default gamma", name, f"{m:.4f}", f"[{lo:.4f}, {hi:.4f}]")
        assert hi <= alpha, (kind, name, m, hi)                                                           # Theorem 2.2: E sup_t FDP <= alpha * pi0 <= alpha


def test_online_e_bh_rejects_more_than_e_lond_in_the_same_simulation():
    rng = np.random.default_rng(31)
    a = b = 0
    for _ in range(200):
        non = rng.uniform(size=150) < 0.2
        e = np.exp(1.5 * (rng.standard_normal(150) + 3.0 * non) - 1.5**2 / 2)
        a += sq.online_e_bh(e, 0.1)["n_rejected"]
        b += sq.e_lond(e, 0.1)["n_rejected"]
    assert a >= b
    print("online e-BH vs e-LOND total discoveries:", a, b)


def _comonotone_worst_case(rng, runs, K, event_level, procedure_level):
    """The tightness construction for e-BH (all hypotheses null, comonotone): with U ~ U(0,1) every e-value equals 1/event_level on {U <= event_level} and 0 otherwise (mean exactly 1). On that event all K
    e-values clear the threshold K / (procedure_level K) iff event_level <= procedure_level, and then FDP = 1, so FDR = event_level there: the bound alpha m0 / m with no slack."""
    g = np.concatenate([[0.0], np.full(K, 1.0 / K)])
    hits = 0
    for _ in range(runs):
        e = np.full(K, 1.0 / event_level if rng.uniform() <= event_level else 0.0)
        hits += sq.online_e_bh(e, procedure_level, g)["n_rejected"] > 0                                    # all nulls: FDP = 1 whenever anything is rejected
    return hits


def test_the_bound_is_tight_on_the_worst_case_and_the_test_has_the_power_to_see_a_violation():
    rng = np.random.default_rng(41)
    runs, K, alpha = 4000, 40, 0.1
    p, lo, hi = wilson(_comonotone_worst_case(rng, runs, K, alpha, alpha), runs)
    print("worst-case comonotone FDR", p, [lo, hi])
    assert lo <= alpha <= hi and hi <= alpha + 0.015                                                       # FDR = alpha: controlled, and with no slack
    # sensitivity: events of probability 2 alpha judged by a procedure that (wrongly) runs at 2 alpha violate the level 'alpha'; the correct procedure at alpha rejects none of them
    p2, lo2, _ = wilson(_comonotone_worst_case(np.random.default_rng(42), runs, K, 2 * alpha, 2 * alpha), runs)
    assert lo2 > alpha, (p2, lo2)
    assert _comonotone_worst_case(np.random.default_rng(42), 500, K, 2 * alpha, alpha) == 0
