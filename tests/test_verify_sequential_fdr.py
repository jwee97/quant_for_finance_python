"""Independent verification of the online FDR procedures (LORD++, SAFFRON, e-LOND, e-BH) and the online-e-BH gap.

References are written here from the published definitions (Javanmard-Montanari 2018 / Ramdas et al. 2017 for LORD++; Ramdas et al. 2018 for SAFFRON; Xu-Ramdas 2024 for e-LOND; Wang-Ramdas 2022 for e-BH)
with a different structure from the implementation (explicit sets of rejection times, per-step recomputation). The exact original texts could not be fetched in the verification session (only abstracts),
so the definitions are written from the verifier's knowledge of the papers: where a detail is not confirmed by an external source this is said in the verification report."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats

from src.validation import sequential as sq

warnings.filterwarnings("ignore")


def gamma_ref(n):
    j = np.arange(1, n + 1, dtype=float)
    g = np.log(np.maximum(j, 2)) / (j * np.exp(np.sqrt(np.log(j))))
    return g / g.sum()


G = sq.gamma_sequence()                                           # fixed horizon 100,000, index 0 unused


def lord_ref(p, alpha, w0):
    rej_times, out, levels = [], [], []
    for t in range(1, len(p) + 1):
        a = w0 * G[t]
        for j, tau in enumerate(rej_times, start=1):
            a += (alpha - w0 if j == 1 else alpha) * G[t - tau]
        levels.append(a)
        out.append(p[t - 1] <= a)
        if out[-1]:
            rej_times.append(t)
    return np.array(out), np.array(levels)


def saffron_ref(p, alpha, lam, w0):
    rej_times, out, levels = [], [], []
    for t in range(1, len(p) + 1):
        def C(after):                                              # candidates p_i <= lam among hypotheses after+1 .. t-1
            return sum(1 for i in range(after + 1, t) if p[i - 1] <= lam)
        a = w0 * G[t - C(0)]
        for j, tau in enumerate(rej_times, start=1):
            a += ((1 - lam) * alpha - w0 if j == 1 else (1 - lam) * alpha) * G[t - tau - C(tau)]
        a = min(lam, a)
        levels.append(a)
        out.append(p[t - 1] <= a)
        if out[-1]:
            rej_times.append(t)
    return np.array(out), np.array(levels)


def elond_ref(e, alpha):
    R, out = 0, []
    for t in range(1, len(e) + 1):
        out.append(e[t - 1] * alpha * G[t] * (R + 1) >= 1.0)
        R += out[-1]
    return np.array(out)


def _streams(rng, n):
    kind = rng.integers(0, 3)
    if kind == 0:
        return rng.uniform(size=n)
    if kind == 1:
        non = rng.uniform(size=n) < 0.3
        return np.where(non, rng.uniform(size=n) ** 6 * 0.01, rng.uniform(size=n))
    return np.where(rng.uniform(size=n) < 0.1, 1e-9, rng.beta(1.0, 0.6, n))


def test_gamma_sequence_is_a_probability_sequence_matching_the_published_form():
    assert abs(G.sum() - 1.0) < 1e-12 and G[0] == 0.0 and np.all(G[1:] > 0)
    assert np.allclose(G[1:5000], gamma_ref(100_000)[:4999], rtol=1e-12)


def test_lord_plus_plus_saffron_and_e_lond_decisions_and_levels_match_independent_references_on_random_streams():
    rng = np.random.default_rng(100)
    for _ in range(120):
        n = int(rng.integers(5, 150))
        p = _streams(rng, n)
        alpha = float(rng.choice([0.02, 0.05, 0.1, 0.25]))
        w0 = float(rng.uniform(0.0, alpha))
        r = sq.lord_plus_plus(p, alpha, w0=w0)
        ref, lev = lord_ref(p, alpha, w0)
        assert np.array_equal(r["rejected"], ref) and np.allclose(r["levels"], lev, rtol=1e-12, atol=0)
        lam = float(rng.choice([0.1, 0.25, 0.5, 0.75]))
        w0s = float(rng.uniform(0.0, (1 - lam) * alpha))
        s = sq.saffron(p, alpha, lam=lam, w0=w0s)
        sref, slev = saffron_ref(p, alpha, lam, w0s)
        assert np.array_equal(s["rejected"], sref) and np.allclose(s["levels"], slev, rtol=1e-12, atol=0)
        e = rng.exponential(1.0, n) * np.where(rng.uniform(size=n) < 0.2, 400.0, 1.0)
        assert np.array_equal(sq.e_lond(e, alpha)["rejected"], elond_ref(e, alpha))


def test_wealth_and_alpha_spending_invariants():
    rng = np.random.default_rng(101)
    for _ in range(80):
        p = _streams(rng, 300)
        alpha = 0.1
        w0 = alpha / 2
        r = sq.lord_plus_plus(p, alpha)
        assert np.all(r["levels"] >= 0) and np.all(np.isfinite(r["levels"]))
        R = int(r["n_rejected"])
        assert r["levels"].sum() <= (w0 if R == 0 else alpha * R) + 1e-12                      # total alpha ever spent <= W0 + alpha * (rejections)  (gamma sums to 1)
        s = sq.saffron(p, alpha, lam=0.5)
        assert np.all(s["levels"] >= 0) and np.all(s["levels"] <= 0.5 + 1e-15)                  # alpha_t <= lambda by construction
        e = np.exp(rng.normal(0, 2, 300))
        el = sq.e_lond(e, alpha)
        assert np.all(el["levels"] > 0) and el["levels"].sum() <= alpha * (el["n_rejected"] + 1) + 1e-12
        # a level is never a function of the future
        k = 150
        assert np.array_equal(sq.lord_plus_plus(p[:k], alpha)["levels"], r["levels"][:k]) and np.array_equal(sq.saffron(p[:k], alpha)["levels"], s["levels"][:k])
        assert np.array_equal(sq.e_lond(e[:k], alpha)["levels"], el["levels"][:k])


def _fdp(rej, non):
    return (rej & ~non).sum() / max(int(rej.sum()), 1)


def _run(proc, n_sims, n_tests, pi1, effect, rho, seed, mode="common", alpha=0.1):
    rng = np.random.default_rng(seed)
    fdps, vs, rs = [], [], []
    for _ in range(n_sims):
        non = rng.uniform(size=n_tests) < pi1
        if mode == "common":
            z = math.sqrt(rho) * rng.standard_normal() + math.sqrt(1 - rho) * rng.standard_normal(n_tests) + effect * non
        else:                                                                                    # AR(1) dependence in the z-scores along the stream
            e = rng.standard_normal(n_tests)
            z = np.empty(n_tests)
            z[0] = e[0]
            for t in range(1, n_tests):
                z[t] = rho * z[t - 1] + math.sqrt(1 - rho**2) * e[t]
            z = z + effect * non
        p = stats.norm.sf(z)
        rej = proc(p, alpha)
        fdps.append(_fdp(rej, non))
        vs.append((rej & ~non).sum())
        rs.append(rej.sum())
    f = np.array(fdps)
    se = f.std(ddof=1) / math.sqrt(n_sims)
    return float(f.mean()), float(se), float(np.mean(vs) / (np.mean(rs) + 1.0))                     # FDR, its s.e., mFDR_1 = E[V] / (E[R] + 1) (Javanmard-Montanari)


PROCS = {"lord": lambda p, a: sq.lord_plus_plus(p, a)["rejected"], "saffron": lambda p, a: sq.saffron(p, a)["rejected"],
         "e_lond": lambda p, a: sq.e_lond(sq.p_to_e(p, 0.1), a)["rejected"]}


@pytest.mark.parametrize("name", ["lord", "saffron", "e_lond"])
@pytest.mark.parametrize("pi1,effect", [(0.0, 0.0), (0.1, 3.0), (0.5, 3.0), (0.9, 4.0)])
def test_fdr_is_controlled_under_independence_with_monte_carlo_error(name, pi1, effect):
    f, se, m = _run(PROCS[name], 500, 150, pi1, effect, 0.0, seed=1000 + int(pi1 * 10))
    assert f - 2.58 * se <= 0.1 and m <= 0.1 + 0.02, (name, pi1, f, se, m)               # lower 99% limit of the FDR at most alpha; mFDR with slack for the ratio estimator


@pytest.mark.parametrize("name", ["lord", "saffron"])
def test_fdr_under_moderate_positive_dependence_equicorrelation_and_ar1(name):
    # not guaranteed by the proofs (independence); the assertion is that in these standard moderate positive-dependence settings it is not broken, with Monte Carlo slack
    for mode, rho in (("common", 0.5), ("ar1", 0.7)):
        f, se, _ = _run(PROCS[name], 400, 150, 0.2, 3.0, rho, seed=2000, mode=mode)
        assert f - 2.58 * se <= 0.1, (name, mode, rho, f, se)


def test_saffron_exceeds_alpha_under_strong_common_factor_dependence_which_its_documentation_excludes():
    f, se, _ = _run(PROCS["saffron"], 400, 150, 0.2, 3.0, 0.9, seed=2000)                          # measured: FDR 0.150 (s.e. 0.014) against alpha 0.1
    assert f - 1.96 * se > 0.1, (f, se)
    assert "independence" in sq.METHOD_ASSUMPTIONS["saffron"]["dependence"].lower()
    f2, se2, _ = _run(PROCS["lord"], 400, 150, 0.2, 3.0, 0.9, seed=2000)
    assert f2 - 2.58 * se2 <= 0.1                                                                 # LORD++ held in the same setting


def test_saffron_and_lord_lose_control_under_adversarial_comonotone_null_p_values_and_e_lond_does_not():
    """Adversarial dependence: after a block of strong signals (wealth), every null p-value is the SAME uniform draw. LORD++/SAFFRON assume independence and the documented assumption says so; e-LOND (arbitrary
    dependence) must still hold. Documents the size of the failure."""
    alpha, k, m = 0.1, 100, 300
    us = np.concatenate([np.geomspace(1e-6, 0.5, 600)])
    edges = np.concatenate([[0.0], us])

    def fdr(proc):
        tot = 0.0
        for i, u in enumerate(us):
            p = np.concatenate([np.full(k, 1e-12), np.full(m, u)])
            r = proc(p, alpha)
            tot += _fdp(r, np.concatenate([np.ones(k, bool), np.zeros(m, bool)])) * (edges[i + 1] - edges[i])
        return tot
    out = {n: fdr(PROCS[n]) for n in ("lord", "saffron", "e_lond")}
    assert out["e_lond"] <= alpha + 1e-9, out
    assert out["lord"] <= alpha + 1e-9, out                                                    # LORD++ happened to stay valid in this construction
    assert out["saffron"] > 3 * alpha, out                                                    # SAFFRON: FDR about 0.37 against alpha 0.1: the independence assumption matters
    assert "independence" in sq.METHOD_ASSUMPTIONS["saffron"]["dependence"].lower()           # and the catalogue says so


def test_e_lond_is_valid_for_dependent_e_values_by_exact_enumeration_of_a_small_dependent_law():
    # two-point null e-value law: e = 20 w.p. 1/20 else 0 (mean 1, exact); the SAME draw is used for 40 null hypotheses (perfect dependence). FDR = P(reject any) * 1 <= alpha, computed exactly.
    alpha = 0.2
    p_hit = 1 / 20
    e_hit = np.full(40, 20.0)
    rej = sq.e_lond(e_hit, alpha)["rejected"]
    fdr = p_hit * (1.0 if rej.any() else 0.0)
    assert fdr <= alpha
    # and with a prior block of true discoveries raising R, the all-null block still keeps FDR <= alpha: enumerate first-block sizes
    for k in (0, 1, 5, 20):
        e = np.concatenate([np.full(k, 1e12), e_hit])
        r = sq.e_lond(e, alpha)["rejected"]
        fdp_if_hit = r[k:].sum() / max(r.sum(), 1)
        assert p_hit * fdp_if_hit <= alpha + 1e-12


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ e-BH: batch vs online
def test_e_bh_equals_wang_ramdas_by_enumeration_and_is_a_batch_procedure():
    rng = np.random.default_rng(7)
    for _ in range(200):
        m = int(rng.integers(1, 12))
        e = np.exp(rng.normal(1.5, 2.0, m))
        alpha = float(rng.choice([0.05, 0.1, 0.3]))
        # definition: largest k with e_(k) >= m/(alpha k); reject k* largest
        srt = np.sort(e)[::-1]
        ks = [k for k in range(1, m + 1) if srt[k - 1] >= m / (alpha * k)]
        kstar = max(ks) if ks else 0
        r = sq.e_bh(e, alpha)
        assert r["n_rejected"] == kstar and r["rejected"].sum() == kstar
        if kstar:
            assert np.all(e[r["rejected"]] >= srt[kstar - 1] - 1e-12)
    # batch, not online: the decision for hypothesis 1 depends on LATER e-values (the procedure needs the whole set and the total count m)
    e1 = np.array([50.0])
    assert bool(sq.e_bh(e1, 0.05)["rejected"][0]) is True                                                # m = 1: threshold 20
    assert bool(sq.e_bh(np.concatenate([e1, np.ones(99)]), 0.05)["rejected"][0]) is False               # 99 more hypotheses arrive: threshold 2000, the earlier rejection is retracted


def test_there_is_no_online_e_bh_and_the_api_offers_e_bh_only_as_a_batch_rerun():
    assert not any("online" in n and "bh" in n for n in dir(sq)), "an online e-BH has appeared: replace this test with its verification"
    assert "e_bh" in sq.METHOD_ASSUMPTIONS and "online" not in sq.METHOD_ASSUMPTIONS["e_bh"]["label"].lower()


@pytest.mark.xfail(strict=True, reason="S06 online e-BH (Fischer, Xu and Ramdas, 'An online generalization of the (e-)Benjamini-Hochberg procedure', arXiv:2407.20683) is not implemented: no online_e_bh function")
def test_online_e_bh_exists_and_dominates_e_lond():
    assert hasattr(sq, "online_e_bh")
    e = np.exp(np.random.default_rng(0).normal(1.0, 2.0, 200))
    assert sq.online_e_bh(e, 0.1)["n_rejected"] >= sq.e_lond(e, 0.1)["n_rejected"]                 # the published result: online e-BH uniformly improves e-LOND
