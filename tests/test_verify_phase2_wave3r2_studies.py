"""Round-2 re-runs of the Wave 3 simulation studies with the verifier's own seeds and generators (MCS size, dependent-bootstrap coverage, HAC coverage, multiple-testing front door).

All synthetic (simulation recovery under an assumed generator); none of this is empirical evidence about markets."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from src.validation import dependent_resampling as dr
from src.validation import inference_adapter as ia
from src.validation import model_confidence_set as mc
from src.validation import testing_frontdoor as tf
from tests import verify_wave3r2_pipelines as P
from tests.verify_wave3r2_storey import my_storey_q


def _ar1(rng, n, rho):
    e = rng.standard_normal(n + 200)
    x = np.zeros(n + 200)
    for t in range(1, n + 200):
        x[t] = rho * x[t - 1] + e[t]
    return x[200:]


# ------------------------------------------------------------------------------------------------------------ (6) P28.4.01 size, own seeds
def _mcs_size(statistic, R=3000, n=250, m=5, B=299, off=777000):
    hits = []
    for r in range(R):
        rng = np.random.default_rng(off + r)
        L = rng.standard_normal((n, m)) ** 2
        hits.append(len(mc.model_confidence_set(L, 0.10, statistic, B, seed=int(rng.integers(0, 2 ** 31 - 1)))["members"]) == m)
    return hits


@pytest.fixture(scope="module")
def mcs_tr():
    return _mcs_size("T_R")


@pytest.mark.skip(reason="RETIRED (Wave 3d, lead): pinned the OLD max-over-models Politis-White block rule numbers (2638/3000, 500-replication blocks); the default is now the median rule. Replacement and the retained max-rule behaviour: tests/test_wave3d_mcs_rebaseline.py")
def test_mcs_T_R_size_with_my_seeds_is_below_the_nominal_one_minus_alpha(mcs_tr):
    k = sum(mcs_tr)
    lo, hi = P.wilson(k, len(mcs_tr))
    assert (k, len(mcs_tr)) == (2638, 3000) and 0.867 < lo < 0.868 and 0.890 < hi < 0.891      # 0.8793, Wilson 95% [0.867, 0.891]: upper bound below 0.90


@pytest.mark.skip(reason="RETIRED (Wave 3d, lead): pinned the OLD max-over-models Politis-White block rule numbers (2638/3000, 500-replication blocks); the default is now the median rule. Replacement and the retained max-rule behaviour: tests/test_wave3d_mcs_rebaseline.py")
def test_the_literal_criterion_at_least_one_minus_alpha_of_500_replications_is_not_met_by_T_R(mcs_tr):
    blocks = [sum(mcs_tr[i:i + 500]) for i in range(0, 3000, 500)]
    assert blocks == [432, 430, 441, 434, 452, 449] and sum(b >= 450 for b in blocks) == 1        # only 1 of 6 independent 500-replication blocks reach 450 = 0.9 * 500


@pytest.mark.xfail(strict=True, reason="OWNER QUESTION (P28.4.01, round 2): with the verifier's own seeds (n=250, m=5, 3000 replications, B=299) the T_R rate is 0.8793, Wilson 95% [0.867, 0.891]; the row text requires at least 1 - alpha = 0.90")
def test_pin_T_R_rate_is_at_least_one_minus_alpha(mcs_tr):
    assert sum(mcs_tr) / len(mcs_tr) >= 0.90


def test_T_max_meets_one_minus_alpha_and_a_tolerance_statement_for_T_R_holds():
    hits = _mcs_size("T_max", R=1500)
    assert sum(hits) / 1500 >= 0.90                                                               # T_max 0.936 over 3000 in the verifier's run
    tr = _mcs_size("T_R", R=1500, off=123000)
    assert P.wilson(sum(tr), 1500)[0] >= 0.85                                                     # tolerance statement an owner could approve: T_R finite-sample size >= 0.85 (asymptotic guarantee only)


def test_mcs_power_planted_margin_is_eliminated_and_order_is_deterministic():
    rng = np.random.default_rng(31)
    out = 0
    for r in range(60):
        L = rng.standard_normal((250, 4)) ** 2
        L[:, -1] += 1.0
        res = mc.model_confidence_set(L, 0.10, "T_R", 199, seed=r)
        out += "model_3" not in res["members"]
        assert res == mc.model_confidence_set(L, 0.10, "T_R", 199, seed=r)
    assert out / 60 > 0.7


# ------------------------------------------------------------------------------------------------------------ (4) P28.5.02 coverage re-run
SAVED = {(100, 0.9): {"iid": 0.343, "circular": 0.657, "stationary": 0.647}, (500, 0.9): {"iid": 0.370, "circular": 0.870, "stationary": 0.853}, (500, 0.5): {"iid": 0.730, "circular": 0.925, "stationary": 0.902}}


@pytest.mark.parametrize("n,rho", list(SAVED))
def test_bootstrap_coverage_rerun_matches_the_saved_report_within_monte_carlo_error(n, rho):
    Rr = 300
    for meth, saved in SAVED[(n, rho)].items():
        k = 0
        for r in range(Rr):
            rng = np.random.default_rng(31337 + 1000 * r + n + int(rho * 10))
            x = _ar1(rng, n, rho)
            res = dr.dependent_interval(x, "mean", meth, 0.95, n_boot=199, seed=int(rng.integers(0, 2 ** 31 - 1)), guard_iid=False)
            k += res["lower"] <= 0.0 <= res["upper"]
        se = np.sqrt(saved * (1 - saved) / 400 + (k / Rr) * (1 - k / Rr) / Rr)
        assert abs(k / Rr - saved) < 3 * se + 0.02, (n, rho, meth, k / Rr, saved)


def test_iid_undercovers_at_high_rho_and_block_methods_improve_but_stay_below_nominal():
    n, rho, Rr = 500, 0.9, 200
    cov = {m: 0 for m in ("iid", "circular", "stationary")}
    for r in range(Rr):
        rng = np.random.default_rng(555 + r)
        x = _ar1(rng, n, rho)
        for m in cov:
            res = dr.dependent_interval(x, "mean", m, 0.95, n_boot=199, seed=r, guard_iid=False)
            cov[m] += res["lower"] <= 0.0 <= res["upper"]
    assert cov["iid"] / Rr < 0.5 and cov["circular"] / Rr - cov["iid"] / Rr > 0.3 and cov["stationary"] / Rr < 0.93


def test_optimal_block_length_close_to_the_politis_white_ar1_formula():
    from src.probability import resampling as rs

    rng = np.random.default_rng(2)
    est = np.mean([rs.optimal_block_length(_ar1(rng, 2000, 0.5), "stationary") for _ in range(25)])
    assert est == pytest.approx(dr.politis_white_ar1(0.5, 2000, "stationary"), rel=0.35)


# ------------------------------------------------------------------------------------------------------------ P26.00.04 coverage under AR(1) phi = 0.5
def test_hac_interval_improves_on_iid_but_does_not_reach_nominal_at_phi_half():
    n, Rr, k, ki = 250, 600, 0, 0
    for r in range(Rr):
        x = _ar1(np.random.default_rng(9000 + r), n, 0.5)
        h = ia.series_interval(x, "mean", "hac")
        k += h["lower"] <= 0 <= h["upper"]
        ki += abs(x.mean()) <= 1.969 * x.std(ddof=1) / np.sqrt(n)
    assert (k, ki) == (541, 445)                                                                # HAC 0.9017 [0.875, 0.923]; iid t 0.7417: the 'covers within the Monte Carlo tolerance' wording is not met (0.95 is outside the HAC interval)
    assert P.wilson(k, Rr)[1] < 0.95 and ki / Rr < 0.8


# ------------------------------------------------------------------------------------------------------------ (5) multiple-testing front door, own generator
def _fdr_runs(rho, pi1, R=400, m=60, mu=3.0, alpha=0.1, seed=99):
    rng = np.random.default_rng(seed)
    k = int(round(pi1 * m))
    truth = np.zeros(m, bool)
    truth[:k] = True
    out = {"storey_default": [], "storey_lam05_own": [], "bh": []}
    for _ in range(R):
        z = np.sqrt(rho) * rng.standard_normal() + np.sqrt(1 - rho) * rng.standard_normal(m) + mu * truth
        p = stats.norm.sf(z)
        for name, rej in (("storey_default", np.asarray(tf.multiple_testing("storey", p=p.tolist(), alpha=alpha).rejected)), ("storey_lam05_own", my_storey_q(p, 0.5)[0] <= alpha), ("bh", np.asarray(tf.multiple_testing("bh", p=p.tolist(), alpha=alpha).rejected))):
            out[name].append((rej & ~truth).sum() / max(rej.sum(), 1))
    return {k_: (float(np.mean(v)), float(np.std(v) / np.sqrt(R))) for k_, v in out.items()}


def test_storey_inflates_fdr_under_equicorrelation_and_bh_does_not_own_implementation_and_generator():
    d = _fdr_runs(0.5, 0.2)
    assert d["bh"][0] <= 0.10                                                                      # BH under PRDS (equicorrelated one-sided Gaussians)
    assert d["storey_default"][0] > 0.2                                                            # repo default lambda rule: 0.314 in the report; mine 0.2-0.4
    assert d["storey_lam05_own"][0] > 0.10 + 3 * d["storey_lam05_own"][1]                          # my textbook lambda = 0.5 Storey is liberal too (about 0.18), so the finding is not an artefact of the repo's pi0 rule
    ind = _fdr_runs(0.0, 0.2, R=300)
    assert ind["bh"][0] <= 0.10 and ind["storey_lam05_own"][0] < 0.14


def test_front_door_bh_by_holm_equal_the_underlying_p_adjust_and_stated_assumptions():
    from src.stats import inference as si

    p = np.random.default_rng(4).random(40) ** 3
    for m in ("bonferroni", "holm", "hochberg", "bh", "by"):
        assert np.allclose(tf.multiple_testing(m, p=p.tolist()).adjusted_p, si.p_adjust(p, m), atol=1e-14)
    assert "arbitrary" in tf.multiple_testing("by", p=p.tolist()).dependence_assumption
    assert "PRDS" in tf.multiple_testing("bh", p=p.tolist()).dependence_assumption and "arbitrary" in tf.multiple_testing("e_bh", e=[3.0, 1.0, 0.1]).dependence_assumption
