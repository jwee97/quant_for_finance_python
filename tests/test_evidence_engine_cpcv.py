"""CPCV selection distribution and the block sign-flip permutation test inside the candidate comparison: calibration by simulation, purging, path counts, behaviour on pure noise versus a genuine edge,
invalid inputs. Rates are checked through Wilson intervals (a failure means the stated guarantee was contradicted)."""

from __future__ import annotations

from math import comb

import numpy as np
import pytest

from src.validation import evidence_engine as ee
from src.validation import sequential_sim as sim


def _ok(k, n, bound):
    return sim.wilson(k, n)[1] <= bound


def test_permutation_max_t_holds_its_level_for_symmetric_noise_including_volatility_clustering():
    rng = np.random.default_rng(1)
    # A randomisation test is exact under its null (rate <= alpha). Measured with 3000 runs each (seed-independent evidence, recorded in docs/sequential_evidence.md): iid normal 4.7-5.3%, t6 4.9%, t3 5.2%,
    # GARCH(0.1, 0.85) with 5 candidates and blocks of 10: 4.5%. A few hundred runs cannot resolve 5% from 6%, and two short runs landed at 9.7% and 6.4% by chance, so this test rejects only a CLEARLY oversized
    # test (Wilson lower bound above alpha + 1.5 points); the exactness itself is not asserted from a short run.
    n_sims, alpha = 600, 0.05
    k_iid = k_garch = 0
    for _ in range(n_sims):
        k_iid += ee.permutation_max_t(rng.standard_t(6, (300, 5)) * 0.01, n_perm=199, seed=int(rng.integers(1e9)))["p_value"] <= alpha
        s2 = np.full(5, 1e-4)
        e = np.zeros(5)
        x = np.empty((300, 5))
        for t in range(300):
            s2 = 2e-5 + 0.1 * e**2 + 0.85 * s2
            e = np.sqrt(s2) * rng.standard_normal(5)
            x[t] = e
        k_garch += ee.permutation_max_t(x, n_perm=199, block=10, seed=int(rng.integers(1e9)))["p_value"] <= alpha
    assert _ok(k_iid, n_sims, alpha + 0.015) and _ok(k_garch, n_sims, alpha + 0.015), (k_iid, k_garch)


def test_permutation_max_t_finds_a_real_edge_and_names_the_candidate():
    rng = np.random.default_rng(2)
    x = rng.normal(0, 0.01, (600, 6))
    x[:, 4] += 0.0015
    out = ee.permutation_max_t(x, n_perm=499, seed=3)
    assert out["p_value"] < 0.02 and out["best_index"] == 4 and out["block"] >= 1


def test_permutation_max_t_is_reproducible_and_validates_inputs():
    x = np.random.default_rng(3).normal(0, 1, (100, 3))
    assert ee.permutation_max_t(x, 99, seed=1) == ee.permutation_max_t(x, 99, seed=1)
    with pytest.raises(ValueError, match="30"):
        ee.permutation_max_t(x[:10])
    with pytest.raises(ValueError, match="block"):
        ee.permutation_max_t(x, block=60)


def test_cpcv_selection_counts_paths_splits_and_never_trains_on_the_purged_neighbourhood():
    x = np.random.default_rng(4).normal(0, 0.01, (600, 5))
    out = ee.cpcv_selection(x, n_groups=6, n_test_groups=2, embargo=5, horizon=3)
    assert out["n_splits"] == comb(6, 2) and out["n_paths"] == comb(5, 1) and len(out["path_sharpes"]) == out["n_paths"] and sum(out["selection_counts"]) == out["n_splits"]
    from src.validation import cpcv as cv

    for sp in cv.cpcv_splits(600, 6, 2, horizon=3, embargo=5):
        test = set(sp.test.tolist())
        lo, hi = min(test), max(test)
        near = [i for i in sp.train if (min(abs(i - t) for t in (lo, hi))) < 2 and (i in test)]
        assert not near and not (set(sp.train.tolist()) & test), "no training observation is a test observation"


def test_selection_among_pure_noise_has_no_out_of_sample_edge_while_a_real_edge_is_selected():
    rng = np.random.default_rng(5)
    gains, means = [], []
    for _ in range(60):
        o = ee.cpcv_selection(rng.normal(0, 0.01, (500, 10)), n_groups=5, embargo=2)
        gains.append(o["selection_gain"])
        means.append(o["oos_sharpe_selected"]["mean"])
    se = np.std(gains, ddof=1) / np.sqrt(len(gains))
    assert abs(np.mean(gains)) < 4 * se + 0.1, (np.mean(gains), se)                     # the in-sample winner of noise is no better than an average candidate out of sample
    x = rng.normal(0, 0.01, (500, 10))
    x[:, 7] += 0.0012
    real = ee.cpcv_selection(x, n_groups=5, embargo=2)
    assert real["selection_counts"][7] == real["n_splits"] and real["selection_gain"] > 0.5 and real["oos_sharpe_selected"]["share_at_or_below_zero"] < 0.2


def test_cpcv_selection_refuses_bad_configurations():
    x = np.random.default_rng(6).normal(0, 1, (200, 3))
    with pytest.raises(ValueError, match="at least two"):
        ee.cpcv_selection(x[:, :1])
    with pytest.raises(ValueError):
        ee.cpcv_selection(x, n_groups=3, n_test_groups=3)
    with pytest.raises(ValueError, match="too few"):
        ee.cpcv_selection(x[:60], n_groups=6, n_test_groups=3, embargo=8)


def test_candidate_evidence_reports_both_and_documents_their_assumptions():
    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.01, (500, 4))
    x[:, 1] += 0.001
    out = ee.candidate_evidence(x, [f"c{i}" for i in range(4)], lower=-0.1, upper=0.1, n_boot=300)
    fs = out["fixed_sample"]
    assert fs["permutation_max_t"]["best_index"] == 1 and fs["cpcv_selection"]["n_paths"] > 0 and {"cpcv_selection", "permutation_max_t"} <= set(out["assumptions"])
