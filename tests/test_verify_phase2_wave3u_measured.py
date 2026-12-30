"""Independent verification (Wave 3u): fresh Monte Carlo cells for P26.00.04 (interval coverage) and P28.4.01 (MCS size), with the verifier's own seeds. Simulation recovery under assumed generators; not empirical evidence.

PREDECLARED BEFORE ANY NUMBER WAS MEASURED (the rows leave the tolerance undefined; none is invented here beyond what is written below):
  * coverage of a 0.95 interval PASSES iff 0.95 lies inside the Wilson 95% interval of the simulated coverage over at least 2000 replications (fresh seeds 62e6-63e6, supplementary 67e6);
  * MCS keep-rate (all identical models inside the set, alpha 0.10) PASSES iff the WHOLE Wilson 95% interval is not below 0.90 (upper bound >= 0.90) over at least 3000 replications (fresh seeds 64e6-66e6);
  * the numbers are reported whatever they are. AR(1): x_t = phi x_{t-1} + e_t, e ~ N(0,1), burn-in 200, true mean 0. MCS losses: independent chi-square(1) per model (iid), or the square of an AR(1) (dependent).
Cells that fail are pinned as strict xfail (they fail under --runxfail with the measured numbers in the reason)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats
from scipy.signal import lfilter

from src.validation import inference_adapter as ia
from src.validation.model_confidence_set import model_confidence_set as mcs


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _x(phi, n, seed):
    return lfilter([1.0], [1.0, -phi], np.random.default_rng(seed).standard_normal(n + 200))[200:]


def _coverage(which, phi, n, R, base):
    k = 0
    for r in range(R):
        x = _x(phi, n, base + r)
        if which == "iid":
            k += abs(x.mean()) <= stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
        else:
            q = ia.series_interval(x, "mean", "hac") if which == "hac" else ia.series_interval(x, "mean", "stationary", n_boot=399, seed=r)
            k += q["lower"] <= 0 <= q["upper"]
    return k


def _keep(statistic, m, n, R, base, rho=0.0):
    k = 0
    for r in range(R):
        rng = np.random.default_rng(base + r)
        L = rng.standard_normal((n, m)) ** 2 if rho == 0 else lfilter([1.0], [1.0, -rho], rng.standard_normal((n + 200, m)), axis=0)[200:] ** 2
        k += len(mcs(L, 0.10, statistic, 499, seed=r)["members"]) == m
    return k


def test_iid_interval_undercovers_at_phi_half_on_fresh_seeds():
    k = _coverage("iid", 0.5, 250, 2000, 62_700_000)
    assert wilson(k, 2000)[1] < 0.80                               # measured band 0.74-0.76 (previous verifier and implementer agree)


@pytest.mark.parametrize("n", [250, 1000])
def test_prewhitened_hac_at_phi_half_has_the_nominal_level_inside_its_wilson_interval(n):
    k = _coverage("hac", 0.5, n, 2000, 62_000_000 + 1_500_000 + n * 7)           # measured 0.9465 (n 250), 0.9460 (n 1000): Wilson [0.9358, 0.9555], [0.9352, 0.9551]
    lo, hi = wilson(k, 2000)
    assert lo <= 0.95 <= hi


@pytest.mark.xfail(strict=True, reason="CRITERION NOT MET (P26.00.04, Wave 3u): prewhitened HAC, AR(1) phi = 0.5, n = 100. 2000 reps (seeds 62.15e6+): 0.9405, Wilson upper 0.95005 (passes by 0.00005); 10000 reps (supplementary seeds 72.0e6+): 0.9421 "
                                       "[0.9374, 0.9465]: 0.95 is outside. Pooled over 12000 own replications 0.9418. Shortfall about 0.8 points.")
def test_prewhitened_hac_at_phi_half_n100_has_the_nominal_level_inside_its_wilson_interval_over_10000_replications():
    k = _coverage("hac", 0.5, 100, 10_000, 67_000_000 + 5_000_000 + 100 * 3)
    lo, hi = wilson(k, 10_000)
    assert lo <= 0.95 <= hi


@pytest.mark.xfail(strict=True, reason="CRITERION NOT MET for the BLOCK interval (P26.00.04, Wave 3u): stationary-bootstrap percentile interval, phi = 0.5, 2000 reps, B = 399: 0.855 / 0.9025 / 0.918 at n = 100 / 250 / 1000 "
                                       "(Wilson upper 0.870 / 0.915 / 0.929): 0.95 outside at every n; phi 0.8: 0.784 / 0.8545 / 0.9035.")
def test_stationary_bootstrap_at_phi_half_n1000_has_the_nominal_level_inside_its_wilson_interval():
    k = _coverage("boot", 0.5, 1000, 2000, 63_000_000 + 5 * 100_000 + 1000 * 7)
    lo, hi = wilson(k, 2000)
    assert lo <= 0.95 <= hi


def test_T_R_keep_rate_m5_n250_whole_wilson_interval_is_not_below_nominal_on_fresh_seeds():
    k = _keep("T_R", 5, 250, 4000, 64_000_000 + 5_000_000 + 250 * 5000)           # measured 0.891, Wilson [0.881, 0.9003]: passes by 0.0003 only; point estimate below 0.90
    assert wilson(k, 4000)[1] >= 0.90


@pytest.mark.xfail(strict=True, reason="SIZE CRITERION NOT MET (P28.4.01, Wave 3u): T_max, m = 2, n = 100, identical chi-square(1) losses, 4000 reps, B = 499, alpha 0.10: keep-rate 0.8875, Wilson [0.8773, 0.8969]: the whole interval is below 0.90. "
                                       "(Other T_max cells: m = 2 n = 250 0.8932, n = 500 0.8982; m = 3: 0.922 / 0.922 / 0.916; m = 5: 0.9565 / 0.9435.)")
def test_T_max_keep_rate_m2_n100_whole_wilson_interval_is_not_below_nominal():
    k = _keep("T_max", 2, 100, 4000, 64_000_000 + 2_000_000 + 100 * 5000 + 500_000)
    assert wilson(k, 4000)[1] >= 0.90


@pytest.mark.xfail(strict=True, reason="FINDING, not a literal criterion (P28.4.01, Wave 3u): serially dependent losses (square of AR(1) rho 0.5), m = 3, n = 250: T_R keep-rate 0.8463 (Wilson [0.833, 0.859], 3000 reps); n = 100: 0.807, n = 500: 0.861; "
                                       "T_max 0.877 / 0.887 / 0.892. The row's size criterion is stated for identical models without a dependence clause, so this is a documented limitation, not a failed criterion.")
def test_T_R_keep_rate_under_dependent_losses_is_not_below_nominal():
    k = _keep("T_R", 3, 250, 3000, 66_000_000 + 250 * 5000, rho=0.5)
    assert wilson(k, 3000)[1] >= 0.90


def test_power_a_planted_larger_expected_loss_is_eliminated_with_the_reported_frequency():
    """Measured (1000 reps each, fresh seeds): m = 5, n = 250, margin 0.25 / 0.5 / 1.0: T_R 0.687 / 1.0 / 1.0, T_max 0.708 / 1.0 / 1.0; m = 2, n = 100, margin 0.25: 0.334 (T_R). Asserted here for the strong cells only."""
    hits = 0
    R = 300
    for r in range(R):
        L = np.random.default_rng(65_900_000 + r).standard_normal((250, 5)) ** 2
        L[:, -1] += 1.0
        hits += "model_4" not in mcs(L, 0.10, "T_R", 499, seed=r)["members"]
    assert hits / R >= 0.99
