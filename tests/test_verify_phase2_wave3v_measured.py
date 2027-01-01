"""Independent verification (Wave 3v): fresh Monte Carlo cells for P26.00.04 (interval coverage incl. robustness) and P28.4.01 (MCS keep-rate under both readings of the block criterion). Simulation recovery under assumed
generators; not empirical evidence. Verifier's own seeds: 100e6-180e6, 300e6-400e6 and 451e6 (disjoint from 31.4e6, 44e6, 49e6, 51e6, 53e6, 57e6, 59e6, 60e6, 62-67e6, 71-77e6, 85e6, 92e6).

PREDECLARED BEFORE ANY NUMBER WAS MEASURED (the rows leave the tolerance undefined; nothing is invented beyond this):
  * a coverage cell PASSES iff the nominal level lies inside the Wilson 95% interval of the simulated coverage over at least 2000 replications (at least 10000 for the prewhitened HAC n = 100 cell);
  * an MCS keep-rate cell (identical models, alpha 0.10, B = 499) PASSES iff the WHOLE Wilson 95% interval is not below 0.90 (upper bound >= 0.90) over at least 3000 replications (4000 used);
  * numbers are reported whatever they are. Generators: AR(1) x_t = phi x_{t-1} + e_t; MA(1); ARMA(1,1) with theta 0.4; t(5) innovations standardised to unit variance; GARCH(1,1) innovations (omega 0.05, alpha 0.10, beta 0.85)
    feeding an AR(1); burn-in 300. MCS losses: independent chi-square(1) per model.
Cells that fail are pinned as strict xfail (they fail under --runxfail with the measured numbers in the reason)."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.signal import lfilter

from src.validation import inference_adapter as ia
from src.validation.dm_tests import InferenceError
from src.validation.model_confidence_set import model_confidence_set as mcs


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def gen(kind, phi, n, rng):
    N = n + 300
    if kind == "ar":
        x = lfilter([1], [1, -phi], rng.standard_normal(N))
    elif kind == "ma":
        x = lfilter([1, phi], [1], rng.standard_normal(N))
    elif kind == "arma":
        x = lfilter([1, 0.4], [1, -phi], rng.standard_normal(N))
    elif kind == "t5":
        x = lfilter([1], [1, -phi], rng.standard_t(5, N) / math.sqrt(5 / 3))
    else:
        z = rng.standard_normal(N)
        e = np.empty(N)
        h = 1.0
        for t in range(N):
            e[t] = math.sqrt(h) * z[t]
            h = 0.05 + 0.10 * e[t] ** 2 + 0.85 * h
        x = lfilter([1], [1, -phi], e)
    return x[300:]


def cover(kind, phi, n, level, R, seed0, method="hac", n_boot=399):
    k = 0
    for r in range(R):
        x = gen(kind, phi, n, np.random.default_rng(seed0 + r))
        q = ia.series_interval(x, "mean", "hac", level) if method == "hac" else ia.series_interval(x, "mean", method, level, n_boot=n_boot, seed=r)
        k += q["lower"] <= 0 <= q["upper"]
    return k


def inside(k, R, level=0.95):
    lo, hi = wilson(k, R)
    return lo <= level <= hi


# ----------------------------------------------------------------------------- P26.00.04: the literal AR(1) phi = 0.5 cell and the grid
def test_prewhitened_hac_at_phi_half_n100_inside_wilson_over_10000_fresh_replications():
    assert inside(cover("ar", 0.5, 100, 0.95, 10_000, 102_000_000), 10_000)                  # measured 0.9473 [0.9427, 0.9515]


@pytest.mark.parametrize("phi,n,seed", [(0.5, 50, 101_000_000), (0.5, 1000, 104_000_000), (0.8, 100, 106_000_000), (0.8, 1000, 108_000_000), (0.0, 100, 110_000_000), (0.0, 250, 111_000_000), (-0.5, 100, 114_000_000), (-0.5, 1000, 116_000_000)])
def test_grid_cells_2000_replications_inside_wilson(phi, n, seed):
    k = cover("ar", phi, n, 0.95, 2000, seed)
    assert inside(k, 2000), (phi, n, k / 2000)


def test_iid_interval_at_phi_half_n250_undercovers_on_fresh_seeds():
    k = 0
    for r in range(2000):
        x = gen("ar", 0.5, 250, np.random.default_rng(130_000_000 + r))
        k += abs(x.mean()) <= 1.969 * x.std(ddof=1) / math.sqrt(250)
    assert wilson(k, 2000)[1] < 0.80                                      # measured about 0.75


@pytest.mark.xfail(strict=True, reason="SUPPLEMENTARY CELL NOT MET (P26.00.04, Wave 3v): prewhitened HAC, AR(1) phi = 0.5, n = 250, 10000 fresh replications (seeds 451e6+): 0.9455, Wilson [0.9409, 0.9498]: 0.95 is outside by 0.0002. "
                                       "At 2000 replications the same DGP on other seeds gives 0.9535 (inside), and the implementer's 10000 is 0.9498; the Wave 3t verifier's seeds gave 0.9385 (2000). The true level is about 0.946-0.950, i.e. within about half a point of nominal.")
def test_prewhitened_hac_at_phi_half_n250_inside_wilson_over_10000_replications():
    assert inside(cover("ar", 0.5, 250, 0.95, 10_000, 451_000_000), 10_000)


@pytest.mark.parametrize("level,phi,n,seed", [(0.90, 0.5, 100, 151_000_000), (0.90, 0.8, 100, 152_000_000), (0.99, 0.5, 100, 155_000_000), (0.99, 0.8, 250, 158_000_000)])
def test_other_levels_inside_wilson(level, phi, n, seed):
    assert inside(cover("ar", phi, n, level, 2000, seed), 2000, level)


@pytest.mark.parametrize("kind,phi,n,seed", [("garch", 0.5, 100, 167_000_000), ("garch", 0.5, 250, 168_000_000), ("t5", 0.5, 100, 169_000_000), ("t5", 0.8, 100, 171_000_000), ("t5", 0.8, 250, 172_000_000)])
def test_non_gaussian_innovations_inside_wilson(kind, phi, n, seed):
    assert inside(cover(kind, phi, n, 0.95, 2000, seed), 2000)


@pytest.mark.parametrize("n,phi,seed", [(40, 0.5, 173_000_000), (40, 0.8, 174_000_000), (2000, 0.5, 175_000_000), (2000, 0.8, 176_000_000), (5000, 0.5, 177_000_000), (5000, 0.8, 178_000_000)])
def test_sample_sizes_outside_the_fitted_range_inside_wilson(n, phi, seed):
    assert inside(cover("ar", phi, n, 0.95, 2000, seed), 2000), (n, phi)


def test_n_below_thirty_is_a_typed_refusal_not_an_interval():
    with pytest.raises(InferenceError):
        ia.series_interval(gen("ar", 0.5, 25, np.random.default_rng(1)), "mean", "hac")


@pytest.mark.parametrize("kind,phi,seed", [("ma", 0.5, 159_000_000), ("ma", 0.9, 161_000_000), ("arma", 0.5, 163_000_000), ("arma", 0.8, 165_000_000)])
def test_FACT_non_AR1_dependence_is_OVER_covered_the_fitted_constants_are_conservative_there(kind, phi, seed):
    """FACT (measured, n = 100, 2000 reps each): MA(1) theta 0.5 / 0.9: 0.980 / 0.9885; ARMA(1,1) phi 0.5 / 0.8 theta 0.4: 0.9845 / 0.9895. The AR(1) fit of the prewhitening step misreads MA structure as persistence and the effective df shrinks: the
    interval is too wide (conservative), never too narrow, here. Nominal coverage is NOT obtained outside AR(1)-like dependence; the effective-df constants were fitted on AR(1) only."""
    k = cover(kind, phi, 100, 0.95, 2000, seed)
    assert wilson(k, 2000)[0] > 0.95


# ----------------------------------------------------------------------------- block bootstrap intervals
@pytest.mark.xfail(strict=True, reason="CRITERION NOT MET for the BLOCK interval (P26.00.04, Wave 3v): studentised stationary bootstrap, AR(1) phi = 0.8, n = 100, 2000 reps, B = 399 (seeds 352e6+): 0.939 Wilson [0.9276, 0.9487]; "
                                       "phi = 0.5 n = 100: 0.9425 (inside), phi 0.5 n = 250: 0.944 (inside). The percentile stationary interval: phi 0.5 n = 100 0.865 (Wilson upper 0.879).")
def test_studentised_bootstrap_at_phi_08_n100_inside_wilson():
    assert inside(cover("ar", 0.8, 100, 0.95, 2000, 352_000_000, "studentised"), 2000)


@pytest.mark.xfail(strict=True, reason="CRITERION NOT MET for the percentile BLOCK interval (P26.00.04, Wave 3v): stationary bootstrap percentile interval, phi = 0.5, n = 100, 2000 reps, B = 399: 0.865, Wilson [0.8493, 0.8793]. "
                                       "The interval now carries a label that says so (tested in the hostile file); the label is honest, the coverage is not nominal.")
def test_percentile_stationary_bootstrap_at_phi_half_n100_inside_wilson():
    assert inside(cover("ar", 0.5, 100, 0.95, 2000, 354_000_000, "stationary"), 2000)


# ----------------------------------------------------------------------------- P28.4.01: keep-rate under the default procedure and under block_rule = 'median'
def keep(stat, m, n, R, seed0, rule="auto"):
    k = 0
    for r in range(R):
        L = np.random.default_rng(seed0 + r).standard_normal((n, m)) ** 2
        k += len(mcs(L, 0.10, stat, 499, seed=r, block_rule=rule)["members"]) == m
    return k


@pytest.mark.parametrize("stat,m,n,seed", [("T_R", 3, 100, 304_000_000), ("T_R", 5, 250, 308_000_000), ("T_max", 3, 250, 314_000_000)])
def test_default_keep_rate_whole_wilson_interval_not_below_nominal(stat, m, n, seed):
    assert wilson(keep(stat, m, n, 4000, seed), 4000)[1] >= 0.90


@pytest.mark.xfail(strict=True, reason="SIZE CRITERION NOT MET (P28.4.01, Wave 3v): default procedure, identical chi-square(1) losses, T_R, m = 5, n = 500, 4000 reps, B = 499, alpha 0.10 (seeds 309e6+): keep-rate 0.8902, Wilson [0.8802, 0.8996]: the whole interval is below 0.90.")
def test_default_T_R_m5_n500_keep_rate_is_not_below_nominal():
    assert wilson(keep("T_R", 5, 500, 4000, 309_000_000), 4000)[1] >= 0.90


@pytest.mark.xfail(strict=True, reason="SIZE CRITERION NOT MET (P28.4.01, Wave 3v): default procedure, T_max with m = 2 models (algebraically T_R), n = 250, 4000 reps, B = 499 (seeds 311e6+): keep-rate 0.8895, Wilson [0.8794, 0.8988]: the whole interval is below 0.90.")
def test_default_T_max_m2_n250_keep_rate_is_not_below_nominal():
    assert wilson(keep("T_max", 2, 250, 4000, 311_000_000), 4000)[1] >= 0.90


@pytest.mark.parametrize("stat,m,n,seed", [("T_R", 5, 500, 409_000_000), ("T_max", 2, 250, 411_000_000)])
def test_the_literal_block_reading_block_rule_median_passes_the_cells_the_default_fails_on_the_same_kind_of_fresh_seeds(stat, m, n, seed):
    """Measured on own seeds (4000 reps, B = 499): block_rule='median' T_R m5 n500 0.9025 [0.8929, 0.9113]; T_max m2 n250 0.8965 [0.8867, 0.9056]. The whole 18-cell grid under 'median' passes the predeclared reading on these seeds
    (0.8918 to 0.9515), and a 10000-replication check of the implementer's failing cell gives 0.8971 [0.891, 0.9029] under 'median' and 0.9025 [0.8965, 0.9082] under the default: the implementer's 'the literal block criterion and the size criterion
    are incompatible' is NOT supported: 'median' satisfies both literal criteria on these seeds."""
    assert wilson(keep(stat, m, n, 4000, seed, "median"), 4000)[1] >= 0.90
