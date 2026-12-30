"""Independent verification (Wave 3t) of the P26.00.04 coverage criterion: AR(1) phi = 0.5, i.i.d. interval undercovers, HAC / block interval 'covers within the Monte Carlo tolerance (documented simulation)'.

The row leaves 'Monte Carlo tolerance' UNDEFINED. No tolerance is invented here. The numbers are asserted as measured (with Wilson 95% intervals), and the literal reading 'the nominal level 0.95 lies inside the Wilson interval
of the simulated coverage' (i.e. the shortfall is not distinguishable from simulation error, the narrowest meaning of a tolerance that depends only on the simulation itself) is pinned as pass or strict xfail per cell.
Own seeds (31e6 + ...), 2000 replications, innovations N(0,1), burn-in 200, level 0.95. Simulation recovery under an assumed generator, not empirical evidence.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import stats
from scipy.signal import lfilter
import pytest

from src.validation import inference_adapter as ia

R = 2000


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _cover(phi, n, base, which):
    k = 0
    for r in range(R):
        e = np.random.default_rng(base + r).standard_normal(n + 200)
        x = lfilter([1.0], [1.0, -phi], e)[200:]
        if which == "iid":
            k += abs(x.mean()) <= stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / math.sqrt(n)
        elif which == "hac_plain":
            q = ia.series_interval(x, "mean", "hac", prewhiten=False); k += q["lower"] <= 0 <= q["upper"]
        elif which == "hac":
            q = ia.series_interval(x, "mean", "hac"); k += q["lower"] <= 0 <= q["upper"]
        else:
            q = ia.series_interval(x, "mean", "stationary", n_boot=399, seed=r); k += q["lower"] <= 0 <= q["upper"]
    return k


def test_iid_interval_undercovers_badly_at_phi_half_in_every_cell():
    for n in (100, 250, 1000):
        k = _cover(0.5, n, 31_400_000 + n, "iid")
        assert wilson(k, R)[1] < 0.80                       # measured 0.74-0.75


def test_prewhitened_hac_beats_plain_hac_and_the_bootstrap_at_phi_half_n250():
    ks = {w: _cover(0.5, 250, 31_400_250, w) for w in ("hac", "hac_plain", "stationary")}
    assert ks["hac"] > ks["hac_plain"] and ks["hac"] > ks["stationary"]


def test_prewhitened_hac_at_phi_half_n1000_has_the_nominal_level_inside_its_wilson_interval():
    k = _cover(0.5, 1000, 31_400_000 + 1000, "hac")
    lo, hi = wilson(k, R)
    assert lo <= 0.95 <= hi                                  # measured 0.950 in the main study (own seeds 31.0e6+)


@pytest.mark.xfail(strict=True, reason="CRITERION NOT DEMONSTRATED (P26.00.04): prewhitened HAC at AR(1) phi = 0.5, n = 250: measured 0.931 (Wilson 0.920-0.942, 2000 reps, own seeds) against nominal 0.95: the nominal level is outside the interval, "
                                       "a shortfall of 1.9 points (about 3.5 Monte Carlo SE). The row's 'Monte Carlo tolerance' is undefined; under the narrowest simulation-only reading the criterion is not met at n = 250.")
def test_prewhitened_hac_at_phi_half_n250_has_the_nominal_level_inside_its_wilson_interval():
    k = _cover(0.5, 250, 31_400_000 + 250, "hac")
    lo, hi = wilson(k, R)
    assert lo <= 0.95 <= hi


@pytest.mark.xfail(strict=True, reason="CRITERION NOT DEMONSTRATED (P26.00.04): the stationary-bootstrap interval at phi = 0.5, n = 250 covers 0.892 (Wilson 0.878-0.905) and 0.923 at n = 1000 (0.911-0.934); nominal 0.95 is outside both.")
def test_stationary_bootstrap_at_phi_half_n1000_has_the_nominal_level_inside_its_wilson_interval():
    k = _cover(0.5, 1000, 31_400_000 + 1000, "stationary")
    lo, hi = wilson(k, R)
    assert lo <= 0.95 <= hi


def test_failure_cases_are_measured_not_hidden_phi_08_short_sample_and_negative_ar():
    """FACT, asserted as measured: strong persistence and short samples undercover even after prewhitening (phi 0.8, n 100: 0.915); plain HAC at phi 0.8 n 100 is 0.76 and the bootstrap 0.79; at phi -0.5 plain HAC OVERcovers (0.96-0.97)."""
    k = _cover(0.8, 100, 31_500_000, "hac")
    assert wilson(k, R)[1] < 0.95 and k / R > 0.89
    k = _cover(0.8, 100, 31_500_000, "hac_plain")
    assert k / R < 0.80
    k = _cover(-0.5, 250, 31_600_000, "hac_plain")
    assert wilson(k, R)[0] > 0.95
