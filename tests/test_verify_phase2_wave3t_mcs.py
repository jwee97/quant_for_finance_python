"""Independent verification (Wave 3t) of P28.4.01 against the LITERAL criterion: 'Size: identical models -> MCS contains all models in at least 1-alpha of 500 replications; power: a model with larger expected loss by a planted
margin is eliminated with frequency reported; elimination order deterministic given seed; ...'.

Predeclared before measuring (the row defines no tolerance and none is invented): the size reading used here is 'the Wilson 95% interval of the simulated keep-rate is not wholly below 1 - alpha = 0.90' (a size shortfall that
simulation error cannot explain fails); 3000 replications per cell, alpha = 0.10, B = 499, own seeds 73e6 + ..., i.i.d. chi-square(1) losses with identical expected loss. The literal '500 replications' has a Wilson half-width
of about 0.026 and cannot detect a size of 0.89; the 3000-replication cells are the evidence. Simulation recovery under an assumed generator, not empirical evidence."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.signal import lfilter

from src.validation import model_confidence_set as mc

R = 3000


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def _keep(n, m, stat="T_R", base=73_000_000, ar=False, reps=R):
    k = 0
    for r in range(reps):
        g = np.random.default_rng(base + r)
        if ar:
            L = lfilter([1.0], [1.0, -0.5], g.standard_normal((n + 100, m)), axis=0)[100:] ** 2 / 1.333
        else:
            L = g.standard_normal((n, m)) ** 2
        k += len(mc.model_confidence_set(L, 0.10, stat, 499, seed=r)["members"]) == m
    return k


@pytest.mark.xfail(strict=True, reason="SIZE CRITERION NOT MET (P28.4.01, Wave 3t, T_R default): m = 5, n = 250, identical chi-square(1) losses: keep-rate 0.884 (Wilson 0.872-0.895, 3000 reps): wholly below 0.90. m = 5, n = 100: 0.878 (0.866-0.890).")
def test_T_R_size_at_m5_n250_is_not_demonstrably_below_one_minus_alpha():
    assert wilson(_keep(250, 5), R)[1] >= 0.90


@pytest.mark.xfail(strict=True, reason="SIZE CRITERION NOT MET (P28.4.01, Wave 3t, T_R default): m = 2, n = 100: keep-rate 0.883 (Wilson 0.871-0.894, 3000 reps), wholly below 0.90.")
def test_T_R_size_at_m2_n100_is_not_demonstrably_below_one_minus_alpha():
    assert wilson(_keep(100, 2), R)[1] >= 0.90


def test_T_R_size_at_m3_n500_and_T_max_size_at_m3_n250_are_not_below_one_minus_alpha():
    assert wilson(_keep(500, 3, base=73_100_000), R)[1] >= 0.90                  # measured 0.898 (0.887-0.908)
    assert wilson(_keep(250, 3, "T_max", base=73_200_000), R)[0] >= 0.90        # measured 0.920 (0.910-0.929): T_max is conservative here


def test_T_R_size_under_serially_dependent_losses_is_far_below_nominal_a_reported_failure_case():
    """FACT, asserted as measured: iid-AR(0.5)-driven losses (equal expected loss), n = 250, m = 3: keep-rate 0.846 (0.833-0.858). The MCS bootstrap block rule does not repair serial dependence of this strength at this n."""
    k = _keep(250, 3, base=73_300_000, ar=True, reps=1500)
    assert wilson(k, 1500)[1] < 0.88


def test_power_a_planted_margin_is_eliminated_with_the_reported_frequency():
    """margin 1.0 on chi-square(1) losses (sd about 1.41), m = 3, n = 250, 600 reps: eliminated essentially always; margin 0.25 at n = 100 is eliminated only about 37 percent (measured 0.373, Wilson 0.349-0.398, 1500 reps)."""
    out = []
    for margin in (1.0, 0.25):
        k = 0
        for r in range(600):
            L = np.random.default_rng(74_000_000 + r).standard_normal((250 if margin == 1.0 else 100, 3)) ** 2
            L[:, 0] += margin
            k += "model_0" not in mc.model_confidence_set(L, 0.10, "T_R", 499, seed=r)["members"]
        out.append(k / 600)
    assert out[0] > 0.97 and 0.25 < out[1] < 0.55


def test_elimination_order_is_deterministic_given_the_seed_and_changes_the_bootstrap_when_the_seed_changes():
    rng = np.random.default_rng(75_000_000)
    L = rng.standard_normal((200, 5)) ** 2 + np.array([0.0, 0.2, 0.5, 1.0, 1.5])
    a = mc.model_confidence_set(L, 0.10, "T_R", 499, seed=3)
    b = mc.model_confidence_set(L, 0.10, "T_R", 499, seed=3)
    c = mc.model_confidence_set(L, 0.10, "T_R", 499, seed=4)
    assert a == b and a["eliminated_order"] == b["eliminated_order"]
    assert [s["p_value"] for s in a["steps"]] != [s["p_value"] for s in c["steps"]]


def test_the_500_replication_literal_run_on_the_replacement_generator_reaches_exactly_the_boundary_and_is_seed_dependent():
    """The Wave 3f replacement asserts keep == 450 of 500 (0.900) on its own seeds. On two OTHER seed sets the same generator and rule give a different count; the criterion's 'at least 1 - alpha of 500' therefore depends on the seed."""
    def keep(base):
        k = 0
        for i in range(500):
            g = np.random.default_rng(base + i)
            b = np.abs(g.standard_normal(300)) + 1
            L = np.column_stack([b + 0.1 * g.standard_normal(300) for _ in range(3)])
            k += len(mc.model_confidence_set(L, 0.10, "T_R", 199, seed=i)["members"]) == 3
        return k
    counts = [keep(61_000_000), keep(76_000_000), keep(77_000_000)]
    assert counts[0] == 450                                                        # the retired-test replacement's count, reproduced
    assert len(set(counts)) > 1 and min(counts) < 450                              # seed-dependent: some seed sets fall below 0.90
