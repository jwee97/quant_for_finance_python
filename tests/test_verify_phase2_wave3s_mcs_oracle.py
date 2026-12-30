"""Independent verification (Wave 3s) of P28.4.01: hand-coded loop oracle of the Hansen-Lunde-Nason MCS algorithm fed with the SAME bootstrap draws as the implementation.
Synthetic data only; simulation recovery, not empirical evidence."""
import numpy as np
import pytest

from src.validation import multiple_testing as mt
from src.validation.model_confidence_set import model_confidence_set, automatic_block


def oracle(L, boot, alpha, stat):
    """Pure-python HLN: returns (members, order, step pvalues, mcs p-values)."""
    B, m = boot.shape
    dbar = L.mean(axis=0)
    alive = list(range(m))
    order, pv, running, mcsp = [], [], 0.0, [1.0] * m
    while len(alive) > 1:
        if stat == "T_R":
            t = {}
            tt = [0.0] * B
            for i in alive:
                for j in alive:
                    if i == j:
                        continue
                    d = dbar[i] - dbar[j]
                    v = sum(((boot[b, i] - boot[b, j]) - d) ** 2 for b in range(B)) / B
                    t[(i, j)] = d / v ** 0.5
                    for b in range(B):
                        tt[b] = max(tt[b], abs((boot[b, i] - boot[b, j]) - d) / v ** 0.5)
            T = max(abs(x) for x in t.values())
            e = max(alive, key=lambda i: (max(t[(i, j)] for j in alive if j != i), -i))
        else:
            k = len(alive)
            di = {i: sum(dbar[i] - dbar[j] for j in alive) / k for i in alive}
            tt = [-1e300] * B
            t = {}
            for i in alive:
                bi = [sum(boot[b, i] - boot[b, j] for j in alive) / k for b in range(B)]
                v = sum((bi[b] - di[i]) ** 2 for b in range(B)) / B
                t[i] = di[i] / v ** 0.5
                for b in range(B):
                    tt[b] = max(tt[b], (bi[b] - di[i]) / v ** 0.5)
            T = max(t.values())
            e = max(alive, key=lambda i: (t[i], -i))
        p = sum(1 for x in tt if x > T) / B
        running = max(running, p)
        if p >= alpha:
            pv.append(p)
            break
        pv.append(p)
        mcsp[e] = running
        order.append(e)
        alive.remove(e)
    for i in alive:
        mcsp[i] = 1.0 if len(alive) == 1 else running
    return alive, order, pv, mcsp


@pytest.mark.parametrize("stat", ["T_R", "T_max"])
@pytest.mark.parametrize("seed,shifts", [(1, [0, 0, 0.0]), (2, [0, 0.5, 1.5]), (3, [0, 0.2, 0.4, 2.0]), (4, [0, 0, 3.0, 3.1]), (5, [0, 1.0])])
def test_implementation_equals_hand_coded_oracle(stat, seed, shifts):
    rng = np.random.default_rng(777_123 + seed)
    n = 60
    L = rng.standard_normal((n, len(shifts))) ** 2 + np.array(shifts)
    alpha, B, block = 0.10, 199, 3.0
    boot = mt.bootstrap_means(L, B, block, 11)
    r = model_confidence_set(L, alpha, stat, B, mean_block=block, seed=11)
    alive, order, pv, mcsp = oracle(L, boot, alpha, stat)
    assert r["members"] == [f"model_{i}" for i in alive]
    assert r["eliminated_order"] == [f"model_{i}" for i in order]
    np.testing.assert_allclose([s["p_value"] for s in r["steps"]], pv, atol=1e-12)
    np.testing.assert_allclose([r["mcs_pvalues"][f"model_{i}"] for i in range(len(shifts))], mcsp, atol=1e-12)


def test_pvalue_monotonisation_running_max():
    rng = np.random.default_rng(31)
    L = rng.standard_normal((80, 6)) ** 2 + np.array([0, 0.1, 0.3, 0.6, 1.0, 1.5])
    r = model_confidence_set(L, 0.10, "T_R", 299, mean_block=2.0, seed=3)
    ps = [r["mcs_pvalues"][x] for x in r["eliminated_order"]]
    assert ps == sorted(ps)                                  # nondecreasing along the elimination order
    assert all(r["mcs_pvalues"][x] >= 0.10 for x in r["members"])
    assert all(r["mcs_pvalues"][x] < 0.10 for x in r["eliminated_order"])


def test_exactly_identical_models_all_retained_and_deterministic():
    x = np.random.default_rng(5).standard_normal((100, 1)) ** 2
    L = np.repeat(x, 4, axis=1)
    a = model_confidence_set(L, 0.10, "T_R", 199, seed=1)
    assert len(a["members"]) == 4
    assert a == model_confidence_set(L, 0.10, "T_R", 199, seed=1)


def test_determinism_given_seed_and_difference_across_seed():
    L = np.random.default_rng(6).standard_normal((120, 5)) ** 2 + np.array([0, 0, 0.2, 0.5, 1.0])
    a = model_confidence_set(L, 0.10, "T_max", 199, seed=9)
    assert a == model_confidence_set(L, 0.10, "T_max", 199, seed=9)
    b = model_confidence_set(L, 0.10, "T_max", 199, seed=10)
    assert b["seed"] == 10 and a["seed"] == 9                 # the seed is recorded; the bootstrap variance (hence the statistic) depends on it
    assert a["steps"][0]["statistic"] != b["steps"][0]["statistic"]


def test_reuse_of_bootstrap_means_kernel():
    """Reuse criterion: the implementation's draws are exactly validation.multiple_testing.bootstrap_means (same seed, same block): the oracle fed with them reproduces the step p-values (above), and the
    automatic block is the median of probability.resampling.optimal_block_length over the demeaned columns."""
    from src.probability import resampling as rs
    L = np.random.default_rng(8).standard_normal((200, 4)) ** 2
    dev = L - L.mean(axis=1, keepdims=True)
    lens = [rs.optimal_block_length(dev[:, i], kind="stationary") for i in range(4)]
    assert automatic_block(L, "median") == pytest.approx(float(np.median(lens)))
    assert automatic_block(L, "max") == pytest.approx(float(max(lens)))


# ------------------------------------------------------------------------------------------------------------------ size, own seeds (Wave 3s)
def _size(m, statistic, R, n=250, seed0=91_400_000, B=999, rule="median"):
    k = 0
    for i in range(R):
        rng = np.random.default_rng(seed0 + i)
        L = rng.standard_normal((n, m)) ** 2
        k += len(model_confidence_set(L, 0.10, statistic, B, seed=int(rng.integers(0, 2 ** 31 - 1)), block_rule=rule)["members"]) == m
    return k


def _wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def test_identical_models_in_the_literal_500_replications_exactly_identical_columns_always_contained():
    for i in range(500):
        rng = np.random.default_rng(92_600_000 + i)
        c = rng.standard_normal((250, 1)) ** 2
        r = model_confidence_set(np.repeat(c, 5, axis=1), 0.10, "T_R", 99, seed=i)
        assert len(r["members"]) == 5


def test_T_R_size_is_in_a_sane_band_in_500_replications():
    """500-replication blocks as the row words it (equal-expected-loss models, chi-square(1) losses, n = 250, m = 5, B = 999): sanity band only; the criterion judgement is in the xfail pin below and in
    the verifier's 3000-4000-replication runs (tracking/updates/verify_phase2_wave3s.json)."""
    kr = _size(5, "T_R", 500, seed0=91_100_000)
    assert 0.80 <= kr / 500 <= 0.97


@pytest.mark.xfail(strict=True, reason="CRITERION NOT MET (P28.4.01, Wave 3s): 'MCS contains all models in at least 1-alpha' for equal-expected-loss models. Verifier's own seeds, B = 999, n = 250, alpha = 0.10, chi-square(1) losses, T_R (= T_max when m = 2): m = 2: 0.886 Wilson [0.874, 0.897] (3000 reps, upper bound below 0.90); "
                          "m = 5: 0.8955 [0.886, 0.905] (4000 reps); n = 1000, m = 5: 0.8943 [0.883, 0.905] (3000); m = 10: 0.8947; m = 20: 0.8893; squared AR(1) rho = 0.5: 0.825")
def test_pin_T_R_at_m2_is_at_least_one_minus_alpha_by_the_literal_point_criterion():
    R = 2000
    k = _size(2, "T_R", R)
    assert _wilson(k, R)[1] >= 0.90 and k / R >= 0.90
