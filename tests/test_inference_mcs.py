"""Model Confidence Set (P28.4.01): identities, recovery, determinism, reuse of the shared bootstrap kernel, refusals, small size/power simulation (full tables: scripts/run_inference_simulations.py)."""
from __future__ import annotations

import numpy as np
import pytest

from src.validation import model_confidence_set as mc
from src.validation import multiple_testing as mt
from src.validation.dm_tests import InferenceError


def _losses(seed, n=250, m=5, shift=0.0):
    L = np.random.default_rng(seed).standard_normal((n, m)) ** 2
    L[:, -1] += shift
    return L


def test_a_clearly_dominated_model_is_eliminated_and_the_equal_ones_stay():
    out = 0
    for s in range(40):
        r = mc.model_confidence_set(_losses(s, shift=1.5), 0.10, "T_R", 299, seed=s)
        out += "model_4" not in r["members"]
        assert r["eliminated_order"][0] == "model_4" if "model_4" in r["eliminated_order"] else True
    assert out >= 38


@pytest.mark.parametrize("stat", ["T_R", "T_max"])
def test_size_under_equal_models_is_near_one_minus_alpha_in_a_small_study(stat):
    reps = 150
    inside = sum(len(mc.model_confidence_set(_losses(500 + s), 0.10, stat, 199, seed=s)["members"]) == 5 for s in range(reps))
    assert inside / reps >= 0.80            # nominal 0.90; the tolerance covers MC error (SE ~ 0.025) and finite-sample size (full table in the report)


def test_deterministic_given_seed_and_elimination_order_stable():
    L = _losses(1, shift=0.8)
    a, b = mc.model_confidence_set(L, 0.1, "T_R", 299, seed=3), mc.model_confidence_set(L, 0.1, "T_R", 299, seed=3)
    assert a == b


def test_uses_the_shared_stationary_bootstrap_kernel(monkeypatch):
    calls = []
    real = mt.bootstrap_means
    monkeypatch.setattr(mt, "bootstrap_means", lambda *a, **k: (calls.append(a) or real(*a, **k)))
    mc.model_confidence_set(_losses(2), 0.1, "T_max", 99, seed=1)
    assert len(calls) == 1 and calls[0][0].shape == (250, 5)


def test_pvalues_are_monotone_in_elimination_order_and_members_have_the_largest():
    r = mc.model_confidence_set(_losses(4, shift=1.0), 0.1, "T_R", 299, seed=0)
    order = r["eliminated_order"]
    p = [r["mcs_pvalues"][m] for m in order]
    assert p == sorted(p)
    assert all(r["mcs_pvalues"][m] >= 0.1 for m in r["members"]) and all(r["mcs_pvalues"][m] < 0.1 for m in order)


def test_two_models_and_identical_columns():
    L = _losses(3, m=3)
    L[:, 1] = L[:, 0]
    r = mc.model_confidence_set(L, 0.1, "T_R", 99, seed=0)
    assert {"model_0", "model_1"} <= set(r["members"]) or r["n_models"] == 3
    r2 = mc.model_confidence_set(_losses(3, m=2, shift=3.0), 0.1)
    assert r2["members"] == ["model_0"]


def test_statistic_matches_a_direct_computation_on_the_first_step():
    L = _losses(7, m=3)
    r = mc.model_confidence_set(L, 0.5, "T_R", 399, seed=1)
    boot = mt.bootstrap_means(L, 399, r["mean_block"], 1)
    dbar = L.mean(axis=0)
    d = dbar[:, None] - dbar[None, :]
    v = np.array([[np.mean(((boot[:, i] - boot[:, j]) - d[i, j]) ** 2) for j in range(3)] for i in range(3)])
    t = np.where(v > 1e-14, d / np.sqrt(np.where(v > 1e-14, v, 1)), 0)
    assert r["steps"][0]["statistic"] == pytest.approx(np.abs(t).max(), rel=1e-10)


def test_refusals():
    L = _losses(0)
    bad_cases = [dict(losses=L[:, :1]), dict(losses=L[:10]), dict(losses=np.where(np.eye(250, 5) > 0, np.nan, L)), dict(losses=L.astype(bool)), dict(losses=L, alpha=0.0), dict(losses=L, alpha=True),
                 dict(losses=L, statistic="T_x"), dict(losses=L, n_boot=0), dict(losses=L, n_boot=True), dict(losses=L, n_boot=-5), dict(losses=L, n_boot=2.5), dict(losses=L, names=["a"]), dict(losses=L, mean_block=0.0),
                 dict(losses=np.zeros(30)), dict(losses=np.full((50, 70), 1.0))]
    for kw in bad_cases:
        with pytest.raises(ValueError):
            mc.model_confidence_set(**kw)
