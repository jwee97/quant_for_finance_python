"""The neural SDE (src/mathlib/neuralsde.py) against the Ornstein-Uhlenbeck and geometric Brownian motion SDEs whose drift and diffusion are known."""

from __future__ import annotations

import numpy as np
import pytest

from src.mathlib import neuralsde as ns

pytestmark = pytest.mark.skipif(not ns.HAS_TORCH, reason="PyTorch is not installed")
KAPPA, THETA, SIGMA = 2.0, 0.5, 0.6


def _ou(paths=4, steps=2000, dt=0.1, seed=1):
    return ns.simulate_sde(lambda x: KAPPA * (THETA - x), lambda x: SIGMA + 0 * x, 0.5, steps * dt, steps, paths, seed)


def test_the_euler_simulator_reproduces_the_deterministic_euler_recursion_and_the_ou_moments():
    X = ns.simulate_sde(lambda x: -x, lambda x: 0 * x, 1.0, 1.0, 10, 3)
    assert np.allclose(X[:, -1], (1 - 0.1) ** 10)
    P = ns.simulate_sde(lambda x: KAPPA * (THETA - x), lambda x: SIGMA + 0 * x, 0.0, 1.0, 200, 20000, 0)
    assert P[:, -1].mean() == pytest.approx(THETA * (1 - np.exp(-KAPPA)), abs=0.008)
    assert P[:, -1].var() == pytest.approx(SIGMA ** 2 / (2 * KAPPA) * (1 - np.exp(-2 * KAPPA)), rel=0.06)
    with pytest.raises(ValueError):
        ns.simulate_sde(lambda x: x, lambda x: x, 1.0, 1.0, 10, 10 ** 7)


def test_the_neural_sde_learns_the_ou_drift_and_diffusion():
    m = ns.fit_neural_sde(_ou(), 0.1, hidden=16, epochs=300, seed=0)
    g = np.linspace(-0.2, 1.2, 8)
    assert np.max(np.abs(m["drift"](g) - KAPPA * (THETA - g))) < 0.2
    assert np.max(np.abs(m["diffusion"](g) / SIGMA - 1)) < 0.08
    assert m["loss"][-1] < m["loss"][0] and m["n_transitions"] == 8000 and m["x_range"][0] < THETA < m["x_range"][1]
    # a simulation from the learned SDE reproduces the exact OU moments at T = 1
    T = ns.simulate_sde(m["drift"], m["diffusion"], 0.0, 1.0, 100, 4000, 3)
    assert T[:, -1].mean() == pytest.approx(THETA * (1 - np.exp(-KAPPA)), abs=0.04)
    assert T[:, -1].var() == pytest.approx(SIGMA ** 2 / (2 * KAPPA) * (1 - np.exp(-2 * KAPPA)), rel=0.2)


def test_the_neural_sde_learns_the_gbm_diffusion_which_is_proportional_to_the_level_and_is_reproducible():
    mu, s = 0.1, 0.3
    P = np.clip(ns.simulate_sde(lambda x: mu * x, lambda x: s * x, 1.0, 20.0, 1000, 20, 2), 1e-3, None)
    m = ns.fit_neural_sde(P, 0.02, hidden=16, epochs=300, seed=0)
    xs = np.quantile(P[:, :-1], [0.1, 0.3, 0.5, 0.7, 0.9])
    assert np.all(np.abs(m["diffusion"](xs) / (s * xs) - 1) < 0.2)                                      # sigma(x) = s x; the drift mu x is only weakly identified (its error shrinks with the observed time, not with the number of points)
    again = ns.fit_neural_sde(P, 0.02, hidden=16, epochs=300, seed=0)
    assert np.allclose(m["diffusion"](xs), again["diffusion"](xs), rtol=1e-9) and np.allclose(m["drift"](xs), again["drift"](xs), rtol=1e-9)


def test_the_neural_sde_rejects_bad_input():
    with pytest.raises(ValueError):
        ns.fit_neural_sde(np.array([[1.0, np.nan, 2.0]]), 0.1)
    with pytest.raises(ValueError):
        ns.fit_neural_sde(_ou(2, 100), 0.0)
    with pytest.raises(ValueError):
        ns.fit_neural_sde(np.zeros((2, 2)), 0.1)
