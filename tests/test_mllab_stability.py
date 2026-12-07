"""S14.15-18: feature stability, importance stability (Kendall W, stability selection), sensitivity (closed form for linear models) and adversarial robustness (closed forms, attack equals the l_inf bound for linear models)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.mllab import core as cm
from src.mllab import stability as sb


def test_kendall_w_closed_forms():
    same = np.tile(np.arange(6.0), (4, 1))
    assert sb.kendall_w(same) == pytest.approx(1.0)
    opposite = np.vstack([np.arange(6.0), np.arange(6.0)[::-1]])
    assert sb.kendall_w(opposite) == pytest.approx(0.0, abs=1e-12)                       # two raters with reversed rankings: no concordance
    rng = np.random.default_rng(0)
    ws = [sb.kendall_w(rng.standard_normal((6, 12))) for _ in range(400)]
    assert np.mean(ws) == pytest.approx(1 / 6, abs=0.01)                                 # E[W] = 1/m for unrelated rankings


def test_feature_stability_flags_a_feature_whose_relation_to_the_label_flips():
    p = cm.simulate_panel(n_assets=30, n_days=600, n_features=5, truth="linear", strength=0.4, concept_shift=True, shift_at=0.5, seed=1)
    X = p.X.copy()
    X.loc[X.index.get_level_values(0) >= p.dates[420], "f4"] += 3.0                           # a distribution shift in a noise feature
    r = sb.feature_stability(cm.Panel(X, p.y, p.horizon, p.dates, p.assets, p.truth), 5)["table"]
    assert r.loc["f4", "max_psi_vs_first"] > 0.25 and r.loc["f3", "max_psi_vs_first"] < 0.1
    assert r.loc["f0", "ic_sign_consistency"] < 1.0 and r.loc["f0", "ic_by_block"][0] * r.loc["f0", "ic_by_block"][-1] < 0   # the IC of f0 changes sign across the concept shift
    stable = cm.simulate_panel(n_assets=30, n_days=600, n_features=5, truth="linear", strength=0.4, seed=1)
    s = sb.feature_stability(stable, 5)["table"]
    assert s.loc["f0", "ic_sign_consistency"] == 1.0 and s.loc["f0", "ic_overall"] > 0.1 and s.loc["f0", "persistence_lag1"] > 0.8


def test_importance_is_stable_with_a_real_signal_and_unstable_without():
    real = cm.simulate_panel(n_assets=40, n_days=800, n_features=6, n_true=2, truth="linear", strength=0.4, seed=2)
    a = sb.importance_stability(real, "ridge", n_blocks=5, top_k=2)
    assert a["kendall_w"] > 0.5 and a["mean_top_k_jaccard"] > 0.5 and set(a["mean_importance"].nlargest(2).index) == {"f0", "f1"}
    ws = [sb.importance_stability(cm.simulate_panel(n_assets=40, n_days=800, n_features=6, truth="null", seed=30 + k), "ridge", n_blocks=5, top_k=2)["kendall_w"] for k in range(6)]
    assert np.mean(ws) < 0.5 and np.mean(ws) < a["kendall_w"] - 0.2                          # with nothing to find the importance ranking is close to arbitrary from block to block (E[W] = 1/m = 0.2)
    g = sb.importance_stability(real, "gbm", 2, n_blocks=4, top_k=2)                          # permutation importance for a nonlinear model
    assert g["method"].startswith("permutation") and set(g["mean_importance"].nlargest(2).index) == {"f0", "f1"}
    with pytest.raises(ValueError):
        sb.importance_stability(real, "ridge", n_blocks=40)


def test_stability_selection_picks_planted_features_and_few_noise_ones():
    p = cm.simulate_panel(n_assets=30, n_days=500, n_features=12, n_true=2, truth="linear", strength=0.35, seed=4)
    r = sb.stability_selection(p, 0.03, 40, 0.5, 0.8, seed=0)
    f = r["frequency"]
    assert f["f0"] > 0.95 and f["f1"] > 0.9 and f.drop(["f0", "f1"]).max() < 0.8 and set(r["stable"]) >= {"f0", "f1"}
    assert r["mb_bound"] == pytest.approx(r["mean_selected_q"] ** 2 / (0.6 * 12))
    null = sb.stability_selection(cm.simulate_panel(n_assets=30, n_days=500, n_features=12, truth="null", seed=5), 0.03, 40, 0.5, 0.8, seed=0)
    assert len(null["stable"]) <= 1


def test_input_sensitivity_first_order_share_equals_squared_coefficient_share_for_a_linear_model():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((20000, 3))
    b = np.array([1.0, 2.0, 0.0])
    t = sb.input_sensitivity(lambda A: A @ b, X, n_bins=40)
    assert np.allclose(t["mean_abs_derivative"], np.abs(b) * X.std(axis=0), rtol=0.02, atol=1e-9)                  # output change per standard deviation of the input
    assert np.allclose(t["first_order_share"], b ** 2 / (b ** 2).sum(), atol=0.02)
    nl = sb.input_sensitivity(lambda A: A[:, 0] * A[:, 1], X, n_bins=40)
    assert nl["first_order_share"].max() < 0.05 and nl.loc[0, "mean_abs_derivative"] > 0.5     # a pure interaction: no first-order effect, yet the output does respond to both inputs


def test_linear_worst_case_closed_forms_and_attack_attains_the_bound():
    w, b, x, y, eps = np.array([0.5, -1.0, 2.0]), 0.1, np.array([0.3, 0.2, -0.4]), 0.7, 0.25
    r = sb.linear_worst_case(w, b, x, y, eps, "linf")
    assert r["max_forecast_change"] == pytest.approx(eps * 3.5) and r["dual_norm_of_w"] == pytest.approx(3.5)
    fx = w @ x + b
    # brute force over the corners of the l_inf ball: the worst squared error is attained at a corner and equals the closed form
    import itertools
    worst = max((y - (w @ (x + eps * np.array(s)) + b)) ** 2 for s in itertools.product([-1, 1], repeat=3))
    assert worst == pytest.approx(r["worst_case_sq_error"])
    assert r["sign_flip_radius"] == pytest.approx(abs(fx) / 3.5)
    flipped = x - np.sign(fx) * (r["sign_flip_radius"] * 1.0001) * np.sign(w)
    assert np.sign(w @ flipped + b) != np.sign(fx)                                           # just beyond the radius the sign flips; just inside it does not
    inside = x - np.sign(fx) * (r["sign_flip_radius"] * 0.999) * np.sign(w)
    assert np.sign(w @ inside + b) == np.sign(fx)
    l2 = sb.linear_worst_case(w, b, x, y, eps, "l2")
    assert l2["dual_norm_of_w"] == pytest.approx(np.linalg.norm(w)) and l2["worst_case_sq_error"] == pytest.approx((abs(y - fx) + eps * np.linalg.norm(w)) ** 2)
    xa = sb.attack_model(lambda A: A @ w + b, x[None, :] * np.ones((4, 1)), eps, steps=3)
    assert np.allclose(np.abs(xa - x).max(axis=1), eps, atol=1e-9)                           # stays on the boundary of the ball
    assert np.allclose(np.abs((xa @ w + b) - (x @ w + b)), eps * 3.5, atol=1e-6)            # and for a linear model the attack changes the forecast by exactly eps |w|_1


def test_attack_destroys_the_ic_of_a_linear_forecaster_while_random_noise_of_the_same_size_does_not():
    p = cm.simulate_panel(n_assets=40, n_days=500, n_features=6, n_true=3, truth="linear", strength=0.4, seed=6)
    r = sb.robustness_curve(p, "ridge", None, (0.0, 0.25, 1.0, 2.0), first_test=250)["table"]
    assert r.loc[0.0, "ic_clean"] > 0.1 and r.loc[0.0, "ic_attacked"] == pytest.approx(r.loc[0.0, "ic_clean"])
    assert r.loc[2.0, "ic_attacked"] < 0.0 and r.loc[2.0, "ic_random"] > 0.5 * r.loc[0.0, "ic_clean"] * 0.3
    assert (r["ic_attacked"].diff().dropna() <= 1e-6).all()                                  # more perturbation never helps the attacker less
    g = sb.robustness_curve(p, "gbm", 3, (0.0, 1.0), first_test=250)["table"]
    assert g.loc[1.0, "ic_attacked"] < g.loc[0.0, "ic_clean"]
