"""S14.03 complexity frontiers; S14.05-08 distribution shift detection, transfer (cross-market and temporal) and domain adaptation. Closed forms (ridge degrees of freedom, MMD of two normals, CORAL covariance,
importance-weight density ratio), positive and negative controls, no-label detection."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.mllab import core as cm
from src.mllab import frontier as fr
from src.mllab import shift as sh


# ------------------------------------------------------------------------------------------------------------- frontier
def test_ridge_effective_df_equals_the_trace_of_the_hat_matrix_and_its_limits():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 5)) @ rng.standard_normal((5, 5))
    Z = (X - X.mean(0)) / X.std(0)
    for a in (0.5, 10.0, 300.0):
        H = Z @ np.linalg.solve(Z.T @ Z + a * np.eye(5), Z.T)
        assert fr.ridge_effective_df(X, a) == pytest.approx(np.trace(H), rel=1e-10)
    assert fr.ridge_effective_df(X, 1e-12) == pytest.approx(5.0, abs=1e-6) and fr.ridge_effective_df(X, 1e12) < 1e-6


def test_frontier_overfits_in_sample_on_noise_and_the_one_se_rule_prefers_the_simpler_model():
    z = cm.simulate_panel(n_assets=30, n_days=450, n_features=6, truth="null", seed=1)
    f = fr.complexity_frontier(z, "tree", [1, 3, 6, 10], first_test=200, step=50)
    t = f["table"]
    assert t["ic_in_sample"].iloc[-1] > t["ic_in_sample"].iloc[0] + 0.1                 # deeper trees fit the noise of the training window
    assert abs(t["ic_out_of_sample"]).max() < 0.06 and t["gap"].iloc[-1] > 0.1          # and have nothing out of sample: the gap is the overfit
    lin = cm.simulate_panel(n_assets=30, n_days=450, truth="linear", strength=0.3, seed=2)
    g = fr.complexity_frontier(lin, "ridge", [1e5, 1e3, 10.0, 0.01], first_test=200, step=50)["table"]
    assert (g["complexity"].diff().dropna() > 0).all()                                    # the grid is ordered from simple to complex
    out = fr.complexity_frontier(lin, "ridge", [1e5, 1e3, 10.0, 0.01], first_test=200, step=50)
    assert out["one_se_index"] <= out["best_index"]
    with pytest.raises(ValueError):
        fr.complexity_frontier(lin, "svm")


def test_random_feature_family_runs_on_the_platform_models():
    p = cm.simulate_panel(n_assets=30, n_days=400, truth="nonlinear", strength=0.6, seed=3)
    t = fr.complexity_frontier(p, "rff", [4, 64], first_test=180, step=60)["table"]
    assert len(t) == 2 and np.isfinite(t["ic_out_of_sample"]).all()


# ------------------------------------------------------------------------------------------------------------- detection
def test_mmd_unbiased_estimator_matches_the_closed_form_for_two_normals():
    rng = np.random.default_rng(0)
    s, d = 1.0, 1.2
    target = 2 * np.sqrt(s * s / (s * s + 2)) * (1 - np.exp(-d * d / (2 * (s * s + 2))))
    est = [sh.mmd2_unbiased(rng.standard_normal((500, 1)), d + rng.standard_normal((500, 1)), s) for _ in range(30)]
    assert abs(np.mean(est) - target) < 4 * np.std(est) / np.sqrt(30) + 1e-3, (np.mean(est), target)
    null = [sh.mmd2_unbiased(rng.standard_normal((300, 1)), rng.standard_normal((300, 1)), s) for _ in range(60)]
    assert abs(np.mean(null)) < 4 * np.std(null) / np.sqrt(60)                                # unbiased: its mean under the null is 0


def test_two_sample_tests_hold_their_size_and_find_a_shift():
    rng = np.random.default_rng(1)
    rej_c, rej_m, reps = 0, 0, 40
    for k in range(reps):
        A, B = rng.standard_normal((150, 3)), rng.standard_normal((150, 3))
        rej_c += sh.c2st(A, B, "logistic", 4, 30, k)["p_value"] < 0.05
        rej_m += sh.mmd_test(A, B, 40, k)["p_value"] < 0.05
    assert rej_c / reps < 0.15 and rej_m / reps < 0.15, (rej_c / reps, rej_m / reps)
    A, B = rng.standard_normal((300, 3)), rng.standard_normal((300, 3)) + np.array([0.6, 0, 0])
    c, m = sh.c2st(A, B, "logistic", 4, 40, 0), sh.mmd_test(A, B, 60, 0)
    assert c["auc"] > 0.6 and c["p_value"] < 0.05 and m["p_value"] < 0.05
    g = sh.c2st(A, B, "gbm", 4, 15, 0)                                                         # a nonlinear classifier finds it as well
    assert g["auc"] > 0.55


def test_feature_table_flags_only_the_shifted_feature_and_detect_shift_uses_no_labels():
    p = cm.simulate_panel(n_assets=30, n_days=500, n_features=4, truth="linear", covariate_shift=0.0, seed=2)
    X = p.X.copy()
    d = X.index.get_level_values(0)
    X.loc[d >= p.dates[300], "f1"] += 1.0
    q = cm.Panel(X, p.y, p.horizon, p.dates, p.assets, p.truth)
    r = sh.detect_shift(q, 0.6, n_perm=30, seed=0)
    f = r["features"]
    assert bool(f.loc["f1", "bh_reject"]) and not f.drop(index="f1")["bh_reject"].any() and f.loc["f1", "psi"] > 0.25
    assert r["c2st"]["p_value"] < 0.05 and r["mmd"]["p_value"] < 0.05
    q2 = cm.Panel(X, p.y * 0 + 7.0, p.horizon, p.dates, p.assets, p.truth)                      # rewrite every label: the detector's answer is unchanged
    r2 = sh.detect_shift(q2, 0.6, n_perm=30, seed=0)
    assert r2["c2st"]["auc"] == r["c2st"]["auc"] and r2["mmd"]["mmd2"] == r["mmd"]["mmd2"]
    none = sh.detect_shift(cm.simulate_panel(n_assets=30, n_days=500, n_features=4, truth="null", seed=5), 0.6, n_perm=30)
    assert not none["features"]["bh_reject"].any() and none["c2st"]["p_value"] > 0.01


# ------------------------------------------------------------------------------------------------------------- temporal transfer
def test_frozen_model_decays_after_a_concept_shift_and_refitting_recovers():
    st = cm.simulate_panel(n_assets=40, n_days=800, truth="linear", strength=0.3, seed=4)
    cs = cm.simulate_panel(n_assets=40, n_days=800, truth="linear", strength=0.3, concept_shift=True, shift_at=0.7, seed=4)
    a, b = sh.temporal_transfer(st, "ridge", train_frac=0.4, window=63), sh.temporal_transfer(cs, "ridge", train_frac=0.4, window=63)
    assert abs(a["frozen_mean"] - a["refit_mean"]) < 0.03 and a["frozen_mean"] > 0.1                # a stable world: freezing costs nothing
    assert b["frozen_second_half"] < b["frozen_first_half"] - 0.12 and b["refit_mean"] > b["frozen_mean"] + 0.03      # after the sign flip the frozen model is wrong; refits partly recover


# ------------------------------------------------------------------------------------------------------------- cross-market
def test_cross_market_transfer_follows_the_similarity_of_the_markets():
    out = {}
    for rho in (0.95, -0.9):
        w = sh.simulate_two_markets(rho, 20, 600, 5, 0.35, seed=7)
        assert abs(w["coef_correlation"] - rho) < 1e-9
        out[rho] = sh.cross_market(w, 0.5, 0.6, 1)
    assert out[0.95]["eligibility"] == "applied" and out[0.95]["transfer_ic"] > 0.1
    assert out[-0.9]["transfer_ic"] < -0.05 and out[-0.9]["verdict"] == "negative_transfer"       # a market that works the opposite way: transfer is harmful, reported as a result
    assert out[0.95]["source_assets"][0].startswith("S") and out[0.95]["target_assets"][0].startswith("T")


# ------------------------------------------------------------------------------------------------------------- domain adaptation
def test_importance_weights_recover_the_density_ratio_of_two_normals():
    rng = np.random.default_rng(0)
    xs, xt = rng.standard_normal((6000, 1)), 1.0 + rng.standard_normal((6000, 1))
    iw = sh.importance_weights(xs, xt, clip=1e9)
    true = np.exp(xs[:, 0] - 0.5)
    true = true / true.mean()
    assert np.corrcoef(np.log(iw["weights"]), xs[:, 0])[0, 1] > 0.995                          # log ratio is linear in x with slope 1
    assert np.corrcoef(iw["weights"], true)[0, 1] > 0.95
    assert iw["ess_share"] < 0.8
    same = sh.importance_weights(xs, rng.standard_normal((6000, 1)))
    assert same["ess_share"] > 0.9                                                              # no shift: the weights are nearly flat


def test_coral_gives_the_source_the_targets_covariance_exactly():
    rng = np.random.default_rng(1)
    Xs = rng.standard_normal((500, 3)) @ rng.standard_normal((3, 3))
    Xt = rng.standard_normal((400, 3)) @ rng.standard_normal((3, 3)) + 2.0
    out = sh.coral(Xs, Xt, eps=0.0)
    assert np.allclose(np.cov(out, rowvar=False), np.cov(Xt, rowvar=False), atol=1e-8)
    assert np.allclose(out.mean(0), Xs.mean(0))


def test_adaptation_pays_under_covariate_shift_and_not_without_it_nor_under_concept_shift():
    a = sh.adapt_compare(sh.covariate_shift_world(4000, 1.5, 0.5, seed=0))
    assert a["mse_importance"] < 0.8 * a["mse_unadapted"] and a["mse_oracle"] <= a["mse_importance"] + 1e-9
    n = sh.adapt_compare(sh.covariate_shift_world(4000, 0.0, 1.0, seed=1))
    assert abs(n["mse_importance"] / n["mse_unadapted"] - 1) < 0.05                           # no shift, no gain (and no harm)
    w = sh.covariate_shift_world(4000, 1.5, 0.5, seed=2)
    w["yt"] = -w["yt"]                                                                            # the labelling function itself changed: unlabelled features cannot repair that
    c = sh.adapt_compare(w)
    assert c["mse_importance"] > 3 * c["mse_oracle"] and c["mse_importance"] > 0.5 * c["mse_unadapted"]


def _split(phi, seed=1, n_days=300):
    p = cm.simulate_panel(20, n_days, 4, 0, "null", phi_x=phi, seed=seed)
    di = p.X.index.get_level_values(0)
    cut = p.dates[int(0.6 * len(p.dates))]
    return p, p.X[di < cut], p.X[di >= cut]


def test_block_plan_grows_with_persistence_is_capped_by_the_number_of_dates_and_flags_what_it_cannot_resolve():
    plans = {phi: sh.block_plan(*_split(phi)[1:]) for phi in (0.0, 0.5, 0.9, 0.97, 0.99)}
    assert [plans[k]["block"] for k in (0.0, 0.5, 0.9)] == sorted(plans[k]["block"] for k in (0.0, 0.5, 0.9)) and plans[0.0]["block"] <= 3
    assert plans[0.9]["block_needed"] >= 15 and plans[0.9]["size_controlled"]
    assert plans[0.97]["block"] <= plans[0.97]["n_dates"] // 7                                   # at least 7 blocks over the two samples
    assert not plans[0.99]["size_controlled"] and "NOT size-controlled" in plans[0.99]["warning"] and plans[0.99]["block_needed"] > 1.3 * plans[0.99]["block"]
    assert "warning" not in plans[0.5]
    short = sh.block_plan(*_split(0.9, n_days=100)[1:])                                         # a short history cannot resolve phi = 0.9 with 7 blocks: it says so
    assert short["block"] <= short["n_dates"] // 7 and short["n_blocks_reference"] + short["n_blocks_recent"] >= 7
    assert sh.block_plan(*_split(0.9)[1:], block=5)["block"] == 5 and not sh.block_plan(*_split(0.9)[1:], block=3)["size_controlled"]


def test_detect_shift_reports_its_block_plan_and_the_number_of_distinct_arrangements():
    p, _, _ = _split(0.9)
    r = sh.detect_shift(p, 0.6, 20, 0)
    assert r["block"] == r["block_plan"]["block"] and r["size_controlled"] is True
    assert r["c2st"]["distinct_arrangements"] >= 20 and r["mmd"]["distinct_arrangements"] >= 20
    q, _, _ = _split(0.99)
    r2 = sh.detect_shift(q, 0.6, 20, 0)
    assert r2["size_controlled"] is False and r2["block_plan"]["warning"]
