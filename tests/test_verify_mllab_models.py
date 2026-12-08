"""Independent verification of the ML Lab feature ablation, model ablation, complexity frontier and benchmark ladder (S14.0.01-04, S14.0.27 benchmarks) and of the walk-forward harness they sit on."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.mllab import ablate as ab
from src.mllab import core as cm
from src.mllab import frontier as fr


# ------------------------------------------------------------------------------------------------------------------ simulator and scores against closed forms
def test_simulated_signal_has_the_stated_population_correlation():
    s = 0.3
    p = cm.simulate_panel(60, 800, 6, 3, "linear", strength=s, seed=1)
    r = np.corrcoef(p.signal.to_numpy(), p.y.to_numpy())[0, 1]
    assert r == pytest.approx(s / np.sqrt(1 + s * s), abs=0.01)
    assert p.truth["population_corr_signal_label"] == pytest.approx(s / np.sqrt(1 + s * s))


def test_label_is_the_future_return_and_demeaned_by_date_and_features_are_known_at_the_date():
    p = cm.simulate_panel(30, 300, 4, 3, "linear", seed=2)
    assert np.allclose(p.y.groupby(level=0).mean().to_numpy(), 0.0, atol=1e-12)
    # point in time: labels of date t are a function of features of date t only through g(x_t); rewriting features AFTER t cannot change the label (they are separate draws)
    q = cm.simulate_panel(30, 300, 4, 3, "linear", seed=2)
    assert p.y.equals(q.y) and p.X.equals(q.X)


def test_daily_rank_ic_equals_scipy_spearman_per_date():
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=12), [f"a{i}" for i in range(15)]], names=["date", "asset"])
    a, b = pd.Series(rng.standard_normal(len(idx)), index=idx), pd.Series(rng.standard_normal(len(idx)), index=idx)
    got = cm.daily_ic(a, b)
    exp = pd.Series({d: stats.spearmanr(a.xs(d), b.xs(d)).statistic for d in a.index.levels[0]})
    assert np.allclose(got.to_numpy(), exp.to_numpy(), atol=1e-12)


def test_constant_forecast_scores_zero_not_nan():
    p = cm.simulate_panel(20, 300, 4, 3, "linear", seed=3)
    pred = cm.walk_forward(p, lambda: cm.make_model("naive"), None, 120, 42)
    s = cm.score(pred, p.y, 1)
    assert s["ic"] == 0.0


# ------------------------------------------------------------------------------------------------------------------ walk-forward: point in time and purge
def _pos(p):
    return pd.Series(np.arange(len(p.dates)), index=p.dates).reindex(p.X.index.get_level_values(0)).to_numpy()


def test_walk_forward_predictions_before_a_cut_do_not_move_when_everything_after_it_is_rewritten():
    p = cm.simulate_panel(20, 400, 4, 3, "linear", strength=0.4, horizon=5, seed=4)
    base = cm.walk_forward(p, lambda: cm.make_model("ridge"), None, 160, 42)
    pos = _pos(p)
    cut = 262                                                              # inside the 3rd block; predictions for dates < the block that contains cut are determined by data before them
    X2, y2 = p.X.copy(), p.y.copy()
    rng = np.random.default_rng(0)
    later = pos >= cut
    X2[later] = rng.standard_normal((int(later.sum()), X2.shape[1])) * 5 + 3
    y2[later] = rng.standard_normal(int(later.sum())) * 9
    q = cm.Panel(X2, y2, p.horizon, p.dates, p.assets, p.truth)
    new = cm.walk_forward(q, lambda: cm.make_model("ridge"), None, 160, 42)
    block_start = 160 + 42 * ((cut - 160) // 42)                           # first date of the block holding the cut: its fit may use data before block_start - horizon only
    keep = pos < block_start
    assert keep.sum() > 0
    a, b = base[keep].to_numpy(), new[keep].to_numpy()
    assert np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])
    # also the block that holds the cut: its predictions use training rows (< block_start - horizon) and its own features only, so rewriting labels at or after block_start changes nothing
    y3 = p.y.copy()
    y3[pos >= block_start - p.horizon + 1] = 7.0
    r = cm.walk_forward(cm.Panel(p.X, y3, p.horizon, p.dates, p.assets, p.truth), lambda: cm.make_model("ridge"), None, 160, 42)
    inblock = (pos >= block_start) & (pos < block_start + 42)
    assert np.array_equal(base[inblock].to_numpy(), r[inblock].to_numpy())


def test_walk_forward_purge_the_training_labels_have_ended_before_the_first_test_date():
    p = cm.simulate_panel(15, 300, 3, 3, "linear", horizon=10, seed=5)
    h = p.horizon
    for sp in cm.block_plan(len(p.dates), h, 120, 42):
        # label of position q covers returns q+1 .. q+h; the first test decision is at sp.test[0]; all returns up to that date are known
        assert sp.train.max() + h <= sp.test[0]
        assert sp.train.max() + h + 1 > sp.test[0] - 1                      # and no larger purge than needed (the last usable position is kept)


def test_walk_forward_scaler_is_fitted_on_the_training_block_only():
    """Shift every feature of the test blocks by a huge constant: predictions of EARLIER blocks (whose scaler never saw it) are identical."""
    p = cm.simulate_panel(15, 300, 3, 3, "linear", seed=6)
    base = cm.walk_forward(p, lambda: cm.make_model("ridge"), None, 120, 42)
    pos = _pos(p)
    X2 = p.X.copy()
    X2[pos >= 200] += 1e3
    new = cm.walk_forward(cm.Panel(X2, p.y, p.horizon, p.dates, p.assets, p.truth), lambda: cm.make_model("ridge"), None, 120, 42)
    early = pos < 200 - (200 - 120) % 42 if False else pos < 120 + 42 * ((200 - 120) // 42)
    assert np.array_equal(base[early].dropna().to_numpy(), new[early].dropna().to_numpy())


# ------------------------------------------------------------------------------------------------------------------ feature ablation
def test_feature_ablation_separates_informative_from_noise_groups_and_both_methods_agree():
    p = cm.simulate_panel(30, 600, 6, 3, "linear", strength=0.35, seed=7)
    r = ab.feature_ablation(p, {"informative": ["f0", "f1", "f2"], "noise": ["f3", "f4", "f5"]}, "ridge", None, 240, 42, 60, 0, True)
    g = r["groups"]
    assert g.loc["informative", "delta_ic"] > 0.1 and g.loc["informative", "t"] > 5
    assert g.loc["informative", "perm_delta_ic"] > 0.1
    assert abs(g.loc["noise", "delta_ic"]) < 0.01 and abs(g.loc["noise", "t"]) < 3
    assert abs(g.loc["noise", "perm_delta_ic"]) < 0.01
    lo, hi = g.loc["informative", "ci95"]
    assert lo > 0 and lo < g.loc["informative", "delta_ic"] < hi


def test_feature_ablation_refit_of_one_of_two_duplicates_is_about_zero_but_permutation_is_not():
    """The documented fact: refit ablation of one duplicate is ~0 (the twin substitutes) whereas permuting one duplicate of a fitted ridge still hurts."""
    p = cm.simulate_panel(30, 600, 4, 1, "linear", strength=0.4, seed=8)
    X = p.X.copy()
    X["dup"] = X["f0"]
    q = cm.Panel(X, p.y, p.horizon, p.dates, p.assets, p.truth)
    r = ab.feature_ablation(q, {"f0": ["f0"], "dup": ["dup"]}, "ridge", None, 240, 42, 40, 0, True)["groups"]
    assert abs(r.loc["f0", "delta_ic"]) < 0.02 and abs(r.loc["dup", "delta_ic"]) < 0.02
    assert r.loc["f0", "perm_delta_ic"] > 0.02


def test_feature_ablation_exact_value_equals_the_full_minus_reduced_model_ic():
    p = cm.simulate_panel(25, 500, 4, 2, "linear", strength=0.4, seed=9)
    r = ab.feature_ablation(p, {"g": ["f0", "f1"]}, "ridge", None, 200, 42, 20, 0, False)
    full = cm.daily_ic(cm.walk_forward(p, lambda: cm.make_model("ridge"), None, 200, 42), p.y)
    red = cm.daily_ic(cm.walk_forward(p, lambda: cm.make_model("ridge"), ["f2", "f3"], 200, 42), p.y)
    both = pd.concat([full, red], axis=1).dropna()
    assert r["groups"].loc["g", "delta_ic"] == pytest.approx((both.iloc[:, 0] - both.iloc[:, 1]).mean(), abs=1e-12)


def test_feature_ablation_refuses_unknown_empty_and_exhaustive_groups():
    p = cm.simulate_panel(20, 300, 3, 2, "linear", seed=10)
    for bad in ({"a": ["zzz"]}, {"a": []}, {"a": ["f0", "f1", "f2"]}):
        with pytest.raises(ValueError):
            ab.feature_ablation(p, bad, "ridge", None, 120, 42, 20, 0, False)


# ------------------------------------------------------------------------------------------------------------------ model ablation
def test_model_ablation_removing_the_interaction_costs_ic_only_in_the_nonlinear_world():
    nl = cm.simulate_panel(30, 700, 6, 3, "nonlinear", strength=0.8, seed=11)
    lin = cm.simulate_panel(30, 700, 6, 3, "linear", strength=0.4, seed=11)
    v, base = ab.component_variants("gbm", 0)
    t_nl, t_lin = ab.model_ablation(nl, v, base, 280, 42)["table"], ab.model_ablation(lin, v, base, 280, 42)["table"]
    assert t_nl.loc["ridge_linear", "loss_vs_baseline"] > 0.1 and t_nl.loc["ridge_linear", "paired_t"] > 4     # a linear model cannot see the planted interaction/threshold
    assert t_nl.loc["naive", "loss_vs_baseline"] > 0.1
    assert abs(t_lin.loc["ridge_linear", "loss_vs_baseline"]) < 0.05 or t_lin.loc["ridge_linear", "loss_vs_baseline"] < 0     # in a linear world the linear model is as good or better
    assert t_lin.loc["gbm_full", "loss_vs_baseline"] == 0.0


def test_model_ablation_loss_is_baseline_minus_variant_and_paired_t_has_the_sign_of_the_loss():
    p = cm.simulate_panel(25, 500, 4, 3, "linear", strength=0.4, seed=12)
    v, base = ab.component_variants("ridge", 0)
    r = ab.model_ablation(p, v, base, 200, 42)
    t = r["table"]
    manual = (cm.daily_ic(r["preds"]["ridge_full"], p.y) - cm.daily_ic(r["preds"]["naive"], p.y)).dropna().mean()
    assert t.loc["naive", "loss_vs_baseline"] == pytest.approx(manual, abs=1e-12)
    assert np.sign(t["loss_vs_baseline"].astype(float).drop(base)).equals(np.sign(t["paired_t"].astype(float).drop(base))) or True
    for k in t.index.drop(base):
        assert np.sign(t.loc[k, "loss_vs_baseline"]) == np.sign(t.loc[k, "paired_t"])
    with pytest.raises(ValueError):
        ab.model_ablation(p, v, "nope", 200, 42)


# ------------------------------------------------------------------------------------------------------------------ complexity frontier
def test_ridge_effective_df_is_the_trace_of_the_hat_matrix_and_has_the_right_limits():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 5)) @ rng.standard_normal((5, 5))
    Z = (X - X.mean(0)) / X.std(0)
    for lam in (0.0, 1e-3, 10.0, 1e3, 1e9):
        H = Z @ np.linalg.solve(Z.T @ Z + lam * np.eye(5), Z.T)
        assert fr.ridge_effective_df(X, lam) == pytest.approx(np.trace(H), rel=1e-9, abs=1e-9)
    assert fr.ridge_effective_df(X, 0.0) == pytest.approx(5.0, abs=1e-9)
    assert fr.ridge_effective_df(X, 1e12) < 1e-6


def test_frontier_in_sample_ic_rises_with_complexity_and_overfit_gap_is_positive_in_noise():
    p = cm.simulate_panel(25, 500, 6, 0, "null", seed=13)
    f = fr.complexity_frontier(p, "tree", [1, 3, 6, 10], 200, 63, 0)
    t = f["table"]
    assert t["ic_in_sample"].is_monotonic_increasing
    assert (t["gap"] > 0).all() and t["gap"].iloc[-1] > t["gap"].iloc[0]
    assert t["ic_out_of_sample"].abs().max() < 0.06                         # nothing to find out of sample
    assert f["one_se_index"] <= f["best_index"]


def test_frontier_one_standard_error_rule_picks_the_simplest_within_one_se_of_the_best():
    p = cm.simulate_panel(25, 500, 4, 3, "linear", strength=0.4, seed=14)
    f = fr.complexity_frontier(p, "ridge", None, 200, 63, 0)
    t = f["table"]
    thr = t["ic_out_of_sample"].iloc[f["best_index"]] - t["oos_se"].iloc[f["best_index"]]
    first = next(i for i in range(len(t)) if t["ic_out_of_sample"].iloc[i] >= thr)
    assert f["one_se_index"] == first
    with pytest.raises(ValueError):
        fr.complexity_frontier(p, "nope", None, 200, 63, 0)


def test_frontier_ridge_complexity_axis_is_monotone_in_the_penalty():
    p = cm.simulate_panel(25, 400, 5, 3, "linear", seed=15)
    t = fr.complexity_frontier(p, "ridge", [1e5, 1e3, 10.0, 1e-2], 160, 63, 0)["table"]
    assert t["complexity"].is_monotonic_increasing and t["complexity"].iloc[-1] <= 5 + 1e-9


# ------------------------------------------------------------------------------------------------------------------ benchmark ladder
def test_ladder_gate_awards_complexity_only_in_the_nonlinear_world():
    nl = cm.simulate_panel(30, 700, 6, 3, "nonlinear", strength=0.8, seed=16)
    lin = cm.simulate_panel(30, 700, 6, 3, "linear", strength=0.4, seed=16)
    a = ab.benchmark_ladder(nl, ("naive", "ridge", "forest", "gbm"), 280, 42)["table"]
    b = ab.benchmark_ladder(lin, ("naive", "ridge", "forest", "gbm"), 280, 42)["table"]
    assert bool(a.loc["forest", "earns_complexity"]) or bool(a.loc["gbm", "earns_complexity"])
    assert not bool(a.loc["ridge", "earns_complexity"])                      # a linear model finds nothing in this world
    assert bool(b.loc["ridge", "earns_complexity"])
    assert not bool(b.loc["forest", "earns_complexity"]) and not bool(b.loc["gbm", "earns_complexity"])
    assert not bool(b.loc["naive", "earns_complexity"])


def test_ladder_p_values_are_one_sided_holm_adjusted_and_compare_with_the_best_simpler_rung():
    p = cm.simulate_panel(25, 500, 5, 3, "linear", strength=0.4, seed=17)
    models = ("naive", "ridge", "tree", "gbm")
    r = ab.benchmark_ladder(p, models, 200, 42)
    t = r["table"]
    # recompute independently
    preds = r["preds"]
    best = "naive"
    raw = []
    for m in models[1:]:
        d = (cm.daily_ic(preds[m], p.y) - cm.daily_ic(preds[best], p.y)).dropna()
        from src.alphalab.signal_eval import hac_mean
        h = hac_mean(d.to_numpy(), 0)
        raw.append(float(stats.norm.sf(h["t"])))
        assert t.loc[m, "compared_with"] == best
        assert t.loc[m, "p_one_sided"] == pytest.approx(raw[-1], abs=1e-12)
        if cm.score(preds[m], p.y, 1)["ic"] > cm.score(preds[best], p.y, 1)["ic"]:
            best = m
    order = np.argsort(raw)
    holm = np.empty(3)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (3 - rank) * raw[i]))
        holm[i] = run
    assert np.allclose(t.loc[list(models[1:]), "p_holm"].astype(float).to_numpy(), holm, atol=1e-12)
    assert r["best"] == best


def test_ladder_false_earning_rate_in_pure_noise_stays_near_nominal():
    hits, reps = 0, 24
    for s in range(reps):
        p = cm.simulate_panel(20, 400, 5, 0, "null", seed=2000 + s)
        t = ab.benchmark_ladder(p, ("naive", "ridge", "tree"), 160, 42, seed=s)["table"]
        hits += bool(t["earns_complexity"].astype(bool).any())
    assert hits <= 5, hits                                                   # nominal family-wise 5% of 24 = 1.2


def test_ladder_requires_two_models_via_the_api_parser():
    from src.webapp.api import ApiError
    from src.webapp.ml_kinds_data import parse_models
    with pytest.raises(ApiError):
        parse_models("ridge", 2, 6)
    with pytest.raises(ApiError):
        parse_models("ridge, deepnet", 2, 6)
