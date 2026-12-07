"""S14.01, S14.02, S14.04, S14.27 (benchmark requirement): feature ablation, model ablation, linear versus nonlinear ladders and the gate for complex models. Controls: planted informative features, noise features,
duplicates, linear / nonlinear / null worlds."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.mllab import ablate as ab
from src.mllab import core as cm


@pytest.fixture(scope="module")
def lin():
    return cm.simulate_panel(n_assets=40, n_days=600, n_features=6, n_true=3, truth="linear", strength=0.25, seed=11)


def test_feature_ablation_finds_informative_groups_and_not_noise(lin):
    r = ab.feature_ablation(lin, {"informative": ["f0", "f1"], "noise": ["f3", "f4", "f5"]}, "ridge", n_boot=100)
    g = r["groups"]
    assert g.loc["informative", "delta_ic"] > 0.04 and g.loc["informative", "t"] > 5 and g.loc["informative", "ci95"][0] > 0
    assert g.loc["informative", "perm_delta_ic"] > 0.04 and g.loc["informative", "perm_t"] > 5
    assert abs(g.loc["noise", "t"]) < 3.2 and abs(g.loc["noise", "perm_t"]) < 3.2                     # features with no information are worth nothing, by both measures
    assert r["full"]["ic"] > 0.1
    assert g.loc["informative", "delta_ic"] > 5 * abs(g.loc["noise", "delta_ic"])


def test_a_duplicate_feature_is_shared_by_refit_ablation_but_not_by_permutation():
    p = cm.simulate_panel(n_assets=40, n_days=600, n_features=5, n_true=2, truth="linear", strength=0.3, seed=12)
    p.X["f0_copy"] = p.X["f0"] + 0.01 * np.random.default_rng(0).standard_normal(len(p.X))
    r = ab.feature_ablation(p, {"f0": ["f0"], "f0_copy": ["f0_copy"], "both": ["f0", "f0_copy"]}, "ridge", n_boot=50)
    g = r["groups"]
    assert g.loc["f0", "delta_ic"] < 0.35 * g.loc["both", "delta_ic"]                                  # the copy substitutes: removing one of two duplicates costs little
    assert g.loc["both", "delta_ic"] > 0.03
    assert g.loc["f0", "perm_delta_ic"] > g.loc["f0", "delta_ic"]                                        # permuting one of them breaks the model's own use of it


def test_feature_ablation_validates_groups(lin):
    with pytest.raises(ValueError):
        ab.feature_ablation(lin, {"x": ["nope"]})
    with pytest.raises(ValueError):
        ab.feature_ablation(lin, {"all": list(lin.X.columns)})


def test_model_ablation_removing_interactions_costs_ic_only_when_the_truth_has_them():
    nl = cm.simulate_panel(n_assets=40, n_days=600, truth="nonlinear", strength=0.6, seed=13)
    v, base = ab.component_variants("gbm")
    r = ab.model_ablation(nl, v, base)["table"]
    assert r.loc["gbm_additive_depth1", "loss_vs_baseline"] > 0.03 and r.loc["gbm_additive_depth1", "paired_t"] > 3
    assert r.loc["ridge_linear", "loss_vs_baseline"] > 0.03 and abs(r.loc["ridge_linear", "ic_t"]) < 3.5 and r.loc["naive", "loss_vs_baseline"] > 0.03
    li = cm.simulate_panel(n_assets=40, n_days=600, truth="linear", strength=0.3, seed=13)
    rl = ab.model_ablation(li, v, base)["table"]
    assert rl.loc["gbm_additive_depth1", "loss_vs_baseline"] < 0.03                                    # additive boosting loses nothing when the truth is additive
    assert rl.loc["ridge_linear", "loss_vs_baseline"] < 0.03 and rl.loc["ridge_linear", "ic"] > 0.1
    with pytest.raises(ValueError):
        ab.model_ablation(li, v, "missing")
    with pytest.raises(ValueError):
        ab.component_variants("tree")


def test_ridge_component_ablation_scaler_and_overshrinkage():
    p = cm.simulate_panel(n_assets=40, n_days=500, truth="linear", strength=0.3, seed=14)
    v, base = ab.component_variants("ridge")
    r = ab.model_ablation(p, v, base)["table"]
    assert abs(r.loc["ridge_overshrunk", "loss_vs_baseline"]) < 0.02                                    # a rank IC is blind to the SCALE of the forecast: heavy shrinkage keeps the ranking...
    assert r.loc["ridge_overshrunk", "oos_r2"] < 0.2 * r.loc["ridge_full", "oos_r2"] and r.loc["ridge_full", "oos_r2"] > 0.01   # ...and the out-of-sample R^2 is what shows the forecast became useless in size
    assert r.loc["naive", "loss_vs_baseline"] > 0.1
    assert abs(r.loc["ridge_no_scaler", "loss_vs_baseline"]) < 0.02                                     # features are already unit variance: the scaler is not what matters here


def test_ladder_gate_linear_world_complex_models_do_not_earn_their_keep():
    p = cm.simulate_panel(n_assets=40, n_days=600, truth="linear", strength=0.3, seed=15)
    r = ab.benchmark_ladder(p, ("naive", "ridge", "gbm"))
    t = r["table"]
    assert bool(t.loc["ridge", "earns_complexity"]) and not bool(t.loc["gbm", "earns_complexity"]) and r["best"] in ("ridge", "gbm")
    assert t.loc["ridge", "p_holm"] < 0.01


def test_ladder_gate_nonlinear_world_boosting_earns_it_and_null_world_nothing_does():
    nl = cm.simulate_panel(n_assets=40, n_days=600, truth="nonlinear", strength=0.6, seed=16)
    t = ab.benchmark_ladder(nl, ("naive", "ridge", "gbm"))["table"]
    assert bool(t.loc["gbm", "earns_complexity"]) and t.loc["ridge", "ic"] < 0.05 < t.loc["gbm", "ic"] - 0.2 and t.loc["gbm", "ic_gain"] > 0.2        # (a linear model's tiny positive IC here is chance: its IC stays below 0.05)
    fp, reps = 0, 6
    for k in range(reps):
        z = cm.simulate_panel(n_assets=30, n_days=400, truth="null", seed=300 + k)
        tt = ab.benchmark_ladder(z, ("naive", "ridge", "gbm"))["table"]
        fp += bool(tt["earns_complexity"].any())
    assert fp <= 1, fp                                                                                    # noise rarely passes the gate (nominal level 5% per family)
