"""S14.27 (leakage audits) and S14.20 (nested temporal validation): on panels with NOTHING to find, honest pipelines stay at the nominal false-positive rate and leaky ones do not; scaling is reported as harmless."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.mllab import core as cm
from src.mllab import leakage as lk


def test_feature_selection_on_the_whole_sample_manufactures_skill_from_noise():
    r = lk.run_audit("selection", reps=20, seed=1)
    assert r["honest"]["share_significant"] <= 0.2 and abs(r["honest"]["mean_ic"]) < 0.01
    assert r["leaky"]["share_significant"] >= 0.4 and r["leaky"]["mean_ic"] > 0.02 and r["leaky"]["wilson"][0] > r["honest"]["wilson"][0]
    assert r["inflation_ic"] > 0.02


def test_picking_the_best_candidate_on_the_test_score_inflates_and_nested_validation_does_not():
    r = lk.run_audit("tuning", reps=12, seed=2)
    assert r["honest"]["share_significant"] <= 0.25 and abs(r["honest"]["mean_ic"]) < 0.012
    assert r["leaky"]["mean_ic"] > r["honest"]["mean_ic"] + 0.015 and r["leaky"]["mean_t"] > r["honest"]["mean_t"] + 0.8


def test_shuffled_folds_on_overlapping_labels_leak_and_purged_walk_forward_does_not():
    r = lk.run_audit("overlap", reps=10, seed=3, n_days=300, horizon=10)
    assert r["honest"]["share_significant"] <= 0.2 and r["leaky"]["share_significant"] >= 0.8 and r["leaky"]["mean_ic"] > 0.08


def test_a_graph_estimated_on_the_whole_sample_leaks():
    r = lk.run_audit("graph", reps=20, seed=4, n_assets=30, n_days=300)
    assert r["honest"]["share_significant"] <= 0.2 and abs(r["honest"]["mean_ic"]) < 0.02
    assert r["leaky"]["share_significant"] >= 0.8 and r["leaky"]["mean_ic"] > 0.08


def test_full_sample_scaling_is_measured_and_found_harmless_for_a_cross_sectional_rank_ic():
    r = lk.run_audit("scaling", reps=12, seed=5)
    assert abs(r["inflation_ic"]) < 0.01 and r["honest"]["share_significant"] <= 0.25 and r["leaky"]["share_significant"] <= 0.25      # a negative result, reported as such


def test_audit_validates_kind():
    with pytest.raises(ValueError):
        lk.run_audit("magic")


def test_topk_ridge_selects_inside_fit_only():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 8))
    y = 2 * X[:, 3] - X[:, 5] + 0.5 * rng.standard_normal(500)
    m = lk.TopKRidge(2, 1.0).fit(X, y)
    assert set(m.idx_) == {3, 5}
    X2 = X.copy()
    X2[:, [0, 1]] *= 100                                                                    # predict never re-selects: only the columns chosen at fit matter
    assert np.allclose(m.predict(X), m.predict(X2))


def test_nested_tuning_chooses_the_informative_subset_without_looking_at_the_test_block():
    p = cm.simulate_panel(n_assets=30, n_days=500, n_features=6, n_true=2, truth="linear", strength=0.4, seed=7)
    cands = {"informative": ["f0", "f1"], "noise_a": ["f3", "f4"], "noise_b": ["f4", "f5"], "mixed": ["f1", "f5"]}
    r = lk.nested_tuned_walk_forward(p, cands, 250, 50)
    assert r["chosen"].count("informative") >= len(r["chosen"]) - 1 and cm.score(r["pred"], p.y)["ic"] > 0.1
    q = cm.Panel(p.X, p.y.copy(), p.horizon, p.dates, p.assets, p.truth)
    te = p.X.index.get_level_values(0) >= p.dates[250]
    q.y[te] = np.random.default_rng(0).standard_normal(int(te.sum()))                      # rewrite the label of every OUTER test date
    r2 = lk.nested_tuned_walk_forward(q, cands, 250, 50)
    assert r2["chosen"][0] == r["chosen"][0]                                                  # the first block's choice cannot depend on any test label
    null = cm.simulate_panel(n_assets=30, n_days=500, n_features=6, truth="null", seed=8)
    n = lk.nested_tuned_walk_forward(null, cands, 250, 50)
    assert abs(cm.score(n["pred"], null.y)["ic_t"]) < 3.0
