"""Independent verification of the ML Lab leakage audits, nested temporal validation and hyper-parameter optimisation (S14.0.19, S14.0.20, S14.0.27): the audits must detect planted leaks AND leave honest
pipelines alone, measured on fresh seeds (not the implementer's), and the honest pipelines must really be point in time."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.alphalab.discover import wilson
from src.mllab import core as cm
from src.mllab import leakage as lk

SEED = 50_000                                                                                    # the implementer's study uses seed 2026


def _pos(p):
    return pd.Series(np.arange(len(p.dates)), index=p.dates).reindex(p.X.index.get_level_values(0)).to_numpy()


# ------------------------------------------------------------------------------------------------------------------ detection and false-flag rates
@pytest.mark.parametrize("kind,reps,leaky_min", [("selection", 30, 0.30), ("graph", 30, 0.9), ("overlap", 20, 0.9)])
def test_audit_detects_the_planted_leak_and_leaves_the_honest_pipeline_near_nominal(kind, reps, leaky_min):
    r = lk.run_audit(kind, reps, 20, 300, 40, 3, 12, 10, seed=SEED)
    assert r["leaky"]["share_significant"] >= leaky_min, r["leaky"]
    assert r["leaky"]["wilson"][0] > 0.08                                                        # the lower Wilson bound is clear of the 5% nominal size
    assert r["honest"]["wilson"][0] < 0.05 and r["honest"]["share_significant"] <= 0.2, r["honest"]   # an honest pipeline is consistent with 5%
    assert r["inflation_ic"] > 0.02
    assert abs(r["honest"]["mean_ic"]) < 0.03


def test_tuning_audit_flags_best_of_k_selection_and_not_the_nested_procedure():
    r = lk.run_audit("tuning", 24, 20, 300, 40, 3, 12, 10, seed=SEED)
    assert r["leaky"]["share_significant"] > r["honest"]["share_significant"] + 0.08 and r["leaky"]["mean_ic"] > 0.015
    assert r["honest"]["share_significant"] <= 0.2 and abs(r["honest"]["mean_ic"]) < 0.02
    assert r["leaky"]["mean_t"] > r["honest"]["mean_t"] + 0.8


def test_scaling_audit_cannot_detect_a_scaling_leak_by_construction_and_says_so():
    """The lab reports 'no harm': leaky and honest pipelines are indistinguishable on a null label. Reproduce, and explain why: a label-independent transformation of the features cannot create skill
    out of a pure-noise label. So this audit has no power; what 'prevents' scaling leakage is that the scaler sits inside the training block (tested below by rewriting the future)."""
    r = lk.run_audit("scaling", 24, 20, 300, 40, 3, 12, 10, seed=SEED)
    assert abs(r["inflation_ic"]) < 0.01 and r["leaky"]["share_significant"] <= 0.2 and r["honest"]["share_significant"] <= 0.2
    assert "no harm" in lk.__doc__ or "harmless" in lk.__doc__
    p = cm.simulate_panel(25, 600, 4, 3, "linear", strength=0.4, seed=1)                         # with a real signal full-sample standardisation also changes the cross-sectional IC by < 0.01
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    honest = cm.score(cm.walk_forward(p, lambda: cm.make_model("ridge"), None, 240, 42), p.y)["ic"]
    Xs = (p.X - p.X.mean()) / p.X.std()
    leaky = cm.score(cm.walk_forward(cm.Panel(Xs, p.y, p.horizon, p.dates, p.assets, p.truth), lambda: make_pipeline(Ridge(alpha=100.0)), None, 240, 42), p.y)["ic"]
    assert abs(honest - leaky) < 0.01


def test_walk_forward_scaler_cannot_see_the_test_block_rewrite_the_future():
    p = cm.simulate_panel(20, 400, 4, 3, "linear", strength=0.4, seed=2)
    base = cm.walk_forward(p, lambda: cm.make_model("ridge"), None, 160, 42)
    pos = _pos(p)
    q = cm.Panel(p.X.copy(), p.y, p.horizon, p.dates, p.assets, p.truth)
    q.X[pos >= 300] *= 1e4                                                                     # a wildly different scale after position 300
    new = cm.walk_forward(q, lambda: cm.make_model("ridge"), None, 160, 42)
    block = 160 + 42 * ((300 - 160) // 42)
    assert np.array_equal(base[pos < block].dropna().to_numpy(), new[pos < block].dropna().to_numpy())


def test_leaky_selection_depends_on_test_labels_and_the_honest_pipeline_does_not():
    p = cm.simulate_panel(20, 300, 30, 0, "null", seed=3)
    first = 150
    pos = _pos(p)

    def honest(panel):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return cm.walk_forward(panel, lambda: make_pipeline(StandardScaler(), lk.TopKRidge(3)), None, first, 30)

    def leaky_features(panel):
        Xv, yv = panel.X.to_numpy(float), panel.y.to_numpy(float)
        c = np.abs((Xv - Xv.mean(0)).T @ (yv - yv.mean())) / (np.sqrt(((Xv - Xv.mean(0)) ** 2).sum(0)) * np.sqrt(((yv - yv.mean()) ** 2).sum()))
        return sorted(np.argsort(-c)[:3])
    base_h, base_l = honest(p), leaky_features(p)
    q = cm.Panel(p.X, p.y.copy(), p.horizon, p.dates, p.assets, p.truth)
    q.y[pos >= 240] = np.random.default_rng(0).standard_normal(int((pos >= 240).sum())) * 3
    inblock = pos < 240
    assert np.array_equal(base_h[inblock].dropna().to_numpy(), honest(q)[inblock].dropna().to_numpy())
    changed = [leaky_features(cm.Panel(p.X, pd.Series(np.where(pos >= 240, np.random.default_rng(s).standard_normal(len(p.y)) * 3, p.y.to_numpy()), index=p.y.index), p.horizon, p.dates, p.assets, p.truth)) != base_l for s in range(8)]
    assert any(changed)                                                                          # the leaky pipeline's feature choice moves when test labels are rewritten


# ------------------------------------------------------------------------------------------------------------------ nested temporal validation
def _cands():
    return {"a": ["f0", "f1"], "b": ["f2", "f3"], "c": ["f4", "f5"]}


def test_nested_choice_and_predictions_ignore_the_outer_test_block_rewrite_the_future():
    p = cm.simulate_panel(25, 500, 6, 2, "linear", strength=0.4, seed=4)
    base = lk.nested_tuned_walk_forward(p, _cands(), 200, 42, 0.3)
    pos = _pos(p)
    blocks = cm.block_plan(len(p.dates), p.horizon, 200, 42)
    k = 3
    sp = blocks[k]
    q = cm.Panel(p.X.copy(), p.y.copy(), p.horizon, p.dates, p.assets, p.truth)
    m = np.isin(pos, sp.test)
    q.y[m] = np.random.default_rng(0).standard_normal(int(m.sum())) * 5
    new = lk.nested_tuned_walk_forward(q, _cands(), 200, 42, 0.3)
    assert new["chosen"][: k + 1] == base["chosen"][: k + 1]
    assert np.array_equal(base["pred"][m].to_numpy(), new["pred"][m].to_numpy())
    # sensitivity: planting a strong 'c' signal in the training labels (inner fit and inner validation) of that block makes the nested procedure choose 'c' there
    inner = np.isin(pos, sp.train)
    r = cm.Panel(p.X.copy(), p.y.copy(), p.horizon, p.dates, p.assets, p.truth)
    r.y[inner] = (p.X.loc[inner, "f4"] + p.X.loc[inner, "f5"]).to_numpy() * 2.0 + np.random.default_rng(0).standard_normal(int(inner.sum())) * 0.1
    assert lk.nested_tuned_walk_forward(r, _cands(), 200, 42, 0.3)["chosen"][k] == "c"


def test_nested_selection_is_honest_where_picking_the_best_on_test_scores_is_not():
    """Pure-noise label, 12 candidate feature subsets: picking the best candidate on its test score inflates; nested validation does not (mean IC near zero)."""
    nested, naive = [], []
    for s in range(20):
        p = cm.simulate_panel(20, 300, 40, 0, "null", seed=SEED + s)
        rng = np.random.default_rng(s)
        cand = lk._subset_candidates(list(p.X.columns), 12, 3, rng)
        oos = {n: cm.walk_forward(p, lambda: cm.make_model("ridge"), fs, 150, 30) for n, fs in cand.items()}
        ics = {n: cm.score(v, p.y)["ic"] for n, v in oos.items()}
        naive.append(max(ics.values()))
        nested.append(cm.score(lk.nested_tuned_walk_forward(p, cand, 150, 30)["pred"], p.y)["ic"])
    assert np.mean(naive) > 0.015 and abs(np.mean(nested)) < 0.012 and np.mean(naive) > np.mean(nested) + 0.015


def test_nested_validation_inner_window_is_purged_by_the_horizon():
    p = cm.simulate_panel(20, 400, 6, 2, "linear", strength=0.4, horizon=10, seed=5)
    pos = _pos(p)
    blocks = cm.block_plan(len(p.dates), p.horizon, 160, 42)
    sp = blocks[1]
    train = np.array(sp.train)
    cut = int(len(train) * 0.7)
    fit_end = train[max(cut - p.horizon, 1) - 1]
    val_start = train[cut]
    assert fit_end + p.horizon <= val_start                                                       # fit labels ended before the first validation decision
    base = lk.nested_tuned_walk_forward(p, _cands(), 160, 42, 0.3)
    q = cm.Panel(p.X.copy(), p.y.copy(), p.horizon, p.dates, p.assets, p.truth)
    window = np.isin(pos, train[max(cut - p.horizon, 1): cut])                                  # labels that overlap the validation start: unused for the inner fit and for the inner scoring
    q.y[window] = 1e3
    new = lk.nested_tuned_walk_forward(q, _cands(), 160, 42, 0.3)
    assert new["chosen"][1] == base["chosen"][1]


def test_run_audit_refuses_an_unknown_kind():
    with pytest.raises(ValueError):
        lk.run_audit("nope")


# ------------------------------------------------------------------------------------------------------------------ hyper-parameter optimisation (ops.hpo through the lab)
def test_hpo_lab_view_counts_every_trial_and_scores_the_choice_on_later_dates_only():
    from types import SimpleNamespace
    from src.webapp import ml_kinds_b as mb
    from src.webapp.alpha_ml_common import validate

    kind = {k.id: k for k in mb._kinds()["training"]}["hpo"]
    params = validate(kind, {"n_assets": 20, "n_days": 400, "n_features": 4, "n_trials": 5, "search_frac": 0.6, "horizon": 1, "seed": 0})
    res = kind.run(SimpleNamespace(), params)
    trials = next(b for b in res.blocks if b["type"] == "table")
    assert len(trials["rows"]) == 5
    final = next(b for b in res.blocks if b["type"] == "kv" and "never saw" in b["title"])
    d = {k: v for k, v in final["items"]}
    assert "ic chosen final" in d and "ic median setting final" in d
    again = kind.run(SimpleNamespace(), params)
    assert again.reading == res.reading                                                          # reproducible
