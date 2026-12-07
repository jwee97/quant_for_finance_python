"""S14.23-25 (+ S14.22 comparison): RLS equals the batch forgetting ridge, Hedge's regret bound, online ridge point in time and adapting to drift, EWC closed form and forgetting, decay detection, champion-challenger."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize

from src.mllab import core as cm
from src.mllab import online as on


def test_rls_equals_the_batch_forgetting_ridge_exactly():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((200, 3))
    y = X @ np.array([0.5, -1.0, 0.2]) + 0.3 * rng.standard_normal(200)
    for lam in (1.0, 0.97, 0.9):
        r = on.RLS(3, lam, 2.0)
        for x, t in zip(X, y):
            r.update(x, t)
        assert np.allclose(r.theta, on.batch_forgetting_ridge(X, y, lam, 2.0), atol=1e-9)
    with pytest.raises(ValueError):
        on.RLS(3, 1.5)


def test_online_ridge_is_point_in_time_and_the_label_enters_only_after_the_horizon():
    p = cm.simulate_panel(n_assets=25, n_days=400, truth="linear", strength=0.3, horizon=5, seed=1)
    a = on.online_ridge(p, 0.99, 100.0, first_test=200)
    t0 = 300
    y2 = p.y.copy()
    d = y2.index.get_level_values(0)
    y2[d > p.dates[t0 - p.horizon]] = 99.0                                                    # labels of dates after t0 - horizon rewritten: their windows end after t0
    q = cm.Panel(p.X, y2, p.horizon, p.dates, p.assets, p.truth)
    b = on.online_ridge(q, 0.99, 100.0, first_test=200)
    keep = a.index.get_level_values(0) <= p.dates[t0]
    assert np.allclose(a[keep].dropna(), b[keep].dropna())                                    # forecasts up to t0 never used them
    assert a.iloc[: 25 * 200].isna().all()


def test_forgetting_helps_after_a_concept_shift_and_costs_a_little_in_a_stable_world():
    shift = cm.simulate_panel(n_assets=40, n_days=900, truth="linear", strength=0.35, concept_shift=True, shift_at=0.55, seed=2)
    stable = cm.simulate_panel(n_assets=40, n_days=900, truth="linear", strength=0.35, seed=2)
    late = lambda pred, p: cm.daily_ic(pred, p.y)[lambda s: s.index >= p.dates[int(0.7 * 900)]].mean()      # noqa: E731
    assert late(on.online_ridge(shift, 0.97, 100.0, 300), shift) > late(on.online_ridge(shift, 1.0, 100.0, 300), shift) + 0.15
    full = cm.daily_ic(on.online_ridge(stable, 1.0, 100.0, 300), stable.y).mean()
    fast = cm.daily_ic(on.online_ridge(stable, 0.95, 100.0, 300), stable.y).mean()
    assert full >= fast - 0.005                                                                 # no drift: remembering everything is at least as good


def test_hedge_regret_never_exceeds_its_bound_on_random_and_adversarial_sequences():
    rng = np.random.default_rng(1)
    for _ in range(60):
        T, N = int(rng.integers(50, 400)), int(rng.integers(2, 8))
        r = on.run_hedge(rng.random((T, N)))
        assert r["regret"] <= r["bound"] + 1e-9 and r["bound"] == pytest.approx(np.sqrt(T * np.log(N) / 2))
    # adversary: the expert that currently has the largest weight always loses (loss 1), the others 0
    T, N = 500, 4
    h = on.Hedge(N, np.sqrt(8 * np.log(N) / T))
    L = np.zeros((T, N))
    learner = 0.0
    for t in range(T):
        w = h.weights()
        L[t, int(np.argmax(w))] = 1.0
        learner += h.update(L[t])
    assert learner - L.sum(axis=0).min() <= h.regret_bound(T) + 1e-9
    assert learner - L.sum(axis=0).min() > 0.2 * h.regret_bound(T)                              # the adversary does force a substantial fraction of the bound
    with pytest.raises(ValueError):
        h.update([2, 0, 0, 0])


def test_expert_aggregation_follows_the_better_model_with_regret_inside_the_bound():
    p = cm.simulate_panel(n_assets=30, n_days=500, truth="linear", strength=0.3, seed=3)
    preds = {m: cm.walk_forward(p, (lambda m=m: cm.make_model(m)), None, 200, 50) for m in ("naive", "ridge", "tree")}
    r = on.expert_aggregation(preds, p.y, horizon=1)
    assert r["regret"] <= r["bound_no_delay"] + 1e-9
    assert r["weights"].iloc[-1].idxmax() == "ridge" and r["mean_ic_aggregate"] > 0.6 * r["mean_ic_models"]["ridge"]


def test_ewc_closed_form_matches_a_numerical_minimiser_and_its_limits():
    rng = np.random.default_rng(0)
    p = 3
    Xa, Xb = rng.standard_normal((300, p)), rng.standard_normal((300, p)) @ np.diag([1.0, 2.0, 0.5])
    ya, yb = Xa @ np.array([1.0, 0.0, -1.0]) + 0.1 * rng.standard_normal(300), Xb @ np.array([-1.0, 0.5, 1.0]) + 0.1 * rng.standard_normal(300)
    Sb, mb, F = Xb.T @ Xb / 300, Xb.T @ yb / 300, Xa.T @ Xa / 300
    th_a = np.linalg.solve(F, Xa.T @ ya / 300)
    for lam in (0.0, 1.0, 50.0):
        closed = on.ewc_solution(Sb, mb, th_a, F, lam)
        num = minimize(lambda t: 0.5 * t @ Sb @ t - mb @ t + 0.5 * lam * (t - th_a) @ F @ (t - th_a), np.zeros(p), method="BFGS", options={"gtol": 1e-12}).x
        assert np.allclose(closed, num, atol=1e-6)
    assert np.allclose(on.ewc_solution(Sb, mb, th_a, F, 1e9), th_a, atol=1e-6)
    assert np.allclose(on.ewc_solution(Sb, mb, th_a, F, 0.0), np.linalg.solve(Sb, mb))


def test_continual_strategies_forgetting_ordering():
    rng = np.random.default_rng(2)
    p = 4
    thetas = [np.array([1.0, 0, 0, 0]), np.array([0, 1.0, 0, 0]), np.array([0, 0, 1.0, 0])]               # tasks with different relevant features
    tasks = [(rng.standard_normal((400, p)), None) for _ in thetas]
    tasks = [(X, X @ th + 0.2 * rng.standard_normal(400)) for (X, _), th in zip(tasks, thetas)]
    f = {s: on.continual_linear(tasks, s, lam=200.0, replay_frac=0.3) for s in ("finetune", "replay", "ewc", "joint")}
    assert f["finetune"]["mean_forgetting"] > 0.5                                             # learning task B alone erases task A
    assert f["ewc"]["mean_forgetting"] < 0.5 * f["finetune"]["mean_forgetting"] and f["replay"]["mean_forgetting"] < 0.7 * f["finetune"]["mean_forgetting"]
    assert on.continual_linear(tasks, "replay", replay_frac=1.0)["mean_forgetting"] == pytest.approx(f["joint"]["mean_forgetting"], abs=1e-9)      # replaying everything is joint training
    assert f["joint"]["mean_forgetting"] < 0.5 * f["finetune"]["mean_forgetting"]
    assert f["finetune"]["mse"][0, 0] == pytest.approx(f["joint"]["mse"][0, 0])                  # the first task is learned identically by everyone
    with pytest.raises(ValueError):
        on.continual_linear(tasks, "magic")


def test_model_decay_alarms_after_a_concept_shift_and_not_before_it():
    shift = cm.simulate_panel(n_assets=40, n_days=1000, truth="linear", strength=0.35, concept_shift=True, shift_at=0.65, seed=4)
    pred = cm.walk_forward(shift, lambda: cm.make_model("ridge"), None, 300, 126, window="rolling", rolling=2000)
    r = on.model_decay(pred, shift.y, burn_in=120, arl0=500)
    ci = r["cusum"]["alarm_date"]
    assert ci is not None and ci > shift.dates[int(0.65 * 1000)]                           # the alarm comes after the shift, not before it
    assert r["monitored_mean_ic"] < r["reference"]["mean"]


def test_champion_challenger_decides_only_when_there_is_evidence():
    p = cm.simulate_panel(n_assets=40, n_days=700, truth="linear", strength=0.3, seed=5)
    ridge = cm.walk_forward(p, lambda: cm.make_model("ridge"), None, 250, 50)
    naive = cm.walk_forward(p, lambda: cm.make_model("naive"), None, 250, 50)
    r = on.champion_challenger(naive, ridge, p.y)
    assert r["verdict"] == "B better" and r["b_better_first_index"] is not None
    assert on.champion_challenger(ridge, naive, p.y)["verdict"] == "A better"
    same = on.champion_challenger(ridge, ridge * 1.0, p.y)
    assert same["verdict"] == "no decision"
    null = cm.simulate_panel(n_assets=30, n_days=500, truth="null", seed=6)
    a = cm.walk_forward(null, lambda: cm.make_model("ridge"), None, 200, 50)
    b = cm.walk_forward(null, lambda: cm.make_model("ridge", 1.0), None, 200, 50)
    assert on.champion_challenger(a, b, null.y)["verdict"] == "no decision"
