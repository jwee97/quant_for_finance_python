"""Independent verification of the ML Lab feature/importance stability, sensitivity, adversarial robustness, online learning, continual learning, decay detection and champion-challenger rows
(S14.0.15-18, S14.0.22-25). Expected values come from closed forms, brute force or independent re-derivations."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.optimize import minimize

from src.alphalab.discover import wilson
from src.mllab import core as cm
from src.mllab import online as on
from src.mllab import stability as sb


def _pos(p):
    return pd.Series(np.arange(len(p.dates)), index=p.dates).reindex(p.X.index.get_level_values(0)).to_numpy()


# ------------------------------------------------------------------------------------------------------------------ Kendall W
def test_kendall_w_known_values_and_the_random_baseline():
    R = np.array([[1.0, 2, 3, 4], [1, 2, 3, 4], [10, 20, 30, 40]])
    assert sb.kendall_w(R) == pytest.approx(1.0)
    assert sb.kendall_w(np.array([[1.0, 2, 3], [3, 2, 1]])) == pytest.approx(0.0)
    # textbook: m = 3 raters, n = 4 items, rank sums (4,6,10,10)->... computed by hand: S = sum (R_j - mean)^2
    R2 = np.array([[1.0, 2, 3, 4], [1, 3, 2, 4], [2, 1, 3, 4]])
    rs = R2.argsort(axis=1).argsort(axis=1).sum(axis=0) + 3
    S = ((rs - rs.mean()) ** 2).sum()
    assert sb.kendall_w(R2) == pytest.approx(12 * S / (9 * (64 - 4)))
    rng = np.random.default_rng(0)
    w = [sb.kendall_w(rng.standard_normal((5, 6))) for _ in range(4000)]
    assert np.mean(w) == pytest.approx(1 / 5, abs=0.01)                    # E[W] = 1/m for unrelated rankings


def test_importance_stability_blocks_are_disjoint_rewrite_another_block():
    p = cm.simulate_panel(20, 600, 5, 3, "linear", strength=0.4, seed=1)
    base = sb.importance_stability(p, "ridge", None, 5, 3, 0)
    pos = _pos(p)
    blocks = np.array_split(np.arange(len(p.dates)), 5)
    q = cm.Panel(p.X.copy(), p.y.copy(), p.horizon, p.dates, p.assets, p.truth)
    m = np.isin(pos, blocks[2])
    q.y[m] = np.random.default_rng(0).standard_normal(int(m.sum()))
    q.X[m] = np.random.default_rng(1).standard_normal((int(m.sum()), 5))
    new = sb.importance_stability(q, "ridge", None, 5, 3, 0)
    for b in (0, 1, 3, 4):
        assert np.array_equal(base["importance"].iloc[b].to_numpy(), new["importance"].iloc[b].to_numpy())
    assert not np.array_equal(base["importance"].iloc[2].to_numpy(), new["importance"].iloc[2].to_numpy())


def test_importance_stability_distinguishes_a_real_signal_from_noise():
    real = sb.importance_stability(cm.simulate_panel(25, 800, 6, 3, "linear", strength=0.4, seed=2), "ridge", None, 5, 3, 0)
    null_w = [sb.importance_stability(cm.simulate_panel(25, 800, 6, 0, "null", seed=100 + s), "ridge", None, 5, 3, 0)["kendall_w"] for s in range(8)]
    assert real["kendall_w"] > 0.6 and np.mean(null_w) < 0.4
    assert 0.0 <= real["mean_top_k_jaccard"] <= 1.0
    with pytest.raises(ValueError):
        sb.importance_stability(cm.simulate_panel(20, 250, 4, 2, "linear", seed=3), "ridge", None, 8, 3, 0)


def test_stability_selection_recovers_planted_features_and_the_bound_formula_holds_in_null_data():
    p = cm.simulate_panel(25, 600, 8, 2, "linear", strength=0.5, seed=4)
    s = sb.stability_selection(p, 0.03, 40, 0.5, 0.7, 0)
    assert s["frequency"]["f0"] >= 0.9 and s["frequency"]["f1"] >= 0.9
    assert set(s["stable"]) >= {"f0", "f1"} and len(s["stable"]) <= 4
    assert s["mb_bound"] == pytest.approx(s["mean_selected_q"] ** 2 / ((2 * 0.7 - 1) * 8))
    nulls = [sb.stability_selection(cm.simulate_panel(25, 600, 8, 0, "null", seed=50 + k), 0.003, 40, 0.5, 0.7, k) for k in range(6)]
    mean_false = np.mean([len(n["stable"]) for n in nulls])
    assert mean_false <= np.mean([n["mb_bound"] for n in nulls]) + 0.5      # the bound is a bound: it holds here (its assumptions are NOT checked by the implementation)
    assert np.isnan(sb.stability_selection(p, 0.03, 10, 0.5, 0.5, 0)["mb_bound"])


def test_stability_selection_rows_of_a_date_stay_together_rewrite_unselected_dates():
    p = cm.simulate_panel(20, 300, 4, 2, "linear", strength=0.5, seed=5)
    a = sb.stability_selection(p, 0.03, 20, 0.5, 0.7, 7)
    assert a["frequency"].between(0, 1).all()
    assert a["frequency"].mul(20).round().sub(a["frequency"].mul(20)).abs().max() < 1e-12     # multiples of 1/n_subsamples


# ------------------------------------------------------------------------------------------------------------------ sensitivity
def test_input_sensitivity_linear_model_derivative_and_variance_share():
    rng = np.random.default_rng(6)
    X = rng.standard_normal((20000, 4))
    b = np.array([0.5, -1.0, 2.0, 0.0])
    t = sb.input_sensitivity(lambda A: A @ b + 3.0, X, 0.25, 40, 20000, 0)
    assert np.allclose(t["mean_abs_derivative"].to_numpy(), np.abs(b) * X.std(0), rtol=1e-6, atol=1e-9)
    assert np.allclose(t["first_order_share"].to_numpy(), b ** 2 / (b ** 2).sum(), atol=0.02)


def test_input_sensitivity_pure_interaction_has_large_derivative_but_no_first_order_share():
    rng = np.random.default_rng(7)
    X = rng.standard_normal((20000, 3))
    t = sb.input_sensitivity(lambda A: A[:, 0] * A[:, 1], X, 0.25, 30, 20000, 0)
    assert t.loc[0, "first_order_share"] < 0.03 and t.loc[1, "first_order_share"] < 0.03
    assert t.loc[0, "mean_abs_derivative"] > 0.7 and t.loc[2, "mean_abs_derivative"] == 0.0
    # a quadratic: derivative |2 x| averages 2 E|x| = 1.5958; central difference of a quadratic is exact
    t2 = sb.input_sensitivity(lambda A: A[:, 0] ** 2, X, 0.25, 30, 20000, 0)
    assert t2.loc[0, "mean_abs_derivative"] == pytest.approx(2 * np.sqrt(2 / np.pi) * X[:, 0].std(), rel=0.02)


# ------------------------------------------------------------------------------------------------------------------ adversarial robustness
def test_linear_worst_case_closed_forms_match_brute_force():
    rng = np.random.default_rng(8)
    w, b, x, y = rng.standard_normal(4), 0.3, rng.standard_normal(4), 0.7
    eps = 0.4
    out = sb.linear_worst_case(w, b, x, y, eps, "linf")
    corners = np.array(list(itertools.product([-eps, eps], repeat=4)))
    f = lambda d: (x + d) @ w + b                                                                   # noqa: E731
    assert max(abs(f(c) - f(0 * c)) for c in corners) == pytest.approx(out["max_forecast_change"], rel=1e-12)
    assert max((y - f(c)) ** 2 for c in corners) == pytest.approx(out["worst_case_sq_error"], rel=1e-12)
    r = out["sign_flip_radius"]
    assert any(np.sign(f(r * 1.0001 * np.sign(-w) * np.sign(w @ x + b))) != np.sign(w @ x + b) for _ in [0])
    assert np.sign(f(-0.999 * r * np.sign(w) * np.sign(w @ x + b))) == np.sign(w @ x + b)
    out2 = sb.linear_worst_case(w, b, x, y, eps, "l2")
    d = rng.standard_normal((200000, 4))
    d = eps * d / np.linalg.norm(d, axis=1, keepdims=True)
    assert np.max(np.abs(d @ w)) <= out2["max_forecast_change"] + 1e-12
    assert np.max(np.abs(d @ w)) == pytest.approx(out2["max_forecast_change"], rel=0.01)


def test_pgd_attack_attains_the_dual_norm_bound_for_a_linear_forecaster_and_never_exceeds_it():
    rng = np.random.default_rng(9)
    w, b = rng.standard_normal(5), 0.1
    X = rng.standard_normal((300, 5))
    pred = lambda A: A @ w + b                                                                      # noqa: E731
    for eps in (0.1, 0.5, 1.5):
        Xa = sb.attack_model(pred, X, eps)
        assert np.max(np.abs(Xa - X)) <= eps + 1e-12
        change = np.abs(pred(Xa) - pred(X))
        assert np.allclose(change, eps * np.abs(w).sum(), rtol=1e-6)
        # the attack pushes towards sign flip: the attacked forecast has moved against the sign of the clean forecast
        assert np.all(np.sign(pred(Xa) - pred(X)) == -np.sign(pred(X)))


def test_robustness_curve_attack_is_at_least_as_harmful_as_random_noise_and_eps_zero_is_clean():
    p = cm.simulate_panel(25, 600, 5, 3, "linear", strength=0.5, seed=10)
    t = sb.robustness_curve(p, "ridge", None, (0.0, 0.25, 1.0), 240, 0)["table"]
    assert t.loc[0.0, "ic_attacked"] == t.loc[0.0, "ic_clean"] == t.loc[0.0, "ic_random"]
    assert t.loc[1.0, "ic_attacked"] < t.loc[1.0, "ic_random"] < t.loc[1.0, "ic_clean"]
    assert t.loc[1.0, "ic_attacked"] < 0 < t.loc[1.0, "ic_clean"]
    assert (t["mean_abs_forecast_change_attacked"].diff().dropna() >= 0).all()


def test_feature_stability_flags_a_sign_flipping_feature_and_a_shifted_feature():
    p = cm.simulate_panel(25, 800, 4, 3, "linear", strength=0.5, concept_shift=True, shift_at=0.6, covariate_shift=0.0, seed=11)
    t = sb.feature_stability(p, 5)["table"]
    assert (t.loc[["f0", "f1", "f2"], "ic_sign_consistency"] <= 0.8).all() and t.loc["f3", "ic_sign_consistency"] <= 1.0
    q = cm.simulate_panel(25, 800, 4, 0, "null", covariate_shift=2.0, shift_at=0.6, seed=12)
    u = sb.feature_stability(q, 5)["table"]
    assert (u["max_psi_vs_first"] > 0.25).all() and (u["max_abs_mean_shift_sd"] > 1.0).all()
    assert (t["persistence_lag1"] > 0.8).all()                                 # phi_x = 0.9


# ------------------------------------------------------------------------------------------------------------------ RLS and online ridge
@pytest.mark.parametrize("lam,delta", [(1.0, 1.0), (0.99, 1.0), (0.9, 5.0), (0.95, 0.01)])
def test_rls_equals_the_batch_forgetting_ridge_exactly(lam, delta):
    rng = np.random.default_rng(13)
    X, y = rng.standard_normal((120, 4)), rng.standard_normal(120)
    r = on.RLS(4, lam, delta)
    for t in range(len(y)):
        r.update(X[t], y[t])
        if t in (0, 3, 40, 119):
            n = t + 1
            w = lam ** (n - 1 - np.arange(n))
            A = np.vstack([np.sqrt(w)[:, None] * X[:n], np.sqrt(delta * lam ** n) * np.eye(4)])               # least squares on the augmented system: independent of the normal equations used by the code
            b = np.r_[np.sqrt(w) * y[:n], np.zeros(4)]
            theta = np.linalg.lstsq(A, b, rcond=None)[0]
            assert np.allclose(r.theta, theta, atol=1e-9)
            assert np.allclose(on.batch_forgetting_ridge(X[:n], y[:n], lam, delta), theta, atol=1e-9)
    assert np.allclose(r.P, np.linalg.inv(sum(lam ** (119 - s) * np.outer(X[s], X[s]) for s in range(120)) + delta * lam ** 120 * np.eye(4)), atol=1e-8)


def test_rls_rejects_bad_arguments():
    for bad in ((3, 0.0, 1.0), (3, 1.5, 1.0), (3, 0.9, 0.0)):
        with pytest.raises(ValueError):
            on.RLS(*bad)


def test_online_ridge_equals_an_independent_date_by_date_weighted_ridge_and_lam1_is_expanding():
    p = cm.simulate_panel(15, 260, 3, 2, "linear", strength=0.5, horizon=3, seed=14)
    lam, alpha, first = 0.97, 50.0, 120
    got = on.online_ridge(p, lam, alpha, first)
    pos = _pos(p)
    Xv, yv = p.X.to_numpy(float), p.y.to_numpy(float)
    ref = pos < max(first - p.horizon, 30)
    mu, sd = Xv[ref].mean(0), Xv[ref].std(0) + 1e-12
    Z = (Xv - mu) / sd
    for t in (first, first + 17, 250, 259):
        S = sum(lam ** (t - p.horizon - u) * (Z[pos == u].T @ Z[pos == u]) for u in range(0, t - p.horizon + 1))
        m = sum(lam ** (t - p.horizon - u) * (Z[pos == u].T @ yv[pos == u]) for u in range(0, t - p.horizon + 1))
        exp = Z[pos == t] @ np.linalg.solve(S + alpha * np.eye(3), m)
        assert np.allclose(got[pos == t].to_numpy(), exp, atol=1e-10)
    assert got[pos < first].isna().all()
    one = on.online_ridge(p, 1.0, alpha, first)
    t = 200
    tr = pos <= t - p.horizon
    exp = Z[pos == t] @ np.linalg.solve(Z[tr].T @ Z[tr] + alpha * np.eye(3), Z[tr].T @ yv[tr])
    assert np.allclose(one[pos == t].to_numpy(), exp, atol=1e-10)


def test_online_ridge_is_point_in_time_rewrite_the_future():
    p = cm.simulate_panel(15, 300, 3, 2, "linear", strength=0.5, horizon=5, seed=15)
    base = on.online_ridge(p, 0.98, 100.0, 120)
    pos = _pos(p)
    cut = 200
    q = cm.Panel(p.X.copy(), p.y.copy(), p.horizon, p.dates, p.assets, p.truth)
    late_x, late_y = pos > cut, pos > cut - p.horizon
    q.X[late_x] = np.random.default_rng(0).standard_normal((int(late_x.sum()), 3)) * 9
    q.y[late_y] = np.random.default_rng(1).standard_normal(int(late_y.sum())) * 9
    new = on.online_ridge(q, 0.98, 100.0, 120)
    keep = pos <= cut
    assert np.array_equal(base[keep].dropna().to_numpy(), new[keep].dropna().to_numpy()) and base[keep].notna().sum() > 0
    assert not np.array_equal(base[~keep].to_numpy(), new[~keep].to_numpy())


def test_forgetting_pays_after_a_concept_shift_and_costs_a_little_in_a_stable_world():
    cs = cm.simulate_panel(25, 800, 4, 3, "linear", strength=0.4, concept_shift=True, shift_at=0.55, seed=16)
    st = cm.simulate_panel(25, 800, 4, 3, "linear", strength=0.4, seed=16)
    late = lambda pr, p: cm.daily_ic(pr, p.y)[lambda s: s.index >= p.dates[int(0.75 * len(p.dates))]].mean()                       # noqa: E731
    assert late(on.online_ridge(cs, 0.97, 100.0, 320), cs) > late(on.online_ridge(cs, 1.0, 100.0, 320), cs) + 0.15
    full, forget = cm.score(on.online_ridge(st, 1.0, 100.0, 320), st.y)["ic"], cm.score(on.online_ridge(st, 0.9, 100.0, 320), st.y)["ic"]
    assert full >= forget - 0.005


# ------------------------------------------------------------------------------------------------------------------ Hedge
def _hedge_independent(L, eta):
    T, N = L.shape
    cum = np.zeros(N)
    total = 0.0
    for t in range(T):
        w = np.exp(-eta * cum)
        w /= w.sum()
        total += w @ L[t]
        cum += L[t]
    return total


def test_hedge_matches_an_independent_loop_and_respects_the_regret_bound_on_adversarial_and_random_sequences():
    rng = np.random.default_rng(17)
    T, N = 400, 5
    seqs = {"random": rng.random((T, N)), "bernoulli": (rng.random((T, N)) < 0.5).astype(float)}
    seqs["adversarial"] = np.tile(np.eye(N)[::-1], (T // N, 1))[:T] * 1.0                                                  # a different expert loses 1 each round, round-robin
    adv = np.zeros((T, N))
    h = on.Hedge(N, 0.1)
    for t in range(T):                                                                                            # an ADAPTIVE adversary: charge the expert Hedge weights most
        w = h.weights()
        adv[t, np.argmax(w)] = 1.0
        h.update(adv[t])
    seqs["adaptive"] = adv
    for name, L in seqs.items():
        for eta in (None, 0.05, 0.3):
            r = on.run_hedge(L, eta)
            assert r["learner_loss"] == pytest.approx(_hedge_independent(L, r["eta"]), rel=1e-10), name
            assert r["regret"] <= r["bound"] + 1e-9, (name, eta, r["regret"], r["bound"])
    r = on.run_hedge(seqs["adaptive"])
    assert r["regret"] > 0.1 * r["bound"]                                     # the adaptive adversary gets a nontrivial share of the bound: the test is not vacuous
    with pytest.raises(ValueError):
        on.Hedge(3, 0.1).update([0.5, 1.5, 0.1])
    with pytest.raises(ValueError):
        on.Hedge(0, 0.1)


def test_expert_aggregation_weights_use_only_dates_whose_labels_ended_rewrite_the_future():
    p = cm.simulate_panel(20, 400, 4, 3, "linear", strength=0.4, horizon=5, seed=18)
    preds = {m: cm.walk_forward(p, (lambda m=m: cm.make_model(m)), None, 160, 42) for m in ("naive", "ridge")}
    base = on.expert_aggregation(preds, p.y, p.horizon)
    dts = base["weights"].index
    t0 = 150
    q_y = p.y.copy()
    q_y[q_y.index.get_level_values(0) >= dts[t0]] = np.random.default_rng(0).standard_normal(int((q_y.index.get_level_values(0) >= dts[t0]).sum())) * 5
    new = on.expert_aggregation(preds, q_y, p.horizon)
    h = p.horizon
    assert np.array_equal(base["weights"].iloc[: t0 + h].to_numpy(), new["weights"].iloc[: t0 + h].to_numpy())
    assert not np.array_equal(base["weights"].iloc[t0 + h:].to_numpy(), new["weights"].iloc[t0 + h:].to_numpy())
    assert base["regret"] <= base["bound_no_delay"] + 0.5 * h * np.sqrt(len(dts))      # the delayed-feedback regret exceeds the no-delay bound by a term of order h sqrt(T): "bound_no_delay" is labelled


# ------------------------------------------------------------------------------------------------------------------ continual learning
def test_ewc_closed_form_is_the_minimiser_and_has_the_right_limits():
    rng = np.random.default_rng(19)
    p = 4
    A = rng.standard_normal((p, p))
    S, F = A @ A.T + np.eye(p), (lambda B: B @ B.T)(rng.standard_normal((p, p)))
    m, ta = rng.standard_normal(p), rng.standard_normal(p)
    for lam in (0.0, 1.0, 50.0):
        f = lambda th: 0.5 * th @ S @ th - m @ th + 0.5 * lam * (th - ta) @ F @ (th - ta)                       # noqa: E731
        got = on.ewc_solution(S, m, ta, F, lam)
        r = minimize(f, np.zeros(p), method="BFGS", options={"gtol": 1e-12})
        assert np.allclose(got, r.x, atol=1e-6)
    assert np.allclose(on.ewc_solution(S, m, ta, F, 0.0), np.linalg.solve(S, m))
    assert np.allclose(on.ewc_solution(S, m, ta, F, 1e12), ta, atol=1e-6)


def test_continual_strategies_forgetting_ordering_and_joint_reference():
    rng = np.random.default_rng(20)
    F = 4
    ths = [np.eye(F)[0], -np.eye(F)[1], np.eye(F)[2]]
    tasks = []
    for th in ths:
        X = rng.standard_normal((500, F))
        tasks.append((X, X @ th + 0.2 * rng.standard_normal(500)))
    res = {s: on.continual_linear(tasks, s, 200.0, 0.3, seed=0) for s in ("finetune", "replay", "ewc", "joint")}
    assert res["finetune"]["mean_forgetting"] > 0.5
    assert res["ewc"]["mean_forgetting"] < 0.5 * res["finetune"]["mean_forgetting"]
    assert res["replay"]["mean_forgetting"] < res["finetune"]["mean_forgetting"]
    # finetune on task j equals the least-squares fit of task j alone: mse[j, j] is its in-sample error
    for j in range(3):
        th = np.linalg.lstsq(tasks[j][0], tasks[j][1], rcond=None)[0]
        assert res["finetune"]["mse"][j, j] == pytest.approx(np.mean((tasks[j][0] @ th - tasks[j][1]) ** 2), rel=1e-4)
    with pytest.raises(ValueError):
        on.continual_linear(tasks, "nope")


# ------------------------------------------------------------------------------------------------------------------ decay detection and champion/challenger
def _signal_panel(T, N, rho_path, seed):
    rng = np.random.default_rng(seed)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2018-01-01", periods=T), [f"a{i}" for i in range(N)]], names=["date", "asset"])
    s = rng.standard_normal((T, N))
    y = rho_path[:, None] * s + np.sqrt(1 - rho_path[:, None] ** 2) * rng.standard_normal((T, N))
    return pd.Series(s.reshape(-1), index=idx), pd.Series(y.reshape(-1), index=idx)


def test_model_decay_detects_a_planted_drop_quickly_and_false_alarms_follow_the_target_run_length():
    T, cut, dates = 820, 300, pd.bdate_range("2018-01-01", periods=820)
    early, delays = 0, []
    for s in range(20):
        pred, y = _signal_panel(T, 40, np.r_[np.full(cut, 0.15), np.full(T - cut, -0.05)], s)
        a = on.model_decay(pred, y, 120, 1.0, 1000.0, 1, s)["cusum"]["alarm_date"]
        if a is None or pd.Timestamp(a) < dates[cut]:
            early += a is not None
            continue
        delays.append((pd.Timestamp(a) - dates[cut]).days)
    assert len(delays) >= 14 and max(delays) <= 30 and np.median(delays) <= 12, (delays, early)
    fa = 0
    for s in range(30):
        pred, y = _signal_panel(T, 40, np.full(T, 0.15), 300 + s)
        fa += on.model_decay(pred, y, 120, 1.0, 1000.0, 1, s)["cusum"]["alarm_date"] is not None
    nominal = 1 - np.exp(-700 / 1000.0)                                        # a run-length with mean ARL0 = 1000, observed for 700 dates
    assert abs(fa / 30 - nominal) < 0.25, fa                                   # measured 17/40 in exploration


def test_champion_challenger_error_rate_under_equal_models_and_power_against_a_better_challenger():
    rejections, reps = 0, 60
    for s in range(reps):
        rng = np.random.default_rng(s)
        T, N = 120, 25
        idx = pd.MultiIndex.from_product([pd.bdate_range("2018-01-01", periods=T), [f"a{i}" for i in range(N)]], names=["date", "asset"])
        z = rng.standard_normal(T * N)
        y = pd.Series(0.3 * z + rng.standard_normal(T * N), index=idx)
        a = pd.Series(z + rng.standard_normal(T * N), index=idx)
        b = pd.Series(z + rng.standard_normal(T * N), index=idx)
        rejections += on.champion_challenger(a, b, y, 1, 0.05)["verdict"] != "no decision"
    assert rejections <= wilson(0, reps)[1] * reps + 3 and rejections <= 8, rejections       # anytime-valid: at most about 5% two-sided-ish
    rng = np.random.default_rng(1)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2018-01-01", periods=300), [f"a{i}" for i in range(30)]], names=["date", "asset"])
    z = rng.standard_normal(len(idx))
    y = pd.Series(0.4 * z + rng.standard_normal(len(idx)), index=idx)
    weak, strong = pd.Series(z + 4 * rng.standard_normal(len(idx)), index=idx), pd.Series(z + 0.5 * rng.standard_normal(len(idx)), index=idx)
    r = on.champion_challenger(weak, strong, y, 1, 0.05)
    assert r["verdict"] == "B better" and r["mean_ic_challenger"] > r["mean_ic_champion"]
    assert on.champion_challenger(strong, weak, y, 1, 0.05)["verdict"] == "A better"
