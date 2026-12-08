"""Independent verification of the ML Lab distribution-shift, transfer and domain-adaptation rows (S14.0.05-08). Every expected value below is derived here from first principles (closed-form Gaussian
integrals, brute-force loops, an independent CORAL built on scipy's matrix square root), not read back from the implementation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import sqrtm
from sklearn.linear_model import Ridge

from src.alphalab.discover import wilson
from src.mllab import core as cm
from src.mllab import shift as sh


# ------------------------------------------------------------------------------------------------------------------ MMD
def _mmd_bruteforce(A, B, s):
    k = lambda u, v: np.exp(-np.sum((u - v) ** 2) / (2 * s * s))                                  # noqa: E731
    n, m = len(A), len(B)
    kaa = sum(k(A[i], A[j]) for i in range(n) for j in range(n) if i != j) / (n * (n - 1))
    kbb = sum(k(B[i], B[j]) for i in range(m) for j in range(m) if i != j) / (m * (m - 1))
    kab = sum(k(A[i], B[j]) for i in range(n) for j in range(m)) / (n * m)
    return kaa + kbb - 2 * kab


def test_mmd2_unbiased_equals_the_brute_force_u_statistic():
    rng = np.random.default_rng(0)
    A, B = rng.standard_normal((14, 3)), rng.standard_normal((11, 3)) + 0.4
    assert sh.mmd2_unbiased(A, B, 1.3) == pytest.approx(_mmd_bruteforce(A, B, 1.3), abs=1e-12)


def test_mmd2_expectation_matches_a_closed_form_derived_by_quadrature():
    """E k(X, X') for X, X' ~ N(m1, 1), N(m2, 1) by 2-d Gauss-Hermite quadrature, independent of the formula in the docstring."""
    s, d = 1.5, 1.2
    gh_x, gh_w = np.polynomial.hermite_e.hermegauss(80)
    gh_w = gh_w / gh_w.sum()

    def ek(m1, m2):
        X, Y = np.meshgrid(gh_x + m1, gh_x + m2, indexing="ij")
        return float(np.sum(np.outer(gh_w, gh_w) * np.exp(-((X - Y) ** 2) / (2 * s * s))))
    truth = ek(0, 0) + ek(d, d) - 2 * ek(0, d)
    closed = 2 * np.sqrt(s * s / (s * s + 2)) * (1 - np.exp(-d * d / (2 * (s * s + 2))))
    assert truth == pytest.approx(closed, rel=1e-9)
    rng = np.random.default_rng(1)
    est = [sh.mmd2_unbiased(rng.standard_normal((150, 1)), rng.standard_normal((150, 1)) + d, s) for _ in range(300)]
    se = np.std(est, ddof=1) / np.sqrt(len(est))
    assert abs(np.mean(est) - truth) < 4 * se


def test_mmd2_unbiased_has_mean_zero_under_the_null():
    rng = np.random.default_rng(2)
    est = [sh.mmd2_unbiased(rng.standard_normal((60, 2)), rng.standard_normal((60, 2)), 1.0) for _ in range(400)]
    assert abs(np.mean(est)) < 4 * np.std(est, ddof=1) / np.sqrt(len(est))


# ------------------------------------------------------------------------------------------------------------------ size and power on iid data
def test_c2st_and_mmd_are_calibrated_on_iid_data_and_have_power():
    rng = np.random.default_rng(3)
    rej_c, rej_m = 0, 0
    reps = 40
    for r in range(reps):
        A, B = rng.standard_normal((150, 3)), rng.standard_normal((150, 3))
        rej_c += sh.c2st(A, B, "logistic", 4, 39, seed=r)["p_value"] < 0.05
        rej_m += sh.mmd_test(A, B, 39, seed=r)["p_value"] < 0.05
    lo, hi = wilson(0, reps)[0], 0.0
    assert rej_c <= 7 and rej_m <= 7, (rej_c, rej_m)          # nominal 5% of 40 = 2; an upper bound that a calibrated test passes with probability > 0.99
    A, B = rng.standard_normal((200, 3)), rng.standard_normal((200, 3)) + 0.6
    assert sh.c2st(A, B, "logistic", 4, 39, seed=0)["p_value"] < 0.05
    assert sh.mmd_test(A, B, 39, seed=0)["p_value"] < 0.05


def _null_panel_rejections(phi_x: float, reps: int = 30):
    """Rejections at 5% of the joint tests on stationary panels with NO shift. The joint tests are given the block ids of the lab's own path (detect_shift): the permutation is over blocks of dates."""
    out = {"c2st": 0, "mmd": 0}
    for s in range(reps):
        p = cm.simulate_panel(20, 300, 5, 0, "null", phi_x=phi_x, seed=900 + s)
        d = p.dates
        di = p.X.index.get_level_values(0)
        cut = d[int(0.6 * len(d))]
        rdf, ndf = p.X[di < cut], p.X[di >= cut]
        ref, new = rdf.to_numpy(), ndf.to_numpy()
        ga, gb, _ = sh.panel_block_groups(rdf, ndf)
        rng = np.random.default_rng(s)
        ia, ib = np.sort(rng.choice(len(ref), 600, replace=False)), np.sort(rng.choice(len(new), 600, replace=False))
        a, b = ref[ia], new[ib]
        out["c2st"] += sh.c2st(a, b, "logistic", 4, 39, seed=s, groups=(ga[ia], gb[ib]))["p_value"] < 0.05
        out["mmd"] += sh.mmd_test(a, b, 39, seed=s, groups=(ga[ia], gb[ib]))["p_value"] < 0.05
    return out


def test_joint_shift_tests_are_calibrated_on_a_stationary_panel_with_iid_features():
    rej = _null_panel_rejections(0.0, 24)
    assert rej["c2st"] <= 6 and rej["mmd"] <= 6, rej                   # a positive control: with no persistence the tests are fine


def test_joint_shift_tests_keep_their_size_on_the_labs_own_persistent_null_panel():
    rej = _null_panel_rejections(0.9, 30)
    assert rej["c2st"] <= 8 and rej["mmd"] <= 8, rej


def test_the_documented_block_permutation_parameter_exists():
    import inspect
    assert "groups" in inspect.signature(sh.c2st).parameters and "groups" in inspect.signature(sh.mmd_test).parameters      # the block permutation exists (it was documented but missing)
    assert "block" in inspect.signature(sh.detect_shift).parameters and "block" in (sh.__doc__ or "")


def test_feature_level_ks_with_effective_sample_sizes_keeps_its_size_on_the_persistent_null_panel():
    """The per-feature KS (reused ml.drift with effective n) is the part that does cope with persistence: BH rejections on a stationary panel are rare."""
    rej = 0
    for s in range(20):
        p = cm.simulate_panel(20, 300, 5, 0, "null", seed=700 + s)
        di = p.X.index.get_level_values(0)
        cut = p.dates[int(0.6 * len(p.dates))]
        t = sh.feature_shift_table(p.X[di < cut], p.X[di >= cut])
        rej += bool(t["bh_reject"].any())
    assert rej <= 4, rej


def test_feature_ks_and_psi_find_a_planted_mean_shift():
    p = cm.simulate_panel(20, 400, 5, 0, "null", covariate_shift=1.5, shift_at=0.6, seed=4)
    di = p.X.index.get_level_values(0)
    cut = p.dates[int(0.6 * len(p.dates))]
    t = sh.feature_shift_table(p.X[di < cut], p.X[di >= cut])
    assert t["bh_reject"].all() and (t["psi"] > 0.25).all()
    assert (t["mean_shift_sd"] > 0.7).all()


# ------------------------------------------------------------------------------------------------------------------ importance weights
def test_importance_weights_recover_the_true_density_ratio_for_a_gaussian_mean_shift():
    rng = np.random.default_rng(5)
    delta = 1.0
    Xs, Xt = rng.standard_normal((6000, 1)), rng.standard_normal((6000, 1)) + delta
    w = sh.importance_weights(Xs, Xt, clip=1e9, c=1e6)["weights"]
    true = np.exp(delta * Xs[:, 0] - delta ** 2 / 2)                       # N(delta, 1) / N(0, 1) at x
    true = true / true.mean()
    assert np.corrcoef(w, true)[0, 1] > 0.99
    assert np.max(np.abs(np.log(w) - np.log(true))) < 0.25


def test_importance_weights_are_flat_when_there_is_no_shift_and_the_ess_formula_holds():
    rng = np.random.default_rng(6)
    Xs, Xt = rng.standard_normal((3000, 3)), rng.standard_normal((3000, 3))
    out = sh.importance_weights(Xs, Xt)
    w = out["weights"]
    assert w.mean() == pytest.approx(1.0, abs=1e-12)
    assert out["ess"] == pytest.approx(w.sum() ** 2 / (w ** 2).sum(), rel=1e-12)
    assert out["ess_share"] > 0.95
    assert w.std() < 0.2


def test_importance_weighting_gives_the_target_optimal_fit_under_covariate_shift():
    """Shimodaira (2000): weighting by p_t/p_s makes the misspecified linear fit target-optimal. Use the exact density ratio as an oracle and compare with the platform's estimate."""
    rng = np.random.default_rng(7)
    f = lambda x: np.sin(1.5 * x[:, 0])                                   # noqa: E731
    delta, sdt = 1.0, 1.0                                                  # a pure mean shift: the log density ratio is linear, which the logistic discriminator represents exactly
    xs = rng.standard_normal((20000, 1))
    xt = delta + sdt * rng.standard_normal((20000, 1))
    ys, yt = f(xs) + 0.2 * rng.standard_normal(len(xs)), f(xt) + 0.2 * rng.standard_normal(len(xt))
    from scipy import stats as st
    wt = st.norm.pdf(xs[:, 0], delta, sdt) / st.norm.pdf(xs[:, 0], 0, 1)
    mse = lambda m: float(np.mean((m.predict(xt) - yt) ** 2))               # noqa: E731
    m0 = Ridge(alpha=1e-6).fit(xs, ys)
    m_oracle_w = Ridge(alpha=1e-6).fit(xs, ys, sample_weight=wt)
    m_est_w = Ridge(alpha=1e-6).fit(xs, ys, sample_weight=sh.importance_weights(xs, xt)["weights"])
    m_target = Ridge(alpha=1e-6).fit(xt, yt)
    assert mse(m_oracle_w) < mse(m0) * 0.85
    assert mse(m_est_w) < mse(m0) * 0.9
    assert mse(m_est_w) < mse(m_oracle_w) * 1.15
    assert mse(m_target) <= mse(m_oracle_w) + 1e-9


# ------------------------------------------------------------------------------------------------------------------ CORAL
def _coral_independent(Xs, Xt, eps, align_mean=False):
    d = Xs.shape[1]
    Cs = np.cov(Xs, rowvar=False).reshape(d, d) + eps * np.eye(d)
    Ct = np.cov(Xt, rowvar=False).reshape(d, d) + eps * np.eye(d)
    A = (np.linalg.inv(sqrtm(Cs)) @ sqrtm(Ct)).real
    return (Xs - Xs.mean(0)) @ A + (Xt.mean(0) if align_mean else Xs.mean(0))


def test_coral_matches_an_independent_implementation_and_aligns_the_covariance_exactly():
    rng = np.random.default_rng(8)
    Xs = rng.standard_normal((500, 4)) @ rng.standard_normal((4, 4))
    Xt = rng.standard_normal((400, 4)) @ rng.standard_normal((4, 4)) + 2.0
    for eps in (0.0, 1e-6, 1.0):
        assert np.allclose(sh.coral(Xs, Xt, eps), _coral_independent(Xs, Xt, eps), atol=1e-9)
    Z = sh.coral(Xs, Xt, 0.0)
    assert np.allclose(np.cov(Z, rowvar=False), np.cov(Xt, rowvar=False), atol=1e-9)
    assert np.allclose(Z.mean(0), Xs.mean(0))                             # documented: the mean is NOT aligned
    assert np.allclose(sh.coral(Xs, Xs, 0.0), Xs, atol=1e-9)             # identity when the covariances agree


def test_the_reported_coral_degradation_under_covariate_shift_is_a_property_of_the_method_not_a_bug():
    """MSE(CORAL) 1.64 against 0.53 unadapted: reproduce it with an independent CORAL (same number to 1e-9), and show that even aligning the means does not repair it, because the source's
    nonlinear labelling function is re-expressed in re-coloured coordinates."""
    w = sh.covariate_shift_world(4000, 1.5, 0.5, seed=0)
    Xs, ys, Xt, yt = w["Xs"], w["ys"], w["Xt"], w["yt"]
    r = sh.adapt_compare(w)
    mse = lambda Z: float(np.mean((Ridge(alpha=1e-3).fit(Z, ys).predict(Xt) - yt) ** 2))   # noqa: E731
    assert mse(_coral_independent(Xs, Xt, 1e-6)) == pytest.approx(r["mse_coral"], rel=1e-9)
    assert r["mse_coral"] > 2 * r["mse_unadapted"] > 0
    assert mse(_coral_independent(Xs, Xt, 1e-6, align_mean=True)) > r["mse_unadapted"]
    assert r["mse_importance"] < 0.5 * r["mse_unadapted"]                  # the claim that importance weighting pays here
    assert r["mse_oracle"] < r["mse_importance"] * 1.2


def test_no_shift_negative_control_adapters_do_no_harm():
    w = sh.covariate_shift_world(4000, 0.0, 1.0, seed=1)
    r = sh.adapt_compare(w)
    base = r["mse_unadapted"]
    assert abs(r["mse_importance"] - base) < 0.01 * base + 1e-3
    assert abs(r["mse_coral"] - base) < 0.01 * base + 1e-3
    assert abs(r["mse_oracle"] - base) < 0.01 * base + 1e-3
    assert r["ess_share"] > 0.9


# ------------------------------------------------------------------------------------------------------------------ transfer
def test_two_market_world_has_the_stated_coefficient_correlation_and_disjoint_assets():
    for rho in (0.95, 0.0, -0.9):
        w = sh.simulate_two_markets(rho, 10, 300, 5, 0.3, seed=2)
        assert w["coef_correlation"] == pytest.approx(rho, abs=1e-12)
        assert not set(w["source_assets"]) & set(w["target_assets"])
        # demeaned within market and date
        y = w["y"]
        g = y.groupby([y.index.get_level_values(0), [a[0] for a in y.index.get_level_values(1)]]).mean()
        assert np.allclose(g.to_numpy(), 0.0, atol=1e-12)


def test_transfer_verdict_tracks_similarity_in_a_world_with_known_truth():
    neg = sh.cross_market(sh.simulate_two_markets(-0.9, 20, 700, 5, 0.3, seed=0), 0.5, 0.6, 1, 10.0, "model", 0.15)
    assert neg["verdict"] == "negative_transfer" and neg["transfer_ic"] < 0 < neg["scratch_ic"]
    pos = sh.cross_market(sh.simulate_two_markets(0.95, 20, 700, 5, 0.3, seed=0), 0.5, 0.6, 1, 10.0, "model", 0.05)
    assert pos["transfer_ic"] > 0.15 and pos["transfer_ic"] > pos["scratch_ic"] - 0.05      # a tiny target history: transfer is competitive


def test_transfer_source_rows_end_before_the_cutoff_rewrite_the_future():
    """The transfer IC must not move when source-domain rows whose labels end after the source cutoff, and target rows before the evaluation start, are rewritten."""
    w = sh.simulate_two_markets(0.8, 15, 500, 5, 0.3, seed=3)
    base = sh.cross_market(w, 0.5, 0.6, 1, 10.0, "model", None)
    w2 = {**w, "X": w["X"].copy(), "y": w["y"].copy()}
    d = w["dates"]
    cut = d[int(0.5 * len(d))]
    rng = np.random.default_rng(0)
    di = w2["y"].index.get_level_values(0)
    src = np.array([a in set(w["source_assets"]) for a in w2["y"].index.get_level_values(1)])
    late_src = (di >= cut) & src                                        # rows whose label ends after the source cutoff
    w2["y"][late_src] = rng.standard_normal(int(late_src.sum()))
    w2["X"].loc[late_src] = rng.standard_normal((int(late_src.sum()), w2["X"].shape[1]))
    new = sh.cross_market(w2, 0.5, 0.6, 1, 10.0, "model", None)
    assert new["transfer_ic"] == base["transfer_ic"]


def test_transfer_refuses_shared_assets_and_eval_before_cutoff():
    from src.ml import transfer as tr
    w = sh.simulate_two_markets(0.8, 10, 300, 5, 0.3, seed=1)
    d = w["dates"]
    with pytest.raises(tr.TransferError):
        tr.run(w["X"], w["y"], d, w["source_assets"], w["source_assets"][:3] + w["target_assets"], source_end=d[100], eval_start=d[150], lag=0, horizon=1)
    with pytest.raises(tr.TransferError):
        tr.run(w["X"], w["y"], d, w["source_assets"], w["target_assets"], source_end=d[150], eval_start=d[100], lag=0, horizon=1)


def test_temporal_transfer_frozen_model_decays_after_a_concept_shift_and_not_in_a_stable_world():
    st = cm.simulate_panel(25, 700, 5, 3, "linear", strength=0.4, seed=5)
    cs = cm.simulate_panel(25, 700, 5, 3, "linear", strength=0.4, concept_shift=True, shift_at=0.7, seed=5)
    a, b = sh.temporal_transfer(st, "ridge", train_frac=0.4, window=63), sh.temporal_transfer(cs, "ridge", train_frac=0.4, window=63)
    assert abs(a["frozen_first_half"] - a["frozen_second_half"]) < 0.06
    assert b["frozen_second_half"] < -0.1 < 0.15 < b["frozen_first_half"]
    assert b["refit_mean"] > b["frozen_mean"]


def test_temporal_transfer_uses_only_labels_that_had_ended_rewrite_the_future():
    """Labels of dates in (end - horizon, end) are in no training set (their windows had not ended at the fit date) and in no scoring window: rewriting them must leave every number bit-identical."""
    p = cm.simulate_panel(20, 500, 4, 3, "linear", strength=0.4, horizon=5, seed=6)
    base = sh.temporal_transfer(p, "ridge", train_frac=0.4, window=63)
    end = int(0.4 * len(p.dates))
    q = cm.Panel(p.X.copy(), p.y.copy(), p.horizon, p.dates, p.assets, p.truth)
    di = pd.Series(np.arange(len(p.dates)), index=p.dates).reindex(q.y.index.get_level_values(0)).to_numpy()
    mask = (di > end - p.horizon) & (di < end)
    assert mask.sum() > 0
    q.y[mask] = np.random.default_rng(0).standard_normal(int(mask.sum()))
    new = sh.temporal_transfer(q, "ridge", train_frac=0.4, window=63)
    pd.testing.assert_series_equal(new["table"]["ic_frozen"], base["table"]["ic_frozen"], check_exact=True)
    assert new["table"]["ic_refit"].iloc[0] == base["table"]["ic_refit"].iloc[0]          # the first refit trains on positions <= end - horizon; later refits legitimately reach the rewritten rows
    # and the converse: rewriting labels of dates before end - horizon must change the fit
    r = cm.Panel(p.X.copy(), p.y.copy(), p.horizon, p.dates, p.assets, p.truth)
    early = di < end - p.horizon
    r.y[early] = np.random.default_rng(1).standard_normal(int(early.sum()))
    assert not np.allclose(sh.temporal_transfer(r, "ridge", train_frac=0.4, window=63)["table"]["ic_frozen"], base["table"]["ic_frozen"])
