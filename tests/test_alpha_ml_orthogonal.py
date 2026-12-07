"""S13.0.07-10: orthogonalisation, neutralisation, marginal contribution (exact Sharpe identity), redundancy. Closed forms, constraint checks, point-in-time rewrite-the-future tests, controls."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.alphalab import orthogonal as og
from src.alphalab.world import simulate_alpha_world
from src.models.regression import cross_sectional_ic


@pytest.fixture(scope="module")
def world():
    return simulate_alpha_world(n_assets=80, n_days=600, betas=(0.05, 0.04, 0.0), phi=(0.8, 0.8, 0.8), redundant_of={2: 0}, redundancy_noise=0.4, seed=4)


def _corr_by_date(a, b, t):
    return float(np.corrcoef(a.loc[t], b.loc[t])[0, 1])


@pytest.mark.parametrize("method", ["sequential", "symmetric"])
def test_orthogonalise_gives_orthonormal_cross_sections(world, method):
    sigs = {k: v for k, v in world["signals"].items()}
    out = og.orthogonalise(sigs, method)
    for t in out["signal_0"].index[[10, 200, 599]]:
        M = np.column_stack([out[k].loc[t].to_numpy() for k in out])
        G = M.T @ M / len(M)
        assert np.allclose(G, np.eye(3), atol=1e-9), (method, G)
        assert abs(M.mean(axis=0)).max() < 1e-9


def test_sequential_keeps_first_and_depends_on_order_symmetric_does_not(world):
    s = world["signals"]
    seq = og.orthogonalise(s, "sequential")
    t = s["signal_0"].index[100]
    z0 = (s["signal_0"].loc[t] - s["signal_0"].loc[t].mean()) / s["signal_0"].loc[t].std(ddof=0)
    assert np.allclose(seq["signal_0"].loc[t], z0)                              # the first signal is only standardised
    rev = og.orthogonalise(s, "sequential", order=["signal_2", "signal_1", "signal_0"])
    assert not np.allclose(rev["signal_0"].loc[t], seq["signal_0"].loc[t])
    a = og.orthogonalise(s, "symmetric")
    b = og.orthogonalise(s, "symmetric", order=["signal_2", "signal_1", "signal_0"])
    assert np.allclose(a["signal_0"].loc[t], b["signal_0"].loc[t])


def test_symmetric_is_the_closest_orthonormal_set():
    rng = np.random.default_rng(0)
    N, K = 200, 4
    X = rng.standard_normal((N, K)) @ rng.standard_normal((K, K))
    idx = pd.DatetimeIndex([pd.Timestamp("2020-01-01")])
    sig = {f"s{k}": pd.DataFrame([X[:, k]], index=idx) for k in range(K)}
    Z = (X - X.mean(0)) / X.std(0)
    sym = np.column_stack([og.orthogonalise(sig, "symmetric")[f"s{k}"].iloc[0].to_numpy() for k in range(K)])
    seq = np.column_stack([og.orthogonalise(sig, "sequential")[f"s{k}"].iloc[0].to_numpy() for k in range(K)])
    d_sym, d_seq = np.linalg.norm(Z - sym), np.linalg.norm(Z - seq)
    assert d_sym < d_seq
    for _ in range(50):                                                         # and closer than random orthonormal rotations of itself
        Qm, _ = np.linalg.qr(rng.standard_normal((K, K)))
        assert np.linalg.norm(Z - sym @ Qm * 1.0) >= d_sym - 1e-9


def test_orthogonalise_is_point_in_time_and_handles_degenerate_dates(world):
    s = world["signals"]
    a = og.orthogonalise(s, "symmetric")
    s2 = {k: v.copy() for k, v in s.items()}
    for v in s2.values():
        v.iloc[300:] = np.random.default_rng(0).standard_normal(v.iloc[300:].shape) * 10
    b = og.orthogonalise(s2, "symmetric")
    for k in a:
        pd.testing.assert_frame_equal(a[k].iloc[:300], b[k].iloc[:300])
    # a collinear date is left missing, not filled with rounding noise
    dup = {"x": s["signal_0"], "y": s["signal_0"] * 2.0}
    out = og.orthogonalise(dup, "sequential")
    assert out["y"].isna().all().all()
    with pytest.raises(ValueError):
        og.orthogonalise({"x": s["signal_0"]}, "sequential")


def test_neutralise_residual_is_orthogonal_to_exposures_and_groups():
    rng = np.random.default_rng(1)
    T, N = 40, 60
    idx = pd.bdate_range("2020-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    beta = pd.DataFrame(rng.standard_normal((T, N)), index=idx, columns=cols)
    size = pd.DataFrame(rng.standard_normal((T, N)), index=idx, columns=cols)
    sector = pd.Series(np.repeat(["a", "b", "c"], 20), index=cols)
    sig = 2.0 * beta - 1.0 * size + 3.0 * sector.map({"a": 1, "b": 2, "c": 5}).to_numpy()[None, :] + 0.5 * pd.DataFrame(rng.standard_normal((T, N)), index=idx, columns=cols)
    res = og.neutralise(sig, {"beta": beta, "size": size}, groups=sector)
    for t in idx[[0, 20, 39]]:
        e = res.loc[t].to_numpy()
        assert abs(e @ beta.loc[t]) < 1e-8 and abs(e @ size.loc[t]) < 1e-8
        for s in "abc":
            assert abs(e[(sector == s).to_numpy()].sum()) < 1e-8
    # idempotent
    again = og.neutralise(res, {"beta": beta, "size": size}, groups=sector)
    assert np.allclose(again.fillna(0), res.fillna(0), atol=1e-8)
    # weighted: residual is orthogonal in the weighted inner product
    w = pd.DataFrame(rng.uniform(0.5, 2, (T, N)), index=idx, columns=cols)
    rw = og.neutralise(sig, {"beta": beta}, weights=w)
    t = idx[5]
    assert abs((w.loc[t] * rw.loc[t] * beta.loc[t]).sum()) < 1e-8 and abs((w.loc[t] * rw.loc[t]).sum()) < 1e-8
    # a signal that IS a combination of the controls leaves nothing
    none = og.neutralise(2.0 * beta + 1.0, {"beta": beta})
    assert none.isna().all().all()


def test_neutralisation_recovers_the_alpha_a_contaminated_signal_hides():
    """Signal = true alpha signal + a loading on a market-beta exposure that drives returns in the SAME dates: before neutralising the IC is contaminated, after it equals the alpha signal's."""
    rng = np.random.default_rng(3)
    T, N = 800, 60
    idx = pd.bdate_range("2018-01-01", periods=T)
    cols = [f"A{i}" for i in range(N)]
    beta = pd.DataFrame(np.tile(rng.standard_normal(N), (T, 1)), index=idx, columns=cols)
    mkt = rng.standard_normal(T) * 2
    alpha_sig = pd.DataFrame(rng.standard_normal((T, N)), index=idx, columns=cols)
    fwd = pd.DataFrame(0.08 * alpha_sig.to_numpy() + beta.to_numpy() * mkt[:, None] + rng.standard_normal((T, N)), index=idx, columns=cols)
    sig = alpha_sig + 1.5 * beta                                              # contaminated
    ic_dirty = cross_sectional_ic(sig, fwd, "pearson", 8).dropna()
    clean = og.neutralise(sig, {"beta": beta})
    ic_clean = cross_sectional_ic(clean, fwd, "pearson", 8).dropna()
    ic_true = cross_sectional_ic(alpha_sig, fwd, "pearson", 8).dropna()
    assert ic_dirty.std() > 1.5 * ic_clean.std()                              # the market loading adds a large date-by-date swing
    assert abs(ic_clean.mean() - ic_true.mean()) < 0.01


def test_marginal_sharpe_identity_is_exact():
    rng = np.random.default_rng(5)
    T = 400
    base = pd.DataFrame(rng.standard_normal((T, 3)) * 0.01 + 0.0004, columns=list("abc"))
    new = 0.6 * base["a"] + 0.2 * base["b"] + 0.0005 + 0.008 * pd.Series(rng.standard_normal(T))
    r = og.marginal_sharpe(base, new)
    both = pd.concat([base, new.rename("n")], axis=1)
    assert abs(og.max_sharpe_sq(both) - og.max_sharpe_sq(base) - r["gain_sr2"]) < 1e-10
    assert r["sr2_with_new"] - r["sr2_existing"] == pytest.approx(r["gain_sr2"], abs=1e-10)
    assert abs(r["betas"]["a"] - 0.6) < 0.15
    assert r["t"] == pytest.approx(r["alpha_per_period"] / (r["sigma_eps"] * np.sqrt(1 / T)), rel=0.12)   # intercept t of a regression with a small mean regressor spread


def test_marginal_sharpe_controls():
    rng = np.random.default_rng(6)
    T = 600
    base = pd.DataFrame(rng.standard_normal((T, 2)) * 0.01 + 0.0006, columns=list("ab"))
    # redundant stream: a noisy copy of existing exposure with NO extra alpha: high stand-alone Sharpe, nothing marginal
    copy = 1.0 * base["a"] + 0.002 * pd.Series(rng.standard_normal(T))
    r = og.marginal_sharpe(base, copy)
    assert r["standalone_sr2"] > 0.002 and r["mean_explained_by_existing"] > 0.5 and abs(r["t"]) < 3.2
    # truly new alpha: independent stream with a positive mean
    fresh = 0.0008 + 0.01 * pd.Series(rng.standard_normal(T))
    f = og.marginal_sharpe(base, fresh)
    assert f["t"] > 1.0 and f["gain_sr2"] > 0 and f["mean_explained_by_existing"] < r["mean_explained_by_existing"]
    with pytest.raises(ValueError):
        og.marginal_sharpe(base.iloc[:5], fresh.iloc[:5])


def test_marginal_sharpe_false_positive_rate_under_null():
    rng = np.random.default_rng(7)
    hits, reps = 0, 300
    for _ in range(reps):
        base = pd.DataFrame(rng.standard_normal((250, 2)) * 0.01 + 0.0005, columns=list("ab"))
        new = 0.5 * base["a"] + 0.01 * pd.Series(rng.standard_normal(250)) + 0.5 * 0.0005       # exactly spanned: alpha = 0
        hits += abs(og.marginal_sharpe(base, new)["t"]) > 1.96
    assert hits / reps < 0.09


def test_leave_one_out_adds_up_for_independent_streams():
    rng = np.random.default_rng(8)
    R = pd.DataFrame(rng.standard_normal((5000, 3)) * 0.01 + np.array([0.0004, 0.0008, 0.0]), columns=list("xyz"))
    lo = og.leave_one_out(R)
    # near-independent: the marginal contributions are close to the stand-alone squared Sharpe ratios and sum to about the total
    assert abs(lo["marginal_sr2"].sum() - lo.attrs["sr2_all"]) < 0.01
    assert lo.loc["y", "marginal_sr2"] > lo.loc["x", "marginal_sr2"] > lo.loc["z", "marginal_sr2"] - 1e-3


def test_incremental_ic_removes_what_the_existing_signal_explains(world):
    s = world["signals"]
    r_copy = og.incremental_ic(s["signal_2"], {"base": s["signal_0"]}, world["forward"])        # signal_2 is a noisy copy of signal_0
    assert r_copy["mean_r2_on_existing"] > 0.7
    assert abs(r_copy["ic_after"]["mean"]) < abs(r_copy["ic_before"]["mean"])
    r_new = og.incremental_ic(s["signal_1"], {"base": s["signal_0"]}, world["forward"])
    assert r_new["share_kept"] > 0.8 and r_new["ic_after"]["t"] > 3


def test_redundancy_report_finds_the_planted_duplicate(world):
    rep = og.redundancy_report(world["signals"], threshold=0.6)
    assert any(set(g) == {"signal_0", "signal_2"} for g in rep["clusters"])
    assert "signal_1" not in rep["redundant"] and len(rep["redundant"]) == 1
    assert rep["vif"]["signal_0"] > 3 and rep["vif"]["signal_1"] < 1.3
    assert 1.5 < rep["effective_number"] < 2.6
    # K identical copies: one effective signal; K independent ones: K
    X = world["signals"]["signal_1"]
    same = og.redundancy_report({"a": X, "b": X * 1.0 + 0.0, "c": X + 0.0}, 0.9)
    assert same["effective_number"] == pytest.approx(1.0, abs=1e-6)
    assert len(same["clusters"]) == 1
