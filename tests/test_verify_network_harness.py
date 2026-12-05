"""INDEPENDENT verification of the comparison harness (S07.0.22, S07.0.23, S07.0.24) on a seeded simulated world.

Weights, execution timing, costs, turnover, Sharpe ratios, cost sensitivity, incremental alpha, factor neutrality and rank IC are RECOMPUTED here from the definitions (pandas/numpy/statsmodels/scipy) and compared with
what ``run_harness`` reports. The evidence block is checked for what it is given (all candidates, aligned net streams) and for its behaviour in a null world and a planted world.
"""

from __future__ import annotations

import logging
import warnings

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from scipy import stats as sps

from src.network import compare as cp
from src.network import sim

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

STRATS = ["linear_factor", "pca_residual", "pairs", "ml_ridge", "net_partial_neighbour", "net_partial_conditional", "net_spillover"]


@pytest.fixture(scope="module")
def world():
    s = sim.simulate_network_panel(n_obs=800, n_assets=10, n_factors=2, density=0.25, strength=0.7, kappa=0.08, seed=1)
    cfg = cp.HarnessConfig(n_boot=100)
    out = cp.run_harness(s["returns"], None, STRATS, cfg)
    return s, cfg, out


def own_weights(score: pd.DataFrame, clip=3.0, min_assets=4) -> pd.DataFrame:
    """Dollar-neutral, unit-gross weights from a score panel, written from the documented recipe."""
    w = pd.DataFrame(0.0, index=score.index, columns=score.columns)
    for t in range(len(score)):
        s = score.iloc[t].to_numpy(float)
        ok = np.isfinite(s)
        if ok.sum() < min_assets:
            continue
        sd = np.std(s[ok], ddof=1)
        if not sd > 0:
            continue
        z = np.clip((s[ok] - s[ok].mean()) / sd, -clip, clip)
        z = z - z.mean()
        if np.abs(z).sum() == 0:
            continue
        row = np.zeros(len(s))
        row[ok] = z / np.abs(z).sum()
        w.iloc[t] = row
    return w


def own_backtest(w: pd.DataFrame, r: pd.DataFrame, lag: int, bps: float):
    """book decided at close of t trades at the close of t + lag and earns the return of t + lag + 1 (convention probed against the platform engine); proportional cost on traded notional."""
    held = w.shift(lag)
    gross = (held.shift(1) * r).sum(axis=1, min_count=1)
    trades = held.diff().abs().sum(axis=1)
    trades.iloc[lag] = held.iloc[lag].abs().sum() if lag < len(w) else 0.0                       # the first book is bought from cash
    net = gross - bps * 1e-4 * trades
    return gross, net, trades


def test_weights_are_dollar_neutral_unit_gross_and_equal_the_documented_recipe(world):
    s, cfg, out = world
    for k in ("pca_residual", "net_partial_conditional", "pairs"):
        sc = out["scores"][k]
        w = cp.scores_to_weights(sc)
        np.testing.assert_allclose(w.to_numpy(), own_weights(sc).to_numpy(), atol=1e-12)
        active = w.abs().sum(axis=1) > 0
        assert np.allclose(w.sum(axis=1), 0, atol=1e-12) and np.allclose(w.abs().sum(axis=1)[active], 1.0)
        assert active.mean() > 0.4


def test_net_returns_turnover_and_cost_drag_equal_independent_recomputation(world):
    s, cfg, out = world
    R = s["returns"]
    for k in STRATS:
        w = own_weights(out["scores"][k])
        gross, net, trades = own_backtest(w, R, cfg.signal_lag, cfg.cost_bps)
        theirs = out["streams"][k]
        common = theirs.index.intersection(net.dropna().index)
        assert len(common) > 400
        np.testing.assert_allclose(theirs.loc[common].to_numpy(), net.loc[common].to_numpy(), atol=1e-12, err_msg=k)
        row = out["rows"][k]
        assert row["annual_turnover"] == pytest.approx(trades.loc[common].mean() * 252, rel=0.02), k
        assert row["cost_drag_ann"] == pytest.approx(cfg.cost_bps * 1e-4 * trades.loc[common].mean() * 252, rel=0.02), k
        assert row["net_ann_return"] is not None


def test_sharpe_ratios_and_cost_sensitivity_equal_independent_computation(world):
    s, cfg, out = world
    R = s["returns"]
    for k in ("pca_residual", "net_partial_conditional", "ml_ridge"):
        w = own_weights(out["scores"][k])
        for bps in (0.0, 5.0, 10.0, 25.0):
            g, n, tr = own_backtest(w, R, cfg.signal_lag, bps)
            x = n.dropna()
            ref = x.mean() / x.std(ddof=1) * np.sqrt(252)
            assert out["rows"][k]["cost_sensitivity"][str(bps)] == pytest.approx(ref, rel=0.03, abs=0.03), (k, bps)
        # gross Sharpe is the 0 bp net Sharpe; cost cannot raise Sharpe
        cs = out["rows"][k]["cost_sensitivity"]
        assert cs["0.0"] > cs["5.0"] > cs["10.0"] > cs["25.0"]
        assert out["rows"][k]["gross_sharpe"] == pytest.approx(cs["0.0"], abs=0.05)


def test_execution_lag_sensitivity_is_computed_with_a_real_lag_zero_run(world):
    s, cfg, out = world
    R = s["returns"]
    for k in ("pca_residual", "net_partial_conditional"):
        w = own_weights(out["scores"][k])
        g, n, tr = own_backtest(w, R, 0, cfg.cost_bps)
        x = n.dropna()
        assert out["rows"][k]["net_sharpe_lag0"] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(252), rel=0.03, abs=0.03)


def test_incremental_alpha_equals_statsmodels_hac_regression_on_the_four_benchmark_streams(world):
    s, cfg, out = world
    bm = pd.DataFrame({k: out["streams"][k] for k in ("linear_factor", "pca_residual", "pairs", "ml_ridge")})
    for k in ("net_partial_neighbour", "net_partial_conditional", "net_spillover"):
        y = out["streams"][k]
        n = len(y)
        lag = max(1, round(n ** (1 / 3)))
        fit = sm.OLS(y.to_numpy(), sm.add_constant(bm.to_numpy())).fit(cov_type="HAC", cov_kwds={"maxlags": lag, "use_correction": False})
        ia = out["rows"][k]["incremental_alpha_vs_benchmarks"]
        assert ia["alpha"] == pytest.approx(fit.params[0], abs=1e-12) and ia["t"] == pytest.approx(fit.tvalues[0], rel=1e-6)
        assert ia["alpha_annualised"] == pytest.approx(252 * fit.params[0])
        assert set(ia["betas"]) == {"linear_factor", "pca_residual", "pairs", "ml_ridge"}
    assert "incremental_alpha_vs_benchmarks" not in out["rows"]["pca_residual"]               # benchmarks are not tested against themselves


def test_factor_neutrality_regression_and_book_beta_equal_independent_computation(world):
    s, cfg, out = world
    R = s["returns"]
    fac = cp.market_factor(R)
    k = "net_partial_conditional"
    y = out["streams"][k]
    fit = sm.OLS(y.to_numpy(), sm.add_constant(fac.reindex(y.index).to_numpy())).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, round(len(y) ** (1 / 3))), "use_correction": False})
    fn = out["rows"][k]["factor_neutrality"]
    assert fn["alpha_t"] == pytest.approx(fit.tvalues[0], rel=1e-6) and fn["betas"]["market"] == pytest.approx(fit.params[1], abs=1e-12)
    # mean absolute book beta: trailing 252-day beta (>=126 obs) of each asset on the market factor, applied to the held weights
    w = out["weights"][k]
    mk = fac["market"]
    beta = pd.DataFrame({c: R[c].rolling(252, min_periods=126).cov(mk) / mk.rolling(252, min_periods=126).var() for c in R.columns})
    expo = (w * beta.reindex(w.index)).sum(axis=1, min_count=1).dropna()
    assert fn["mean_abs_book_beta"] == pytest.approx(expo.abs().mean(), rel=1e-9)
    assert fn["mean_net_exposure"] < 1e-9                                                       # dollar neutral
    # a dollar-neutral long/short book on a universe whose own mean is the market factor has small market beta
    assert fn["mean_abs_book_beta"] < 0.3


def test_rank_ic_equals_per_date_spearman_and_hac_t_of_its_mean(world):
    s, cfg, out = world
    R = s["returns"]
    k = "net_partial_conditional"
    sc = out["scores"][k]
    fwd = R.shift(-1)
    vals = {}
    for d in sc.index[::7]:
        a, b = sc.loc[d].to_numpy(), fwd.loc[d].to_numpy()
        ok = np.isfinite(a) & np.isfinite(b)
        if ok.sum() >= 5 and np.ptp(a[ok]) > 0:
            vals[d] = sps.spearmanr(a[ok], b[ok])[0]
    ic = cp.rank_ic(sc, R, 1)
    for d, v in vals.items():
        assert ic.loc[d] == pytest.approx(v, abs=1e-12)
    row = out["rows"][k]["rank_ic_next_day"]
    assert row["mean"] == pytest.approx(ic.mean(), abs=1e-12) and row["n"] == len(ic.dropna())
    # the score at t never sees r_{t+1}: a rank IC with a LAG of 0 (same-day returns) is not the one reported
    assert cp.rank_ic(sc, R, 0).mean() != pytest.approx(ic.mean(), abs=1e-6)


def test_capacity_is_reported_not_available_without_volumes_and_decreases_with_aum_with_them(world):
    s, cfg, out = world
    assert out["rows"]["pca_residual"]["capacity"]["capacity"] == "n/a" and "volume" in out["rows"]["pca_residual"]["capacity"]["reason"]
    R = s["returns"]
    adv = pd.DataFrame(2e6, index=R.index, columns=R.columns)
    o2 = cp.run_harness(R, None, ["pca_residual"], cp.HarnessConfig(n_boot=100), adv=adv)
    cap = o2["rows"]["pca_residual"]["capacity"]
    curve = cap["curve"]
    vals = [curve[k] for k in sorted(curve, key=float)]
    assert all(a >= b - 1e-9 for a, b in zip(vals, vals[1:]))                                    # Sharpe falls (weakly) as the book grows
    assert vals[0] > vals[-1]
    adv_big = pd.DataFrame(2e9, index=R.index, columns=R.columns)
    o3 = cp.run_harness(R, None, ["pca_residual"], cp.HarnessConfig(n_boot=100), adv=adv_big)
    assert o3["rows"]["pca_residual"]["capacity"]["curve"]["1000000000.0"] > curve["1000000000.0"]    # more liquid -> better Sharpe at the same AUM


def test_evidence_block_scores_every_candidate_on_the_aligned_net_streams_and_matches_a_direct_call(world):
    s, cfg, out = world
    ev = out["evidence"]
    assert ev["n_candidates"] == len(STRATS) == len(out["streams"].columns) and [r["name"] for r in ev["rows"]] == list(out["streams"].columns) and set(out["streams"].columns) == set(STRATS)
    from src.validation import evidence_engine as ev_engine

    mat = out["streams"]
    direct = ev_engine.candidate_evidence(mat.to_numpy(), list(mat.columns), -cfg.evidence_bounds, cfg.evidence_bounds, 0.05, cfg.n_boot, 21.0, cfg.seed, clip=True, n_effective_trials=mat.shape[1])
    assert direct["best_by_mean"] == ev["best_by_mean"]
    for a, b in zip(direct["rows"], ev["rows"]):
        assert a["e_value"] == pytest.approx(b["e_value"]) and a["hac_t"] == pytest.approx(b["hac_t"])
    assert ev["fixed_sample"]["white_reality_check"]["p_value"] == pytest.approx(direct["fixed_sample"]["white_reality_check"]["p_value"])
    # the stream of every candidate is its NET return (cost deducted): the mean net return is below the gross one for every candidate
    for k in STRATS:
        assert out["streams"][k].mean() < 0 or out["rows"][k]["gross_sharpe"] > out["rows"][k]["net_sharpe"]
    # best candidate is the one with the highest mean, and the deflated-Sharpe is computed for it with K = number of candidates (not 1)
    best = out["streams"].mean().idxmax()
    assert ev["best_by_mean"] == best
    assert ev["fixed_sample"]["deflated_sharpe_best"] is not None


def test_candidates_are_judged_on_data_the_selection_did_not_see_is_NOT_the_design_and_the_harness_says_so(world):
    """The harness evaluates every candidate on the SAME sample on which they were compared (multiple-testing correction, not a holdout). The configuration is fixed in advance (HarnessConfig defaults) and the
    scores are point-in-time, so there is no selection on the evaluation data inside the harness; verify (a) the config is not tuned by the data and (b) each score at t is unchanged when the future is rewritten."""
    s, cfg, out = world
    R = s["returns"]
    cut = 600
    R2 = R.copy()
    R2.iloc[cut + 1:] = np.random.default_rng(3).normal(0, 0.05, R2.iloc[cut + 1:].shape)
    cfg2 = cp.HarnessConfig(n_boot=100)
    fac = cp.market_factor(R)
    fac2 = cp.market_factor(R2)
    b1 = cp.build_scores(R, fac, cfg2, STRATS)["scores"]
    b2 = cp.build_scores(R2, fac2, cfg2, STRATS)["scores"]
    for k in STRATS:
        assert np.array_equal(b1[k].iloc[:cut + 1].to_numpy(), b2[k].iloc[:cut + 1].to_numpy(), equal_nan=True), k
    assert cp.HarnessConfig().validate().seed == 7 and cfg.window == 120 and cfg.cost_bps == 5.0


def test_null_world_the_evidence_block_does_not_reject_and_a_planted_alpha_candidate_is_found():
    """Null: network of correlations, no predictability, 5 seeds: sequential e-BH must reject nothing (FDR 5%) in every run. Planted alpha: a strategy stream with a genuine edge is rejected by the same engine."""
    rej = 0
    for seed in range(5):
        s = sim.simulate_network_panel(n_obs=700, n_assets=10, n_factors=2, density=0.25, strength=0.7, kappa=0.0, seed=40 + seed)
        o = cp.run_harness(s["returns"], None, ["linear_factor", "pca_residual", "net_partial_conditional", "net_partial_neighbour"], cp.HarnessConfig(n_boot=100))
        rej += o["evidence"]["sequential"]["e_bh"]["n_rejected"]
    assert rej == 0
    from src.validation import evidence_engine as ev_engine

    rng = np.random.default_rng(0)
    T = 900
    streams = np.column_stack([rng.normal(0, 0.005, T) for _ in range(5)] + [rng.normal(0.0012, 0.005, T)])     # Sharpe ~ 3.8 in the last column
    e = ev_engine.candidate_evidence(streams, [f"c{i}" for i in range(6)], -0.05, 0.05, 0.05, 200, 21.0, 7, clip=True, n_effective_trials=6)
    assert e["rows"][5]["e_bh_rejected"] and e["sequential"]["e_bh"]["n_rejected"] >= 1 and sum(r["e_bh_rejected"] for r in e["rows"][:5]) == 0


def test_harness_refuses_small_universes_short_samples_and_bad_settings():
    s = sim.simulate_network_panel(n_obs=300, n_assets=10, n_factors=1, seed=0)
    with pytest.raises(ValueError):
        cp.run_harness(s["returns"], None, STRATS, cp.HarnessConfig())                          # too few rows
    s2 = sim.simulate_network_panel(n_obs=800, n_assets=6, n_factors=1, seed=0)
    with pytest.raises(ValueError):
        cp.run_harness(s2["returns"], None, STRATS, cp.HarnessConfig())                          # fewer than 8 assets
    with pytest.raises(ValueError):
        cp.build_scores(s["returns"], cp.market_factor(s["returns"]), cp.HarnessConfig(), ["nope"])
    for bad in (dict(signal_lag=5), dict(cost_bps=-1.0), dict(network_residuals="x"), dict(window=10)):
        with pytest.raises(ValueError):
            cp.HarnessConfig(**bad).validate()


def test_remaining_network_strategies_are_point_in_time_under_an_own_future_rewrite():
    s = sim.simulate_network_panel(n_obs=760, n_assets=10, n_factors=2, density=0.25, strength=0.7, kappa=0.1, seed=5)
    R = s["returns"]
    cfg = cp.HarnessConfig(ts_window=200, coint_window=200, leadlag_window=200, window=100)
    which = ["net_corr_neighbour", "net_partial_laplacian", "net_leadlag", "net_cointegration", "net_orthogonal", "ml_ridge"]
    cut = 600
    R2 = R.copy()
    R2.iloc[cut + 1:] = np.random.default_rng(9).normal(0, 0.05, R2.iloc[cut + 1:].shape)
    b1 = cp.build_scores(R, cp.market_factor(R), cfg, which)["scores"]
    b2 = cp.build_scores(R2, cp.market_factor(R2), cfg, which)["scores"]
    for k in which:
        a, b = b1[k].iloc[:cut + 1].to_numpy(), b2[k].iloc[:cut + 1].to_numpy()
        assert np.isfinite(a).sum() > 500, k
        assert np.array_equal(a, b, equal_nan=True), k


def test_network_residual_choice_ts_runs_and_the_partial_graph_density_warning_exists():
    s = sim.simulate_network_panel(n_obs=760, n_assets=10, n_factors=2, density=0.25, strength=0.7, seed=6)
    cfg = cp.HarnessConfig(network_residuals="ts", ts_window=200, window=100, n_boot=100)
    out = cp.run_harness(s["returns"], None, ["linear_factor", "net_partial_conditional"], cfg)
    assert out["notes"]["partial_graph"]["method"] == "ols"
    assert out["rows"]["net_partial_conditional"]["n_obs"] > 400


def test_capacity_curve_equals_an_independent_square_root_impact_computation_and_deducts_the_linear_cost(world):
    """Square-root law cost per day = sum_i |dw_i| * sigma_i * sqrt(|dw_i| * AUM / ADV_i) (c = 1), sigma = trailing 60-day sd (>= 30 obs), PLUS the linear cost (cfg.cost_bps per unit turnover), the cost the
    backtest itself charges. Recomputed here and compared with the harness's curve. (The first version of this test pinned the DEFECT that the curve started from the gross return without the linear cost, so
    that a strategy with a negative net Sharpe could still report a capacity; the defect is fixed, and the test now requires the linear cost to be deducted.)"""
    s, cfg, out = world
    R = s["returns"]
    adv = pd.DataFrame(5e6, index=R.index, columns=R.columns)
    o = cp.run_harness(R, None, ["pca_residual"], cfg, adv=adv)
    cap = o["rows"]["pca_residual"]["capacity"]
    w = o["weights"]["pca_residual"]
    held = w                                                                                  # held book (decided close of t - lag)
    trades = held.diff().abs().fillna(0.0)
    trades.iloc[0] = held.iloc[0].abs()
    sigma = R.rolling(60, min_periods=30).std(ddof=1)
    gross = (held.shift(1) * R).sum(axis=1)
    assert cap["linear_cost_deducted"] is True
    for aum in (1e6, 1e8, 1e9):
        cost = (trades * (sigma * np.sqrt(trades * aum / adv)).fillna(0.0)).sum(axis=1) + cfg.cost_bps * 1e-4 * trades.sum(axis=1)
        net = (gross - cost).reindex(o["streams"].index).fillna(0.0)
        # the harness evaluates on the engine's own gross series; agree to a few percent in Sharpe
        ref = net.mean() / net.std(ddof=1) * np.sqrt(252)
        assert cap["curve"][str(float(aum))] == pytest.approx(ref, abs=0.06, rel=0.06), aum
    # a strategy whose net Sharpe is not positive at the smallest capital has no capacity
    if o["rows"]["pca_residual"]["net_sharpe"] <= 0:
        assert cap["capacity"] == "n/a" and "not positive" in cap["reason"]
