"""ML Lab core: panels with a known truth, the purged walk-forward harness (point in time), scores."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.ml.splitters import check_no_overlap
from src.mllab import core as cm


def test_population_correlation_of_signal_and_label_matches_the_closed_form():
    for s in (0.1, 0.3):
        p = cm.simulate_panel(n_assets=60, n_days=1000, truth="linear", strength=s, seed=1)
        r = np.corrcoef(p.signal.to_numpy(), p.y.to_numpy())[0, 1]
        assert abs(r - s / np.sqrt(1 + s * s)) < 0.012, (s, r)
        assert abs(p.truth["population_corr_signal_label"] - s / np.sqrt(1 + s * s)) < 1e-12
    z = cm.simulate_panel(truth="null", seed=2)
    assert z.signal.abs().max() == 0 and z.truth["population_corr_signal_label"] == 0.0


def test_horizon_labels_are_sums_of_the_next_returns_and_overlap():
    p1 = cm.simulate_panel(n_assets=30, n_days=500, horizon=1, strength=0.0, seed=3)
    p5 = cm.simulate_panel(n_assets=30, n_days=500, horizon=5, strength=0.0, seed=3)
    # same seed -> same noise: the 5-day label is the sum of five consecutive 1-day labels (before cross-sectional demeaning, which is linear)
    y1 = p1.y.unstack().to_numpy()
    y5 = p5.y.unstack().to_numpy()
    assert np.allclose(y5[:-5], y1[:-5] + y1[1:-4] + y1[2:-3] + y1[3:-2] + y1[4:-1], atol=1e-9)
    assert abs(np.corrcoef(y5[:-1].ravel(), y5[1:].ravel())[0, 1] - 0.8) < 0.03      # neighbouring 5-day windows share 4 of 5 returns: correlation 4/5


def test_walk_forward_uses_only_completed_labels_and_is_point_in_time():
    p = cm.simulate_panel(n_assets=30, n_days=500, horizon=5, strength=0.2, seed=4)
    for sp in cm.block_plan(len(p.dates), 5):
        assert check_no_overlap(sp, 5)
    a = cm.walk_forward(p, lambda: cm.make_model("ridge"), first_test=200, step=42)
    p2 = cm.simulate_panel(n_assets=30, n_days=500, horizon=5, strength=0.2, seed=4)
    cut = 330
    d = p2.dates
    rows = p2.X.index.get_level_values(0) >= d[cut]
    p2.X.loc[rows] = 50.0 * np.random.default_rng(0).standard_normal((int(rows.sum()), p2.X.shape[1]))
    p2.y.loc[rows] = 50.0 * np.random.default_rng(1).standard_normal(int(rows.sum()))
    b = cm.walk_forward(p2, lambda: cm.make_model("ridge"), first_test=200, step=42)
    keep = a.index.get_level_values(0) < d[cut]
    # blocks that start before the rewritten region are predicted from rows before it: identical
    first_blocks = a.index.get_level_values(0) < d[200 + 42 * 3]
    assert np.allclose(a[first_blocks & keep].dropna(), b[first_blocks & keep].dropna())
    assert a[:].notna().sum() > 0 and a.iloc[: 30 * 200].isna().all()               # nothing is predicted before the first test date


def test_linear_model_finds_linear_truth_and_misses_the_nonlinear_one_while_boosting_finds_it():
    lin = cm.simulate_panel(n_assets=40, n_days=700, truth="linear", strength=0.3, seed=5)
    nl = cm.simulate_panel(n_assets=40, n_days=700, truth="nonlinear", strength=0.5, seed=5)
    s_lin = cm.score(cm.walk_forward(lin, lambda: cm.make_model("ridge")), lin.y)
    s_nl_ridge = cm.score(cm.walk_forward(nl, lambda: cm.make_model("ridge")), nl.y)
    s_nl_gbm = cm.score(cm.walk_forward(nl, lambda: cm.make_model("gbm", 3)), nl.y)
    assert s_lin["ic_t"] > 8 and s_lin["ic"] > 0.1
    assert abs(s_nl_ridge["ic_t"]) < 3.5 and s_nl_gbm["ic"] > s_nl_ridge["ic"] + 0.05 and s_nl_gbm["ic_t"] > 6


def test_null_panel_gives_no_skill_at_the_nominal_rate():
    rej, reps = 0, 40
    for k in range(reps):
        p = cm.simulate_panel(n_assets=30, n_days=400, truth="null", seed=100 + k)
        rej += abs(cm.score(cm.walk_forward(p, lambda: cm.make_model("ridge")), p.y)["ic_t"]) > 1.96
    assert rej / reps < 0.16, rej / reps


def test_daily_ic_matches_a_direct_spearman_and_validates_models():
    rng = np.random.default_rng(0)
    idx = pd.MultiIndex.from_product([pd.bdate_range("2020-01-01", periods=5), list("abcdefgh")], names=["date", "asset"])
    p = pd.Series(rng.standard_normal(len(idx)), index=idx)
    y = pd.Series(rng.standard_normal(len(idx)), index=idx)
    ic = cm.daily_ic(p, y)
    for d in ic.index:
        assert ic[d] == pytest.approx(stats.spearmanr(p.loc[d], y.loc[d]).statistic, abs=1e-12)
    with pytest.raises(ValueError):
        cm.make_model("magic")
    with pytest.raises(ValueError):
        cm.block_plan(100, 1, first_test=95, step=42)
    with pytest.raises(ValueError):
        cm.simulate_panel(truth="weird")


def test_platform_panel_features_are_point_in_time():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2018-01-01", periods=400)
    px = pd.DataFrame(100 * np.cumprod(1 + 0.01 * rng.standard_normal((400, 8)), axis=0), index=idx, columns=list("ABCDEFGH"))
    a = cm.platform_panel(px, 5)
    px2 = px.copy()
    px2.iloc[300:] *= 3.0
    b = cm.platform_panel(px2, 5)
    ea = a.X.loc[a.X.index.get_level_values(0) < idx[295]]
    eb = b.X.loc[b.X.index.get_level_values(0) < idx[295]]
    common = ea.index.intersection(eb.index)
    assert len(common) > 0.9 * len(ea)
    pd.testing.assert_frame_equal(ea.loc[common], eb.loc[common])                      # the features of a date never see later prices
    assert set(a.X.columns) == {"ret_1", "ret_5", "ret_21", "ret_63", "vol_21", "vol_63", "mom_252_21", "dist_high_126"}
    assert abs(a.X.groupby(level=0).mean().abs().max().max()) < 0.2                    # rank-normalised within each date
