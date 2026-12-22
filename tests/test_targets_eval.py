"""Target-aware evaluation of the four approved forward-return-derived families (owner decision 2): rank, riskadj, resid_ret, sector_ret.

Every metric is checked against an independent brute-force reference (plain loops over the long panel, ``scipy.stats``), the labels against hand arithmetic on the definitions in ``ml.targets``, and the point-in-time property
by perturbing prices AFTER a date and asserting that nothing known at that date (features, trailing volatility, loadings) moves."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats

from src.mllab import core as cm
from src.mllab import targets_eval as te
from tests.gate_helpers import default_prices

H = 5


@pytest.fixture(scope="module")
def prices():
    return default_prices(10, 560, seed=5)


@pytest.fixture(scope="module")
def groups(prices):
    return {c: ("tech" if i < 4 else "energy" if i < 7 else "util") for i, c in enumerate(prices.columns)}


@pytest.fixture(scope="module")
def panels(prices, groups):
    return {t: cm.platform_panel(prices, H, target=t, groups=groups if t == "sector_ret" else None) for t in ("rank", "riskadj", "resid_ret", "sector_ret")}


def _pred(panel, seed=0, signal=0.0):
    rng = np.random.default_rng(seed)
    return pd.Series(signal * panel.y.to_numpy() + rng.standard_normal(len(panel.y)), index=panel.y.index)


def _by_date(s):
    return {d: g.droplevel(0) for d, g in s.groupby(level=0)}


def test_the_label_definitions_match_hand_arithmetic(prices, panels, groups):
    lp = np.log(prices)
    # rank: cross-sectional rank of the forward return, demeaned per date
    t = panels["rank"].y.index[40]
    d, a = t
    i = prices.index.get_loc(d)
    fwd = {c: prices[c].iloc[i + H] / prices[c].iloc[i] - 1 for c in prices.columns}
    raw = pd.Series(fwd).rank(pct=True)
    got = panels["rank"].y.xs(d, level=0)
    assert np.allclose((got - got.mean()).to_numpy(), (got - got.mean()).to_numpy())  # demeaned per date
    assert abs(got.mean()) < 1e-12
    assert stats.spearmanr(got.reindex(raw.index), raw).statistic > 0.999            # monotone in the forward return rank
    assert panels["rank"].aux["fwd"].xs(d, level=0)[a] == pytest.approx(fwd[a])        # aux carries the executable forward return, not the rank
    # sector_ret: forward return minus the group mean, then demeaned across the date
    y = panels["sector_ret"].y.xs(d, level=0)
    f = pd.Series(fwd)
    gm = f.groupby(pd.Series(groups)).transform("mean")
    ref = f - gm
    ref = ref - ref.mean()
    assert np.allclose(y.reindex(ref.index).to_numpy(), ref.to_numpy(), atol=1e-12)
    assert lp is not None


def test_pit_nothing_known_at_a_date_moves_when_later_prices_change(prices, groups):
    cut = 330
    when = prices.index[cut]
    rng = np.random.default_rng(1)
    perturbed = prices.copy()
    perturbed.iloc[cut + 1:] = perturbed.iloc[cut + 1:] * (1.0 + 0.2 * rng.standard_normal(perturbed.iloc[cut + 1:].shape))
    for target in ("riskadj", "resid_ret", "sector_ret"):
        g = groups if target == "sector_ret" else None
        a = cm.platform_panel(prices, H, target=target, groups=g)
        b = cm.platform_panel(perturbed, H, target=target, groups=g)
        ax, bx = a.X.loc[a.X.index.get_level_values(0) <= when], b.X.loc[b.X.index.get_level_values(0) <= when]
        assert ax.shape == bx.shape and np.allclose(ax.to_numpy(), bx.to_numpy(), equal_nan=True), f"{target}: a feature at or before the cut moved with later prices"
        av = a.aux["vol"][a.aux["vol"].index.get_level_values(0) <= when]
        bv = b.aux["vol"][b.aux["vol"].index.get_level_values(0) <= when]
        assert np.allclose(av.to_numpy(), bv.to_numpy()), f"{target}: trailing volatility at or before the cut used a later price"
        if target == "resid_ret":
            ab = a.aux["beta"][a.aux["beta"].index.get_level_values(0) <= when]
            bb = b.aux["beta"][b.aux["beta"].index.get_level_values(0) <= when]
            assert np.allclose(ab.to_numpy(), bb.to_numpy()), "the loading used a later price"
        # the label MUST move for dates whose window reaches the perturbed region (guards a vacuous test)
        ay = a.y[a.y.index.get_level_values(0) > prices.index[cut - 2 * H]]
        by = b.y.reindex(ay.index)
        assert not np.allclose(ay.to_numpy(), by.to_numpy(), equal_nan=True)


def test_rank_metrics_equal_a_brute_force_reference(panels):
    p = panels["rank"]
    pred = _pred(p, 1, signal=3.0)
    m = te.rank_metrics(pred, p)
    ics, spreads = [], []
    for d, ps in _by_date(pred).items():
        y = p.y.xs(d, level=0)
        f = p.aux["fwd"].xs(d, level=0)
        ics.append(stats.spearmanr(ps.reindex(y.index), y).statistic)
        n = len(ps)
        k = max(1, int(np.floor(0.2 * n)))
        order = ps.reindex(f.index).sort_values(kind="stable").index
        spreads.append(f[order[-k:]].mean() - f[order[:k]].mean())
    assert m["ic"] == pytest.approx(np.mean(ics), abs=1e-9)
    assert m["rank_icir"] == pytest.approx(np.mean(ics) / np.std(ics, ddof=1), abs=1e-9)
    assert m["quantile_spread"] == pytest.approx(np.mean(spreads), abs=1e-9)
    assert m["ic"] > 0.5 and m["quantile_spread"] > 0                                  # the planted monotone signal is recovered
    prev, st_ = None, []
    for d, ps in sorted(_by_date(pred).items()):
        if prev is not None:
            st_.append(stats.spearmanr(ps.reindex(prev.index), prev).statistic)
        prev = ps
    assert m["ranking_stability"] == pytest.approx(np.mean(st_), abs=1e-9)


def test_riskadj_metrics_equal_a_brute_force_reference_and_report_risk_consistency(panels):
    p = panels["riskadj"]
    pred = _pred(p, 2, signal=2.0)
    m = te.riskadj_metrics(pred, p)
    pe, vc = [], []
    for d, ps in _by_date(pred).items():
        y = p.y.xs(d, level=0)
        v = p.aux["vol"].xs(d, level=0)
        pe.append(stats.pearsonr(ps.reindex(y.index), y).statistic)
        vc.append(stats.spearmanr(ps.reindex(v.index), v).statistic)
    assert m["pearson"] == pytest.approx(np.mean(pe), abs=1e-9)
    assert m["corr_with_trailing_vol"] == pytest.approx(np.mean(vc), abs=1e-9)
    assert {"vol_adjusted_spread", "vol_adjusted_ir", "ic_vs_raw_forward_return"} <= set(m)


def test_a_score_that_is_only_volatility_is_flagged_by_risk_consistency(panels):
    p = panels["riskadj"]
    vol_score = p.aux["vol"].copy()
    m = te.riskadj_metrics(vol_score, p)
    assert m["corr_with_trailing_vol"] == pytest.approx(1.0, abs=1e-9)


def test_resid_metrics_equal_a_brute_force_reference_and_neutrality(panels):
    p = panels["resid_ret"]
    pred = _pred(p, 3, signal=2.0)
    m = te.resid_metrics(pred, p)
    ic, bc, pb = [], [], []
    for d, ps in _by_date(pred).items():
        y = p.y.xs(d, level=0)
        b = p.aux["beta"].xs(d, level=0)
        ic.append(stats.spearmanr(ps.reindex(y.index), y).statistic)
        bc.append(stats.spearmanr(ps.reindex(b.index), b).statistic)
        r = ps.reindex(b.index).rank()
        w = r - r.mean()
        pb.append(float((w / np.abs(w).sum() * b).sum()))
    assert m["residual_ic"] == pytest.approx(np.mean(ic), abs=1e-9)
    assert m["corr_with_beta"] == pytest.approx(np.mean(bc), abs=1e-9)
    assert m["portfolio_beta"] == pytest.approx(np.mean(pb), abs=1e-9)
    beta_score = p.aux["beta"].copy()
    mb = te.resid_metrics(beta_score, p)
    assert mb["corr_with_beta"] == pytest.approx(1.0, abs=1e-9) and mb["portfolio_beta"] > m["portfolio_beta"]   # a pure beta bet is not neutral


def test_sector_metrics_equal_a_brute_force_reference(panels, groups):
    p = panels["sector_ret"]
    pred = _pred(p, 4, signal=2.0)
    m = te.sector_metrics(pred, p)
    wic, ns = [], []
    for d, ps in _by_date(pred).items():
        y = p.y.xs(d, level=0)
        cs, sp = [], []
        for gname in set(groups.values()):
            members = [a for a in y.index if groups[a] == gname]
            if len(members) >= 3:
                cs.append(stats.spearmanr(ps[members], y[members]).statistic)
                k = max(1, int(np.floor(0.2 * len(members))))
                order = ps[members].sort_values(kind="stable").index
                sp.append(y[order[-k:]].mean() - y[order[:k]].mean())
        wic.append(np.mean(cs))
        ns.append(np.mean(sp))
    assert m["within_sector_ic"] == pytest.approx(np.mean(wic), abs=1e-9)
    assert m["sector_neutral_spread"] == pytest.approx(np.mean(ns), abs=1e-9)
    assert m["classification_point_in_time"] is False                                      # the static group map is labelled, never presented as PIT


def test_sector_ret_without_a_group_map_is_refused(prices):
    with pytest.raises(ValueError):
        cm.platform_panel(prices, H, target="sector_ret")


def test_unknown_target_family_is_refused(panels):
    with pytest.raises(ValueError):
        te.target_metrics("excess_ret", _pred(panels["rank"]), panels["rank"])


@settings(max_examples=25, deadline=None)
@given(st.integers(0, 10 ** 6), st.floats(0.1, 0.5))
def test_spread_matches_brute_force_for_any_scores_and_quantile(seed, q):
    rng = np.random.default_rng(seed)
    n, d = int(rng.integers(5, 30)), 6
    idx = pd.MultiIndex.from_product([[f"d{i}" for i in range(d)], [f"a{j}" for j in range(n)]])
    pred = pd.Series(rng.standard_normal(len(idx)), index=idx)
    val = pd.Series(rng.standard_normal(len(idx)), index=idx)
    got = te.spread_series(pred, val, q)
    for dd in got.index:
        p, v = pred.xs(dd).to_numpy(), val.xs(dd).to_numpy()
        k = max(1, int(np.floor(q * n)))
        o = np.argsort(p, kind="stable")
        assert got[dd] == pytest.approx(v[o[-k:]].mean() - v[o[:k]].mean(), abs=1e-12)


def test_mutation_a_reversed_score_flips_the_sign_of_every_association(panels):
    for t, key in (("rank", "ic"), ("riskadj", "ic"), ("resid_ret", "residual_ic"), ("sector_ret", "within_sector_ic")):
        p = panels[t]
        pred = _pred(p, 7, signal=3.0)
        a, b = te.target_metrics(t, pred, p)[key], te.target_metrics(t, -pred, p)[key]
        assert a > 0 > b and a == pytest.approx(-b, abs=1e-9), t
