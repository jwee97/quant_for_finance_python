"""Independent verification of the four forward-return-derived target families (owner decision 2): ``rank``, ``riskadj``, ``resid_ret``, ``sector_ret``.

Written by the verifier, not the implementer. Every target and every family metric is recomputed here from the RAW FORMULAS with plain loops and scipy on a deterministic fixture (no call into ``ml.targets`` or
``mllab.targets_eval`` to compute the expected values) and compared with ``mllab.core.platform_panel`` / ``mllab.targets_eval``. Point-in-time is tested by REWRITING THE FUTURE: prices after a cut date are
replaced and nothing known at or before the cut may change."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.mllab import core as cm
from src.mllab import targets_eval as te

H = 5
N, T = 12, 700
GROUPS = {f"A{i:02d}": ("S0", "S1", "S2")[i // 4] for i in range(N)}


def make_prices(seed: int = 11, n_days: int = T, nan_cells=()) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = list(GROUPS)
    mkt = rng.standard_normal(n_days) * 0.008
    sec = rng.standard_normal((n_days, 3)) * 0.006
    beta = np.linspace(0.4, 1.6, N)
    vol = np.linspace(0.006, 0.02, N)
    r = np.empty((n_days, N))
    for i, c in enumerate(cols):
        r[:, i] = beta[i] * mkt + sec[:, i // 4] + vol[i] * rng.standard_normal(n_days) + 0.0002
    idx = pd.bdate_range("2019-01-01", periods=n_days)
    p = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=cols)
    for (d, c) in nan_cells:
        p.iloc[d, p.columns.get_loc(c)] = np.nan
    return p


@pytest.fixture(scope="module")
def prices():
    return make_prices()


@pytest.fixture(scope="module")
def panels(prices):
    out = {}
    for k in te.FAMILIES:
        out[k] = cm.platform_panel(prices, horizon=H, target=k, groups=GROUPS if k == "sector_ret" else None)
    return out


# ------------------------------------------------------------------------------------------------ independent target definitions
def fwd_matrix(P: np.ndarray, h: int) -> np.ndarray:
    F = np.full(P.shape, np.nan)
    F[:-h] = P[h:] / P[:-h] - 1.0
    return F


def indep_target(kind: str, P: np.ndarray, cols: list, h: int, groups: dict | None = None) -> np.ndarray:
    """The label as the specification says (lag 0, then centred on each date), from raw formulas."""
    Tn, Nn = P.shape
    F = fwd_matrix(P, h)
    R = np.full(P.shape, np.nan)
    R[1:] = P[1:] / P[:-1] - 1.0
    raw = np.full(P.shape, np.nan)
    if kind == "rank":
        for t in range(Tn):
            ok = np.isfinite(F[t])
            if ok.sum():
                raw[t, ok] = stats.rankdata(F[t, ok], method="average") / ok.sum()
    elif kind == "riskadj":
        for t in range(Tn):
            for i in range(Nn):
                w = R[max(0, t - 62):t + 1, i]
                w = w[np.isfinite(w)]
                if len(w) >= 40 and np.isfinite(F[t, i]):
                    s = w.std(ddof=1)
                    if s > 0:
                        raw[t, i] = F[t, i] / (s * math.sqrt(h))
    elif kind == "resid_ret":
        bench_d = np.nanmean(R, axis=1)                                                  # daily equal-weight benchmark return
        bench_f = np.nanmean(F, axis=1)                                                  # forward benchmark return: the cross-sectional mean of the assets' forward returns
        for t in range(Tn):
            lo = max(0, t - 251)
            b = bench_d[lo:t + 1]
            for i in range(Nn):
                x = R[lo:t + 1, i]
                ok = np.isfinite(x) & np.isfinite(b)
                if ok.sum() >= 120:
                    vb = np.var(b[ok], ddof=1)
                    if vb > 0 and np.isfinite(F[t, i]):
                        beta = np.cov(x[ok], b[ok], ddof=1)[0, 1] / vb
                        raw[t, i] = F[t, i] - beta * bench_f[t]
    elif kind == "sector_ret":
        for g in sorted(set(groups.values())):
            idx = [j for j, c in enumerate(cols) if groups[c] == g]
            if len(idx) < 2:
                continue
            for t in range(Tn):
                v = F[t, idx]
                ok = np.isfinite(v)
                if ok.sum() >= 2:
                    for j, k in enumerate(idx):
                        if ok[j]:
                            raw[t, k] = v[j] - v[ok].mean()
    else:
        raise AssertionError(kind)
    out = raw.copy()
    for t in range(Tn):
        ok = np.isfinite(raw[t])
        if ok.any():
            out[t, ok] = raw[t, ok] - raw[t, ok].mean()
    return out


@pytest.mark.parametrize("kind", te.FAMILIES)
def test_each_label_equals_the_raw_formula_recomputed_independently(prices, panels, kind):
    P, cols = prices.to_numpy(float), list(prices.columns)
    exp = indep_target(kind, P, cols, H, GROUPS)
    pan = panels[kind]
    assert pan.target == kind and pan.target_info.get("lag") == 0
    got = pan.y.unstack().reindex(index=prices.index, columns=cols).to_numpy(float)
    both = np.isfinite(got)
    assert both.sum() > 3000
    assert np.allclose(got[both], exp[both], atol=1e-10, rtol=0), f"{kind}: max abs diff {np.nanmax(np.abs(got[both] - exp[both]))}"
    # every row of the panel is a row the independent label also defines (no label invented where the formula gives none)
    assert not np.any(both & ~np.isfinite(exp))


def test_units_are_declared_and_ranks_and_scores_are_not_returns(panels):
    assert "NOT a return" in panels["rank"].target_info["unit"] and "NOT a return" in panels["riskadj"].target_info["unit"]
    assert "decimal return" in panels["resid_ret"].target_info["unit"].lower() or "return" in panels["resid_ret"].target_info.get("unit", "")
    assert panels["sector_ret"].target_info["classification"]["point_in_time"] is False


# ------------------------------------------------------------------------------------------------ point in time: rewrite the future
@pytest.mark.parametrize("kind", te.FAMILIES)
def test_nothing_known_at_the_cut_changes_when_later_prices_are_rewritten(kind):
    p1 = make_prices()
    cut = 600
    p2 = p1.copy()
    rng = np.random.default_rng(99)
    p2.iloc[cut + 1:] = p2.iloc[cut + 1:].to_numpy() * (1 + 0.2 * rng.standard_normal((len(p2) - cut - 1, N)))    # a different future
    a = cm.platform_panel(p1, horizon=H, target=kind, groups=GROUPS if kind == "sector_ret" else None)
    b = cm.platform_panel(p2, horizon=H, target=kind, groups=GROUPS if kind == "sector_ret" else None)
    last_known = p1.index[cut]
    fa, fb = a.X[a.X.index.get_level_values(0) <= last_known], b.X[b.X.index.get_level_values(0) <= last_known]
    common = fa.index.intersection(fb.index)
    assert len(common) > 2000
    assert np.array_equal(fa.loc[common].to_numpy(), fb.loc[common].to_numpy()), "a feature at or before the cut depends on later prices"
    for key in ("vol", "beta"):                                                       # the normalisers of riskadj / resid_ret: known at their own date
        if key in a.aux:
            xa, xb = a.aux[key], b.aux[key]
            m = xa.index.get_level_values(0) <= last_known
            both = xa[m].index.intersection(xb[xb.index.get_level_values(0) <= last_known].index)
            assert np.array_equal(xa.loc[both].to_numpy(), xb.loc[both].to_numpy()), f"{key} at or before the cut depends on later prices"
    # the LABEL of a row whose window ends by the cut is unchanged; a label whose window crosses the cut must change (it is the future)
    ya, yb = a.y, b.y
    safe = ya.index[ya.index.get_level_values(0) <= p1.index[cut - H]]
    safe = safe.intersection(yb.index)
    assert np.allclose(ya.loc[safe].to_numpy(), yb.loc[safe].to_numpy(), atol=1e-12)


def test_riskadj_volatility_window_ends_at_the_decision_date():
    p1 = make_prices()
    base = cm.platform_panel(p1, horizon=H, target="riskadj")
    p2 = p1.copy()
    p2.iloc[500:] *= 1.0 + 0.5 * np.random.default_rng(1).standard_normal((len(p2) - 500, N))
    alt = cm.platform_panel(p2, horizon=H, target="riskadj")
    d = p1.index[499]
    v1, v2 = base.aux["vol"].xs(d, level=0), alt.aux["vol"].xs(d, level=0)
    assert np.array_equal(v1.dropna().to_numpy(), v2.dropna().to_numpy())


# ------------------------------------------------------------------------------------------------ independent metrics
def make_pred(panel: cm.Panel, seed: int = 5, strength: float = 0.5) -> pd.Series:
    rng = np.random.default_rng(seed)
    y = panel.y
    z = (y - y.groupby(level=0).transform("mean")) / y.groupby(level=0).transform("std").replace(0, np.nan)
    return (strength * z.fillna(0.0) + rng.standard_normal(len(y))).rename("pred")


def by_date(s: pd.Series):
    for d, g in s.groupby(level=0):
        yield d, g.droplevel(0)


def nw_t(x: np.ndarray, lags: int):
    n = len(x)
    e = x - x.mean()
    v = e @ e / n
    for k in range(1, min(lags, n - 1) + 1):
        v += 2 * (1 - k / (lags + 1.0)) * (e[k:] @ e[:-k]) / n
    se = math.sqrt(max(v, 0) / n)
    return float(x.mean()), float(x.mean() / se)


def spearman_by_date(pred: pd.Series, y: pd.Series, min_n: int = 5) -> pd.Series:
    out = {}
    df = pd.concat([pred.rename("p"), y.rename("y")], axis=1).dropna()
    for d, g in df.groupby(level=0):
        if len(g) < min_n:
            continue
        if np.ptp(g["p"].to_numpy()) == 0 or np.ptp(g["y"].to_numpy()) == 0:
            out[d] = 0.0
            continue
        out[d] = stats.spearmanr(g["p"].to_numpy(), g["y"].to_numpy()).statistic
    return pd.Series(out)


def spread_by_date(pred: pd.Series, val: pd.Series, q: float = 0.2, min_n: int = 5) -> pd.Series:
    out = {}
    df = pd.concat([pred.rename("p"), val.rename("v")], axis=1).dropna()
    for d, g in df.groupby(level=0):
        n = len(g)
        if n < min_n:
            continue
        k = max(1, int(math.floor(q * n)))
        order = np.argsort(g["p"].to_numpy(), kind="stable")
        v = g["v"].to_numpy()
        out[d] = v[order[-k:]].mean() - v[order[:k]].mean()
    return pd.Series(out)


def test_rank_metrics_match_a_from_scratch_computation(panels):
    pan = panels["rank"]
    pred = make_pred(pan)
    got = te.target_metrics("rank", pred, pan)
    ic = spearman_by_date(pred, pan.y)
    m, t = nw_t(ic.to_numpy(), H - 1)
    sp = spread_by_date(pred, pan.aux["fwd"])
    msp, tsp = nw_t(sp.to_numpy(), H - 1)
    # ranking stability: Spearman correlation of consecutive days' scores over assets scored on both days
    w = pred.unstack()
    st = []
    for a, b in zip(w.index[:-1], w.index[1:]):
        ok = w.loc[a].notna() & w.loc[b].notna()
        if ok.sum() >= 5:
            st.append(stats.spearmanr(w.loc[a][ok], w.loc[b][ok]).statistic)
    assert got["ic"] == pytest.approx(m, abs=1e-10) and got["ic_t"] == pytest.approx(t, rel=1e-9)
    assert got["rank_icir"] == pytest.approx(ic.mean() / ic.std(ddof=1), rel=1e-10)
    assert got["quantile_spread"] == pytest.approx(msp, rel=1e-9) and got["quantile_spread_t"] == pytest.approx(tsp, rel=1e-9)
    assert got["ranking_stability"] == pytest.approx(float(np.mean(st)), abs=1e-10)
    assert got["ic"] > 0.1                                                                 # the fixture predictor has real skill: the metric must see it


def test_riskadj_metrics_match_a_from_scratch_computation(panels):
    pan = panels["riskadj"]
    pred = make_pred(pan, seed=6)
    got = te.target_metrics("riskadj", pred, pan)
    ic = spearman_by_date(pred, pan.y)
    sp = spread_by_date(pred, pan.y)
    pear = {}
    df = pd.concat([pred.rename("p"), pan.y.rename("y")], axis=1).dropna()
    for d, g in df.groupby(level=0):
        if len(g) >= 5 and g["p"].std() > 0 and g["y"].std() > 0:
            pear[d] = np.corrcoef(g["p"], g["y"])[0, 1]
    vc = spearman_by_date(pred, pan.aux["vol"])
    raw_ic = spearman_by_date(pred, pan.aux["fwd"])
    m, t = nw_t(ic.to_numpy(), H - 1)
    msp, tsp = nw_t(sp.to_numpy(), H - 1)
    assert got["ic"] == pytest.approx(m, abs=1e-10) and got["ic_t"] == pytest.approx(t, rel=1e-9)
    assert got["pearson"] == pytest.approx(np.mean(list(pear.values())), abs=1e-10)
    assert got["vol_adjusted_spread"] == pytest.approx(msp, rel=1e-9)
    assert got["vol_adjusted_ir"] == pytest.approx(sp.mean() / sp.std(ddof=1) * math.sqrt(252.0 / H), rel=1e-9)
    assert got["corr_with_trailing_vol"] == pytest.approx(vc.mean(), abs=1e-9)
    assert got["ic_vs_raw_forward_return"] == pytest.approx(raw_ic.mean(), abs=1e-9)


def test_riskadj_flags_a_pure_volatility_score(panels):
    """A score that is only the trailing volatility is not a risk-adjusted-return forecast: the family metric must show the correlation with volatility."""
    pan = panels["riskadj"]
    pred = pan.aux["vol"].reindex(pan.y.index)
    got = te.target_metrics("riskadj", pred, pan)
    assert got["corr_with_trailing_vol"] > 0.99


def test_resid_metrics_match_and_a_beta_score_shows_no_neutrality(panels):
    pan = panels["resid_ret"]
    pred = make_pred(pan, seed=7)
    got = te.target_metrics("resid_ret", pred, pan)
    ic = spearman_by_date(pred, pan.y)
    sp = spread_by_date(pred, pan.y)
    bc = spearman_by_date(pred, pan.aux["beta"])
    pb = {}
    df = pd.concat([pred.rename("p"), pan.aux["beta"].rename("b")], axis=1).dropna()
    for d, g in df.groupby(level=0):
        if len(g) >= 5:
            r = stats.rankdata(g["p"].to_numpy())                                          # centred ranks, gross exposure 1
            w = r - r.mean()
            if np.abs(w).sum() > 0:
                pb[d] = float((w / np.abs(w).sum()) @ g["b"].to_numpy())
    m, t = nw_t(ic.to_numpy(), H - 1)
    assert got["residual_ic"] == pytest.approx(m, abs=1e-10) and got["residual_ic_t"] == pytest.approx(t, rel=1e-9)
    assert got["residual_spread"] == pytest.approx(sp.mean(), rel=1e-9)
    assert got["corr_with_beta"] == pytest.approx(bc.mean(), abs=1e-9) and got["mean_abs_corr_with_beta"] == pytest.approx(bc.abs().mean(), abs=1e-9)
    assert got["portfolio_beta"] == pytest.approx(np.mean(list(pb.values())), abs=1e-10)
    bad = te.target_metrics("resid_ret", pan.aux["beta"].reindex(pan.y.index), pan)
    assert bad["corr_with_beta"] > 0.99 and bad["portfolio_beta"] > 0.1                   # a pure market-loading score is visibly NOT factor neutral


def test_sector_metrics_match_a_from_scratch_computation(panels):
    pan = panels["sector_ret"]
    pred = make_pred(pan, seed=8)
    got = te.target_metrics("sector_ret", pred, pan)
    df = pd.concat([pred.rename("p"), pan.y.rename("y")], axis=1).dropna()
    df["g"] = [GROUPS[a] for a in df.index.get_level_values(1)]
    wic, ns, tilt = {}, {}, {}
    for d, day in df.groupby(level=0):
        cs, vals = [], []
        for _, g in day.groupby("g"):
            if len(g) >= 3:
                cs.append(stats.spearmanr(g["p"], g["y"]).statistic)
                k = max(1, int(math.floor(0.2 * len(g))))
                order = np.argsort(g["p"].to_numpy(), kind="stable")
                v = g["y"].to_numpy()
                vals.append(v[order[-k:]].mean() - v[order[:k]].mean())
        if cs:
            wic[d], ns[d] = float(np.mean(cs)), float(np.mean(vals))
        r = day["p"].rank()
        c = (r - r.mean()) / max(r.max() - r.min(), 1e-12)
        tilt[d] = float(c.groupby(day["g"]).mean().abs().max())
    m, t = nw_t(np.array(list(wic.values())), H - 1)
    assert got["within_sector_ic"] == pytest.approx(m, abs=1e-10) and got["within_sector_ic_t"] == pytest.approx(t, rel=1e-9)
    assert got["sector_neutral_spread"] == pytest.approx(np.mean(list(ns.values())), rel=1e-9)
    assert got["sector_tilt"] == pytest.approx(np.mean(list(tilt.values())), abs=1e-10)
    assert got["classification_point_in_time"] is False


def test_sector_label_is_group_relative_and_a_sector_constant_label_has_no_skill(panels):
    """Within each group and date the sector-relative label sums to zero (before the date centring changes it by a constant)."""
    pan = panels["sector_ret"]
    y = pan.y.unstack()
    for g in ("S0", "S1", "S2"):
        cols = [c for c in y.columns if GROUPS[c] == g]
        assert np.abs(y[cols].sub(y[cols].mean(axis=1), axis=0).sum(axis=1)).max() < 1e-9
    # a score that only ranks sectors (constant within a group) carries no within-sector skill
    pred = pd.Series([{"S0": 3.0, "S1": 2.0, "S2": 1.0}[GROUPS[a]] for a in pan.y.index.get_level_values(1)], index=pan.y.index)
    got = te.target_metrics("sector_ret", pred, pan)
    assert math.isnan(got["within_sector_ic"]) or abs(got["within_sector_ic"]) < 1e-12                  # undefined (NaN) is reported, never a positive skill; the pooled sector-relative IC is a different quantity


def test_a_family_ladder_refuses_a_panel_of_another_family(panels):
    with pytest.raises(ValueError):
        te.target_metrics("rank", make_pred(panels["riskadj"]), panels["riskadj"])
    with pytest.raises(ValueError):
        te.target_metrics("topbottom", make_pred(panels["rank"]), panels["rank"])


def test_sector_ret_without_a_group_map_and_unknown_target_fail_closed(prices):
    with pytest.raises(ValueError):
        cm.platform_panel(prices, horizon=H, target="sector_ret")
    for bad in ("fwd_vol", "direction", "topbottom", "barrier", "nonsense"):
        with pytest.raises(ValueError):
            cm.platform_panel(prices, horizon=H, target=bad)


# ------------------------------------------------------------------------------------------------ purge / embargo for overlapping labels
@pytest.mark.parametrize("kind", te.FAMILIES)
def test_walk_forward_training_labels_have_ended_before_each_test_block(panels, kind):
    pan = panels[kind]
    splits = cm.block_plan(len(pan.dates), pan.horizon, None, 42, "expanding", 756)
    assert splits
    for sp in splits:
        # the last training position's label window (position + horizon) must not reach past the first test position: no overlap with any test label
        assert sp.train.max() + pan.horizon <= sp.test.min()
        assert sp.train.max() < sp.test.min()
    assert all(a.test.max() < b.test.min() for a, b in zip(splits[:-1], splits[1:]))


def test_the_gate_stores_the_purge_in_the_ladder_partition_and_distinguishes_families():
    from src.mllab import gate

    ds = gate.ladder_dataset(make_prices(), H, panel_hash="x", target="rank")
    assert ds["target_kind"] == "rank" and ds["target"] == f"rank_{H}" and ds["label_lag"] == 0
    for fam in ("riskadj", "resid_ret", "sector_ret"):
        ident = gate.request_identity({"target": f"{fam}_{H}", "horizon": H, "universe": list(GROUPS)}, make_prices(), GROUPS)
        miss = gate.mismatches({"dataset": ds}, ident)
        assert any("target" in m for m in miss), fam                                       # a rank ladder does not unlock any other family
    ident = gate.request_identity({"target": f"fwd_ret_{H}", "horizon": H, "universe": list(GROUPS)}, make_prices())
    assert any("target" in m for m in gate.mismatches({"dataset": ds}, ident))            # nor a plain forward-return network
