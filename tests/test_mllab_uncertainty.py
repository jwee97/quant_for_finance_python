"""S14.12-14: interval calibration (static versus rolling conformal, Wilson intervals, drift under shift), model disagreement, ensemble diversity (exact ambiguity decomposition, equicorrelation closed form)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.mllab import core as cm
from src.mllab import uncertainty as un


def _panel_series(rng, T=500, N=30, sigma=1.0, vol_shift_at=None, vol_mult=2.5):
    idx = pd.MultiIndex.from_product([pd.bdate_range("2018-01-01", periods=T), [f"a{i}" for i in range(N)]], names=["date", "asset"])
    s = np.full(T, sigma)
    if vol_shift_at is not None:
        s[vol_shift_at:] *= vol_mult
    noise = rng.standard_normal((T, N)) * s[:, None]
    pred = pd.Series(rng.standard_normal(T * N), index=idx)
    y = pd.Series(pred.to_numpy() + noise.reshape(-1), index=idx)
    return pred, y


def test_gaussian_interval_has_exact_nominal_coverage_in_a_stable_world_and_conformal_matches_it():
    pred, y = _panel_series(np.random.default_rng(0), 600, 40)
    r = un.interval_report(pred, y, level=0.9, window=126)
    assert abs(r["gaussian"]["coverage"] - 0.9) < 0.01 and abs(r["conformal"]["coverage"] - 0.9) < 0.012
    lo, hi = r["conformal"]["wilson"]
    assert lo < 0.9 < hi + 0.02
    assert r["gaussian"]["width"] == pytest.approx(2 * stats.norm.ppf(0.95) * r["sigma_static"])
    assert max(r["gaussian"]["by_block"]) - min(r["gaussian"]["by_block"]) < 0.03


def test_static_interval_loses_its_coverage_after_a_volatility_shift_and_rolling_conformal_recovers():
    pred, y = _panel_series(np.random.default_rng(1), 700, 40, vol_shift_at=350, vol_mult=2.5)
    r = un.interval_report(pred, y, level=0.9, window=60)
    assert r["gaussian"]["by_block"][-1] < 0.7                                               # the claimed 90% interval covers far less once volatility has risen
    assert r["conformal"]["by_block"][-1] > 0.86 and r["conformal"]["by_block"][-1] > r["gaussian"]["by_block"][-1] + 0.15
    with pytest.raises(ValueError):
        un.interval_report(pred.iloc[:400], y.iloc[:400])


def test_conformal_interval_is_point_in_time():
    pred, y = _panel_series(np.random.default_rng(2), 400, 20)
    a = un.interval_report(pred, y, horizon=3)
    y2 = y.copy()
    d = y2.index.get_level_values(0)
    y2[d >= pd.bdate_range("2018-01-01", periods=400)[300]] += 100.0
    b = un.interval_report(pred, y2, horizon=3)
    # coverage of dates before the rewrite does not depend on anything after it
    assert np.allclose(a["coverage_series"].iloc[:230].to_numpy(), b["coverage_series"].iloc[:230].to_numpy())


def test_pit_is_uniform_for_a_calibrated_gaussian_and_not_for_an_overconfident_one():
    rng = np.random.default_rng(3)
    pred = pd.Series(rng.standard_normal(20000))
    y = pred + rng.standard_normal(20000)
    assert un.pit_uniformity(pred, y, 1.0)["p_value"] > 0.01 and abs(un.pit_uniformity(pred, y, 1.0)["central_50_share"] - 0.5) < 0.012
    bad = un.pit_uniformity(pred, y, 0.5)
    assert bad["p_value"] < 1e-6 and bad["central_50_share"] < 0.4


def test_ambiguity_decomposition_is_an_exact_identity_for_any_weights():
    rng = np.random.default_rng(4)
    idx = pd.RangeIndex(5000)
    y = pd.Series(rng.standard_normal(5000), index=idx)
    preds = {f"m{i}": y + rng.standard_normal(5000) * (0.5 + i) + 0.3 * i for i in range(4)}
    for w in (None, [0.1, 0.2, 0.3, 0.4], [1, 0, 0, 0]):
        r = un.ensemble_diversity(preds, y, w)
        assert r["identity_gap"] < 1e-12
        assert r["ensemble_mse"] <= r["mean_member_mse"] + 1e-12                         # the ensemble is never worse than its (weighted) average member
    one = un.ensemble_diversity(preds, y, [1, 0, 0, 0])
    assert one["ambiguity"] == pytest.approx(0.0, abs=1e-12)                                  # all weight on one member: the ensemble IS that member, zero ambiguity
    with pytest.raises(ValueError):
        un.ensemble_diversity({"a": y}, y)


@pytest.mark.parametrize("rho", [0.0, 0.5, 0.9])
def test_ensemble_error_variance_follows_the_equicorrelation_closed_form(rho):
    rng = np.random.default_rng(5)
    n, M = 60000, 5
    common = rng.standard_normal(n)
    y = pd.Series(rng.standard_normal(n))
    preds = {f"m{i}": y + np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal(n) for i in range(M)}
    r = un.ensemble_diversity(preds, y)
    assert r["ensemble_mse"] == pytest.approx(un.equicorrelated_ensemble_mse(1.0, rho, M), rel=0.03)
    assert r["mean_error_correlation"] == pytest.approx(rho, abs=0.02)
    assert r["variance_reduction"] == pytest.approx(1.0 / (rho + (1 - rho) / M), rel=0.04)


def test_disagreement_tracks_error_when_models_err_independently_and_not_otherwise():
    rng = np.random.default_rng(6)
    T, N, M = 300, 30, 4
    idx = pd.MultiIndex.from_product([pd.bdate_range("2019-01-01", periods=T), [f"a{i}" for i in range(N)]], names=["date", "asset"])
    truth = pd.Series(rng.standard_normal(T * N), index=idx)
    y = truth + 0.5 * rng.standard_normal(T * N)
    tau = pd.Series(0.3 + 2.0 * rng.random(T * N), index=idx)                                # row-specific model noise: the models disagree more where they are less reliable
    het = {f"m{i}": truth + tau * rng.standard_normal(T * N) for i in range(M)}
    homo = {f"m{i}": truth + 1.0 * rng.standard_normal(T * N) for i in range(M)}
    a, b = un.disagreement(het, y), un.disagreement(homo, y)
    assert a["corr_with_error"] > 0.15 and abs(b["corr_with_error"]) < 0.05
    assert a["ic_by_tercile"][0] > a["ic_by_tercile"][2] + 0.1                                # the ensemble ranks better where the models agree
    assert set(a["pairwise_ic_corr"]) == {f"m{i} vs m{j}" for i in range(M) for j in range(i + 1, M)}
    with pytest.raises(ValueError):
        un.disagreement({"a": truth}, y)


def test_ensemble_of_real_models_has_nonnegative_ambiguity_and_helps_in_a_noisy_world():
    p = cm.simulate_panel(n_assets=30, n_days=450, truth="mixed", strength=0.4, seed=7)
    preds = {m: cm.walk_forward(p, (lambda m=m: cm.make_model(m)), None, 200, 50) for m in ("ridge", "forest", "gbm")}
    r = un.ensemble_diversity(preds, p.y)
    assert r["identity_gap"] < 1e-10 and r["ambiguity"] > 0 and r["ensemble_mse"] <= r["mean_member_mse"]
