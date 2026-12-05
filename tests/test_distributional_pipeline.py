"""The point-in-time walk-forward pipeline and the sequential evidence on score differences: features and targets by definition, labels that had not ended never train a model, the future rewritten leaves earlier
forecasts untouched, the oracle bounds every model in a simulated world, no skill is found in pure noise, and the anytime-valid comparison has the stated error rate."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.distributional import evidence as ev
from src.distributional import pipeline as pl
from src.distributional import scoring as sc
from src.distributional import sim
from src.distributional.predictive import Normal

FAST = ("constant_normal", "vol_scaled_normal", "linear_qr", "dboost_normal", "bayes_linear")


def test_features_use_only_returns_up_to_the_row_and_match_their_definitions():
    r = np.random.default_rng(0).standard_normal(300) * 0.01
    X = pl.features(r)
    assert np.isnan(X[:62]).all() and np.isfinite(X[62:]).all()
    t = 200
    assert X[t, 0] == r[t] and X[t, 1] == pytest.approx(r[t - 4:t + 1].mean()) and X[t, 2] == pytest.approx(r[t - 20:t + 1].mean())
    assert X[t, 3] == pytest.approx(math.log(r[t - 4:t + 1].std(ddof=1))) and X[t, 5] == pytest.approx(math.log(r[t - 62:t + 1].std(ddof=1))) and X[t, 7] == pytest.approx(r[t - 62:t + 1].sum())
    r2 = r.copy()
    r2[t + 1:] = 9.0
    assert np.array_equal(X[:t + 1], pl.features(r2)[:t + 1], equal_nan=True)                                          # rewriting the future never changes a feature row at or before t


def test_targets_are_the_next_h_returns_summed():
    r = np.arange(1.0, 11.0)
    y = pl.targets(r, 3)
    assert y[0] == r[1:4].sum() and y[6] == r[7:10].sum() and np.isnan(y[7:]).all()


def test_a_label_that_has_not_ended_never_trains_a_model(monkeypatch):
    seen = []

    class Spy:
        def fit(self, X, y):
            seen.append(len(y))
            return self

        def predict(self, Xn):
            return Normal(np.zeros(len(Xn)), np.ones(len(Xn)))

    monkeypatch.setattr(pl, "make_model", lambda name, h, seed=0: Spy())
    r = np.random.default_rng(1).standard_normal(1200) * 0.01
    h, min_train = 5, 400
    out = pl.walk_forward(r, horizon=h, models=("constant_normal",), min_train=min_train, refit_every=30)
    first = out["first_origin"]
    assert seen[0] == (first - h) - (pl.WARMUP - 1) + 1                                                  # rows s = 62 .. first - h: exactly those whose label ended by the origin
    blocks = sorted(set(seen))                                                                          # two models (the one asked for and the baseline) are fitted at each refit
    assert len(blocks) > 3 and all(b - a == 150 for a, b in zip(blocks, blocks[1:]))                    # the training set grows by exactly the days between refits: 30 origins x a stride of 5 days


def test_the_future_may_be_rewritten_and_the_earlier_forecasts_do_not_move():
    r = sim.ar_garch_returns(1600, seed=2)["returns"]
    a = pl.audit(r, 1200, models=FAST, horizon=5, min_train=500, refit_every=40)
    assert a["passed"] and a["origins_compared"] > 30 and a["max_abs_difference"] == 0.0


def test_the_audit_catches_a_forecast_that_peeks(monkeypatch):
    real = pl.features

    def leaky(r):
        X = real(r)
        r = np.asarray(r)
        X[:-1, 0] = r[1:]                                                                              # the feature "r_t" is replaced by TOMORROW's return
        return X

    monkeypatch.setattr(pl, "features", leaky)
    r = sim.ar_garch_returns(1400, seed=3)["returns"]
    a = pl.audit(r, 1000, models=("constant_normal", "linear_qr"), horizon=5, min_train=500, refit_every=40)
    assert not a["passed"] and a["max_abs_difference"] > 0


def test_in_a_garch_world_the_oracle_is_best_and_volatility_scaling_beats_the_constant():
    w = sim.ar_garch_returns(3200, seed=4, nu=6.0)
    out = pl.walk_forward(w["returns"], horizon=1, models=FAST, min_train=800, refit_every=150, stride=2, oracle=w["oracle"])
    m = out["models"]
    assert m["oracle"]["crps"] < min(v["crps"] for k, v in m.items() if k not in ("oracle", "linear_qr"))               # linear_qr's CRPS is the 19-level approximation (it ignores the tails): not comparable with an exact CRPS
    assert m["linear_qr"]["comparison_score"] == "crps_q19" and m["vol_scaled_normal"]["comparison_score"] == "crps"
    assert m["vol_scaled_normal"]["crps"] < m["constant_normal"]["crps"] * 0.995                                   # volatility clustering is the one thing that is forecastable (the oracle gains only 2% in CRPS in this world: the room is small)
    assert m["vol_scaled_normal"]["log_score"] < m["constant_normal"]["log_score"] - 0.01 and m["oracle"]["log_score"] < m["vol_scaled_normal"]["log_score"]
    assert abs(m["oracle"]["coverage_90"] - 0.9) < 0.03 and m["oracle"]["pit_ks_p"] > 1e-3                          # the truth is calibrated
    assert m["constant_normal"]["dm_vs_baseline"]["p_value"] < 0.01 and m["constant_normal"]["crps_skill_vs_baseline"] < 0


def test_no_distributional_model_beats_the_volatility_scaled_normal_on_pure_noise():
    r = np.random.default_rng(5).standard_normal(3000) * 0.01
    out = pl.walk_forward(r, horizon=1, models=FAST + ("dboost_t",), min_train=800, refit_every=200, stride=3)
    for name, row in out["models"].items():
        if name in ("constant_normal", "vol_scaled_normal"):
            continue
        assert row["crps_skill_vs_baseline"] < 0.02, (name, row["crps_skill_vs_baseline"])                         # skill is below the 2% line: nothing to find in noise


def test_the_scores_cover_the_stated_diagnostics_and_overlapping_horizons_thin_the_origins():
    r = sim.ar_garch_returns(2200, seed=6)["returns"]
    out = pl.walk_forward(r, horizon=10, models=("vol_scaled_normal", "linear_qr", "bayes_linear"), min_train=700, refit_every=10, keep_forecasts=True)
    assert out["stride"] == 10 and np.all(np.diff(out["origins"]) == 10)
    row = out["models"]["linear_qr"]
    assert set(row["pinball"]) == {"0.05", "0.25", "0.5", "0.75", "0.95"} and row["log_score"] is None and 0 <= row["coverage_90"] <= 1 and len(row["coverage_90_interval"]) == 2
    assert "dm_vs_baseline" in row and out["models"]["bayes_linear"]["log_score"] is not None
    assert sum(len(p) for p in out["forecasts"]["bayes_linear"]) == out["n_origins"]


def test_a_model_that_cannot_be_fitted_is_reported_not_hidden(monkeypatch):
    class Bad:
        def fit(self, X, y):
            raise ValueError("deliberate failure")

    real = pl.make_model
    monkeypatch.setattr(pl, "make_model", lambda name, h, seed=0: Bad() if name == "linear_qr" else real(name, h, seed))
    r = sim.ar_garch_returns(1500, seed=7)["returns"]
    out = pl.walk_forward(r, horizon=5, models=("linear_qr", "constant_normal"), min_train=500, refit_every=50)
    assert "deliberate failure" in out["models"]["linear_qr"]["note"] and out["models"]["constant_normal"]["crps"] > 0


def test_estimates_scale_with_models_and_origins_and_inputs_are_validated():
    a = pl.estimate_seconds(["bayes_linear"], 2000, 5, 5, 20, 750)
    b = pl.estimate_seconds(["bayes_linear", "mdn", "pnn_t"], 2000, 5, 5, 20, 750)
    c = pl.estimate_seconds(["mdn"], 4000, 5, 5, 20, 750)
    assert b > a and c > pl.estimate_seconds(["mdn"], 2000, 5, 5, 20, 750)
    r = sim.ar_garch_returns(1200, seed=8)["returns"]
    for kw in (dict(models=("nope",)), dict(models=()), dict(horizon=0), dict(min_train=100), dict(stride=0), dict(refit_every=0)):
        with pytest.raises(ValueError):
            pl.walk_forward(r, **{"min_train": 500, **kw})
    with pytest.raises(ValueError):
        pl.walk_forward(r[:300])
    with pytest.raises(ValueError):
        pl.audit(r, 200)
    with pytest.raises(ValueError):
        pl.walk_forward(np.where(np.arange(1200) == 7, np.nan, r))


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ sequential evidence
def test_a_better_forecaster_is_found_a_worse_one_is_found_and_identical_ones_are_refused():
    rng = np.random.default_rng(0)
    base = np.abs(rng.standard_normal(600)) + 1.0
    a, b = base - 0.15, base + rng.normal(0, 0.05, 600)
    r = ev.compare_scores(a, b, bound=1.0)
    assert r["verdict"] == "A better" and r["mean_score_difference"] < 0 and r["anytime_valid"] and r["bound_declared"] and r["diebold_mariano"]["p_value"] < 0.001
    assert ev.compare_scores(b, a, bound=1.0)["verdict"] == "B better"
    with pytest.raises(ValueError):
        ev.compare_scores(base, base)
    r2 = ev.compare_scores(a, b)
    assert not r2["anytime_valid"] and any("NOT anytime-valid" in n for n in r2["notes"])


def test_the_false_positive_rate_of_the_sequential_comparison_respects_alpha_under_the_null():
    rng = np.random.default_rng(1)
    reps, hits = 150, 0
    for _ in range(reps):
        a, b = rng.exponential(1.0, 250), rng.exponential(1.0, 250)                                          # two forecasters with the same score distribution
        hits += ev.compare_scores(a, b, bound=6.0, grid=51)["verdict"] != "no decision"
    lo, hi = sc.wilson(hits, reps, 0.95)
    assert lo <= 0.05, (hits, lo, hi)                                                                         # the guarantee is <= 5%: contradicted only if the interval lies wholly above it


def test_clipped_differences_are_counted_and_stated():
    rng = np.random.default_rng(2)
    a, b = rng.normal(0, 1, 300), rng.normal(0, 1, 300)
    r = ev.compare_scores(a, b, bound=1.0, grid=51)
    assert r["clipped_differences"] > 0 and any("clipped" in n for n in r["notes"])


def test_overlapping_horizons_are_thinned_before_the_evidence_is_formed():
    rng = np.random.default_rng(3)
    a = rng.exponential(1.0, 500)
    r = ev.compare_scores(a, a + 0.3, bound=1.0, stride=5, lag=4, grid=51)
    assert r["n"] == 100 and r["stride"] == 5 and r["verdict"] == "A better"


def test_the_evidence_inputs_are_validated():
    z = np.random.default_rng(4).random(50)
    for kw in (dict(stride=0), dict(alpha=0.9), dict(bound=-1.0), dict(grid=3)):
        with pytest.raises(ValueError):
            ev.compare_scores(z, z + 0.1, **kw)
    with pytest.raises(ValueError):
        ev.compare_scores(z, z[:40])
