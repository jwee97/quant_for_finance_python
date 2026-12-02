"""Simulated-truth studies (``src/models/regime_sim.py``): the matching rule, the generators, and the qualitative guarantees the studies exist to show. All synthetic, labelled as such; the one
historical function is checked only for plumbing, the offline store and the absence of any score."""

from __future__ import annotations

import numpy as np
import pytest

from src.models import regime_bayes as rb
from src.models import regime_sim as sm


def test_f1_matching_is_one_to_one_causal_and_counts_false_alarms():
    r = sm.f1_within_margin([100, 200], [105, 130, 210], 20)
    assert r["delays"] == [5, 10] and r["false_alarms"] == 1 and r["precision"] == pytest.approx(2 / 3) and r["recall"] == 1.0 and r["f1"] == pytest.approx(0.8)
    early = sm.f1_within_margin([100], [95], 20)                         # an alarm before the change cannot be caused by it
    assert early["recall"] == 0.0 and early["false_alarms"] == 1 and early["f1"] == 0.0
    twice = sm.f1_within_margin([100], [101, 102], 20)                    # one change cannot be detected twice
    assert twice["delays"] == [1] and twice["false_alarms"] == 1
    none = sm.f1_within_margin([], [], 10)
    assert np.isnan(none["f1"]) and np.isnan(none["precision"])
    assert sm.f1_within_margin([50], [], 10)["recall"] == 0.0


def test_the_generator_is_reproducible_and_reports_the_true_change_points():
    a, b = sm.simulate_changepoints(500, 80, seed=3), sm.simulate_changepoints(500, 80, seed=3)
    np.testing.assert_array_equal(a["x"], b["x"])
    assert len(a["x"]) == 500 and a["kind"] == "simulated" and all(5 <= c < 500 for c in a["change_points"]) and a["change_points"] == sorted(a["change_points"])
    v = sm.simulate_changepoints(2000, 200, level_sd=0.0001, vol_ratio=4.0, seed=4)
    cps = [0] + v["change_points"] + [2000]
    sds = [v["x"][a_:b_].std() for a_, b_ in zip(cps[:-1], cps[1:]) if b_ - a_ > 30]
    assert max(sds) / min(sds) > 2.5


def test_the_detection_study_has_a_low_false_alarm_rate_under_the_null_and_alarms_follow_changes():
    d = sm.detection_study(8, T=300, mean_run=100, seed=5)
    assert d["kind"] == "simulated" and d["study"] == "detection"
    assert d["false_alarms_per_1000_null"]["mean"] < 15.0
    assert d["recall"]["mean"] > 0.3 and d["delay"]["mean"] is not None and d["delay"]["median"] <= 10
    assert d["detected_changes"] <= d["n_true_changes"]
    d2 = sm.detection_study(8, T=300, mean_run=100, seed=5, threshold=0.9)
    assert d2["false_alarms_per_1000_null"]["mean"] <= d["false_alarms_per_1000_null"]["mean"] + 1e-12            # a higher threshold cannot add false alarms


def test_the_hazard_study_recovers_the_order_of_magnitude():
    h = sm.hazard_recovery_study(4, T=700, true_mean_run=60, seed=6)
    assert h["share_within_factor_2"] >= 0.75 and h["kind"] == "simulated"


def test_the_correct_filter_is_calibrated_and_the_smoothed_probabilities_are_sharper():
    c = sm.calibration_study(6, T=600, seed=7)
    t = c["filtered_true_parameters"]
    assert t["probability_kind"] == "filtered" and t["ece"] < 0.04
    for row in t["reliability"]:
        if row["n"] > 300:
            assert abs(row["frequency"] - row["mean_probability"]) < 0.07
    s = c["smoothed_true_parameters"]
    assert s["probability_kind"] == "smoothed" and s["brier"] < t["brier"] and s["accuracy_at_0_5"] > t["accuracy_at_0_5"]
    assert c["filtered_fitted_out_of_sample"]["parameters"] == "estimated_before" and c["filtered_fitted_out_of_sample"]["ece"] < 0.12


def test_trading_on_smoothed_probabilities_looks_better_than_filtered_and_that_is_look_ahead():
    b = sm.smoothing_bias_demo(40, T=500, seed=8)
    sh = b["annualised_sharpe"]
    d = b["smoothed_minus_filtered"]
    assert d["mean"] > 0 and d["mean"] > 3 * d["se"]                                              # the bias is statistically clear
    assert sh["smoothed"]["mean"] > sh["filtered"]["mean"] and sh["filtered"]["mean"] > sh["buy_and_hold"]["mean"]
    assert sh["smoothed"]["mean"] > sh["oracle"]["mean"] - 3 * sh["oracle"]["se"]                  # it even rivals knowing the true regimes: the signature of leakage
    assert b["kind"] == "simulated" and "look-ahead" in b["note"] and 0.5 < b["label_agreement_filtered_vs_smoothed"] <= 1.0


def test_filtered_alarms_do_not_change_when_the_future_is_rewritten():
    sim = sm.simulate_changepoints(400, 100, seed=9)
    x = sim["x"].copy()
    y = x.copy()
    y[300:] += 8.0
    a = rb.bocpd_online(x, "student_t", rb.ConstantHazard(100.0), burn_in=30, short_runs=(5,), keep="none")
    b = rb.bocpd_online(y, "student_t", rb.ConstantHazard(100.0), burn_in=30, short_runs=(5,), keep="none")
    np.testing.assert_array_equal(a.short_mass[5][:270], b.short_mass[5][:270])


def test_hmm_recovery_study_small():
    r = sm.hmm_recovery_study(3, T=1200, seed=10)
    assert max(r["stay_abs_error"]["max"]) < 0.06 and max(r["sigma_abs_error"]["max"]) < 0.4


def test_historical_loader_is_offline_validated_and_the_illustration_makes_no_scores():
    assert "SPY" in sm.available_tickers()
    r = sm.load_daily_returns("SPY")
    assert len(r) > 4000 and np.isfinite(r).all() and abs(r).max() < 0.5
    for bad in ("../etc/passwd", "spy", "ZZZZ", "", "SPY;ls"):
        with pytest.raises(ValueError):
            sm.load_daily_returns(bad)
    h = sm.historical_illustration("SPY", start="2015-01-01", end="2019-12-31", fit_fraction=0.5)
    assert h["kind"] == "historical" and "No regime truth" in h["note"] and h["bocpd"]["probability_kind"] == "filtered"
    assert h["hmm"]["filtered_high_vol"]["probability_kind"] == "filtered" and h["hmm"]["smoothed_high_vol"]["probability_kind"] == "smoothed"
    assert not any(k in h for k in ("f1", "sharpe", "performance", "score"))
    assert len(h["hmm"]["filtered_high_vol"]["values"]) == len(h["hmm"]["dates"])
    with pytest.raises(ValueError, match="not enough"):
        sm.historical_illustration("SPY", start="2019-01-01", end="2019-06-30")
