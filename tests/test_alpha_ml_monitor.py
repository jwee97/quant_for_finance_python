"""S13.0.22: signal deterioration monitoring: CUSUM (calibrated by simulation, compared with Siegmund's approximation), the e-detector's false-alarm bound, detection delay, point in time."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.alphalab import monitor as mo


def test_cusum_path_recursion_and_reflection():
    z = np.array([0.0, -1.0, -1.0, 2.0, 5.0, -3.0])
    S = mo.cusum_path(z, k=0.5)
    exp, s = [], 0.0
    for v in z:
        s = max(0.0, s - v - 0.5)
        exp.append(s)
    assert np.allclose(S, exp) and (S >= 0).all() and S[4] == 0.0              # a good run resets the statistic to zero


def test_calibrated_threshold_hits_target_arl_and_siegmund_is_close():
    cal = mo.calibrate_h(k=0.5, arl0=300, n_sim=1000, seed=1)
    assert abs(cal["arl0_simulated"] - 300) < 4 * cal["se"] + 15
    assert cal["censored"] < 0.02
    assert abs(cal["siegmund_arl0"] / cal["arl0_simulated"] - 1) < 0.2          # the approximation is within 20% of the simulation
    # independent simulation with other random numbers agrees with the calibrated one
    check = mo.cusum_arl(0.5, cal["h"], n_sim=800, max_n=3000, seed=99)
    assert abs(check["arl"] - 300) < 4 * check["se"] + 25
    # out-of-control: a one-sigma drop is found much faster
    out = mo.cusum_arl(0.5, cal["h"], shift=1.0, n_sim=800, max_n=500, seed=3)
    assert out["arl"] < 15 and out["arl"] < 0.1 * check["arl"]


def _ic_series(rng, n, mean=0.04, sd=0.12, drop_at=None, drop=0.0, start="2014-01-01"):
    x = mean + sd * rng.standard_normal(n)
    if drop_at is not None:
        x[drop_at:] -= drop
    return pd.Series(x, index=pd.bdate_range(start, periods=n))


def test_monitor_detects_a_persistent_drop_with_a_short_delay_and_locates_it():
    h = mo.calibrate_h(0.5, 1500, n_sim=300, seed=5)["h"]                      # ARL0 = 1500: false alarms are rare in the 250 monitored dates before the change
    delays, located, early = [], [], 0
    for k in range(60):
        rng = np.random.default_rng(10 + k)
        ic = _ic_series(rng, 900, drop_at=500, drop=0.12)                    # the mean falls by one standard deviation at position 500
        r = mo.monitor_ic(ic, burn_in=250, delta_sigma=1.0, h=h)
        a = r["cusum"]["alarm_index"]
        assert a is not None
        if a < 250:
            early += 1
            continue
        delays.append(a - 250)
        located.append(abs(ic.index.get_loc(r["cusum"]["estimated_change_date"]) - 500))
    assert early / 60 < 0.35                                                  # P(false alarm in 250 dates) is about 0.15 at ARL0 = 1500, plus the cost of an estimated reference
    assert np.median(delays) < 25
    assert np.median(located) < 20


def test_false_alarm_rates_under_no_change_follow_the_run_length_design():
    n_mon, reps = 500, 120
    cus, edt = 0, 0
    for k in range(reps):
        ic = _ic_series(np.random.default_rng(500 + k), 250 + n_mon)
        r = mo.monitor_ic(ic, burn_in=250, delta_sigma=1.0, arl0=500, alpha=0.001, n_sim=400, seed=2)
        cus += r["cusum"]["alarm_index"] is not None
        edt += r["e_detector"]["alarm_index"] is not None
    # ARL0 = 500 means P(alarm within 500) is about 1 - exp(-1) = 0.63 for an exponential run length; the estimated reference adds some false alarms (reported, not hidden)
    assert 0.35 < cus / reps < 0.85, cus / reps
    # e-detector: P(alarm by n) <= alpha * n = 0.5 (Ville on R_t + (n - t)); usually far below
    assert edt / reps <= 0.5 + 0.1
    ar = mo.monitor_ic(_ic_series(np.random.default_rng(1), 800), burn_in=250, h=6.0)
    assert ar["cusum"]["calibration"]["siegmund_arl0"] > 0


def test_e_detector_alarms_on_a_big_persistent_drop_and_clips_are_counted():
    rng = np.random.default_rng(3)
    ic = _ic_series(rng, 900, drop_at=500, drop=0.15)
    ic.iloc[600] = 5.0                                                          # an impossible IC is clipped to the bound and counted
    r = mo.monitor_ic(ic, burn_in=250, delta_sigma=1.0, arl0=300, alpha=0.001, bound=0.5, n_sim=300)
    assert r["e_detector"]["n_clipped"] >= 1 and r["e_detector"]["alarm_index"] is not None


def test_monitor_is_point_in_time_and_validates_inputs():
    rng = np.random.default_rng(4)
    ic = _ic_series(rng, 800, drop_at=600, drop=0.2)
    a = mo.monitor_ic(ic, burn_in=250, h=5.0)
    ic2 = ic.copy()
    ic2.iloc[650:] = np.random.default_rng(0).standard_normal(150) * 3             # rewrite the future after 650
    b = mo.monitor_ic(ic2, burn_in=250, h=5.0)
    n = 650 - 250
    assert np.allclose(a["cusum"]["path"].iloc[:n], b["cusum"]["path"].iloc[:n])
    assert a["reference"] == b["reference"]
    assert np.allclose(a["e_detector"]["statistic"].iloc[:n], b["e_detector"]["statistic"].iloc[:n])
    with pytest.raises(ValueError):
        mo.monitor_ic(ic.iloc[:100], burn_in=250)
    with pytest.raises(ValueError):
        mo.monitor_ic(pd.Series(np.ones(400), index=pd.bdate_range("2020-01-01", periods=400)), burn_in=250)
    # thinning keeps every thin-th IC
    t = mo.monitor_ic(ic, burn_in=100, h=5.0, thin=3)
    assert t["n_monitored"] == len(ic.iloc[::3]) - 100
