"""Section 5 round 14 (independent verifier): confirmed defects from the blind probe harness (tests/verify_r14_blind_harness.py) and from the hand probes of the S05 modules, each a STRICT xfail pin whose body
asserts the correct behaviour and fails today for the stated reason under ``--runxfail``. When a defect is fixed the pin flips and strict xfail forces its removal. Ten positive controls prove the legitimate
inputs still work.

Defect classes: LIMIT-OFF = a tolerance / limit that is infinite, a flag or NaN silently switches the check it guards OFF (the repository's own finite_limit docstring describes exactly this hazard);
RAW-ERROR = a raw non-domain exception type (OutOfBoundsDatetime, OverflowError) instead of the module's documented error."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.research import datalayer as dl, integrity as ri, universe_pit as up

warnings.filterwarnings("ignore")
IDX = pd.bdate_range("2023-01-02", periods=60)
DATA = pd.DataFrame({"c": np.arange(60.0)}, index=IDX)
LEAKY = lambda d: d.shift(-1)                                                                 # noqa: E731  (the builder reads the next row: look-ahead)
HONEST = lambda d: d.shift(1)                                                                 # noqa: E731
CUTS = [IDX[30], IDX[45]]


def refused_or(call, still_flags):
    """True when the hostile value is refused with a ValueError/TypeError, or the check still reports the defect."""
    try:
        r = call()
    except (ValueError, TypeError):
        return True
    return still_flags(r)


# ------------------------------------------------------------------------------------------------------------------ controls (legitimate inputs still work)
def test_control_truncation_invariance_flags_a_leaky_builder_and_passes_an_honest_one():
    assert ri.truncation_invariance(LEAKY, DATA, CUTS)["passed"] is False
    assert ri.truncation_invariance(HONEST, DATA, CUTS)["passed"] is True
    assert ri.truncation_invariance(HONEST, DATA, CUTS, tol=1e-6)["passed"] is True


def test_control_missing_data_flags_an_all_missing_column_at_the_default_and_at_explicit_limits():
    df = pd.DataFrame({"a": [np.nan] * 10, "b": [1.0] * 10})
    assert not ri.missing_data(df)["passed"] and not ri.missing_data(df, max_share=0.5, max_gap=3)["passed"]
    assert ri.missing_data(df[["b"]])["passed"]


def test_control_alignment_flags_a_value_claimed_before_it_was_available():
    ser = {"A": pd.DataFrame({"available_at": pd.to_datetime(["2024-01-01", "2024-01-03"], utc=True), "value": [1.0, 2.0]})}
    dts = ["2024-01-02", "2024-01-04"]
    claimed = pd.DataFrame({"A": [2.0, 2.0]}, index=pd.to_datetime(dts))
    assert not ri.alignment(ser, dts, claimed)["passed"]
    honest = pd.DataFrame({"A": [1.0, 2.0]}, index=pd.to_datetime(dts))
    assert ri.alignment(ser, dts, honest)["passed"]


def test_control_the_store_reads_back_an_instant_one_millisecond_before_the_maximum():
    s = dl.BitemporalStore()
    s.append("x", "A", "2024-01-01", "2262-04-11T23:00:00Z", 1.0)
    assert len(s.as_of("x", "A", "2262-04-11T23:30:00Z")) == 1


@pytest.mark.parametrize("v", ["2024-01-05", "2024-01-05T10:30:00+02:00", pd.Timestamp("2024-01-05", tz="UTC"), np.datetime64("2024-01-05")])
def test_control_valid_time_spellings_give_one_answer(v):
    s = dl.BitemporalStore()
    s.append("x", "A", "2024-01-01", "2024-01-05", 1.0)
    assert s.as_of("x", "A", v)["value"].tolist() in ([1.0], [])


def test_control_a_universe_event_at_the_end_of_the_representable_range_is_refused_or_stored():
    u = up.PitUniverse("c")
    u.record("A", "add", "2262-01-01")
    assert u.securities() == ["A"]


# ------------------------------------------------------------------------------------------------------------------ pins
@pytest.mark.parametrize("tol", [float("inf"), True])
@pytest.mark.xfail(strict=True, reason="LIMIT-OFF: truncation_invariance(tol=inf or tol=True(=1.0)) passes a builder that reads the next row (look-ahead check silently disabled); nan/negative fail closed, inf/flag do not")
def test_pin_truncation_invariance_with_an_infinite_or_flag_tolerance_still_flags_look_ahead(tol):
    assert refused_or(lambda: ri.truncation_invariance(LEAKY, DATA, CUTS, tol=tol), lambda r: r["passed"] is False)


@pytest.mark.parametrize("tol", [float("inf"), True])
@pytest.mark.xfail(strict=True, reason="LIMIT-OFF: alignment(tol=inf or tol=True) passes a claimed frame that uses a value available only after the decision (the look-ahead check is silently disabled)")
def test_pin_alignment_with_an_infinite_or_flag_tolerance_still_flags_a_value_used_before_it_was_available(tol):
    ser = {"A": pd.DataFrame({"available_at": pd.to_datetime(["2024-01-01", "2024-01-03"], utc=True), "value": [1.0, 2.0]})}
    dts = ["2024-01-02", "2024-01-04"]
    claimed = pd.DataFrame({"A": [2.0, 2.0]}, index=pd.to_datetime(dts))
    assert refused_or(lambda: ri.alignment(ser, dts, claimed, tol=tol), lambda r: r["passed"] is False)


@pytest.mark.parametrize("kw", [{"max_share": float("nan"), "max_gap": float("nan")}, {"max_share": float("inf"), "max_gap": float("inf")}])
@pytest.mark.xfail(strict=True, reason="LIMIT-OFF: missing_data(max_share, max_gap) of NaN / inf reports passed=True for a column that is 100% missing (share > nan is False for every share: the check is silently off)")
def test_pin_missing_data_with_a_nan_or_infinite_limit_still_flags_an_all_missing_column(kw):
    df = pd.DataFrame({"a": [np.nan] * 10, "b": [1.0] * 10})
    assert refused_or(lambda: ri.missing_data(df, **kw), lambda r: r["passed"] is False)


@pytest.mark.parametrize("which", ["BitemporalStore.append.known", "PitUniverse.record.effective", "PitUniverse.declare_coverage.effective", "FeatureStore.put.known"])
@pytest.mark.xfail(strict=True, reason="RAW-ERROR: an instant within 1 ms of Timestamp.max (2262-04-11T23:47:16.854775807Z) raises a raw pandas OutOfBoundsDatetime from _iso(ceil=True) instead of DataLayerError / UniverseHistoryError")
def test_pin_an_instant_at_the_end_of_the_representable_range_gives_the_domain_error_not_a_raw_pandas_error(which):
    far = "2262-04-11T23:47:16.854775807Z"
    calls = {
        "BitemporalStore.append.known": lambda: dl.BitemporalStore().append("x", "A", "1900-01-01", far, 1.0),
        "PitUniverse.record.effective": lambda: up.PitUniverse("t").record("A", "add", far),
        "PitUniverse.declare_coverage.effective": lambda: up.PitUniverse("t").declare_coverage(far, "complete"),
        "FeatureStore.put.known": lambda: dl.FeatureStore().put("m", "v", "A", "1900-01-01", far, 1.0),
    }
    try:
        calls[which]()
    except (dl.DataLayerError, up.UniverseHistoryError):
        return
    except BaseException as exc:                                                              # noqa: BLE001
        pytest.fail(f"raw {type(exc).__module__}.{type(exc).__name__}: {exc}")


# ====================================================================================================================== negative counts at callables no earlier round decorated (blind harness, priority packages)
# Same class as the round-13 defects (a negative lag / horizon / embargo is clamped to zero or read as a lead). Each repro is a legitimate call with ONE parameter set to a negative value.
rng = np.random.default_rng(1)
MA = np.convolve(rng.normal(size=204), np.ones(5) / 5, "valid")[:200]
LA, LB = rng.normal(size=200), rng.normal(size=200)


def _refuses(call):
    try:
        call()
    except (ValueError, TypeError):
        return True
    return False


def test_control_the_non_negative_values_of_these_callables_are_accepted():
    from src.alphalab import signal_eval as se
    from src.fundamentals import evaluate as fe, walkforward as wf
    from src.validation import dm_tests as dm, forecast_tests as ft
    assert ft.diebold_mariano(LA, MA, lag=0)["n_obs"] == 200 and ft.diebold_mariano(LA, MA, lag=3)["n_obs"] == 200
    assert dm.hac_variance(MA, 0) < dm.hac_variance(MA, 4)                                       # the correction matters for an MA(5) series: this is why a clamp is a defect
    assert se.hac_mean(MA, 0)["se"] < se.hac_mean(MA, 4)["se"] and fe.overlap_lags(63, 21) == 2
    f = wf.folds(200, 60, 20, 5)
    assert all(ts >= te_train for (_, te_train, ts, _) in f)


@pytest.mark.xfail(strict=True, reason="LOOK-AHEAD: fundamentals.walkforward.folds(embargo=-5) returns test folds that START BEFORE the training window ends (0,60,55,75): the test fold overlaps the training rows")
def test_pin_walk_forward_folds_with_a_negative_embargo_refuse_or_never_overlap_train_and_test():
    from src.fundamentals import walkforward as wf
    try:
        f = wf.folds(200, 60, 20, -5)
    except (ValueError, TypeError):
        return
    assert all(ts >= train_end for (_, train_end, ts, _) in f), f[:2]


@pytest.mark.parametrize("which", ["diebold_mariano", "clark_west", "better_than"])
@pytest.mark.xfail(strict=True, reason="CLAMP-TO-ZERO: a negative HAC lag is read as 0 (no overlap correction): the p-value equals the lag=0 value, with no error (same defect class as round-13 newey_west, a different callable)")
def test_pin_forecast_comparison_tests_refuse_a_negative_lag(which):
    from src.forecast import scoring as sc
    from src.validation import forecast_tests as ft
    calls = {"diebold_mariano": lambda: ft.diebold_mariano(LA, MA, lag=-3), "clark_west": lambda: ft.clark_west(LA, LB, MA, lag=-3), "better_than": lambda: sc.better_than(LA, LB, lag=-3)}
    assert _refuses(calls[which])


@pytest.mark.parametrize("which", ["hac_mean", "overlap_lags", "ic_stats"])
@pytest.mark.xfail(strict=True, reason="CLAMP-TO-ZERO: a negative lag / horizon is silently clamped to 0, switching the overlap correction off (hac_variance(-3) == hac_variance(0), overlap_lags(-21, 21) == 0, ic_stats(horizon=-63) uses the same HAC lags as +63)")
def test_pin_hac_helpers_refuse_a_negative_lag_or_horizon(which):
    from src.alphalab import signal_eval as se
    from src.fundamentals import evaluate as fe
    from src.validation import dm_tests as dm
    ic = pd.Series(np.random.default_rng(2).normal(0.03, 0.08, 120))
    calls = {"hac_variance": lambda: dm.hac_variance(MA, -3), "long_run_covariance": lambda: dm.long_run_covariance(MA, -3), "hac_mean": lambda: se.hac_mean(MA, -3),
             "overlap_lags": lambda: fe.overlap_lags(-21, 21), "ic_stats": lambda: fe.ic_stats(ic, -63, 21, 12)}
    assert _refuses(calls[which])


def test_control_hac_variance_long_run_covariance_and_hln_factor_now_refuse_a_negative_count():
    """Found by this round's blind harness at e5a8e3e (clamped to 0 / finite factor); refused at the merged tip 3fb210f (commit 857b33b 'input guards found by the probe'), so the pins were removed."""
    from src.validation import dm_tests as dm
    assert _refuses(lambda: dm.hac_variance(MA, -3)) and _refuses(lambda: dm.long_run_covariance(MA, -3)) and _refuses(lambda: dm.hln_factor(50, -3))


@pytest.mark.parametrize("which", ["edge_scale", "scale_expected_return"])
@pytest.mark.xfail(strict=True, reason="NEGATIVE-HORIZON: ml.alloc_horizon with horizon=-10 returns a finite scale (edge_scale(5, -10) == 1.0, the same as a horizon of +5 or beyond) instead of refusing")
def test_pin_allocation_horizon_scaling_refuses_a_negative_horizon(which):
    from src.ml import alloc_horizon as ah
    calls = {"edge_scale": lambda: ah.edge_scale(5, -10), "scale_expected_return": lambda: ah.scale_expected_return(np.array([0.01, 0.02]), 5, -10)}
    assert _refuses(calls[which])


@pytest.mark.xfail(strict=True, reason="CLAMP-TO-ZERO: portfolio.inverse_vol.inverse_vol_book(lookback=-20) gives the same book as lookback=0 (no refusal)")
def test_pin_inverse_vol_book_refuses_a_negative_lookback():
    from src.portfolio import inverse_vol as iv
    idx = pd.bdate_range("2023-01-02", periods=120)
    R = pd.DataFrame(np.random.default_rng(3).normal(0, 0.01, (120, 4)), index=idx, columns=list("ABCD"))
    assert _refuses(lambda: iv.inverse_vol_book(R, pd.DataFrame(True, index=idx, columns=R.columns), lookback=-20))


@pytest.mark.xfail(strict=True, reason="RAW-ERROR: portfolio.regime_aware.full_sample_gate(horizon=-1) fails with a raw IndexError (index 120 is out of bounds) from inside the shift instead of a ValueError naming the horizon")
def test_pin_full_sample_gate_with_a_negative_horizon_gives_a_value_error_not_an_index_error():
    from src.portfolio import regime_aware as ra
    idx = pd.bdate_range("2023-01-02", periods=120)
    R = pd.Series(np.random.default_rng(3).normal(0, 0.01, 120), index=idx)
    P = pd.DataFrame({"s1": 0.5, "s2": 0.5}, index=idx)
    try:
        ra.full_sample_gate(R, P, 60, -1)
    except (ValueError, TypeError):
        return
    except BaseException as exc:                                                              # noqa: BLE001
        pytest.fail(f"raw {type(exc).__name__}: {exc}")
