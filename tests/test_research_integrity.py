"""Research-integrity checks against planted defects (each MUST be caught) and clean controls (each MUST pass), including the platform's own point-in-time code as the positive control and the textbook mistakes
as the negative controls. A check certifies only its stated scope."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from src.ml import pit
from src.research import integrity as it
from src.research.datalayer import align_asof, apply_delisting


def walk(n=300, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=n)
    return pd.DataFrame({"close": 100 * np.cumprod(1 + 0.01 * rng.standard_normal(n))}, index=idx)


# ------------------------------------------------------------------------------------------------------------------------------ look-ahead (truncation invariance)
def planted_builders():
    r = lambda d: d["close"].pct_change()
    return {
        "forward return": lambda d: pd.DataFrame({"x": r(d).shift(-1)}),
        "forward return 5": lambda d: pd.DataFrame({"x": d["close"].shift(-5) / d["close"] - 1}),
        "centred window": lambda d: pd.DataFrame({"x": r(d).rolling(11, center=True).mean()}),
        "full-sample z-score": lambda d: pd.DataFrame({"x": (r(d) - r(d).mean()) / r(d).std()}),
        "full-sample rank": lambda d: pd.DataFrame({"x": d["close"].rank(pct=True)}),
        "future volatility": lambda d: pd.DataFrame({"x": r(d)[::-1].rolling(10).std()[::-1]}),
        "scaling by the final price": lambda d: pd.DataFrame({"x": d["close"] / d["close"].iloc[-1]}),
    }


def clean_builders():
    r = lambda d: d["close"].pct_change()
    return {
        "lagged return": lambda d: pd.DataFrame({"x": r(d).shift(1)}),
        "trailing mean": lambda d: pd.DataFrame({"x": r(d).rolling(20).mean()}),
        "trailing ewm vol": lambda d: pd.DataFrame({"x": r(d).ewm(span=20).std()}),
        "expanding rank": lambda d: pd.DataFrame({"x": d["close"].expanding(10).apply(lambda s: (s <= s.iloc[-1]).mean(), raw=False)}),
        "running max drawdown": lambda d: pd.DataFrame({"x": d["close"] / d["close"].cummax() - 1}),
    }


@pytest.mark.parametrize("name", list(planted_builders()))
def test_every_planted_lookahead_is_caught(name):
    d = walk()
    res = it.truncation_invariance(planted_builders()[name], d, [d.index[120], d.index[200], d.index[250]])
    assert not res["passed"] and res["n_findings"] >= 1 and "later data" in res["findings"][0]["problem"], name


@pytest.mark.parametrize("name", list(clean_builders()))
def test_every_clean_builder_passes(name):
    d = walk()
    res = it.truncation_invariance(clean_builders()[name], d, [d.index[120], d.index[200], d.index[250]])
    assert res["passed"], (name, res["findings"][:1])


def test_the_truncation_check_reports_where_the_dependence_starts():
    d = walk()
    res = it.truncation_invariance(planted_builders()["forward return 5"], d, [d.index[150]])
    f = res["findings"][0]
    assert f["cut"] == str(d.index[150].date()) and pd.Timestamp(f["first_difference_date"]) >= d.index[145] and f["feature"] == "x"            # the last 5 rows before the cut already differ


def test_the_leak_that_changes_a_value_by_one_part_in_a_billion_is_still_found():
    d = walk()
    leaky = lambda d: pd.DataFrame({"x": d["close"].pct_change() + 1e-9 * d["close"].shift(-1).fillna(0)})
    assert not it.truncation_invariance(leaky, d, [d.index[100]], tol=1e-12)["passed"]
    assert it.truncation_invariance(leaky, d, [d.index[100]], tol=1e-6)["passed"]                                       # the tolerance is explicit, not hidden


# ------------------------------------------------------------------------------------------------------------------------------ vintages (platform code as the positive control)
def vintage_records():
    return pd.DataFrame({"reference_date": pd.to_datetime(["2020-03-31", "2020-03-31", "2020-03-31", "2020-06-30", "2020-06-30"]), "value": [2.0, 2.6, 2.9, 3.0, 3.4],
                         "available_at": pd.to_datetime(["2020-04-30", "2020-06-25", "2020-10-01", "2020-07-30", "2020-12-01"]), "vintage": [0, 1, 2, 0, 1]})


def test_the_platform_s_known_value_is_a_clean_control_and_a_join_on_the_final_vintage_is_the_planted_defect():
    rec = vintage_records()
    decisions = pd.to_datetime(["2020-05-15", "2020-07-01", "2020-08-15", "2020-11-01", "2021-01-15"])
    used_ok = pd.DataFrame({"reference_date": rec["reference_date"].iloc[[0, 0, 3, 0, 3]].to_numpy(), "decision_date": decisions,
                            "value": [pit.known_value(rec, rd, dd) for rd, dd in zip(rec["reference_date"].iloc[[0, 0, 3, 0, 3]], decisions)]})
    assert it.vintage_use(used_ok, rec)["passed"]
    final = rec.sort_values("vintage").groupby("reference_date").tail(1).set_index("reference_date")["value"]
    used_bad = used_ok.assign(value=[final[rd] for rd in used_ok["reference_date"]])
    res = it.vintage_use(used_bad, rec)
    assert not res["passed"] and res["n_findings"] == 3                                                              # the last decision (after every release) legitimately sees the final values
    assert {f["decision_date"] for f in res["findings"]} == {"2020-05-15", "2020-07-01", "2020-08-15"}


def test_a_value_used_before_anything_was_released_is_reported():
    rec = vintage_records()
    res = it.vintage_use(pd.DataFrame({"reference_date": ["2020-03-31"], "decision_date": ["2020-04-01"], "value": [2.0]}), rec)
    assert not res["passed"] and "no value was public" in res["findings"][0]["problem"]


def test_the_platform_s_vintage_asof_join_never_exceeds_what_was_public(tmp_path):
    rec = vintage_records()
    dates = pd.bdate_range("2020-04-01", "2021-01-29")
    got = pit.vintage_asof(rec, "us_equity", dates)
    for d in dates[::7]:
        v = got.loc[d]
        public = rec[rec["available_at"] + pd.Timedelta(days=1) <= d + pd.Timedelta(hours=21)]                     # a date with no time of day is public from the END of that UTC day; the US close is 21:00 UTC
        if public.empty:
            assert np.isnan(v)
            continue
        latest = public[public["reference_date"] == public["reference_date"].max()].sort_values("vintage").iloc[-1]["value"]
        assert v == latest, d


# ------------------------------------------------------------------------------------------------------------------------------ alignment: the same-date join is the planted mistake
def test_joining_markets_on_the_calendar_date_is_caught_and_availability_alignment_passes():
    days = pd.bdate_range("2020-03-02", periods=8)
    jp = pd.DataFrame({"available_at": [d + pd.Timedelta(hours=6) for d in days], "value": np.arange(8.0)})                # Tokyo close 06:00 UTC
    us = pd.DataFrame({"available_at": [d + pd.Timedelta(hours=21) for d in days], "value": 100.0 + np.arange(8.0)})        # New York close 21:00 UTC
    decisions = [d + pd.Timedelta(hours=12) for d in days]                                                              # decide at 12:00 UTC: Tokyo has closed, New York has not
    series = {"jp": jp, "us": us}
    naive = pd.DataFrame({"jp": jp["value"].to_numpy(), "us": us["value"].to_numpy()}, index=decisions)                    # same-date join: uses today's New York close at noon
    res = it.alignment(series, decisions, naive)
    assert not res["passed"] and {f["series"] for f in res["findings"]} == {"us"}
    right = align_asof(series, decisions)[["jp", "us"]]
    assert it.alignment(series, decisions, right.set_axis(decisions))["passed"]
    assert np.isnan(right["us"].iloc[0]) and right["jp"].iloc[0] == 0.0                                                  # the first decision has no New York value yet: left missing, not filled


def test_an_older_value_than_necessary_is_also_a_defect():
    s = {"x": pd.DataFrame({"available_at": ["2020-01-01 10:00", "2020-01-02 10:00"], "value": [1.0, 2.0]})}
    d = ["2020-01-02 12:00"]
    assert not it.alignment(s, d, pd.DataFrame({"x": [1.0]}, index=d))["passed"] and it.alignment(s, d, pd.DataFrame({"x": [2.0]}, index=d))["passed"]


# ------------------------------------------------------------------------------------------------------------------------------ corporate actions, delisting, stale, closed, missing
@pytest.mark.parametrize("ratio", [2.0, 3.0, 4.0, 5.0, 10.0])
def test_a_recorded_split_is_found_in_the_unadjusted_series_and_unrecorded_ones_are_flagged(ratio):
    d = walk(80)
    px = d["close"].copy()
    k = 40
    px.iloc[k:] = px.iloc[k:] / ratio
    rec = pd.DataFrame({"date": [px.index[k]], "ratio": [ratio]})
    assert it.corporate_actions(px, rec)["passed"] and not it.corporate_actions(px, None)["passed"]
    wrong_date = pd.DataFrame({"date": [px.index[k + 10]], "ratio": [ratio]})
    assert not it.corporate_actions(px, wrong_date)["passed"]                                                               # a split recorded on the wrong day


def test_dividends_are_not_detected_and_the_check_says_so():
    d = walk(80)
    px = d["close"].copy()
    px.iloc[40:] -= 0.5                                                                                                 # a 0.5 dividend: not split-sized
    res = it.corporate_actions(px, None)
    assert res["passed"] and "dividends" in res["scope"]


def test_delisting_policy_and_prices_after_delisting():
    d = walk(60)
    cut = d["close"].iloc[:40]
    assert it.delisting(cut, cut.index[-1], True)["passed"] and not it.delisting(cut, cut.index[-1], False)["passed"]
    r = cut.pct_change().dropna()
    out = apply_delisting(r, cut.index[-1], "performance_loss")                                                              # the datalayer's own treatment is the recorded policy
    assert out["terminal_return"] == pytest.approx(-0.30)
    assert not it.delisting(d["close"], cut.index[-1], True)["passed"]                                                       # 20 prices after the delisting date


@pytest.mark.parametrize("run,expect", [(4, True), (5, False), (9, False)])
def test_stale_run_threshold_is_exact(run, expect):
    d = walk(80)["close"].copy()
    d.iloc[30:30 + run] = d.iloc[30]
    assert it.stale_prices(d, 5)["passed"] is expect


def test_closed_market_with_24x7_and_joint_calendars():
    sat = pd.DatetimeIndex(["2020-06-05", "2020-06-06", "2020-06-07", "2020-06-08"])
    assert it.closed_market(sat, "24x7")["passed"]                                                                       # crypto trades every day
    assert not it.closed_market(sat, "US")["passed"]
    both = pd.bdate_range("2020-11-23", "2020-11-30")
    assert not it.closed_market(both, "US+TARGET")["passed"]                                                            # 26 Nov is a US holiday
    assert it.closed_market(both.difference(pd.DatetimeIndex(["2020-11-26"])), "US+TARGET")["passed"]


def test_missing_data_thresholds_and_gap_length():
    x = np.ones(100)
    x[10:16] = np.nan
    r = it.missing_data(pd.DataFrame({"a": x}), max_share=0.1, max_gap=5)
    assert not r["passed"] and r["findings"][0]["longest_gap"] == 6 and r["findings"][0]["missing_share"] == pytest.approx(0.06)
    assert it.missing_data(pd.DataFrame({"a": x}), max_share=0.1, max_gap=6)["passed"]


# ------------------------------------------------------------------------------------------------------------------------------ overlapping labels: every (lag, horizon, embargo) at the boundary
@pytest.mark.parametrize("lag,horizon,embargo", list(itertools.product([0, 1, 2], [1, 5, 10], [0, 3])))
def test_label_overlap_boundary_is_exact(lag, horizon, embargo):
    first_test = 200
    last_ok = first_test - embargo - lag - horizon                                                                      # the last training row whose label has ended by the first test decision less the embargo
    assert it.overlapping_labels(300, lag, horizon, range(0, last_ok + 1), range(first_test, 260), embargo)["passed"]
    res = it.overlapping_labels(300, lag, horizon, range(0, last_ok + 2), range(first_test, 260), embargo)
    assert not res["passed"] and res["findings"][0]["n_rows"] == 1 and res["findings"][0]["first_position"] == last_ok + 1


def test_label_overlap_refuses_empty_ranges():
    with pytest.raises(ValueError):
        it.overlapping_labels(10, 1, 1, [], [5])


def test_the_ml_trainer_s_own_folds_pass_the_overlap_check():
    """The real walk-forward training (src/ml/training.py) records each fold's fit cutoff and its last label day; the check recomputed from the dataset agrees that no fold trained on a label that ended after its first decision."""
    from src.ml import config as mc, datasets as ds
    from src.ml import intervals as iv
    from tests.ml_helpers import make_bundle

    b = make_bundle(5, 700)
    cfg = mc.experiment_config({"dataset": {"feature_groups": ["price", "momentum"], "target": "fwd_ret_5", "horizon": 5}}, defaults=mc.DEFAULTS)
    d = ds.build_dataset(b, cfg["dataset"], "ov", [], {"source": "simulated"})
    pos = np.arange(len(d.dates))
    for first in (350, 450, 550):
        train = pos[: first - d.lag - d.horizon + 1]                                                                    # what interval arithmetic says may train
        assert it.overlapping_labels(len(d.dates), d.lag, d.horizon, train, range(first, first + 20))["passed"]
        assert iv.eligible_for_fit(train, d.lag, d.horizon, first).all()
        bad = pos[: first - d.lag - d.horizon + 2]
        assert not it.overlapping_labels(len(d.dates), d.lag, d.horizon, bad, range(first, first + 20))["passed"]


def test_every_result_carries_its_scope_and_json_safe_fields():
    import json

    for r in it.controls():
        assert r["check"] and isinstance(r["caught_as_designed"], bool)
    res = it.missing_data(pd.DataFrame({"a": [1.0, np.nan]}))
    assert res["scope"] and json.dumps(res, allow_nan=False)
