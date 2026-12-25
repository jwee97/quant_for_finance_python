"""Section 5, round 6: independent, from-scratch checks of the row behaviour that is NOT about time parsing (the time-parse side is in test_verify_section5_round6_time.py).

Every expected value below is derived by hand in the comment next to it (not read back from the code under test). Written by the round-6 verifier, who did not write the round-5 fix.

* S05.1.07 historical universe membership: effective-dated events, knowledge-dated, retroactive corrections, completeness declarations, permutation invariance, strict refusal, no history from today's list.
* S05.1.10 currency and unit normalisation: point-in-time rates, revisions, cross rates through the base, stale boundary, no double conversion, reconciliation, unit scales, contract multipliers.
* Student-t copula margin fit (unit variance): Monte Carlo over 24 seeds with the Monte Carlo error reported, against the old unit-scale fit.
* Numeric limits (split <= 1e6, dividend per share <= 1e6, cash <= 1e15): behaviour at the bound and just above it."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest

from src.research import units as un
from src.research import universe_pit as up
from src.universelab import membership as mb
from src.utils import numeric as nm


# ============================================================================================================================ S05.1.07
def _u(name="u"):
    return up.PitUniverse(name)


def test_effective_dating_add_remove_readd_delist():
    # A: add 2020-01-01, remove 2021-01-01, re-add 2022-01-01, delist 2023-01-01.  B: never recorded.
    u = _u()
    u.record("A", "add", "2020-01-01")
    u.record("A", "remove", "2021-01-01")
    u.record("A", "add", "2022-01-01")
    u.record("A", "delist", "2023-01-01")
    u.declare_coverage("2019-01-01", "complete")
    days = ["2019-12-31", "2020-01-01", "2020-12-31", "2021-01-01", "2021-12-31", "2022-01-01", "2022-12-31", "2023-01-01", "2024-01-01"]
    el, rep = u.eligible(days, ["A", "B"])
    # hand table: member on d iff the latest event with effective <= d is 'add'
    expect_a = [False, True, True, False, False, True, True, False, False]
    assert el["A"].tolist() == expect_a
    assert not el["B"].any() and rep["unrecorded"] == ["B"]
    assert u.delisted_on("A") == pd.Timestamp("2023-01-01")


def test_retroactive_knowledge_final_versus_decision_reading():
    # A joined on 2020-01-01 but this was only recorded on 2020-06-01 (known later than effective).
    u = _u()
    u.record("A", "add", "2020-01-01", known="2020-06-01")
    u.declare_coverage("2019-01-01", "complete", known="2019-01-01")
    d = ["2020-03-01", "2020-07-01"]
    final, _ = u.eligible(d, ["A"], as_known="final")
    decision, _ = u.eligible(d, ["A"], as_known="decision")
    assert final["A"].tolist() == [True, True]                     # the complete history says A was a member in March
    assert decision["A"].tolist() == [False, True]                 # the researcher of March could not have known it
    # an explicit known_at before the recording hides the event in BOTH readings
    capped, _ = u.eligible(d, ["A"], known_at="2020-05-01", as_known="final")
    assert capped["A"].tolist() == [False, False]


def test_a_correction_never_erases_what_was_believed_before_it():
    # first belief (known 2020-01-01): A added effective 2020-01-01.  Correction (known 2020-09-01): A removed, same effective date.
    u = _u()
    u.record("A", "add", "2020-01-01", known="2020-01-01")
    u.record("A", "remove", "2020-01-01", known="2020-09-01")
    d = ["2020-06-01", "2020-10-01"]
    dec, _ = u.eligible(d, ["A"], as_known="decision")
    fin, _ = u.eligible(d, ["A"], as_known="final")
    assert dec["A"].tolist() == [True, False]                      # June decision uses the then-current belief; October uses the correction
    assert fin["A"].tolist() == [False, False]                     # the corrected history
    assert len(u.history("A")) >= 1


def test_coverage_is_bitemporal_and_strict_refuses_what_is_not_covered():
    u = _u()
    u.record("A", "add", "2015-01-01")
    u.declare_coverage("2016-01-01", "complete", known="2020-07-01")           # completeness asserted in July 2020 for 2016 onward
    dates = ["2015-06-01", "2016-06-01", "2020-06-01"]
    assert u.coverage_on(dates).tolist() == ["unavailable", "complete", "complete"]
    dec = u.coverage_on(dates, as_known="decision").tolist()
    assert dec == ["unavailable", "unavailable", "unavailable"]    # nothing declared had been KNOWN by June 2020 (declaration known 2020-07-01)
    assert u.coverage_on(["2020-08-01"], as_known="decision").tolist() == ["complete"]
    with pytest.raises(up.UniverseHistoryError):
        u.eligible(dates, ["A"], strict=True)
    _, rep = u.eligible(["2016-06-01", "2020-08-01"], ["A"], strict=True)
    assert rep["complete_for_all_dates"] and rep["hindsight_risk"] is False
    _, rep2 = u.eligible(dates, ["A"], strict=False)
    assert rep2["hindsight_risk"] is True and rep2["first_uncovered_date"] == "2015-06-01"


def test_todays_list_is_never_turned_into_history():
    u = _u()
    u.record_snapshot(["A", "B"], "2030-01-01")                                 # a dated constituent file for 2030
    el, rep = u.eligible(["2015-01-01", "2029-12-31", "2030-01-01"], ["A", "B"])
    assert el.values.tolist() == [[False, False], [False, False], [True, True]]   # nothing before the snapshot is invented
    assert rep["coverage"] == {"unavailable": 3} and rep["hindsight_risk"] is True
    with pytest.raises(up.UniverseHistoryError):
        u.eligible(["2015-01-01"], ["A"], strict=True)


def test_snapshot_removes_absent_members_and_is_order_free():
    u = _u()
    u.record_snapshot(["A", "B", "C"], "2020-01-01")
    out = u.record_snapshot(["A", "C", "D"], "2021-01-01")
    assert out == {"added": ["D"], "removed": ["B"]}
    el, _ = u.eligible(["2020-06-01", "2021-06-01"], ["A", "B", "C", "D"])
    assert el.values.tolist() == [[True, True, True, False], [True, False, True, True]]


def test_eligibility_is_invariant_to_the_order_in_which_events_were_recorded():
    events = [("A", "add", "2020-01-01", "2020-01-01"), ("A", "remove", "2021-01-01", "2021-01-01"), ("B", "add", "2020-06-01", "2020-06-01"), ("A", "add", "2022-01-01", "2022-03-01"),
              ("B", "delist", "2021-06-01", "2021-06-01")]
    dates = ["2020-02-01", "2020-07-01", "2021-02-01", "2021-07-01", "2022-02-01", "2022-04-01"]
    ref = None
    for perm in itertools.islice(itertools.permutations(events), 24):
        u = _u()
        for s, k, e, kn in perm:
            u.record(s, k, e, known=kn)
        u.declare_coverage("2019-01-01", "complete")
        got = (u.eligible(dates, ["A", "B"], as_known="final")[0].values.tolist(), u.eligible(dates, ["A", "B"], as_known="decision")[0].values.tolist())
        ref = ref or got
        assert got == ref


def test_known_before_effective_is_refused_and_unknown_kind_too():
    u = _u()
    with pytest.raises(up.UniverseHistoryError):
        u.record("A", "add", "2020-06-01", known="2020-01-01")
    with pytest.raises(up.UniverseHistoryError):
        u.record("A", "promote", "2020-06-01")
    with pytest.raises(up.UniverseHistoryError):
        u.record("", "add", "2020-06-01")
    with pytest.raises(up.UniverseHistoryError):
        u.eligible([], ["A"])


def test_the_bridge_to_membership_and_the_study_layer_agree_with_eligible():
    u = _u()
    u.record("A", "add", "2020-01-01")
    u.record("A", "delist", "2021-01-01")
    u.record("B", "add", "2020-01-01")
    u.declare_coverage("2019-01-01", "complete")
    dates = pd.to_datetime(["2020-06-01", "2021-06-01"])
    direct, _ = u.eligible(dates, ["A", "B"])
    via, info = mb.eligibility(dates, ["A", "B"], u)
    assert via.values.tolist() == direct.values.tolist() == [[True, True], [False, True]]
    assert info["basis"] == "point_in_time_bitemporal" and info["hindsight"] is False
    old = u.to_membership().eligible_tickers(dates, ["A", "B"])
    assert old.values.tolist() == direct.values.tolist()
    with pytest.raises(mb.MembershipError):                                    # strict through the study layer needs declared completeness for every date
        mb.eligibility(pd.to_datetime(["2010-01-01"]), ["A"], u, strict=True)


def test_valid_time_table_from_csv_listing_dates_are_exact_and_survivorship_is_stated():
    m = mb.from_csv("ticker,start,end,status\nAAA,2020-01-01,2021-01-01,delisted\nBBB,2020-01-01,,\n", "partial")
    el = m.eligible_tickers(pd.to_datetime(["2019-12-31", "2020-01-01", "2020-12-31", "2021-01-01"]), ["AAA", "BBB"])
    assert el.values.tolist() == [[False, False], [True, True], [True, True], [False, True]]      # end is exclusive (Membership: d < end)
    assert m.survivorship()["limitation"] and m.survivorship()["ended"] == 1


# ============================================================================================================================ S05.1.10
POL = un.StalePolicy("carry_forward", pd.Timedelta(hours=24), pd.Timedelta(days=5))
STRICT = un.StalePolicy("refuse", pd.Timedelta(hours=24), pd.Timedelta(days=5))


def _book():
    b = un.FxRateBook("USD")
    b.add("EUR", "2030-01-02 00:00", 1.10, available_at="2030-01-02 06:00")
    b.add("GBP", "2030-01-02 00:00", 1.25, available_at="2030-01-02 06:00")
    return b


def test_a_rate_is_not_usable_before_it_is_public():
    b = _book()
    with pytest.raises(un.FxUnavailable):
        b.convert(un.Money(100.0, "EUR"), "USD", "2030-01-02 05:59", POL)
    c = b.convert(un.Money(100.0, "EUR"), "USD", "2030-01-02 06:00", POL)
    assert c.amount_out == pytest.approx(110.0, rel=1e-12) and c.rate == pytest.approx(1.10)
    assert c.available_at == pd.Timestamp("2030-01-02 06:00") and c.observed_at == pd.Timestamp("2030-01-02 00:00")


def test_a_later_revision_is_used_only_from_its_own_availability_time():
    b = _book()
    b.add("EUR", "2030-01-02 00:00", 1.12, available_at="2030-01-03 09:00")            # a restated rate for the same valid time
    assert b.convert(un.Money(100.0, "EUR"), "USD", "2030-01-03 08:59", POL).amount_out == pytest.approx(110.0)
    assert b.convert(un.Money(100.0, "EUR"), "USD", "2030-01-03 09:00", POL).amount_out == pytest.approx(112.0)


def test_the_latest_described_rate_wins_over_an_older_one_published_later():
    b = _book()
    b.add("EUR", "2030-01-01 00:00", 1.50, available_at="2030-01-05 00:00")             # an OLD observation that arrived late must not displace the newer description
    c = b.convert(un.Money(100.0, "EUR"), "USD", "2030-01-05 12:00", POL)
    assert c.amount_out == pytest.approx(110.0)


def test_cross_rate_goes_through_the_base_and_round_trips():
    b = _book()
    c = b.convert(un.Money(100.0, "EUR"), "GBP", "2030-01-02 12:00", POL)
    assert c.rate == pytest.approx(1.10 / 1.25, rel=1e-14) and c.amount_out == pytest.approx(88.0, rel=1e-12)     # 100 EUR = 110 USD = 88 GBP
    assert un.roundtrip_error(b, un.Money(100.0, "EUR"), "GBP", "2030-01-02 12:00", POL) < 1e-12


def test_stale_boundary_and_policies():
    b = _book()
    at_24h = "2030-01-03 00:00"                                  # age = 24h exactly: fresh (age > fresh_within is the stale test)
    assert b.convert(un.Money(1.0, "EUR"), "USD", at_24h, STRICT).stale is False
    just_over = "2030-01-03 00:00:01"
    assert b.convert(un.Money(1.0, "EUR"), "USD", just_over, POL).stale is True
    with pytest.raises(un.FxUnavailable):
        b.convert(un.Money(1.0, "EUR"), "USD", just_over, STRICT)
    with pytest.raises(un.FxUnavailable):                        # beyond max_age (5 days): an error in both modes
        b.convert(un.Money(1.0, "EUR"), "USD", "2030-01-07 00:00:01", POL)
    assert b.convert(un.Money(1.0, "EUR"), "USD", "2030-01-07 00:00", POL).stale is True


def test_no_double_conversion_and_the_base_is_never_looked_up():
    b = _book()
    c = b.convert(un.Money(250.0, "USD"), "USD", "2030-01-02 12:00", POL)
    assert c.noop and c.rate == 1.0 and c.amount_out == 250.0
    with pytest.raises(un.UnitError):
        b.convert(250.0, "USD", "2030-01-02 12:00", POL)                             # a bare number has no currency
    with pytest.raises(un.UnitError):
        b.add("USD", "2030-01-02", 1.0)


def test_policy_is_mandatory_and_bad_rates_are_refused():
    b = _book()
    with pytest.raises(un.UnitError):
        b.convert(un.Money(1.0, "EUR"), "USD", "2030-01-02 12:00", None)
    for bad in (0.0, -1.0, float("nan"), float("inf"), True, "1.1", None):
        with pytest.raises(un.UnitError):
            b.add("CHF", "2030-01-02", bad)
    with pytest.raises(un.UnitError):
        b.add("CHF", "2030-01-02 06:00", 1.0, available_at="2030-01-02 05:00")       # available before it describes
    with pytest.raises(un.UnitError):
        un.Money(float("nan"), "USD")
    with pytest.raises(un.UnitError):
        un.Money(1.0, "usd")


def test_quote_pair_direction():
    b = un.FxRateBook("USD")
    b.quote_pair("EUR", "USD", "2030-01-02", 1.25)               # one EUR is 1.25 USD
    b.quote_pair("USD", "JPY", "2030-01-02", 150.0)              # one USD is 150 JPY  -> 1 JPY = 1/150 USD
    assert b.convert(un.Money(1.0, "JPY"), "USD", "2030-01-02", POL).rate == pytest.approx(1.0 / 150.0)
    assert b.convert(un.Money(1.0, "EUR"), "JPY", "2030-01-02", POL).rate == pytest.approx(1.25 * 150.0)
    with pytest.raises(un.UnitError):
        b.quote_pair("EUR", "GBP", "2030-01-02", 0.8)


def test_valuation_reconciles_and_matches_hand_arithmetic():
    b = _book()
    pos = [un.Position("ES", 2, 5000.0, "USD", 50.0),            # 2 * 5000 * 50 = 500,000 USD
           un.Position("SAP", 100, 120.0, "EUR"),                # 12,000 EUR = 13,200 USD
           un.Position("BP", 10, 5.0, "GBP", 1000.0)]            # 10 * 5 * 1000 = 50,000 GBP = 62,500 USD
    out = un.value_portfolio(pos, b, "2030-01-02 12:00", POL, cash=[un.Money(1000.0, "EUR")])   # 1000 EUR = 1,100 USD
    assert out["total"] == pytest.approx(500000.0 + 13200.0 + 62500.0 + 1100.0, rel=1e-12)
    assert out["reconciliation"]["ok"] and out["reconciliation"]["relative_difference"] < 1e-12
    assert [p["noop"] for p in out["parts"]] == [True, False, False, False]
    assert out["by_currency_local"] == {"USD": 500000.0, "EUR": 13000.0, "GBP": 50000.0}
    with pytest.raises(un.UnitError):
        un.Position("X", 1, -5.0, "USD")
    assert un.Position("CL", 1, -37.63, "USD", 1000.0, allow_negative_price=True).notional().amount == pytest.approx(-37630.0)
    with pytest.raises(un.UnitError):
        un.value_portfolio([], b, "2030-01-02", POL)


def test_valuation_with_a_stale_leg_is_flagged_and_a_missing_currency_refuses():
    b = _book()
    out = un.value_portfolio([un.Position("SAP", 1, 100.0, "EUR")], b, "2030-01-03 06:00", POL)     # 30h old: stale but allowed
    assert out["any_stale"] is True
    with pytest.raises(un.FxUnavailable):
        un.value_portfolio([un.Position("NES", 1, 100.0, "CHF")], b, "2030-01-02 12:00", POL)


def test_unit_scales_are_exact_and_invertible():
    assert un.to_decimal(50, "bps") == pytest.approx(0.005) and un.to_decimal(1.5, "percent") == pytest.approx(0.015) and un.to_decimal(0.02, "decimal") == 0.02
    assert un.convert_scale(150, "bps", "percent") == pytest.approx(1.5)
    assert un.convert_scale(un.convert_scale(37.0, "bps", "percent"), "percent", "bps") == pytest.approx(37.0, rel=1e-14)
    for bad in (float("nan"), float("inf"), True, "5", None):
        with pytest.raises(un.UnitError):
            un.to_decimal(bad, "bps")
    with pytest.raises(un.UnitError):
        un.to_decimal(1.0, "ppm")


def test_stale_policy_numbers_are_not_durations():
    # a bare number for a duration would be read by pandas as nanoseconds; the dataclass must refuse it with a clear error, not a raw TypeError or a silent 1-nanosecond window
    with pytest.raises(un.UnitError):
        un.StalePolicy("refuse", 1, 5)


def test_tz_aware_query_instants_are_converted_not_compared_naively():
    b = _book()
    # 2030-01-02 01:00 in New York is 06:00 UTC: exactly when the rate becomes public
    c = b.convert(un.Money(100.0, "EUR"), "USD", pd.Timestamp("2030-01-02 01:00", tz="America/New_York"), POL)
    assert c.amount_out == pytest.approx(110.0)
    with pytest.raises(un.FxUnavailable):
        b.convert(un.Money(100.0, "EUR"), "USD", pd.Timestamp("2030-01-02 00:59", tz="America/New_York"), POL)


# ============================================================================================================================ Student-t copula fit
SEEDS = 24


def _fit(nu, n):
    from src.distributional.predictive import fit_t_scale, fit_t_unit_variance

    new, old = [], []
    for s in range(SEEDS):
        rng = np.random.default_rng(5000 + s)
        x = rng.standard_t(nu, n) * math.sqrt((nu - 2.0) / nu)                 # unit variance by construction
        z = (x - x.mean()) / x.std(ddof=1)
        new.append(fit_t_unit_variance(z))
        old.append(fit_t_scale(z))
    return np.array(new), np.array(old)


@pytest.mark.parametrize("nu", [3.0, 4.0, 6.0])
def test_unit_variance_t_fit_recovers_the_true_degrees_of_freedom_and_the_old_fit_does_not(nu):
    new, old = _fit(nu, 2000)
    se = new.std(ddof=1) / math.sqrt(SEEDS)
    assert abs(new.mean() - nu) < 4 * se + 0.35 * nu * 0.05 + 0.15                # within 4 Monte Carlo errors plus the known small-sample upward bias of the MLE
    assert new.mean() < nu * 1.12                                               # bias under 12 % at n = 2000 (observed: nu=3 -> 3.12, 4 -> 4.08, 6 -> 6.27 over 30 seeds)
    assert old.mean() > 2.0 * nu * 0.9                                          # the superseded unit-SCALE fit reads the extra spread as thin tails (nu = 3 gave about 8.9)
    assert (new > 2.1).all() and (new < 200.0).all()


def test_the_fit_is_noisy_and_biased_upward_for_nearly_gaussian_tails_and_that_is_not_hidden():
    # nu = 30 is nearly Gaussian: the likelihood is flat, so the fit is poorly identified (MC error large) and tends to the 200 bound. This is a property of the data, not of the code: the test pins it so that
    # nobody reads a fitted nu above ~15 as information.
    new, _ = _fit(30.0, 500)
    assert new.std(ddof=1) / math.sqrt(SEEDS) > 5.0


def test_gaussian_data_hits_the_upper_bound_not_nonsense():
    from src.distributional.predictive import fit_t_unit_variance

    z = np.random.default_rng(1).standard_normal(4000)
    assert fit_t_unit_variance(z) > 50.0


def test_copula_scenarios_have_the_sample_standard_deviation_and_correlation_and_one_asset_works():
    from src.portfolio.engine.distributional import student_t_copula_scenarios

    rng = np.random.default_rng(3)
    n = 1500
    z = rng.standard_normal((n, 2))
    r = pd.DataFrame({"a": 0.02 * z[:, 0], "b": 0.01 * (0.6 * z[:, 0] + 0.8 * z[:, 1])})          # correlation 0.6
    scen, info = student_t_copula_scenarios(r, horizon=1, n=20000, seed=1)
    assert scen.shape == (20000, 2)
    assert scen.std(axis=0, ddof=1)[0] == pytest.approx(r["a"].std(ddof=1), rel=0.08)             # the margin has the SAMPLE sd (unit variance parametrisation), not nu/(nu-2) times it
    assert np.corrcoef(scen.T)[0, 1] == pytest.approx(0.6, abs=0.05)
    assert info["a"]["nu"] > 2.1
    one, _ = student_t_copula_scenarios(r[["a"]], horizon=1, n=2000, seed=2)
    assert one.shape == (2000, 1) and np.isfinite(one).all()


# ============================================================================================================================ numeric limits
def test_finite_number_rules():
    assert nm.finite_number(2, "x") == 2.0 and nm.finite_number(np.float32(1.5), "x") == 1.5
    for bad in (True, False, np.bool_(True), "2", b"2", None, float("nan"), float("inf"), -float("inf"), [1], 10 ** 400):
        with pytest.raises(ValueError):
            nm.finite_number(bad, "x")
    with pytest.raises(ValueError):
        nm.finite_number(0.0, "x", low=0.0, low_open=True)
    assert nm.finite_number(0.0, "x", low=0.0) == 0.0
    assert nm.finite_number(nm.MAX_SPLIT_RATIO, "x", high=nm.MAX_SPLIT_RATIO) == 1e6
    with pytest.raises(ValueError):
        nm.finite_number(nm.MAX_SPLIT_RATIO * (1 + 1e-12), "x", high=nm.MAX_SPLIT_RATIO)


def test_the_bounds_are_enforced_on_the_three_entry_points_at_the_bound_and_just_above_it():
    from src.ledger.ledger import Ledger
    from src.ml.realism import CorporateAction
    from src.research import datalayer as dl

    CorporateAction("A", "split", "2030-01-02", {"ratio": 1e6})
    CorporateAction("A", "dividend", "2030-01-02", {"amount": 1e6})
    CorporateAction("A", "merger_cash", "2030-01-02", {"price": 1e15})
    for kind, key, over in (("split", "ratio", 1.0000001e6), ("dividend", "amount", 1.0000001e6), ("merger_cash", "price", 1.0000001e15)):
        with pytest.raises(ValueError):
            CorporateAction("A", kind, "2030-01-02", {key: over})
    close = pd.Series([10.0, 10.0, 10.0], index=pd.bdate_range("2030-01-02", periods=3))
    ok = dl.adjust_prices(close, pd.DataFrame({"ex_date": ["2030-01-03"], "kind": ["dividend"], "value": [1e6]}))
    assert (ok["adjusted"] > 0).all()                                              # a dividend of 1e6 against a price of 10 still gives positive, finite adjusted prices (factor p/(p+d))
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(close, pd.DataFrame({"ex_date": ["2030-01-03"], "kind": ["dividend"], "value": [1.5e6]}))
    L = Ledger(registry=None)
    L.deposit("2030-01-02", "USD", 1e15)
    with pytest.raises(ValueError):
        L.deposit("2030-01-02", "USD", 1.1e15)
    with pytest.raises(ValueError):
        L.deposit("2030-01-02", "USD", -1.1e15)


def test_the_cash_bound_is_arbitrary_for_tiny_unit_currencies_and_this_is_recorded():
    # 1e15 is generous for USD/EUR (world M2 is about 1e14 USD) but is a NOMINAL bound: a base currency worth ~1e-9 USD per unit (satoshi-denominated books) could legitimately exceed it. The test only records that the
    # limit is a flat nominal cap with no currency scaling: if it ever becomes currency-aware this test should be revised, not weakened.
    from src.ledger.ledger import Ledger

    L = Ledger(registry=None)
    with pytest.raises(ValueError):
        L.deposit("2030-01-02", "SAT", 2e15)


@pytest.mark.parametrize("ratio", [0.0, -2.0])
def test_ledger_split_refuses_a_non_positive_ratio(ratio):
    from tests.test_time_parse_sweep import _ledger_with_position

    L = _ledger_with_position()
    with pytest.raises(ValueError):
        L.split("2030-02-28", "STK", ratio)


# ============================================================================================================================ S05.1.01-.06, .08, .09, .11-.14: fresh hand-derived checks of the data layer and calendars
from src.research import datalayer as dl                                                      # noqa: E402


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_bitemporal_as_of_boundaries_revisions_and_append_only():
    s = dl.BitemporalStore()
    s.append("px", "A", "2030-01-02", "2030-01-02 16:00:00", 10.0)
    s.append("px", "A", "2030-01-02", "2030-01-05 09:00:00", 10.5)                              # a restatement of the same valid time
    s.append("px", "A", "2030-01-03", "2030-01-03 16:00:00", 11.0)
    at = lambda k: s.as_of("px", "A", k)[["valid_time", "value", "revision"]].values.tolist()      # noqa: E731
    assert s.as_of("px", "A", "2030-01-02 15:59:59.999").empty
    assert [r[1] for r in at("2030-01-02 16:00:00")] == [10.0]                                   # inclusive at the known instant
    assert [r[1] for r in at("2030-01-04")] == [10.0, 11.0]
    assert [r[1] for r in at("2030-01-05 09:00:00")] == [10.5, 11.0]
    assert [r[2] for r in at("2030-01-05 09:00:00")] == [1, 0]
    assert len(s.history("px", "A", "2030-01-02")) == 2
    with pytest.raises(dl.DataLayerError):
        s.append("px", "A", "2030-01-10", "2030-01-09", 1.0)                                     # known before it happened
    with pytest.raises(dl.DataLayerError):
        s.append("px", "A", "2030-01-10", "2030-01-10", float("nan"))
    import sqlite3

    with pytest.raises(sqlite3.DatabaseError):
        s._db.execute("UPDATE obs SET value = 99")
    with pytest.raises(sqlite3.DatabaseError):
        s._db.execute("DELETE FROM obs")
    snap = s.snapshot("px", "2030-01-04")
    s.append("px", "A", "2030-01-04", "2030-02-01", 12.0)                                         # arrives later: the old snapshot is unchanged
    assert s.snapshot("px", "2030-01-04")["sha256"] == snap["sha256"]


# RETIRED round 17: the strict scalar-time gate (owner directive: refuse zone-less clock times at strict research boundaries) legitimately changed this test's premise (it feeds zone-less clock times). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_section5_round16_legacy_policy.py; skip is applied by tests/retired_round17.txt.
def test_bitemporal_sub_millisecond_knowledge_order_is_respected():
    s = dl.BitemporalStore()
    s.append("px", "A", "2030-01-02", pd.Timestamp("2030-01-02 12:00:00.000900"), 1.0)
    assert s.as_of("px", "A", pd.Timestamp("2030-01-02 12:00:00.000100")).empty


def test_adjust_prices_split_and_dividend_hand_values_and_exact_total_return():
    idx = pd.bdate_range("2030-01-02", periods=4)
    split = dl.adjust_prices(pd.Series([100.0, 100.0, 52.0, 53.0], index=idx), pd.DataFrame({"ex_date": [idx[2]], "kind": ["split"], "value": [2.0]}))
    assert split["adjusted"].tolist() == pytest.approx([50.0, 50.0, 52.0, 53.0]) and split["total_return"].iloc[2] == pytest.approx(52.0 / 50.0 - 1.0)
    div = dl.adjust_prices(pd.Series([10.0, 10.0, 9.5, 9.6], index=idx), pd.DataFrame({"ex_date": [idx[2]], "kind": ["dividend"], "value": [0.5]}))
    assert div["factor"].tolist() == pytest.approx([0.95, 0.95, 1.0, 1.0])                         # 9.5 / (9.5 + 0.5)
    assert div["total_return"].iloc[2] == pytest.approx((9.5 + 0.5) / 10.0 - 1.0)                  # price + dividend over the previous close, exactly
    both = dl.adjust_prices(pd.Series([100.0, 100.0, 50.0, 50.0], index=idx), pd.DataFrame({"ex_date": [idx[2], idx[3]], "kind": ["split", "dividend"], "value": [2.0, 1.0]}))
    assert both["factor"].tolist() == pytest.approx([0.5 * 50.0 / 51.0, 0.5 * 50.0 / 51.0, 50.0 / 51.0, 1.0])


def test_adjust_prices_known_at_hides_later_actions_and_refuses_bad_actions():
    idx = pd.bdate_range("2030-01-02", periods=4)
    close = pd.Series([100.0, 100.0, 52.0, 53.0], index=idx)
    acts = pd.DataFrame({"ex_date": [idx[2]], "kind": ["split"], "value": [2.0], "recorded_at": [pd.Timestamp("2030-01-20")]})
    assert (dl.adjust_prices(close, acts, known_at="2030-01-10")["factor"] == 1.0).all()                 # the split was recorded on 2030-01-20: not known on the 10th
    assert dl.adjust_prices(close, acts, known_at="2030-01-25")["factor"].iloc[0] == pytest.approx(0.5)
    assert dl.adjust_prices(close, acts)["factor"].iloc[0] == pytest.approx(0.5)
    for bad in ({"kind": "merger"}, {"value": -1.0}, {"value": 0.0}, {"value": float("nan")}, {"value": True}):
        a = pd.DataFrame({"ex_date": [idx[2]], "kind": ["split"], "value": [2.0]}).assign(**bad)
        with pytest.raises(dl.DataLayerError):
            dl.adjust_prices(close, a)
    assert len(dl.adjust_prices(close.iloc[:0], None)) == 0                                            # an empty series is an empty answer, not an error
    with pytest.raises(dl.DataLayerError):
        dl.adjust_prices(pd.Series([1.0, 0.0], index=idx[:2]), None)


def test_delisting_policies_hand_values():
    idx = pd.bdate_range("2030-01-02", periods=3)
    r = pd.Series([0.01, 0.02, -0.05], index=idx)
    out = dl.apply_delisting(r, idx[2], "performance_loss")
    assert out["returns"].iloc[-1] == pytest.approx((1 - 0.05) * 0.7 - 1)                          # the delisting day's own return is compounded with the terminal return
    out2 = dl.apply_delisting(r.iloc[:2], "2030-01-10", "performance_loss")
    assert len(out2["returns"]) == 3 and out2["returns"].iloc[-1] == -0.3 and "ASSUMPTION" in out2["assumption"]
    assert dl.apply_delisting(r, idx[1], "zero_optimistic")["returns"].index[-1] == idx[1] and "OPTIMISTIC" in dl.apply_delisting(r, idx[1], "zero_optimistic")["assumption"]
    with pytest.raises(dl.DataLayerError):
        dl.apply_delisting(r, idx[1], "supplied")
    with pytest.raises(dl.DataLayerError):
        dl.apply_delisting(r, idx[1], "supplied", delist_return=-1.0)
    with pytest.raises(dl.DataLayerError):
        dl.apply_delisting(r, "2029-01-01", "zero_optimistic")


def test_align_asof_uses_only_what_was_public_and_ages_out():
    a = pd.DataFrame({"available_at": ["2030-01-02 10:00:00", "2030-01-02 10:00:01", "2030-01-05 00:00:00"], "value": [1.0, 2.0, 3.0]})
    out = dl.align_asof({"x": a}, ["2030-01-02 10:00:00", "2030-01-02 10:00:00.5", "2030-01-02 10:00:01", "2030-01-04"], max_age=pd.Timedelta(days=1))
    assert out["x"].isna().tolist() == [False, False, False, True]
    assert out["x"].iloc[:3].tolist() == [1.0, 1.0, 2.0]                                         # available_at <= decision: inclusive; 10:00:01 is not yet known at 10:00:00.5
    assert out["x_age_hours"].iloc[0] == 0.0 and np.isnan(out["x_age_hours"].iloc[3])


# RETIRED in round 15: the premise changed (a zone-less clock-time known time is refused by default; a prospective run no longer records outcome stages ahead of their as-of; a child of a stamped version needs its own known_at). Replacement in tests/test_section5_round15_replacements.py.
@pytest.mark.skip(reason="RETIRED round 15: premise changed, see tests/test_section5_round15_replacements.py")
def test_feature_store_never_leaks_a_late_value_or_a_recomputed_version():
    fs = dl.FeatureStore()
    fs.put("mom", "v1", "A", "2030-01-02", "2030-01-02 18:00", 1.0)
    fs.put("mom", "v1", "A", "2030-01-03", "2030-01-06 09:00", 2.0)                              # known late
    fs.put("mom", "v2", "A", "2030-01-02", "2030-01-02 18:00", 99.0)                             # a different version
    m, known = fs.matrix({"mom": "v1"}, "2030-01-04")
    assert m.loc["A", "mom"] == 1.0 and known["mom"]["A"].startswith("2030-01-02T18:00")
    m2, _ = fs.matrix({"mom": "v1"}, "2030-01-06 09:00")
    assert m2.loc["A", "mom"] == 2.0
    assert fs.matrix({"mom": "v2"}, "2030-01-04")[0].loc["A", "mom"] == 99.0


def test_dataset_versions_are_content_addressed_immutable_and_tamper_evident(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"a": [1.0, 2.0]}, index=pd.to_datetime(["2030-01-02", "2030-01-03"]))
    m1 = v.commit("d", f)
    assert v.commit("d", f)["version"] == m1["version"]                                               # same content, same parent: same version
    m2 = v.commit("d", f.assign(a=[1.0, 3.0]), parent=m1["version"])
    assert m2["version"] != m1["version"] and [x["version"] for x in v.lineage("d", m2["version"])] == [m2["version"], m1["version"]]
    assert v.commit("d", f, parent=m1["version"])["version"] != m1["version"]                         # same content under another parent is another version
    with pytest.raises(dl.DataLayerError):
        v.commit("d", f, parent="deadbeefdeadbeef")
    assert v.verify("d", m1["version"])["ok"]
    path = tmp_path / "d" / m1["version"] / "data.parquet"
    path.chmod(0o644)
    f.assign(a=[1.0, 2.5]).to_parquet(path)                                                            # a valid file with one number changed (a root user can write to a read-only file; the check must still catch it)
    assert not v.verify("d", m1["version"])["ok"]
    with pytest.raises(dl.DataLayerError):
        v.load("d", m1["version"])
    with pytest.raises(dl.DataLayerError):
        v.commit("../x", f)


def test_experiment_manifest_is_a_function_of_content_code_seed_and_params(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    f = pd.DataFrame({"a": [1.0, 2.0]})
    m = v.commit("d", f)
    a = dl.experiment_manifest({"px": ("d", m["version"])}, v, code_hash="c1", seed=1, params={"k": 1})
    assert a == dl.experiment_manifest({"px": ("d", m["version"])}, v, code_hash="c1", seed=1, params={"k": 1})
    for kw in ({"code_hash": "c2"}, {"seed": 2}, {"params": {"k": 2}}):
        b = dl.experiment_manifest({"px": ("d", m["version"])}, v, **{**dict(code_hash="c1", seed=1, params={"k": 1}), **kw})
        assert b["manifest_id"] != a["manifest_id"]


def test_trading_calendar_us_matches_the_hand_list_for_2030_and_dst():
    from src.instruments.calendars import get_calendar

    cal = get_calendar("US")
    closed = ["2030-01-01", "2030-01-21", "2030-02-18", "2030-04-19", "2030-05-27", "2030-06-19", "2030-07-04", "2030-09-02", "2030-11-28", "2030-12-25", "2030-02-23"]
    opened = ["2030-01-02", "2030-04-18", "2030-11-29", "2030-02-25", "2021-12-31"]          # 2021-12-31: New Year's Day fell on a Saturday and NYSE did not close on the Friday
    assert [cal.is_business_day(d) for d in closed] == [False] * len(closed) and [cal.is_business_day(d) for d in opened] == [True] * len(opened)
    assert not cal.is_business_day("2022-12-26") and not cal.is_business_day("2022-07-04")        # Sunday holidays are observed on the Monday
    assert [str(x) for x in cal.session_bounds("2030-03-08")] == ["2030-03-08 14:30:00", "2030-03-08 21:00:00"]      # EST (UTC-5)
    assert [str(x) for x in cal.session_bounds("2030-03-11")] == ["2030-03-11 13:30:00", "2030-03-11 20:00:00"]      # EDT after the second Sunday of March
    assert [str(x) for x in cal.session_bounds("2030-11-04")] == ["2030-11-04 14:30:00", "2030-11-04 21:00:00"]      # EST again after the first Sunday of November
    assert str(cal.add_business_days("2030-11-27", 1).date()) == "2030-11-29"                       # Thanksgiving is skipped
    assert cal.business_days_between("2030-11-26", "2030-11-30") == 2                                  # (26, 30] holds Wed 27 and Fri 29 (Thursday is Thanksgiving, 30 is a Saturday)


def test_dataset_version_verify_reports_a_destroyed_file_instead_of_raising(tmp_path):
    v = dl.DatasetVersions(tmp_path)
    m = v.commit("d", pd.DataFrame({"a": [1.0, 2.0]}))
    path = tmp_path / "d" / m["version"] / "data.parquet"
    path.chmod(0o644)
    path.write_bytes(path.read_bytes()[:-1] + b"\x00")
    assert not v.verify("d", m["version"])["ok"]
