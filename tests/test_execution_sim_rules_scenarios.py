"""Exchange rules, settlement cycles and the benchmark scenarios on the platform's existing accounting (S19.0.01, .03, .12-.23)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.execution_sim import rules as R
from src.execution_sim import scenarios as S
from src.execution_sim import settlement as ST

US = R.TEMPLATES["us_equity_base"]


# ---------------------------------------------------------------------------------------------------------------------------- exchange rules
def test_tick_table_rounds_in_exact_decimal_arithmetic_and_by_direction():
    assert R.round_to_tick(10.234, US, "down") == 10.23 and R.round_to_tick(10.236, US, "up") == 10.24 and R.round_to_tick(10.235, US, "nearest") in (10.23, 10.24)
    assert R.round_to_tick(0.12345, US, "down") == 0.1234 and R.round_to_tick(0.12345, US, "up") == 0.1235          # below 1.00 the grid is 0.0001
    assert R.on_tick(0.07, US) and R.on_tick(1.01, US) and not R.on_tick(1.005, US) and R.on_tick(0.9999, US)
    assert float(R.TickRule(((0, 0.05),)).tick(123.4)) == pytest.approx(0.05)
    for bad in (-1.0, 0.0, float("nan"), float("inf"), True, "x"):
        with pytest.raises(ValueError):
            R.round_to_tick(bad, US)
    for bad in (((1, 0.01),), ((0, 0.01), (0, 0.02)), ((0, -0.01),), ()):
        with pytest.raises(ValueError):
            R.TickRule(bad)


def test_a_buy_limit_is_rounded_down_and_a_sell_limit_up_and_the_adjustment_is_reported():
    c = R.check_order(US, 1, 10, 10.234, "limit", ref_price=10.0)
    assert not c.ok and c.adjusted["price"] == 10.23 and c.rejections[0]["code"] == "TICK"
    c = R.check_order(US, -1, 10, 10.234, "limit", ref_price=10.0, position=10)
    assert c.adjusted["price"] == 10.24
    assert R.check_order(US, 1, 10, 10.23, "limit", ref_price=10.0).ok


def test_price_bands_round_inward_reject_or_clamp():
    assert R.band_limits(10.0, US) == (9.0, 11.0) and R.band_limits(10.03, US) == (9.03, 11.03)
    lo, hi = R.band_limits(33.33, US)
    assert lo >= 33.33 * 0.9 and hi <= 33.33 * 1.1 and R.on_tick(lo, US) and R.on_tick(hi, US)
    c = R.check_order(US, 1, 10, 12.0, "limit", ref_price=10.0)
    assert not c.ok and c.rejections[0]["code"] == "BAND" and c.adjusted == {}
    clamp = R.ExchangeRules("x", R.TickRule(((0, 0.01),)), band_pct=0.1, band_action="clamp")
    c = R.check_order(clamp, 1, 10, 12.0, "limit", ref_price=10.0)
    assert c.adjusted["price"] == 11.0 and c.rejections[0]["adjustable"]
    assert R.check_order(US, 1, 10, 10.0, "limit").rejections[0]["code"] == "BAND"                      # a band needs a reference price


def test_lot_minimum_notional_maximum_size_and_session_rules():
    r = R.TEMPLATES["tick_0_05_lot_100"]
    c = R.check_order(r, 1, 250, 10.0, "limit", ref_price=10.0)
    assert c.adjusted["quantity"] == 200 and c.rejections[0]["code"] == "LOT"
    assert R.check_order(r, 1, 50, 10.0, "limit", ref_price=10.0).adjusted == {}                          # rounds to zero lots: not adjustable
    rule = R.ExchangeRules("m", R.TickRule(((0, 0.01),)), min_notional=1000.0, max_order_size=500.0)
    codes = {x["code"] for x in R.check_order(rule, 1, 600, 1.0, "limit").rejections}
    assert codes == {"MIN_NOTIONAL", "MAX_SIZE"}
    assert R.session_phase("2024-07-05 15:00", US) == "regular" and R.session_phase("2024-07-04 15:00", US) == "closed" and R.session_phase("2024-07-06 15:00", US) == "closed"
    assert R.session_phase("2024-07-05 22:00", US) == "closed" and R.session_phase("2024-07-05 13:29", US) == "closed" and R.session_phase("2024-07-05 13:30", US) == "regular"
    assert R.session_phase("2024-07-07 03:00", R.TEMPLATES["crypto_perp"]) == "regular"
    assert any(x["code"] == "SESSION" for x in R.check_order(US, 1, 1, 10.0, "limit", ts="2024-07-04 15:00", ref_price=10.0).rejections)


def test_short_sale_rules():
    r = R.TEMPLATES["tick_0_05_lot_100"]
    assert [x["code"] for x in R.check_order(r, -1, 100, 10.0, "limit", ref_price=10.0, position=0).rejections] == ["SHORT_SALE"]
    assert R.check_order(r, -1, 100, 10.0, "limit", ref_price=10.0, position=100).ok                          # selling what is held is not a short sale
    assert R.check_order(US, -1, 10, 10.0, "limit", ref_price=10.0).ok                                        # no restriction in force
    assert not R.check_order(US, -1, 10, 10.0, "limit", ref_price=10.0, short_restricted=True, best_bid=10.0).ok
    assert R.check_order(US, -1, 10, 10.01, "limit", ref_price=10.0, short_restricted=True, best_bid=10.0).ok
    assert not R.check_order(US, -1, 10, None, "market", ref_price=10.0, short_restricted=True, best_bid=10.0).ok


def test_invalid_orders_raise_and_the_rules_validate_their_own_parameters():
    for bad in (dict(side=0, quantity=1), dict(side=1, quantity=0), dict(side=1, quantity=True), dict(side=1, quantity=1, order_type="stop")):
        with pytest.raises(ValueError):
            R.check_order(US, **bad)
    for kw in (dict(lot_size=0), dict(band_pct=1.5), dict(band_action="x"), dict(short_sale="maybe")):
        with pytest.raises(ValueError):
            R.ExchangeRules("x", R.TickRule(((0, 0.01),)), **kw)


def test_fills_that_could_not_have_happened_are_found_in_a_backtests_fill_table():
    fills = pd.DataFrame({"ts": pd.to_datetime(["2024-07-05 15:00", "2024-07-05 15:00", "2024-07-04 15:00", "2024-07-05 15:00"]), "quantity": [10, 10, 10, 2.5], "price": [10.01, 10.005, 10.01, 10.01],
                          "ref_price": [10.0, 10.0, 10.0, 10.0]})
    v = R.check_fills(US, fills)
    got = {(int(r["index"]), r["code"]) for _, r in v.iterrows()}
    assert got == {(1, "TICK"), (2, "SESSION"), (3, "LOT")}
    off_band = R.check_fills(US, pd.DataFrame({"ts": pd.to_datetime(["2024-07-05 15:00"]), "quantity": [1], "price": [12.0], "ref_price": [10.0]}))
    assert off_band["code"].tolist() == ["BAND"]
    assert R.check_fills(US, fills.iloc[[0]]).empty


# ---------------------------------------------------------------------------------------------------------------------------- settlement
def test_settlement_dates_skip_weekends_and_holidays():
    assert ST.settlement_date("2024-07-03", 1) == pd.Timestamp("2024-07-05")                       # the 4th is a holiday
    assert ST.settlement_date("2024-05-24", 1) == pd.Timestamp("2024-05-28")                       # Memorial Day on the 27th
    assert ST.settlement_date("2024-03-28", 2) == pd.Timestamp("2024-04-02")                       # Good Friday
    assert ST.settlement_date("2024-06-14", 2) == pd.Timestamp("2024-06-18")                       # Friday + 2 business days (Juneteenth is the 19th)
    assert ST.settlement_date("2024-06-14", 0) == pd.Timestamp("2024-06-14") and ST.settlement_date("2024-06-18", 1) == pd.Timestamp("2024-06-20")     # Wednesday the 19th is a holiday
    assert ST.settlement_date("2024-06-15", 0) == pd.Timestamp("2024-06-17")                       # a Saturday trade date is settled from Monday
    with pytest.raises(ValueError):
        ST.settlement_date("2024-01-02", -1)
    with pytest.raises(ValueError):
        ST.settlement_date("2024-01-02", True)


def test_the_us_equity_cycle_changes_on_the_dates_the_rule_changed():
    assert [ST.settlement_lag("us_equity", d) for d in ("2017-09-04", "2017-09-05", "2024-05-27", "2024-05-28", "2025-01-02")] == [3, 2, 2, 1, 1]
    assert ST.settlement_lag("futures", "2024-01-02") == 0 and ST.settlement_lag("fx_spot", "2024-01-02") == 2
    with pytest.raises(ValueError):
        ST.settlement_lag("bonds", "2024-01-02")


def test_settled_plus_unsettled_is_the_trade_date_cash_on_every_date():
    book = ST.SettlementBook("US")
    rng = np.random.default_rng(0)
    for d in pd.bdate_range("2024-05-20", periods=30):
        book.add(d, "USD", float(rng.normal(0, 1e4)), ST.settlement_lag("us_equity", d))
    for on in pd.date_range("2024-05-18", "2024-07-10"):
        r = book.report(on)
        assert r["identity_gap"] < 1e-9
    r = book.report("2024-05-24")
    assert r["by_currency"]["USD"]["unsettled"] != 0


def test_a_sale_proceeds_are_not_spendable_in_a_cash_account_until_they_settle():
    book = ST.SettlementBook("US")
    book.add("2024-07-03", "USD", 50_000.0, 1, "sale")                                       # settles Friday 5 July
    book.add("2024-07-03", "USD", -20_000.0, 1, "purchase")
    p = ST.cash_account_buying_power(book, "2024-07-03", opening_settled=30_000.0)
    assert p["available_to_buy"] == pytest.approx(10_000.0) and p["unsettled_sale_proceeds_not_spendable"] == 50_000.0 and p["committed_to_settling_purchases"] == 20_000.0
    p = ST.cash_account_buying_power(book, "2024-07-05", opening_settled=30_000.0)
    assert p["available_to_buy"] == pytest.approx(60_000.0) and p["unsettled_sale_proceeds_not_spendable"] == 0.0


# ---------------------------------------------------------------------------------------------------------------------------- scenarios on the platform's own components
@pytest.mark.parametrize("name", sorted(S.SCENARIOS))
def test_every_scenario_passes_its_checks_with_default_inputs(name):
    r = S.SCENARIOS[name]()
    bad = [c for c in r["checks"] if not c["ok"]]
    assert r["ok"] and not bad, bad
    assert r["row"].startswith("S19") and r["reuses"] and r["assumptions"]


def test_a_check_can_fail_the_tolerance_is_not_cosmetic():
    assert not S.check("x", 1.0, 1.0 + 1e-6, 1e-9)["ok"] and S.check("x", 1.0, 1.0 + 1e-12, 1e-9)["ok"] and not S.check("x", 1.0, float("nan"))["ok"]


def test_borrow_and_financing_by_hand():
    """1000 shares short at 50, fee 2%, deposit 3%, one day at dt = 1/365: fee = 1000 * 50 * 0.02 / 365 = 2.7397; interest = (1e6 + 50000) * 0.03 / 365 = 86.3014."""
    r = S.short_carry(quantity=1000.0, p0=50.0, vol=0.0, days=2, borrow_fee=0.02, deposit_rate=0.03)
    assert r["ok"] and r["borrow_total"] == pytest.approx(1000 * 50 * 0.02 / 365.0, rel=1e-12) and r["interest_total"] == pytest.approx(1_050_000 * 0.03 / 365.0, rel=1e-12)


def test_borrow_availability_limits_and_a_shortfall_is_reported():
    r = S.borrow_availability(available=600.0, wanted=1000.0, existing_short=100.0)
    assert r["ok"] and r["checks"][0]["expected"] == 500.0 and "only 500 shares" in r["reason"]
    assert S.borrow_availability(available=2000.0, wanted=1000.0, existing_short=100.0)["checks"][0]["expected"] == 1000.0


def test_the_margin_call_price_closed_form_and_the_engine_agree_on_the_day():
    r = S.margin_liquidation()
    assert r["margin_calls"] >= 1 and r["liquidation_fills"] >= 1
    # P* by hand: q = 1.9e6 / 100 = 19000 shares bought at 100 exp(-0.02); capital 1e6; m = 0.25
    p_fill = 100.0 * np.exp(-0.02)
    assert r["p_star"] == pytest.approx((19000 * p_fill - 1e6) / (19000 * 0.75), rel=1e-9)
    assert r["first_call"] == "2024-02-07"
    gentle = S.margin_liquidation(drift=0.001)                                              # a rising market never calls
    assert gentle["margin_calls"] == 0 and gentle["liquidation_fills"] == 0 and gentle["ok"] and gentle["first_call"] is None       # nothing to liquidate is a correct outcome, not a failed check


def test_the_event_engine_the_adapter_and_the_vectorised_engine_agree_with_frictions_off_to_rounding():
    for kind in ("long_only", "long_short"):
        r = S.engine_equivalence(n=60, seed=3, kind=kind)
        assert r["ok"] and r["max_gap_vectorised_vs_adapter"] < 1e-12 and r["max_gap_event_vs_adapter"] < 1e-12 and r["days_compared"] > 40


def test_with_a_linear_cost_the_gap_between_the_engines_is_the_second_order_one_the_platform_documents():
    r = S.engine_equivalence(n=60, seed=3, kind="long_only", cost_bps=5.0)
    assert r["max_gap_event_vs_adapter"] < 1e-10                                            # the two ledgers pay the cost the same way
    assert 1e-9 < r["max_gap_vectorised_vs_adapter"] < 5e-4                                 # cost x turnover x the day's return: small but not zero


def test_partial_fills_walk_the_levels_and_leave_the_rest_unfilled():
    full = S.partial_fills(want=100)                                                        # exactly the displayed depth: 30 @ 101, 50 @ 102, 20 @ 103
    assert full["ok"] and full["state"] == "filled" and full["average_price"] == pytest.approx((30 * 101 + 50 * 102 + 20 * 103) / 100)
    short = S.partial_fills(want=120)
    assert short["ok"] and short["state"] == "cancelled" and short["average_price"] == pytest.approx(101.9)
    assert S.partial_fills(want=20)["average_price"] == 101.0
    assert S.partial_fills(want=40, side=-1, depth=((99, 10), (98, 100)))["average_price"] == pytest.approx((10 * 99 + 30 * 98) / 40)


def test_the_futures_roll_spread_is_not_pnl_and_the_roll_date_is_the_executable_contract_change():
    r = S.futures_roll()
    assert r["ok"] and len(r["roll_dates"]) == 1 and r["roll_dates"][0] < "2024-03-15"


def test_corporate_action_scenario_split_dividend_and_adjusted_total_return():
    r = S.corporate_actions()
    assert r["ok"]
    names = [c["name"] for c in r["checks"]]
    assert any("adjusted-price ratio" in n for n in names)
    other = S.corporate_actions(split_ratio=3.0, dividend=1.5, seed=9, split_day=10, div_day=30)
    assert other["ok"]


def test_multi_currency_scenario_matches_the_hand_computation():
    r = S.multi_currency()
    assert r["ok"] and r["checks"][0]["expected"] == pytest.approx(100 * 5 * 1.21) and r["checks"][1]["expected"] == pytest.approx(10_000 * 0.11)
    assert S.multi_currency(fx1=1.0)["ok"]


def test_funding_sign_and_option_expiry_by_hand():
    f = S.perp_funding(rate=0.0003, days=8, quantity=10.0)
    assert f["ok"] and f["checks"][0]["expected"] < 0 < f["checks"][1]["expected"]
    o = S.option_expiry(spot=108.0)
    assert o["ok"] and o["checks"][0]["expected"] == pytest.approx(1_000_000 + 2 * 100 * (8 - 5) + 3 * 100 * (0 - 1))


# ---------------------------------------------------------------------------------------------------------------------------- fixes after the independent verification
def test_the_settlement_calendar_skips_columbus_day_and_veterans_day_which_the_trading_calendar_does_not():
    assert ST.settlement_date("2024-10-11", 1) == pd.Timestamp("2024-10-15")                       # Monday the 14th is Columbus Day: the market is open, NSCC/DTC do not settle
    assert ST.settlement_date("2024-10-11", 1, "US_TRADING") == pd.Timestamp("2024-10-14")
    assert ST.settlement_date("2024-11-08", 1) == pd.Timestamp("2024-11-12") and ST.settlement_date("2024-11-08", 1, "US_TRADING") == pd.Timestamp("2024-11-11")
    assert ST.settlement_date("2025-11-10", 1) == pd.Timestamp("2025-11-12")                       # Veterans Day on Tuesday
    assert ST.settlement_date("2023-11-10", 1) == pd.Timestamp("2023-11-13")                       # 11 November 2023 was a Saturday: no closure is taken on the Friday
    assert ST.settlement_date("2021-11-10", 1) == pd.Timestamp("2021-11-12")                        # Thursday the 11th
    assert not ST.settlement_calendar("US").is_business_day("2024-10-14") and get_trading_open("2024-10-14")
    assert ST.SettlementBook("US").add("2024-10-11", "USD", -100.0, 1) == pd.Timestamp("2024-10-15")


def get_trading_open(day):
    from src.instruments.calendars import get_calendar
    return get_calendar("US").is_business_day(day)


def test_huge_or_malformed_prices_and_sizes_are_value_errors_not_decimal_overflows():
    for bad in (1e308, 1e13, float("nan"), float("inf"), -1.0, 0.0, True, "5"):
        with pytest.raises(ValueError):
            R.round_to_tick(bad, US)
        with pytest.raises(ValueError):
            R.on_tick(bad, US)
    with pytest.raises(ValueError):
        R.band_limits(1e308, US)
    with pytest.raises(ValueError):
        R.check_order(US, 1, 1e308, 10.0, "limit", ref_price=10.0)
    with pytest.raises(ValueError):
        R.check_order(US, 1, 10, 1e308, "limit", ref_price=10.0)
    huge = pd.DataFrame({"ts": pd.to_datetime(["2024-07-05 15:00"]), "quantity": [10.0], "price": [1e308], "ref_price": [50.0]})
    with pytest.raises(ValueError):
        R.check_fills(US, huge)
    zero = pd.DataFrame({"ts": pd.to_datetime(["2024-07-05 15:00"]), "quantity": [0.0], "price": [10.0], "ref_price": [10.0]})
    assert R.check_fills(US, zero).empty                                                              # a zero-size row is not a fill
    assert R.round_to_tick(1e12, US) == 1e12


def test_the_no_resilience_limit_of_obizhaeva_wang_is_defined_and_continuous():
    from src.execution_sim import impact as im
    r = im.ow_optimal(1e5, 1.0, 10, 1e6, 0.0)
    assert r["cost"] == pytest.approx(1e5 ** 2 / (2 * 1e6)) and r["cost"] == pytest.approx(r["continuous"]["cost"]) and r["shares"].sum() == pytest.approx(1e5)
    assert r["shares"][0] == r["shares"][-1] == 5e4 and "degenerate" in r
    small = im.ow_optimal(1e5, 1.0, 100, 1e6, 1e-4)                                                  # close to the limit: the same cost to O(rho)
    assert small["cost"] == pytest.approx(r["cost"], rel=1e-4)
    from src.execution_sim.impact import ow_cost
    assert ow_cost([0.0, 0.5, 1.0], [3.0, 3.0, 4.0], 1e6, 0.0) == pytest.approx(100.0 / (2 * 1e6))     # without resilience every split costs X^2 / 2q


def test_scenarios_report_no_breach_no_change_and_float_noise_correctly():
    m = S.margin_liquidation(leverage=1.9, drift=-0.02, days=10)
    assert m["ok"] and m["margin_calls"] == 0 and m["first_call"] is None and any("without a breach" in c["name"] for c in m["checks"])
    assert S.margin_liquidation(leverage=1.2, drift=0.01, days=30)["ok"]
    assert S.margin_liquidation()["ok"] and any("first close below" in c["name"] for c in S.margin_liquidation()["checks"])
    assert S.futures_roll(spread_pts=0.0, contracts=7.0, fee=3.3, far_move=0.0)["ok"]
    for kw in (dict(p1=100.0), dict(fx1=1.10), dict(p1=100.0, fx1=1.10)):
        r = S.multi_currency(**kw)
        assert r["ok"] and r["checks"][0]["observed"] == 0.0 or r["checks"][1]["observed"] == 0.0
    assert not S.check("x", 1.0, 1.0 + 1e-6, 1e-9)["ok"]                                              # the checks still fail when they should


def test_the_engine_equivalence_scenario_runs_a_table_with_repeated_rows_as_well():
    r = S.engine_equivalence(n=60, seed=5, kind="long_short", hold=3)
    assert r["ok"] and len(r["by_table"]) == 2 and [t["hold"] for t in r["by_table"]] == [1, 3]
    assert all(t["gap_vectorised_vs_adapter"] < 1e-12 and t["gap_event_vs_adapter"] < 1e-12 for t in r["by_table"])
    assert any("rows repeat 3 times" in c["name"] for c in r["checks"])
    only = S.engine_equivalence(n=60, seed=5, hold=1)
    assert len(only["by_table"]) == 1
