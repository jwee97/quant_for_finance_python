"""Currency and unit normalisation (S5.1.10): hand-computed conversions, point-in-time rates with conversion timestamps, explicit stale policy, no double conversion, round trips, reconciliation, return units and contract
multipliers, and the wiring into the portfolio exposure table and the ledger's converter."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.instruments.base import Instrument
from src.ml.alloc_fx import FxTable
from src.portfolio.engine.instruments import exposure_in_base, exposure_table
from src.research import units as un
from src.research.units import FxRateBook, FxUnavailable, Money, Position, StalePolicy, UnitError

CF = StalePolicy("carry_forward")
RF = StalePolicy("refuse")


def book():
    b = FxRateBook("USD")
    b.quote_pair("EUR", "USD", "2024-01-02", 1.10, "2024-01-02 17:00")
    b.quote_pair("USD", "JPY", "2024-01-02", 150.0, "2024-01-02 17:00")
    b.quote_pair("EUR", "USD", "2024-01-03", 1.20, "2024-01-03 17:00")
    return b


def test_hand_computed_conversions_and_triangulation():
    b = book()
    c = b.convert(Money(100.0, "EUR"), "USD", "2024-01-02 18:00", CF)
    assert c.amount_out == pytest.approx(110.0) and c.rate == 1.10 and not c.noop
    j = b.convert(Money(100.0, "EUR"), "JPY", "2024-01-02 18:00", CF)
    assert j.rate == pytest.approx(1.10 * 150.0) and j.amount_out == pytest.approx(16500.0)                       # EURJPY through the dollar
    back = b.convert(Money(150.0, "JPY"), "USD", "2024-01-02 18:00", CF)
    assert back.amount_out == pytest.approx(1.0)


def test_a_conversion_never_uses_a_rate_published_after_the_instant():
    b = book()
    assert b.convert(Money(1.0, "EUR"), "USD", "2024-01-03 12:00", CF).rate == 1.10                                 # the 1.20 rate is public only from 17:00
    assert b.convert(Money(1.0, "EUR"), "USD", "2024-01-03 17:00", CF).rate == 1.20                                 # exactly at availability: usable
    with pytest.raises(FxUnavailable, match="never guessed or taken from the future"):
        b.convert(Money(1.0, "EUR"), "USD", "2024-01-02 16:59:59", CF)
    far = FxRateBook("USD")
    far.add("EUR", "2024-06-01", 1.2, "2024-06-02")
    with pytest.raises(FxUnavailable):
        far.convert(Money(1.0, "EUR"), "USD", "2024-05-01", CF)


def test_rewriting_future_rates_changes_nothing_that_was_converted_earlier():
    a, b = book(), book()
    b.add("EUR", "2024-02-01", 9.99, "2024-02-01")
    b.add("JPY", "2024-02-01", 1.0, "2024-02-01")
    at = "2024-01-03 18:00"
    for m, d in ((Money(1000.0, "EUR"), "JPY"), (Money(5.0, "JPY"), "EUR")):
        assert a.convert(m, d, at, CF).amount_out == b.convert(m, d, at, CF).amount_out


def test_the_conversion_is_stamped_with_the_rate_s_observation_and_availability_times():
    c = book().convert(Money(100.0, "EUR"), "JPY", "2024-01-03 09:00", CF)
    assert c.at == pd.Timestamp("2024-01-03 09:00") and c.observed_at == pd.Timestamp("2024-01-02") and c.available_at == pd.Timestamp("2024-01-02 17:00") and c.available_at <= c.at
    assert c.age_hours == pytest.approx(33.0) and c.stale
    d = c.as_dict()
    assert d["at"] == "2024-01-03 09:00:00" and d["currency_out"] == "JPY"


def test_stale_policy_refuse_carry_forward_and_hard_limit():
    b = book()
    at = "2024-01-04 18:00"                                                                                        # the EUR rate of 3 Jan is 42 hours old
    with pytest.raises(FxUnavailable, match="refuses"):
        b.convert(Money(1.0, "EUR"), "USD", at, RF)
    c = b.convert(Money(1.0, "EUR"), "USD", at, CF)
    assert c.stale and c.rate == 1.20
    fresh = b.convert(Money(1.0, "EUR"), "USD", "2024-01-03 18:00", RF)
    assert not fresh.stale
    with pytest.raises(FxUnavailable, match="beyond the maximum"):
        b.convert(Money(1.0, "EUR"), "USD", "2024-01-20", CF)
    with pytest.raises(UnitError, match="no default"):
        StalePolicy("guess")
    with pytest.raises(UnitError):
        b.convert(Money(1.0, "EUR"), "USD", at, None)                                                              # a missing policy is not defaulted
    assert StalePolicy("carry_forward", pd.Timedelta(hours=6), pd.Timedelta(hours=6)).max_age == pd.Timedelta(hours=6)
    with pytest.raises(UnitError):
        StalePolicy("refuse", pd.Timedelta(hours=10), pd.Timedelta(hours=5))


def test_a_missing_currency_is_an_error_and_never_assumed_to_be_the_base():
    with pytest.raises(FxUnavailable, match="no rate is known"):
        book().convert(Money(1.0, "CHF"), "USD", "2024-01-03", CF)
    with pytest.raises(UnitError):
        book().add("USD", "2024-01-01", 1.0)                                                                       # the base is 1 by definition


def test_a_value_already_in_the_target_currency_is_not_converted_twice():
    b = book()
    m = Money(123.45, "USD")
    c = b.to_base(m, "2024-01-03", CF)
    assert c.noop and c.rate == 1.0 and c.amount_out == m.amount and c.observed_at is None
    once = b.to_base(Money(100.0, "EUR"), "2024-01-03 18:00", CF)
    again = b.to_base(Money(once.amount_out, "USD"), "2024-01-03 18:00", CF)
    assert again.amount_out == once.amount_out and again.noop                                                       # converting the converted value is a recorded no-op, not a second rate
    with pytest.raises(UnitError, match="bare number"):
        b.convert(110.0, "USD", "2024-01-03", CF)                                                                    # a number with no currency may already be converted


def test_round_trip_a_to_b_to_a_is_the_identity_within_rounding():
    b = book()
    rng = np.random.default_rng(0)
    for amount in rng.uniform(-1e9, 1e9, 50):
        for via in ("USD", "JPY"):
            assert un.roundtrip_error(b, Money(float(amount), "EUR"), via, "2024-01-03 18:00", CF) < 1e-14
    c = b.convert(Money(1e12, "JPY"), "EUR", "2024-01-03 18:00", CF)
    assert b.convert(Money(c.amount_out, "EUR"), "JPY", "2024-01-03 18:00", CF).amount_out == pytest.approx(1e12, rel=1e-14)


def test_money_arithmetic_refuses_mixed_currencies_and_bad_values():
    assert (Money(1.0, "USD") + Money(2.0, "USD")).amount == 3.0
    with pytest.raises(UnitError, match="convert first"):
        Money(1.0, "USD") + Money(1.0, "EUR")
    for bad in (("x", "USD"), (True, "USD"), (float("nan"), "USD"), (float("inf"), "USD"), (1.0, "usd"), (1.0, ""), (1.0, None), (1.0, "A")):
        with pytest.raises(UnitError):
            Money(*bad)


def test_valuation_equals_the_sum_of_converted_parts_and_the_per_currency_route():
    b = book()
    pos = [Position("SAP", 10, 100.0, "EUR"), Position("ES", 3, 5000.0, "USD", 50.0), Position("7203", 100, 3000.0, "JPY")]
    cash = [Money(2_000_000.0, "JPY"), Money(500.0, "USD")]
    v = un.value_portfolio(pos, b, "2024-01-03 18:00", CF, cash)
    by_hand = 10 * 100 * 1.20 + 3 * 5000 * 50 + 100 * 3000 / 150 + 2_000_000 / 150 + 500
    assert v["total"] == pytest.approx(by_hand, rel=1e-13) and v["reconciliation"]["ok"] and v["reconciliation"]["relative_difference"] < 1e-12
    assert math.fsum(p["base_amount"] for p in v["parts"]) == pytest.approx(v["total"], rel=1e-15) and [p["noop"] for p in v["parts"]] == [False, True, False, False, True]
    assert v["by_currency_local"]["USD"] == pytest.approx(3 * 5000 * 50 + 500)                                         # the contract multiplier scales the notional
    with pytest.raises(UnitError, match="nothing"):
        un.value_portfolio([], b, "2024-01-03", CF)
    with pytest.raises(FxUnavailable):
        un.value_portfolio([Position("X", 1, 1.0, "CHF")], b, "2024-01-03", CF)


def test_a_short_position_and_a_negative_cash_balance_net_in_the_base_currency():
    v = un.value_portfolio([Position("A", -10, 100.0, "EUR")], book(), "2024-01-03 18:00", CF, [Money(2000.0, "EUR")])
    assert v["total"] == pytest.approx(1000.0 * 1.20)


def test_contract_multiplier_and_notional():
    p = Position("ES", 2, 5000.0, "USD", 50.0)
    assert p.notional() == Money(500000.0, "USD")
    for bad in ({"multiplier": 0}, {"multiplier": -1.0}, {"price": -1.0}, {"quantity": float("nan")}, {"quantity": True}, {"currency": "usd"}):
        kw = dict(symbol="A", quantity=1, price=1.0, currency="USD") | bad
        with pytest.raises(UnitError):
            Position(**kw)


def test_return_units_percent_decimal_and_basis_points():
    assert un.to_decimal(1.5, "percent") == pytest.approx(0.015) and un.to_decimal(150, "bps") == pytest.approx(0.015) and un.to_decimal(0.015, "decimal") == 0.015
    for x in (-12.5, 0.0, 3.3, 1e4):
        for a in un.SCALES:
            for c in un.SCALES:
                assert un.convert_scale(un.convert_scale(x, a, c), c, a) == pytest.approx(x, rel=1e-12, abs=1e-12)
    for bad in (lambda: un.to_decimal(1.0, "ppm"), lambda: un.to_decimal(float("nan"), "bps"), lambda: un.from_decimal(1.0, "x")):
        with pytest.raises(UnitError):
            bad()
    # the classic confusion: 1.0 read as 100% instead of 1% changes a return by a factor of 100
    assert un.to_decimal(1.0, "decimal") / un.to_decimal(1.0, "percent") == pytest.approx(100.0)


def test_the_fx_return_of_a_multi_currency_holding_follows_the_documented_identity():
    """(1 + R_base) = (1 + R_local)(1 + R_fx): hold 100 EUR of stock that gains 5% while EURUSD goes 1.10 -> 1.21 (+10%)."""
    b = FxRateBook("USD")
    b.add("EUR", "2024-01-02", 1.10, "2024-01-02")
    b.add("EUR", "2024-01-03", 1.21, "2024-01-03")
    v0 = un.value_portfolio([Position("S", 1, 100.0, "EUR")], b, "2024-01-02 12:00", RF)["total"]
    v1 = un.value_portfolio([Position("S", 1, 105.0, "EUR")], b, "2024-01-03 12:00", RF)["total"]
    assert v1 / v0 - 1.0 == pytest.approx(1.05 * 1.10 - 1.0)


def test_the_book_bridges_to_the_existing_fx_table_and_the_ledger_converter():
    t = FxTable("USD", max_stale_days=5)
    t.set_series("EUR", pd.Series([1.10, 1.20], index=pd.to_datetime(["2024-01-02", "2024-01-03"])))
    t.set_series("JPY", pd.Series([150.0], index=pd.to_datetime(["2024-01-02"])), quote="local_per_base")
    b = FxRateBook.from_fx_table(t)
    assert b.base == "USD" and b.convert(Money(1.0, "EUR"), "USD", "2024-01-03 18:00", CF).rate == 1.20 and b.convert(Money(150.0, "JPY"), "USD", "2024-01-03", CF).amount_out == pytest.approx(1.0)
    cc = b.converter("2024-01-03 18:00", CF)
    assert cc.rate("EUR") == pytest.approx(1.20) and cc.convert(300.0, "JPY") == pytest.approx(2.0)
    assert not book().converter("2024-01-02 12:00", CF).has_rate("EUR")                                              # not yet public: the ledger raises for it


def test_the_portfolio_exposure_table_converts_each_instrument_once_in_the_base_currency():
    eur = Instrument(instrument_id="SAP", asset_class="equity", instrument_type="stock", currency="EUR", contract_multiplier=1.0)
    usd = Instrument(instrument_id="ES", asset_class="future", instrument_type="future", currency="USD", contract_multiplier=50.0)
    insts, px = {"SAP": eur, "ES": usd}, {"SAP": 100.0, "ES": 5000.0}
    t = exposure_table(insts, px, fx=book(), at="2024-01-03 18:00", policy=CF)
    assert t.loc["SAP", "exposure_per_unit"] == pytest.approx(100.0) and t.loc["SAP", "exposure_base"] == pytest.approx(120.0) and t.loc["ES", "exposure_base"] == pytest.approx(250000.0)
    assert "exposure_base" not in exposure_table(insts, px).columns                                                   # without an FX book the table is unchanged
    e = exposure_in_base(eur, 100.0, book(), "2024-01-03 18:00", CF)
    assert e["rate"] == 1.20 and not e["noop"] and exposure_in_base(usd, 5000.0, book(), "2024-01-03", CF)["noop"]
    with pytest.raises(FxUnavailable):
        exposure_table(insts, px, fx=book(), at="2024-01-01", policy=CF)                                             # no rate public yet: the table is refused, not guessed


def test_contract_unit_tags_reach_the_research_contracts():
    from src.research import contracts as C

    prov = C.Provenance(source="simulated")
    f = C.AlphaForecast(asset="A", as_of="2030-03-01", horizon_days=5, value=150.0, unit="simple_return", model_version="m", provenance=prov, uncertainty_sd=200.0, scale="bps", assumptions=("test fixture",))
    assert f.value_decimal == pytest.approx(0.015)
    g = C.AlphaForecast(asset="A", as_of="2030-03-01", horizon_days=5, value=1.5, unit="simple_return", model_version="m", provenance=prov, uncertainty_sd=2.0, scale="percent", assumptions=("test fixture",))
    assert g.value_decimal == pytest.approx(f.value_decimal)
    with pytest.raises(C.ContractError, match="scale"):
        C.AlphaForecast(asset="A", as_of="2030-03-01", horizon_days=5, value=1.0, unit="simple_return", model_version="m", provenance=prov, uncertainty_sd=1.0, scale="ppm")
    with pytest.raises(C.ContractError, match="notional"):
        C.PortfolioDecision(decision_id="d", as_of="2030-03-01", weights={"A": 1.0}, objective="o", solver_status="optimal", notional=100.0)
    with pytest.raises(C.ContractError, match="number"):
        C.AlphaForecast(asset="A", as_of="2030-03-01", horizon_days=5, value="0.01", unit="simple_return", model_version="m", provenance=prov, uncertainty_sd=1.0)
    with pytest.raises(C.ContractError, match="number"):
        C.AlphaForecast(asset="A", as_of="2030-03-01", horizon_days=5, value=True, unit="simple_return", model_version="m", provenance=prov, uncertainty_sd=1.0)
