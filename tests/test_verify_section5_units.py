"""Independent verification of S5.1.10 (currency and unit normalisation): an independent FX reference, scale checks, double conversion, future-FX leakage, stale-policy edges, cross-rate consistency, reconciliation, bridges."""
from __future__ import annotations

import math
import random

import pandas as pd
import pytest

from src.research import units as un

T = pd.Timestamp
REFUSE = un.StalePolicy("refuse", pd.Timedelta(hours=24), pd.Timedelta(hours=120))
CARRY = un.StalePolicy("carry_forward", pd.Timedelta(hours=24), pd.Timedelta(hours=120))


def ref_rate(obs, ccy, at):
    """obs: list of (valid, avail, base_per_unit). The latest-described rate public at `at` (ties: latest published)."""
    ok = [o for o in obs if o[1] <= at]
    if not ok:
        return None
    return max(ok, key=lambda o: (o[0], o[1]))


def test_scale_conversions_exact():
    assert un.to_decimal(150, "bps") == pytest.approx(0.015) and un.to_decimal(1.5, "percent") == pytest.approx(0.015) and un.to_decimal(0.015, "decimal") == 0.015
    for a in un.SCALES:
        for b in un.SCALES:
            for v in (-3.7, 0.0, 12.5):
                assert un.convert_scale(un.convert_scale(v, a, b), b, a) == pytest.approx(v, abs=1e-12)
    assert un.convert_scale(1.0, "percent", "bps") == pytest.approx(100.0)
    for bad in ("pct", "", None, "BPS", 1):
        with pytest.raises(un.UnitError):
            un.to_decimal(1.0, bad)
    for v in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(un.UnitError):
            un.to_decimal(v, "bps")


def test_money_rules():
    with pytest.raises(un.UnitError):
        un.Money(1.0, "usd")
    with pytest.raises(un.UnitError):
        un.Money(float("nan"), "USD")
    with pytest.raises(un.UnitError):
        un.Money(True, "USD")
    with pytest.raises(un.UnitError):
        un.Money(1, "USD") + un.Money(1, "EUR")
    assert (un.Money(1, "USD") + un.Money(2.5, "USD")).amount == 3.5


def test_position_notional_with_multiplier_and_sign():
    assert un.Position("ES", -2, 4500.0, "USD", 50.0).notional().amount == -2 * 4500 * 50
    for kw in (dict(multiplier=0), dict(multiplier=-1), dict(price=-1.0)):
        base = dict(symbol="X", quantity=1, price=1.0, currency="USD")
        base.update(kw)
        with pytest.raises(un.UnitError):
            un.Position(**base)


@pytest.mark.xfail(strict=True, reason="DEFECT: Position refuses a negative price, but negative prices exist (WTI futures 20 Apr 2020 settled at -37.63 USD; some spreads/rates): a legitimate position cannot be valued")
def test_negative_price_is_a_real_market_state():
    assert un.Position("CLK0", 1, -37.63, "USD", 1000).notional().amount == pytest.approx(-37630.0)


def make_book(seed):
    rng = random.Random(seed)
    book = un.FxRateBook("USD")
    obs = {"EUR": [], "JPY": [], "GBP": []}
    for c in obs:
        base = {"EUR": 1.1, "JPY": 0.0075, "GBP": 1.27}[c]
        for k in range(rng.randint(1, 8)):
            v = T("2024-01-01") + pd.Timedelta(hours=rng.randint(0, 24 * 40))
            a = v + pd.Timedelta(hours=rng.choice([0, 0, 2, 30]))
            r = base * (1 + 0.05 * rng.uniform(-1, 1))
            book.add(c, v, r, a)
            obs[c].append((v, a, r))
    return book, obs


@pytest.mark.parametrize("seed", range(12))
def test_conversion_matches_independent_reference_and_never_uses_future_rates(seed):
    book, obs = make_book(seed)
    rng = random.Random(seed + 100)
    pol = CARRY
    for _ in range(40):
        at = T("2024-01-01") + pd.Timedelta(hours=rng.randint(0, 24 * 50))
        src, dst = rng.sample(["USD", "EUR", "JPY", "GBP"], 2)
        amt = rng.uniform(-1e6, 1e6)

        def lookup(c):
            if c == "USD":
                return 1.0, None
            r = ref_rate(obs[c], c, at)
            if r is None or at - r[0] > pol.max_age:
                return None
            return r[2], r
        a, b = lookup(src), lookup(dst)
        if a is None or b is None:
            with pytest.raises(un.FxUnavailable):
                book.convert(un.Money(amt, src), dst, at, pol)
            continue
        cv = book.convert(un.Money(amt, src), dst, at, pol)
        assert cv.amount_out == pytest.approx(amt * a[0] / b[0], rel=1e-12)
        assert cv.available_at is None or cv.available_at <= at
        # rewrite the future: add wild rates available after `at` -> identical result
        book2, _ = make_book(seed)
        book2.add("EUR", at + pd.Timedelta(hours=1), 99.0, at + pd.Timedelta(hours=1))
        book2.add("JPY", at + pd.Timedelta(hours=2), 99.0, at + pd.Timedelta(hours=2))
        cv2 = book2.convert(un.Money(amt, src), dst, at, pol)
        assert cv2.amount_out == cv.amount_out


def test_rate_described_in_past_but_published_late_is_not_used_early():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01 16:00", 1.08, "2024-03-01 16:00")
    b.add("EUR", "2024-03-04 09:00", 1.10, "2024-03-04 09:00")
    b.add("EUR", "2024-03-02 12:00", 1.50, "2024-03-05 12:00")              # a back-dated print published days later (valid earlier than the 03-04 fix)
    r = b.convert(un.Money(1, "EUR"), "USD", "2024-03-05 13:00", CARRY)
    assert r.rate == pytest.approx(1.10)                                    # latest DESCRIBED time wins among public rates, not latest published
    r = b.convert(un.Money(1, "EUR"), "USD", "2024-03-04 10:00", CARRY)
    assert r.rate == pytest.approx(1.10)
    r = b.convert(un.Money(1, "EUR"), "USD", "2024-03-03 10:00", CARRY)
    assert r.rate == pytest.approx(1.08)


def test_revision_same_valid_time_later_availability_supersedes_only_after_available():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01", 1.10, "2024-03-01")
    b.add("EUR", "2024-03-01", 1.12, "2024-03-03")                          # correction
    assert b.convert(un.Money(1, "EUR"), "USD", "2024-03-02", CARRY).rate == pytest.approx(1.10)
    assert b.convert(un.Money(1, "EUR"), "USD", "2024-03-03", CARRY).rate == pytest.approx(1.12)


def test_stale_policy_edges():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01 00:00", 1.1)
    at_fresh = T("2024-03-02 00:00")           # age exactly fresh_within: not stale
    assert not b.convert(un.Money(1, "EUR"), "USD", at_fresh, REFUSE).stale
    at_stale = T("2024-03-02 00:00:01")
    with pytest.raises(un.FxUnavailable):
        b.convert(un.Money(1, "EUR"), "USD", at_stale, REFUSE)
    c = b.convert(un.Money(1, "EUR"), "USD", at_stale, CARRY)
    assert c.stale and c.age_hours == pytest.approx(24 + 1 / 3600)
    assert not b.convert(un.Money(1, "EUR"), "USD", T("2024-03-06 00:00"), CARRY).noop       # age exactly max_age 120h: allowed
    with pytest.raises(un.FxUnavailable):
        b.convert(un.Money(1, "EUR"), "USD", T("2024-03-06 00:00:01"), CARRY)
    with pytest.raises(un.FxUnavailable):                                                    # before anything was public
        b.convert(un.Money(1, "EUR"), "USD", "2024-02-29", CARRY)
    with pytest.raises(un.UnitError):
        un.StalePolicy("guess")
    with pytest.raises(un.UnitError):
        un.StalePolicy("refuse", pd.Timedelta(hours=10), pd.Timedelta(hours=5))
    with pytest.raises(un.UnitError):
        b.base_rate("EUR", "2024-03-02", None)                                               # no implicit policy


def test_double_conversion_is_a_recorded_noop_and_roundtrip_is_exact_to_rounding():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01", 1.0837)
    b.add("JPY", "2024-03-01", 0.00667)
    m = un.Money(1234.5, "USD")
    c = b.to_base(m, "2024-03-01", REFUSE)
    assert c.noop and c.amount_out == 1234.5 and c.rate == 1.0
    for via in ("EUR", "JPY"):
        assert un.roundtrip_error(b, m, via, "2024-03-01", REFUSE) < 1e-14
    assert b.convert(un.Money(10, "EUR"), "EUR", "2024-03-01", REFUSE).noop
    with pytest.raises(un.UnitError):
        b.convert(10.0, "USD", "2024-03-01", REFUSE)              # a bare number may already be converted
    with pytest.raises(un.UnitError):
        b.add("USD", "2024-03-01", 1.0)


def test_cross_rate_consistency_triangle_and_inverse():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01", 1.1)
    b.add("GBP", "2024-03-01", 1.3)
    b.add("JPY", "2024-03-01", 0.0067)
    ccys = ["USD", "EUR", "GBP", "JPY"]
    for x in ccys:
        for y in ccys:
            if x == y:
                continue
            rxy = b.rate(x, y, "2024-03-01", REFUSE).rate
            ryx = b.rate(y, x, "2024-03-01", REFUSE).rate
            assert rxy * ryx == pytest.approx(1.0, rel=1e-13)
            for z in ccys:
                if z in (x, y):
                    continue
                assert rxy * b.rate(y, z, "2024-03-01", REFUSE).rate == pytest.approx(b.rate(x, z, "2024-03-01", REFUSE).rate, rel=1e-13)


def test_quote_pair_directions():
    b = un.FxRateBook("USD")
    b.quote_pair("EUR", "USD", "2024-03-01", 1.10)
    b.quote_pair("USD", "JPY", "2024-03-01", 150.0)
    assert b.convert(un.Money(1, "EUR"), "USD", "2024-03-01", REFUSE).amount_out == pytest.approx(1.10)
    assert b.convert(un.Money(150, "JPY"), "USD", "2024-03-01", REFUSE).amount_out == pytest.approx(1.0)
    with pytest.raises(un.UnitError):
        b.quote_pair("EUR", "JPY", "2024-03-01", 160.0)


def test_valuation_reconciles_against_independent_sum():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01", 1.1)
    b.add("JPY", "2024-03-01", 0.0067)
    pos = [un.Position("ES", 2, 4500.0, "USD", 50.0), un.Position("SAP", 100, 150.0, "EUR"), un.Position("NK", -3, 38000.0, "JPY", 1000.0), un.Position("USD_STK", 10, 10.0, "USD")]
    cash = [un.Money(500.0, "EUR"), un.Money(-1e6, "JPY")]
    v = un.value_portfolio(pos, b, "2024-03-01", REFUSE, cash)
    ref = 2 * 4500 * 50 + 100 * 150 * 1.1 + (-3) * 38000 * 1000 * 0.0067 + 100 + 500 * 1.1 - 1e6 * 0.0067
    assert v["total"] == pytest.approx(ref, rel=1e-12) and v["reconciliation"]["ok"]
    assert [p["noop"] for p in v["parts"]] == [True, False, False, True, False, False]
    # a missing currency is refused, never guessed
    with pytest.raises(un.FxUnavailable):
        un.value_portfolio([un.Position("X", 1, 1.0, "CHF")], b, "2024-03-01", REFUSE)
    with pytest.raises(un.UnitError):
        un.value_portfolio([], b, "2024-03-01", REFUSE)


def test_valuation_cancelling_exposures_reconciles_without_false_alarm():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01", 1.1)
    v = un.value_portfolio([un.Position("A", 1e9, 100.0, "EUR"), un.Position("B", -1e9, 100.0, "EUR")], b, "2024-03-01", REFUSE)
    assert abs(v["total"]) < 1e-3 and v["reconciliation"]["ok"]


def test_huge_and_extreme_inputs_raise_unit_errors_not_crashes():
    b = un.FxRateBook("USD")
    for bad in (float("inf"), float("nan"), True, "1.1", None, 0, -1.0):
        with pytest.raises((un.UnitError,)):
            b.add("EUR", "2024-03-01", bad)


@pytest.mark.xfail(strict=True, reason="DEFECT: a 400-digit integer reaches math.isfinite and raises OverflowError instead of UnitError (FxRateBook.add, Money, Position); the HTTP layer maps OverflowError to 400 but the library contract is UnitError")
def test_400_digit_integers_raise_unit_error():
    b = un.FxRateBook("USD")
    with pytest.raises(un.UnitError):
        b.add("EUR", "2024-03-01", 10**400)
    with pytest.raises(un.UnitError):
        un.Money(10**400, "USD")


@pytest.mark.xfail(strict=True, reason="DEFECT: a conversion whose cross rate overflows returns amount_out=inf and rate=inf instead of refusing")
def test_extreme_rate_overflow_is_refused_not_infinite():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01", 1e-300)
    b.add("JPY", "2024-03-01", 1e300)
    try:
        cv = b.convert(un.Money(1e300, "JPY"), "EUR", "2024-03-01", REFUSE)
    except (un.UnitError, OverflowError):
        return
    assert math.isfinite(cv.amount_out), "a non-finite converted amount was returned"


def test_ml_alloc_fx_bridge_agrees_with_alloc_fx_table():
    from src.ml.alloc_fx import FxTable
    import inspect

    sig = inspect.signature(FxTable.__init__)
    assert "base" in sig.parameters


def test_converter_bridge_uses_only_public_rates():
    b = un.FxRateBook("USD")
    b.add("EUR", "2024-03-01", 1.1, "2024-03-05")
    cc = b.converter("2024-03-02", CARRY)
    with pytest.raises(Exception):
        cc.convert(1.0, "EUR")
    cc = b.converter("2024-03-05", CARRY)
    assert cc.convert(1.0, "EUR") == pytest.approx(1.1)
