"""Independent verification of execution attribution, participation, exchange rules and settlement (S19.0.04, .07, .10, .11, .20, .22, .24).

All references are derived here: implementation shortfall from Perold's definition (paper minus real P&L, and, separately, as cost versus the decision price plus opportunity cost plus fees), a naive
loop for participation, calendar arithmetic for settlement, exact decimals for ticks.
"""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from src.execution_sim import attribution as at
from src.execution_sim import participation as pt
from src.execution_sim import rules as rl
from src.execution_sim import settlement as st


# ---------------------------------------------------------------------------------------------------------------------------------- implementation shortfall
def random_case(rng, allow_empty=True):
    s = int(rng.choice([1, -1]))
    Q = float(rng.integers(100, 10_000))
    Pd = float(rng.uniform(10, 200))
    Pa = Pd * float(np.exp(rng.normal(0, 0.01)))
    Pe = Pd * float(np.exp(rng.normal(0, 0.05)))
    k = int(rng.integers(0 if allow_empty else 1, 6))
    sizes = rng.dirichlet(np.ones(k)) * Q * float(rng.uniform(0.2, 1.0)) if k else np.array([])
    mids = Pa * np.exp(np.cumsum(rng.normal(0, 0.003, k))) if k else np.array([])
    prices = mids * (1 + s * rng.uniform(0, 0.002, k)) if k else np.array([])
    fees = float(rng.uniform(0, 50))
    return s, Q, Pd, Pa, Pe, sizes, prices, mids, fees


def perold_total(s, Q, Pd, Pe, sizes, prices, fees):
    """Cost vs decision price on the executed shares + opportunity cost of the unexecuted + fees (the textbook form), not the module's paper-minus-real."""
    Qf = float(np.sum(sizes))
    executed = s * float(np.sum(sizes * (prices - Pd)))
    opportunity = s * (Q - Qf) * (Pe - Pd)
    return executed + opportunity + fees


@pytest.mark.parametrize("seed", range(6))
def test_implementation_shortfall_sums_exactly_on_random_orders_buys_sells_partial_and_empty(seed):
    rng = np.random.default_rng(seed)
    for _ in range(80):
        s, Q, Pd, Pa, Pe, sizes, prices, mids, fees = random_case(rng)
        o = at.ParentOrder(s, Q, Pd, Pa, Pe, fees)
        r = at.implementation_shortfall(o, sizes, prices, mids)
        want = perold_total(s, Q, Pd, Pe, sizes, prices, fees)
        scale = max(abs(want), Q * Pd * 1e-6)
        assert r["total"] == pytest.approx(want, rel=1e-10, abs=1e-8 * scale)                 # the module's total equals the textbook form
        assert abs(r["gap"]) < 1e-9 * max(1.0, scale)                                         # the five parts sum to it
        assert r["sum_of_parts"] == pytest.approx(sum(r["parts"].values()), rel=1e-14, abs=1e-12)
        p = r["parts"]
        Qf = float(np.sum(sizes))
        assert p["delay"] == pytest.approx(s * Qf * (Pa - Pd), rel=1e-10, abs=1e-9)
        assert p["market_move"] == pytest.approx(s * float(np.sum(sizes * (mids - Pa))), rel=1e-10, abs=1e-9)
        assert p["execution"] == pytest.approx(s * float(np.sum(sizes * (prices - mids))), rel=1e-10, abs=1e-9)
        assert p["opportunity"] == pytest.approx(s * (Q - Qf) * (Pe - Pd), rel=1e-10, abs=1e-9)
        assert p["fees"] == fees
        assert r["fill_rate"] == pytest.approx(Qf / Q)
        if len(sizes) == 0:
            assert p["delay"] == p["market_move"] == p["execution"] == 0.0 and r["total"] == pytest.approx(s * Q * (Pe - Pd) + fees)


def test_counterfactual_split_of_the_market_move_is_exact_and_hand_example():
    rng = np.random.default_rng(9)
    s, Q, Pd, Pa, Pe, sizes, prices, mids, fees = random_case(rng, allow_empty=False)
    cf = mids - np.cumsum(sizes) * 1e-5 * s                                                       # a counterfactual path without the order's impact
    r = at.implementation_shortfall(at.ParentOrder(s, Q, Pd, Pa, Pe, fees), sizes, prices, mids, cf)
    sp = r["market_move_split"]
    assert abs(sp["gap"]) < 1e-9 and sp["market_drift"] + sp["own_impact"] == pytest.approx(r["parts"]["market_move"], rel=1e-10, abs=1e-9)
    with pytest.raises(ValueError):
        at.implementation_shortfall(at.ParentOrder(s, Q, Pd, Pa, Pe, fees), sizes, prices, mids, cf[:-1])
    # the hand example of the docs: buy 100 decided at 100, arrives at 101, fills 40 @ 102 (mid 101.5) and 30 @ 103 (mid 102.5), end 104, fees 2
    o = at.ParentOrder(1, 100.0, 100.0, 101.0, 104.0, 2.0)
    h = at.implementation_shortfall(o, [40, 30], [102.0, 103.0], [101.5, 102.5])
    assert h["parts"]["delay"] == pytest.approx(70 * 1.0)
    assert h["parts"]["market_move"] == pytest.approx(40 * 0.5 + 30 * 1.5)
    assert h["parts"]["execution"] == pytest.approx(40 * 0.5 + 30 * 0.5)
    assert h["parts"]["opportunity"] == pytest.approx(30 * 4.0)
    assert h["total"] == pytest.approx(40 * 2 + 30 * 3 + 30 * 4 + 2) and h["total"] == pytest.approx(sum(h["parts"].values()))


def test_shortfall_sign_conventions_sell_side_and_inputs():
    # a sell filled below the decision price costs money; positive total = cost
    o = at.ParentOrder(-1, 100.0, 50.0, 50.0, 50.0, 0.0)
    r = at.implementation_shortfall(o, [100.0], [49.0], [49.5])
    assert r["total"] == pytest.approx(100.0)                         # 100 shares x 1.0 worse
    r = at.implementation_shortfall(o, [100.0], [51.0], [50.5])
    assert r["total"] == pytest.approx(-100.0)                        # price improvement is a negative cost
    for bad in (dict(side=0), dict(quantity=0), dict(quantity=-5), dict(decision_price=0), dict(arrival_price=float("nan")), dict(end_price=float("inf")), dict(fees=-1)):
        kw = dict(side=1, quantity=10.0, decision_price=10.0, arrival_price=10.0, end_price=10.0, fees=0.0)
        kw.update(bad)
        with pytest.raises(ValueError):
            at.ParentOrder(**kw)
    o = at.ParentOrder(1, 10.0, 10.0, 10.0, 10.0)
    with pytest.raises(ValueError):
        at.implementation_shortfall(o, [6.0, 6.0], [10, 10], [10, 10])           # fills exceed the intended quantity
    with pytest.raises(ValueError):
        at.implementation_shortfall(o, [-1.0], [10], [10])
    with pytest.raises(ValueError):
        at.implementation_shortfall(o, [1.0], [float("nan")], [10])
    with pytest.raises(ValueError):
        at.implementation_shortfall(o, [1.0, 1.0], [10], [10])


def test_spread_decomposition_effective_equals_realised_plus_impact_for_buys_and_sells():
    rng = np.random.default_rng(3)
    m0 = 100 + rng.normal(0, 1, 500)
    side = rng.choice([1, -1], 500)
    price = m0 + side * rng.uniform(0, 0.1, 500)
    m1 = m0 + rng.normal(0, 0.2, 500)
    d = at.spread_decomposition(side, price, m0, m1)
    assert np.allclose(d["effective"], d["realised"] + d["impact"], atol=1e-12) and d["gap"] < 1e-12
    assert np.allclose(d["effective"], side * (price - m0))
    # a buyer who pays 0.05 above the mid when the mid then rises 0.03: realised 0.02 (what the maker kept), impact 0.03
    d = at.spread_decomposition(1, 100.05, 100.0, 100.03)
    assert d["effective"][0] == pytest.approx(0.05) and d["realised"][0] == pytest.approx(0.02) and d["impact"][0] == pytest.approx(0.03)


def test_slippage_helpers_by_hand():
    assert at.fixed_slippage_price(100.0, 10.0, 1) == pytest.approx(100.10) and at.fixed_slippage_price(100.0, 10.0, -1) == pytest.approx(99.90)
    for kw in (dict(mid=0, bps=1, side=1), dict(mid=1, bps=-1, side=1), dict(mid=1, bps=float("nan"), side=1), dict(mid=1, bps=1, side=0)):
        with pytest.raises(ValueError):
            at.fixed_slippage_price(**kw)
    b = at.benchmark_slippage(1, [10, 30], [100.0, 101.0], 100.0)
    assert b["average_fill_price"] == pytest.approx(100.75) and b["bps"] == pytest.approx(75.0)
    assert at.benchmark_slippage(-1, [10], [99.0], 100.0)["bps"] == pytest.approx(100.0)       # selling below the benchmark is a positive cost
    d = at.delay_slippage(0.02, 0.5, 4.0, 1)
    assert d["expected"] == pytest.approx(0.08) and d["std"] == pytest.approx(1.0)
    assert at.delay_slippage(0.02, 0.5, 4.0, -1)["expected"] == pytest.approx(-0.08)
    assert at.interval_vwap([10, 20], [1, 3]) == pytest.approx(17.5)


# ---------------------------------------------------------------------------------------------------------------------------------- participation
def ref_pov(Q, v, rate, lot, share, max_adv_share, adv, basis):
    mult = rate / (1 - rate) if share == "total" else rate
    basis_v = list(v) if basis == "concurrent" else [0.0] + list(v[:-1])
    session = math.floor(round(max_adv_share * adv / lot, 9)) * lot if max_adv_share is not None else math.inf
    out, done, rem = [], 0.0, Q
    for x in basis_v:
        cap = math.floor(round(mult * x / lot, 9)) * lot
        take = min(cap, session - done, math.floor(round(rem / lot, 9)) * lot)
        take = max(take, 0.0)
        out.append(take)
        done += take
        rem -= take
    return np.array(out), rem


@pytest.mark.parametrize("seed", range(10))
def test_participation_schedule_equals_naive_loop_and_respects_every_limit(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 40))
    v = rng.integers(0, 5000, n).astype(float)
    rate = float(rng.choice([0.01, 0.05, 0.1, 0.25, 0.5]))
    lot = float(rng.choice([1, 10, 100]))
    share = str(rng.choice(["total", "others"]))
    basis = str(rng.choice(["concurrent", "prior"]))
    adv = float(rng.integers(1000, 20000)) if rng.random() < 0.6 else None
    mas = float(rng.choice([0.01, 0.05, 0.2])) if adv is not None else None
    Q = float(rng.integers(100, 30000))
    r = pt.pov_schedule(Q, v, rate, lot, share, mas, adv, basis)
    want, rem = ref_pov(Q, v, rate, lot, share, mas, adv, basis)
    assert np.allclose(r.children, want)
    assert r.unfilled == pytest.approx(max(rem, 0.0))
    assert r.children.sum() + r.unfilled == pytest.approx(Q)                       # partial fills sum: nothing is lost or invented
    assert np.all(np.mod(r.children / lot + 1e-9, 1.0) < 1e-6 + 1e-9)               # whole lots
    basis_v = v if basis == "concurrent" else np.r_[0.0, v[:-1]]
    for c, x in zip(r.children, basis_v):
        if share == "total":
            assert c <= rate / (1 - rate) * x + 1e-9                               # our share of the total volume (ours included) is at most `rate`
            if c > 0:
                assert c / (c + x) <= rate + 1e-12
        else:
            assert c <= rate * x + 1e-9
    if mas is not None:
        assert r.children.sum() <= mas * adv + 1e-9
    assert np.all(r.children >= 0) and r.children.sum() <= Q + 1e-9


def test_participation_prior_basis_and_point_in_time_rewrite_of_the_future():
    rng = np.random.default_rng(1)
    v = rng.integers(100, 5000, 30).astype(float)
    for basis in ("prior", "concurrent"):
        base = pt.pov_schedule(5000.0, v, 0.1, 1.0, "total", None, None, basis)
        for cut in (5, 12, 20):
            v2 = v.copy()
            v2[cut + 1:] = rng.integers(0, 100000, len(v) - cut - 1)                  # rewrite everything AFTER interval `cut`
            alt = pt.pov_schedule(5000.0, v2, 0.1, 1.0, "total", None, None, basis)
            assert np.allclose(base.children[:cut + 1], alt.children[:cut + 1]), (basis, cut)
    # the 'prior' basis does not even use the interval's own volume
    v3 = v.copy()
    v3[7] = 1e9
    a = pt.pov_schedule(5000.0, v, 0.1, 1.0, "total", None, None, "prior")
    b = pt.pov_schedule(5000.0, v3, 0.1, 1.0, "total", None, None, "prior")
    assert np.allclose(a.children[:7 + 1], b.children[:7 + 1]) and a.children[7] == b.children[7]


def test_participation_binding_labels_and_completion():
    r = pt.pov_schedule(100.0, [1000, 1000, 1000], 0.1, 1.0, "others")
    assert list(r.children) == [100.0, 0.0, 0.0] and r.completed_at == 0 and r.unfilled == 0.0
    r = pt.pov_schedule(10_000.0, [100, 100, 100], 0.2, 1.0, "total", 0.5, 400.0)
    assert r.children.sum() <= 200.0 and r.unfilled == pytest.approx(10_000.0 - r.children.sum()) and r.completed_at is None
    assert r.binding[0] in ("rate", "volume_limit")
    for bad in (dict(quantity=0), dict(rate=0), dict(rate=1.5), dict(lot=0), dict(volumes=[-1.0]), dict(volumes=[float("nan")]), dict(share="x"), dict(basis="x"), dict(max_adv_share=0.1), dict(adv=10.0)):
        kw = dict(quantity=10.0, volumes=[10.0, 10.0], rate=0.1)
        kw.update(bad)
        with pytest.raises(ValueError):
            pt.pov_schedule(**kw)
    with pytest.raises(ValueError):
        pt.pov_schedule(10.0, [1.0], 1.0, 1.0, "total")                               # a 100% share of the total is impossible


# ---------------------------------------------------------------------------------------------------------------------------------- exchange rules
US = rl.TEMPLATES["us_equity_base"]


@pytest.mark.parametrize("price,on", [(10.01, True), (10.005, False), (0.9999, True), (0.99995, False), (1.00, True), (1.004, False), (123.45, True), (0.07, True), (0.1 + 0.2, False), (5.0, True)])
def test_rule_612_base_ticks_on_grid(price, on):
    assert rl.on_tick(price, US) is on
    # my own decimal test
    tick = Decimal("0.01") if Decimal(repr(price)) >= 1 else Decimal("0.0001")
    assert on == (Decimal(repr(price)) % tick == 0)


def test_rule_612_tick_in_force_at_the_boundary_and_rounding_directions():
    assert US.tick.tick(0.9999) == Decimal("0.0001") and US.tick.tick(1.0) == Decimal("0.01") and US.tick.tick(1000.0) == Decimal("0.01")
    assert rl.round_to_tick(10.126, US, "down") == 10.12 and rl.round_to_tick(10.126, US, "up") == 10.13 and rl.round_to_tick(10.126, US, "nearest") == 10.13
    assert rl.round_to_tick(10.12, US, "down") == 10.12 and rl.round_to_tick(10.12, US, "up") == 10.12                 # already on the grid
    assert rl.round_to_tick(0.99996, US, "up") == 1.0 and rl.round_to_tick(0.99996, US, "down") == 0.9999
    assert rl.round_to_tick(1.004, US, "down") == 1.0
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = float(np.round(rng.uniform(0.01, 300), int(rng.integers(3, 7))))
        for d in ("down", "up", "nearest"):
            x = rl.round_to_tick(p, US, d)
            assert rl.on_tick(x, US)
            assert (x <= p + 1e-12 if d == "down" else x >= p - 1e-12 if d == "up" else abs(x - p) <= float(US.tick.tick(p)) / 2 + 1e-12)
    for bad in (0, -1, float("nan"), float("inf"), True, "10", None):
        with pytest.raises(ValueError):
            rl.round_to_tick(bad, US)


def test_tick_table_validation():
    for t in ((), ((1, 0.01),), ((0, 0.01), (0, 0.02)), ((0, 0.01), (5, 0.005), (3, 0.02)), ((0, 0.0),), ((0, -0.01),)):
        with pytest.raises(ValueError):
            rl.TickRule(t)
    r = rl.ExchangeRules("x", rl.TickRule(((0, 0.05), (100, 0.1), (500, 0.5))))
    assert [float(r.tick.tick(p)) for p in (1, 99.95, 100, 499.9, 500, 9999)] == [0.05, 0.05, 0.1, 0.1, 0.5, 0.5]
    for kw in (dict(lot_size=0), dict(min_notional=-1), dict(band_pct=0), dict(band_pct=1.0), dict(band_action="x"), dict(short_sale="x"), dict(calendar="MARS")):
        with pytest.raises((ValueError, KeyError)):
            rl.ExchangeRules("x", rl.TickRule(((0, 0.01),)), **kw)


def test_band_limits_round_inward_and_order_checks():
    lo, hi = rl.band_limits(100.0, US)
    assert (lo, hi) == (90.0, 110.0)
    lo, hi = rl.band_limits(10.037, US)                                       # 9.0333, 11.0407 -> rounded inwards on the 0.01 grid
    assert (lo, hi) == (9.04, 11.04)
    assert rl.on_tick(lo, US) and rl.on_tick(hi, US) and lo > 10.037 * 0.9 and hi < 10.037 * 1.1
    c = rl.check_order(US, 1, 100, 100.0, "limit", ref_price=100.0)
    assert c.ok
    c = rl.check_order(US, 1, 100, 111.0, "limit", ref_price=100.0)
    assert not c.ok and c.rejections[0]["code"] == "BAND" and c.adjusted == {}
    c = rl.check_order(US, 1, 100, 100.004, "limit", ref_price=100.0)
    assert [r["code"] for r in c.rejections] == ["TICK"] and c.adjusted["price"] == 100.0                 # buy limit rounded DOWN
    c = rl.check_order(US, -1, 100, 100.004, "limit", ref_price=100.0, position=500)
    assert c.adjusted["price"] == 100.01                                                                       # sell limit rounded UP
    c = rl.check_order(US, 1, 100.5, 100.0, "limit", ref_price=100.0)
    assert c.rejections[0]["code"] == "LOT" and c.adjusted["quantity"] == 100.0
    c = rl.check_order(US, 1, 0.5, 100.0, "limit", ref_price=100.0)
    assert not c.ok and c.adjusted == {}                                                                        # rounds to zero: not adjustable
    clamp = rl.ExchangeRules("c", rl.TickRule(((0, 0.01),)), band_pct=0.1, band_action="clamp")
    c = rl.check_order(clamp, 1, 10, 120.0, "limit", ref_price=100.0)
    assert c.adjusted["price"] == 110.0 and not c.ok
    big = rl.ExchangeRules("m", rl.TickRule(((0, 0.01),)), max_order_size=1000, min_notional=5000.0)
    codes = [r["code"] for r in rl.check_order(big, 1, 2000, 10.0, "limit").rejections]
    assert "MAX_SIZE" in codes and "MIN_NOTIONAL" not in codes
    assert "MIN_NOTIONAL" in [r["code"] for r in rl.check_order(big, 1, 100, 1.0, "limit").rejections]


def test_short_sale_rules_and_session():
    ban = rl.TEMPLATES["tick_0_05_lot_100"]
    c = rl.check_order(ban, -1, 100, 100.0, "limit", ref_price=100.0, position=0)
    assert any(r["code"] == "SHORT_SALE" for r in c.rejections)
    assert not any(r["code"] == "SHORT_SALE" for r in rl.check_order(ban, -1, 100, 100.0, "limit", ref_price=100.0, position=100).rejections)         # selling what you own
    assert any(r["code"] == "SHORT_SALE" for r in rl.check_order(ban, -1, 200, 100.0, "limit", ref_price=100.0, position=100).rejections)              # 100 of it is a short
    # alternative uptick rule: restricted -> limit above the best bid only
    r = lambda **k: [x["code"] for x in rl.check_order(US, -1, 10, k.get("price", 50.0), k.get("type", "limit"), ref_price=50.0, position=0, short_restricted=True, best_bid=k.get("bid", 50.0)).rejections]   # noqa: E731
    assert r(price=50.01) == [] and r(price=50.0) == ["SHORT_SALE"] and r(type="market") == ["SHORT_SALE"]
    assert rl.check_order(US, -1, 10, 50.0, "limit", ref_price=50.0, position=0, short_restricted=False, best_bid=50.0).ok
    # sessions of the US calendar: 2024-07-03 (a Wednesday) 09:30-16:00 New York = 13:30-20:00 UTC in summer
    assert rl.session_phase("2024-07-03 14:00", US) == "regular" and rl.session_phase("2024-07-03 13:29", US) == "closed" and rl.session_phase("2024-07-03 20:00", US) == "closed"
    assert rl.session_phase("2024-07-04 15:00", US) == "closed"                                         # Independence Day
    assert rl.session_phase("2024-07-06 15:00", US) == "closed"                                         # Saturday
    assert rl.session_phase("2024-01-02 14:35", US) == "regular" and rl.session_phase("2024-01-02 14:29", US) == "closed"                  # winter: 09:30 EST = 14:30 UTC
    crypto = rl.TEMPLATES["crypto_perp"]
    assert rl.session_phase("2024-07-06 03:00", crypto) == "regular"


def test_check_fills_finds_violations_of_a_backtest():
    fills = pd.DataFrame({"ts": pd.to_datetime(["2024-07-03 15:00", "2024-07-04 15:00", "2024-07-03 15:00", "2024-07-03 15:00"]), "quantity": [10.0, 10.0, 10.5, 10.0],
                          "price": [50.00, 50.0, 50.0, 50.005], "ref_price": [50.0, 50.0, 50.0, 50.0]})
    v = rl.check_fills(US, fills)
    got = sorted((int(r["index"]), r["code"]) for _, r in v.iterrows())
    assert got == [(1, "SESSION"), (2, "LOT"), (3, "TICK")]
    far = pd.DataFrame({"ts": pd.to_datetime(["2024-07-03 15:00"]), "quantity": [10.0], "price": [60.0], "ref_price": [50.0]})
    assert [r["code"] for _, r in rl.check_fills(US, far).iterrows()] == ["BAND"]
    assert len(rl.check_fills(US, fills.iloc[:0])) == 0


# ---------------------------------------------------------------------------------------------------------------------------------- settlement
@pytest.mark.parametrize("trade,lag_expected", [("2017-09-04", 3), ("2017-09-05", 2), ("2024-05-27", 2), ("2024-05-28", 1), ("2025-06-02", 1), ("2010-01-04", 3)])
def test_us_equity_cycle_effective_dates_verified_by_sec_sources(trade, lag_expected):
    assert st.settlement_lag("us_equity", trade) == lag_expected


def test_settlement_dates_by_calendar_arithmetic():
    # Friday + 1 -> Monday; Friday + 2 -> Tuesday; before Good Friday 2024 (29 March): Thursday + 1 -> Monday 1 April
    assert str(st.settlement_date("2024-05-31", 1, "US").date()) == "2024-06-03"
    assert str(st.settlement_date("2024-05-31", 2, "US").date()) == "2024-06-04"
    assert str(st.settlement_date("2024-03-28", 1, "US").date()) == "2024-04-01"
    assert str(st.settlement_date("2024-07-03", 1, "US").date()) == "2024-07-05"                       # July 4 skipped
    assert str(st.settlement_date("2024-06-18", 1, "US").date()) == "2024-06-20"                       # Juneteenth skipped (2024)
    assert str(st.settlement_date("2021-06-17", 1, "US").date()) == "2021-06-18"                       # Juneteenth not a market holiday before 2022
    assert str(st.settlement_date("2024-12-24", 1, "US").date()) == "2024-12-26"
    assert str(st.settlement_date("2024-06-01", 0, "US").date()) == "2024-06-03"                       # a Saturday trade date settles from the next business day
    assert str(st.settlement_date("2024-06-01", 1, "US").date()) == "2024-06-04"
    assert str(st.settlement_date("2024-06-01", 3, "24x7").date()) == "2024-06-04"
    for bad in (-1, 1.0, True, "1"):
        with pytest.raises(ValueError):
            st.settlement_date("2024-06-03", bad)


@pytest.mark.xfail(strict=True, reason="DEFECT ST1 (low-medium; limitation only partly disclosed): settlement uses the NYSE-style TRADING calendar, but NSCC/DTC provide no settlement on Columbus Day and Veterans Day "
                   "(federal bank holidays on which the equity market is OPEN; DTCC important notices for 2025-10-13 and 2025-11-11 say so, found by search). A US equity trade on Friday 2024-10-11 at T+1 "
                   "therefore settles on Tuesday 2024-10-15 (Columbus Day Monday 14th is skipped), but the module returns Monday 2024-10-14. The docs list only one-off closures as missing; these are recurring and "
                   "systematic. (The rollover rule was inferred from 'no settlement services that day'; the exact notice for the rollover was not read.)")
@pytest.mark.parametrize("trade,expected", [("2024-10-11", "2024-10-15"), ("2024-11-08", "2024-11-12")])
def test_us_equity_settlement_skips_bank_holidays_when_the_market_is_open(trade, expected):
    assert str(st.settlement_date(trade, 1, "US").date()) == expected


def test_settled_plus_unsettled_equals_trade_date_cash_exactly_on_random_books():
    rng = np.random.default_rng(12)
    days = pd.bdate_range("2024-05-20", periods=40)
    for _ in range(30):
        b = st.SettlementBook("US")
        for _ in range(int(rng.integers(0, 25))):
            d = days[int(rng.integers(0, len(days)))]
            b.add(d, str(rng.choice(["USD", "EUR"])), float(rng.normal(0, 1e5)), st.settlement_lag("us_equity", d))
        for on in days[::4]:
            for ccy in ("USD", "EUR", None):
                assert b.settled_cash(on, ccy) + b.unsettled(on, ccy) == pytest.approx(b.cash_trade_date(on, ccy), abs=1e-6)
            rep = b.report(on)
            assert rep["identity_gap"] < 1e-6
        # independent: settled = sum of trades with settle date <= on
        on = days[20]
        want = sum(t["amount"] for t in b.trades if t["currency"] == "USD" and t["trade_date"] <= on and t["settle_date"] <= on)
        assert b.settled_cash(on, "USD") == pytest.approx(want, abs=1e-9)
        assert all(t["settle_date"] >= t["trade_date"] for t in b.trades)


def test_cash_account_buying_power_by_hand():
    b = st.SettlementBook("US")
    b.add("2024-06-03", "USD", +10_000.0, 1, "sale")                  # settles 06-04
    b.add("2024-06-03", "USD", -4_000.0, 1, "buy")
    on = "2024-06-03"
    bp = st.cash_account_buying_power(b, on, "USD", opening_settled=1_000.0)
    assert bp["settled_cash"] == 1_000.0 and bp["committed_to_settling_purchases"] == 4_000.0 and bp["available_to_buy"] == 0.0 and bp["unsettled_sale_proceeds_not_spendable"] == 10_000.0
    bp = st.cash_account_buying_power(b, "2024-06-04", "USD", opening_settled=1_000.0)
    assert bp["settled_cash"] == pytest.approx(1_000.0 + 10_000.0 - 4_000.0) and bp["available_to_buy"] == pytest.approx(7_000.0)
