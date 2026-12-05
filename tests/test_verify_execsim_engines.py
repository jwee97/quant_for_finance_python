"""Independent verification of the three backtesting engines against each other and of the accounting identities (S19.0.01, .02, .03, .10, .11).

The books, seeds and weight tables below are the verifier's own (different universe size, gross exposure and rebalancing pattern from ``scenarios.engine_equivalence``). Nothing here calls the implementer's
scenario functions for its expectations: every reference is recomputed from the fills or from first principles.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from src.backtest.costs import LinearCostModel
from src.backtest.engine import BacktestEngine
from src.engine import CommissionModel, CostSchedule, Engine, EngineConfig, FinancingModel, Schedule, SpreadModel, Strategy, Target
from src.instruments import Instrument, InstrumentRegistry
from src.marketdata import events_from_prices
from src.ml import execution as ex
from src.ml import realism as rz

warnings.filterwarnings("ignore")


def make_world(seed, n=70, k=4, gross=1.0, every=1, long_only=False, warm=6, normalise=False):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-03-01", periods=n)
    cols = [f"S{i}" for i in range(k)]
    px = pd.DataFrame({c: 50.0 * np.exp(np.cumsum(rng.normal(0.0002, rng.uniform(0.008, 0.03), n))) for c in cols}, index=idx)
    raw = rng.normal(0.0, 1.0, (n, k))
    if long_only:
        raw = np.abs(raw)
    w = pd.DataFrame(raw, index=idx, columns=cols)
    if not long_only:
        w = w.sub(w.mean(axis=1), axis=0)
    # fixed scale (a per-day gross normalisation makes the single long/short name of a small book repeat its +-gross/2 weight day after day, which is the defect E1 below)
    w = w.div(w.abs().sum(axis=1), axis=0) * gross if normalise else w * (gross / (0.8 * k))
    if every > 1:                                                              # decisions every `every` days, held in between (the targets are re-asserted daily)
        keep = np.arange(n) % every == 0
        w = w.where(pd.Series(keep, index=idx), np.nan).ffill()
    w.iloc[:warm] = np.nan
    return idx, px, w


def run_three(seed, cost_bps=0.0, **kw):
    idx, px, w = make_world(seed, **kw)
    lot = 1e-6
    reg = InstrumentRegistry([Instrument(instrument_id=i, asset_class="equity", instrument_type="equity", currency="USD", calendar="WEEKDAY", lot_size=lot) for i in px.columns])
    wt = w

    class Follow(Strategy):
        name = "follow"
        schedule = Schedule("daily", "16:30", 4, "WEEKDAY")

        def on_schedule(self, ctx):
            d = pd.Timestamp(ctx.ts).normalize()
            if d in wt.index and wt.loc[d].notna().all():
                ctx.set_targets([Target(i, weight=float(wt.loc[d, i])) for i in wt.columns])

    cap = 1e9
    costs = CostSchedule().set("equity", commission=CommissionModel(bps=cost_bps), spread=SpreadModel(fallback_bps=0.0, min_half_ticks=0.0))
    cfg = EngineConfig(start=idx[0], end=idx[-1] + pd.Timedelta(hours=23, minutes=59), initial_cash={"USD": cap})
    event = Engine(reg, events_from_prices(px, "bar", "16:00"), [Follow()], cfg, costs, FinancingModel(borrow_spread=0.0)).run()
    eq = event.equity_curve.copy()
    eq.index = pd.DatetimeIndex(eq.index).normalize()
    eq = eq.groupby(level=0).last()
    base = dict(capital=cap, delay=1, lot=lot, max_participation=None, commission_bps=cost_bps, half_spread_bps=0.0, slippage_bps=0.0, impact=rz.ImpactSpec(coefficient=0.0), min_trade_weight=0.0,
                cash_rate=0.0, financing_spread=0.0)
    at_dec = ex.execute_weights(w, px, ex.ExecutionSpec(**base, sizing="decision_close"))
    at_fill = ex.execute_weights(w, px, ex.ExecutionSpec(**base, sizing="fill_time"))
    vec = BacktestEngine(signal_lag=1, rebalance="daily", weight_drift=True, annualisation=252, min_assets=1, cost_model=LinearCostModel(cost_bps=cost_bps), target_vol=None).run(
        w.fillna(0.0), px.pct_change(), "ref", None, apply_vol_target=False)
    return idx, px, w, event, eq, at_dec, at_fill, vec


# the verifier's own books: (seed, kwargs)
BOOKS = [(101, dict(gross=1.0)), (102, dict(gross=1.8, k=5)), (103, dict(long_only=True, gross=1.0, k=3)), (106, dict(gross=1.0, k=8, n=100)),
         (104, dict(gross=1.2, every=3, k=4)), (105, dict(gross=0.6, every=5, k=6, n=90)), (107, dict(gross=2.5, k=3, n=50, normalise=True))]
REPEATED = {104, 105, 107}                                                          # tables whose consecutive rows repeat (a held signal re-asserted daily)


@pytest.fixture(scope="module", params=BOOKS, ids=[f"seed{b[0]}" for b in BOOKS])
def world(request):
    seed, kw = request.param
    return seed, kw, run_three(seed, 0.0, **kw)


def test_frictionless_engines_agree_to_rounding(world):
    seed, kw, (idx, px, w, event, eq, at_dec, at_fill, vec) = world
    warm = 6
    days = idx[warm + 3:]
    g_vec = float((at_fill.returns.reindex(days) - vec.net_returns.reindex(days)).abs().max())
    g_evt = float((eq.pct_change().reindex(days) - at_dec.returns.reindex(days)).abs().max())
    print(f"seed {seed}: vectorised vs adapter(fill-time) {g_vec:.2e}; event vs adapter(decision) {g_evt:.2e}")
    if seed not in REPEATED:
        assert g_vec < 5e-14
    assert g_evt < 5e-14                                                      # the event engine and the adapter (sizing at the decision) agree even on repeated rows


@pytest.mark.xfail(strict=True, reason="DEFECT E1 (low-medium): with sizing='fill_time' the adapter decides whether to submit an order by comparing the target with the position at the DECISION close; when the table row repeats and the "
                   "position was just sized at that same close the gap is exactly 0, no order is sent, and the book is not re-balanced back to target at the next fill (the vectorised engine with rebalance='daily' does). "
                   "The documented equivalence 'adapter (sizing at the fill) = vectorised engine' therefore holds only for tables whose consecutive rows differ: 6e-4 of a daily return on a held-signal table (seed 104).")
@pytest.mark.parametrize("seed", sorted(REPEATED))
def test_equivalence_with_vectorised_engine_also_for_repeated_target_rows(seed):
    kw = dict(BOOKS)[seed]
    idx, px, w, event, eq, at_dec, at_fill, vec = run_three(seed, 0.0, **kw)
    days = idx[9:]
    assert float((at_fill.returns.reindex(days) - vec.net_returns.reindex(days)).abs().max()) < 5e-14


def test_event_engine_equity_curve_is_independent_of_quoted_returns_by_construction(world):
    """Equity reproduced from the engine's own fills: capital - sum(q p) - fees + positions x closes equals the reported final equity."""
    seed, kw, (idx, px, w, event, eq, at_dec, at_fill, vec) = world
    f = event.fills.reset_index(drop=True)
    cash = 1e9 - float((f["quantity"] * f["price"]).sum()) - float(f["fee"].sum())
    pos = f.groupby("instrument_id")["quantity"].sum()
    value = float(sum(q * px[i].iloc[-1] for i, q in pos.items()))
    assert cash + value == pytest.approx(float(event.equity_curve.iloc[-1]), rel=1e-12)


def test_fill_prices_are_the_next_close_never_the_decision_close(world):
    """No look-ahead in the fill: each order of the adapter (delay 1) fills at the NEXT session's close, which is not the close that produced the decision."""
    seed, kw, (idx, px, w, event, eq, at_dec, at_fill, vec) = world
    f = at_dec.fills
    assert len(f) > 0
    for _, r in f.iterrows():
        pos = idx.get_loc(r["ts"])
        # zero frictions: the fill price is the close of the fill session; the decision close is the previous session's
        assert r["price"] == pytest.approx(px[r["instrument_id"]].iloc[pos], rel=1e-12)
        assert pos >= 1


def test_vectorised_engine_with_cost_differs_by_a_second_order_amount_only():
    idx, px, w, event, eq, at_dec, at_fill, vec = run_three(111, 5.0, gross=1.0)
    days = idx[9:]
    assert float((at_dec.returns.reindex(days) - eq.pct_change().reindex(days)).abs().max()) < 1e-10               # event engine = adapter(decision sizing) with a cost
    gap = float((at_fill.returns.reindex(days) - vec.net_returns.reindex(days)).abs().max())
    assert 0 < gap < 6e-5                                                                                          # documented: cost x turnover x the day's return


def test_signal_lag_is_applied_exactly_once():
    """A decision dated t (the close of t) is filled at the close of t+1 and earns the return of t+2, in the vectorised engine (lag 1) and in the adapter (delay 1), whatever the row: derived by hand."""
    idx, px, w, event, eq, at_dec, at_fill, vec = run_three(120, 0.0, gross=1.0)
    rets = px.pct_change()
    p = idx.get_loc(w.dropna().index[0])
    for q in range(p + 2, p + 12):
        hand = float((w.iloc[q - 2] * rets.iloc[q]).sum())
        # equity-relative return of the book held over q: shares sized at the close of q-1 from the decision of q-2 (frictionless, rebalanced daily)
        assert vec.net_returns.loc[idx[q]] == pytest.approx(hand, abs=1e-12), q
        assert at_fill.returns.iloc[q] == pytest.approx(hand, abs=1e-12), q
    assert abs(at_fill.returns.iloc[p + 1]) < 1e-15 and abs(vec.net_returns.reindex([idx[p + 1]]).fillna(0.0).iloc[0]) < 1e-15


# ---------------------------------------------------------------------------------------------------------------------------------- the adapter with frictions: accounting identities
def adapter_world(seed, n=60, k=4, rate=0.05, lot=1, with_borrow=None, closed=None):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    cols = [f"T{i}" for i in range(k)]
    px = pd.DataFrame({c: 80.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.015, n))) for c in cols}, index=idx)
    vol = pd.DataFrame(rng.integers(50_000, 600_000, (n, k)).astype(float), index=idx, columns=cols)
    w = pd.DataFrame(rng.normal(0, 0.5, (n, k)), index=idx, columns=cols)
    w = w.sub(w.mean(axis=1), axis=0)
    w.iloc[:3] = np.nan
    return idx, cols, px, vol, w


@pytest.mark.parametrize("seed,rate,lot", [(1, 0.05, 1), (2, 0.02, 10), (3, 0.2, 1), (4, 0.01, 100), (5, None, 1)])
def test_adapter_accounting_and_limits(seed, rate, lot):
    idx, cols, px, vol, w = adapter_world(seed)
    spec = ex.ExecutionSpec(capital=2e6, max_participation=rate, lot=lot, adv_window=10, cash_rate=0.0, financing_spread=0.0)
    r = ex.execute_weights(w, px, spec, volume=vol)
    f = r.fills
    assert len(f) > 0
    # (1) independent cash and equity: capital - sum q p - fees + positions
    cash = 2e6 - float((f["quantity"] * f["price"]).sum()) - float(f["fee"].sum())
    val = float((r.shares.iloc[-1] * px.iloc[-1]).sum())
    borrow = float(r.costs.get("borrow", 0.0)) + float(r.costs.get("financing", 0.0))
    assert cash + val - borrow == pytest.approx(float(r.equity.iloc[-1]), rel=1e-10)
    # (2) holdings = cumulative fills
    cs = f.pivot_table(index="ts", columns="instrument_id", values="quantity", aggfunc="sum").reindex(idx).fillna(0.0).cumsum().reindex(columns=cols).fillna(0.0)
    assert float((cs - r.shares[cols]).abs().max().max()) < 1e-9
    # (3) lots
    assert np.all(np.abs(np.mod(f["quantity"].abs() / lot + 1e-9, 1.0)) < 1e-6 + 1e-9)
    # (4) participation cap against the prior average volume (ADV known before the fill session)
    if rate is not None:
        adv = vol.rolling(10).mean().shift(1)
        for _, row in f.iterrows():
            assert abs(row["quantity"]) <= rate * adv.loc[row["ts"], row["instrument_id"]] + 1e-9
    # (5) orders: filled never exceeds the quantity, same sign, and fill rows add up to the order's filled
    o = r.orders
    assert (o["filled"].abs() <= o["quantity"].abs() + 1e-9).all()
    by_order = f.groupby("order_id")["quantity"].sum()
    for _, row in o.iterrows():
        assert by_order.get(row["order_id"], 0.0) == pytest.approx(row["filled"], abs=1e-9)
    assert (o["state"].isin(["filled", "partial", "cancelled", "expired", "rejected", "pending"])).all()
    assert r.reconciliation["reconciled"]


def test_adapter_prior_volume_only_no_peeking_at_fill_day_volume():
    """Rewrite the volume of the fill sessions to something huge and tiny: the orders (quantities) of earlier sessions are unchanged because the cap uses the prior average."""
    idx, cols, px, vol, w = adapter_world(7)
    spec = ex.ExecutionSpec(capital=2e6, max_participation=0.05, lot=1, adv_window=10)
    base = ex.execute_weights(w, px, spec, volume=vol)
    cut = idx[40]
    vol2 = vol.copy()
    vol2.loc[idx > cut] = vol2.loc[idx > cut] * 1000.0
    alt = ex.execute_weights(w, px, spec, volume=vol2)
    a = base.fills[base.fills["ts"] <= cut].reset_index(drop=True)
    b = alt.fills[alt.fills["ts"] <= cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[["ts", "instrument_id", "quantity", "price"]], b[["ts", "instrument_id", "quantity", "price"]])


def test_adapter_future_prices_do_not_change_earlier_fills():
    idx, cols, px, vol, w = adapter_world(8)
    spec = ex.ExecutionSpec(capital=2e6, max_participation=0.05, lot=1, adv_window=10)
    base = ex.execute_weights(w, px, spec, volume=vol)
    cut = idx[35]
    px2, w2 = px.copy(), w.copy()
    px2.loc[idx > cut] = px2.loc[idx > cut] * np.random.default_rng(1).uniform(0.5, 2.0, (int((idx > cut).sum()), len(cols)))
    w2.loc[idx > cut] = np.random.default_rng(2).normal(0, 1, (int((idx > cut).sum()), len(cols)))
    alt = ex.execute_weights(w2, px2, spec, volume=vol)
    # the order decided at cut fills at cut+1, which uses px2 at cut+1: compare strictly fills before that session
    lim = idx[idx.get_loc(cut) + 1]
    a = base.fills[base.fills["ts"] < lim].reset_index(drop=True)
    b = alt.fills[alt.fills["ts"] < lim].reset_index(drop=True)
    pd.testing.assert_frame_equal(a[["ts", "instrument_id", "quantity", "price", "fee"]], b[["ts", "instrument_id", "quantity", "price", "fee"]])
    pd.testing.assert_series_equal(base.equity.loc[:cut], alt.equity.loc[:cut])


def test_without_volume_the_adapter_trades_unlimited_but_says_so_and_the_audit_is_simplified():
    """Documented behaviour (not a defect): volume=None switches the cap off. The result must carry the limitation, and the audit of the same settings must refuse a realism claim."""
    idx, cols, px, vol, w = adapter_world(9)
    spec = ex.ExecutionSpec(capital=2e6, max_participation=0.05, lot=1, adv_window=10)
    r = ex.execute_weights(w, px, spec, volume=None)
    assert any("participation limits and impact were not applied" in s for s in r.limitations)
    assert asm_from_spec(spec, has_volume=False).claim_level == "simplified"
    # with a volume table whose ADV is NaN on some asset the trade is blocked (missing liquidity is not infinite capacity)
    vol2 = vol.copy()
    vol2[cols[0]] = np.nan
    r2 = ex.execute_weights(w, px, spec, volume=vol2)
    assert float(r2.fills[r2.fills["instrument_id"] == cols[0]]["quantity"].abs().sum()) == 0.0


def asm_from_spec(spec, **kw):
    from src.execution_sim import assumptions as asm

    return asm.from_execution_spec(spec, **kw)


def test_fill_with_limits_closed_form_and_float_lots():
    """Independent reference: floor(min(|q|, rate*ADV)/lot)*lot, including the 0.3/0.1 float trap."""
    rng = np.random.default_rng(0)
    for _ in range(500):
        q = float(rng.integers(-5000, 5000))
        adv = float(rng.integers(1, 100000))
        rate = float(rng.choice([0.01, 0.05, 0.1, 0.3, 0.07]))
        lot = int(rng.choice([1, 5, 10, 100]))
        out = rz.fill_with_limits(q, adv, rate, lot)
        want = np.sign(q) * np.floor(round(min(abs(q), rate * adv) / lot, 9)) * lot
        assert out["filled"] == pytest.approx(want, abs=1e-9)
        assert abs(out["filled"]) <= abs(q) and abs(out["filled"]) <= rate * adv + 1e-9
        assert out["filled"] + out["remaining"] == pytest.approx(q, abs=1e-9)
    assert rz.fill_with_limits(100.0, float("nan"), 0.1)["filled"] == 0.0
    assert rz.fill_with_limits(100.0, 0.0, 0.1)["filled"] == 0.0
    assert rz.fill_with_limits(100.0, 10.0, 0.3, 1)["filled"] == 3.0                    # 0.3 * 10 = 3.0000000000000004 or 2.9999999999999996: three whole shares


# ---------------------------------------------------------------------------------------------------------------------------------- the legal-transition tables
def test_ml_order_book_illegal_transitions_are_refused():
    ob = rz.OrderBook()
    o = ob.submit("A", 100.0, "2024-01-02")
    ob.fill(o.order_id, "f1", 40.0, "2024-01-03")
    assert o.state == "partial"
    with pytest.raises(rz.OrderError):
        ob.fill(o.order_id, "f2", 70.0, "2024-01-04")                       # more than the remaining 60
    with pytest.raises(rz.OrderError):
        ob.fill(o.order_id, "f3", -10.0, "2024-01-04")                      # wrong side
    ob.fill(o.order_id, "f1", 40.0, "2024-01-03")                           # an idempotent retry is a no-op
    assert o.filled == 40.0
    ob.fill(o.order_id, "f4", 60.0, "2024-01-04")
    assert o.state == "filled"
    for fn in (lambda: ob.cancel(o.order_id, "2024-01-05"), lambda: ob.reject(o.order_id, "2024-01-05", "x"), lambda: ob.fill(o.order_id, "f5", 1.0, "2024-01-05")):
        with pytest.raises(rz.OrderError):
            fn()
    with pytest.raises(rz.OrderError):
        ob.submit("A", 0.0, "2024-01-02")
    with pytest.raises(rz.OrderError):
        ob.submit("A", float("nan"), "2024-01-02")
    o2 = ob.submit("B", -50.0, "2024-01-02")
    ob.cancel(o2.order_id, "2024-01-03")
    with pytest.raises(rz.OrderError):
        ob.fill(o2.order_id, "g1", -10.0, "2024-01-04")                     # a cancelled order cannot fill


def test_ml_order_book_partial_fills_sum_and_filled_when_complete():
    ob = rz.OrderBook()
    rng = np.random.default_rng(3)
    for _ in range(50):
        q = float(rng.integers(10, 1000)) * float(rng.choice([-1, 1]))
        o = ob.submit("A", q, "2024-01-02")
        left = abs(q)
        k = 0
        while left > 0:
            part = float(min(left, rng.integers(1, 300)))
            ob.fill(o.order_id, f"{o.order_id}-{k}", np.sign(q) * part, "2024-01-03")
            left -= part
            k += 1
        assert o.state == "filled" and o.filled == q
