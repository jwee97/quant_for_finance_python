"""Benchmark scenarios for the platform's existing accounting and lifecycle components (S19.0.01, .03, .12-.23).

Most of section 19 already exists in the platform (the event engine ``src/engine``, the ledger ``src/ledger``, the realistic adapter ``src/ml/execution.py`` with ``src/ml/realism.py``, the research data layer).
What was missing was evidence: each scenario here RUNS the platform's own component on a small input that is SIMULATED (a generated price path or a hand-written book) and compares what it booked with
a closed form derived in the scenario from the inputs alone. Every comparison is a ``check`` with the expected value, the observed value and the tolerance; a check can fail (``tests/`` feed deliberately wrong
expectations and require a failure).

A scenario returns ``{"name", "row", "reuses", "assumptions", "checks", "ok", "series"}``. Nothing here is a calibration or an empirical finding: the inputs are made up, so a passing scenario says the
component does the arithmetic the formula says, not that the platform's parameters match any market.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts, MAX_COUNT

import math
import warnings

import numpy as np
import pandas as pd

from ..instruments import Instrument, InstrumentRegistry, build_chain, make_option
from ..ledger import CurrencyConverter, Fill, Ledger, MarginModel
from ..ledger.reconcile import reconcile
from src.utils.timeparse import as_datetime_index, as_timestamp

T0 = pd.Timestamp("2024-01-02 16:00")
DAY = pd.Timedelta(days=1)


def check(name: str, expected: float, observed: float, tol: float = 1e-9, relative: bool = True, note: str = "") -> dict:
    exp, obs = float(expected), float(observed)
    err = abs(exp - obs)
    scale = max(abs(exp), 1.0) if relative else 1.0
    return {"name": name, "expected": exp, "observed": obs, "abs_error": err, "tolerance": tol, "ok": bool(math.isfinite(err) and err <= tol * scale), "note": note}


def _result(name: str, row: str, reuses: list, assumptions: list, checks: list, series: dict | None = None, extra: dict | None = None) -> dict:
    return {"name": name, "row": row, "reuses": reuses, "assumptions": assumptions, "checks": checks, "ok": all(c["ok"] for c in checks), "series": series or {}, **(extra or {})}


def _stock(name="STK", ccy="USD", **kw) -> Instrument:
    return Instrument(instrument_id=name, asset_class="equity", instrument_type="equity", currency=ccy, **kw)


def _ledger(instruments, cash=1_000_000.0, pegs=None, ccy="USD") -> Ledger:
    reg = InstrumentRegistry()
    for i in instruments:
        reg.add(i)
    led = Ledger(reg, "USD", None, CurrencyConverter("USD", pegs), 1e-9)
    led.deposit(T0, ccy, cash)
    return led


def _gbm(n: int, p0: float, vol: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return p0 * np.exp(np.cumsum(np.r_[0.0, rng.normal(0.0, vol, n - 1)]))


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.12-14: borrow, short cost, financing
def short_carry(quantity: float = 1000.0, p0: float = 50.0, vol: float = 0.015, days: int = 60, borrow_fee: float = 0.02, deposit_rate: float = 0.03, seed: int = 0) -> dict:
    """Short ``quantity`` shares at day 0 and hold. Closed forms: the borrow fee of day t is ``q P_t fee / 365`` (on the position's market value); interest is earned on the cash the sale left
    (``cash_0 + q P_0`` plus the earlier interest less the earlier fees: the fees are paid from cash) at ``deposit_rate / 365`` a day; the equity at the end is ``capital + q (P_0 - P_T) + interest - borrow``."""
    capital = 1_000_000.0
    px = _gbm(days, p0, vol, seed)
    led = _ledger([_stock()], cash=capital)
    dt = 1.0 / 365.0
    led.apply_fill(T0, Fill(T0, "STK", -quantity, px[0]), mid=px[0])
    cash0 = capital + quantity * px[0]
    exp_borrow = exp_interest = 0.0
    cash_now = cash0
    for t in range(1, days):
        ts = T0 + t * DAY
        led.revalue(ts, {"STK": float(px[t])})
        led.accrue_interest(ts, dt, {"USD": deposit_rate})
        led.accrue_borrow(ts, dt, {"STK": borrow_fee}, {"STK": float(px[t])})
        interest = cash_now * deposit_rate * dt                                        # earned on the cash balance of the day, which carries the earlier interest and fees
        fee = quantity * px[t] * borrow_fee * dt
        cash_now += interest - fee
        exp_borrow += fee
        exp_interest += interest
    cats = led.pnl_by("category")
    equity_end = led.equity()
    checks = [check("borrow fees booked = sum of |short value| x fee x dt", exp_borrow, -cats.get("borrow", 0.0), 1e-9),
              check("interest on the sale proceeds and cash", exp_interest, cats.get("interest", 0.0), 1e-9),
              check("equity = capital + short P&L + interest - borrow", capital + quantity * (px[0] - px[-1]) + exp_interest - exp_borrow, equity_end, 1e-9),
              check("ledger reconciles (cash and equity identities)", 0.0, float(not reconcile(led).ok), 0.0, False)]
    return _result("short_carry", "S19.0.13 / S19.0.14", ["src/ledger/ledger.py accrue_borrow, accrue_interest"],
                   ["a price path simulated as a geometric random walk (seed given)", f"borrow fee {borrow_fee:.2%} a year and deposit rate {deposit_rate:.2%} are ASSUMED constants", "no recall, no rebate, daily accrual on actual/365"],
                   checks, {"price": px.tolist()}, {"borrow_total": exp_borrow, "interest_total": exp_interest})


def borrow_availability(available: float = 600.0, wanted: float = 1000.0, existing_short: float = 100.0, recall_after: int = 3, recalled: float = 400.0) -> dict:
    """The borrow book (``src/ml/realism.BorrowBook``): a new short is limited to ``available - existing short``; a recall reduces what may stay short; an unknown security is refused under strict validation."""
    from ..ml.realism import BorrowBook

    dates = pd.bdate_range("2024-01-02", periods=6)
    avail = pd.DataFrame({"STK": [available] * 6}, index=dates)
    book = BorrowBook(avail, recalls={"STK": [(dates[recall_after], recalled)]}, strict=True)
    allowed, why = book.allowed_short("STK", dates[0], existing_short, wanted)
    unknown, why_unknown = book.allowed_short("OTHER", dates[0], 0.0, 10.0)
    before, after = book.recalled("STK", dates[recall_after - 1]), book.recalled("STK", dates[recall_after])
    checks = [check("shares that can be shorted = availability - existing short (capped by the request)", min(wanted, max(available - existing_short, 0.0)), allowed, 0.0, False),
              check("an unknown security is refused under strict validation", 0.0, unknown, 0.0, False),
              check("no recall before its date", 0.0, before, 0.0, False), check("the recall is cumulative from its date", recalled, after, 0.0, False)]
    return _result("borrow_availability", "S19.0.12", ["src/ml/realism.py BorrowBook"], ["availability and recall are typed in: the platform ships no securities-lending data"], checks, extra={"reason": why, "reason_unknown": why_unknown})


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.15-16: margin and liquidation
@checked_counts(positive=('days',), whole=('days',), maximum={'days': 100000})
def margin_liquidation(leverage: float = 1.9, drift: float = -0.02, days: int = 30, initial: float = 0.5, maintenance: float = 0.25, capital: float = 1_000_000.0) -> dict:
    """The event engine on a book bought at ``leverage`` times equity with a percent margin (``initial``, ``maintenance`` of the notional) on a price that falls by ``drift`` a day.

    Closed form: with ``q`` shares bought at ``P_0`` for ``capital`` of equity, the account is below maintenance when ``capital + q (P - P_0) < m q P``, i.e. at ``P < P* = (q P_0 - capital) / (q (1 - m))``.
    The first margin call must be on the first close below ``P*``, and after the engine's forced sale the account must be back above maintenance."""
    from ..engine import CommissionModel, CostSchedule, Engine, EngineConfig, FinancingModel, Schedule, SpreadModel, Strategy, Target
    from ..marketdata import events_from_prices

    warnings.filterwarnings("ignore")
    idx = pd.bdate_range("2024-01-02", periods=days)
    px = pd.DataFrame({"X": 100.0 * np.exp(drift * np.arange(days))}, index=idx)
    inst = Instrument(instrument_id="X", asset_class="equity", instrument_type="equity", currency="USD", calendar="WEEKDAY", lot_size=1e-6, margin_type="percent", initial_margin=initial, maintenance_margin=maintenance)

    class Lever(Strategy):
        name = "lever"
        schedule = Schedule("daily", "16:30", 4, "WEEKDAY")

        def on_schedule(self, ctx):
            if as_timestamp(ctx.ts).normalize() == idx[0]:
                ctx.set_targets([Target("X", weight=leverage)])

    cfg = EngineConfig(start=idx[0], end=idx[-1] + pd.Timedelta(hours=23, minutes=59), initial_cash={"USD": capital})
    costs = CostSchedule().set("equity", commission=CommissionModel(bps=0.0), spread=SpreadModel(fallback_bps=0.0, min_half_ticks=0.0))
    eng = Engine(InstrumentRegistry([inst]), events_from_prices(px, "bar", "16:00"), [Lever()], cfg, costs, FinancingModel(borrow_spread=0.0))
    res = eng.run()
    fills = res.fills.reset_index(drop=True)
    buy = fills.iloc[0]
    q, p_fill = float(buy["quantity"]), float(buy["price"])
    p_star = (q * p_fill - capital) / (q * (1.0 - maintenance))
    below = px["X"][px["X"] < p_star]
    first_call = below.index[0] if len(below) else None
    liq = fills[fills["tags"].astype(str).str.contains("liquidation")]
    liq_day = as_timestamp(liq.iloc[0]["ts"]).normalize() if len(liq) else None
    state = eng.last_margin
    breach = first_call is not None
    checks = [check("margin calls recorded", float(breach), float(eng.diagnostics.get("margin_calls", 0) > 0), 0.0, False, f"P* = {p_star:.4f}"),
              check("forced sales recorded (a call and a sale happen if and only if a close is below P*)", float(breach), float(len(liq) > 0), 0.0, False)]
    if breach:
        checks += [check("the forced sale happens on the first close below P*", float(first_call.value), float(liq_day.value) if liq_day is not None else float("nan"), 0.0, False),
                   check("the account is back above maintenance after liquidation", 1.0, float(state.equity >= state.maintenance_margin), 0.0, False),
                   check("the forced sale reduces the position", 1.0, float(len(liq) > 0 and float(liq.iloc[0]["quantity"]) < 0), 0.0, False)]
    else:
        checks += [check("without a breach the account stays above maintenance on every close", 1.0, float(state.equity >= state.maintenance_margin), 0.0, False),
                   check("without a breach the position is never reduced (one fill: the purchase)", 1.0, float(len(fills) == 1), 0.0, False)]
    return _result("margin_liquidation", "S19.0.15 / S19.0.16", ["src/engine/engine.py + lifecycle.py check_margin/_liquidate", "src/ledger/margin.py MarginModel"],
                   ["a deterministic price path (exponential decline); percent margins are ASSUMED (a Reg T-style 50% / 25% of notional), not a broker schedule", "the engine sells half of the position per step at the mark plus a penalty (liquidation_penalty_bps, assumed)"],
                   checks, {"price": px["X"].tolist(), "equity": res.equity_curve.tolist()}, {"p_star": p_star, "first_call": str(first_call.date()) if first_call is not None else None,
                                                                                               "liquidation_fills": int(len(liq)), "margin_calls": int(eng.diagnostics.get("margin_calls", 0))})


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.17: funding
def perp_funding(rate: float = 0.0003, days: int = 8, seed: int = 1, quantity: float = 10.0) -> dict:
    """A perpetual's funding: with a positive rate longs pay shorts ``quantity x multiplier x mark x rate`` per interval (``src/ml/realism.funding_payment``). A long and a short of the same size pay and
    collect the same amount, and the ledger's funding entries equal the sum of the closed form."""
    from ..instruments import crypto_perp
    from ..ml.realism import funding_payment

    perp = crypto_perp("OKX", "BTC", "USDT")
    mark = _gbm(days, 100.0, 0.01, seed)
    out = {}
    for side, q in (("long", quantity), ("short", -quantity)):
        led = _ledger([perp], cash=1_000_000.0, pegs={"USDT": 1.0}, ccy="USDT")
        led.apply_fill(T0, Fill(T0, perp.instrument_id, q, float(mark[0])), mid=float(mark[0]))
        paid = 0.0
        for i in range(1, days):
            amt = funding_payment(q, float(mark[i - 1]), rate, perp.contract_multiplier)
            led.post_cashflow(T0 + i * DAY, "funding", perp.currency, amt, perp.instrument_id)
            paid += amt
        out[side] = (paid, led.pnl_by("category").get("funding", 0.0))
    exp_long = -quantity * perp.contract_multiplier * rate * float(mark[:days - 1].sum())
    checks = [check("a long pays when the rate is positive", exp_long, out["long"][1], 1e-12), check("a short collects the same amount", -exp_long, out["short"][1], 1e-12),
              check("closed form = ledger entries (long)", out["long"][0], out["long"][1], 1e-12)]
    return _result("perp_funding", "S19.0.17", ["src/ml/realism.py funding_payment", "src/ledger/ledger.py post_cashflow"], ["a constant funding rate per interval is ASSUMED; a venue's rate varies and has a schedule and a cap"], checks)


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.18: futures roll
def futures_roll(near_px: float = 4020.0, spread_pts: float = 45.0, contracts: float = 3.0, fee: float = 4.5, far_move: float = 10.0) -> dict:
    """Rolling a futures position: sell the near and buy the far at a calendar spread of ``spread_pts``. The spread is a difference between two contracts' prices, not a loss: equity changes only by the
    two fees, and afterwards the position earns the far contract's own move (``contracts x multiplier x move``). The roll DATES come from ``src/ml/realism.roll_events``."""
    from ..ml.realism import FuturesSpec, roll_events

    reg = InstrumentRegistry()
    reg.add_chain(build_chain("ES", "2024-01-01", "2024-12-31", months=(3, 6, 9, 12), multiplier=50.0, tick_size=0.25, initial_margin=12000.0, maintenance_margin=10000.0))
    led = Ledger(reg, "USD", None, CurrencyConverter("USD", None), 1e-9)
    led.deposit(T0, "USD", 1_000_000.0)
    near, far = (c.instrument_id for c in reg.chain("ES").contracts[:2])
    led.apply_fill(T0, Fill(T0, near, contracts, 4000.0), mid=4000.0)
    led.revalue(T0 + DAY, {near: near_px})
    e0 = led.equity()
    led.apply_fill(T0 + DAY, Fill(T0 + DAY, near, -contracts, near_px, fee=fee), mid=near_px)
    led.apply_fill(T0 + DAY, Fill(T0 + DAY, far, contracts, near_px + spread_pts, fee=fee), mid=near_px + spread_pts)
    e1 = led.equity()
    led.revalue(T0 + 2 * DAY, {far: near_px + spread_pts + far_move})
    e2 = led.equity()
    chain = [FuturesSpec("ESH", 50.0, 12000.0, 10000.0, "2024-03-15"), FuturesSpec("ESM", 50.0, 12000.0, 10000.0, "2024-06-21")]
    events = roll_events(chain, pd.bdate_range("2024-03-01", "2024-03-20"), roll_days=5)
    checks = [check("the calendar spread is not P&L: equity falls by the two fees only", -2 * fee, e1 - e0, 1e-9, True, "relative tolerance 1e-9 (floor 1): the difference of two ~1e6 equities carries rounding of ~1e-10"),
              check("afterwards the position earns the far contract's own move", contracts * 50.0 * far_move, e2 - e1, 1e-9),
              check("one roll between the two contracts in the window", 1.0, float(len(events)), 0.0, False),
              check("ledger reconciles", 0.0, float(not reconcile(led).ok), 0.0, False)]
    return _result("futures_roll", "S19.0.18", ["src/ledger", "src/instruments/futures.py build_chain", "src/ml/realism.py roll_events"], ["the roll rule (5 days before expiry) and the spread are ASSUMED inputs"], checks,
                   extra={"roll_dates": [str(e["date"].date()) for e in events]})


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.19: options expiry
def option_expiry(spot: float = 108.0, strike_itm: float = 100.0, strike_otm: float = 120.0, premium_itm: float = 5.0, premium_otm: float = 1.0, lots_itm: float = 2.0, lots_otm: float = 3.0) -> dict:
    """Cash settlement at expiry in the ledger: a long call pays ``max(S - K, 0) x multiplier`` and the position disappears; an out-of-the-money one expires worthless and loses its premium. The engine's
    exercise/assignment workflows (``src/engine/lifecycle.py``) are covered by ``tests/test_lifecycle.py``; this scenario checks only the ledger's settlement arithmetic."""
    itm = make_option("SPX", "2024-03-15", "call", strike_itm, multiplier=100.0)
    otm = make_option("SPX", "2024-03-15", "call", strike_otm, multiplier=100.0)
    led = _ledger([itm, otm])
    led.apply_fill(T0, Fill(T0, itm.instrument_id, lots_itm, premium_itm), mid=premium_itm)
    led.apply_fill(T0, Fill(T0, otm.instrument_id, lots_otm, premium_otm), mid=premium_otm)
    start = led.equity()
    led.close_position(T0 + 10 * DAY, itm.instrument_id, max(spot - strike_itm, 0.0), "lifecycle_settlement")
    led.close_position(T0 + 10 * DAY, otm.instrument_id, max(spot - strike_otm, 0.0), "lifecycle_settlement")
    want = start + lots_itm * 100.0 * (max(spot - strike_itm, 0.0) - premium_itm) + lots_otm * 100.0 * (max(spot - strike_otm, 0.0) - premium_otm)
    checks = [check("cash = start + intrinsic - premium for each leg", want, led.cash["USD"], 1e-12), check("equity equals cash after expiry", want, led.equity(), 1e-12),
              check("both positions are gone", 0.0, abs(led.quantity(itm.instrument_id)) + abs(led.quantity(otm.instrument_id)), 0.0, False), check("ledger reconciles", 0.0, float(not reconcile(led).ok), 0.0, False)]
    return _result("option_expiry", "S19.0.19", ["src/ledger/ledger.py close_position", "src/instruments/options.py"], ["cash-settled European calls; no early exercise, no assignment (not exercised here)"], checks)


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.21: corporate actions
@checked_counts(non_negative=('days',), maximum={'days': MAX_COUNT})
def corporate_actions(days: int = 40, split_day: int = 15, split_ratio: float = 2.0, div_day: int = 28, dividend: float = 0.8, vol: float = 0.01, seed: int = 3) -> dict:
    """A split and a cash dividend through the platform's ledger and its research adjustment. Closed forms: a split leaves equity unchanged on the ex-date; a dividend adds ``shares x amount`` of cash;
    reinvesting the dividend at the ex-date close makes the ledger's wealth ratio equal the backward-adjusted price ratio of ``research.datalayer.adjust_prices`` (the platform's total-return series)."""
    from ..ml.realism import CorporateAction, apply_action
    from ..research.datalayer import adjust_prices

    idx = pd.bdate_range("2024-01-02", periods=days)
    shape = _gbm(days, 100.0, vol, seed)                                           # the economic price path (before the split relabels it)
    unadj = pd.Series(shape, index=idx)
    unadj.iloc[split_day:] = unadj.iloc[split_day:] / split_ratio                   # the quoted price falls by the ratio at the split ex-date
    unadj.iloc[div_day:] = unadj.iloc[div_day:] - dividend   # and by the dividend at its ex-date
    led = _ledger([_stock()], cash=1_000_000.0)
    shares0 = 1000.0
    led.apply_fill(idx[0], Fill(idx[0], "STK", shares0, float(unadj.iloc[0])), mid=float(unadj.iloc[0]))
    actions = [CorporateAction("STK", "split", idx[split_day], {"ratio": split_ratio}), CorporateAction("STK", "dividend", idx[div_day], {"amount": dividend})]
    eq_before_split = eq_after_split = div_cash = shares_at_div = None
    for i, t in enumerate(idx):
        if i > 0:
            prev = float(unadj.iloc[i - 1])
            for a in actions:
                if a.ex_date == t and a.type == "split":
                    eq_before_split = led.equity()
                    apply_action(led, a, prev)
                    eq_after_split = led.equity()
                if a.ex_date == t and a.type == "dividend":
                    shares_at_div = led.quantity("STK")
                    cash_before = led.cash["USD"]
                    apply_action(led, a, prev)
                    div_cash = led.cash["USD"] - cash_before
                    px_ex = float(unadj.iloc[i])
                    led.revalue(t, {"STK": px_ex})
                    led.apply_fill(t, Fill(t, "STK", div_cash / px_ex, px_ex), mid=px_ex)          # reinvest the dividend at the ex-date close
        led.revalue(t, {"STK": float(unadj.iloc[i])})
    acts = pd.DataFrame({"ex_date": [idx[split_day], idx[div_day]], "kind": ["split", "dividend"], "value": [split_ratio, dividend]})
    adj = adjust_prices(unadj, acts)
    position_ratio = led.quantity("STK") * float(unadj.iloc[-1]) / (shares0 * float(unadj.iloc[0]))
    checks = [check("a split leaves equity unchanged", eq_before_split, eq_after_split, 1e-12),
              check("the dividend adds shares x amount of cash", shares_at_div * dividend, div_cash, 1e-12),
              check("reinvested position value ratio = adjusted-price ratio (research total return)", float(adj["adjusted"].iloc[-1] / adj["adjusted"].iloc[0]), position_ratio, 1e-9),
              check("ledger reconciles", 0.0, float(not reconcile(led).ok), 0.0, False)]
    return _result("corporate_actions", "S19.0.21", ["src/ml/realism.py apply_action", "src/research/datalayer.py adjust_prices", "src/ledger"], ["split and cash dividend only; the economic path is simulated; dividend reinvested at the ex-date close", "tax, withholding and the pay date (the cash arrives on the ex-date here) are not modelled"],
                   checks, {"unadjusted": unadj.tolist(), "adjusted": adj["adjusted"].tolist()})


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.23: multi-currency
def multi_currency(shares: float = 100.0, p0: float = 100.0, p1: float = 105.0, fx0: float = 1.10, fx1: float = 1.21, eur_cash: float = 10_000.0) -> dict:
    """A EUR stock held by a USD account: the base-currency P&L is the local gain at the NEW rate plus the translation of the opening EUR balance (``cash x (fx1 - fx0)``), and the base return is
    ``(1 + local return)(fx1 / fx0) - 1``. Both are closed forms; the ledger must book them in separate categories that add up."""
    led = _ledger([_stock("SAP", "EUR")], cash=0.0, pegs={"EUR": fx0})
    led.deposit(T0, "EUR", eur_cash)
    led.apply_fill(T0, Fill(T0, "SAP", shares, p0), mid=p0)
    start = led.equity()
    led.converter.set_pair("EUR", "USD", fx1)
    led.revalue(T0 + DAY, {"SAP": p1})
    cats = led.pnl_by("category")
    local = shares * (p1 - p0) * fx1
    translation = eur_cash * (fx1 - fx0)
    closed_return = (p1 / p0) * (fx1 / fx0) - 1.0 if abs(eur_cash - shares * p0) < 1e-9 else (start + local + translation) / start - 1.0
    checks = [check("local mark-to-market at the new rate", local, cats.get("mtm", 0.0), 1e-12, True, "0 when the price does not move: the ledger books no entry"), check("currency translation of the opening balance", translation, cats.get("fx_translation", 0.0), 1e-12, True, "0 when the rate does not move"),
              check("equity change = local + translation", local + translation, led.equity() - start, 1e-12), check("base return = (1 + local return)(fx1/fx0) - 1", closed_return, led.equity() / start - 1.0, 1e-12),
              check("ledger reconciles", 0.0, float(not reconcile(led).ok), 0.0, False)]
    return _result("multi_currency", "S19.0.23", ["src/ledger/currency.py CurrencyConverter", "src/ledger/ledger.py revalue (fx_translation)"], ["the two rates are typed in; a missing rate raises (tests/test_ml_execution_fixtures.py), a later rate is never used for an earlier fill"], checks)


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.01: the event engine against the vectorised engine
def _engine_gaps(n: int, seed: int, kind: str, cost_bps: float, hold: int) -> dict:
    """The platform's three backtesting engines on the SAME decisions with the frictions switched off (and, optionally, the same linear cost): the vectorised engine (``src/backtest/engine.py``, the
    authoritative research engine), the event-driven engine (``src/engine/engine.py``) and the realistic adapter (``src/ml/execution.py``). With sizing at the fill the adapter must equal the vectorised
    engine, with sizing at the decision the adapter must equal the event engine, each to rounding. The maximum absolute difference of daily returns is reported, never a tolerance chosen after the fact."""
    from ..backtest.costs import LinearCostModel
    from ..backtest.engine import BacktestEngine
    from ..engine import CommissionModel, CostSchedule, Engine, EngineConfig, FinancingModel, Schedule, SpreadModel, Strategy, Target
    from ..marketdata import events_from_prices
    from ..ml import execution as ex
    from ..ml import realism as rz

    warnings.filterwarnings("ignore")
    cap, lot, warm = 1e9, 1e-6, 5
    idx = pd.bdate_range("2024-01-02", periods=n)
    rng = np.random.default_rng(seed)
    px = pd.DataFrame({c: 100.0 * np.exp(np.cumsum(rng.normal(0.0003, s, n))) for c, s in (("AAA", 0.01), ("BBB", 0.015), ("CCC", 0.02))}, index=idx)
    if kind == "long_only":
        w = pd.DataFrame(rng.dirichlet(np.ones(3), size=n), index=idx, columns=px.columns)
    else:
        w = pd.DataFrame(rng.normal(0.0, 0.4, size=(n, 3)), index=idx, columns=px.columns)
        w = w.sub(w.mean(axis=1), axis=0)
    if hold > 1:                                                                        # a held signal re-asserted every row: the target repeats for `hold` rows
        w = w.iloc[(np.arange(n) // hold) * hold].set_axis(idx)
    w.iloc[:warm] = np.nan
    reg = InstrumentRegistry([Instrument(instrument_id=i, asset_class="equity", instrument_type="equity", currency="USD", calendar="WEEKDAY", lot_size=lot) for i in px.columns])

    class Follow(Strategy):
        name = "follow"
        schedule = Schedule("daily", "16:30", 4, "WEEKDAY")

        def on_schedule(self, ctx):
            day = as_timestamp(ctx.ts).normalize()
            if day in w.index and w.loc[day].notna().all():
                ctx.set_targets([Target(i, weight=float(w.loc[day, i])) for i in w.columns])

    costs = CostSchedule().set("equity", commission=CommissionModel(bps=cost_bps), spread=SpreadModel(fallback_bps=0.0, min_half_ticks=0.0))
    cfg = EngineConfig(start=idx[0], end=idx[-1] + pd.Timedelta(hours=23, minutes=59), initial_cash={"USD": cap})
    event = Engine(reg, events_from_prices(px, "bar", "16:00"), [Follow()], cfg, costs, FinancingModel(borrow_spread=0.0)).run()
    eq = event.equity_curve.copy()
    eq.index = as_datetime_index(eq.index).normalize()
    eq = eq.groupby(level=0).last()
    base = dict(capital=cap, delay=1, lot=lot, max_participation=None, commission_bps=cost_bps, half_spread_bps=0.0, slippage_bps=0.0, impact=rz.ImpactSpec(coefficient=0.0), min_trade_weight=0.0, cash_rate=0.0, financing_spread=0.0)
    at_decision = ex.execute_weights(w, px, ex.ExecutionSpec(**base, sizing="decision_close"))
    at_fill = ex.execute_weights(w, px, ex.ExecutionSpec(**base, sizing="fill_time"))
    vec = BacktestEngine(signal_lag=1, rebalance="daily", weight_drift=True, annualisation=252, min_assets=1, cost_model=LinearCostModel(cost_bps=cost_bps), target_vol=None).run(w.fillna(0.0), px.pct_change(), "ref", None, apply_vol_target=False)
    days = idx[warm + 3:]
    gap = lambda a, b: float((a.reindex(days) - b.reindex(days)).abs().max())          # noqa: E731
    g_vec = gap(at_fill.returns, vec.net_returns)
    g_evt = gap(eq.pct_change(), at_decision.returns)
    return {"hold": hold, "gap_vectorised_vs_adapter": g_vec, "gap_event_vs_adapter": g_evt, "reconciled": [bool(at_decision.reconciliation["reconciled"]), bool(event.reconciliation.ok)], "days": int(len(days))}


@checked_counts(non_negative=('hold',), whole=('hold',))
@checked_counts(positive=('n',), finite=('hold',), maximum={'n': MAX_COUNT, 'hold': MAX_COUNT})
def engine_equivalence(n: int = 60, seed: int = 3, kind: str = "long_short", cost_bps: float = 0.0, hold: int = 3) -> dict:
    """The platform's three backtesting engines on the SAME decisions with the frictions switched off (and, optionally, the same linear cost): the vectorised engine (``src/backtest/engine.py``, the
    authoritative research engine), the event-driven engine (``src/engine/engine.py``) and the realistic adapter (``src/ml/execution.py``). With sizing at the fill the adapter must equal the vectorised
    engine, with sizing at the decision the adapter must equal the event engine, each to rounding. Two target tables are run: one whose rows all differ and one whose rows repeat ``hold`` times (a held signal
    re-asserted every row: the vectorised engine re-balances such a book to its target every day, and so must the adapter). The maximum absolute difference of daily returns is reported, never a tolerance
    chosen after the fact."""
    runs = [_engine_gaps(n, seed, kind, cost_bps, 1)] + ([_engine_gaps(n, seed, kind, cost_bps, hold)] if hold > 1 else [])
    tol = 1e-12 if cost_bps == 0.0 else 5e-4                                          # a cost per dollar traded is charged on the day's equity in the ledger and on the previous close's in the vectorised engine: cost x turnover x the day's return
    tol_evt = 1e-12 if cost_bps == 0.0 else 1e-10
    checks = []
    for r in runs:
        tag = "rows all differ" if r["hold"] == 1 else f"rows repeat {r['hold']} times"
        checks += [check(f"adapter (sizing at the fill) = vectorised engine, {tag}: max |daily return difference|", 0.0, r["gap_vectorised_vs_adapter"], tol, False),
                   check(f"event engine = adapter (sizing at the decision), {tag}: max |daily return difference|", 0.0, r["gap_event_vs_adapter"], tol_evt, False),
                   check(f"the adapter's ledger reconciles, {tag}", 1.0, float(r["reconciled"][0]), 0.0, False), check(f"the event engine's ledger reconciles, {tag}", 1.0, float(r["reconciled"][1]), 0.0, False)]
    return _result("engine_equivalence", "S19.0.01", ["src/backtest/engine.py (authoritative vectorised engine)", "src/engine/engine.py (event-driven)", "src/ml/execution.py (realistic adapter)"],
                   ["simulated prices (geometric random walks, seed given); frictions off (cost 0) or the same linear commission", "each pair agrees only when its own sizing assumption is matched (see tests/test_engine_reconciliation.py)"], checks,
                   extra={"max_gap_vectorised_vs_adapter": max(r["gap_vectorised_vs_adapter"] for r in runs), "max_gap_event_vs_adapter": max(r["gap_event_vs_adapter"] for r in runs), "days_compared": runs[0]["days"],
                          "by_table": runs})


# ------------------------------------------------------------------------------------------------------------------------------ S19.0.03: partial fills against a scripted book
def partial_fills(depth: tuple = ((101, 30), (102, 50), (103, 20)), want: int = 120, side: int = 1) -> dict:
    """A market order larger than the displayed depth in a scripted book: it takes level after level at their prices, the volume-weighted average price is the closed form, and the part the book cannot
    absorb stays unfilled (a partial fill, never assumed done). The order object's own lifecycle identity ``filled + cancelled = size`` is checked."""
    from .book import ASK, BID, ExecutionSimulator, ZIParams

    sim = ExecutionSimulator(ZIParams(), flow=False)
    for price, size in depth:
        sim.book.add_limit(ASK if side == BID else BID, price, size, "bg", 0.0)
    o = sim.submit(side, want, "market")
    sim.run_until(1.0)
    total = sum(s for _, s in depth)
    exp_fill = min(want, total)
    taken, notional, left = 0, 0.0, want
    for price, size in sorted(depth, key=lambda x: x[0], reverse=(side == ASK)):
        t = min(left, size)
        taken += t
        notional += t * price
        left -= t
    vwap = notional / taken
    checks = [check("filled = min(order, displayed depth)", exp_fill, o.filled, 0.0, False), check("average price = volume-weighted price of the levels taken", vwap, o.avg_price, 1e-12),
              check("filled + cancelled = order size", want, o.filled + o.cancelled_size, 0.0, False), check("state is filled or cancelled-after-partial as the depth dictates", 1.0, float(o.state == ("filled" if want <= total else "cancelled")), 0.0, False)]
    return _result("partial_fills", "S19.0.03", ["src/execution_sim/book.py"], ["a hand-written book; no other participant reacts"], checks, extra={"state": o.state, "average_price": o.avg_price})


SCENARIOS = {"engine_equivalence": engine_equivalence, "partial_fills": partial_fills, "borrow_availability": borrow_availability, "short_carry": short_carry, "margin_liquidation": margin_liquidation,
             "perp_funding": perp_funding, "futures_roll": futures_roll, "option_expiry": option_expiry, "corporate_actions": corporate_actions, "multi_currency": multi_currency}
