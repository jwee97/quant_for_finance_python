"""Collateral constraints, forced liquidation, funding vs market liquidity and cash-flow stress (MASTER_SPEC S12.0.04, S12.0.05, S12.0.07, S12.0.08, S12.0.09).

COLLATERAL CONSTRAINT. A borrower with debt ``D`` posts assets ``j`` with value ``V_j`` and haircut ``h_j`` (the lender lends ``(1 - h_j) V_j`` against it). The constraint is
``sum_j (1 - h_j) V_j >= D``; ``excess = sum_j (1 - h_j) V_j - D``. For ONE asset of ``q`` units the margin call price is ``P* = D / ((1 - h) q)``; with a percent margin ``m`` and a purchase on credit this is the
same expression with ``h = m``, which is the closed form that ``src.execution_sim.scenarios.margin_liquidation`` checks the event engine against (``margin_call_price`` here reproduces that scenario's
``p_star``; the test calls the scenario). A uniform price fall ``x`` triggers the call at ``x* = 1 - D / sum_j (1 - h_j) V_j``.

FORCED LIQUIDATION. After a call the lender sells ``s`` dollars of collateral at a price concession ``pen`` (the liquidation penalty, an ASSUMED parameter): the debt falls by ``s (1 - pen)`` and the
collateral by ``(1 - h)(V - s)``. Restoring ``sum (1-h) V >= D`` needs ``s* = (D - (1 - h) V)/(h - pen)``: only possible when ``h > pen`` (the haircut absorbs the penalty) and ``s* <= V``. If ``pen >= h`` each
sale makes the shortfall worse (a liquidation spiral at the account level), and if ``V (1 - pen) < D`` the lender takes a loss of ``D - V(1 - pen)``.

FUNDING VS MARKET LIQUIDITY (Brunnermeier and Pedersen 2009 describe the mechanism; this is a stylised reduced form, not their model). The amplification ``B = N V (1/m - 1)/D`` of ``src.systemic.firesale``
has a FUNDING part (the margin ``m``: a rise in ``m`` lowers the permitted leverage ``1/m``, which lowers ``B`` for a given balance sheet but, applied to existing positions, forces immediate sales) and a
MARKET part (the depth ``D``). ``funding_vs_market`` computes the clearing price under: the baseline, a funding shock only (margin up by ``dm`` BEFORE the price shock), a market shock only (depth cut by a factor) and
both, and the interaction (the joint drop minus the sum of the two separate drops). The log-elasticities are ``d ln B / d ln m = -1/(1 - m)`` and ``d ln B / d ln D = -1``.

CASH-FLOW STRESS. ``cashflow_waterfall`` follows a fund through a path of redemptions / payments: each day the cash buffer is used first, then positions are sold up to ``participation x (1 - adv_haircut) x ADV``
per day under a sale policy (``pro_rata`` or ``liquid_first``), at a temporary-impact cost ``spread/2 + eta sigma (q/V)^beta`` (the platform's constant-rate liquidation cost model, ``src.algo.liquidation``;
permanent impact ignored). Unmet demand is the LIQUIDITY SHORTFALL. The accounting identities (cash balance, demand = paid + shortfall, assets conserved) are returned and checked in the tests.
``redemption_event`` reuses ``src.cashflow.redemption`` to price a single redemption under the platform's policies.
"""

from __future__ import annotations

import math

import numpy as np

from . import firesale as fs
from .measures import SystemicError


def _num(x, name, lo=None, hi=None, strict_lo=False):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise SystemicError(f"{name} must be a finite number")
    if lo is not None and (x < lo or (strict_lo and x == lo)):
        raise SystemicError(f"{name} must be {'above' if strict_lo else 'at least'} {lo:g}")
    if hi is not None and x > hi:
        raise SystemicError(f"{name} must be at most {hi:g}")
    return float(x)


# ---------------------------------------------------------------------------------------------------------------------------------------------- collateral
def margin_call_price(units: float, debt: float, haircut: float) -> float:
    """``P* = D / ((1 - h) q)``: the price below which ``(1 - h) q P < D`` (a margin call)."""
    units, debt, haircut = _num(units, "units", 0, None, True), _num(debt, "debt", 0), _num(haircut, "haircut", 0, 1)
    if haircut >= 1:
        raise SystemicError("a haircut of 100% gives no borrowing value")
    return debt / ((1.0 - haircut) * units)


def collateral_state(values, haircuts, debt: float) -> dict:
    """Collateral value after haircuts, the excess over the debt, the loan-to-value ratio, and the uniform fall that triggers a call (``None`` if the account is already in breach)."""
    v, h = np.asarray(values, dtype=float), np.asarray(haircuts, dtype=float)
    if v.ndim != 1 or v.shape != h.shape or len(v) < 1 or len(v) > 500 or not np.all(np.isfinite(v)) or np.any(v < 0) or np.any((h < 0) | (h >= 1)) or not np.all(np.isfinite(h)):
        raise SystemicError("values must be non-negative numbers and haircuts one number in [0, 1) per value")
    debt = _num(debt, "debt", 0)
    cap = float(((1.0 - h) * v).sum())
    excess = cap - debt
    return {"collateral_value": float(v.sum()), "lending_value": cap, "debt": debt, "excess": excess, "in_breach": bool(excess < 0), "loan_to_value": debt / float(v.sum()) if v.sum() > 0 else float("inf"),
            "uniform_fall_to_call": None if excess < 0 else (1.0 - debt / cap if cap > 0 else 0.0), "per_asset_call_fall": [None if (1 - h[j]) * v[j] <= 0 else float(min(excess / ((1 - h[j]) * v[j]), 1.0)) if excess >= 0 else 0.0 for j in range(len(v))]}


def forced_liquidation(value: float, debt: float, haircut: float, penalty: float) -> dict:
    """The sale ``s* = (D - (1 - h) V)/(h - pen)`` that restores the collateral constraint (see the module docstring), with the feasibility and the lender's loss when it is not."""
    V, D, h, pen = _num(value, "value", 0, None, True), _num(debt, "debt", 0), _num(haircut, "haircut", 0, 1), _num(penalty, "penalty", 0, 1)
    deficit = D - (1.0 - h) * V
    out = {"deficit": deficit, "in_breach": bool(deficit > 0)}
    if deficit <= 0:
        return {**out, "sale": 0.0, "feasible": True, "lender_loss": 0.0, "reason": "no breach"}
    if pen >= h:
        return {**out, "sale": float("nan"), "feasible": False, "lender_loss": max(D - V * (1 - pen), 0.0), "reason": "the penalty is at least the haircut: each sale widens the shortfall"}
    s = deficit / (h - pen)
    if s > V:
        return {**out, "sale": V, "feasible": False, "lender_loss": max(D - V * (1 - pen), 0.0), "reason": "even selling all the collateral does not restore the constraint"}
    return {**out, "sale": s, "feasible": True, "lender_loss": 0.0, "reason": "restored", "debt_after": D - s * (1 - pen), "value_after": V - s, "lending_value_after": (1 - h) * (V - s)}


# ---------------------------------------------------------------------------------------------------------------------------------------------- funding vs market liquidity
def funding_vs_market(n_agents: int, position: float, margin: float, depth: float, shock: float, margin_increase: float = 0.05, depth_factor: float = 0.5) -> dict:
    """Four runs of the one-asset homogeneous system (closed form of ``firesale.mean_field_price``): baseline; FUNDING shock (the margin is raised by ``margin_increase`` before the price shock, so initial
    leverage is not matched: the borrowers must delever by the extra amount); MARKET shock (depth multiplied by ``depth_factor`` < 1); both. Funding shock modelled as the extra forced sale
    ``position (1 - m/m')`` per agent at the shocked price, added to the price shock's sale. Returns the drops, their sum and the interaction."""
    if isinstance(n_agents, bool) or not isinstance(n_agents, int) or n_agents < 1:
        raise SystemicError("n_agents must be a positive whole number")
    margin, margin_increase, depth_factor = _num(margin, "margin", 0, 1, True), _num(margin_increase, "margin_increase", 0, None), _num(depth_factor, "depth_factor", 0, 1, True)
    if margin + margin_increase >= 1:
        raise SystemicError("margin + margin_increase must be below 1")
    shock = _num(shock, "shock", -1, 0, True)
    N, V, D = n_agents, _num(position, "position", 0, None, True), _num(depth, "depth", 0, None, True)

    def run(m_new, depth_now, with_price_shock):
        # agents were financed at margin `margin`; the lender now requires m_new on a position that has fallen by `shock` (if with_price_shock)
        Ps = 1.0 + (shock if with_price_shock else 0.0)
        Dbt = V * (1 - margin)
        P = Ps
        for _ in range(100000):
            A = V * P
            E = A - Dbt
            sale = A if E <= 0 else min(max(A - E / m_new, 0.0), A)
            Pn = max(Ps * (1 - N * sale / depth_now), 0.0)
            if abs(Pn - P) < 1e-14:
                P = Pn
                break
            P = P + 0.5 * (Pn - P)
        return 1.0 - P

    base = run(margin, D, True)
    fund = run(margin + margin_increase, D, True)
    mkt = run(margin, D * depth_factor, True)
    both = run(margin + margin_increase, D * depth_factor, True)
    fund_only = run(margin + margin_increase, D, False)
    mkt_only = run(margin, D * depth_factor, False)
    return {"drop_baseline": base, "drop_funding_shock": fund, "drop_market_shock": mkt, "drop_both": both, "drop_funding_only_no_price_shock": fund_only, "drop_market_only_no_price_shock": mkt_only,
            "interaction": both - base - (fund - base) - (mkt - base), "B_baseline": N * V * (1 / margin - 1) / D, "elasticity_B_wrt_margin": -1.0 / (1.0 - margin), "elasticity_B_wrt_depth": -1.0,
            "note": "the funding shock raises the margin at once, so it forces sales even with no price move; the market shock cuts the depth. Both are HYPOTHETICAL settings"}


# ---------------------------------------------------------------------------------------------------------------------------------------------- cash-flow stress
def cashflow_waterfall(values, adv, sigma, demands, cash: float = 0.0, participation: float = 0.10, policy: str = "pro_rata", adv_haircut: float = 0.0, spread=0.0004, eta: float = 0.142, beta: float = 0.6) -> dict:
    """Day-by-day liquidity of a fund facing ``demands`` (dollars of redemptions / margin calls paid out each day). See the module docstring for the rules. Returns a table by day and the identities."""
    v = np.asarray(values, dtype=float)
    n = len(v)
    d = np.asarray(demands, dtype=float)
    if v.ndim != 1 or not 1 <= n <= 200 or np.any(v < 0) or not np.all(np.isfinite(v)):
        raise SystemicError("values must be 1 to 200 non-negative positions")
    if d.ndim != 1 or not 1 <= len(d) <= 500 or np.any(d < 0) or not np.all(np.isfinite(d)):
        raise SystemicError("demands must be 1 to 500 non-negative daily payments")
    adv, sigma = fs._vec(adv, n, "adv", positive=True), fs._vec(sigma, n, "sigma", nonneg=True)
    spread = fs._vec(spread, n, "spread", nonneg=True)
    cash = _num(cash, "cash", 0)
    participation = _num(participation, "participation", 0, 1, True)
    adv_haircut = _num(adv_haircut, "adv_haircut", 0, 0.95)
    if policy not in ("pro_rata", "liquid_first"):
        raise SystemicError("policy must be pro_rata or liquid_first")
    cap_rate = participation * (1.0 - adv_haircut) * adv
    held = v.copy()
    c = cash
    rows = []
    shortfall_total = paid_total = proceeds_total = cost_total = 0.0
    for t, need in enumerate(d):
        use_cash = min(c, need)
        c -= use_cash
        rest = need - use_cash
        sold = np.zeros(n)
        if rest > 0 and held.sum() > 0:
            room = np.minimum(held, cap_rate)
            if policy == "liquid_first":
                order = np.argsort(-adv)
                remaining = rest
                for j in order:                                                          # gross sale needed so that NET proceeds meet the demand: iterate on the cost (closed form per asset)
                    if remaining <= 1e-12:
                        break
                    gross_cap = room[j]
                    net_cap = gross_cap * (1.0 - spread[j] / 2 - eta * sigma[j] * (gross_cap / adv[j]) ** beta) if gross_cap > 0 else 0.0
                    if net_cap <= remaining:
                        sold[j] = gross_cap
                        remaining -= net_cap
                    else:                                                                # solve gross*(1 - s/2 - eta sig (gross/adv)^beta) = remaining by bisection
                        lo, hi = 0.0, gross_cap
                        for _ in range(80):
                            mid = 0.5 * (lo + hi)
                            if mid * (1.0 - spread[j] / 2 - eta * sigma[j] * (mid / adv[j]) ** beta) < remaining:
                                lo = mid
                            else:
                                hi = mid
                        sold[j] = hi
                        remaining = 0.0
            else:
                lo, hi = 0.0, 1.0                                                        # a common fraction f of each position's VALUE held (the platform's pro_rata), limited by its daily room; net proceeds increase in f
                def net(f):
                    g = np.minimum(f * held, room)
                    return float((g * (1.0 - spread / 2 - eta * sigma * np.divide(g, adv, out=np.zeros(n), where=adv > 0) ** beta)).sum())
                if net(1.0) <= rest:
                    sold = room.copy()
                else:
                    for _ in range(80):
                        mid = 0.5 * (lo + hi)
                        if net(mid) < rest:
                            lo = mid
                        else:
                            hi = mid
                    sold = np.minimum(hi * held, room)
        costs = sold * (spread / 2 + eta * sigma * np.divide(sold, adv, out=np.zeros(n), where=adv > 0) ** beta)
        proceeds = float((sold - costs).sum())
        held -= sold
        paid = use_cash + min(proceeds, rest)
        c += max(proceeds - rest, 0.0)                                                  # a surplus of proceeds stays as cash
        short = need - paid
        shortfall_total += short
        paid_total += paid
        proceeds_total += proceeds
        cost_total += float(costs.sum())
        rows.append({"day": t + 1, "demand": float(need), "from_cash": float(use_cash), "sold_gross": float(sold.sum()), "sale_cost": float(costs.sum()), "proceeds": proceeds, "paid": float(paid), "shortfall": float(short),
                     "cash_end": float(c), "assets_end": float(held.sum())})
    first_short = next((r["day"] for r in rows if r["shortfall"] > 1e-9 * max(1.0, d.max())), None)
    ident = {"demand_equals_paid_plus_shortfall": float(abs(d.sum() - paid_total - shortfall_total)), "cash_balance": float(abs(cash + proceeds_total - paid_total - c)),
             "assets_conserved": float(abs(v.sum() - held.sum() - sum(r["sold_gross"] for r in rows)))}
    return {"days": rows, "first_shortfall_day": first_short, "total_shortfall": float(shortfall_total), "total_cost": float(cost_total), "identities": ident, "policy": policy, "adv_haircut": adv_haircut,
            "survived": bool(first_short is None)}


def redemption_event(weights, aum: float, redemption: float, adv, sigma, policy: str = "pro_rata", cash: float = 0.0, participation: float = 0.10, spread=0.0004) -> dict:
    """One redemption priced by ``src.cashflow.redemption.redemption_cost`` (reuse): dollars raised, cost, days to finish, drift and timing risk, by asset."""
    import pandas as pd

    from ..cashflow.redemption import redemption_cost

    w = np.asarray(weights, dtype=float)
    n = len(w)
    if w.ndim != 1 or n < 1 or np.any(w < 0) or not np.all(np.isfinite(w)) or abs(w.sum() - 1.0) > 1e-6:
        raise SystemicError("weights must be non-negative and sum to one")
    names = [f"A{i}" for i in range(n)]
    try:
        r = redemption_cost(pd.Series(w, index=names), _num(aum, "aum", 0, None, True), _num(redemption, "redemption", 0, 1, True), pd.Series(fs._vec(adv, n, "adv", positive=True), index=names),
                            pd.Series(fs._vec(sigma, n, "sigma", nonneg=True), index=names), policy=policy, cash=_num(cash, "cash", 0, 1), participation=_num(participation, "participation", 0, 1, True), spread=spread)
    except ValueError as e:
        raise SystemicError(str(e)) from None
    sales = r["sales"].reset_index(drop=True)
    return {"raised": r["raised"], "cost_dollars": r["cost_dollars"], "cost_bps": r["cost_bps"], "days": r["days"], "drift": r["drift"], "risk_bps": r["risk_bps"], "policy": policy, "sales": sales.to_dict("records")}
