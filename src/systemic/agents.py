"""Multi-agent liquidation simulation (MASTER_SPEC S12.0.18; also exercises S12.0.06 margin spirals and S12.0.07 forced liquidation with heterogeneous agents).

``n`` leveraged agents hold units of ``m`` assets (reference price 1) financed partly by borrowing: agent ``i`` has cash ``c_i = -debt_i`` (negative = borrowed), assets ``V_i`` and equity ``E_i = V_i + c_i``.
Each agent has its own INITIAL margin ``m0_i = E_i/V_i`` (leverage ``1/m0_i``), a MAINTENANCE margin ``mm_i`` (the call level: the agent must act when ``E_i < mm_i V_i``) and a TARGET margin ``mt_i`` it
restores (``mm_i <= mt_i``): it then sells the fraction ``f_i = 1 - E_i/(mt_i V_i)`` of EVERY holding pro rata (vertical slice; all of it when ``E_i <= 0``). A liquidity provider (the market maker) takes the
other side at the round's price and holds the inventory. The price of asset ``j`` after cumulative net selling of ``cum_j`` dollars (at execution prices) is ``P_j = P^s_j max(1 - cum_j/D_j, 0)`` (``P^s`` the price
right after the exogenous shock, ``D_j`` the depth): permanent within the episode, no recovery, no strategic behaviour, no information. Two timing modes:

* ``clearing``: the agents' sales are determined at a single clearing price found by damped iteration (the aggregate map of ``firesale.equilibrium_fire_sale``) and executed ONCE at that price;
* ``sequential``: each round all agents sell at the price that prevails at the start of the round (the market maker fills them there), the price then moves, and the next round repeats: a path-dependent
  spiral (earlier sales are executed at higher prices than the final price, so the sequential outcome differs from the clearing one: reported).

CONSERVATION (checked by the tests to rounding error and returned as ``conservation``): for every asset the units held by agents plus the market maker's inventory are constant; the agents' cash plus the
market maker's cash is constant. The lender's loss on insolvent agents (debt left after they have sold everything) is reported separately. ``mean_field`` gives the closed form of the homogeneous
one-asset case (``firesale.mean_field_price``), which the clearing mode reproduces; heterogeneous runs are compared with ``firesale.equilibrium_fire_sale``.

The heterogeneity (``spread`` of margins, sizes, portfolio concentration) is drawn from a seeded generator; all of it is HYPOTHETICAL. The output illustrates a mechanism: it is not a prediction and not a
calibrated model of any market.
"""

from __future__ import annotations

import math

import numpy as np

from . import firesale as fs
from .measures import SystemicError

MAX_AGENTS, MAX_ASSETS, MAX_ROUNDS, INNER_ITER = 2000, 20, 500, 5000


def draw_population(n_agents: int, n_assets: int, seed: int, position: float = 100.0, size_sigma: float = 0.5, margin_low: float = 0.15, margin_high: float = 0.35, maintenance_gap: float = 0.0,
                    concentration: float = 2.0) -> dict:
    """A seeded population: sizes lognormal around ``position`` (``size_sigma`` = 0 for identical sizes), initial margins uniform on ``[margin_low, margin_high]``, maintenance = initial margin x (1 - gap)
    (target = initial margin), portfolio weights Dirichlet(``concentration`` ones) (a large concentration = diversified, identical portfolios in the limit)."""
    if isinstance(n_agents, bool) or not isinstance(n_agents, int) or not 1 <= n_agents <= MAX_AGENTS or isinstance(n_assets, bool) or not isinstance(n_assets, int) or not 1 <= n_assets <= MAX_ASSETS:
        raise SystemicError(f"n_agents must be 1 to {MAX_AGENTS} and n_assets 1 to {MAX_ASSETS}")
    if not (position > 0 and size_sigma >= 0 and 0 < margin_low <= margin_high < 1 and 0 <= maintenance_gap < 1 and concentration > 0):
        raise SystemicError("position > 0, size_sigma >= 0, 0 < margin_low <= margin_high < 1, 0 <= maintenance_gap < 1 and concentration > 0 are required")
    rng = np.random.default_rng(seed)
    size = position * np.exp(size_sigma * rng.standard_normal(n_agents) - 0.5 * size_sigma ** 2)
    m0 = rng.uniform(margin_low, margin_high, n_agents) if margin_high > margin_low else np.full(n_agents, margin_low)
    w = rng.dirichlet(np.full(n_assets, concentration), n_agents) if n_assets > 1 else np.ones((n_agents, 1))
    return {"holdings": size[:, None] * w, "margin0": m0, "maintenance": m0 * (1.0 - maintenance_gap), "target": m0.copy(), "seed": seed}


def simulate(holdings, margin0, depth, shock, maintenance=None, target=None, mode: str = "clearing", rounds: int = 60, tol: float = 1e-10) -> dict:
    """Run one episode (see the module docstring). ``holdings`` (n x m dollars at price 1), ``margin0``, optional ``maintenance`` and ``target`` margins (default: the initial margin), ``depth`` (m),
    ``shock`` (m exogenous returns, > -1)."""
    H = fs._mat(holdings)
    n, m = H.shape
    if n > MAX_AGENTS or m > MAX_ASSETS:
        raise SystemicError(f"at most {MAX_AGENTS} agents and {MAX_ASSETS} assets")
    m0 = fs._vec(margin0, n, "margin0", positive=True)
    if np.any(m0 >= 1):
        raise SystemicError("margins must be below 1")
    mm = m0.copy() if maintenance is None else fs._vec(maintenance, n, "maintenance", positive=True)
    mt = m0.copy() if target is None else fs._vec(target, n, "target", positive=True)
    if np.any(mm > mt + 1e-15) or np.any(mt >= 1):
        raise SystemicError("maintenance must not exceed the target margin, and the target must be below 1")
    D = fs._vec(depth, m, "depth", positive=True)
    r0 = fs._vec(shock, m, "shock")
    if np.any(r0 <= -1):
        raise SystemicError("a shock of -100% or worse leaves no price")
    if mode not in ("clearing", "sequential"):
        raise SystemicError("mode must be clearing or sequential")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or not 1 <= rounds <= MAX_ROUNDS:
        raise SystemicError(f"rounds must be a whole number between 1 and {MAX_ROUNDS}")
    V0 = H.sum(axis=1)
    q = H.copy()                                                                   # units (price 1 initially)
    cash = -V0 * (1.0 - m0)                                                        # borrowed funds (negative cash)
    inv = np.zeros(m)
    mm_cash = 0.0
    units0, cash0 = q.sum(axis=0), cash.sum()
    Ps = 1.0 + r0
    P = Ps.copy()
    cum = np.zeros(m)
    hist = {"price": [P.copy()], "sold_dollars": [0.0], "n_selling": [0], "n_insolvent": [0]}
    exec_log = []

    def need(Pv, qv, cv):
        V = qv @ Pv
        E = V + cv
        S = np.where(E <= 0, V, np.where(E < mm * V, V - E / mt, 0.0))
        S = np.clip(S, 0.0, V)
        return np.divide(S, V, out=np.zeros(n), where=V > 0), V, E

    n_rounds = 0
    for k in range(1, rounds + 1):
        if mode == "clearing":
            # clearing price from the ORIGINAL holdings and cash of this round (one execution)
            Pc = P.copy()
            for _ in range(INNER_ITER):
                f, V, E = need(Pc, q, cash)
                sold = (f[:, None] * q * Pc[None, :]).sum(axis=0)
                Pn = Ps * np.clip(1.0 - (cum + sold) / D, 0.0, None)
                step = 0.5 * (Pn - Pc)
                Pc = Pc + step
                if np.max(np.abs(step)) < 1e-14:
                    break
            exec_P = Pc
        else:
            exec_P = P
        f, V, E = need(exec_P, q, cash)
        sold_units = f[:, None] * q
        dollars = sold_units * exec_P[None, :]
        tot = float(dollars.sum())
        if tot <= tol * float(V0.sum()):
            break
        n_rounds = k
        q = q - sold_units
        cash = cash + dollars.sum(axis=1)
        inv = inv + sold_units.sum(axis=0)
        mm_cash -= tot
        cum = cum + dollars.sum(axis=0)
        P = Ps * np.clip(1.0 - cum / D, 0.0, None) if mode == "sequential" else exec_P
        exec_log.append({"round": k, "price": exec_P.copy(), "dollars": tot})
        hist["price"].append(P.copy())
        hist["sold_dollars"].append(tot)
        hist["n_selling"].append(int((f > 0).sum()))
        hist["n_insolvent"].append(int((E <= 0).sum()))
    V = q @ P
    E = V + cash
    lender_loss = float(np.clip(-E, 0.0, None).sum())
    cons_units = float(np.max(np.abs(q.sum(axis=0) + inv - units0)) / max(units0.max(), 1.0))
    cons_cash = float(abs(cash.sum() + mm_cash - cash0) / max(abs(cash0), 1.0))
    mm_pnl = float(mm_cash + inv @ P)
    return {"mode": mode, "prices": P, "returns": P - 1.0, "shocked_prices": Ps, "rounds": n_rounds, "history": {k: np.array(v) for k, v in hist.items()}, "equity_after": E, "assets_after": V,
            "n_insolvent": int((E <= 0).sum()), "lender_loss": lender_loss, "market_maker": {"inventory_units": inv, "cash": mm_cash, "mark_to_market_pnl": mm_pnl},
            "conservation": {"units_max_relative_error": cons_units, "cash_relative_error": cons_cash}, "equity_before": V0 * m0, "total_equity_loss_share": float(1.0 - np.clip(E, 0, None).sum() / (V0 * m0).sum()),
            "units_held_after": q.sum(axis=0), "n_agents": n, "n_assets": m}


def study(n_agents: int, n_assets: int, seed: int, depth_total: float, shock: float, mode: str = "clearing", rounds: int = 60, **population) -> dict:
    """One seeded population, the shock on the FIRST asset only (a fraction ``shock`` < 0), the same depth ``depth_total / n_assets`` per asset, run in the chosen mode, with the aggregate-solver comparison
    (clearing mode with equal maintenance and target margins) and the sequential-versus-clearing gap."""
    if not (isinstance(shock, (int, float)) and not isinstance(shock, bool) and -0.9 < shock < 0):
        raise SystemicError("shock must be between -0.9 and 0")
    if not (isinstance(depth_total, (int, float)) and not isinstance(depth_total, bool) and depth_total > 0 and math.isfinite(depth_total)):
        raise SystemicError("depth_total must be a positive number")
    pop = draw_population(n_agents, n_assets, seed, **population)
    D = np.full(n_assets, depth_total / n_assets)
    r0 = np.zeros(n_assets)
    r0[0] = shock
    run = simulate(pop["holdings"], pop["margin0"], D, r0, pop["maintenance"], pop["target"], mode, rounds)
    other = simulate(pop["holdings"], pop["margin0"], D, r0, pop["maintenance"], pop["target"], "sequential" if mode == "clearing" else "clearing", rounds)
    agg = None
    if np.allclose(pop["maintenance"], pop["target"]):
        debt = pop["holdings"].sum(axis=1) * (1 - pop["margin0"])
        eq = fs.equilibrium_fire_sale(pop["holdings"], debt, D, r0)
        agg = {"prices": eq["prices"], "status": eq["status"], "max_abs_difference_to_clearing_run": float(np.max(np.abs(eq["prices"] - (run["prices"] if mode == "clearing" else other["prices"]))))}
    gross = float(pop["holdings"].sum())
    lin = None
    try:
        am = fs.fire_sale_linear(pop["holdings"], debt if agg else pop["holdings"].sum(axis=1) * (1 - pop["margin0"]), D, r0)
        lin = {"spectral_radius": am["spectral_radius"], "regime": am["regime"], "total_linear_returns": am["total"]}
    except SystemicError:
        pass
    return {"run": run, "other_mode": {"mode": other["mode"], "prices": other["prices"], "rounds": other["rounds"], "n_insolvent": other["n_insolvent"]}, "aggregate_solver": agg, "linear_theory": lin,
            "population": {"gross_position": gross, "seed": seed, "margin_mean": float(pop["margin0"].mean()), "n_agents": n_agents, "n_assets": n_assets}}
