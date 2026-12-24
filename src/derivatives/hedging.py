"""Delta-gamma-vega hedging, transaction-cost-aware hedging and reinforcement-learning hedging (MASTER_SPEC S16.0.19, S16.0.20, S16.0.22). Deep hedging (S16.0.21) is ``deep_hedging.py``.

Static Greek neutralisation (``solve_neutral``, ``static_hedge_errors``)
    A book with Greeks ``g`` (delta, gamma, vega, ...) is hedged with instruments whose Greek matrix is ``M`` by solving ``M q = -g`` (square systems only: as many instruments as targets); the
    residual Greeks are then zero to round-off. What is NOT zero is the revaluation error under a finite shock: with full Black-Scholes repricing the error of delta hedging is O(shock^2), of
    delta-gamma hedging O(shock^3), and so on, which ``static_hedge_errors`` measures on a grid of shock sizes.

Dynamic hedging with an implied-volatility state (``dynamic_hedge_study``)
    SIMULATED, a model of risk and not a model of the market: spot ``dS/S = (r - q) dt + sigma_t dW`` and an implied-volatility level ``sigma_t`` that follows a mean-reverting lognormal process correlated
    with the spot; every option is priced by Black-Scholes at ``sigma_t`` (a flat implied-volatility model: the options' prices are consistent with each other only at that one volatility, which is
    a deliberate simplification, so vega is the only second state variable and a vega hedge can work). A short option is hedged to a horizon on a daily clock by (a) delta only,
    (b) delta and gamma (adds one option), (c) delta, gamma and vega (adds two); optionally with proportional costs and a no-trade tolerance on the net Greeks. The hedging error is the final
    wealth of the self-financing strategy: option sold at the model price, hedge rebalanced, everything liquidated at model prices, the sold option's value paid.

Reinforcement learning (``rl_hedge``)
    A finite Markov decision process on a grid: state = (date, spot node, current holding level), action = the next holding level, reward the Kolm-Ritter (2019) mean-variance step reward
    ``dW - (lambda/2) dW^2`` of the hedged short call after proportional costs (``dW`` = change of the wealth of the hedged position over one step, using the grid transition and the Black-Scholes call
    value at the nodes). The same MDP is solved exactly by backward induction (dynamic programming) and by tabular Q-learning from sampled transitions: because the process is finite, Q-learning converges to the DP solution,
    which makes 'did the learner learn' a testable statement. Both policies are then evaluated on continuous geometric Brownian motion paths against the Black-Scholes delta hedge and
    the Whalley-Wilmott band: the honest comparison of a coarse tabular learner with the classical rules.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
from scipy.stats import norm

from .greeks import bsm_greeks
from .pricing import bsm_price

GREEKS = ("delta", "gamma", "vega", "vanna", "volga", "rho", "theta")


# ============================================================================================================== static hedging
def instrument_greeks(inst: dict, S: float, r: float, q: float, sigma: float, targets) -> list[float]:
    """Greeks of one instrument (``{"type": "stock"}`` or ``{"type": "option", "K", "T", "call"}``) for the requested ``targets``; a share has delta 1 and nothing else."""
    if inst["type"] == "stock":
        return [1.0 if t == "delta" else 0.0 for t in targets]
    g = bsm_greeks(S, inst["K"], inst["T"], r, q, sigma, bool(inst.get("call", True)))
    return [float(g[t]) for t in targets]


def solve_neutral(book: dict, instruments: list[dict], S: float, r: float, q: float, sigma: float, targets=("delta", "gamma", "vega")) -> dict:
    """Quantities ``q_j`` of the hedge instruments that make the book's ``targets`` Greeks zero: ``M q = -g`` with ``M[i, j]`` the ``i``-th Greek of the ``j``-th instrument. ``book`` maps each target to
    its (signed) value. Raises ``ValueError`` when the system is not square or is singular to working precision; the condition number of ``M`` is reported (a large one means the hedge needs large
    offsetting positions and is fragile)."""
    targets = tuple(targets)
    if len(targets) != len(instruments) or len(targets) == 0:
        raise ValueError("a square system is needed: as many hedge instruments as target Greeks")
    if any(t not in GREEKS for t in targets) or len(set(targets)) != len(targets):
        raise ValueError(f"targets must be distinct and from {GREEKS}")
    M = np.array([instrument_greeks(i, S, r, q, sigma, targets) for i in instruments], float).T
    g = np.array([float(book[t]) for t in targets])
    cond = float(np.linalg.cond(M))
    if not np.isfinite(cond) or cond > 1e12:
        raise ValueError("the hedge instruments cannot neutralise these Greeks (singular system): choose instruments that differ in strike or expiry")
    q_ = np.linalg.solve(M, -g)
    resid = g + M @ q_
    return {"quantities": q_.tolist(), "condition": cond, "residual_greeks": dict(zip(targets, resid.tolist())), "matrix": M.tolist()}


def book_value(positions: list[dict], S, r, q, sigma) -> np.ndarray:
    """Black-Scholes value of ``[{"type", "qty", ...}]`` at spot(s) ``S`` and volatility(ies) ``sigma`` (broadcast)."""
    S = np.asarray(S, float)
    v = np.zeros(np.broadcast(S, np.asarray(sigma, float)).shape)
    for p in positions:
        if p["type"] == "stock":
            v = v + p["qty"] * S
        else:
            v = v + p["qty"] * bsm_price(S, p["K"], p["T"], r, q, sigma, bool(p.get("call", True)))
    return v


def static_hedge_errors(book: list[dict], hedges_by_level: dict[str, list[dict]], S0: float, r: float, q: float, sigma0: float, shocks=(0.005, 0.01, 0.02, 0.04),
                        vol_shock_ratio: float = 0.0) -> dict:
    """Full-revaluation hedge error after an instantaneous joint shock of the spot (``+- s`` relative) and the volatility (``vol_shock_ratio * s`` in absolute volatility): the value change of the
    book plus its hedge, for each hedge level (a name -> list of hedge instruments, whose number fixes the Greek set: 1 = delta, 2 = delta + gamma, 3 = delta + gamma + vega) and each shock size.
    Returns the worst of the up and down shock, and the fitted log-log slope of the error against the shock size (the order of the error)."""
    sets = {1: ("delta",), 2: ("delta", "gamma"), 3: ("delta", "gamma", "vega")}
    gb = {}
    for k in GREEKS:
        tot = 0.0
        for p in book:
            if p["type"] == "stock":
                tot += p["qty"] if k == "delta" else 0.0
            else:
                tot += p["qty"] * float(bsm_greeks(S0, p["K"], p["T"], r, q, sigma0, bool(p.get("call", True)))[k])
        gb[k] = tot
    base_book = float(book_value(book, S0, r, q, sigma0))
    out = {}
    for name, hedges in hedges_by_level.items():
        targets = sets[len(hedges)]
        sol = solve_neutral(gb, hedges, S0, r, q, sigma0, targets)
        legs = [{**h, "qty": qty} for h, qty in zip(hedges, sol["quantities"])]
        base_h = float(book_value(legs, S0, r, q, sigma0))
        errs = []
        for s in shocks:
            worst = 0.0
            for sign in (1.0, -1.0):
                S1, v1 = S0 * (1 + sign * s), max(sigma0 + sign * vol_shock_ratio * s, 1e-4)
                d = (float(book_value(book, S1, r, q, v1)) - base_book) + (float(book_value(legs, S1, r, q, v1)) - base_h)
                worst = max(worst, abs(d))
            errs.append(worst)
        errs = np.array(errs)
        ok = errs > 1e-14
        slope = float(np.polyfit(np.log(np.array(shocks)[ok]), np.log(errs[ok]), 1)[0]) if ok.sum() >= 2 else float("nan")
        out[name] = {"quantities": sol["quantities"], "errors": errs.tolist(), "order": slope, "condition": sol["condition"], "targets": list(targets), "residual_greeks": sol["residual_greeks"]}
    return {"shocks": list(shocks), "book_value": base_book, "levels": out, "book_greeks": gb}


# ============================================================================================================ dynamic hedging
@checked_counts(positive=('steps', 'n_paths'), whole=('steps', 'n_paths'))
def simulate_state(S0: float, sigma0: float, r: float, q: float, T: float, steps: int, n_paths: int, kappa: float, sigma_bar: float, nu: float, rho: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Spot and implied-volatility paths ``[n_paths, steps + 1]``: ``d ln S = (r - q - sigma^2/2) dt + sigma dW1``, ``d ln sigma = kappa (ln sigma_bar - ln sigma) dt - nu^2/2 dt... + nu dW2`` (an exact OU for
    ``ln sigma``: ``ln sigma_{t+dt} = ln sigma_bar + (ln sigma_t - ln sigma_bar) e^{-kappa dt} + nu sqrt((1 - e^{-2 kappa dt}) / (2 kappa)) Z2``), ``corr(W1, W2) = rho``."""
    rng = np.random.default_rng(seed)
    dt = T / steps
    z1 = rng.standard_normal((n_paths, steps))
    z2 = rho * z1 + math.sqrt(1 - rho ** 2) * rng.standard_normal((n_paths, steps))
    S = np.empty((n_paths, steps + 1))
    sg = np.empty((n_paths, steps + 1))
    S[:, 0], sg[:, 0] = S0, sigma0
    ls = np.full(n_paths, math.log(sigma0))
    lb = math.log(sigma_bar)
    e = math.exp(-kappa * dt)
    sdv = nu * math.sqrt((1 - e * e) / (2 * kappa)) if kappa > 0 else nu * math.sqrt(dt)
    lS = np.full(n_paths, math.log(S0))
    for i in range(steps):
        sig = np.exp(ls)
        lS = lS + (r - q - 0.5 * sig ** 2) * dt + sig * math.sqrt(dt) * z1[:, i]
        ls = lb + (ls - lb) * e + sdv * z2[:, i]
        S[:, i + 1] = np.exp(lS)
        sg[:, i + 1] = np.exp(ls)
    return S, sg


def dynamic_hedge_study(target: dict, hedge_options: list[dict], levels=("delta", "delta_gamma", "delta_gamma_vega"), S0: float = 100.0, sigma0: float = 0.2, r: float = 0.02, q: float = 0.0,
                        horizon: float = 1.0 / 12.0, steps: int = 21, n_paths: int = 4000, kappa: float = 3.0, sigma_bar: float | None = None, nu: float = 0.8, rho: float = -0.6, cost_bps: float = 0.0,
                        option_cost_bps: float | None = None, tolerance: float = 0.0, seed: int = 0) -> dict:
    """Hedge one SOLD option ``target = {"K", "T", "call"}`` (``T`` > ``horizon``) and report the distribution of the hedging error (final wealth, in units of the initial option price).

    ``levels``: ``delta`` (shares only), ``delta_gamma`` (shares and ``hedge_options[0]``), ``delta_gamma_vega`` (shares and ``hedge_options[0:2]``). Every date the quantities are re-solved so that the
    hedged book has zero Greeks of the level (``tolerance`` > 0: only when some net Greek, as a share of the target option's own Greek, is larger than the tolerance: a no-trade zone, which is
    the cost-aware rule here). ``cost_bps`` is the proportional cost on shares traded and ``option_cost_bps`` (default 5 x ``cost_bps``: option spreads are wider) on options. Costs are charged on
    the value traded, including the initial hedge and the final liquidation. Common random numbers: every level sees the same paths."""
    if not (0 < horizon < target["T"] and 1 <= steps <= 252 and 100 <= n_paths <= 20000 and cost_bps >= 0 and tolerance >= 0):
        raise ValueError("0 < horizon < option expiry, 1 <= steps <= 252, 100 <= n_paths <= 20000, costs and tolerance non-negative")
    need = {"delta": 0, "delta_gamma": 1, "delta_gamma_vega": 2}
    for lv in levels:
        if lv not in need or len(hedge_options) < need[lv]:
            raise ValueError(f"level {lv!r} needs {need.get(lv)} hedge options")
    sigma_bar = sigma0 if sigma_bar is None else sigma_bar
    S, sg = simulate_state(S0, sigma0, r, q, horizon, steps, n_paths, kappa, sigma_bar, nu, rho, seed)
    dt = horizon / steps
    c_sh = cost_bps / 1e4
    c_op = (5.0 * cost_bps if option_cost_bps is None else option_cost_bps) / 1e4
    tgt_call = bool(target.get("call", True))

    def opt_price(o, i):
        return bsm_price(S[:, i], o["K"], max(o["T"] - i * dt, 1e-8), r, q, sg[:, i], bool(o.get("call", True)))

    def opt_greeks(o, i, names):
        g = bsm_greeks(S[:, i], o["K"], max(o["T"] - i * dt, 1e-8), r, q, sg[:, i], bool(o.get("call", True)))
        return np.array([g[n] for n in names])                                           # [len(names), n_paths]
    v0 = float(bsm_price(S0, target["K"], target["T"], r, q, sigma0, tgt_call))
    res = {}
    for lv in levels:
        names = ("delta", "gamma", "vega")[: need[lv] + 1]
        hs = hedge_options[: need[lv]]
        inst = [None] + list(hs)                                                          # None = the share
        cash = np.full(n_paths, v0)
        qty = np.zeros((len(inst), n_paths))
        paid = np.zeros(n_paths)
        for i in range(steps + 1):
            tgt_g = opt_greeks(target, i, names)                                          # of the SOLD option: the book is short it
            if i == steps:
                new = np.zeros_like(qty)                                                  # liquidate
            else:
                Mrows = []
                for j, o in enumerate(inst):
                    Mrows.append(np.array([1.0 if n == "delta" else 0.0 for n in names])[:, None] * np.ones((1, n_paths)) if o is None else opt_greeks(o, i, names))
                M = np.stack(Mrows, axis=1)                                               # [targets, instruments, paths]
                rhs = tgt_g                                                              # hedge q so that  M q = target greeks (we are short the target: hedge = +target greeks)
                new = np.linalg.solve(np.transpose(M, (2, 0, 1)), rhs.T[..., None])[..., 0].T if len(names) > 1 else rhs / M[0]
                new = np.where(np.isfinite(new), new, qty)
                if tolerance > 0 and i > 0:
                    net = tgt_g - np.einsum("tjp,jp->tp", M, qty)
                    trig = (np.abs(net) > tolerance * np.maximum(np.abs(tgt_g), 1e-12)).any(axis=0)
                    new = np.where(trig[None, :], new, qty)
            trade = new - qty
            for j, o in enumerate(inst):
                px = S[:, i] if o is None else opt_price(o, i)
                cost = (c_sh if o is None else c_op) * np.abs(trade[j]) * px
                cash = cash - trade[j] * px - cost
                paid += cost
            qty = new
            if i < steps:
                cash = cash * math.exp(r * dt) + qty[0] * S[:, i] * (math.exp(q * dt) - 1.0)
        final = cash - opt_price(target, steps)                                           # liquidate the hedge (qty 0 after the last step) and pay the sold option's value
        res[lv] = {"mean": float(final.mean() / v0), "std": float(final.std(ddof=1) / v0), "se_mean": float(final.std(ddof=1) / v0 / math.sqrt(n_paths)), "cost_mean": float(paid.mean() / v0),
                   "q05": float(np.quantile(final, 0.05) / v0), "q95": float(np.quantile(final, 0.95) / v0), "worst": float(final.min() / v0), "n_paths": int(n_paths), "pnl": final / v0}
    return {"initial_option_value": v0, "levels": res, "horizon": horizon, "steps": steps, "cost_bps": cost_bps, "option_cost_bps": option_cost_bps if option_cost_bps is not None else 5.0 * cost_bps,
            "tolerance": tolerance, "model": {"kappa": kappa, "sigma_bar": sigma_bar, "nu": nu, "rho": rho}}


# ================================================================================================================ RL hedging
class HedgeMDP:
    """The finite MDP of hedging a short European call on a log-spot grid. Dates ``0..N`` (``N`` hedging decisions), spot nodes ``S_j = S0 e^{(j - jmid) dx}``, holdings ``h in {0, 1/(H-1), ..., 1}`` (shares per
    option; calls only), transition kernel ``P[j, j']`` the probability that the log-spot moves to node ``j'`` (the lognormal increment integrated over the cell, with the drift ``mu`` of the physical measure
    and the mass beyond the grid sent to the edge nodes). Reward at date ``t`` for the decision ``h_new`` made at node ``j`` and realised at ``j'``: ``dW - (lam/2) dW^2`` with
    ``dW = h_new (S_{j'} - S_j) - (C_{t+1}(S_{j'}) - C_t(S_j)) - cost S_j |h_new - h_old|`` (the call's Black-Scholes value ``C_t`` at the nodes, ``sigma`` the model volatility, rates and dividends zero; the
    final liquidation pays ``cost S |h|`` at the end). Dates are equal steps of length ``dt = T / N``. The initial holding is 0."""

    def __init__(self, S0=100.0, K=100.0, T=0.25, sigma=0.2, N=10, n_nodes=41, n_hold=11, cost=0.002, lam=1.0, mu=0.0, width=4.0):
        if not (N >= 2 and n_nodes >= 9 and n_hold >= 3 and cost >= 0 and lam >= 0 and sigma > 0 and T > 0):
            raise ValueError("need N >= 2, n_nodes >= 9, n_hold >= 3, non-negative cost and lam, positive sigma and T")
        self.S0, self.K, self.T, self.sigma, self.N, self.cost, self.mu = float(S0), float(K), float(T), float(sigma), int(N), float(cost), float(mu)
        self.dt = T / N
        half = width * sigma * math.sqrt(T)
        self.x = np.linspace(-half, half, n_nodes)                                      # log-moneyness nodes relative to S0
        self.S = S0 * np.exp(self.x)
        self.holds = np.linspace(0.0, 1.0, n_hold)
        premium = float(bsm_price(S0, K, T, 0.0, 0.0, sigma, True))
        self.lam = float(lam) / premium                                                   # risk aversion per dollar: 'lam' is in units of the premium
        dx = self.x[1] - self.x[0]
        edges = np.r_[-np.inf, 0.5 * (self.x[1:] + self.x[:-1]), np.inf]
        P = np.empty((n_nodes, n_nodes))
        m = (mu - 0.5 * sigma ** 2) * self.dt
        sd = sigma * math.sqrt(self.dt)
        for j in range(n_nodes):
            P[j] = np.diff(norm.cdf((edges - self.x[j] - m) / sd))
        self.P = P / P.sum(axis=1, keepdims=True)
        self.dx = dx
        tau = np.maximum(T - np.arange(N + 1) * self.dt, 1e-12)
        self.C = np.stack([bsm_price(self.S, K, t, 0.0, 0.0, sigma, True) if t > 1e-11 else np.maximum(self.S - K, 0.0) for t in tau])          # [N + 1, nodes]
        self.bs_delta = np.stack([bsm_greeks(self.S, K, t, 0.0, 0.0, sigma, True)["delta"] if t > 1e-11 else (self.S > K).astype(float) for t in tau])

    def reward(self, t: int, j: int, jn, h_old, h_new):
        """Vectorised step reward (arrays broadcast)."""
        dS = self.S[jn] - self.S[j]
        dC = self.C[t + 1][jn] - self.C[t][j]
        dW = h_new * dS - dC - self.cost * self.S[j] * np.abs(h_new - h_old)
        if t + 1 == self.N:
            dW = dW - self.cost * self.S[jn] * np.abs(h_new)                                # liquidate the hedge at the last date
        return dW - 0.5 * self.lam * dW ** 2

    def solve_dp(self) -> dict:
        """Backward induction: ``V_t(j, a) = max_{a'} sum_{j'} P[j, j'] (r_t + V_{t+1}(j', a'))`` with ``a`` the current holding index. Returns the value ``V`` ``[N + 1, nodes, holds]`` and the greedy policy."""
        n, H = len(self.S), len(self.holds)
        V = np.zeros((self.N + 1, n, H))
        pol = np.zeros((self.N, n, H), dtype=int)
        jj = np.arange(n)
        for t in range(self.N - 1, -1, -1):
            for a in range(H):
                Q = np.empty((n, H))
                for b in range(H):
                    R = self.reward(t, jj[:, None], jj[None, :], self.holds[a], self.holds[b])            # [j, j']
                    Q[:, b] = (self.P * (R + V[t + 1][:, b][None, :])).sum(axis=1)
                pol[t, :, a] = Q.argmax(axis=1)
                V[t, :, a] = Q.max(axis=1)
        return {"V": V, "policy": pol}

    def policy_value(self, policy: np.ndarray) -> np.ndarray:
        """Exact expected total reward ``V_t(j, a)`` of following ``policy`` (``[N, nodes, holds]`` of holding indices) from every state of the MDP, by backward recursion: the yardstick that does not depend
        on simulation, so 'the learned policy is optimal in the MDP' can be tested without noise (``V_dp >= V_policy`` everywhere, with equality for the optimal policy)."""
        n, H = len(self.S), len(self.holds)
        V = np.zeros((self.N + 1, n, H))
        jj = np.arange(n)
        for t in range(self.N - 1, -1, -1):
            for a in range(H):
                b = policy[t, :, a]                                                       # [j] the chosen holding index at each node
                R = self.reward(t, jj[:, None], jj[None, :], self.holds[a], self.holds[b][:, None])
                V[t, :, a] = (self.P * (R + V[t + 1][jj[None, :], b[:, None]])).sum(axis=1)
        return V

    def q_learning(self, n_rounds: int = 300, batch: int = 4000, eps0: float = 1.0, eps_min: float = 1.0, lr_power: float = 1.0, seed: int = 0) -> dict:
        """Tabular Q-learning from sampled transitions: the learner never sees ``P`` or the reward formula, only simulated ``(date, state, action, reward, next state)`` tuples.

        Dates are learned BACKWARD (``N - 1`` first; the table of date ``t + 1`` is frozen while date ``t`` learns from it: the finite-horizon form of Q-learning, whose targets are then
        stationary). Per date ``n_rounds`` rounds of ``batch`` samples; the state-holding pair is drawn uniformly (exploring starts) and the action by an epsilon-greedy behaviour policy decaying from
        ``eps0`` to ``eps_min`` (default 1: uniformly random actions, which an off-policy learner learns the optimal policy from and which visits every cell as the convergence theorem requires). The
        update ``Q <- Q + (target - Q) / (1 + visits)^lr_power`` with ``lr_power = 1`` is the running sample average of the Bellman targets (cells hit several times in a round are updated with
        the mean of their targets). Returns the Q table ``[N, nodes, holds, holds]`` and the visit counts."""
        rng = np.random.default_rng(seed)
        n, H = len(self.S), len(self.holds)
        Q = np.zeros((self.N, n, H, H))
        visits = np.zeros((self.N, n, H, H))
        cum = np.cumsum(self.P, axis=1)
        for t in range(self.N - 1, -1, -1):
            Qt = Q[t].reshape(-1)
            vt = visits[t].reshape(-1)
            for rd in range(n_rounds):
                eps = max(eps_min, eps0 - (eps0 - eps_min) * rd / max(n_rounds * 0.7, 1))
                j = rng.integers(0, n, batch)
                a = rng.integers(0, H, batch)
                greedy = Q[t, j, a].argmax(axis=1)
                act = np.where(rng.random(batch) < eps, rng.integers(0, H, batch), greedy)
                u = rng.random(batch)
                jn = np.minimum((cum[j] < u[:, None]).sum(axis=1), n - 1)
                r = self.reward(t, j, jn, self.holds[a], self.holds[act])
                nxt = 0.0 if t == self.N - 1 else Q[t + 1, jn, act].max(axis=1)
                key = (j * H + a) * H + act
                cnt = np.bincount(key, minlength=n * H * H)
                tsum = np.bincount(key, weights=r + nxt, minlength=n * H * H)
                hit = cnt > 0
                lr = 1.0 / (1.0 + vt[hit]) ** lr_power
                Qt[hit] += np.minimum(lr * cnt[hit], 1.0) * (tsum[hit] / cnt[hit] - Qt[hit])
                vt[hit] += cnt[hit]
        return {"Q": Q, "visits": visits, "policy": Q.argmax(axis=3)}

    # ---------------------------------------------------------------------------------------------------------- evaluation
    @checked_counts(positive=('n_paths',), whole=('n_paths',))
    def evaluate_on_gbm(self, policy: np.ndarray, n_paths: int = 20000, seed: int = 1, rule: str = "table") -> dict:
        """Run a rule on CONTINUOUS geometric Brownian motion paths (the policy reads the nearest node of the grid): the hedged wealth change summed over dates with proportional cost, per unit of the premium.
        ``rule``: ``'table'`` (the given policy table ``[N, nodes, holds]`` indexed by the current holding), ``'delta'`` (the BS delta each date), ``'none'``. Returns mean, std, the certainty
        equivalent under the exponential utility with the MDP's risk aversion and the trading cost paid."""
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n_paths, self.N))
        logS = np.log(self.S0) + np.cumsum(np.hstack([np.zeros((n_paths, 1)), (self.mu - 0.5 * self.sigma ** 2) * self.dt + self.sigma * math.sqrt(self.dt) * z]), axis=1)
        S = np.exp(logS)
        h = np.zeros(n_paths)
        hi = 0 * np.zeros(n_paths, dtype=int)
        total = np.zeros(n_paths)
        paid = np.zeros(n_paths)
        prem = float(self.C[0][np.argmin(abs(self.x))])
        for t in range(self.N):
            jn = np.abs(np.log(S[:, t, None] / self.S0) - self.x[None, :]).argmin(axis=1)
            if rule == "table":
                hi = policy[t, jn, hi]
                new = self.holds[hi]
            elif rule == "delta":
                new = np.clip(np.interp(np.log(S[:, t] / self.S0), self.x, self.bs_delta[t]), 0, 1)
            else:
                new = np.zeros(n_paths)
            fee = self.cost * S[:, t] * np.abs(new - h)
            c_now = np.interp(np.log(S[:, t] / self.S0), self.x, self.C[t])
            c_nxt = np.interp(np.log(S[:, t + 1] / self.S0), self.x, self.C[t + 1]) if t + 1 < self.N else np.maximum(S[:, t + 1] - self.K, 0.0)
            total += new * (S[:, t + 1] - S[:, t]) - (c_nxt - c_now) - fee
            paid += fee
            h = new
        fee_end = self.cost * S[:, -1] * np.abs(h)
        total -= fee_end
        paid += fee_end
        ce = -math.log(np.mean(np.exp(-self.lam * total))) / self.lam if self.lam > 0 else float(total.mean())
        return {"mean": float(total.mean() / prem), "std": float(total.std(ddof=1) / prem), "certainty_equivalent": float(ce / prem), "cost": float(paid.mean() / prem), "n_paths": int(n_paths), "rule": rule}


@checked_counts(positive=('n_hold',), whole=('n_hold',))
def rl_hedge(S0=100.0, K=100.0, T=0.25, sigma=0.2, N=10, n_nodes=33, n_hold=9, cost=0.002, lam=1.0, mu=0.0, n_rounds=300, batch=3000, seed=0, eval_paths=20000) -> dict:
    """Solve the hedging MDP by dynamic programming and by tabular Q-learning and compare both with the Black-Scholes delta hedge on continuous paths. Also returns the agreement of the learned and optimal
    policies (share of the states visited by the optimal policy on which they choose the same holding) and the Q-learning error in value at the start state."""
    mdp = HedgeMDP(S0, K, T, sigma, N, n_nodes, n_hold, cost, lam, mu)
    dp = mdp.solve_dp()
    ql = mdp.q_learning(n_rounds, batch, seed=seed)
    j0 = int(np.argmin(np.abs(mdp.x)))
    v_dp = float(dp["V"][0][j0, 0])
    q0 = ql["Q"][0][j0, 0]
    v_ql = float(q0.max())
    agree = float(np.mean(ql["policy"] == dp["policy"]))
    rows = {"dp": mdp.evaluate_on_gbm(dp["policy"], eval_paths, seed + 1, "table"), "q_learning": mdp.evaluate_on_gbm(ql["policy"], eval_paths, seed + 1, "table"),
            "delta": mdp.evaluate_on_gbm(dp["policy"], eval_paths, seed + 1, "delta"), "no_hedge": mdp.evaluate_on_gbm(dp["policy"], eval_paths, seed + 1, "none")}
    return {"rules": rows, "value_dp": v_dp, "value_q_learning": v_ql, "value_error": v_ql - v_dp, "policy_agreement_all_states": agree,
            "grid": {"nodes": int(n_nodes), "holds": int(n_hold), "dates": int(N)}, "cost": cost, "q_updates": int(ql["visits"].sum())}
