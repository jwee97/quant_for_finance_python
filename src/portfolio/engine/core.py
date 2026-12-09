"""One constraint model and one convex formulation behind every allocator of the portfolio engine (MASTER_SPEC section 18).

**Problem.**  Weights ``w`` are fractions of capital, ``mu`` and ``Sigma`` refer to the same holding period, and the engine maximises

    U(w) = mu'w - (lambda / 2) w'Sigma w - c'|w - w0| - (1/2) (w - w0)' diag(k) (w - w0) - b's - delta'|w|

over the constraint set below, with ``w0`` the book held now, ``c`` a proportional trading cost per unit traded (commission, half-spread), ``k`` a quadratic (temporary-impact) cost, ``s = max(-w, 0)`` the
short book charged the borrow rate ``b`` and ``delta`` a per-name holding penalty (the worst-case loss of expected return when each forecast may be off by ``delta_i``; see ``robust``). Every term is a
fraction of capital over the holding period, so they are commensurable.

**Constraints** (:class:`EngineConstraints`, which extends the existing :class:`src.portfolio.constraints.Constraints` without changing it): position bounds (per name or common), net exposure (equality or
band), gross leverage, margin budget (``sum m_i |w_i| <= M``), group caps, an L1 turnover cap, liquidity (position <= a share of average daily dollar volume; trade <= a participation rate), borrow (a
short-availability cap per name, a cap on the whole short book) and factor exposure bands (``lo <= B'w <= hi``).

**Formulation.**  The absolute values are replaced by auxiliary variables ``u >= |w|``, ``v >= |w - w0|`` and ``s >= max(-w, 0)`` that exist only when a cost or a limit needs them; the objective is then a
convex quadratic programme in ``x = [w, u, v, s]`` with linear constraints ``l <= A x <= u``, solved by the primal-dual interior-point method of :mod:`src.equity.qp` (``solve_qp_ipm``; the ADMM solver of
the same module is the fallback and is labelled when used). Because every constraint is a row, **the multipliers are shadow prices**: ``y_r`` is the derivative of the optimal utility with respect to the
limit of row ``r`` (checked against finite differences in the tests).

**Certificates.**  :func:`kkt_certificate` recomputes stationarity, primal feasibility, dual signs and complementary slackness from the returned point and multipliers, without trusting the solver's own
status. An infeasible constraint set is detected by a linear programme before the objective is touched and is diagnosed by an elastic programme that reports which constraint families conflict and by how
much (:func:`diagnose_infeasibility`): the engine never returns a corner solution of an impossible problem.
"""

from __future__ import annotations

import threading
import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from ...equity.qp import solve_qp, solve_qp_ipm
from ..constraints import Constraints

VERSION = "portfolio-engine-core-v1"


class _SerialBlas:
    """Reference-counted single-thread BLAS context. ``threadpoolctl`` changes a PROCESS-wide setting and restores what it saw on entry, so two overlapping requests of a threaded server could leave BLAS at one
    thread for good (A enters and records 4, B enters and records 1, A exits and restores 4, B exits and restores 1). Here the first entrant's control object holds the true original limits and is restored by
    the LAST one out; every entrant also applies the limit itself and restores its own control on exit, so the context is correct whether the BLAS in use keeps its limit per process or per thread (both
    behaviours were observed across builds and test sessions)."""

    _lock = threading.Lock()
    _count = 0
    _shared = None
    _local = threading.local()

    def __enter__(self):
        try:
            from threadpoolctl import threadpool_limits
        except ImportError:                                                           # pragma: no cover - threadpoolctl is a scikit-learn dependency
            threadpool_limits = None
        with self._lock:
            own = None if threadpool_limits is None else threadpool_limits(limits=1, user_api="blas")
            if _SerialBlas._count == 0:
                _SerialBlas._shared = own
            _SerialBlas._count += 1
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = self._local.stack = []
        stack.append(own)
        return self

    def __exit__(self, *exc):
        own = self._local.stack.pop()
        with self._lock:
            _SerialBlas._count -= 1
            if own is not None and own is not _SerialBlas._shared:
                own.restore_original_limits()
            if _SerialBlas._count == 0:
                if _SerialBlas._shared is not None:
                    _SerialBlas._shared.restore_original_limits()
                _SerialBlas._shared = None
        return False


def blas_serial(size: int = 10 ** 9, threshold: int = 0):
    """A context in which BLAS uses ONE thread (see :class:`_SerialBlas`) when ``size >= threshold`` (a no-op context otherwise: entering the thread-pool control costs milliseconds).

    Why: the interior-point method factorises dense systems of a few hundred unknowns; on a machine whose cores are shared with other processes a multi-threaded BLAS spins waiting for its siblings, and
    a 320 x 320 factorisation that takes 1.5 ms alone took 1.4 s (a 17 s solve instead of 0.2 s, measured with OPENBLAS_NUM_THREADS=4 on a shared 4-core machine). The systems here are too small to gain from threads."""
    return _SerialBlas() if size >= threshold else nullcontext()


FAMILIES = ("position", "budget", "leverage", "margin", "group", "turnover", "borrow", "factor", "liquidity", "aux")
TOL_ACTIVE = 1e-7


@dataclass
class EngineConstraints(Constraints):
    """The constraint set of the engine: everything of :class:`Constraints` (``min_weight``, ``max_weight``, ``gross_leverage``, ``net_exposure``, ``group_limits``, ``group_map``, ``max_turnover``) plus

    ``lower`` / ``upper``      per-name bounds overriding ``min_weight`` / ``max_weight`` (dict name -> value)
    ``net_min`` / ``net_max``  a band for the net exposure; when either is given the equality ``net_exposure`` is dropped
    ``group_min``              lower bounds on the net exposure of a group
    ``adv`` / ``capital``      average daily dollar volume per name and the capital of the book: needed by the two liquidity limits
    ``max_adv_share``          ``|w_i| * capital <= max_adv_share * adv_i`` (position size against volume)
    ``max_participation``      ``|w_i - w0_i| * capital <= max_participation * adv_i`` (trade size against volume)
    ``short_available``        per-name cap on the short position as a fraction of capital (borrow availability; ``0`` forbids shorting the name)
    ``max_short_total``        cap on the whole short book ``sum max(-w_i, 0)``
    ``margin_rate`` / ``margin_budget``  ``sum_i m_i |w_i| <= margin_budget``
    ``factor_loadings`` / ``factor_lower`` / ``factor_upper``  ``lo_k <= sum_i B_ik w_i <= hi_k`` for each factor ``k``
    """

    lower: dict | None = None
    upper: dict | None = None
    net_min: float | None = None
    net_max: float | None = None
    group_min: dict = field(default_factory=dict)
    adv: dict | None = None
    capital: float | None = None
    max_adv_share: float | None = None
    max_participation: float | None = None
    short_available: dict | None = None
    max_short_total: float | None = None
    margin_rate: dict | None = None
    margin_budget: float | None = None
    factor_loadings: pd.DataFrame | None = None
    factor_lower: dict | None = None
    factor_upper: dict | None = None

    @classmethod
    def from_constraints(cls, c: Constraints) -> "EngineConstraints":
        """An engine constraint set equal to an existing :class:`Constraints` (every field copied)."""
        return cls(min_weight=c.min_weight, max_weight=c.max_weight, gross_leverage=c.gross_leverage, net_exposure=c.net_exposure, group_limits=dict(c.group_limits), group_map=dict(c.group_map),
                   max_turnover=c.max_turnover, long_only=c.long_only)

    def lower_vec(self, assets) -> np.ndarray:
        return np.array([float((self.lower or {}).get(a, self.min_weight)) for a in assets])

    def upper_vec(self, assets) -> np.ndarray:
        return np.array([float((self.upper or {}).get(a, self.max_weight)) for a in assets])

    def liquidity_caps(self, assets) -> np.ndarray | None:
        """``max_adv_share * adv_i / capital`` (position cap per name), ``0`` for a name with no volume."""
        if self.max_adv_share is None:
            return None
        if self.adv is None or self.capital is None or self.capital <= 0:
            raise ValueError("the position-versus-volume limit needs the average daily dollar volume of each name and the capital of the book")
        v = np.array([max(float(self.adv.get(a, 0.0)), 0.0) for a in assets])
        return self.max_adv_share * v / float(self.capital)

    def trade_caps(self, assets) -> np.ndarray | None:
        if self.max_participation is None:
            return None
        if self.adv is None or self.capital is None or self.capital <= 0:
            raise ValueError("the participation limit needs the average daily dollar volume of each name and the capital of the book")
        v = np.array([max(float(self.adv.get(a, 0.0)), 0.0) for a in assets])
        return self.max_participation * v / float(self.capital)

    def net_band(self) -> tuple[float, float] | None:
        """(low, high) of the net exposure: equal when the equality is in force, ``None`` when it is free."""
        if self.net_min is not None or self.net_max is not None:
            return (-np.inf if self.net_min is None else float(self.net_min), np.inf if self.net_max is None else float(self.net_max))
        if self.net_exposure is not None:
            return float(self.net_exposure), float(self.net_exposure)
        return None


@dataclass
class Objective:
    """Utility ``mu'w - (lambda/2) w'Sigma w - costs`` of one allocation problem (units: returns over the holding period)."""

    cov: pd.DataFrame
    mu: pd.Series | None = None
    risk_aversion: float = 5.0
    w0: pd.Series | None = None
    linear_cost: float | pd.Series = 0.0         # per unit of traded weight
    quad_cost: float | pd.Series = 0.0           # k_i: cost (1/2) k_i d_i^2
    borrow_cost: float | pd.Series = 0.0         # per unit of short weight, per holding period
    holding_penalty: float | pd.Series = 0.0     # delta_i |w_i|

    def vec(self, name: str, assets) -> np.ndarray:
        v = getattr(self, name)
        if isinstance(v, pd.Series):
            return v.reindex(assets).fillna(0.0).to_numpy(dtype=float)
        return np.full(len(assets), float(v))


@dataclass
class System:
    assets: list
    layout: dict
    nv: int
    A: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    family: list
    label: list
    abs_cols: np.ndarray                    # column index of |w_i| (``w_i`` itself for a book that cannot be short)
    long_only: bool


@dataclass
class Solution:
    status: str                              # optimal | infeasible | failed
    weights: pd.Series | None
    utility: float | None = None
    components: dict = field(default_factory=dict)
    kkt: dict = field(default_factory=dict)
    residuals: dict = field(default_factory=dict)
    binding: list = field(default_factory=list)
    solver: dict = field(default_factory=dict)
    infeasibility: dict | None = None
    reason: str = ""
    internal: dict = field(default_factory=dict, repr=False)        # x, y, system, P, q: for sensitivities and tests (not serialised)

    def as_dict(self) -> dict:
        return {"status": self.status, "reason": self.reason, "weights": None if self.weights is None else {str(k): float(v) for k, v in self.weights.items()}, "utility": self.utility,
                "components": self.components, "kkt": self.kkt, "residuals": self.residuals, "binding": self.binding, "solver": self.solver, "infeasibility": self.infeasibility}


# ------------------------------------------------------------------------------------------------------------------------------------------------
# assembly of the linear constraints
# ------------------------------------------------------------------------------------------------------------------------------------------------
def _needs(cons: EngineConstraints, obj: Objective, assets, w0: np.ndarray) -> tuple[bool, bool, bool]:
    lo = cons.lower_vec(assets)
    long_only = bool((lo >= 0).all()) and cons.short_available is None
    c, kq = obj.vec("linear_cost", assets), obj.vec("quad_cost", assets)
    need_v = bool((c > 0).any()) or cons.max_turnover is not None
    need_s = (not long_only) and (bool((obj.vec("borrow_cost", assets) > 0).any()) or cons.max_short_total is not None)
    return need_v, need_s, long_only


def build_system(assets, cons: EngineConstraints, obj: Objective, w0: np.ndarray) -> System:
    """The rows ``lo <= A x <= hi`` over ``x = [w, u?, v?, s?]`` with a family label on each (so a multiplier or a violation can be attributed)."""
    n = len(assets)
    need_v, need_s, long_only = _needs(cons, obj, assets, w0)
    penalty = bool((obj.vec("holding_penalty", assets) > 0).any())
    gross_needed = cons.gross_leverage is not None and not long_only
    margin_needed = cons.margin_budget is not None and cons.margin_rate is not None
    need_u = (not long_only) and (gross_needed or penalty or margin_needed)
    layout, cur = {"w": slice(0, n)}, n
    for name, flag in (("u", need_u), ("v", need_v), ("s", need_s)):
        if flag:
            layout[name] = slice(cur, cur + n)
            cur += n
    nv = cur
    rows, lo, hi, fam, lab = [], [], [], [], []

    def add(coefs: dict, l: float, h: float, family: str, label: str):
        if not np.isfinite(l) and not np.isfinite(h):
            return
        r = np.zeros(nv)
        for col, val in coefs.items():
            r[col] += val
        rows.append(r)
        lo.append(l)
        hi.append(h)
        fam.append(family)
        lab.append(label)

    W = lambda i: i                                       # noqa: E731
    lower, upper = cons.lower_vec(assets), cons.upper_vec(assets)
    if (lower > upper + 1e-12).any():
        bad = [assets[i] for i in np.where(lower > upper + 1e-12)[0]]
        raise ValueError(f"the lower bound exceeds the upper bound for {bad}")
    for i, a in enumerate(assets):
        add({W(i): 1.0}, lower[i], upper[i], "position", f"position bound {a}")
    cap = cons.liquidity_caps(assets)
    if cap is not None:
        for i, a in enumerate(assets):
            add({W(i): 1.0}, -cap[i], cap[i], "liquidity", f"position vs volume {a}")
    tcap = cons.trade_caps(assets)
    if tcap is not None:
        for i, a in enumerate(assets):
            add({W(i): 1.0}, w0[i] - tcap[i], w0[i] + tcap[i], "liquidity", f"participation {a}")
    if cons.short_available is not None:
        for i, a in enumerate(assets):
            add({W(i): 1.0}, -max(float(cons.short_available.get(a, 0.0)), 0.0), np.inf, "borrow", f"short availability {a}")
    band = cons.net_band()
    if band is not None:
        add({W(i): 1.0 for i in range(n)}, band[0], band[1], "budget", "net exposure")
    absc = np.arange(n) if "u" not in layout else np.arange(layout["u"].start, layout["u"].stop)
    if "u" in layout:
        for i, a in enumerate(assets):
            add({absc[i]: 1.0, W(i): -1.0}, 0.0, np.inf, "aux", f"u>=w {a}")
            add({absc[i]: 1.0, W(i): 1.0}, 0.0, np.inf, "aux", f"u>=-w {a}")
    redundant_gross = long_only and band is not None and band[1] <= float(cons.gross_leverage if cons.gross_leverage is not None else np.inf) + 1e-12 and not (cons.lower_vec(assets) < 0).any()
    if cons.gross_leverage is not None and not redundant_gross:                        # a long-only book with net exposure <= the gross limit cannot breach it: the row would only duplicate the budget row
        add({absc[i]: 1.0 for i in range(n)}, -np.inf, float(cons.gross_leverage), "leverage", "gross leverage")
    if margin_needed:
        m = np.array([float(cons.margin_rate.get(a, 0.0)) for a in assets])
        add({absc[i]: m[i] for i in range(n)}, -np.inf, float(cons.margin_budget), "margin", "margin budget")
    for key, members in cons.groups(assets).items():
        add({W(i): 1.0 for i in members}, float(cons.group_min.get(key, -np.inf)), float(cons.group_limits[key]), "group", f"group {key}")
    for key, floor in cons.group_min.items():
        if key not in cons.group_limits:
            members = [i for i, a in enumerate(assets) if cons.group_map.get(a) == key]
            if members:
                add({W(i): 1.0 for i in members}, float(floor), np.inf, "group", f"group {key}")
    if "v" in layout:
        vc = np.arange(layout["v"].start, layout["v"].stop)
        for i, a in enumerate(assets):
            add({vc[i]: 1.0, W(i): -1.0}, -w0[i], np.inf, "aux", f"v>=w-w0 {a}")
            add({vc[i]: 1.0, W(i): 1.0}, w0[i], np.inf, "aux", f"v>=w0-w {a}")
        if cons.max_turnover is not None:
            add({vc[i]: 1.0 for i in range(n)}, -np.inf, float(cons.max_turnover), "turnover", "turnover (L1)")
    if "s" in layout:
        sc = np.arange(layout["s"].start, layout["s"].stop)
        for i, a in enumerate(assets):
            add({sc[i]: 1.0, W(i): 1.0}, 0.0, np.inf, "aux", f"s>=-w {a}")
            add({sc[i]: 1.0}, 0.0, np.inf, "aux", f"s>=0 {a}")
        if cons.max_short_total is not None:
            add({sc[i]: 1.0 for i in range(n)}, -np.inf, float(cons.max_short_total), "borrow", "total short book")
    if cons.factor_loadings is not None:
        B = cons.factor_loadings.reindex(assets).fillna(0.0)
        for k, f in enumerate(B.columns):
            lo_k = (cons.factor_lower or {}).get(f, -np.inf)
            hi_k = (cons.factor_upper or {}).get(f, np.inf)
            add({W(i): float(B.iloc[i, k]) for i in range(n)}, float(lo_k), float(hi_k), "factor", f"factor exposure {f}")
    A = np.array(rows).reshape(len(rows), nv)
    return System(list(assets), layout, nv, A, np.array(lo, dtype=float), np.array(hi, dtype=float), fam, lab, absc, long_only)


def objective_matrices(assets, obj: Objective, sys_: System, w0: np.ndarray):
    """``(P, q)`` of the minimisation form ``(1/2) x'Px + q'x`` (= minus the utility up to a constant)."""
    n, nv = len(assets), sys_.nv
    cov = obj.cov.reindex(index=assets, columns=assets).to_numpy(dtype=float)
    mu = np.zeros(n) if obj.mu is None else obj.mu.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    k = obj.vec("quad_cost", assets)
    P = np.zeros((nv, nv))
    P[:n, :n] = obj.risk_aversion * (cov + cov.T) / 2.0 + np.diag(k)
    q = np.zeros(nv)
    q[:n] = -mu - k * w0
    c = obj.vec("linear_cost", assets)
    if "v" in sys_.layout:
        q[sys_.layout["v"]] += c
    delta = obj.vec("holding_penalty", assets)
    q[sys_.abs_cols] += delta
    b = obj.vec("borrow_cost", assets)
    if "s" in sys_.layout:
        q[sys_.layout["s"]] += b
    return P, q


def utility_parts(w, obj: Objective, w0, assets) -> dict:
    """Every term of the utility evaluated at a weight vector (no auxiliary variables: ``|.|`` is computed directly)."""
    w = np.asarray(w, dtype=float)
    cov = obj.cov.reindex(index=assets, columns=assets).to_numpy(dtype=float)
    mu = np.zeros(len(w)) if obj.mu is None else obj.mu.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    d = w - w0
    er = float(mu @ w)
    var = float(w @ cov @ w)
    lin = float(obj.vec("linear_cost", assets) @ np.abs(d))
    quad = float(0.5 * (obj.vec("quad_cost", assets) * d) @ d)
    bor = float(obj.vec("borrow_cost", assets) @ np.maximum(-w, 0.0))
    hold = float(obj.vec("holding_penalty", assets) @ np.abs(w))
    util = er - 0.5 * obj.risk_aversion * var - lin - quad - bor - hold
    return {"expected_return": er, "volatility": float(np.sqrt(max(var, 0.0))), "variance_penalty": 0.5 * obj.risk_aversion * var, "trading_cost": lin, "impact_cost": quad, "borrow_cost": bor,
            "holding_penalty": hold, "utility": util, "gross": float(np.abs(w).sum()), "net": float(w.sum()), "turnover": float(np.abs(d).sum())}


# ------------------------------------------------------------------------------------------------------------------------------------------------
# certificates
# ------------------------------------------------------------------------------------------------------------------------------------------------
def kkt_certificate(P, q, A, lo, hi, x, y, tol: float = 1e-6) -> dict:
    """KKT conditions of ``min (1/2)x'Px + q'x  s.t.  lo <= Ax <= hi`` recomputed at ``(x, y)`` with the sign convention that ``y_r > 0`` is a multiplier of the upper bound of row ``r``:

    stationarity ``|Px + q + A'y|``, primal feasibility, dual sign (a positive multiplier needs a finite upper bound, a negative one a finite lower bound) and complementary slackness
    ``|y_r| * distance from row r to the bound its multiplier belongs to``. Stationarity and complementarity are scaled by the problem's own scale ``max(|q|, |Px|, |A'y|)`` (utilities of a portfolio problem are
    of order 1e-4, so an absolute tolerance would accept a 1% error), the constraints by ``1 + |Ax|``."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    Ax = A @ x if len(lo) else np.zeros(0)
    grad = P @ x + q + (A.T @ y if len(lo) else 0.0)
    sc = max(np.abs(q).max(initial=0.0), np.abs(P @ x).max(initial=0.0), np.abs(A.T @ y).max(initial=0.0) if len(lo) else 0.0, 1e-14)        # the problem's own scale: utilities here are ~1e-4
    stat = float(np.abs(grad).max(initial=0.0) / sc)
    prim = float(max(np.maximum(lo - Ax, 0.0).max(initial=0.0), np.maximum(Ax - hi, 0.0).max(initial=0.0)) / (1.0 + np.abs(Ax).max(initial=0.0)))
    ysc = max(np.abs(y).max(initial=0.0), 1.0)
    pos, neg = y > 1e-9 * ysc, y < -1e-9 * ysc
    dual = float(max(((~np.isfinite(hi)) & pos).sum(), ((~np.isfinite(lo)) & neg).sum()))
    hi_s, lo_s = np.where(np.isfinite(hi), hi, 0.0), np.where(np.isfinite(lo), lo, 0.0)
    comp_up = np.where(pos & np.isfinite(hi), y * (hi_s - Ax), 0.0)
    comp_lo = np.where(neg & np.isfinite(lo), -y * (Ax - lo_s), 0.0)
    comp = float(max(np.abs(comp_up).max(initial=0.0), np.abs(comp_lo).max(initial=0.0)) / sc)
    ok = bool(stat <= tol and prim <= tol and dual == 0 and comp <= tol * 10)
    return {"stationarity": stat, "primal_feasibility": prim, "dual_sign_violations": int(dual), "complementarity": comp, "tolerance": tol, "ok": ok}


def diagnose_infeasibility(sys_: System, skip=("aux",)) -> dict:
    """Elastic programme: minimise the total violation ``sum t_r`` of the (non-auxiliary) rows ``lo - t <= Ax <= hi + t``. A positive ``t_r`` names a row that cannot be met together with the others;
    the violation is summed by constraint family. The set of rows with ``t_r > 0`` is not unique when several limits conflict, so it is a diagnosis (one minimal-total-violation repair), not a proof of
    which limit is 'the' cause."""
    m = len(sys_.lo)
    relax = np.array([f not in skip for f in sys_.family])
    idx = np.where(relax)[0]
    k = len(idx)
    nv = sys_.nv
    c = np.concatenate([np.zeros(nv), np.ones(k)])
    rows, rhs = [], []
    for j, r in enumerate(range(m)):
        if relax[r]:
            slot = int(np.where(idx == r)[0][0])
            e = np.zeros(k)
            e[slot] = 1.0
        else:
            e = np.zeros(k)
        if np.isfinite(sys_.hi[r]):
            rows.append(np.concatenate([sys_.A[r], -e]))
            rhs.append(sys_.hi[r])
        if np.isfinite(sys_.lo[r]):
            rows.append(np.concatenate([-sys_.A[r], -e]))
            rhs.append(-sys_.lo[r])
    res = linprog(c, A_ub=np.array(rows), b_ub=np.array(rhs), bounds=[(None, None)] * nv + [(0, None)] * k, method="highs")
    if not res.success:
        return {"computed": False, "message": str(res.message)}
    t = res.x[nv:]
    by_family: dict = {}
    rows_out = []
    for slot, r in enumerate(idx):
        if t[slot] > 1e-9:
            by_family[sys_.family[r]] = by_family.get(sys_.family[r], 0.0) + float(t[slot])
            rows_out.append({"family": sys_.family[r], "constraint": sys_.label[r], "violation": float(t[slot])})
    return {"computed": True, "total_violation": float(t.sum()), "by_family": by_family, "rows": rows_out[:20],
            "note": "one minimal-total-violation repair of the limits; when several limits conflict the split among them is not unique"}


def feasible_point(sys_: System) -> tuple[bool, np.ndarray | None, str]:
    """A linear programme over every row decides whether the constraint set is empty (before any objective is optimised)."""
    rows, rhs = [], []
    eq_rows, eq_rhs = [], []
    for r in range(len(sys_.lo)):
        lo, hi = sys_.lo[r], sys_.hi[r]
        if np.isfinite(lo) and np.isfinite(hi) and abs(hi - lo) < 1e-12:
            eq_rows.append(sys_.A[r])
            eq_rhs.append(lo)
            continue
        if np.isfinite(hi):
            rows.append(sys_.A[r])
            rhs.append(hi)
        if np.isfinite(lo):
            rows.append(-sys_.A[r])
            rhs.append(-lo)
    res = linprog(np.zeros(sys_.nv), A_ub=np.array(rows) if rows else None, b_ub=np.array(rhs) if rows else None, A_eq=np.array(eq_rows) if eq_rows else None, b_eq=np.array(eq_rhs) if eq_rows else None,
                  bounds=[(None, None)] * sys_.nv, method="highs")
    if res.status == 2:
        return False, None, str(res.message).strip()
    if not res.success:
        return True, None, "feasibility programme inconclusive: " + str(res.message).strip()
    return True, res.x, "feasible"


def constraint_residuals(sys_: System, x: np.ndarray) -> dict:
    """Largest violation of the rows of each family at ``x`` (zero when satisfied) -- the number a test or a page quotes as 'constraint satisfaction'."""
    Ax = sys_.A @ x
    viol = np.maximum(np.maximum(sys_.lo - Ax, Ax - sys_.hi), 0.0)
    out: dict = {}
    for f, v in zip(sys_.family, viol):
        out[f] = max(out.get(f, 0.0), float(v))
    out["max"] = float(viol.max(initial=0.0))
    return out


# ------------------------------------------------------------------------------------------------------------------------------------------------
# the solver
# ------------------------------------------------------------------------------------------------------------------------------------------------
def solve(obj: Objective, cons: EngineConstraints | Constraints | None = None, *, tol: float = 1e-7) -> Solution:
    """Maximise the utility of ``obj`` over ``cons``. Returns a :class:`Solution` with ``status`` ``optimal`` (and a KKT certificate), ``infeasible`` (with the diagnosis) or ``failed`` (the solver did
    not return a certified point: the weights are None and the reason says why -- nothing is silently replaced)."""
    t0 = time.perf_counter()
    assets = list(obj.cov.columns)
    n = len(assets)
    if cons is None:
        cons = EngineConstraints(min_weight=0.0, max_weight=1.0, gross_leverage=None)
    elif not isinstance(cons, EngineConstraints):
        cons = EngineConstraints.from_constraints(cons)
    cov = obj.cov.reindex(index=assets, columns=assets).to_numpy(dtype=float)
    if not np.isfinite(cov).all() or (obj.mu is not None and not np.isfinite(obj.mu.reindex(assets).to_numpy(dtype=float)).all()):
        return Solution("failed", None, reason="the forecast or the covariance has missing or infinite values: nothing is optimised on them")
    if obj.risk_aversion < 0:
        raise ValueError("the risk aversion is not negative")
    w0 = np.zeros(n) if obj.w0 is None else obj.w0.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    sys_ = build_system(assets, cons, obj, w0)
    ok, x0, msg = feasible_point(sys_)
    if not ok:
        return Solution("infeasible", None, reason="no book satisfies the constraints: " + msg, infeasibility=diagnose_infeasibility(sys_), solver={"method": "highs (feasibility)"})
    P, q = objective_matrices(assets, obj, sys_, w0)
    with blas_serial(sys_.nv, 120):
        res = solve_qp_ipm(P, q, A=sys_.A, l=sys_.lo, u=sys_.hi, tol=1e-12)
    method = "interior point (primal-dual, Mehrotra)"
    x, y = res.x, res.y
    cert = kkt_certificate(P, q, sys_.A, sys_.lo, sys_.hi, x, y) if np.isfinite(x).all() else {"ok": False}
    if not res.ok or not cert["ok"]:
        alt = solve_qp(P, q, A=sys_.A, l=sys_.lo, u=sys_.hi, eps=1e-10)
        if alt.ok and np.isfinite(alt.x).all():
            cert2 = kkt_certificate(P, q, sys_.A, sys_.lo, sys_.hi, alt.x, alt.y)
            if cert2["ok"] or not cert["ok"]:
                x, y, cert, res, method = alt.x, alt.y, cert2, alt, "ADMM (fallback: the interior-point result was not certified)"
    with blas_serial(sys_.nv, 120):
        x, y, cert = _polish(P, q, sys_, x, y, cert)
    solver = {"method": method, "status": res.status, "iterations": int(res.iterations), "seconds": time.perf_counter() - t0, "n_variables": sys_.nv, "n_rows": int(len(sys_.lo)), "version": VERSION}
    if not np.isfinite(x).all() or not cert.get("ok", False):
        return Solution("failed", None, kkt=cert, solver=solver, reason="the solver did not return a point that satisfies the optimality conditions (" + res.status + "); the problem may be badly scaled or degenerate")
    w = x[:n].copy()
    w[np.abs(w) < 1e-11] = 0.0
    resid = constraint_residuals(sys_, x)
    parts = utility_parts(w, obj, w0, assets)
    binding = []
    for r in range(len(sys_.lo)):
        if sys_.family[r] == "aux":
            continue
        act = abs(y[r]) > TOL_ACTIVE * max(1.0, np.abs(y).max())
        slack_hi = sys_.hi[r] - sys_.A[r] @ x if np.isfinite(sys_.hi[r]) else np.inf
        slack_lo = sys_.A[r] @ x - sys_.lo[r] if np.isfinite(sys_.lo[r]) else np.inf
        if act or min(slack_hi, slack_lo) < 1e-8:
            binding.append({"family": sys_.family[r], "constraint": sys_.label[r], "multiplier": float(y[r]), "side": "upper" if slack_hi < slack_lo else "lower", "slack": float(min(slack_hi, slack_lo))})
    dep = dependent_active_rows(sys_, y)
    solver["shadow_prices_unique"] = bool(dep["unique"])
    solver["dependent_active_rows"] = [row for g in dep["groups"] for row in g["rows"]]
    solver["dependent_groups"] = dep["groups"]
    if not dep["unique"]:
        named = set(solver["dependent_active_rows"])
        for b in binding:
            if b["constraint"] in named:
                b["non_unique"] = True
                b["note"] = "dependent active constraints: the individual shadow price is an arbitrary split; see solver.dependent_groups for the identified sum"
    return Solution("optimal", pd.Series(w, index=assets), parts["utility"], parts, cert, resid, binding, solver, internal={"x": x, "y": y, "system": sys_, "P": P, "q": q, "w0": w0, "assets": assets})


def _polish(P, q, sys_: System, x, y, cert, rel: float = 1e-6):
    """Active-set refinement: treat the rows with a non-zero multiplier as equalities at the bound they sit on, solve the resulting linear KKT system (least squares, so dependent rows are harmless) and keep the
    result only if it is feasible and its KKT certificate is no worse. An interior-point iterate is accurate to about 1e-7 in a degenerate problem; the polished point is exact to rounding."""
    if not np.isfinite(x).all() or not len(y):
        return x, y, cert
    ysc = max(np.abs(y).max(initial=0.0), 1e-300)
    act = np.where(np.abs(y) > rel * ysc)[0]
    if not len(act):
        return x, y, cert
    b = np.where(y[act] > 0, sys_.hi[act], sys_.lo[act])
    if not np.isfinite(b).all():
        return x, y, cert
    Aa = sys_.A[act]
    K = np.block([[P + 1e-14 * np.eye(len(x)) * max(np.abs(P).max(), 1e-14), Aa.T], [Aa, np.zeros((len(act), len(act)))]])
    sol, *_ = np.linalg.lstsq(K, np.concatenate([-q, b]), rcond=None)
    xn = sol[:len(x)]
    yn = np.zeros_like(y)
    yn[act] = sol[len(x):]
    c2 = kkt_certificate(P, q, sys_.A, sys_.lo, sys_.hi, xn, yn)
    better = c2["ok"] and (not cert.get("ok") or max(c2["stationarity"], c2["primal_feasibility"]) <= max(cert["stationarity"], cert["primal_feasibility"]))
    return (xn, yn, c2) if better else (x, y, cert)


def dependent_active_rows(sys_: System, y: np.ndarray, rel: float = 1e-6, tol: float = 1e-9) -> dict:
    """Is the set of rows with a non-zero multiplier linearly independent? When it is not, ``A_a' y = -grad`` has a whole line of solutions and the individual multipliers are an arbitrary split of an
    identified total (a long-only book with net exposure 1 and a gross limit of 1 binds both rows, which are the same function of the weights). Returns the dependent groups with the null vector over the
    rows, and, for the common case of two limits that duplicate each other (a null vector with two non-auxiliary rows of equal and opposite coefficient), the IDENTIFIED sum of their multipliers; the individual
    values must not be read as shadow prices."""
    ysc = max(np.abs(y).max(initial=0.0), 1e-300)
    act = np.where(np.abs(y) > rel * ysc)[0]
    if len(act) < 2:
        return {"unique": True, "groups": []}
    Aa = sys_.A[act]
    u, sv, _ = np.linalg.svd(Aa, full_matrices=True)
    r = int((sv > tol * max(sv.max(initial=0.0), 1.0)).sum())
    null = u[:, r:]
    if null.shape[1] == 0:
        return {"unique": True, "groups": []}
    groups = []
    for j in range(null.shape[1]):
        v = null[:, j]
        v = v / np.abs(v).max()
        idx = [i for i in range(len(act)) if abs(v[i]) > 1e-7]
        main = [i for i in idx if sys_.family[act[i]] != "aux"]
        g = {"rows": [sys_.label[act[i]] for i in main], "aux_rows_involved": int(len(idx) - len(main)), "multipliers": [float(y[act[i]]) for i in main]}
        if len(main) == 2 and abs(v[main[0]] + v[main[1]]) < 1e-7 * abs(v[main[0]]) + 1e-9:
            g["identified_sum"] = float(y[act[main[0]]] + y[act[main[1]]])
            g["note"] = f"'{g['rows'][0]}' and '{g['rows'][1]}' duplicate each other at this solution: only the sum of their shadow prices is identified"
        else:
            g["note"] = "these active limits are linearly dependent at this solution: their individual shadow prices are not identified"
        groups.append(g)
    return {"unique": False, "groups": groups}


def objective_value(x_w, obj: Objective, w0=None) -> float:
    """Utility at a weight vector -- used by tests that compare against independent solvers."""
    assets = list(obj.cov.columns)
    w0v = np.zeros(len(assets)) if w0 is None else np.asarray(w0, dtype=float)
    return utility_parts(np.asarray(x_w, dtype=float), obj, w0v, assets)["utility"]


def check_weights(w: pd.Series, cons: EngineConstraints | Constraints | None, w0: pd.Series | None = None, obj: Objective | None = None, tol: float = 1e-7) -> dict:
    """Constraint satisfaction of ANY weight vector (a heuristic book, a user's book, a solver's): the auxiliary variables are set to ``|w|``, ``|w - w0|`` and ``max(-w, 0)`` and every row is evaluated.
    Returns the largest violation per family, the total, a boolean ``feasible`` and the list of violated constraints. This is how the engine reports on allocators that do not solve a constrained problem
    (hierarchical, risk parity, nested clustering): their books are checked against the same limits as the optimised ones, and a breach is shown, not repaired silently."""
    assets = list(w.index)
    n = len(assets)
    if cons is None:
        cons = EngineConstraints(min_weight=-np.inf, max_weight=np.inf, gross_leverage=None, net_exposure=None)
    elif not isinstance(cons, EngineConstraints):
        cons = EngineConstraints.from_constraints(cons)
    w0v = np.zeros(n) if w0 is None else w0.reindex(assets).fillna(0.0).to_numpy(dtype=float)
    if obj is None:
        obj = Objective(cov=pd.DataFrame(np.eye(n), index=assets, columns=assets), risk_aversion=0.0, linear_cost=1.0 if cons.max_turnover is not None else 0.0,
                        borrow_cost=1.0 if cons.max_short_total is not None else 0.0)
    sys_ = build_system(assets, cons, obj, w0v)
    wv = w.to_numpy(dtype=float)
    x = np.zeros(sys_.nv)
    x[:n] = wv
    if "u" in sys_.layout:
        x[sys_.layout["u"]] = np.abs(wv)
    if "v" in sys_.layout:
        x[sys_.layout["v"]] = np.abs(wv - w0v)
    if "s" in sys_.layout:
        x[sys_.layout["s"]] = np.maximum(-wv, 0.0)
    Ax = sys_.A @ x
    viol = np.maximum(np.maximum(sys_.lo - Ax, Ax - sys_.hi), 0.0)
    out: dict = {}
    for f, v in zip(sys_.family, viol):
        out[f] = max(out.get(f, 0.0), float(v))
    breaches = [{"family": sys_.family[r], "constraint": sys_.label[r], "violation": float(viol[r])} for r in np.argsort(-viol)[:10] if viol[r] > tol and sys_.family[r] != "aux"]
    return {"by_family": {k: v for k, v in out.items() if k != "aux"}, "max": float(max([v for k, v in out.items() if k != "aux"], default=0.0)), "feasible": not breaches, "breaches": breaches}
