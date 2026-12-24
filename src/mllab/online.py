"""Online learning, continual learning, model decay detection and champion-challenger comparison (MASTER_SPEC 14).

**Online learning.** :class:`RLS` is recursive least squares with exponential forgetting ``lambda``: after ``t`` observations its estimate is EXACTLY the minimiser of
``sum_s lambda^(t-s) (y_s - theta'x_s)^2 + delta lambda^t |theta|^2`` (checked against the batch solution to 1e-9), a recursion with no matrix inversion per step. :func:`online_ridge` applies the same weighted
ridge to a panel one DATE at a time (with exponentially forgetting sufficient statistics) and with the point-in-time rule that the label of date ``u`` enters only from ``u + horizon`` on; ``lambda = 1`` is the
expanding-window ridge. :class:`Hedge` aggregates experts by exponential weights (Freund and Schapire): with losses in [0, 1] and learning rate ``eta`` its regret against the best expert in hindsight is at most
``ln(N)/eta + eta T / 8`` (``sqrt(T ln N / 2)`` at ``eta = sqrt(8 ln N / T)``) FOR ANY SEQUENCE of losses: the tests check the bound on random and adversarial sequences. Online learning pays when the world
drifts; in a stable world forgetting only adds noise (both are measured).

**Continual learning.** Learning tasks in sequence without access to the earlier tasks' data (or with only a replay buffer) forgets: :func:`continual_linear` fits a linear model to each task in turn by (a)
fine-tuning alone (the earlier tasks are forgotten), (b) replay (a share of earlier rows is kept), (c) elastic weight consolidation, which in the linear-Gaussian case has the closed form
``theta = (S_B + lam F)^(-1) (m_B + lam F theta_A)`` with ``S_B = X_B'X_B/n_B``, ``m_B = X_B'y_B/n_B`` and ``F`` the curvature (``X_A'X_A/n_A``) of the earlier task: the penalty ``lam/2 (theta - theta_A)' F (theta - theta_A)``
of Kirkpatrick et al. (2017) in its exact quadratic form (checked against a numerical minimiser; ``lam -> infinity`` returns ``theta_A``, ``lam = 0`` the fine-tuned fit). ``forgetting`` is the loss on an earlier task
after learning a later one minus the loss right after learning it.

**Decay detection.** :func:`model_decay` watches the daily rank IC of a model's out-of-sample forecasts with the CUSUM and e-detector of :mod:`src.alphalab.monitor`, reference = the first ``burn_in`` dates.

**Champion versus challenger.** :func:`champion_challenger` compares two models' daily ICs with the anytime-valid sequential comparison of :func:`src.validation.sequential.compare_forecasters` (losses ``(1 - IC)/2``
in [0, 1]), so the comparison may be watched as it accumulates without inflating the error rate.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from ..alphalab import monitor as mo
from ..validation import sequential as sq
from . import core as cm


class RLS:
    """Recursive least squares with forgetting factor ``lam`` and initial regularisation ``delta`` (``P_0 = I / delta``)."""

    def __init__(self, p: int, lam: float = 0.99, delta: float = 1.0):
        if not 0 < lam <= 1 or delta <= 0:
            raise ValueError("lam must lie in (0, 1] and delta be positive")
        self.lam, self.theta, self.P = float(lam), np.zeros(p), np.eye(p) / float(delta)

    def update(self, x, y: float) -> float:
        x = np.asarray(x, float)
        Px = self.P @ x
        k = Px / (self.lam + x @ Px)
        err = float(y - self.theta @ x)
        self.theta = self.theta + k * err
        self.P = (self.P - np.outer(k, Px)) / self.lam
        return err


def batch_forgetting_ridge(X, y, lam: float, delta: float) -> np.ndarray:
    """The minimiser of ``sum_s lam^(t-s) (y_s - theta'x_s)^2 + delta lam^t |theta|^2`` for ``s = 1..t``: what :class:`RLS` computes recursively."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    t = len(y)
    w = lam ** (t - 1 - np.arange(t))
    A = X.T @ (X * w[:, None]) + delta * lam ** t * np.eye(X.shape[1])
    return np.linalg.solve(A, X.T @ (w * y))


def online_ridge(panel: cm.Panel, lam: float = 0.99, alpha: float = 100.0, first_test: int | None = None) -> pd.Series:
    """Forecasts of a ridge whose sufficient statistics decay by ``lam`` per DATE: ``S_t = lam S_(t-1) + X_u'X_u``, ``m_t = lam m_(t-1) + X_u'y_u`` where ``u = t - horizon`` is the newest date whose label has ended;
    the forecast for date ``t`` is ``x_t' (S_t + alpha I)^(-1) m_t``. Features are standardised with the first training window's mean and sd (fixed: no later data moves them)."""
    d = panel.dates
    n = len(d)
    first = int(first_test if first_test is not None else max(int(0.4 * n), 120))
    di = pd.Series(np.arange(n), index=d).reindex(panel.X.index.get_level_values(0)).to_numpy()
    Xv, yv = panel.X.to_numpy(float), panel.y.to_numpy(float)
    ref = di < max(first - panel.horizon, 30)
    mu, sd = Xv[ref].mean(0), Xv[ref].std(0) + 1e-12
    Z = (Xv - mu) / sd
    by_date = [np.where(di == i)[0] for i in range(n)]
    p = Z.shape[1]
    S, m = np.zeros((p, p)), np.zeros(p)
    out = np.full(len(yv), np.nan)
    for t in range(n):
        u = t - int(panel.horizon)
        S, m = lam * S, lam * m
        if u >= 0:
            ix = by_date[u]
            ix = ix[np.isfinite(yv[ix])]
            S += Z[ix].T @ Z[ix]
            m += Z[ix].T @ yv[ix]
        if t >= first:
            th = np.linalg.solve(S + alpha * np.eye(p), m)
            out[by_date[t]] = Z[by_date[t]] @ th
    return pd.Series(out, index=panel.X.index, name="pred")


class Hedge:
    """Exponential weights over ``N`` experts: ``w_i proportional to exp(-eta L_i)``. ``regret_bound(T)`` is ``ln(N)/eta + eta T / 8`` for losses in [0, 1]."""

    def __init__(self, n: int, eta: float):
        if n < 1 or eta <= 0:
            raise ValueError("need at least one expert and a positive learning rate")
        self.n, self.eta, self.cum = int(n), float(eta), np.zeros(int(n))

    def weights(self) -> np.ndarray:
        z = -self.eta * (self.cum - self.cum.min())
        w = np.exp(z)
        return w / w.sum()

    def update(self, losses) -> float:
        losses = np.asarray(losses, float)
        if losses.shape != (self.n,) or losses.min() < 0 or losses.max() > 1:
            raise ValueError("losses must be a vector of N values in [0, 1]")
        w = self.weights()
        self.cum += losses
        return float(w @ losses)

    def regret_bound(self, T: int) -> float:
        return float(np.log(self.n) / self.eta + self.eta * T / 8.0)


def run_hedge(L: np.ndarray, eta: float | None = None) -> dict:
    """Hedge on a ``T x N`` loss matrix in [0, 1]: the learner's cumulative loss, the best expert's, the regret and the bound (``eta`` defaults to ``sqrt(8 ln N / T)``)."""
    L = np.asarray(L, float)
    T, N = L.shape
    eta = float(np.sqrt(8 * np.log(max(N, 2)) / T)) if eta is None else float(eta)
    h = Hedge(N, eta)
    learner = sum(h.update(L[t]) for t in range(T))
    best = float(L.sum(axis=0).min())
    return {"learner_loss": float(learner), "best_expert_loss": best, "regret": float(learner - best), "bound": h.regret_bound(T), "eta": eta, "final_weights": h.weights()}


@checked_counts(positive=('horizon',), whole=('horizon',))
def expert_aggregation(preds: dict, y: pd.Series, horizon: int = 1, eta: float | None = None) -> dict:
    """Online selection among models by their daily rank IC: loss ``(1 - IC)/2`` in [0, 1]; the weight used on date ``t`` is built from the losses of dates ``<= t - horizon`` (complete labels). Returns the
    regret of the aggregated forecaster against the best single model IN HINDSIGHT, in these losses, with the bound."""
    ics = pd.DataFrame({k: cm.daily_ic(p, y) for k, p in preds.items()}).dropna()
    L = ((1 - ics) / 2).clip(0, 1).to_numpy()
    T, N = L.shape
    eta = float(np.sqrt(8 * np.log(max(N, 2)) / T)) if eta is None else eta
    cum = np.zeros(N)
    total, W = 0.0, np.zeros((T, N))
    for t in range(T):
        if t - horizon >= 0:
            cum = L[: t - horizon + 1].sum(axis=0)
        w = np.exp(-eta * (cum - cum.min()))
        w /= w.sum()
        W[t] = w
        total += float(w @ L[t])
    best = float(L.sum(axis=0).min())
    return {"learner_loss": total, "best_model_loss": best, "regret": total - best, "bound_no_delay": float(np.log(N) / eta + eta * T / 8), "weights": pd.DataFrame(W, index=ics.index, columns=ics.columns), "mean_ic_aggregate": float(np.mean(1 - 2 * np.array([W[t] @ L[t] for t in range(T)]))),
            "mean_ic_models": {k: float(ics[k].mean()) for k in ics.columns}}


# ------------------------------------------------------------------------------------------------------------------ continual learning
def ewc_solution(S_b, m_b, theta_a, F, lam: float) -> np.ndarray:
    """``argmin 1/2 theta'S_b theta - m_b'theta + lam/2 (theta - theta_a)' F (theta - theta_a)`` = ``(S_b + lam F)^(-1) (m_b + lam F theta_a)``."""
    S_b, F = np.asarray(S_b, float), np.asarray(F, float)
    return np.linalg.solve(S_b + lam * F, np.asarray(m_b, float) + lam * F @ np.asarray(theta_a, float))


def continual_linear(tasks: list, strategy: str = "finetune", lam: float = 100.0, replay_frac: float = 0.2, ridge: float = 1e-6, seed: int = 0) -> dict:
    """Learn ``tasks`` (a list of ``(X, y)``) in sequence with a linear model. ``strategy``: ``finetune`` (each task alone), ``replay`` (the current task plus a random ``replay_frac`` of every earlier task's
    rows), ``ewc`` (closed form above with ``F`` = the sum of the earlier tasks' ``X'X/n``), ``joint`` (all tasks at once: the no-forgetting reference). Returns the mean squared error on every task after each
    stage (``mse[k][j]`` = task j after learning task k) and the forgetting of each earlier task after the last."""
    rng = np.random.default_rng(seed)
    K = len(tasks)
    p = tasks[0][0].shape[1]
    theta = np.zeros(p)
    Fsum = np.zeros((p, p))
    mem = []
    mse = np.full((K, K), np.nan)
    for k, (X, y) in enumerate(tasks):
        n = len(y)
        if strategy == "finetune":
            theta = np.linalg.solve(X.T @ X / n + ridge * np.eye(p), X.T @ y / n)
        elif strategy == "replay":
            XX, yy = [X], [y]
            for Xm, ym in mem:
                ix = rng.choice(len(ym), max(int(replay_frac * len(ym)), 1), replace=False)
                XX.append(Xm[ix]); yy.append(ym[ix])
            Xc, yc = np.vstack(XX), np.concatenate(yy)
            theta = np.linalg.solve(Xc.T @ Xc / len(yc) + ridge * np.eye(p), Xc.T @ yc / len(yc))
        elif strategy == "ewc":
            if k == 0:
                theta = np.linalg.solve(X.T @ X / n + ridge * np.eye(p), X.T @ y / n)
            else:
                theta = ewc_solution(X.T @ X / n + ridge * np.eye(p), X.T @ y / n, theta, Fsum, lam)
        elif strategy == "joint":
            Xc, yc = np.vstack([t[0] for t in tasks[: k + 1]]), np.concatenate([t[1] for t in tasks[: k + 1]])
            theta = np.linalg.solve(Xc.T @ Xc / len(yc) + ridge * np.eye(p), Xc.T @ yc / len(yc))
        else:
            raise ValueError("strategy must be finetune, replay, ewc or joint")
        Fsum = Fsum + X.T @ X / n
        mem.append((X, y))
        for j in range(K):
            mse[k, j] = float(np.mean((tasks[j][0] @ theta - tasks[j][1]) ** 2))
    forgetting = {f"task_{j}": float(mse[K - 1, j] - mse[j, j]) for j in range(K - 1)}
    return {"mse": mse, "forgetting": forgetting, "mean_forgetting": float(np.mean(list(forgetting.values()))) if forgetting else 0.0, "final_theta": theta, "strategy": strategy}


# ------------------------------------------------------------------------------------------------------------------ decay and comparison
def model_decay(pred: pd.Series, y: pd.Series, burn_in: int = 120, delta_sigma: float = 1.0, arl0: float = 300.0, horizon: int = 1, seed: int = 0) -> dict:
    """Run the deterioration monitors on the model's daily rank IC series (every ``horizon``-th date: neighbouring ICs of overlapping labels are dependent)."""
    ic = cm.daily_ic(pred, y)
    return mo.monitor_ic(ic, burn_in, delta_sigma, arl0, horizon, 0.5, 0.002, None, None, 300, seed)


@checked_counts(positive=('horizon',), whole=('horizon',))
def champion_challenger(champion: pd.Series, challenger: pd.Series, y: pd.Series, horizon: int = 1, alpha: float = 0.05) -> dict:
    """Sequential, anytime-valid comparison of two forecasters' daily ICs (losses ``(1 - IC)/2``, bound 1 declared in advance, every ``horizon``-th date so windows do not overlap). ``verdict`` is 'A better'
    (the champion), 'B better' (the challenger) or 'no decision'."""
    a, b = cm.daily_ic(champion, y), cm.daily_ic(challenger, y)
    both = pd.concat([a, b], axis=1, keys=["a", "b"]).dropna().iloc[:: max(int(horizon), 1)]
    la, lb = ((1 - both["a"]) / 2).to_numpy(), ((1 - both["b"]) / 2).to_numpy()
    r = sq.compare_forecasters(la, lb, bound=1.0, alpha=alpha, grid=201, every=max(len(la) // 100, 1))
    return {"verdict": r["verdict"], "n": r["n"], "mean_ic_champion": float(both["a"].mean()), "mean_ic_challenger": float(both["b"].mean()), "a_better_first_index": r["a_better_first_index"], "b_better_first_index": r["b_better_first_index"],
            "log10_e_champion_better": (r["log_e_a_better"] / np.log(10)), "log10_e_challenger_better": (r["log_e_b_better"] / np.log(10)), "dates": both.index}
