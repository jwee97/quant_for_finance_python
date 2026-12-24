"""Factor crowding (comomentum) and independent bets across alphas (MASTER_SPEC 13: factor crowding, effective independent bets).

**Comomentum** (idea of Lou and Polk, *Review of Financial Studies* 35(7):3272-3302, 2022): arbitrage capital crowded into one trade shows up as unusually high correlation among the stocks the trade holds.
:func:`comomentum` measures, on each date, the average pairwise correlation of the market-adjusted returns of the assets in the extreme groups (winners and losers) of a signal over the trailing window, next to the
same measure for the whole cross-section. This is the IDEA implemented on the platform's data, NOT a replication: the paper uses stocks, deciles, weekly returns and Fama-French residuals; here the groups are
quantile shares of whatever universe is supplied, returns are those supplied, and the market factor is the cross-sectional mean. A measure of co-movement, it is evidence about crowding only by the paper's
argument, not by itself, and it cannot distinguish crowding from a genuinely common exposure.

**Independent bets across alphas.** ``K`` alpha return streams with correlation matrix ``C`` are fewer than ``K`` bets. For equal-risk weights the volatility of the sum is ``sqrt(sum_ij C_ij)`` times that of one,
so the number of independent bets with the same diversification is ``K^2 / sum_ij C_ij`` (equal to ``K`` for uncorrelated and 1 for identical streams). The participation ratio of the eigenvalues and Meucci's
entropy-based number of bets (reused from :mod:`src.portfolio.cov_compare`) are reported beside it, and the information ratio of the best combination is compared with what the fundamental law
``IR = IR_single sqrt(K_eff)`` says.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from ..portfolio.cov_compare import effective_number_of_bets


def _avg_pair_corr(R: np.ndarray) -> float:
    """Mean off-diagonal correlation of the columns of ``R`` (rows = dates)."""
    n = R.shape[1]
    if n < 3 or R.shape[0] < 20:
        return float("nan")
    sd = R.std(axis=0)
    if (sd <= 0).any():
        return float("nan")
    C = np.corrcoef(R, rowvar=False)
    return float((C.sum() - n) / (n * (n - 1)))


@checked_counts(non_negative=('window',), positive=('step',), whole=('window', 'step'))
def comomentum(returns: pd.DataFrame, signal: pd.DataFrame, window: int = 126, share: float = 0.3, step: int = 5, min_group: int = 4) -> pd.DataFrame:
    """The comomentum of the winners (top ``share`` of the signal) and losers (bottom ``share``) on every ``step``-th date.

    On date ``t``: the groups are formed from ``signal.loc[t]`` (known at ``t``); the window is the ``window`` returns up to and including ``t``; each asset's return is replaced by its residual from a regression on the
    mean return of the assets in NEITHER extreme group over the window (a market proxy that does not contain the crowded group's own common factor); the measure is the mean pairwise correlation of the residuals within the group. ``all`` is the same for the whole cross-section (the baseline: it is
    not zero, because removing a mean factor leaves slightly negative correlations and universes have industry structure). ``excess_winner`` / ``excess_loser`` subtract it. ``percentile_*`` is the rank of
    the date's value among all earlier values (expanding, point in time). Uses information up to ``t`` only."""
    if not 0.05 <= share <= 0.5:
        raise ValueError("share must lie in [0.05, 0.5]")
    R = returns.to_numpy(dtype=float)
    S = signal.reindex(index=returns.index, columns=returns.columns)
    rows = []
    for i in range(window, len(R), step):
        win = R[i - window + 1: i + 1]
        sg = S.iloc[i].to_numpy(dtype=float)
        ok = np.isfinite(win).all(axis=0) & np.isfinite(sg)
        if ok.sum() < 3 * min_group:
            continue
        W, s = win[:, ok], sg[ok]
        k = max(int(round(share * W.shape[1])), min_group)
        order = np.argsort(s)
        losers, winners = order[:k], order[-k:]
        middle = order[k: len(order) - k]
        mkt = W[:, middle].mean(axis=1) if len(middle) >= min_group else W.mean(axis=1)      # the market proxy excludes the two groups: a crowded group's own common factor must not be regressed away
        X = np.column_stack([np.ones(window), mkt])
        beta = np.linalg.lstsq(X, W, rcond=None)[0]
        E = W - X @ beta
        rows.append((returns.index[i], _avg_pair_corr(E[:, winners]), _avg_pair_corr(E[:, losers]), _avg_pair_corr(E)))
    if not rows:
        raise ValueError("no date has enough assets and history for a comomentum estimate")
    out = pd.DataFrame(rows, columns=["date", "winner", "loser", "all"]).set_index("date")
    out["excess_winner"] = out["winner"] - out["all"]
    out["excess_loser"] = out["loser"] - out["all"]
    for c in ("winner", "loser"):
        v = out[c].to_numpy()
        pct = np.full(len(v), np.nan)
        for j in range(5, len(v)):
            past = v[:j][np.isfinite(v[:j])]
            if len(past) >= 5 and np.isfinite(v[j]):
                pct[j] = float((past < v[j]).mean() + 0.5 * (past == v[j]).mean())
        out["percentile_" + c] = pct
    return out


def alpha_bets(R: pd.DataFrame, periods_per_year: float = 252.0) -> dict:
    """How many independent bets are in the alpha return streams ``R`` (columns = alphas, rows = dates, each the return of a unit-risk or at least comparable long-short book).

    Returns the correlation matrix, ``n_effective`` = ``K^2 / sum C`` (equal-risk-weight diversification), ``participation_ratio`` of the eigenvalues, Meucci's entropy ``enb_equal_risk`` for the equal-risk
    portfolio, each stream's stand-alone annualised IR, the IR of the equal-risk-weight combination, ``ir_best`` (``sqrt(mu' Sigma^-1 mu)``: the best combination, in-sample) and the ratio
    ``(ir_equal_risk / mean_ir)^2`` which is the number of independent bets the combination's IR implies when every stream has the same IR (it equals ``n_effective`` then)."""
    X = R.dropna()
    K = X.shape[1]
    if K < 2 or len(X) < 30:
        raise ValueError("need at least two alpha streams and 30 common dates")
    C = X.corr().to_numpy()
    ev = np.clip(np.linalg.eigvalsh(C), 0, None)
    sd = X.std(ddof=1).to_numpy()
    w = (1.0 / sd) / (1.0 / sd).sum()
    cov = X.cov().to_numpy()
    mu = X.mean().to_numpy()
    ann = float(np.sqrt(periods_per_year))
    ir_each = mu / sd * ann
    port = X.to_numpy() @ w
    ir_eq = float(port.mean() / port.std(ddof=1) * ann) if port.std() > 0 else float("nan")
    ir_best = float(np.sqrt(max(mu @ np.linalg.pinv(cov) @ mu, 0.0))) * ann                      # pseudo-inverse: perfectly collinear streams add nothing
    ir_unit = ((mu / sd) * (1.0 / np.sqrt(np.sum(C)))).sum() * ann if False else None
    # equal-risk (unit-vol) combination: weights proportional to 1/sd give each stream equal risk contribution scale
    mean_ir = float(np.mean(ir_each))
    return {"corr": pd.DataFrame(C, index=X.columns, columns=X.columns), "n_streams": int(K), "n_effective": float(K ** 2 / C.sum()), "participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()),
            "enb_equal_risk": effective_number_of_bets(w, cov), "ir_each": pd.Series(ir_each, index=X.columns), "ir_equal_risk": ir_eq, "ir_best_in_sample": ir_best, "mean_ir": mean_ir,
            "n_implied_by_ir": float((ir_eq / mean_ir) ** 2) if mean_ir > 0 else float("nan"), "n_dates": int(len(X))}
