"""Combining strategies: the strategy combination engine, bandit allocation, strategy selectors and meta-labelling.

The inputs are return streams: the out-of-sample net returns of experiments (each already costed by the backtest engine). Weights over strategies are re-estimated every ``rebalance`` days from data up to
and including that day and applied to the returns of the days after it, so a combination never sees the day it is allocating to. Changing the weights between strategies has a cost of its own that is NOT
charged here (the strategies' own trading costs are in their returns); keep ``rebalance`` long (monthly) and treat the result as an upper bound on what combining can add.

Methods (``combine``):

``equal``              one over N
``inverse_vol``        weight proportional to one over trailing volatility
``risk_parity``        equal risk contributions from a shrunk covariance matrix (``portfolio.risk_parity``)
``mean_variance``      long-only mean-variance with the means shrunk halfway to their average (an optimiser that trusts sample means chases noise)
``bayesian``           the same with Bayes-Stein shrinkage of the means (Jorion 1986): the shrinkage weight is estimated from the data
``regime_conditioned`` mean-variance on the days that were in the same market regime as the day of allocation
``online_learning``    multiplicative weights (Hedge): each day, strategies that earned more get more, at a learning rate ``eta``
``bandit``             Thompson-sampling probability matching: the weight of a strategy is the chance, under the posterior of its mean return, that it is the best one
``best_trailing``      all in the strategy with the best trailing Sharpe ratio (a selector, not a blend)
``regime_selector``    all in the strategy with the best Sharpe ratio in the current regime

``meta_label_scores`` is different: it turns ONE model's predictions into a better-sized book by training a second model to say when the first is right (Lopez de Prado 2018, chapter 3).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts, MAX_COUNT

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..portfolio.constraints import Constraints
from ..portfolio.covariance import ledoit_wolf_shrinkage
from ..portfolio.mean_variance import mean_variance_weights
from ..portfolio.risk_parity import risk_parity_weights
from .evaluation import sharpe_of, strategy_summary
from .robustness import market_states
from .visualization import similarity_map
from src.utils.timeparse import as_datetime_index, as_timestamp

ANN = 252.0
METHODS = ("equal", "inverse_vol", "risk_parity", "mean_variance", "bayesian", "regime_conditioned", "online_learning", "bandit", "best_trailing", "regime_selector")


@dataclass
class Combination:
    method: str
    weights: pd.DataFrame                  # date x strategy, stamped at the allocation date
    returns: pd.Series                     # the combined return stream
    params: dict
    summary: dict
    turnover: float                        # annual one-way turnover of the strategy weights


def _long_only() -> Constraints:
    return Constraints(min_weight=0.0, max_weight=1.0, gross_leverage=1.0, net_exposure=1.0, group_limits={}, group_map={}, max_turnover=None, long_only=True)


def _cov(window: pd.DataFrame) -> pd.DataFrame:
    try:
        return ledoit_wolf_shrinkage(window, "constant_correlation", annualise=True)[0]
    except ValueError:
        return window.cov() * ANN + 1e-8 * np.eye(window.shape[1])


def _normalise(w: pd.Series) -> pd.Series:
    w = w.clip(lower=0.0)
    total = w.sum()
    return w / total if total > 0 else pd.Series(1.0 / len(w), index=w.index)


def _w_equal(window, **_):
    return pd.Series(1.0 / window.shape[1], index=window.columns)


def _w_inverse_vol(window, **_):
    return _normalise(1.0 / window.std(ddof=1).replace(0.0, np.nan).fillna(window.std(ddof=1).max() + 1e-9))


def _w_risk_parity(window, **_):
    return _normalise(risk_parity_weights(_cov(window)))


def _mv(mu: pd.Series, window: pd.DataFrame, risk_aversion: float) -> pd.Series:
    res = mean_variance_weights(mu, _cov(window), risk_aversion, _long_only())
    return _normalise(res.weights)


def _w_mean_variance(window, risk_aversion=5.0, **_):
    mu = window.mean() * ANN
    return _mv(0.5 * mu + 0.5 * mu.mean(), window, risk_aversion)


def bayes_stein_means(window: pd.DataFrame) -> pd.Series:
    """Jorion's Bayes-Stein estimator: the sample means pulled toward the minimum-variance portfolio's mean with a data-driven weight ``lambda = (N + 2) / ((N + 2) + T (m - m0)' S^-1 (m - m0))``."""
    t, n = window.shape
    m, S = window.mean().to_numpy() * ANN, _cov(window).to_numpy()
    inv = np.linalg.pinv(S)
    ones = np.ones(n)
    m0 = float(ones @ inv @ m / (ones @ inv @ ones))
    d = m - m0
    lam = (n + 2.0) / ((n + 2.0) + t / ANN * float(d @ inv @ d))
    return pd.Series((1.0 - lam) * m + lam * m0, index=window.columns)


def _w_bayesian(window, risk_aversion=5.0, **_):
    return _mv(bayes_stein_means(window), window, risk_aversion)


def _w_regime_conditioned(window, history: pd.DataFrame | None = None, regimes: pd.Series | None = None, risk_aversion=5.0, **_):
    if history is None or regimes is None:
        return _w_mean_variance(window, risk_aversion)
    now = regimes.reindex(history.index).iloc[-1]
    same = history[regimes.reindex(history.index) == now]
    if len(same) < 60 or pd.isna(now):
        return _w_mean_variance(window, risk_aversion)
    mu = same.mean() * ANN
    return _mv(0.5 * mu + 0.5 * mu.mean(), same, risk_aversion)


def _w_best_trailing(window, **_):
    s = window.mean() / window.std(ddof=1).replace(0.0, np.nan)
    w = pd.Series(0.0, index=window.columns)
    if s.notna().any():
        w[s.idxmax()] = 1.0
        return w
    return _w_equal(window)


def _w_regime_selector(window, history: pd.DataFrame | None = None, regimes: pd.Series | None = None, **_):
    if history is None or regimes is None:
        return _w_best_trailing(window)
    now = regimes.reindex(history.index).iloc[-1]
    same = history[regimes.reindex(history.index) == now]
    return _w_best_trailing(same) if len(same) >= 60 and not pd.isna(now) else _w_best_trailing(window)


def thompson_weights(history: pd.DataFrame, discount: float = 0.995, n_draws: int = 400, seed: int = 0) -> pd.Series:
    """The probability, under a normal posterior for each strategy's mean daily return (exponentially discounted history), that the strategy has the highest mean: probability matching, the weights of
    Thompson sampling."""
    n = len(history)
    age = np.arange(n)[::-1]
    w = discount ** age
    wsum = w.sum()
    mean = (history.to_numpy() * w[:, None]).sum(axis=0) / wsum
    var = (w[:, None] * (history.to_numpy() - mean) ** 2).sum(axis=0) / wsum
    n_eff = wsum ** 2 / (w ** 2).sum()
    se = np.sqrt(np.maximum(var, 1e-12) / max(n_eff, 2.0))
    rng = np.random.default_rng(seed + n)
    draws = mean + se * rng.standard_normal((n_draws, history.shape[1]))
    wins = np.bincount(draws.argmax(axis=1), minlength=history.shape[1]) / n_draws
    return pd.Series(wins, index=history.columns)


@checked_counts(finite=('vol_window',), maximum={'vol_window': MAX_COUNT})
def hedge_weights(R: pd.DataFrame, eta: float = 5.0, vol_window: int = 63) -> pd.DataFrame:
    """Multiplicative weights updated every day: ``w <- w exp(eta r / sigma)`` normalised, with ``r / sigma`` each strategy's return in units of its own trailing volatility so ``eta`` means the same for
    a calm strategy and a wild one. Weights are floored at 1% so a strategy that has done badly can come back."""
    sig = R.rolling(vol_window, min_periods=20).std(ddof=1).shift(1).replace(0.0, np.nan)               # trailing volatility known before the day; where there is none yet (the first 20 days, a flat strategy) ...
    z = (R / sig).clip(-4, 4).fillna(0.0).to_numpy()                                                  # ... the strategy gets no update: it is never filled from later days or from the whole sample
    n = R.shape[1]
    w = np.full(n, 1.0 / n)
    out = np.empty_like(z)
    for t in range(len(z)):
        out[t] = w
        w = w * np.exp(eta * 0.01 * z[t])
        w = np.maximum(w / w.sum(), 0.01)
        w = w / w.sum()
    return pd.DataFrame(out, index=R.index, columns=R.columns)


@checked_counts(positive=('lookback',), whole=('lookback',))
def combine(R: pd.DataFrame, method: str, lookback: int = 252, rebalance: int = 21, min_history: int = 126, regimes: pd.Series | None = None, risk_aversion: float = 5.0, eta: float = 5.0,
            seed: int = 0) -> Combination:
    """Weights over the columns of ``R`` (daily returns of strategies) by ``method``, and the resulting combined return stream."""
    if method not in METHODS:
        raise ValueError(f"unknown combination method '{method}'; choose from {list(METHODS)}")
    R = R.dropna(how="all")
    if R.shape[1] < 2:
        raise ValueError("combine at least two strategies")
    R = R.fillna(0.0)
    if len(R) < min_history + rebalance:
        raise ValueError(f"the strategies share only {len(R)} days; need at least {min_history + rebalance}")
    if method in ("regime_conditioned", "regime_selector") and regimes is None:
        raise ValueError(f"the {method} method needs a regime series")
    if method == "online_learning":
        W = hedge_weights(R, eta)
        W.iloc[:min_history] = np.nan
    else:
        W = pd.DataFrame(np.nan, index=R.index, columns=R.columns)
        fns = {"equal": _w_equal, "inverse_vol": _w_inverse_vol, "risk_parity": _w_risk_parity, "mean_variance": _w_mean_variance, "bayesian": _w_bayesian, "regime_conditioned": _w_regime_conditioned,
               "best_trailing": _w_best_trailing, "regime_selector": _w_regime_selector}
        for i in range(min_history, len(R), rebalance):
            window = R.iloc[max(0, i - lookback + 1): i + 1]
            if method == "bandit":
                W.iloc[i] = thompson_weights(R.iloc[: i + 1], seed=seed)
            else:
                W.iloc[i] = fns[method](window, risk_aversion=risk_aversion, history=R.iloc[: i + 1], regimes=regimes)
        W = W.ffill()
    ret = (W.shift(1) * R).sum(axis=1, min_count=1).dropna()
    turnover = float(W.diff().abs().sum(axis=1).mean() * ANN / 2.0) if W.notna().any().any() else float("nan")
    summary = strategy_summary(ret)
    params = {"lookback": lookback, "rebalance": rebalance, "risk_aversion": risk_aversion, "eta": eta}
    if method == "online_learning":
        params["volatility_fill"] = "none: no update until 20 days of trailing volatility exist (causal_v2; earlier results back-filled the first volatility from later days)"
    return Combination(method, W.dropna(how="all"), ret, params, summary, turnover)


def _segment_sharpes(r: pd.Series, labels: pd.Series | None) -> dict:
    """The Sharpe ratio of a return stream on each segment of ``labels`` (``train``, ``validation``, ``test``, ``forward``) it has at least 40 days in."""
    if labels is None:
        return {}
    lab = labels.reindex(r.index)
    return {seg: sharpe_of(r[lab == seg]) for seg in ("validation", "test", "forward") if int((lab == seg).sum()) >= 40}


def compare_methods(R: pd.DataFrame, methods: tuple = METHODS, regimes: pd.Series | None = None, labels: pd.Series | None = None, **kw) -> dict:
    """Every method on the same strategies and the same evaluation window (the latest start among them), with the strategies themselves for reference. A method that cannot run is listed with the reason.
    With ``labels`` (the segment of each date) every row also carries the method's Sharpe ratio on the validation, test and forward segments."""
    rows, curves, errors = [], {}, {}
    results = {}
    for m in methods:
        try:
            results[m] = combine(R, m, regimes=regimes, **kw)
        except ValueError as exc:
            errors[m] = str(exc)
    if not results:
        raise ValueError("no method could run: " + "; ".join(errors.values()))
    start = max(c.returns.index[0] for c in results.values())
    for m, c in results.items():
        r = c.returns.loc[start:]
        eq = (1.0 + r).cumprod()
        rows.append({"method": m, "sharpe": sharpe_of(r), "ann_return": float(r.mean() * ANN), "ann_vol": float(r.std(ddof=1) * math.sqrt(ANN)), "max_drawdown": float((eq / eq.cummax().clip(lower=1.0) - 1.0).min()),
                     "turnover": c.turnover, "final_weights": {k: float(v) for k, v in c.weights.iloc[-1].items()}, "segments": _segment_sharpes(r, labels)})
        curves[m] = eq
    singles = {col: sharpe_of(R[col].loc[start:]) for col in R.columns}
    return {"start": str(start.date()), "rows": sorted(rows, key=lambda r: -(r["sharpe"] if np.isfinite(r["sharpe"]) else -9)), "strategy_sharpes": singles,
            "strategy_segments": {col: _segment_sharpes(R[col].loc[start:], labels) for col in R.columns}, "errors": errors,
            "curves": {"dates": [str(d.date()) for d in next(iter(curves.values())).index[::5]], **{m: [round(float(v), 5) for v in eq.iloc[::5]] for m, eq in curves.items()}},
            "similarity": similarity_map(R.loc[start:])}


def mixture_study(R: pd.DataFrame, *, development_end, regimes: pd.Series | None = None, methods: tuple = ("equal", "inverse_vol", "regime_conditioned"), n_boot: int = 600, seed: int = 0,
                  min_dev_days: int = 120, min_eval_days: int = 60, **kw) -> dict:
    """Does a mixture of strategies beat the best single one that the development period would have chosen, and does a regime-conditioned mixture beat the simple ones? (spec v3, Release 7, P2-08)

    The best single member is the one with the highest Sharpe ratio **up to ``development_end``**; everything after it is the evaluation stream. Each mixture's weights on a day come from the members' returns
    up to the allocation date (``combine`` applies them to the days after it), so no weight is trained on a day it is then scored on. Each mixture is compared with the best single member and with the
    equal-weight mixture by a paired Sharpe-difference on the evaluation days both have, with a stationary bootstrap interval; the best single member is the winner of a choice among ``N`` and is flagged as such.
    Nothing is selected from the table, and a gain that the interval does not separate from zero is reported as inconclusive."""
    from . import inference as inf

    R = R.dropna(how="all").fillna(0.0)
    cut = as_timestamp(development_end)
    dev, evaluation = R.loc[:cut], R.loc[cut:].iloc[1:]
    if len(dev) < min_dev_days or len(evaluation) < min_eval_days:
        raise ValueError(f"the study needs at least {min_dev_days} development days and {min_eval_days} evaluation days; the streams have {len(dev)} and {len(evaluation)} around {cut.date()}")
    dev_sharpe = {c: sharpe_of(dev[c]) for c in R.columns}
    best = max(dev_sharpe, key=lambda c: dev_sharpe[c] if np.isfinite(dev_sharpe[c]) else -9.0)
    runs, errors = {}, {}
    for m in methods:
        try:
            runs[m] = combine(R, m, regimes=regimes, **kw)
        except ValueError as exc:
            errors[m] = str(exc)
    best_eval = R[best].loc[evaluation.index]
    scope = f"{len(runs)} mixture(s) against the best of {R.shape[1]} members chosen on development; the mixtures' settings were not tuned here"

    def paired(a: pd.Series, b: pd.Series, label: str) -> dict:
        return inf.paired_difference(a, b, statistic="sharpe", n_boot=int(n_boot), seed=int(seed), horizon=1, label=label, scope=scope).as_dict()

    equal_eval = runs["equal"].returns.reindex(evaluation.index).dropna() if "equal" in runs else None
    rows = []
    for m, c in runs.items():
        r = c.returns.reindex(evaluation.index).dropna()
        eq = (1.0 + r).cumprod()
        rows.append({"method": m, "sharpe": sharpe_of(r), "ann_return": float(r.mean() * ANN) if len(r) else None, "max_drawdown": float((eq / eq.cummax().clip(lower=1.0) - 1.0).min()) if len(r) else None,
                     "turnover": c.turnover, "evaluation_days": int(len(r)), "mean_weights": {k: float(v) for k, v in c.weights.reindex(evaluation.index).dropna(how="all").mean().items()},
                     "vs_best_single": paired(r, best_eval, f"{m} minus the best single member ({best})"),
                     "vs_equal_weight": paired(r, equal_eval, f"{m} minus the equal-weight mixture") if equal_eval is not None and m != "equal" else None})
    corr = evaluation.corr().to_numpy()
    off = corr[~np.eye(len(corr), dtype=bool)]
    return {"version": "mixture-study-v1", "development": [str(dev.index[0].date()), str(dev.index[-1].date())], "evaluation": [str(evaluation.index[0].date()), str(evaluation.index[-1].date())],
            "best_single": {"member": best, "development_sharpe": dev_sharpe[best], "chosen_on": "the development period only", "evaluation_sharpe": sharpe_of(best_eval),
                            "selection_note": f"the best of {R.shape[1]} members: its development Sharpe ratio is the maximum of {R.shape[1]}, not an unbiased estimate"},
            "members": {c: {"development_sharpe": dev_sharpe[c], "evaluation_sharpe": sharpe_of(R[c].loc[evaluation.index])} for c in R.columns},
            "member_correlation": float(np.nanmean(off)) if len(off) else None, "rows": rows, "errors": errors,
            "caveats": ["the weights of a mixture on a day use only returns up to the allocation date", "the comparison is on the evaluation days after development_end; nothing was tuned on them",
                        "changing the weights between strategies has a cost that is not charged here"]}


def strategy_regimes(returns: pd.DataFrame, investable: pd.DataFrame | None = None) -> pd.Series:
    """Volatility-tercile regime labels (``low``, ``mid``, ``high``) of the equal-weight market, known at the previous close; for the regime-conditioned combinations."""
    v, _ = market_states(returns, investable)
    return v


# ------------------------------------------------------------------------------------------------------------------ meta-labelling
def meta_label_scores(ds, train, model_kind: str = "logistic", params: dict | None = None, min_rows: int = 400, seed: int = 0, cost: float = 0.0) -> dict:
    """A second model that says when the first is right. The label of a primary prediction is 1 if the position its sign implies made money (``sign(score) x forward return > 0``). The secondary model
    sees the same features plus the primary score and is fitted walk-forward on the PAST out-of-sample primary predictions whose labels were complete (the same purge as the primary), then scores the
    next block. The meta score is ``sign(primary) x max(2 P(right) - 1, 0)``: the primary's side, sized by the secondary's confidence, and no bet at all when the secondary thinks the primary is more likely wrong than right (the secondary never reverses the side). Returns the meta scores (wide), the secondary model's AUC and coverage."""
    from sklearn.metrics import roc_auc_score

    from .models import make_model
    from .targets import forward_return

    prim = train.predictions
    fwd_wide = forward_return(ds.prices, ds.horizon, ds.lag).reindex(index=ds.dates, columns=ds.assets)
    fwd_long = pd.Series(fwd_wide.to_numpy().reshape(-1), index=pd.MultiIndex.from_product([ds.dates, ds.assets], names=["date", "asset"]))
    f = fwd_long.reindex(prim.index)
    right = ((np.sign(prim) * f - 2.0 * float(cost)) > 0).astype(float).where(f.notna() & (prim != 0))       # a bet is right if it earned more than the declared cost of entering and leaving it (one-way ``cost`` each way)
    X = ds.X.reindex(prim.index).copy()
    X["primary_score"] = prim
    X["primary_abs"] = prim.abs()
    purge = ds.lag + ds.horizon
    dates = prim.index.get_level_values(0)
    pos = ds.dates.get_indexer(dates)
    out = pd.Series(np.nan, index=prim.index)
    prob = pd.Series(np.nan, index=prim.index)
    blocks = [(a, b) for a, b in zip([f_["test_start"] for f_ in train.folds if not f_.get("skipped")], [f_["test_end"] for f_ in train.folds if not f_.get("skipped")])]
    n_models = 0
    producer = train.producers()
    lineage = []
    for a, b in blocks:
        lo, hi = ds.dates.get_indexer([as_timestamp(a), as_timestamp(b)])
        past = (pos <= lo - purge) & right.notna().to_numpy()
        now = (pos >= lo) & (pos <= hi)
        if past.sum() < min_rows or not now.any() or right[past].nunique() < 2:
            continue
        model = make_model(model_kind, params, "classification", seed).fit(X[past], right[past], pos[past])
        p = model.predict_proba(X[now])
        prob[now] = p
        out[now] = np.sign(prim[now]) * np.clip(2.0 * p - 1.0, 0.0, 1.0)
        n_models += 1
        used = producer.reindex(as_datetime_index(sorted(set(dates[past])))).dropna(subset=["fold"])
        lineage.append({"block": n_models - 1, "meta_fit_cutoff": str(ds.dates[lo].date()), "meta_train_rows": int(past.sum()), "meta_train_last_decision": str(ds.dates[int(pos[past].max())].date()),
                        "meta_label_end_max": str(ds.dates[min(int(pos[past].max()) + purge, len(ds.dates) - 1)].date()), "labels_settled_at_cutoff": bool(int(pos[past].max()) + purge <= lo),
                        "producer_folds": sorted(int(v) for v in used["fold"].unique()), "producer_fit_cutoffs": sorted({c for c in used["fit_cutoff"] if isinstance(c, str)}),
                        "producer_lineage": "recorded" if train.lineage_recorded else "not recorded (the primary run was saved before fold lineage was kept)",
                        "base_predictions": "out of sample: every training row's primary score came from a fold fitted before that row's date"})
    ok = prob.notna() & right.notna()
    auc = float(roc_auc_score(right[ok], prob[ok])) if ok.sum() > 50 and right[ok].nunique() == 2 else float("nan")
    return {"scores": out.unstack("asset").reindex(index=ds.dates, columns=ds.assets), "probability": prob, "auc": auc, "n_models": n_models, "lineage": lineage, "coverage": float(prob.notna().mean()), "label_cost": float(cost),
            "primary_hit_rate": float(right[right.notna()].mean()), "meta_hit_rate": float(right[ok & (prob > 0.5)].mean()) if (ok & (prob > 0.5)).any() else float("nan")}


# ------------------------------------------------------------------------------------------------------------------ on saved experiments
def load_streams(registry, ids: list[str]) -> tuple[pd.DataFrame, dict[str, pd.Series], dict[str, str]]:
    """The daily net returns of saved experiments (one column per experiment id), each one's segment label by date, and the experiments' names."""
    cols, labels, names = {}, {}, {}
    for i in ids:
        rec = registry.get_experiment(i)
        path = registry.root / "experiments" / i / "returns.parquet"
        if not path.exists():
            raise ValueError(f"experiment '{i}' has no saved returns")
        r = pd.read_parquet(path)
        cols[i], labels[i], names[i] = r["net"], r["segment"], rec["name"]
    return pd.DataFrame(cols), labels, names


def combine_experiments(registry, ids: list[str], methods: tuple = METHODS, lookback: int = 252, rebalance: int = 21, min_history: int = 126, risk_aversion: float = 5.0, eta: float = 5.0, seed: int = 0,
                        development_end: str | None = None, acknowledge_unvalidated: bool = False) -> dict:
    """S14.0.27 (amended): an UNVALIDATED member (opted-down neural network) is refused unless ``acknowledge_unvalidated``; then the output is labelled exploratory with the weakest member status (``validation``).

    The strategy combination engine on saved experiments: every method in ``methods`` allocates across their out-of-sample net returns. Segment Sharpe ratios use the first experiment's segments.
    The regime-based methods use the volatility regime of the first experiment's universe (they are listed under ``errors`` when its saved panel is unavailable). With ``development_end`` the result also
    carries ``mixture_study``: the best single member chosen on the days up to it against each mixture on the days after it. If the days after it reach the parents' test or forward segments the study is a
    re-analysis of them, and the combination's lineage (below) records the exposure it inherits."""
    if len(ids) < 2:
        raise ValueError("choose at least two experiments to combine")
    from ..benchmarks import validation_status as vs
    from . import research_controls as rc

    vlabel = vs.refuse_unvalidated(vs.statuses_of(registry, ids), acknowledged=acknowledge_unvalidated is True, what="combination")

    study = rc.study_of_experiment(registry, ids[0]) or rc.study_of(registry.report(ids[0])["config"])
    with rc.begin(registry, "ensemble", study, parent_key=rc.op_key_of_experiment(registry, ids[0]), counts=True, seed=int(seed),
                  detail={"experiments": list(ids), "methods": list(methods), "lookback": lookback, "rebalance": rebalance}) as op:
        out = _combine(registry, ids, methods, lookback, rebalance, min_history, risk_aversion, eta, seed, development_end)
        out["validation"], out["validation_status"] = vlabel, vlabel["validation_status"]
        inherited = rc.inherit_holdout(registry, ids, op.op_key, "combine")
        out["lineage"] = {"study": study, "operation": op.op_key, "parents": inherited["parents"], "holdout": inherited["status"], "untouched": inherited.get("untouched"),
                          "note": "a combination is another look at its parents' streams: it counts in the study and inherits what they read (a combination of runs whose test and forward outcomes were read is a re-analysis of them)"}
        op.finish_detail = {"n_methods": len(methods)}
    return out


def _combine(registry, ids: list[str], methods: tuple, lookback: int, rebalance: int, min_history: int, risk_aversion: float, eta: float, seed: int, development_end: str | None = None) -> dict:
    R, labels, names = load_streams(registry, ids)
    regimes = None
    try:
        from .datasets import Dataset

        report = registry.report(ids[0])
        fsets = [f for f in registry.list_feature_sets() if f["id"].startswith(report["build_key"])]
        if fsets:
            d = Dataset.load(fsets[0]["path"])
            regimes = strategy_regimes(d.returns, d.investable).reindex(R.index).ffill()
    except Exception:                                                                       # the regime methods then report that they have no regimes; the others do not need them
        regimes = None
    out = compare_methods(R, tuple(methods), regimes, labels[ids[0]], lookback=lookback, rebalance=rebalance, min_history=min_history, risk_aversion=risk_aversion, eta=eta, seed=seed)
    out["names"] = names
    out["experiments"] = list(ids)
    if development_end:
        out["mixture_study"] = mixture_study(R, development_end=development_end, regimes=regimes, methods=tuple(methods), lookback=lookback, rebalance=rebalance, min_history=min_history,
                                             risk_aversion=risk_aversion, eta=eta, seed=seed)
    out["note"] = ("Each method re-estimates its weights every {r} days from the returns up to that day and applies them afterwards. The strategies' returns include the days they were selected on "
                   "(validation); read the test and forward columns for evidence.").format(r=rebalance)
    return out


def meta_label_experiment(registry, exp_id: str, model_kind: str = "logistic", params: dict | None = None, signal: dict | None = None, progress=None, save: bool = True, min_rows: int = 400, seed: int = 0,
                          include_costs: bool = True):
    """Meta-label a saved experiment: fit the secondary model on its out-of-sample bets, size the book with it (proportional to the meta score by default: the primary's side, no bet where the secondary
    doubts it) and run the result through the same backtest, segments and diagnostics. Returns ``(experiment, meta summary)``; the new run is a child of the original and counts as another look."""
    from . import research_controls as rc
    from .config import experiment_config, merge
    from .experiments import ExperimentError, evaluate_run, load_run

    cfg0, ds, train, info = load_run(registry, exp_id)
    if progress:
        progress("fitting the secondary model on the primary's past bets")
    try:
        cost = (float(cfg0["backtest"]["cost_bps"]) + float(cfg0["backtest"]["slippage_bps"])) / 1e4 if include_costs else 0.0           # the primary's declared one-way cost: a bet that does not earn it back is wrong
        meta = meta_label_scores(ds, train, model_kind, params, min_rows, seed, cost)
    except ValueError as exc:
        raise ExperimentError(str(exc)) from None
    flat = pd.Series(meta["scores"].to_numpy().reshape(-1), index=pd.MultiIndex.from_product([ds.dates, ds.assets], names=["date", "asset"])).dropna()
    if flat.empty:
        raise ExperimentError(f"the secondary model never had {min_rows} past bets to learn from: the primary's out-of-sample run is too short for meta-labelling")
    cfg = experiment_config(merge(cfg0, {"signal": {"method": "proportional", **(signal or {})}, "notes": f"meta-labelled version of {exp_id} ({model_kind} secondary model)"}), name=f"{cfg0['name']}-meta")
    sized = replace(train, predictions=flat, insample=pd.Series(dtype=float), probabilities=None, models=[], fold_rows=[], importance=pd.DataFrame(), task="regression", kind=f"meta({train.kind})")
    from . import provenance as pv

    child_id = registry.new_id(cfg["name"])
    study = rc.study_of_experiment(registry, exp_id) or rc.study_of(cfg0)
    with rc.experiment_op(registry, cfg, "meta_label", parent_experiment=exp_id, study=study, experiment_id=child_id, feature_hash=pv.digest(sorted(ds.features), 16), adopt_parent=False) as op:
        holdout = rc.inherit_holdout(registry, [exp_id], child_id, "meta_label")
        exp = evaluate_run(cfg, ds, sized, info, registry, progress, save, exp_id, explain=False, final_model=False, robustness=False, experiment_id=child_id, holdout=holdout,
                           lineage={"study": study, "operation": op.op_key, "kind": "meta_label", "counts": True, "parent": exp_id})
        op.experiment_id = exp.id
        op.finish_detail = {"parent": exp_id, "holdout": holdout.get("status")}
    summary = {k: meta[k] for k in ("auc", "n_models", "coverage", "primary_hit_rate", "meta_hit_rate", "label_cost")}
    summary["lineage"] = meta["lineage"]
    if save and registry is not None:                                                  # the complete base-plus-filter strategy against the base signal, paired on the validation segment
        from . import comparison as cmp_

        try:
            summary["versus_base"] = cmp_.compare_saved(registry, exp_id, exp.id)
        except (ValueError, KeyError, OSError) as exc:
            summary["versus_base"] = {"eligibility": "failed", "reason": str(exc)}
    return exp, summary


def compare_experiments(registry, ids: list[str], max_points: int = 700) -> dict:
    """Side by side: each saved experiment's settings and headline numbers by segment, their equity curves over the days they share (each starting at 1), the correlation of their daily returns and a
    two-dimensional map of how alike they are."""
    if not 2 <= len(ids) <= 8:
        raise ValueError("choose between two and eight experiments")
    from ..benchmarks import validation_status as vs

    R, labels, names = load_streams(registry, ids)
    member_status = vs.statuses_of(registry, ids)
    rows = []
    for i in ids:
        rep = registry.report(i)
        cfg, st = rep["config"], rep["segments"]["stats"]
        rows.append({"id": i, "name": names[i], "validation_status": member_status[i], "model": cfg["model"]["kind"], "target": cfg["dataset"]["target"], "universe": cfg["dataset"]["universe"] if isinstance(cfg["dataset"]["universe"], str) else "tickers",
                     "signal": cfg["signal"]["method"], "rebalance": cfg["backtest"]["rebalance"], "ic": rep["ic"]["all"].get("mean"), "ic_ir": rep["ic"]["all"].get("ir"),
                     "generalization": rep["overfit"].get("generalization_score"), "trials": rep["trials"]["dataset_trials"], "turnover": rep["metrics"]["oos"].get("ann_turnover"),
                     "segments": {seg: {k: v.get(k) for k in ("sharpe", "ann_return", "ann_vol", "max_drawdown", "n_days")} for seg, v in st.items()}, "warnings": list(rep.get("warnings", []))[:3],
                     "holdout": (rep.get("holdout") or {}).get("status", "not recorded"), "execution_mode": (rep.get("execution") or {}).get("mode", "vectorized_legacy")})   # which look the protected segments cost, and how the result was produced
    common = R.dropna()
    note = None
    if len(common) < 60:
        common = R.fillna(0.0).loc[R.apply(lambda c: c.first_valid_index()).max():]
        note = "The experiments share fewer than 60 days of returns; the curves start at the latest start among them and count missing days as flat."
    if len(common) < 20:
        raise ValueError("the experiments share too few days to compare")
    curves = (1.0 + common).cumprod()
    keep = np.unique(np.append(np.linspace(0, len(curves) - 1, min(len(curves), max_points)).round().astype(int), len(curves) - 1))
    lab = labels[ids[0]].reindex(curves.index).ffill()
    corr = common.corr().fillna(0.0)
    def _best_key(r):                                                                   # the ONE order: validation status first, then the validation Sharpe (never name an unvalidated run best while a ranked-higher status exists)
        sh = ((r["segments"].get("validation") or {}).get("sharpe"))
        return (vs.rank(r["validation_status"]), -(sh if isinstance(sh, (int, float)) and sh == sh else float("-inf")))

    best = min(rows, key=_best_key)
    return {"rows": rows, "validation_status": vs.weakest(member_status.values()), "best_on_validation": {"id": best["id"], "validation_status": best["validation_status"], "note": ("every picked run is unvalidated: the best is exploratory" if vs.rank(best["validation_status"]) == vs.UNKNOWN_RANK else None)}, "dates": [str(d.date()) for d in curves.index[keep]], "curves": {i: [round(float(v), 5) for v in curves[i].to_numpy()[keep]] for i in ids},
            "segment": [str(x) for x in lab.to_numpy()[keep]], "correlation": {"ids": list(ids), "matrix": [[round(float(v), 3) for v in row] for row in corr.to_numpy()]},
            "similarity": similarity_map(common, min_overlap=20), "common_days": int(len(common)), "start": str(common.index[0].date()), "end": str(common.index[-1].date()), "note": note}
