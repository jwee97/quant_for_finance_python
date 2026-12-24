"""Net-of-cost portfolio evaluation of distributional forecasts (S10.0.17, part b): does sizing a book from a forecast DISTRIBUTION earn more, after costs, than sizing it from point estimates?

Setup (point in time throughout). Universe: daily prices of ``d`` assets on their common calendar. At each decision date ``t`` (every ``horizon`` days, the close of day ``t``) every asset has a walk-forward
predictive distribution of its next-``horizon``-day log return from ``pipeline.walk_forward`` (a model fitted only on rows whose label had ended by the refit origin, features up to ``t``). A decision
rule turns the ``d`` margins into long-only, fully invested weights with a per-asset cap, using also the trailing 252-day correlation of daily returns up to ``t``. The weights are stamped at ``t`` and run through the
platform's authoritative backtest (``backtest.engine.BacktestEngine``: held from ``t + 1``, drift between decisions, linear costs per unit of turnover on the traded notional), so costs, lag and drift are the platform's, not
re-implemented here.

Rules applied to each model's margins:

``mv``       mean-variance (``ml.portfolio_alloc`` solver): the first two moments of the margins (by quadrature over the quantile function of the SIMPLE return) and ``D R D``: the POINT-FORECAST rule on the model's moments;
``cvar``     the CVaR linear programme (``portfolio._cvar_lp``) on Gaussian-copula scenarios of the whole margins (skew and tails enter; tail dependence does not);
``invvol``   weights proportional to the inverse predictive standard deviation, capped: a risk-only rule that uses no predictive mean.

Benchmarks with NO distributional forecaster (same limits, costs and execution): ``equal_weight`` (the reference; rebalanced at every decision), ``invvol_trailing`` (63-day volatility), ``mv_sample`` (trailing 252-day sample mean
and covariance, scaled to the horizon) and ``cvar_hist`` (the CVaR book on the trailing 756 days' overlapping ``horizon``-day returns: historical simulation).

Inference. Each candidate's daily net return minus the equal-weight book's is passed to ``validation.evidence_engine.candidate_evidence`` over ALL candidates together (e-BH, Reality Check, SPA, HAC with
Benjamini-Hochberg, the deflated Sharpe ratio of the best, the probability of backtest overfitting), so selection among the candidates is accounted for. The bound of the daily difference is declared (default 0.05) and
the values outside it are counted. This is a historical backtest on one small universe: it is neither prospective evidence nor a claim of alpha, and negative results are reported as they are.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import math

import numpy as np
import pandas as pd

from ..backtest.costs import LinearCostModel
from ..backtest.engine import BacktestEngine
from ..ml import portfolio_alloc as pa
from . import pipeline as pl
from . import portfolio as pf

MODELS = ("constant_normal", "vol_scaled_normal", "bayes_linear", "dboost_normal", "dboost_t")
RULES = ("mv", "cvar", "invvol")
BASELINES = ("equal_weight", "invvol_trailing", "mv_sample", "cvar_hist")
REFERENCE = "equal_weight"
CORR_WINDOW, VOL_WINDOW, MEAN_WINDOW, HIST_WINDOW = 252, 63, 252, 756
MAX_ASSETS = 12
LABELS = {"equal_weight": "Equal weight (reference)", "invvol_trailing": "Inverse trailing volatility", "mv_sample": "Mean-variance on trailing sample mean and covariance (point estimates)",
          "cvar_hist": "CVaR on trailing historical simulation (no forecaster)"}


def candidate_names(models, rules) -> list:
    return list(BASELINES) + [f"{r}:{m}" for m in models for r in rules]


def estimate_seconds(n_assets: int, n_rows: int, models, rules, horizon: int, min_train: int, refit_every: int, n_scenarios: int) -> float:
    """A rough cost model: the walk-forwards, then the books."""
    models = [m for m in dict.fromkeys(models)]
    stride = horizon
    n_orig = max(1, (n_rows - min_train - 2 * horizon) // stride)
    refits = math.ceil(n_orig / refit_every)
    wf = n_assets * (0.15 + sum(refits * pl.SECONDS_PER_FIT.get(m, 0.5) for m in set(models) | {pl.BASELINE}) + 2e-4 * n_orig * len(set(models)))
    lp = (0.02 + 2.5e-5 * n_scenarios * max(1, n_assets) / 4.0)
    books = n_orig * (len(models) * ((lp if "cvar" in rules else 0.0) + 0.01 * ("mv" in rules)) + 0.012 + (lp if True else 0.0))
    return float(wf + books + 2.5 + 0.004 * n_rows)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ small tools
def _cap(w, cap: float) -> np.ndarray:
    """Weights on the simplex with no weight above ``cap``: the excess is spread over the others in proportion to their weight (water filling)."""
    w = np.asarray(w, dtype=float)
    w = w / w.sum()
    if cap * len(w) < 1.0 - 1e-12:
        raise ValueError(f"no fully invested book exists with {len(w)} assets and a cap of {cap:g}")
    for _ in range(len(w) + 1):
        over = w > cap + 1e-15
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        room = ~over & (w < cap - 1e-15)
        if not room.any():
            break
        w[room] += excess * w[room] / w[room].sum()
    return w / w.sum()


_U = (np.arange(400) + 0.5) / 400.0


def _simple_moments(margin) -> tuple:
    """Mean and standard deviation of the SIMPLE return ``exp(x) - 1`` of a single-row margin of log returns, by midpoint quadrature over the quantile function."""
    x = np.expm1(np.asarray(margin.quantile(_U))[0])
    return float(x.mean()), float(x.std())


def _corr(window: np.ndarray) -> np.ndarray:
    c = np.corrcoef(window, rowvar=False)
    return pf.nearest_correlation(np.nan_to_num(c, nan=0.0) + np.eye(c.shape[0]) * 0.0)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ forecasts
@checked_counts(positive=('horizon',), whole=('horizon',))
def decision_forecasts(log_returns: pd.DataFrame, horizon: int, models, min_train: int, refit_every: int, seed: int = 0) -> dict:
    """Walk-forward predictive margins of every asset: ``{"positions": [...], "margins": {model: [[Predictive per asset] per decision]}}``. Each asset runs the pipeline on its own series; the origins agree because
    the series share one calendar."""
    d = log_returns.shape[1]
    per_asset, origins = [], None
    for j in range(d):
        res = pl.walk_forward(log_returns.iloc[:, j].to_numpy(), horizon=horizon, models=list(models), min_train=min_train, refit_every=refit_every, stride=horizon, seed=seed, keep_forecasts=True)
        if origins is None:
            origins = res["origins"]
        elif res["origins"] != origins:
            raise ValueError("the assets' forecast origins differ: the series must share one calendar")
        rows = {}
        for m in models:
            blocks = res["forecasts"].get(m, [])
            rows[m] = [b.subset([k]) for b in blocks for k in range(len(b))]
            if len(rows[m]) != len(origins):
                raise ValueError(f"model {m} could not be fitted on every asset")
        per_asset.append(rows)
    margins = {m: [[per_asset[j][m][i] for j in range(d)] for i in range(len(origins))] for m in models}
    return {"positions": [int(o) for o in origins], "margins": margins, "horizon": horizon}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ decisions
def _book_weights(rule: str, margins, corr: np.ndarray, ra: float, cap: float, n_scen: int, seed: int, names) -> tuple:
    """(weights, fallback flag) of one rule on one decision's margins."""
    d = len(margins)
    if rule == "invvol":
        sd = np.array([_simple_moments(m)[1] for m in margins])
        return _cap(1.0 / np.maximum(sd, 1e-8), cap), False
    if rule == "mv":
        mom = np.array([_simple_moments(m) for m in margins])
        sd = mom[:, 1]
        cov = corr * np.outer(sd, sd)
        res = pf.mean_variance_book(mom[:, 0], cov, ra, cap, 0.0, names)
    else:
        S = np.expm1(pf.scenarios_from_forecasts(margins, corr, n_scen, seed))
        res = pf.cvar_book(S, ra, 0.95, cap, 0.0, names)
    if res.get("weights") is None:
        return np.full(d, 1.0 / d), True
    return np.asarray(res["weights"], dtype=float), False


def build_weights(log_returns: pd.DataFrame, fc: dict, models, rules, risk_aversion: float = 5.0, max_weight: float = 0.35, n_scenarios: int = 2000, seed: int = 0, baselines=BASELINES) -> dict:
    """Target weights (decision date x asset, NaN between decisions) of every candidate, and how many decisions fell back to equal weight (solver refused)."""
    names = list(log_returns.columns)
    d, h = len(names), fc["horizon"]
    R = np.ascontiguousarray(log_returns.to_numpy(dtype=float))                                     # row-major whatever the frame's block layout: a column reduction of a Fortran-ordered window pairwise-sums in an order that depends on where the window sits in memory, so the same numbers in a copy gave weights that differed in the last bit (the point-in-time audit compares two copies bit for bit)
    simple = np.expm1(R)
    idx = log_returns.index
    pos = fc["positions"]
    out = {n: np.full((len(pos), d), np.nan) for n in candidate_names(models, rules) if n.split(":")[0] in set(rules) | set(baselines)}
    fallbacks = {n: 0 for n in out}
    for i, t in enumerate(pos):
        win = R[max(0, t - CORR_WINDOW + 1): t + 1]                                                 # information up to and including the decision day
        corr = _corr(win)
        for m in models:
            for rule in rules:
                w, fb = _book_weights(rule, fc["margins"][m][i], corr, risk_aversion, max_weight, n_scenarios, seed + i, names)
                out[f"{rule}:{m}"][i] = w
                fallbacks[f"{rule}:{m}"] += int(fb)
        if "equal_weight" in baselines:
            out["equal_weight"][i] = np.full(d, 1.0 / d)
        if "invvol_trailing" in baselines:
            sd = R[max(0, t - VOL_WINDOW + 1): t + 1].std(axis=0, ddof=1)
            out["invvol_trailing"][i] = _cap(1.0 / np.maximum(sd, 1e-8), max_weight)
        if "mv_sample" in baselines:
            tail = simple[max(0, t - MEAN_WINDOW + 1): t + 1]
            res = pf.mean_variance_book(tail.mean(axis=0) * h, np.cov(tail, rowvar=False) * h, risk_aversion, max_weight, 0.0, names)
            if res.get("weights") is None:
                out["mv_sample"][i], fallbacks["mv_sample"] = np.full(d, 1.0 / d), fallbacks["mv_sample"] + 1
            else:
                out["mv_sample"][i] = res["weights"]
        if "cvar_hist" in baselines:
            lw = R[max(0, t - HIST_WINDOW + 1): t + 1]
            cum = np.cumsum(np.vstack([np.zeros((1, d)), lw]), axis=0)
            S = np.expm1(cum[h:] - cum[:-h])
            res = pf.cvar_book(S, risk_aversion, 0.95, max_weight, 0.0, names)
            if res.get("weights") is None:
                out["cvar_hist"][i], fallbacks["cvar_hist"] = np.full(d, 1.0 / d), fallbacks["cvar_hist"] + 1
            else:
                out["cvar_hist"][i] = res["weights"]
    dates = idx[pos]
    frames = {}
    for n, arr in out.items():
        f = pd.DataFrame(np.nan, index=idx, columns=names)
        f.loc[dates] = arr
        frames[n] = f
    return {"weights": frames, "fallbacks": fallbacks, "decision_dates": [str(x.date()) for x in dates]}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ the backtest
def run_backtest(weights: pd.DataFrame, simple_returns: pd.DataFrame, cost_bps: float, name: str):
    """The authoritative engine with the book decided at each decision date and nothing in between except drift: ``signal_lag = 1``, the first row of a decision is a rebalance, the other rows are NaN."""
    eng = BacktestEngine(signal_lag=1, rebalance="daily", weight_drift=True, drift_basis="gross", min_assets=3, cost_model=LinearCostModel(cost_bps=cost_bps))
    return eng.run(weights, simple_returns, name=name)


def _ann_stats(net: pd.Series) -> dict:
    sd = float(net.std(ddof=1))
    eq = (1 + net).cumprod()
    return {"net_ann_return": float(net.mean() * 252), "net_ann_vol": sd * math.sqrt(252), "net_sharpe": float(net.mean() / sd * math.sqrt(252)) if sd > 0 else None, "net_total_return": float(eq.iloc[-1] - 1.0),
            "max_drawdown": float((eq / eq.cummax() - 1).min())}


def _sharpe_family(mat: pd.DataFrame, cand: list, models, rules, n_samples: int, seed: int) -> dict:
    """Paired stationary-bootstrap tests of the DIFFERENCE of annualised Sharpe ratios (``validation.robustness.paired_sharpe_test``: the two streams are resampled with the same block indices, so the strong
    correlation of overlapping books is used), Holm-adjusted over the whole family: every candidate against equal weight, and the contrasts that isolate what a distributional forecast adds (the CVaR book
    against the mean-variance book of the same model; each model against the unconditional normal under the same rule; each model's books against the matching book with no forecaster)."""
    from ..alphalab.factors import holm
    from ..validation.robustness import paired_sharpe_test

    pairs = {f"{n} vs {REFERENCE}": (n, REFERENCE) for n in cand}
    for m in models:
        if "cvar" in rules and "mv" in rules:
            pairs[f"cvar:{m} vs mv:{m}"] = (f"cvar:{m}", f"mv:{m}")
        if m != "constant_normal" and "constant_normal" in models:
            for r in rules:
                pairs[f"{r}:{m} vs {r}:constant_normal"] = (f"{r}:{m}", f"{r}:constant_normal")
        if "mv" in rules and "mv_sample" in mat.columns:
            pairs[f"mv:{m} vs mv_sample"] = (f"mv:{m}", "mv_sample")
        if "cvar" in rules and "cvar_hist" in mat.columns:
            pairs[f"cvar:{m} vs cvar_hist"] = (f"cvar:{m}", "cvar_hist")
    res = {}
    for k, (a, b) in pairs.items():
        t = paired_sharpe_test(mat[a], mat[b], n_samples=n_samples, block_length=21, seed=seed)
        if t:
            res[k] = {x: t[x] for x in ("sharpe_a", "sharpe_b", "difference", "ci_lower_5pct", "ci_upper_95pct", "p_value", "return_correlation")}
    adj = holm({k: v["p_value"] for k, v in res.items()})
    for k in res:
        res[k]["holm_p"] = adj[k]
    return {"family_size": len(res), "n_samples": n_samples, "block_length": 21, "pairs": res, "vs_equal_weight": {n: res[f"{n} vs {REFERENCE}"] for n in cand if f"{n} vs {REFERENCE}" in res},
            "n_holm_significant_5pct": int(sum(1 for v in res.values() if v["holm_p"] < 0.05)), "adjustment": "Holm step-down over the whole family (two-sided p-values of the paired block bootstrap)"}


@checked_counts(positive=('refit_every',), whole=('refit_every',))
def evaluate(prices: pd.DataFrame, tickers=None, horizon: int = 21, models=("constant_normal", "vol_scaled_normal", "bayes_linear", "dboost_normal"), rules=RULES, min_train: int = 1000, refit_every: int = 8,
             cost_bps: float = 5.0, risk_aversion: float = 5.0, max_weight: float = 0.35, n_scenarios: int = 2000, bound: float = 0.05, n_boot: int = 500, n_sharpe_boot: int = 1000, seed: int = 0, rows: int | None = None,
             keep_streams: bool = False) -> dict:
    """The whole evaluation: forecasts, books, backtests, inference. ``prices`` (dates x assets) are adjusted closes; the common calendar of the chosen assets is used."""
    if tickers is not None:
        prices = prices[list(tickers)]
    prices = prices.dropna(how="any").astype(float)
    if not 2 <= prices.shape[1] <= MAX_ASSETS:
        raise ValueError(f"2 to {MAX_ASSETS} assets are needed")
    models, rules = list(dict.fromkeys(models)), list(dict.fromkeys(rules))
    if not models or any(m not in MODELS for m in models):
        raise ValueError(f"models must be drawn from {list(MODELS)}")
    if not rules or any(r not in RULES for r in rules):
        raise ValueError(f"rules must be drawn from {list(RULES)}")
    if not (isinstance(horizon, int) and 5 <= horizon <= 63) or not 0.0 <= cost_bps <= 200.0 or not 1.0 / prices.shape[1] <= max_weight <= 1.0:
        raise ValueError("horizon 5..63, cost 0..200 bps, and a cap of at least 1 / (number of assets)")
    lr = np.log(prices).diff().dropna()
    if rows:
        lr = lr.iloc[-int(rows):]
    if len(lr) < min_train + 6 * horizon:
        raise ValueError(f"{len(lr)} common daily returns are too few for a first training window of {min_train} days and a few decisions")
    fc = decision_forecasts(lr, horizon, models, min_train, refit_every, seed)
    bw = build_weights(lr, fc, models, rules, risk_aversion, max_weight, n_scenarios, seed)
    simple = np.expm1(lr)
    results, streams = {}, {}
    for n, w in bw["weights"].items():
        res = run_backtest(w, simple, cost_bps, n)
        results[n] = res
        streams[n] = res.net_returns
    mat = pd.DataFrame(streams).dropna()
    ref = mat[REFERENCE]
    rows_out = {}
    for n, res in results.items():
        net = mat[n]
        gross = res.gross_returns.reindex(mat.index)
        sens = res.cost_sensitivity((0.0, 5.0, 10.0, 25.0, 50.0))
        fam = "baseline (no forecaster)" if n in BASELINES else "distributional forecast"
        rows_out[n] = {"label": LABELS[n] if n in LABELS else f"{n.split(':')[0]} on {n.split(':')[1]}", "family": fam, "rule": n.split(":")[0] if ":" in n else n, "model": n.split(":")[1] if ":" in n else None,
                       **_ann_stats(net), "gross_sharpe": float(gross.mean() / gross.std(ddof=1) * math.sqrt(252)) if gross.std(ddof=1) > 0 else None,
                       "annual_turnover": float(res.turnover.reindex(mat.index).fillna(0.0).mean() * 252), "cost_drag_bps_per_year": float(res.costs.reindex(mat.index).fillna(0.0).mean() * 252 * 1e4),
                       "net_sharpe_by_cost_bps": {f"{c:g}": (None if not np.isfinite(s) else float(s)) for c, s in zip(sens.index, sens["net_sharpe"])},
                       "excess_vs_equal_weight_ann": float((net - ref).mean() * 252), "decision_fallbacks": int(bw["fallbacks"].get(n, 0)), "n_decisions": len(bw["decision_dates"])}
    cand = [n for n in mat.columns if n != REFERENCE]
    from ..validation import evidence_engine as ev

    excess = (mat[cand].sub(ref, axis=0))
    evidence = ev.candidate_evidence(excess.to_numpy(), cand, -bound, bound, 0.05, n_boot, 21.0, seed, clip=True, n_effective_trials=len(cand))
    evidence = {k: v for k, v in evidence.items() if k != "log_e_paths"}
    pbo = evidence["fixed_sample"].get("pbo_cscv")
    if isinstance(pbo, dict):                                                                       # the per-split arrays are not needed to read the result
        evidence["fixed_sample"]["pbo_cscv"] = {k: v for k, v in pbo.items() if not hasattr(v, "__len__") or isinstance(v, (str, dict))}
    for r in evidence["rows"]:
        rows_out[r["name"]]["evidence"] = {k: r[k] for k in ("mean", "hac_t", "hac_p_one_sided", "e_value", "e_bh_rejected", "e_bonferroni_rejected", "bh_rejected", "n_clipped")}
    sharpe_tests = _sharpe_family(mat, cand, models, rules, n_sharpe_boot, seed)
    for k, t in sharpe_tests["vs_equal_weight"].items():
        rows_out[k]["sharpe_vs_equal_weight"] = t
    out = {"universe": list(lr.columns), "horizon": horizon, "n_decisions": len(bw["decision_dates"]), "first_decision": bw["decision_dates"][0], "last_decision": bw["decision_dates"][-1],
           "evaluation_days": int(len(mat)), "evaluation_first_day": str(mat.index[0].date()), "evaluation_last_day": str(mat.index[-1].date()), "cost_bps": cost_bps, "risk_aversion": risk_aversion, "max_weight": max_weight,
           "models": models, "rules": rules, "n_candidates_tested": len(cand), "rows": rows_out, "evidence": {**evidence, "n_aligned_obs": int(len(mat)), "bound_declared": bound,
           "statistic": "daily net return of the candidate minus that of the equal-weight book"}, "sharpe_tests": sharpe_tests, "settings": {"min_train": min_train, "refit_every": refit_every, "n_scenarios": n_scenarios, "seed": seed, "n_boot": n_boot}}
    out["summary"] = summarise(out)
    if keep_streams:
        out["_streams"] = mat
    return out


def summarise(out: dict) -> dict:
    """Plain statements computed from the table (so they cannot say more than it does)."""
    rows = out["rows"]
    ref = rows[REFERENCE]
    dist = {n: r for n, r in rows.items() if r["family"] == "distributional forecast"}
    base = {n: r for n, r in rows.items() if r["family"].startswith("baseline") and n != REFERENCE}
    best_d = max(dist, key=lambda n: dist[n]["net_sharpe"] if dist[n]["net_sharpe"] is not None else -9)
    best_b = max(base, key=lambda n: base[n]["net_sharpe"] if base[n]["net_sharpe"] is not None else -9) if base else None
    ev = out["evidence"]
    beat_ref = [n for n, r in dist.items() if r["net_sharpe"] is not None and ref["net_sharpe"] is not None and r["net_sharpe"] > ref["net_sharpe"]]
    beat_base = [n for n, r in dist.items() if best_b and r["net_sharpe"] is not None and r["net_sharpe"] > base[best_b]["net_sharpe"]]
    def sh(n):
        r = rows.get(n)
        return None if r is None or r["net_sharpe"] is None else r["net_sharpe"]

    def diff(a, b):
        return None if sh(a) is None or sh(b) is None else sh(a) - sh(b)

    contrasts = {"cvar_minus_mv_net_sharpe": {m: diff(f"cvar:{m}", f"mv:{m}") for m in out["models"] if f"cvar:{m}" in rows and f"mv:{m}" in rows},
                 "model_minus_constant_normal_net_sharpe": {r: {m: diff(f"{r}:{m}", f"{r}:constant_normal") for m in out["models"] if m != "constant_normal"} for r in out["rules"] if f"{r}:constant_normal" in rows},
                 "mv_model_minus_mv_sample_net_sharpe": {m: diff(f"mv:{m}", "mv_sample") for m in out["models"] if f"mv:{m}" in rows and "mv_sample" in rows},
                 "cvar_model_minus_cvar_hist_net_sharpe": {m: diff(f"cvar:{m}", "cvar_hist") for m in out["models"] if f"cvar:{m}" in rows and "cvar_hist" in rows}}
    return {"contrasts": contrasts, "reference_net_sharpe": ref["net_sharpe"], "best_distributional": best_d, "best_distributional_net_sharpe": dist[best_d]["net_sharpe"], "best_baseline": best_b, "best_baseline_net_sharpe": base[best_b]["net_sharpe"] if best_b else None,
            "n_distributional": len(dist), "n_distributional_above_equal_weight": len(beat_ref), "n_distributional_above_best_baseline": len(beat_base),
            "sharpe_family_size": out["sharpe_tests"]["family_size"], "sharpe_tests_holm_significant": out["sharpe_tests"]["n_holm_significant_5pct"],
            "sharpe_tests_holm_significant_names": [k for k, v in out["sharpe_tests"]["pairs"].items() if v["holm_p"] < 0.05], "e_bh_rejections": ev["sequential"]["e_bh"]["n_rejected"], "hac_bh_rejections": ev["fixed_sample"]["hac_t_bh"]["n_rejected"], "n_candidates_tested": out["n_candidates_tested"],
            "reality_check_p": (ev["fixed_sample"]["white_reality_check"] or {}).get("p_value"), "spa_p": (ev["fixed_sample"]["hansen_spa"] or {}).get("p_value"),
            "reading": ("The Sharpe ratios are of one historical path of a small universe. A candidate that beats equal weight on that path is not evidence of an edge unless the Holm-adjusted Sharpe-difference tests "
                        f"(family of {out['sharpe_tests']['family_size']}) or the sequential / reality-check procedures over all {out['n_candidates_tested']} candidates reject; where they do not, the difference is within what "
                        "selection among the candidates produces. Note that the e-process and HAC tests are of the mean excess RETURN over equal weight, which penalises a lower-risk book; the Sharpe-difference tests are the "
                        "risk-adjusted comparison.")}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ point-in-time audit
def audit(prices: pd.DataFrame, cut: int, seed: int = 0, **kw) -> dict:
    """Rewrite every return after ``cut`` (row of the log-return frame) with noise ten times as large and require the target weights stamped at decision dates up to ``cut`` to be IDENTICAL. The books of a
    decision may use nothing after its date; so the whole chain (forecasts, trailing correlation, optimiser) is covered."""
    lr = np.log(prices.dropna(how="any").astype(float)).diff().dropna()
    models, rules = list(kw.get("models", ("constant_normal", "vol_scaled_normal"))), list(kw.get("rules", ("mv", "cvar", "invvol")))
    args = dict(horizon=kw.get("horizon", 21), min_train=kw.get("min_train", 500), refit_every=kw.get("refit_every", 4), seed=seed)
    ra, cap, ns = kw.get("risk_aversion", 5.0), kw.get("max_weight", 0.35), kw.get("n_scenarios", 1000)

    def weights(frame):
        fc = decision_forecasts(frame, args["horizon"], models, args["min_train"], args["refit_every"], seed)
        return build_weights(frame, fc, models, rules, ra, cap, ns, seed), fc["positions"]

    a, pos = weights(lr)
    lr2 = lr.copy()
    rng = np.random.default_rng(seed + 7)
    lr2.iloc[cut + 1:] = rng.standard_normal((len(lr) - cut - 1, lr.shape[1])) * (10.0 * lr.std().to_numpy())
    b, pos2 = weights(lr2)
    worst, compared = 0.0, 0
    for n, wa in a["weights"].items():
        wb = b["weights"][n]
        for i, t in enumerate(pos):
            if t <= cut and t in pos2:
                compared += 1
                worst = max(worst, float(np.nanmax(np.abs(wa.iloc[t].to_numpy() - wb.iloc[t].to_numpy()))))
    return {"cut": cut, "decisions_compared": compared, "max_abs_weight_difference": worst, "passed": bool(compared > 0 and worst == 0.0), "candidates": list(a["weights"]),
            "note": "everything after the cut was replaced by noise ten times as large; the weights decided at dates up to the cut must not move"}
