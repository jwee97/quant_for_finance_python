"""Point-in-time walk-forward evaluation of distributional forecasters on a return series.

Setup. At each origin ``t`` (the close of day ``t``) the features use returns up to ``t`` only: ``r_t``, the 5- and 21-day means, the log of the 5-, 21- and 63-day standard deviations, ``|r_t|`` and the 63-day
sum (momentum). The target is the ``h``-day cumulative log return ``y_t = r_{t+1} + ... + r_{t+h}``. A model fitted at origin ``t0`` is trained on the rows ``s`` whose label had ENDED by ``t0`` (``s + h <= t0``: no
label that is still forming), and is refitted every ``refit_every`` origins; between refits it forecasts from the new features with its frozen parameters. Origins are ``stride`` days apart (``stride >= h``
removes the overlap of the scored targets). Training rows with overlapping labels remain dependent: this is stated, not corrected.

``audit`` rewrites every return after a cut and requires that all forecasts issued at origins up to the cut are IDENTICAL (point in time); it is part of the API and the tests.

Models (every one returns a ``Predictive``): the baselines ``constant_normal`` (unconditional normal of the training targets), ``historical`` (their empirical quantiles), ``vol_scaled_normal`` (a normal with
scale ``c`` times the 21-day volatility scaled to the horizon, ``c`` and the mean fitted on training residuals: the strong simple benchmark of the volatility literature); and ``linear_qr``, ``quantile_gbm``,
``cde_kde``, ``dboost_normal``, ``dboost_t``, ``mdn``, ``pnn_normal``, ``pnn_t``, ``bayes_linear``. A score table with the CRPS (closed form where there is one), the log score where a density exists, the
pinball loss at the stated levels, 90% coverage with Wilson intervals and the PIT KS p-value (``stride``-thinned), and a Diebold-Mariano p-value against ``vol_scaled_normal``.
"""

from __future__ import annotations

import math

import numpy as np

from . import density as dn
from . import neural as nn
from . import quantile as qm
from . import scoring as sc
from .predictive import Normal, Predictive, QuantileSet

MODELS = ("constant_normal", "historical", "vol_scaled_normal", "linear_qr", "quantile_gbm", "cde_kde", "dboost_normal", "dboost_t", "mdn", "pnn_normal", "pnn_t", "bayes_linear")
SLOW = {"mdn", "pnn_normal", "pnn_t", "cde_kde", "quantile_gbm"}
BASELINE = "vol_scaled_normal"
WARMUP = 63
FEATURES = ("r_t", "mean_5", "mean_21", "log_std_5", "log_std_21", "log_std_63", "abs_r_t", "sum_63")
LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
MAX_ROWS = 8000
SECONDS_PER_FIT = {"constant_normal": 0.001, "historical": 0.001, "vol_scaled_normal": 0.001, "linear_qr": 0.8, "quantile_gbm": 2.5, "cde_kde": 0.5, "dboost_normal": 0.6, "dboost_t": 0.6, "mdn": 2.5,
                   "pnn_normal": 2.0, "pnn_t": 2.0, "bayes_linear": 0.01}              # at about 1500 training rows on the development machine, rounded up; scaled linearly with the rows by ``estimate_seconds``


def features(returns) -> np.ndarray:
    """``(T, 8)`` feature matrix; row ``t`` uses ``returns[:t + 1]`` only; the first ``WARMUP - 1`` rows are NaN."""
    r = sc.as_vector(returns, "returns", min_len=WARMUP + 10)
    T = len(r)
    X = np.full((T, len(FEATURES)), np.nan)
    c = np.concatenate([[0.0], np.cumsum(r)])
    c2 = np.concatenate([[0.0], np.cumsum(r * r)])

    def mean(k, t):
        return (c[t + 1] - c[t + 1 - k]) / k

    def std(k, t):
        m = mean(k, t)
        return math.sqrt(max((c2[t + 1] - c2[t + 1 - k]) / k - m * m, 1e-18) * k / (k - 1))

    for t in range(WARMUP - 1, T):
        X[t] = [r[t], mean(5, t), mean(21, t), math.log(std(5, t)), math.log(std(21, t)), math.log(std(63, t)), abs(r[t]), c[t + 1] - c[t + 1 - 63]]
    return X


def targets(returns, h: int) -> np.ndarray:
    """``y[t]`` = sum of ``returns[t + 1 : t + h + 1]``; NaN when the window is not complete."""
    r = np.asarray(returns, dtype=float)
    T = len(r)
    c = np.concatenate([[0.0], np.cumsum(r)])
    y = np.full(T, np.nan)
    for t in range(T - h):
        y[t] = c[t + h + 1] - c[t + 1]
    return y


class _VolScaledNormal:
    """Normal with scale ``c * std_21 * sqrt(h)`` and a constant mean: ``c`` is the ratio of the training residual standard deviation to the scaled volatility (a calibration, not a model of volatility)."""

    def __init__(self, h: int):
        self.h = h

    def fit(self, X, y):
        s = np.exp(X[:, 4]) * math.sqrt(self.h)
        self.mu_ = float(np.mean(y))
        self.c_ = float(np.std((y - self.mu_) / s))
        return self

    def predict(self, X):
        return Normal(np.full(len(X), self.mu_), self.c_ * np.exp(X[:, 4]) * math.sqrt(self.h))


class _ConstantNormal:
    def fit(self, X, y):
        self.m, self.s = float(np.mean(y)), float(np.std(y) + 1e-12)
        return self

    def predict(self, X):
        return Normal(np.full(len(X), self.m), np.full(len(X), self.s))


class _Historical:
    def fit(self, X, y):
        self.q = np.quantile(y, np.linspace(0.025, 0.975, 39))
        return self

    def predict(self, X):
        return QuantileSet(np.linspace(0.025, 0.975, 39), np.tile(self.q, (len(X), 1)))


def make_model(name: str, h: int, seed: int = 0):
    if name == "constant_normal":
        return _ConstantNormal()
    if name == "historical":
        return _Historical()
    if name == "vol_scaled_normal":
        return _VolScaledNormal(h)
    if name == "linear_qr":
        return qm.LinearQuantileRegression(levels=(0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975))
    if name == "quantile_gbm":
        return qm.QuantileBoosting(levels=(0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975), n_estimators=80, learning_rate=0.05, max_depth=2, min_samples_leaf=40, seed=seed)
    if name == "cde_kde":
        return dn.ConditionalKDE(k=60)
    if name == "dboost_normal":
        return dn.DistributionalBoosting("normal", n_estimators=150, max_depth=2, min_samples_leaf=50, seed=seed)
    if name == "dboost_t":
        return dn.DistributionalBoosting("student_t", nu=5.0, n_estimators=150, max_depth=2, min_samples_leaf=50, seed=seed)
    if name == "mdn":
        return nn.MixtureDensityNetwork(n_components=2, hidden=(16, 16), epochs=60, patience=8, seed=seed)
    if name == "pnn_normal":
        return nn.ProbabilisticNN("normal", hidden=(16, 16), epochs=60, patience=8, seed=seed)
    if name == "pnn_t":
        return nn.ProbabilisticNN("student_t", hidden=(16, 16), epochs=60, patience=8, seed=seed)
    if name == "bayes_linear":
        return dn.BayesianLinear()
    raise ValueError(f"model must be one of {list(MODELS)}")


def estimate_seconds(models, n_rows: int, horizon: int, stride: int, refit_every: int, min_train: int) -> float:
    n_orig = max(0, (n_rows - horizon - min_train) // stride)
    n_fits = max(1, math.ceil(n_orig / max(refit_every, 1)))
    scale = max(n_rows, 500) / 1500.0
    return 0.3 + sum(SECONDS_PER_FIT[m] * scale * n_fits for m in models) + 0.002 * n_orig * len(models)


def walk_forward(returns, horizon: int = 5, models=("constant_normal", "vol_scaled_normal", "linear_qr", "dboost_normal", "bayes_linear"), min_train: int = 750, refit_every: int = 20, stride: int | None = None,
                 seed: int = 0, oracle=None, keep_forecasts: bool = False) -> dict:
    """The walk-forward run described in the module docstring. ``stride`` defaults to the horizon. ``oracle``: optional ``Predictive`` aligned with ``returns`` (a simulated world: only meaningful when
    ``horizon == 1``) whose scores are reported as the best attainable. Returns the score table, per-origin scores (for the sequential evidence) and, with ``keep_forecasts``, the forecasts."""
    r = sc.as_vector(returns, "returns", min_len=min_train + horizon + 50)
    if len(r) > MAX_ROWS:
        raise ValueError(f"at most {MAX_ROWS} returns")
    if not (isinstance(horizon, int) and 1 <= horizon <= 63) or not (isinstance(min_train, int) and 250 <= min_train <= 4000) or not (isinstance(refit_every, int) and 1 <= refit_every <= 500):
        raise ValueError("horizon 1..63, min_train 250..4000, refit_every 1..500")
    stride = horizon if stride is None else stride
    if not (isinstance(stride, int) and 1 <= stride <= 250):
        raise ValueError("stride must be a whole number from 1 to 250")
    models = list(dict.fromkeys(models))
    if not models or any(m not in MODELS for m in models):
        raise ValueError(f"models must be a non-empty list drawn from {list(MODELS)}")
    if BASELINE not in models:
        models = [BASELINE] + models
    X, y = features(r), targets(r, horizon)
    T = len(r)
    origins = np.arange(max(min_train, WARMUP) + horizon, T - horizon, stride)
    origins = origins[~np.isnan(y[origins])]
    if len(origins) < 20:
        raise ValueError("fewer than 20 origins: lengthen the series or lower min_train / horizon / stride")
    scores = {m: {"crps": [], "log": [], "pit": [], "hit90": [], "q": {p: [] for p in LEVELS}, "mean": [], "std": []} for m in models}
    fitted = {}
    last_fit = None
    summaries = []
    forecasts = {m: [] for m in models}
    skipped = {m: 0 for m in models}
    for i, t in enumerate(origins):
        if last_fit is None or i - last_fit >= refit_every:
            rows = np.arange(WARMUP - 1, t - horizon + 1)                                           # labels s + h <= t have ended by the origin
            rows = rows[~np.isnan(y[rows])]
            for m in models:
                try:
                    fitted[m] = make_model(m, horizon, seed).fit(X[rows], y[rows])
                except ValueError as e:
                    fitted[m] = None
                    skipped[m] += 1
                    scores[m].setdefault("fit_error", str(e))
            last_fit = i
        for m in models:
            if fitted[m] is None:
                continue
            p: Predictive = fitted[m].predict(X[t:t + 1])
            yy = np.array([y[t]])
            q = p.quantile(list(LEVELS))[0]
            lo, hi = p.interval(0.9)
            scores[m]["crps"].append(float(p.crps(yy)[0]))
            try:
                scores[m]["log"].append(float(-p.logpdf(yy)[0]))
            except NotImplementedError:
                pass
            scores[m]["pit"].append(float(p.pit(yy)[0]))
            scores[m]["hit90"].append(float(lo[0] <= y[t] <= hi[0]))
            for k, lv in enumerate(LEVELS):
                scores[m]["q"][lv].append(float(q[k]))
            scores[m]["mean"].append(float(p.mean()[0]) if not isinstance(p, QuantileSet) else float(p.mean()[0]))
            scores[m]["std"].append(float(p.std()[0]))
            if keep_forecasts:
                forecasts[m].append(p)
        if oracle is not None:
            scores.setdefault("oracle", {"crps": [], "log": [], "pit": [], "hit90": []})
            o = oracle.subset([t])
            scores["oracle"]["crps"].append(float(o.crps(np.array([y[t]]))[0]))
            scores["oracle"]["log"].append(float(-o.logpdf(np.array([y[t]]))[0]))
            scores["oracle"]["pit"].append(float(o.pit(np.array([y[t]]))[0]))
            lo, hi = o.interval(0.9)
            scores["oracle"]["hit90"].append(float(lo[0] <= y[t] <= hi[0]))
        summaries.append((int(t), {m: (scores[m]["mean"][-1], scores[m]["std"][-1], scores[m]["q"][0.05][-1], scores[m]["q"][0.95][-1]) for m in models if fitted[m] is not None}))
    yo = y[origins]
    table = {}
    base = np.array(scores[BASELINE]["crps"])
    for m in models + (["oracle"] if oracle is not None else []):
        s = scores[m]
        if not s["crps"]:
            table[m] = {"note": "could not be fitted: " + s.get("fit_error", "unknown"), "skipped_fits": skipped.get(m, 0)}
            continue
        n = len(s["crps"])
        hits = np.array(s["hit90"])
        row = {"n": n, "crps": float(np.mean(s["crps"])), "log_score": float(np.mean(s["log"])) if len(s["log"]) == n else None, "coverage_90": float(hits.mean()), "coverage_90_interval": list(sc.wilson(int(hits.sum()), n)),
               "pit_ks_p": float(sc.pit_p(s["pit"]) if hasattr(sc, "pit_p") else np.nan) if n >= 20 else None, "crps_skill_vs_baseline": float(1 - np.mean(s["crps"]) / base.mean()), "skipped_fits": skipped.get(m, 0)}
        row["pit_ks_p"] = float(sc.pit_diagnostics(np.array(s["pit"]))["ks"]["p_value"]) if n >= 20 else None
        if m != BASELINE and m != "oracle":
            row["dm_vs_baseline"] = sc.skill_test(np.array(s["crps"]), base, lag=max(0, math.ceil(horizon / stride) - 1))
        if m in models and "q" in s and s["q"][0.05]:
            qs = np.column_stack([s["q"][lv] for lv in LEVELS])
            row["pinball"] = {f"{lv:g}": float(v) for lv, v in zip(LEVELS, sc.pinball(LEVELS, qs, yo[:len(qs)]).mean(axis=0))}
        table[m] = row
    out = {"horizon": horizon, "stride": stride, "min_train": min_train, "refit_every": refit_every, "n_origins": int(len(origins)), "first_origin": int(origins[0]), "last_origin": int(origins[-1]), "baseline": BASELINE,
           "models": table, "per_origin_crps": {m: scores[m]["crps"] for m in models if scores[m]["crps"]}, "origins": origins.tolist(), "realised": yo.tolist(), "features": list(FEATURES),
           "per_origin_log": {m: scores[m]["log"] for m in models if len(scores[m]["log"]) == len(scores[m]["crps"]) and scores[m]["log"]}, "pit": {m: scores[m]["pit"] for m in models if scores[m]["pit"]},
           "summaries": summaries, "notes": ["each model is trained only on rows whose label had ended by the origin", f"refitted every {refit_every} origins; frozen in between", "training labels of overlapping horizons are dependent rows"]}
    if oracle is not None:
        out["per_origin_crps"]["oracle"] = scores["oracle"]["crps"]
    if keep_forecasts:
        out["forecasts"] = forecasts
    return out


def audit(returns, cut: int, models=("constant_normal", "vol_scaled_normal", "linear_qr", "dboost_normal", "bayes_linear"), seed: int = 0, **kw) -> dict:
    """Point-in-time audit: run ``walk_forward``, rewrite every return after ``cut`` with independent noise of ten times the scale, run again, and require identical forecast summaries (mean, std, 5% and 95%
    quantiles) at every origin ``t`` with ``t + horizon <= cut`` (the forecasts that may not depend on anything after the cut). Reports the number of origins compared and any difference."""
    r = sc.as_vector(returns, "returns", min_len=500)
    h = int(kw.get("horizon", 5))
    if not (isinstance(cut, int) and 300 < cut < len(r) - 40):
        raise ValueError("cut must be a whole number inside the series, leaving room on both sides")
    a = walk_forward(r, models=models, seed=seed, **kw)
    r2 = r.copy()
    r2[cut + 1:] = np.random.default_rng(seed + 99).standard_normal(len(r) - cut - 1) * (10.0 * r.std())
    b = walk_forward(r2, models=models, seed=seed, **kw)
    sa, sb = dict(a["summaries"]), dict(b["summaries"])
    compared, worst = 0, 0.0
    for t in sa:
        if t + h <= cut and t in sb:
            compared += 1
            for m in sa[t]:
                worst = max(worst, float(np.max(np.abs(np.array(sa[t][m]) - np.array(sb[t][m])))))
    return {"cut": cut, "origins_compared": compared, "max_abs_difference": worst, "passed": bool(compared > 0 and worst == 0.0), "models": list(models),
            "note": "every return after the cut was replaced by noise ten times as large; forecasts issued at origins whose target window ends by the cut must not move"}
