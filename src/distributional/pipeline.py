"""Point-in-time walk-forward evaluation of distributional forecasters on a return series.

Setup. At each origin ``t`` (the close of day ``t``) the features use returns up to ``t`` only: ``r_t``, the 5- and 21-day means, the log of the 5-, 21- and 63-day standard deviations, ``|r_t|`` and the 63-day
sum (momentum). The target is the ``h``-day cumulative log return ``y_t = r_{t+1} + ... + r_{t+h}``. A model fitted at origin ``t0`` is trained on the rows ``s`` whose label had ENDED by ``t0`` (``s + h <= t0``: no
label that is still forming), and is refitted every ``refit_every`` origins; between refits it forecasts from the new features with its frozen parameters. Origins are ``stride`` days apart (``stride >= h``
removes the overlap of the scored targets). Training rows with overlapping labels remain dependent: this is stated, not corrected.

``audit`` rewrites every return after a cut and requires that all forecasts issued at origins up to the cut are IDENTICAL (point in time); it is part of the API and the tests.

Models (every one returns a ``Predictive``): the baselines ``constant_normal`` (unconditional normal of the training targets), ``historical`` (their empirical quantiles), ``vol_scaled_normal`` (a normal whose log
scale is linear in the log 21-day volatility, fitted by maximum likelihood: the simple volatility benchmark); and ``linear_qr``, ``quantile_gbm``,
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

MODELS = ("constant_normal", "constant_student_t", "historical", "vol_scaled_normal", "linear_qr", "quantile_gbm", "cde_kde", "dboost_normal", "dboost_t", "mdn", "pnn_normal", "pnn_t", "bayes_linear")
SLOW = {"mdn", "pnn_normal", "pnn_t", "cde_kde", "quantile_gbm"}
BASELINE = "vol_scaled_normal"
WARMUP = 63
FEATURES = ("r_t", "mean_5", "mean_21", "log_std_5", "log_std_21", "log_std_63", "abs_r_t", "sum_63")
LEVELS = (0.05, 0.25, 0.5, 0.75, 0.95)
Q19 = np.linspace(0.05, 0.95, 19)
MAX_ROWS = 8000
SECONDS_PER_FIT = {"constant_normal": 0.001, "constant_student_t": 0.01, "historical": 0.001, "vol_scaled_normal": 0.001, "linear_qr": 0.8, "quantile_gbm": 2.5, "cde_kde": 0.5, "dboost_normal": 0.6, "dboost_t": 0.6, "mdn": 2.5,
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
    """Normal whose log scale is linear in the log 21-day volatility: ``log sigma = a + b (log std_21 + 0.5 log h)``, with a constant mean, ``a`` and ``b`` by Gaussian maximum likelihood on the training rows. ``b < 1``
    is the regression to the mean that a noisy 21-day estimate of volatility needs (``b = 1`` would trust it fully); fitting it keeps this baseline honest: a model that only rescales the 21-day volatility
    can be WORSE than the unconditional normal in a world with moderate volatility clustering (measured)."""

    def __init__(self, h: int):
        self.h = h

    def fit(self, X, y):
        from scipy import optimize

        z = X[:, 4] + 0.5 * math.log(self.h)
        self.mu_ = float(np.mean(y))
        e2 = (y - self.mu_) ** 2
        f = lambda t: float(np.sum(t[0] + t[1] * z + 0.5 * e2 * np.exp(-2.0 * (t[0] + t[1] * z))))
        r = optimize.minimize(f, [float(np.log(np.std(y) + 1e-12) - np.mean(z)), 1.0], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 400})
        self.a_, self.b_ = float(r.x[0]), float(r.x[1])
        return self

    def predict(self, X):
        return Normal(np.full(len(X), self.mu_), np.exp(self.a_ + self.b_ * (X[:, 4] + 0.5 * math.log(self.h))))


class _ConstantNormal:
    def fit(self, X, y):
        self.m, self.s = float(np.mean(y)), float(np.std(y) + 1e-12)
        return self

    def predict(self, X):
        return Normal(np.full(len(X), self.m), np.full(len(X), self.s))


class _ConstantStudentT:
    """Unconditional Student t of the training targets, location, scale and degrees of freedom by maximum likelihood (the heavy-tailed constant baseline of the benchmark policy ``dist.mdn_pnn``); the degrees of
    freedom are kept above 2.2 so that the variance exists (``predictive.StudentT`` requires it)."""

    def fit(self, X, y):
        from scipy import stats

        nu, loc, scale = stats.t.fit(np.asarray(y, dtype=float))
        self.nu, self.m, self.s = float(min(max(nu, 2.2), 200.0)), float(loc), float(max(scale, 1e-12))
        return self

    def predict(self, X):
        from .predictive import StudentT

        return StudentT(np.full(len(X), self.m), np.full(len(X), self.s), self.nu)


class _Historical:
    def fit(self, X, y):
        self.q = np.quantile(y, np.linspace(0.025, 0.975, 39))
        return self

    def predict(self, X):
        return QuantileSet(np.linspace(0.025, 0.975, 39), np.tile(self.q, (len(X), 1)))


def make_model(name: str, h: int, seed: int = 0):
    if name == "constant_normal":
        return _ConstantNormal()
    if name == "constant_student_t":
        return _ConstantStudentT()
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
    scores = {m: {"crps": [], "crps_q": [], "exact": True, "log": [], "pit": [], "hit90": [], "q": {p: [] for p in LEVELS}, "mean": [], "std": []} for m in models}
    fitted = {}
    forecasts = {m: [] for m in models}
    skipped = {m: 0 for m in models}
    by_origin: dict = {}
    for b0 in range(0, len(origins), refit_every):
        idx = origins[b0:b0 + refit_every]
        first = int(idx[0])
        rows = np.arange(WARMUP - 1, first - horizon + 1)                                          # labels s + h <= first have ended by the first origin of the block
        rows = rows[~np.isnan(y[rows])]
        for m in models:
            try:
                fitted[m] = make_model(m, horizon, seed).fit(X[rows], y[rows])
            except ValueError as e:
                fitted[m] = None
                skipped[m] += 1
                scores[m].setdefault("fit_error", str(e))
        yb = y[idx]
        for m in models:
            if fitted[m] is None:
                continue
            pr: Predictive = fitted[m].predict(X[idx])                                             # the frozen model forecasts each origin of the block from that origin's own features
            q = pr.quantile(list(LEVELS))
            lo, hi = pr.interval(0.9)
            scores[m]["crps"] += pr.crps(yb).tolist()
            scores[m]["exact"] = not isinstance(pr, QuantileSet)
            scores[m]["crps_q"] += sc.crps_quantiles(Q19, pr.quantile(Q19), yb).tolist()                  # the same finite-level approximation for every model: comparable across families
            try:
                scores[m]["log"] += (-pr.logpdf(yb)).tolist()
            except NotImplementedError:
                pass
            scores[m]["pit"] += pr.pit(yb).tolist()
            scores[m]["hit90"] += ((yb >= lo) & (yb <= hi)).astype(float).tolist()
            for k, lv in enumerate(LEVELS):
                scores[m]["q"][lv] += q[:, k].tolist()
            mean, std = pr.mean(), pr.std()
            scores[m]["mean"] += mean.tolist()
            scores[m]["std"] += std.tolist()
            for j, t in enumerate(idx):
                by_origin.setdefault(int(t), {})[m] = (float(mean[j]), float(std[j]), float(q[j, 0]), float(q[j, -1]))
            if keep_forecasts:
                forecasts[m].append(pr)
        if oracle is not None:
            scores.setdefault("oracle", {"crps": [], "log": [], "pit": [], "hit90": []})
            o = oracle.subset(idx)
            scores["oracle"]["crps"] += o.crps(yb).tolist()
            scores["oracle"]["log"] += (-o.logpdf(yb)).tolist()
            scores["oracle"]["pit"] += o.pit(yb).tolist()
            lo, hi = o.interval(0.9)
            scores["oracle"]["hit90"] += ((yb >= lo) & (yb <= hi)).astype(float).tolist()
    summaries = [(t, by_origin[t]) for t in sorted(by_origin)]
    yo = y[origins]
    table = {}
    base = np.array(scores[BASELINE]["crps"])
    base_q = np.array(scores[BASELINE]["crps_q"])
    cmp_series = {}
    for m in models + (["oracle"] if oracle is not None else []):
        s = scores[m]
        if not s["crps"]:
            table[m] = {"note": "could not be fitted: " + s.get("fit_error", "unknown"), "skipped_fits": skipped.get(m, 0)}
            continue
        n = len(s["crps"])
        hits = np.array(s["hit90"])
        exact = s.get("exact", True) and scores[BASELINE].get("exact", True)                                # compare on the exact CRPS only when both forecasts have one; else on the 19-level approximation for both
        mine, ref = (np.array(s["crps"]), base) if exact else (np.array(s["crps_q"]) if m != "oracle" else np.array(s["crps"]), base_q)
        if m != "oracle":
            cmp_series[m] = {"score": mine.tolist(), "baseline": ref.tolist(), "kind": "crps" if exact else "crps_q19"}
        row = {"n": n, "crps": float(np.mean(s["crps"])), "log_score": float(np.mean(s["log"])) if len(s["log"]) == n else None, "coverage_90": float(hits.mean()), "coverage_90_interval": list(sc.wilson(int(hits.sum()), n)),
               "pit_ks_p": float(sc.pit_p(s["pit"]) if hasattr(sc, "pit_p") else np.nan) if n >= 20 else None, "crps_skill_vs_baseline": float(1 - mine.mean() / ref.mean()), "comparison_score": "crps" if exact else "crps_q19", "crps_q19": float(np.mean(s["crps_q"])) if s.get("crps_q") else None, "skipped_fits": skipped.get(m, 0)}
        row["pit_ks_p"] = float(sc.pit_diagnostics(np.array(s["pit"]))["ks"]["p_value"]) if n >= 20 else None
        if m != BASELINE and m != "oracle":
            row["dm_vs_baseline"] = sc.skill_test(mine, ref, lag=max(0, math.ceil(horizon / stride) - 1))
        if m in models and "q" in s and s["q"][0.05]:
            qs = np.column_stack([s["q"][lv] for lv in LEVELS])
            row["pinball"] = {f"{lv:g}": float(v) for lv, v in zip(LEVELS, sc.pinball(LEVELS, qs, yo[:len(qs)]).mean(axis=0))}
        table[m] = row
    out = {"horizon": horizon, "stride": stride, "min_train": min_train, "refit_every": refit_every, "n_origins": int(len(origins)), "first_origin": int(origins[0]), "last_origin": int(origins[-1]), "baseline": BASELINE,
           "models": table, "per_origin_crps": {m: scores[m]["crps"] for m in models if scores[m]["crps"]}, "per_origin_crps_q": {m: scores[m]["crps_q"] for m in models if scores[m]["crps_q"]}, "per_origin_cmp": cmp_series, "origins": origins.tolist(), "realised": yo.tolist(), "features": list(FEATURES),
           "per_origin_log": {m: scores[m]["log"] for m in models if len(scores[m]["log"]) == len(scores[m]["crps"]) and scores[m]["log"]}, "pit": {m: scores[m]["pit"] for m in models if scores[m]["pit"]},
           "summaries": summaries, "notes": ["each model is trained only on rows whose label had ended by the origin", f"refitted every {refit_every} origins; frozen in between", "training labels of overlapping horizons are dependent rows"]}
    if oracle is not None:
        out["per_origin_crps"]["oracle"] = scores["oracle"]["crps"]
    if keep_forecasts:
        out["forecasts"] = forecasts
    return out


def audit(returns, cut: int, models=("constant_normal", "vol_scaled_normal", "linear_qr", "dboost_normal", "bayes_linear"), seed: int = 0, **kw) -> dict:
    """Point-in-time audit: run ``walk_forward``; then, for each of TWO cuts, rewrite every return after the cut with independent noise ten times the scale, run again, and require identical forecast summaries
    (mean, std, 5% and 95% quantiles) at every origin up to the cut: a forecast issued on day ``t`` may depend on nothing after ``t``. The cuts are (1) the last ORIGIN at or before ``cut`` (so that an origin
    sits exactly on the cut and a feature that reads even one day ahead is exposed) and (2) the first origin of the refit block that contains it, because a model fitted at a block's first origin ``t0`` is used by
    every origin of the block and a training label that ended one day late (``t0 + 1``) shows up only if the rewrite starts exactly at ``t0``. Reports the number of origins compared and the largest difference."""
    r = sc.as_vector(returns, "returns", min_len=500)
    if not (isinstance(cut, int) and 300 < cut < len(r) - 40):
        raise ValueError("cut must be a whole number inside the series, leaving room on both sides")
    a = walk_forward(r, models=models, seed=seed, **kw)
    origins = list(a["origins"])
    on_grid = [i for i, o in enumerate(origins) if o <= cut]
    if not on_grid:
        raise ValueError("no forecast origin falls before the cut: move the cut later or shorten min_train")
    i_cut = on_grid[-1]
    refit = int(kw.get("refit_every", 20))
    cut_points = sorted({int(origins[i_cut]), int(origins[(i_cut // refit) * refit])})
    sa = dict(a["summaries"])
    compared_total, worst = 0, 0.0
    for c in cut_points:
        r2 = r.copy()
        r2[c + 1:] = np.random.default_rng(seed + 99).standard_normal(len(r) - c - 1) * (10.0 * r.std())
        b = walk_forward(r2, models=models, seed=seed, **kw)
        sb = dict(b["summaries"])
        for t in sa:
            if t <= c and t in sb:
                compared_total += 1
                for m in sa[t]:
                    worst = max(worst, float(np.max(np.abs(np.array(sa[t][m]) - np.array(sb[t][m])))))
    return {"cut": cut, "cut_effective": cut_points[-1], "cuts_checked": cut_points, "origins_compared": compared_total, "max_abs_difference": worst, "passed": bool(compared_total > 0 and worst == 0.0), "models": list(models),
            "note": "everything after each cut was replaced by noise ten times as large; forecasts issued at origins up to the cut must not move (their targets, which end after the cut, are not compared)"}


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ cross-sectional evaluation on a simulated world
WORLD_MODELS = ("constant_normal", "linear_qr", "quantile_gbm", "cde_kde", "dboost_normal", "dboost_t", "mdn", "pnn_normal", "pnn_t", "bayes_linear")


def evaluate_world(world: str, n_train: int = 2000, n_test: int = 2000, models=WORLD_MODELS, seed: int = 0) -> dict:
    """Fit each model on ``n_train`` simulated rows and score it on ``n_test`` fresh rows of the same world, against the ORACLE (the true conditional law). ``constant_normal`` is the unconditional normal.
    Quantile-only models (``linear_qr``, ``quantile_gbm``) are scored by the CRPS approximated from their levels (``crps_quantiles``: it ignores the tails beyond the outer levels), so their CRPS is compared
    with the oracle's CRPS computed the SAME way from the oracle's quantiles (``oracle_same_levels_crps``) and not with its exact CRPS."""
    import time

    from . import report as rp
    from . import sim

    if not (isinstance(n_train, int) and 200 <= n_train <= 6000) or not (isinstance(n_test, int) and 200 <= n_test <= 6000):
        raise ValueError("n_train and n_test must be whole numbers from 200 to 6000")
    models = list(dict.fromkeys(models))
    if not models or any(m not in WORLD_MODELS for m in models):
        raise ValueError(f"models must be a non-empty list drawn from {list(WORLD_MODELS)}")
    tr, te = sim.simulate(world, n_train, seed=seed), sim.simulate(world, n_test, seed=seed + 100_000)
    o = te["oracle"]
    out = {"world": world, "description": tr["description"], "label": tr["label"], "n_train": n_train, "n_test": n_test, "seed": seed, "models": {}}
    osb = rp.predictive_scoreboard(o, te["y"])
    out["oracle"] = {k: osb[k] for k in ("crps", "log_score", "pinball", "coverage", "pit", "sharpness")}
    for m in models:
        t0 = time.time()
        try:
            pred = make_model(m, 1, seed).fit(tr["X"], tr["y"]).predict(te["X"])
        except ValueError as e:
            out["models"][m] = {"note": f"could not be fitted: {e}"}
            continue
        sb = rp.predictive_scoreboard(pred, te["y"])
        row = {k: sb[k] for k in ("family", "crps", "log_score", "pinball", "coverage", "pit", "sharpness")}
        if "mincer_zarnowitz_mean" in sb:
            row["mincer_zarnowitz_mean"] = sb["mincer_zarnowitz_mean"]
        if isinstance(pred, QuantileSet):
            ref = float(QuantileSet(pred.levels, o.quantile(pred.levels)).crps(te["y"]).mean())
            row["oracle_same_levels_crps"] = ref
            row["crps_excess_over_oracle"] = float(sb["crps"] / ref - 1.0)
        else:
            row["crps_excess_over_oracle"] = float(sb["crps"] / osb["crps"] - 1.0)
        row["fit_seconds"] = round(time.time() - t0, 2)
        row["per_forecast_crps"] = sb["per_forecast"]["crps"]
        out["models"][m] = row
    return out
