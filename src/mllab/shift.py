"""Distribution shift, transfer and domain adaptation (MASTER_SPEC 14: distribution shift detection, cross-market transfer learning, temporal transfer learning, domain adaptation).

**Detection.** Per feature: PSI and the two-sample KS statistic (reused from :mod:`src.ml.drift`, KS with effective sample sizes), BH-adjusted across features. Jointly: a classifier two-sample test (C2ST;
Lopez-Paz and Oquab 2017): a classifier is trained to tell reference rows from recent rows and its cross-validated AUC is compared with 0.5 by a permutation test (labels permuted, the same cross-validation
repeated); and the kernel two-sample MMD (Gretton et al. 2012) with a Gaussian kernel at the median-heuristic bandwidth and a permutation p-value. :func:`mmd2_unbiased` equals, in expectation, the closed form
``2 sqrt(s^2/(s^2+2)) (1 - exp(-d^2 / (2 (s^2+2))))`` for two unit-variance normals whose means differ by ``d`` (kernel bandwidth ``s``): the tests check it. Rows from adjacent dates are dependent, so p-values
are approximate; the permutation is over DATES in blocks when ``block`` is set.

**Temporal transfer.** A model fitted on an early era is applied, with no refit, to later windows: :func:`temporal_transfer` returns the IC by gap since the fit and the IC of a model refitted at each window start
(the walk-forward alternative). If the world is stable the two agree; after a concept shift the frozen model decays and can go negative.

**Cross-market transfer.** :func:`simulate_two_markets` draws two sets of assets whose true coefficient vectors have correlation ``similarity``; :func:`cross_market` applies the platform's disjoint-domain
protocol (:mod:`src.ml.transfer`: source fitted on rows whose labels ended by the cutoff, the target scored only afterwards, a from-scratch target model as the comparison, negative transfer a result) to it.

**Domain adaptation.** With labelled source rows and UNLABELLED target features: :func:`importance_weights` estimates the density ratio ``p_target(x)/p_source(x)`` with a logistic discriminator
(Shimodaira 2000: weighting the source loss by the ratio makes the fit target-optimal under covariate shift); :func:`coral` re-colours the source features to the target's covariance
(Sun, Feng and Saenko 2016) so that the covariance of the aligned source equals the target's exactly. Neither helps when there is no covariate shift (a negative control) or when the shift is in the labelling
function itself (concept shift): no use of unlabelled features can repair that.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import linalg, stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from ..ml import drift as dr
from ..ml import transfer as tr
from ..validation.forecast_tests import benjamini_hochberg
from . import core as cm


# ------------------------------------------------------------------------------------------------------------------ detection
def feature_shift_table(ref: pd.DataFrame, new: pd.DataFrame, fdr: float = 0.1) -> pd.DataFrame:
    rows = {}
    for c in ref.columns:
        ne = (dr.panel_effective_n(ref[c].unstack("asset")), dr.panel_effective_n(new[c].unstack("asset"))) if isinstance(ref.index, pd.MultiIndex) else None       # rows of one asset on neighbouring dates are not independent
        k = dr.ks_effective(ref[c].to_numpy(), new[c].to_numpy(), ne)
        rows[c] = {"psi": dr.psi(ref[c].to_numpy(), new[c].to_numpy()), "ks": k["statistic"], "ks_p": k["p_value"], "mean_shift_sd": float((new[c].mean() - ref[c].mean()) / (ref[c].std() or np.nan))}
    tab = pd.DataFrame(rows).T
    p = tab["ks_p"].astype(float).fillna(1.0).to_numpy()
    tab["bh_reject"] = benjamini_hochberg(p, fdr)
    return tab


def _cv_auc(X: np.ndarray, z: np.ndarray, model: str, folds: int, seed: int) -> float:
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    pr = np.zeros(len(z))
    for a, b in skf.split(X, z):
        clf = LogisticRegression(max_iter=300, C=1.0) if model == "logistic" else HistGradientBoostingClassifier(max_depth=3, max_iter=40, learning_rate=0.1, random_state=seed)
        clf.fit(X[a], z[a])
        pr[b] = clf.predict_proba(X[b])[:, 1]
    return float(roc_auc_score(z, pr))


def c2st(A, B, model: str = "logistic", folds: int = 4, n_perm: int = 60, seed: int = 0, max_rows: int = 2000) -> dict:
    """Classifier two-sample test: cross-validated AUC of telling rows of ``A`` from rows of ``B`` and its permutation p-value (labels permuted, same folds; ``(1 + #{AUC_perm >= AUC}) / (1 + n_perm)``).
    AUC 0.5 means the two samples are indistinguishable by this classifier."""
    rng = np.random.default_rng(seed)
    A, B = np.asarray(A, float), np.asarray(B, float)
    if len(A) > max_rows:
        A = A[rng.choice(len(A), max_rows, replace=False)]
    if len(B) > max_rows:
        B = B[rng.choice(len(B), max_rows, replace=False)]
    X = np.vstack([A, B])
    z = np.r_[np.zeros(len(A)), np.ones(len(B))]
    auc = _cv_auc(X, z, model, folds, seed)
    perm = [_cv_auc(X, rng.permutation(z), model, folds, seed) for _ in range(int(n_perm))]
    return {"auc": auc, "p_value": float((1 + sum(a >= auc for a in perm)) / (1 + len(perm))), "perm_mean_auc": float(np.mean(perm)), "n_a": int(len(A)), "n_b": int(len(B)), "model": model}


def _sqdist(A, B):
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0.0)


def mmd2_unbiased(A, B, bandwidth: float | None = None) -> float:
    """Unbiased estimate of the squared MMD with the Gaussian kernel ``exp(-|x-y|^2 / (2 s^2))``; ``s`` defaults to the median of the pairwise distances of the pooled sample (median heuristic)."""
    A, B = np.asarray(A, float).reshape(len(A), -1), np.asarray(B, float).reshape(len(B), -1)
    if bandwidth is None:
        Z = np.vstack([A, B])
        d = np.sqrt(_sqdist(Z, Z))
        bandwidth = float(np.median(d[np.triu_indices(len(Z), 1)]))
    g = 1.0 / (2.0 * bandwidth ** 2)
    Kaa, Kbb, Kab = np.exp(-g * _sqdist(A, A)), np.exp(-g * _sqdist(B, B)), np.exp(-g * _sqdist(A, B))
    n, m = len(A), len(B)
    return float((Kaa.sum() - np.trace(Kaa)) / (n * (n - 1)) + (Kbb.sum() - np.trace(Kbb)) / (m * (m - 1)) - 2 * Kab.mean())


def mmd_test(A, B, n_perm: int = 100, seed: int = 0, max_rows: int = 800) -> dict:
    """MMD^2 with a permutation p-value (the pooled sample is shuffled between the two groups; the bandwidth is the median heuristic of the pooled sample and held fixed)."""
    rng = np.random.default_rng(seed)
    A, B = np.asarray(A, float), np.asarray(B, float)
    if len(A) > max_rows:
        A = A[rng.choice(len(A), max_rows, replace=False)]
    if len(B) > max_rows:
        B = B[rng.choice(len(B), max_rows, replace=False)]
    Z = np.vstack([A, B])
    d = np.sqrt(_sqdist(Z, Z))
    s = float(np.median(d[np.triu_indices(len(Z), 1)]))
    stat = mmd2_unbiased(A, B, s)
    null = []
    for _ in range(int(n_perm)):
        ix = rng.permutation(len(Z))
        null.append(mmd2_unbiased(Z[ix[: len(A)]], Z[ix[len(A):]], s))
    return {"mmd2": stat, "p_value": float((1 + sum(v >= stat for v in null)) / (1 + len(null))), "bandwidth": s}


def detect_shift(panel: cm.Panel, split_frac: float = 0.6, n_perm: int = 60, seed: int = 0) -> dict:
    """Reference = dates before ``split_frac`` of the sample, recent = after. Per-feature PSI / KS (BH across features), C2ST and MMD on the joint features. Information used: features only (no labels)."""
    d = panel.dates
    cut = d[int(split_frac * len(d))]
    di = panel.X.index.get_level_values(0)
    ref, new = panel.X[di < cut], panel.X[di >= cut]
    tab = feature_shift_table(ref, new)
    rng = np.random.default_rng(seed)
    a = ref.to_numpy()[rng.choice(len(ref), min(len(ref), 2000), replace=False)]
    b = new.to_numpy()[rng.choice(len(new), min(len(new), 2000), replace=False)]
    return {"cut": str(cut.date()), "features": tab, "c2st": c2st(a, b, "logistic", 4, n_perm, seed), "c2st_gbm": c2st(a, b, "gbm", 4, max(n_perm // 3, 15), seed, 1500), "mmd": mmd_test(a[:600], b[:600], n_perm, seed), "n_ref": int(len(ref)), "n_new": int(len(new))}


# ------------------------------------------------------------------------------------------------------------------ temporal transfer
def temporal_transfer(panel: cm.Panel, model: str = "ridge", complexity: float | None = None, train_frac: float = 0.4, window: int = 63, seed: int = 0, refit_window: int = 150) -> dict:
    """Fit once on the first ``train_frac`` of the dates (labels ended by then) and apply the frozen model to consecutive windows of ``window`` dates; compare with a model refitted at the start of each window on the last ``refit_window`` dates (a rolling window adapts after a shift; an expanding one would stay dominated by the old regime)."""
    n = len(panel.dates)
    end = int(train_frac * n)
    di = pd.Series(np.arange(n), index=panel.dates).reindex(panel.X.index.get_level_values(0)).to_numpy()
    tr_rows = (di < end - panel.horizon) & panel.y.notna().to_numpy()
    est = cm.make_model(model, complexity, seed).fit(panel.X.to_numpy(float)[tr_rows], panel.y.to_numpy(float)[tr_rows])
    frozen = pd.Series(est.predict(panel.X.to_numpy(float)), index=panel.X.index)
    refit = cm.walk_forward(panel, lambda: cm.make_model(model, complexity, seed), None, end, window, "rolling", rolling=int(refit_window))
    rows = []
    for k, a in enumerate(range(end, n - window + 1, window)):
        m = (di >= a) & (di < a + window)
        s_f = cm.daily_ic(frozen[m], panel.y[m]).mean()
        s_r = cm.daily_ic(refit[m], panel.y[m]).mean()
        rows.append({"window": k, "gap_dates": a - end, "start": str(panel.dates[a].date()), "ic_frozen": float(s_f), "ic_refit": float(s_r)})
    tab = pd.DataFrame(rows)
    half = len(tab) // 2
    return {"table": tab, "frozen_first_half": float(tab["ic_frozen"].iloc[:half].mean()) if half else float("nan"), "frozen_second_half": float(tab["ic_frozen"].iloc[half:].mean()), "refit_mean": float(tab["ic_refit"].mean()),
            "frozen_mean": float(tab["ic_frozen"].mean()), "train_end": str(panel.dates[end - 1].date())}


# ------------------------------------------------------------------------------------------------------------------ cross-market
def simulate_two_markets(similarity: float = 0.8, n_assets_each: int = 20, n_days: int = 700, n_features: int = 5, strength: float = 0.3, phi_x: float = 0.9, seed: int = 0) -> dict:
    """Two sets of assets (``market_a`` = ``S..``, ``market_b`` = ``T..``) whose true linear coefficient vectors have correlation ``similarity`` (``b_B = rho b_A + sqrt(1 - rho^2) b_perp``, unit norm each). Features
    are the same kind in both; labels are one-period-ahead and demeaned within market. A negative ``similarity`` is a market that works the opposite way."""
    rng = np.random.default_rng(seed)
    F = int(n_features)
    bA = rng.standard_normal(F)
    bA /= np.linalg.norm(bA)
    perp = rng.standard_normal(F)
    perp -= (perp @ bA) * bA
    perp /= np.linalg.norm(perp)
    rho = float(similarity)
    bB = rho * bA + np.sqrt(max(1 - rho ** 2, 0.0)) * perp
    idx = pd.bdate_range("2014-01-02", periods=n_days)
    parts, ys = [], []
    for tag, b in (("S", bA), ("T", bB)):
        N = int(n_assets_each)
        Z = np.zeros((n_days + 1, N, F))
        Z[0] = rng.standard_normal((N, F))
        for t in range(1, n_days + 1):
            Z[t] = phi_x * Z[t - 1] + np.sqrt(1 - phi_x ** 2) * rng.standard_normal((N, F))
        g = Z[:-1] @ b
        y = strength * g + rng.standard_normal((n_days, N))
        y = y - y.mean(axis=1, keepdims=True)
        mi = pd.MultiIndex.from_product([idx, [f"{tag}{i:02d}" for i in range(N)]], names=["date", "asset"])
        parts.append(pd.DataFrame(Z[:-1].reshape(-1, F), index=mi, columns=[f"f{j}" for j in range(F)]))
        ys.append(pd.Series(y.reshape(-1), index=mi))
    X, y = pd.concat(parts).sort_index(), pd.concat(ys).sort_index()
    return {"X": X, "y": y, "dates": idx, "source_assets": [a for a in X.index.get_level_values(1).unique() if a.startswith("S")], "target_assets": [a for a in X.index.get_level_values(1).unique() if a.startswith("T")],
            "coef_correlation": float(bA @ bB), "truth": "SYNTHETIC two-market world: the coefficient vectors of the two markets have the stated correlation"}


def cross_market(world: dict, source_end_frac: float = 0.5, eval_start_frac: float = 0.6, horizon: int = 1, alpha: float = 10.0, representation: str = "model", target_history_frac: float | None = None) -> dict:
    """The platform's transfer protocol on a two-market world: the source model is fitted on the source assets up to the cutoff, scored on the target assets after ``eval_start``; a from-scratch model trains on the
    target's own history before the evaluation (all of it, or only the first ``target_history_frac`` of the dates: a SHORT target history is the case transfer is for). ``lag`` is 0 here (the label starts at the decision date's close)."""
    d = world["dates"]
    return tr.run(world["X"], world["y"], d, world["source_assets"], world["target_assets"], source_end=d[int(source_end_frac * len(d))], eval_start=d[int(eval_start_frac * len(d))], target_history_end=None if target_history_frac is None else d[int(target_history_frac * len(d))],
                  lag=0, horizon=horizon, representation=representation, alpha=alpha, min_assets=4)


# ------------------------------------------------------------------------------------------------------------------ domain adaptation
def importance_weights(Xs: np.ndarray, Xt: np.ndarray, clip: float = 20.0, c: float = 1.0) -> dict:
    """Density-ratio weights ``w(x) = p_t(x) / p_s(x)`` for the source rows, estimated by a logistic discriminator of target (1) against source (0): ``w = (n_s / n_t) p / (1 - p)``, clipped at ``clip`` and
    normalised to mean 1. Returns the weights and the effective sample size ``(sum w)^2 / sum w^2`` (small = a few source rows carry the fit)."""
    Xs, Xt = np.asarray(Xs, float), np.asarray(Xt, float)
    X = np.vstack([Xs, Xt])
    z = np.r_[np.zeros(len(Xs)), np.ones(len(Xt))]
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = (X - mu) / sd
    clf = LogisticRegression(max_iter=500, C=c).fit(Z, z)
    p = np.clip(clf.predict_proba((Xs - mu) / sd)[:, 1], 1e-6, 1 - 1e-6)
    w = np.minimum(len(Xs) / len(Xt) * p / (1 - p), clip)
    w = w / w.mean()
    return {"weights": w, "ess": float(w.sum() ** 2 / (w ** 2).sum()), "ess_share": float(w.sum() ** 2 / (w ** 2).sum() / len(w))}


def coral(Xs: np.ndarray, Xt: np.ndarray, eps: float = 1.0) -> np.ndarray:
    """CORAL: whiten the source features with ``(Cs + eps I)^(-1/2)`` and re-colour with ``(Ct + eps I)^(1/2)``; with ``eps = 0`` the covariance of the result is exactly the target's. The source's mean is kept."""
    Xs, Xt = np.asarray(Xs, float), np.asarray(Xt, float)
    d = Xs.shape[1]
    Cs, Ct = np.cov(Xs, rowvar=False) + eps * np.eye(d), np.cov(Xt, rowvar=False) + eps * np.eye(d)
    A = linalg.fractional_matrix_power(Cs, -0.5).real @ linalg.fractional_matrix_power(Ct, 0.5).real
    return (Xs - Xs.mean(0)) @ A + Xs.mean(0)


def covariate_shift_world(n: int = 4000, delta: float = 1.5, target_sd: float = 0.5, noise: float = 0.3, seed: int = 0) -> dict:
    """Regression ``y = sin(1.5 x) + noise`` with ``x ~ N(0, 1)`` in the source and ``N(delta, target_sd^2)`` in the target. A LINEAR model fitted on the source is misspecified, and the best linear fit differs
    between the two domains: the setting where importance weighting pays. ``delta = 0`` and ``target_sd = 1`` is no shift (the negative control)."""
    rng = np.random.default_rng(seed)
    xs, xt = rng.standard_normal((n, 1)), delta + target_sd * rng.standard_normal((n, 1))
    f = lambda x: np.sin(1.5 * x[:, 0])                                                            # noqa: E731
    return {"Xs": xs, "ys": f(xs) + noise * rng.standard_normal(n), "Xt": xt, "yt": f(xt) + noise * rng.standard_normal(n)}


def adapt_compare(world: dict, alpha: float = 1e-3) -> dict:
    """Target mean squared error of a linear model fitted on the source rows: unweighted, importance-weighted and after CORAL; ``oracle`` is the best linear model fitted on target LABELS (not available in
    practice: the lower bound). The target labels are used only for this scoring."""
    from sklearn.linear_model import Ridge

    Xs, ys, Xt, yt = world["Xs"], world["ys"], world["Xt"], world["yt"]
    mse = lambda m, X: float(np.mean((m.predict(X) - yt) ** 2))                                   # noqa: E731
    base = Ridge(alpha=alpha).fit(Xs, ys)
    iw = importance_weights(Xs, Xt)
    wm = Ridge(alpha=alpha).fit(Xs, ys, sample_weight=iw["weights"])
    cor = Ridge(alpha=alpha).fit(coral(Xs, Xt, 1e-6), ys)
    oracle = Ridge(alpha=alpha).fit(Xt, yt)
    return {"mse_unadapted": mse(base, Xt), "mse_importance": mse(wm, Xt), "mse_coral": mse(cor, Xt), "mse_oracle": mse(oracle, Xt), "ess_share": iw["ess_share"], "weights": iw["weights"]}
