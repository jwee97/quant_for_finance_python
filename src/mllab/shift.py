"""Distribution shift, transfer and domain adaptation (MASTER_SPEC 14: distribution shift detection, cross-market transfer learning, temporal transfer learning, domain adaptation).

**Detection.** Per feature: PSI and the two-sample KS statistic (reused from :mod:`src.ml.drift`, KS with effective sample sizes), BH-adjusted across features. Jointly: a classifier two-sample test (C2ST;
Lopez-Paz and Oquab 2017): a classifier is trained to tell reference rows from recent rows and its cross-validated AUC is compared with 0.5 by a permutation test (labels permuted, the same cross-validation
repeated); and the kernel two-sample MMD (Gretton et al. 2012) with a Gaussian kernel at the median-heuristic bandwidth and a permutation p-value. :func:`mmd2_unbiased` equals, in expectation, the closed form
``2 sqrt(s^2/(s^2+2)) (1 - exp(-d^2 / (2 (s^2+2))))`` for two unit-variance normals whose means differ by ``d`` (kernel bandwidth ``s``): the tests check it. Rows from adjacent dates are dependent, so p-values
are approximate unless the permutation respects the dependence: with persistent features (the lab's simulated world has AR(1) features, phi = 0.9) the row-wise permutation is anti-conservative, so
:func:`detect_shift` permutes BLOCKS of consecutive dates (``block`` dates, by default ``ceil(2/(1-phi))`` from the features' autocorrelation) and holds whole blocks out in the cross-validation.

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
from src.utils.numeric import checked_counts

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


def persistence(X: pd.DataFrame) -> float:
    """The mean lag-1 autocorrelation of the per-asset feature series of a panel ``X`` (MultiIndex date x asset), clipped to [0, 0.995]: the persistence ``phi`` that decides the block length."""
    rs = []
    for c in X.columns:
        W = X[c].unstack("asset")
        for a in W.columns:
            v = W[a].to_numpy(dtype=float)
            u, w = v[:-1], v[1:]
            ok = np.isfinite(u) & np.isfinite(w)
            if ok.sum() >= 10 and np.std(u[ok]) > 0 and np.std(w[ok]) > 0:
                rs.append(float(np.corrcoef(u[ok], w[ok])[0, 1]))
    return float(np.clip(np.mean(rs), 0.0, 0.995)) if rs else 0.0


def block_plan(ref: pd.DataFrame, new: pd.DataFrame, block: int | None = None, min_blocks: int = 7) -> dict:
    """The block length of the joint tests and whether it can be trusted.

    ``phi`` is the persistence of the features in the two samples together; ``needed = ceil(2 / (1 - phi))`` dates is the length at which blocks are about twice the autocorrelation time ``(1 + phi)/(1 - phi)``
    (phi = 0.9: 20 dates; 0.97: 67; 0.99: 200). The length used is ``needed`` but at most ``n_dates / min_blocks`` (default 7 blocks over the two samples), because with fewer blocks the permutation has too few
    distinct arrangements to reach a small p-value (with 4 blocks the smallest possible p is 1/6). ``size_controlled`` is True when the length used is at least three quarters of ``needed`` (the lag-1 autocorrelation of a short sample is biased low, so a true phi of 0.99 is estimated near 0.97: half was measured to be too lax); otherwise the features persist
    for longer than the sample can resolve and the joint tests over-reject (measured in docs/alpha_ml_lab.md: the verifier saw 40% / 60% at phi 0.99): their p-values must not be read, and the per-feature KS
    at effective sample sizes is the test to use. ``block`` fixes the length (then ``size_controlled`` is judged the same way)."""
    pooled = pd.concat([ref, new]).sort_index()
    phi = persistence(pooled)
    needed = int(np.ceil(2.0 / (1.0 - phi)))
    n_dates = int(pooled.index.get_level_values(0).nunique())
    cap = max(1, n_dates // int(min_blocks))
    L = int(block) if block is not None else int(max(1, min(needed, cap)))
    if L < 1:
        raise ValueError("the block length must be at least 1")
    controlled = bool(L >= 0.75 * needed)
    n_ref, n_new = int(ref.index.get_level_values(0).nunique()), int(new.index.get_level_values(0).nunique())
    out = {"phi": phi, "block_needed": needed, "block": L, "n_blocks_reference": int(np.ceil(n_ref / L)), "n_blocks_recent": int(np.ceil(n_new / L)), "size_controlled": controlled, "n_dates": n_dates}
    if not controlled:
        out["warning"] = (f"the features persist (lag-1 autocorrelation {phi:.3f}, blocks of about {needed} dates are needed) for longer than this sample resolves ({n_dates} dates allow blocks of {L}): the joint tests (C2ST, MMD) are NOT size-controlled "
                          "and over-reject; do not read their p-values. Use the per-feature KS at effective sample sizes, or a longer history.")
    return out


def auto_block_length(X: pd.DataFrame, min_blocks: int = 7) -> int:
    """The block length for one panel by the rule of :func:`block_plan` (kept for callers that hold a single sample)."""
    phi = persistence(X)
    n_dates = int(X.index.get_level_values(0).nunique())
    return int(max(1, min(int(np.ceil(2.0 / (1.0 - phi))), n_dates // int(min_blocks))))


def panel_block_groups(ref: pd.DataFrame, new: pd.DataFrame, block: int | None = None) -> tuple[np.ndarray, np.ndarray, int]:
    """Block (cluster) ids for the rows of a reference panel and a recent panel (MultiIndex date x asset): consecutive ``block`` dates form one block, whatever the assets. Reference blocks are numbered from 0 and
    recent blocks continue after them. ``block=None`` chooses the length by :func:`block_plan`. Returns ``(groups_ref, groups_new, block)``."""
    L = block_plan(ref, new, block)["block"]

    def ids(P, offset):
        d = P.index.get_level_values(0)
        pos = pd.Series(np.arange(d.nunique()), index=np.sort(d.unique())).reindex(d).to_numpy() // L
        return pos + offset

    ga = ids(ref, 0)
    return ga, ids(new, int(ga.max()) + 1), L


def _arrangements(blab: np.ndarray) -> int:
    """How many distinct ways the block labels can be arranged (the permutation distribution cannot be finer than 1 / this)."""
    from math import comb

    return int(comb(len(blab), int((blab == 0).sum())))


def _block_folds(blab: np.ndarray, folds: int, rng) -> np.ndarray:
    """Fold of each block, spreading the blocks of each class evenly over the folds (so every training set holds both classes)."""
    f = np.zeros(len(blab), int)
    for cls in (0, 1):
        ix = np.flatnonzero(blab == cls)
        rng.shuffle(ix)
        f[ix] = np.arange(len(ix)) % folds
    return f


def _cv_auc_blocks(X: np.ndarray, g: np.ndarray, blab: np.ndarray, model: str, folds: int, seed: int) -> float:
    """Cross-validated AUC with whole blocks held out together (no neighbouring row of a test row is in its training set), the label of a row being its block's label."""
    rng = np.random.default_rng(seed)
    folds = max(2, min(int(folds), int((blab == 0).sum()), int((blab == 1).sum())))              # every fold must hold out at least one block of each class
    fb = _block_folds(blab, folds, rng)
    z = blab[g].astype(float)
    rowf = fb[g]
    pr = np.zeros(len(z))
    for k in range(folds):
        te, tr_ = rowf == k, rowf != k
        clf = LogisticRegression(max_iter=300, C=1.0) if model == "logistic" else HistGradientBoostingClassifier(max_depth=3, max_iter=40, learning_rate=0.1, random_state=seed)
        clf.fit(X[tr_], z[tr_])
        pr[te] = clf.predict_proba(X[te])[:, 1]
    return float(roc_auc_score(z, pr))


def _pool_blocks(A, B, groups, max_rows, rng):
    """Subsample rows (keeping each row's block id) and return the pooled sample, the dense block ids and the block labels (0 = A, 1 = B)."""
    ga, gb = (np.asarray(groups[0], int), np.asarray(groups[1], int))
    if len(ga) != len(A) or len(gb) != len(B):
        raise ValueError("groups must give one block id per row of A and of B")
    ia = rng.choice(len(A), max_rows, replace=False) if len(A) > max_rows else np.arange(len(A))
    ib = rng.choice(len(B), max_rows, replace=False) if len(B) > max_rows else np.arange(len(B))
    X = np.vstack([A[ia], B[ib]])
    g_raw = np.r_[ga[ia], gb[ib]]
    lab_row = np.r_[np.zeros(len(ia), int), np.ones(len(ib), int)]
    uniq, g = np.unique(g_raw, return_inverse=True)
    blab = np.zeros(len(uniq), int)
    blab[g] = lab_row
    if (blab == 0).sum() < 2 or (blab == 1).sum() < 2:
        raise ValueError("the block permutation needs at least 2 blocks in each sample: use shorter blocks or more dates")
    return X, g, blab


def c2st(A, B, model: str = "logistic", folds: int = 4, n_perm: int = 60, seed: int = 0, max_rows: int = 2000, groups: tuple | None = None) -> dict:
    """Classifier two-sample test: cross-validated AUC of telling rows of ``A`` from rows of ``B`` and its permutation p-value ``(1 + #{AUC_perm >= AUC}) / (1 + n_perm)``. AUC 0.5 means the two samples are
    indistinguishable by this classifier.

    ``groups=None``: rows are treated as independent (labels permuted row by row, random folds): valid only for iid rows. ``groups=(ids_A, ids_B)`` (block ids per row, see :func:`panel_block_groups`): the
    PERMUTATION IS OVER BLOCKS (labels of whole blocks of consecutive dates are shuffled, keeping each block's internal dependence) and the folds hold whole blocks out; a row-wise permutation of persistent
    features is anti-conservative (measured below in the docs: it rejected 53% (C2ST) and 80% (MMD) of stationary panels with phi = 0.9 at a nominal 5% in our study, about 95% and 85% in the verifier's)."""
    rng = np.random.default_rng(seed)
    A, B = np.asarray(A, float), np.asarray(B, float)
    if groups is not None:
        X, g, blab = _pool_blocks(A, B, groups, max_rows, rng)
        auc = _cv_auc_blocks(X, g, blab, model, folds, seed)
        perm = [_cv_auc_blocks(X, g, rng.permutation(blab), model, folds, seed + 1 + k) for k in range(int(n_perm))]
        return {"auc": auc, "p_value": float((1 + sum(a >= auc for a in perm)) / (1 + len(perm))), "perm_mean_auc": float(np.mean(perm)), "n_a": int((blab[g] == 0).sum()), "n_b": int((blab[g] == 1).sum()), "model": model,
                "permutation": "blocks", "n_blocks": int(len(blab)), "distinct_arrangements": _arrangements(blab)}
    if len(A) > max_rows:
        A = A[rng.choice(len(A), max_rows, replace=False)]
    if len(B) > max_rows:
        B = B[rng.choice(len(B), max_rows, replace=False)]
    X = np.vstack([A, B])
    z = np.r_[np.zeros(len(A)), np.ones(len(B))]
    auc = _cv_auc(X, z, model, folds, seed)
    perm = [_cv_auc(X, rng.permutation(z), model, folds, seed) for _ in range(int(n_perm))]
    return {"auc": auc, "p_value": float((1 + sum(a >= auc for a in perm)) / (1 + len(perm))), "perm_mean_auc": float(np.mean(perm)), "n_a": int(len(A)), "n_b": int(len(B)), "model": model, "permutation": "rows"}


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


def mmd_test(A, B, n_perm: int = 100, seed: int = 0, max_rows: int = 800, groups: tuple | None = None) -> dict:
    """MMD^2 with a permutation p-value (bandwidth: median heuristic of the pooled sample, held fixed). ``groups=None``: the pooled rows are shuffled between the groups (iid rows only). ``groups=(ids_A, ids_B)``:
    the labels of whole BLOCKS are shuffled (:func:`panel_block_groups`), which keeps the within-block dependence of persistent features in the null distribution; with persistent features the row-wise
    permutation rejects far more often than its nominal level."""
    rng = np.random.default_rng(seed)
    A, B = np.asarray(A, float), np.asarray(B, float)
    if groups is not None:
        Z, g, blab = _pool_blocks(A, B, groups, max_rows, rng)
        d = np.sqrt(_sqdist(Z, Z))
        s = float(np.median(d[np.triu_indices(len(Z), 1)]))
        K = np.exp(-_sqdist(Z, Z) / (2.0 * s ** 2))

        def stat_of(lab_block):
            a = (lab_block[g] == 0).astype(float)
            b = 1.0 - a
            n, m = a.sum(), b.sum()
            kaa, kbb, kab = a @ K @ a - n, b @ K @ b - m, a @ K @ b
            return float(kaa / (n * (n - 1)) + kbb / (m * (m - 1)) - 2 * kab / (n * m))

        stat = stat_of(blab)
        null = [stat_of(rng.permutation(blab)) for _ in range(int(n_perm))]
        return {"mmd2": stat, "p_value": float((1 + sum(v >= stat for v in null)) / (1 + len(null))), "bandwidth": s, "permutation": "blocks", "n_blocks": int(len(blab)), "distinct_arrangements": _arrangements(blab)}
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
    return {"mmd2": stat, "p_value": float((1 + sum(v >= stat for v in null)) / (1 + len(null))), "bandwidth": s, "permutation": "rows"}


@checked_counts(positive=('block',), whole=('block',))
def detect_shift(panel: cm.Panel, split_frac: float = 0.6, n_perm: int = 60, seed: int = 0, block: int | None = None) -> dict:
    """Reference = dates before ``split_frac`` of the sample, recent = after. Per-feature PSI / KS (BH across features; KS at effective sample sizes), C2ST and MMD on the joint features. Information used: features
    only (no labels). The joint tests PERMUTE BLOCKS of consecutive dates (``block`` dates, default from the features' persistence, see :func:`block_plan`; the result carries the plan and ``size_controlled``) and hold whole blocks out in the
    cross-validation, because persistent features make a row-wise permutation anti-conservative."""
    d = panel.dates
    cut = d[int(split_frac * len(d))]
    di = panel.X.index.get_level_values(0)
    ref, new = panel.X[di < cut], panel.X[di >= cut]
    tab = feature_shift_table(ref, new)
    plan = block_plan(ref, new, block)
    ga, gb, L = panel_block_groups(ref, new, plan["block"])
    rng = np.random.default_rng(seed)
    ia = np.sort(rng.choice(len(ref), min(len(ref), 2000), replace=False))
    ib = np.sort(rng.choice(len(new), min(len(new), 2000), replace=False))
    a, b, ga, gb = ref.to_numpy()[ia], new.to_numpy()[ib], ga[ia], gb[ib]
    ja, jb = np.sort(rng.choice(len(a), min(len(a), 600), replace=False)), np.sort(rng.choice(len(b), min(len(b), 600), replace=False))
    return {"cut": str(cut.date()), "features": tab, "block": int(L), "block_plan": plan, "size_controlled": plan["size_controlled"], "c2st": c2st(a, b, "logistic", 4, n_perm, seed, 2000, (ga, gb)), "c2st_gbm": c2st(a, b, "gbm", 4, max(n_perm // 3, 15), seed, 1500, (ga, gb)),
            "mmd": mmd_test(a[ja], b[jb], n_perm, seed, 800, (ga[ja], gb[jb])), "n_ref": int(len(ref)), "n_new": int(len(new))}


# ------------------------------------------------------------------------------------------------------------------ temporal transfer
@checked_counts(non_negative=('window',), whole=('window',))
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
