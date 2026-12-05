"""A simplified honest causal forest for heterogeneous treatment effects (MASTER_SPEC 17.9), with bootstrap-of-little-bags standard errors and conservatively widened intervals.

Model and assumptions: Y_i = mu(X_i) + W_i tau(X_i) + e_i with a binary treatment W. The conditional average treatment effect tau(x) = E[Y(1) - Y(0) | X = x] is identified under **unconfoundedness** (W independent of the
potential outcomes given X) and **overlap** (0 < e(x) < 1). With a randomised treatment this holds by design; in observational data it is an assumption the forest cannot test, and an estimate of tau(x) is then an
association adjusted for X, not a causal effect (the page says so). The propensity e(x) is a constant by default (the treated share); pass known propensities to weight the leaf estimates (inverse-propensity weights).

Algorithm (following the *design* of Athey and Imbens 2016 and Wager and Athey 2018, simplified; this is NOT the grf implementation and carries none of its asymptotic guarantees):
* the B = G x L trees come in G groups of L ("little bags"): the trees of a group share one random *half-sample* of the data (size n/2, drawn without replacement) and differ only in their random splits;
* each tree splits its half-sample at random into a *structure* half and an *estimation* half (**honesty**: the data that choose the splits never estimate the leaf effects, which removes the optimistic bias of
  adaptive partitioning);
* the tree is grown on the structure half by recursive splitting on a random subset of features (``mtry``) over a grid of candidate thresholds, choosing the split that maximises n_L tau_L^2 + n_R tau_R^2 (the effect-
  heterogeneity criterion of causal trees) subject to at least ``min_leaf`` treated and ``min_leaf`` control units on each side in the structure half;
* leaf effects are re-estimated on the estimation half (inverse-propensity-weighted difference of means); a leaf with no treated or no control unit there gives no estimate and the tree is skipped for points falling in it;
* tau_hat(x) is the average of all tree predictions. Variance by the **bootstrap of little bags** (Sexton and Laake 2009, as used for causal forests): the variance of the group means psi_g around their average
  estimates the variance of the half-sample forest plus the within-group Monte-Carlo noise, so V = Var_g(psi_g) - mean_g(Var_trees_in_g)/L, and since half-sampling is delete-n/2 the variance of the full-sample
  forest is V times s/(n-s) = 1. ``se`` is the square root of V.
  **Coverage, measured** (scripts/causal_forest_coverage.py, 60 replications, n = 1500, 160 trees, 7 interior points, committed output reports/causal_forest_coverage.json): the plain interval tau_hat +- 1.96 se
  covers a nominal 95 % in only 83.6 % of cases for the smooth effect 1 + x1 (Wilson 0.80-0.87), 87.9 % for a constant effect and 73 % at the interior points of a step effect (38 % at the three grid points nearest the jump):
  the standard error is about right (it matches the sampling sd of tau_hat) but the forest estimate is biased towards a smoother function (shrinkage of the slope: about 0.1 at the ends of the grid, i.e. 0.8 standard errors), and the plain
  interval ignores that bias. ``CausalForest(..., widen=w)`` offers a **conservative** interval tau_hat +- 1.96 * w * se; w = 1.5 (the factor the demo and the page use) measured 93.6 % (smooth), 94.8 % (constant) and 90.0 % (step away from the jump) and still
  only 59 % at the jump itself. The factor is an empirical calibration on these three designs, not a theorem: it does not give valid coverage in general, never at discontinuities and is not guaranteed for other designs or sample sizes.
  The library default is ``widen = 1`` (the plain interval, so that existing results are unchanged). (An infinitesimal-jackknife variance was tried first and rejected: with a few hundred trees its Monte-Carlo noise exceeds the signal.)
"""

from __future__ import annotations

import numpy as np


def _leaf_effect(y, w, e) -> float:
    """Inverse-propensity-weighted difference of means in a leaf; NaN if one arm is empty."""
    t, c = w == 1, w == 0
    if t.sum() < 1 or c.sum() < 1:
        return float("nan")
    wt, wc = 1.0 / e[t], 1.0 / (1.0 - e[c])
    return float((wt * y[t]).sum() / wt.sum() - (wc * y[c]).sum() / wc.sum())


class CausalForest:
    def __init__(self, n_trees: int = 200, group_size: int = 4, min_leaf: int = 8, mtry: int | None = None, n_thresholds: int = 8, max_depth: int = 8, seed: int = 0, widen: float = 1.0):
        if n_trees < 40 or group_size < 2 or n_trees < 10 * group_size or min_leaf < 2 or n_thresholds < 2:
            raise ValueError("n_trees >= 40 and at least 10 groups of group_size >= 2 trees; min_leaf >= 2; n_thresholds >= 2")
        if not (1.0 <= widen <= 5.0):
            raise ValueError("widen must lie in [1, 5] (1 = the plain interval of the bootstrap-of-little-bags standard error, the default; 1.5 = the conservative interval measured in scripts/causal_forest_coverage.py)")
        self.widen = float(widen)
        self.L = group_size
        self.G = n_trees // group_size
        self.B = self.G * group_size
        self.min_leaf, self.mtry, self.K, self.max_depth, self.seed = min_leaf, mtry, n_thresholds, max_depth, seed

    # ------------------------------------------------------------------------------------------------------------------------------------ growing
    def _grow(self, X, y, w, idx, depth, rng):
        """Returns a nested structure: ('leaf',) or ('split', feature, threshold, left, right); built on the structure half only."""
        if depth >= self.max_depth or len(idx) < 4 * self.min_leaf:
            return ("leaf",)
        p = X.shape[1]
        feats = rng.choice(p, size=self.mtry or max(1, int(np.ceil(p / 2))), replace=False)
        best, best_score = None, -np.inf
        yi, wi = y[idx], w[idx]
        for j in feats:
            xs = X[idx, j]
            for thr in np.unique(np.quantile(xs, np.linspace(0.1, 0.9, self.K))):
                L = xs <= thr
                R = ~L
                nlt, nlc, nrt, nrc = int((wi[L] == 1).sum()), int((wi[L] == 0).sum()), int((wi[R] == 1).sum()), int((wi[R] == 0).sum())
                if min(nlt, nlc, nrt, nrc) < self.min_leaf:
                    continue
                tl = yi[L][wi[L] == 1].mean() - yi[L][wi[L] == 0].mean()
                tr = yi[R][wi[R] == 1].mean() - yi[R][wi[R] == 0].mean()
                score = L.sum() * tl ** 2 + R.sum() * tr ** 2
                if score > best_score:
                    best, best_score = (int(j), float(thr)), score
        if best is None:
            return ("leaf",)
        j, thr = best
        L = X[idx, j] <= thr
        self.split_counts_[j] += 1
        return ("split", j, thr, self._grow(X, y, w, idx[L], depth + 1, rng), self._grow(X, y, w, idx[~L], depth + 1, rng))

    @staticmethod
    def _leaf_ids(tree, X, idx=None):
        """Leaf identifier (a path string) of every row of X."""
        ids = np.empty(len(X), dtype=object)

        def walk(node, rows, path):
            if node[0] == "leaf":
                ids[rows] = path
                return
            _, j, thr, left, right = node
            m = X[rows, j] <= thr
            walk(left, rows[m], path + "L")
            walk(right, rows[~m], path + "R")
        walk(tree, np.arange(len(X)), "")
        return ids

    def fit(self, X, y, w, propensity=None):
        X, y, w = np.asarray(X, float), np.asarray(y, float), np.asarray(w).astype(int)
        n = len(y)
        if X.ndim != 2 or len(X) != n or len(w) != n or n < 200 or not (np.all(np.isfinite(X)) and np.all(np.isfinite(y))) or not set(np.unique(w)) <= {0, 1} or len(set(w)) < 2:
            raise ValueError("X is (n, p), y and w have length n >= 200, all finite, w in {0, 1} with both arms present")
        e = np.full(n, w.mean()) if propensity is None else np.asarray(propensity, float)
        if len(e) != n or np.any(e <= 0) or np.any(e >= 1):
            raise ValueError("propensities must lie strictly between 0 and 1 (overlap)")
        rng = np.random.default_rng(self.seed)
        s = n // 2
        self.n_, self.s_, self.X_, self.p_ = n, s, X, X.shape[1]
        self.split_counts_ = np.zeros(self.p_)
        self.trees_, self.leaf_tau_, self.inbag_ = [], [], np.zeros((n, self.B), dtype=bool)
        self.struct_idx_, self.est_idx_ = [], []
        b = 0
        for g in range(self.G):
            sub = rng.choice(n, s, replace=False)                                                    # the half-sample shared by the L trees of the group
            for _ in range(self.L):
                self.inbag_[sub, b] = True
                half = rng.permutation(sub)
                struct, est = half[: s // 2], half[s // 2:]
                tree = self._grow(X, y, w, struct, 0, rng)
                ids = self._leaf_ids(tree, X[est])
                taus = {leaf: _leaf_effect(y[est][ids == leaf], w[est][ids == leaf], e[est][ids == leaf]) for leaf in np.unique(ids)}
                self.trees_.append(tree)
                self.struct_idx_.append(struct)
                self.est_idx_.append(est)
                self.leaf_tau_.append(taus)
                b += 1
        return self

    # ------------------------------------------------------------------------------------------------------------------------------------ prediction
    def tree_predictions(self, Xnew) -> np.ndarray:
        """(B, m) matrix of tree-level effect estimates (NaN where the leaf had no estimate)."""
        Xnew = np.asarray(Xnew, float)
        out = np.full((self.B, len(Xnew)), np.nan)
        for b, (tree, taus) in enumerate(zip(self.trees_, self.leaf_tau_)):
            ids = self._leaf_ids(tree, Xnew)
            out[b] = [taus.get(i, np.nan) for i in ids]
        return out

    def predict(self, Xnew, return_variance: bool = True) -> dict:
        T = self.tree_predictions(Xnew)
        valid = ~np.isnan(T)
        if np.any(valid.sum(0) < 10):
            raise ValueError("some points fall in leaves without both arms in too many trees: increase the sample or reduce min_leaf")
        tau = np.nanmean(T, axis=0)
        out = {"tau": tau}
        if return_variance:
            Tg = T.reshape(self.G, self.L, -1)
            with np.errstate(all="ignore"):
                psi = np.nanmean(Tg, axis=1)                                                         # (G, m) group means
                nvalid = np.sum(~np.isnan(Tg), axis=1)
                within = np.nanvar(Tg, axis=1, ddof=1)                                               # (G, m) variance of the trees inside each group
                ok = nvalid >= 2
                within_mean = np.where(ok, within, np.nan)
                w_term = np.nanmean(within_mean, axis=0) / np.maximum(np.nanmean(nvalid, axis=0), 2)
                between = np.nanvar(psi, axis=0, ddof=1)
            var = between - np.nan_to_num(w_term)
            floor = 0.05 * between
            var = np.where(np.isfinite(var), np.maximum(var, floor), np.nan)
            out.update({"variance": var, "se": np.sqrt(var), "lower": tau - 1.96 * self.widen * np.sqrt(var), "upper": tau + 1.96 * self.widen * np.sqrt(var), "widen": self.widen, "between_group_variance": between, "within_group_term": np.nan_to_num(w_term)})
        return out

    def importance(self) -> np.ndarray:
        """Share of the splits (over all trees) made on each feature: a descriptive heterogeneity-importance measure, not an inferential one."""
        tot = self.split_counts_.sum()
        return self.split_counts_ / tot if tot else self.split_counts_
