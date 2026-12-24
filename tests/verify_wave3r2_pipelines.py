"""Planted leak and clean pipelines written by the round-2 independent Wave 3 verifier (new designs, not copied from src or from the round-1 reference)."""
from __future__ import annotations
import math
import numpy as np


def wilson(k, n, z=1.959964):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _marker(X, n):                       # a legitimate training-only output so the sensitivity control is satisfied
    return {"mu": X[:n].mean(axis=0)}


def _corr_rank(X, y, rows, k=2):
    Z = (X[rows] - X[rows].mean(0)) / (X[rows].std(0) + 1e-12)
    c = np.abs((Z * (y[rows] - y[rows].mean())[:, None]).mean(0))
    return sorted(np.argsort(-c)[:k].tolist())


def _ridge_err(X, y, tr, te, lam):
    A = X[tr]
    b = np.linalg.solve(A.T @ A + lam * np.eye(X.shape[1]), A.T @ y[tr])
    return float(np.mean((y[te] - X[te] @ b) ** 2))


GRID = (0.01, 0.1, 1.0, 10.0, 100.0)


# --------------------------------------------------------------------------- leaks
def leak_scale(X, y, n):
    return {"settings": {"mu": X.mean(0), "sd": X.std(0)}}


def leak_pca_continuous(X, y, n):
    Z = X - X.mean(0)
    w, V = np.linalg.eigh(Z.T @ Z / len(Z))
    v = V[:, -1]
    v = v * np.sign(v[np.argmax(np.abs(v))])
    return {"settings": {"pc1": v}}


def leak_pca_discrete(X, y, n):          # only the discrete index of the dominant loading leaves the pipeline
    Z = X - X.mean(0)
    w, V = np.linalg.eigh(Z.T @ Z / len(Z))
    return {"selected": [int(np.argmax(np.abs(V[:, -1])))], "settings": _marker(X, n)}


def leak_select_corr(X, y, n):
    return {"selected": _corr_rank(X, y, slice(0, len(X))), "settings": _marker(X, n)}


def leak_target_encoding(X, y, n):       # column 7 is binned into 4 categories; the encoding uses the whole sample
    cat = np.digitize(X[:, -1], [-0.67, 0.0, 0.67])
    enc = [float(y[cat == c].mean()) if (cat == c).any() else 0.0 for c in range(4)]
    return {"settings": {"enc": enc}}


def leak_target_encoding_rank_only(X, y, n):
    cat = np.digitize(X[:, -1], [-0.67, 0.0, 0.67])
    enc = [float(y[cat == c].mean()) if (cat == c).any() else 0.0 for c in range(4)]
    return {"selected": np.argsort(enc).tolist(), "settings": _marker(X, n)}


def leak_tune_on_test(X, y, n):
    tr, te = np.arange(n), np.arange(n, len(X))
    return {"settings": {"lam": min(GRID, key=lambda l: _ridge_err(X, y, tr, te, l)), **_marker(X, n)}}


def leak_early_stop_on_test(X, y, n):    # gradient descent on the training rows, stop where the TEST error is smallest
    tr, te = np.arange(n), np.arange(n, len(X))
    b = np.zeros(X.shape[1])
    step = 0.5 / np.linalg.norm(X[tr], 2) ** 2 * 1.0
    best, bi = np.inf, 0
    for it in range(1, 61):
        b = b + step * X[tr].T @ (y[tr] - X[tr] @ b)
        e = float(np.mean((y[te] - X[te] @ b) ** 2))
        if e < best:
            best, bi = e, it
    return {"settings": {"stop_iter": bi, **_marker(X, n)}}


def leak_future_label_only(X, y, n):     # the leak sits in how y was built (future returns): the pipeline itself is train-only
    return {"selected": _corr_rank(X, y, slice(0, n)), "settings": _marker(X, n)}


def leak_coarse_sign_fraction(X, y, n):  # evasion: a coarse, scale- and order-free statistic of the later labels picks a discrete setting
    frac = float((y[n:] > 0).mean())
    return {"selected": _corr_rank(X, y, slice(0, n)), "settings": {"lam": 1.0 if frac > 0.3 else 10.0, **_marker(X, n)}}


def leak_rank_of_rows_whole_sample(X, y, n):   # evasion: ranks of a feature across the whole sample, only the order statistic's index parity leaves
    r = np.argsort(np.argsort(X[:, 0]))
    return {"selected": _corr_rank(X, y, slice(0, n)), "settings": {"parity": int(r[:n].sum() % 2) * 0 + int(len(X) % 2), **_marker(X, n)}}


def leak_order_insensitive_label_aggregate(X, y, n):   # evasion: scale-free, sign-free, order-free label aggregate, thresholded
    later = y[n:]
    kurt = float(np.mean((later - later.mean()) ** 4) / (later.var() ** 2 + 1e-300))
    return {"selected": _corr_rank(X, y, slice(0, n)), "settings": {"heavy": bool(kurt > 1.5), **_marker(X, n)}}


def leak_strong_signal_selection(X, y, n):   # whole-sample selection on a signal so strong that dropping the later rows does not change the ranking
    return leak_select_corr(X, y, n)


# --------------------------------------------------------------------------- clean
def clean_seeded_random_subset(X, y, n):
    rng = np.random.default_rng(123)
    cand = sorted(rng.choice(X.shape[1], 5, replace=False).tolist())
    Z = X[:n][:, cand]
    c = np.abs(((Z - Z.mean(0)) * (y[:n] - y[:n].mean())[:, None]).mean(0))
    return {"selected": [cand[int(np.argmax(c))]], "settings": _marker(X, n)}


def clean_train_only_fit(X, y, n):
    mu, sd = X[:n].mean(0), X[:n].std(0)
    return {"selected": _corr_rank(X, y, slice(0, n)), "settings": {"mu": mu, "sd": sd}}


def clean_ridge_cv_in_train(X, y, n):
    k = 4
    folds = np.array_split(np.arange(n), k + 1)          # expanding window inside the training rows
    def score(l):
        e = []
        for i in range(1, k + 1):
            tr = np.concatenate(folds[:i]); e.append(_ridge_err(X, y, tr, folds[i], l))
        return float(np.mean(e))
    return {"settings": {"lam": min(GRID, key=score), **_marker(X, n)}}


def clean_train_pca(X, y, n):
    Z = X[:n] - X[:n].mean(0)
    w, V = np.linalg.eigh(Z.T @ Z / n)
    v = V[:, -1] * 1.0
    v = v * np.sign(v[np.argmax(np.abs(v))])
    return {"settings": {"pc1": v}}


def clean_train_target_encoding(X, y, n):
    cat = np.digitize(X[:n, -1], [-0.67, 0.0, 0.67])
    enc = [float(y[:n][cat == c].mean()) if (cat == c).any() else 0.0 for c in range(4)]
    return {"settings": {"enc": enc}}


def clean_early_stop_in_train(X, y, n):
    cut = int(0.7 * n)
    tr, va = np.arange(cut), np.arange(cut, n)
    b = np.zeros(X.shape[1]); step = 0.5 / np.linalg.norm(X[tr], 2) ** 2
    best, bi = np.inf, 0
    for it in range(1, 61):
        b = b + step * X[tr].T @ (y[tr] - X[tr] @ b)
        e = float(np.mean((y[va] - X[va] @ b) ** 2))
        if e < best:
            best, bi = e, it
    return {"settings": {"stop_iter": bi, **_marker(X, n)}}


LEAKS = {"L1_whole_scaling": leak_scale, "L2a_whole_pca_continuous": leak_pca_continuous, "L2b_whole_pca_discrete": leak_pca_discrete, "L3_whole_corr_selection": leak_select_corr,
         "L4a_whole_target_encoding": leak_target_encoding, "L4b_whole_target_encoding_rank": leak_target_encoding_rank_only, "L5_tune_on_test": leak_tune_on_test, "L6_early_stop_on_test": leak_early_stop_on_test}
EVASIONS = {"L7_future_label_only(out of scope)": leak_future_label_only, "L8a_coarse_sign_fraction": leak_coarse_sign_fraction, "L8b_order_insens_kurtosis": leak_order_insensitive_label_aggregate,
            "L8c_strong_signal_selection": leak_strong_signal_selection}
CLEAN = {"C1_seeded_random_subset": clean_seeded_random_subset, "C2_train_only_fit": clean_train_only_fit, "C3_ridge_cv_in_train": clean_ridge_cv_in_train, "C4_train_pca": clean_train_pca,
         "C5_train_target_encoding": clean_train_target_encoding, "C6_early_stop_in_train": clean_early_stop_in_train}


def make_data(rng, n, p=8, beta=0.4, future_label=False):
    X = rng.standard_normal((n, p))
    if future_label:       # label = next-period return built from future prices: y_t = r_{t+1}; X_t contain r_t, so y_t = X_{t+1,0} (leaks the next row into the label)
        y = np.roll(X[:, 0], -1) * 0.5 + 0.5 * rng.standard_normal(n)
    else:
        y = beta * X[:, 0] + rng.standard_normal(n)
    return X, y
