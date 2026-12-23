"""Selection-leakage tests (PHASE II P28.8.04, priority P0): model selection, tuning and feature selection may use only the training window.

The test is a property of the PIPELINE, not of its results (as in ``validation.leakage``, which does the same for strategy weights on market data). ``pipeline(X, y, n_train)`` receives the FULL arrays and the
number of training rows and must return a dict ``{"selected": [...], "settings": {...}}`` (selected feature indices, tuned hyper-parameters, fitted scaling constants: anything it decided). If it uses only rows
``< n_train`` its output cannot depend on rows ``>= n_train``. The test:

  1. runs the pipeline twice on the original data: a different second output means it is not deterministic -> INCONCLUSIVE (fix the seed inside the pipeline);
  2. replaces X and y after ``n_train`` by scrambled values (``n_scrambles`` different seeds; permutation across rows plus a multiplicative shock so the values really move) and requires the output to be IDENTICAL;
  3. the control that the test is not vacuous: scrambling the TRAINING rows must change the output, otherwise the pipeline ignores its data -> INCONCLUSIVE.

``passed`` is True only when 1 and 3 hold and every scramble in 2 left the output unchanged. A leaking pipeline (global standardisation, selection on the whole sample, tuning on the evaluation window) fails 2.
:func:`leaky_screen` and :func:`clean_screen` are planted positive and negative controls used by the tests and the UI demonstration; they are teaching examples, not recommended selectors.
Scope: this detects dependence on the rows after ``n_train`` only. It does not detect a label that was built from future prices, nor leakage between training rows themselves (see purging / embargo in ``ml``).
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ..utils.numeric import checked_counts
from .dm_tests import InferenceError

MAX_ROWS = 1_000_000


def _same(a: Any, b: Any, tol: float) -> bool:
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(_same(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple, np.ndarray)):
        a_, b_ = np.asarray(a), np.asarray(b)
        if a_.shape != b_.shape:
            return False
        if a_.dtype.kind in "fc" or b_.dtype.kind in "fc":
            return bool(np.allclose(a_.astype(float), b_.astype(float), rtol=tol, atol=tol, equal_nan=True))
        return bool((a_ == b_).all())
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return bool(np.isclose(float(a), float(b), rtol=tol, atol=tol, equal_nan=True))
    return a == b


def scramble_rows(X: np.ndarray, y: np.ndarray, n_keep: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Copies of ``X`` and ``y`` whose rows from ``n_keep`` on are permuted and multiplied by a random factor in [0.5, 2] (so even a constant-sign column changes); rows before ``n_keep`` are untouched."""
    rng = np.random.default_rng(seed)
    X2, y2 = X.copy(), y.copy()
    idx = n_keep + rng.permutation(len(X) - n_keep)
    X2[n_keep:] = X[idx] * rng.uniform(0.5, 2.0, size=(len(X) - n_keep, 1))
    y2[n_keep:] = y[idx] * rng.uniform(0.5, 2.0, size=len(X) - n_keep)
    return X2, y2


@checked_counts(positive=("n_train", "n_scrambles"), whole=("n_train", "n_scrambles", "seed"), non_negative=("seed",), error=InferenceError)
def selection_leakage_test(pipeline: Callable, X: Any, y: Any, n_train: int, n_scrambles: int = 3, seed: int = 0, tol: float = 1e-12) -> dict:
    """Run the future-scramble test of the module docstring; returns ``passed`` (True / False) and ``status`` ('passed', 'leak_detected' or 'inconclusive') with the reason."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise InferenceError("X must be n x p and y of length n")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise InferenceError("X and y must be finite")
    n = len(X)
    if n > MAX_ROWS or n_scrambles > 50:
        raise InferenceError("input exceeds the caps")
    if not 5 <= n_train <= n - 5:
        raise InferenceError("n_train must leave at least 5 training and 5 later rows")
    base = pipeline(X, y, n_train)
    again = pipeline(X, y, n_train)
    if not _same(base, again, tol):
        return {"passed": False, "status": "inconclusive", "reason": "the pipeline is not deterministic on identical input (seed its randomness inside the pipeline)", "n_scrambles": 0, "leaks": 0, "base": _plain(base)}
    leaks = 0
    for s in range(n_scrambles):
        X2, y2 = scramble_rows(X, y, n_train, seed + s)
        if not _same(base, pipeline(X2, y2, n_train), tol):
            leaks += 1
    sensitive = False
    for s in range(n_scrambles):
        Xt, yt = scramble_rows(X[:n_train], y[:n_train], 0, seed + 10_000 + s)
        if not _same(base, pipeline(np.vstack([Xt, X[n_train:]]), np.concatenate([yt, y[n_train:]]), n_train), tol):
            sensitive = True
            break
    if not sensitive:
        return {"passed": False, "status": "inconclusive", "reason": "scrambling the TRAINING rows did not change the output: the pipeline ignores its data, so the test cannot tell", "n_scrambles": n_scrambles, "leaks": leaks, "base": _plain(base)}
    if leaks:
        return {"passed": False, "status": "leak_detected", "reason": f"the output changed in {leaks} of {n_scrambles} scrambles of the rows after n_train: selection or tuning used the evaluation window", "n_scrambles": n_scrambles, "leaks": leaks, "base": _plain(base)}
    return {"passed": True, "status": "passed", "reason": "the output was identical under every scramble of the rows after n_train, and changed when the training rows were scrambled", "n_scrambles": n_scrambles, "leaks": 0, "base": _plain(base)}


def _plain(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_plain(v) for v in np.asarray(x).tolist()] if isinstance(x, np.ndarray) else [_plain(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


# ------------------------------------------------------------------------------------------------------------------ planted controls
def clean_screen(X: np.ndarray, y: np.ndarray, n_train: int, k: int = 2) -> dict:
    """NEGATIVE control: standardise with the training rows' mean and sd, keep the ``k`` features most correlated with ``y`` on the training rows."""
    mu, sd = X[:n_train].mean(axis=0), X[:n_train].std(axis=0) + 1e-12
    Z = (X[:n_train] - mu) / sd
    c = np.abs((Z * (y[:n_train] - y[:n_train].mean())[:, None]).mean(axis=0))
    return {"selected": sorted(np.argsort(-c)[:k].tolist()), "settings": {"mu": mu, "sd": sd}}


def leaky_screen(X: np.ndarray, y: np.ndarray, n_train: int, k: int = 2) -> dict:
    """POSITIVE control (a planted leak): standardises and ranks with the WHOLE sample, as a global scaler or a whole-sample selector would."""
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
    Z = (X - mu) / sd
    c = np.abs((Z * (y - y.mean())[:, None]).mean(axis=0))
    return {"selected": sorted(np.argsort(-c)[:k].tolist()), "settings": {"mu": mu, "sd": sd}}


def leaky_tuning(X: np.ndarray, y: np.ndarray, n_train: int) -> dict:
    """POSITIVE control: picks a ridge penalty by the error on the rows AFTER ``n_train`` (tuning on the evaluation window)."""
    best, best_err = None, np.inf
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
        A = X[:n_train]
        b = np.linalg.solve(A.T @ A + lam * np.eye(X.shape[1]), A.T @ y[:n_train])
        err = float(np.mean((y[n_train:] - X[n_train:] @ b) ** 2))
        if err < best_err:
            best, best_err = lam, err
    return {"selected": [], "settings": {"lambda": best, "score": best_err}}


def clean_tuning(X: np.ndarray, y: np.ndarray, n_train: int) -> dict:
    """NEGATIVE control: the same grid, chosen by an in-training split (first 70 percent fit, last 30 percent validate, all before ``n_train``)."""
    cut = int(0.7 * n_train)
    best, best_err = None, np.inf
    for lam in (0.01, 0.1, 1.0, 10.0, 100.0):
        A = X[:cut]
        b = np.linalg.solve(A.T @ A + lam * np.eye(X.shape[1]), A.T @ y[:cut])
        err = float(np.mean((y[cut:n_train] - X[cut:n_train] @ b) ** 2))
        if err < best_err:
            best, best_err = lam, err
    return {"selected": [], "settings": {"lambda": best, "score": best_err}}


CONTROLS = {"clean_screen": clean_screen, "leaky_screen": leaky_screen, "clean_tuning": clean_tuning, "leaky_tuning": leaky_tuning}
