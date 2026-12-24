"""Selection-leakage tests (PHASE II P28.8.04, priority P0): model selection, tuning and feature selection may use only the training window.

Two complementary checks. Neither proves the absence of leakage; each says exactly what it can and cannot see.

1. :func:`selection_leakage_test`, the future-scramble INVARIANCE test (behavioural, any callable). ``pipeline(X, y, n_train)`` receives the FULL arrays and the number of training rows and returns a dict
   ``{"selected": [...], "settings": {...}}`` (selected features, tuned hyper-parameters, fitted scaling constants: everything it decided). If it uses only rows ``< n_train`` the output cannot depend on rows
   ``>= n_train``. Null hypothesis H0: the output is a function of the training rows only. For a DETERMINISTIC pipeline the output under H0 is identical for every transformation of the later rows, so any
   difference rejects H0 with zero type-I error (exact test, size 0; the p-value is 0.0 when a change was seen and 1.0 otherwise, and 1.0 is NOT evidence of absence). All the evidential weight is therefore in the
   POWER of the battery of transformations. Each round applies ALL of eight transformations to the rows after ``n_train``: joint row permutation with random positive scaling, label-only permutation (breaks
   the feature-label pairing), random label sign flips (defeats statistics invariant to row permutation and positive scaling, such as sign agreement), label amplification x10 (favours less regularisation),
   feature amplification x10 (favours more regularisation), independent column permutation, fresh Gaussian labels, and a location shift of the features (defeats centring/scaling constants). Steps:

   a. DETERMINISM (``DETERMINISM_CALLS`` = 12 calls on copies of identical input): any difference -> INCONCLUSIVE (an unseeded pipeline with K possible outputs slips through with probability K^-11);
      a pipeline that mutates its inputs is also INCONCLUSIVE;
   b. SENSITIVITY control: scrambling the TRAINING rows must change the output, otherwise the pipeline ignores its data -> INCONCLUSIVE;
   c. the battery, ``n_scrambles`` rounds of 8 transformations each; any output change -> ``leak_detected`` (reported per transformation in ``changed_by``);
   d. ``passed`` ONLY if a. and b. hold, nothing changed, and at least ``MIN_ROUNDS`` = 3 rounds ran (fewer rounds give ``inconclusive``: power is not established, never "passed" by default).
   ``passed`` means: no leak was visible to this battery. The measured power against the planted leaks of this module is in ``reports/phase2_inference_simulations.json`` (study ``selection_leakage_controls``) and
   in the assumption registry. It is a statement about those controls only, not a guarantee for other pipelines.

   WHAT IT CANNOT SEE (:data:`CANNOT_DETECT`, attached to every result): leakage through statistics invariant to ALL eight transformations; look-ahead inside the training window (shuffled in-training cross
   validation, a scaler fitted on the training rows that are later than the rows it predicts); overlapping labels built from future prices without purging and embargo; a label that was built from future prices
   (``does not detect a label that was built from future prices``); and any pipeline that is not deterministic or ignores its data (those are inconclusive, not passed).

2. :class:`FitLedger` with :func:`structural_leakage_audit` (structural, deterministic, does not scramble). The pipeline obtains rows ONLY through the ledger (``ledger.fit`` / ``ledger.tune`` /
   ``ledger.standardize`` / ``ledger.select_top_k``), which records the index set of every fit and every validation set; the audit requires each of them to lie inside ``[0, n_train)``. A whole-sample fit is
   detected with certainty. Limits: it audits only what is routed through the ledger (a pipeline that reads the raw arrays by another route is invisible to it: combine it with check 1), and index sets must be
   honest positions in time order.

:func:`leaky_screen`, :func:`clean_screen`, :func:`leaky_tuning` and :func:`clean_tuning` are planted positive and negative controls used by the tests and the UI demonstration; they are teaching examples,
not recommended selectors.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from ..utils.numeric import checked_counts
from .dm_tests import InferenceError, explicit_seed

MAX_ROWS = 1_000_000
DETERMINISM_CALLS = 12
MIN_ROUNDS = 3
FAMILIES = ("joint_row_permute_scale", "label_permute", "label_sign_flip", "label_amplify", "feature_amplify", "column_permute", "fresh_labels", "feature_shift")
CANNOT_DETECT = (
    "leakage through statistics invariant to every transformation of the battery",
    "look-ahead inside the training window (for example cross-validation with shuffled folds, or a scaler fitted on later training rows)",
    "overlapping labels built from future prices without purging and embargo",
    "a label that was constructed from future prices",
    "duplicate or near-duplicate rows shared between the training and the evaluation rows (an evaluation leak, not a fitting leak)",
    "non-deterministic pipelines and pipelines that ignore their data (reported as inconclusive, never as passed)",
)
TEST_DESCRIPTION = ("exact invariance test: H0 = the output is a function of the rows before n_train only; any change of a deterministic pipeline's output under a transformation of the later rows rejects H0 "
                    "(type-I error 0); p_value is 0.0 on a change and 1.0 otherwise, and 1.0 is not evidence of absence: see the measured power in the simulation report")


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


@explicit_seed(InferenceError)
@checked_counts(non_negative=("n_keep",), whole=("n_keep",), error=InferenceError)
def scramble_rows(X: np.ndarray, y: np.ndarray, n_keep: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Copies of ``X`` and ``y`` whose rows from ``n_keep`` on are permuted and multiplied by a random factor in [0.5, 2] (so even a constant-sign column changes); rows before ``n_keep`` are untouched."""
    rng = np.random.default_rng(seed)
    X2, y2 = X.copy(), y.copy()
    idx = n_keep + rng.permutation(len(X) - n_keep)
    X2[n_keep:] = X[idx] * rng.uniform(0.5, 2.0, size=(len(X) - n_keep, 1))
    y2[n_keep:] = y[idx] * rng.uniform(0.5, 2.0, size=len(X) - n_keep)
    return X2, y2


@checked_counts(non_negative=("lo", "hi",), whole=("lo", "hi",), error=InferenceError)
def transform_rows(family: str, X: np.ndarray, y: np.ndarray, lo: int, hi: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Copies of ``X`` and ``y`` with rows ``lo:hi`` transformed by one member of the battery (``family``); every other row is untouched."""
    if family not in FAMILIES:
        raise InferenceError(f"unknown transformation {family!r}")
    X2, y2 = X.copy(), y.copy()
    m = hi - lo
    if m < 1:
        return X2, y2
    seg = slice(lo, hi)
    if family == "joint_row_permute_scale":
        idx = lo + rng.permutation(m)
        X2[seg] = X[idx] * rng.uniform(0.5, 2.0, size=(m, 1))
        y2[seg] = y[idx] * rng.uniform(0.5, 2.0, size=m)
    elif family == "label_permute":
        y2[seg] = y[lo + rng.permutation(m)]
    elif family == "label_sign_flip":
        y2[seg] = y[seg] * rng.choice([-1.0, 1.0], size=m)
    elif family == "label_amplify":
        y2[seg] = 10.0 * y[seg]
    elif family == "feature_amplify":
        X2[seg] = 10.0 * X[seg]
    elif family == "column_permute":
        for j in range(X.shape[1]):
            X2[seg, j] = X[lo + rng.permutation(m), j]
    elif family == "fresh_labels":
        sd = float(y.std()) or 1.0
        y2[seg] = rng.standard_normal(m) * sd
    else:   # feature_shift
        sd = X.std(axis=0)
        X2[seg] = X[seg] + 3.0 * np.where(sd > 0, sd, 1.0) * rng.choice([-1.0, 1.0], size=(1, X.shape[1]))
    return X2, y2


def _call(pipeline: Callable, X: np.ndarray, y: np.ndarray, n_train: int) -> tuple[Any, bool]:
    """The pipeline's output on COPIES of the inputs, and whether it left the copies unchanged."""
    Xc, yc = X.copy(), y.copy()
    out = pipeline(Xc, yc, n_train)
    return out, bool(np.array_equal(Xc, X, equal_nan=True) and np.array_equal(yc, y, equal_nan=True))


def _result(status: str, reason: str, rounds: int, run: int, changed_by: dict, base: Any, calls: int) -> dict:
    leaks = int(sum(changed_by.values()))
    return {"passed": status == "passed", "status": status, "reason": reason, "n_scrambles": rounds, "scrambles_run": run, "leaks": leaks, "changed_by": dict(changed_by), "determinism_calls": calls,
            "p_value": 0.0 if status == "leak_detected" else 1.0, "test": TEST_DESCRIPTION, "decisive": status != "inconclusive", "cannot_detect": list(CANNOT_DETECT), "base": _plain(base)}


@checked_counts(positive=("n_train", "n_scrambles"), whole=("n_train", "n_scrambles", "seed"), non_negative=("seed",), error=InferenceError)
@explicit_seed(InferenceError)
def selection_leakage_test(pipeline: Callable, X: Any, y: Any, n_train: int, n_scrambles: int = 3, seed: int = 0, tol: float = 1e-12) -> dict:
    """The future-scramble invariance test of the module docstring: ``n_scrambles`` ROUNDS, each applying all eight transformations of the battery to the rows after ``n_train``. Returns ``passed``,
    ``status`` ('passed', 'leak_detected' or 'inconclusive'), the reason, the exact-test fields (``p_value``, ``test``), ``changed_by`` (changes per transformation) and ``cannot_detect``."""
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
    base, clean_inputs = _call(pipeline, X, y, n_train)
    if not clean_inputs:
        return _inconclusive("the pipeline modified its input arrays: it must work on copies", base, 1)
    for k in range(DETERMINISM_CALLS - 1):
        again, clean_inputs = _call(pipeline, X, y, n_train)
        if not clean_inputs:
            return _inconclusive("the pipeline modified its input arrays: it must work on copies", base, k + 2)
        if not _same(base, again, tol):
            return _inconclusive(f"the pipeline is not deterministic on identical input (call {k + 2} of {DETERMINISM_CALLS} differed): seed its randomness inside the pipeline", base, k + 2)
    sensitive = False
    for s in range(n_scrambles):
        for f_i, fam in enumerate(FAMILIES):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 10_000 + s, f_i]))
            Xt, yt = transform_rows(fam, X, y, 0, n_train, rng)
            if not _same(base, pipeline(Xt, yt, n_train), tol):
                sensitive = True
                break
        if sensitive:
            break
    if not sensitive:
        return _inconclusive("transforming the TRAINING rows did not change the output: the pipeline ignores its data, so the test cannot tell", base, DETERMINISM_CALLS)
    changed = {fam: 0 for fam in FAMILIES}
    run = 0
    for s in range(n_scrambles):
        for f_i, fam in enumerate(FAMILIES):
            rng = np.random.default_rng(np.random.SeedSequence([seed, s, f_i]))
            X2, y2 = transform_rows(fam, X, y, n_train, n, rng)
            run += 1
            if not _same(base, pipeline(X2, y2, n_train), tol):
                changed[fam] += 1
    leaks = sum(changed.values())
    if leaks:
        names = ", ".join(f"{k} x{v}" for k, v in changed.items() if v)
        return _result("leak_detected", f"the output changed in {leaks} of {run} transformations of the rows after n_train ({names}): selection or tuning used the evaluation window", n_scrambles, run, changed, base, DETERMINISM_CALLS)
    if n_scrambles < MIN_ROUNDS:
        return _result("inconclusive", f"no change in {run} transformations, but fewer than {MIN_ROUNDS} rounds: power is not established, so this is not a pass", n_scrambles, run, changed, base, DETERMINISM_CALLS)
    return _result("passed", f"no output change in {run} transformations of the rows after n_train, and the output did change when the training rows were transformed. This is absence of detected leakage, not proof "
                   "of absence: see cannot_detect", n_scrambles, run, changed, base, DETERMINISM_CALLS)


def _inconclusive(reason: str, base: Any, calls: int) -> dict:
    return {"passed": False, "status": "inconclusive", "reason": reason, "n_scrambles": 0, "scrambles_run": 0, "leaks": 0, "changed_by": {}, "determinism_calls": calls, "p_value": 1.0, "test": TEST_DESCRIPTION,
            "decisive": False, "cannot_detect": list(CANNOT_DETECT), "base": _plain(base)}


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


# ------------------------------------------------------------------------------------------------------------------ structural audit (no scrambling)
class FitLedger:
    """Holds the full data privately and hands rows out ONLY through recorded calls. ``fit(name, fn, rows)`` calls ``fn(X[index], y[index])`` and records ``(name, 'fit', index)``; ``tune`` records both the
    fitting and the validation index sets; ``transform(name, fn, rows)`` records a use of already-fitted constants on any rows (allowed anywhere because it is checked to be row-wise: one output per row, unchanged when other rows are dropped; a function that aggregates or mixes rows is reclassified as a FIT on the rows it read and audited as one). ``standardize`` and
    ``select_top_k`` are the two ready-made fits. The audit reads :attr:`calls`."""

    def __init__(self, X: Any, y: Any):
        self._X = np.asarray(X, dtype=float)
        self._y = np.asarray(y, dtype=float)
        if self._X.ndim != 2 or self._y.ndim != 1 or len(self._X) != len(self._y):
            raise InferenceError("X must be n x p and y of length n")
        self.n = len(self._X)
        self.calls: list[dict] = []

    def _idx(self, rows: Any) -> np.ndarray:
        a = np.asarray(rows)
        if a.dtype.kind == "b":
            if a.shape != (self.n,):
                raise InferenceError("a boolean index must have one entry per row")
            a = np.flatnonzero(a)
        if a.dtype.kind not in "iu" or a.ndim != 1:
            raise InferenceError("an index set must be a 1-d array of row positions (or a boolean mask)")
        if len(a) == 0:
            raise InferenceError("a fit on an empty index set")
        if a.min() < 0 or a.max() >= self.n:
            raise InferenceError("an index lies outside the data")
        return a.astype(int)

    def fit(self, name: str, fn: Callable, rows: Any) -> Any:
        i = self._idx(rows)
        self.calls.append({"name": str(name), "kind": "fit", "index": i})
        return fn(self._X[i].copy(), self._y[i].copy())

    def tune(self, name: str, fn: Callable, fit_rows: Any, validation_rows: Any) -> Any:
        """``fn(X_fit, y_fit, X_val, y_val)``; both index sets are recorded and both must lie in the training window."""
        a, b = self._idx(fit_rows), self._idx(validation_rows)
        self.calls.append({"name": str(name), "kind": "tune_fit", "index": a})
        self.calls.append({"name": str(name), "kind": "tune_validation", "index": b})
        return fn(self._X[a].copy(), self._y[a].copy(), self._X[b].copy(), self._y[b].copy())

    def transform(self, name: str, fn: Callable, rows: Any) -> Any:
        i = self._idx(rows)
        self.calls.append({"name": str(name), "kind": "transform", "index": i})
        A = self._X[i].copy()
        out = fn(A)
        o = np.asarray(out)
        rowwise = o.ndim > 0 and len(o) == len(A)
        if rowwise and len(A) >= 2:           # row-wise check: the output for a subset of rows equals the same rows of the full output, so nothing was learned from the other rows
            sub = np.asarray(fn(A[::2].copy()))
            rowwise = sub.shape == o[::2].shape and bool(np.allclose(sub.astype(float), o[::2].astype(float), rtol=1e-9, atol=1e-12, equal_nan=True))
        if not rowwise:                       # it aggregated or mixed rows: it LEARNED from the rows it read, so it is audited as a fit on exactly that index set
            self.calls[-1]["kind"] = "fit"
            self.calls[-1]["reclassified_from_transform"] = True
        return out

    def standardize(self, rows: Any) -> dict:
        r = self.fit("standardize", lambda A, b: (A.mean(axis=0), A.std(axis=0)), rows)
        return {"mu": r[0], "sd": r[1]}

    @checked_counts(positive=("k",), whole=("k",), error=InferenceError)
    def select_top_k(self, rows: Any, k: int = 2) -> list:
        def corr(A, b):
            Z = (A - A.mean(axis=0)) / (A.std(axis=0) + 1e-12)
            return sorted(np.argsort(-np.abs((Z * (b - b.mean())[:, None]).mean(axis=0)))[:k].tolist())
        return self.fit("select_top_k", corr, rows)


def structural_leakage_audit(pipeline: Callable, X: Any, y: Any, n_train: int) -> dict:
    """Run ``pipeline(ledger, n_train)`` once and check that every fit, tuning-fit and tuning-validation index set recorded by the :class:`FitLedger` lies inside ``[0, n_train)``. Deterministic; no scrambling.
    ``status``: 'passed' (every recorded fit inside the training window and at least one fit recorded), 'leak_detected' (violations listed), or 'inconclusive' (the pipeline recorded no fit: nothing was audited)."""
    ledger = FitLedger(X, y)
    if isinstance(n_train, (bool, np.bool_)) or not isinstance(n_train, (int, np.integer)) or not 5 <= n_train <= ledger.n - 5:
        raise InferenceError("n_train must be a whole number leaving at least 5 training and 5 later rows")
    pipeline(ledger, int(n_train))
    fits = [c for c in ledger.calls if c["kind"] != "transform"]
    bad = [{"name": c["name"], "kind": c["kind"], "n_rows_outside_training": int((c["index"] >= n_train).sum()), "first_offending_row": int(c["index"][c["index"] >= n_train].min())} for c in fits if (c["index"] >= n_train).any()]
    status = "leak_detected" if bad else ("passed" if fits else "inconclusive")
    reason = {"leak_detected": f"{len(bad)} fit(s) used rows at or after n_train", "passed": f"all {len(fits)} recorded fit(s) used only rows before n_train",
              "inconclusive": "the pipeline recorded no fit through the ledger: nothing was audited"}[status]
    return {"passed": status == "passed", "status": status, "reason": reason, "n_fits": len(fits), "violations": bad, "test": "structural: every recorded fit/validation index set must lie in [0, n_train)",
            "cannot_detect": ["data read by any route other than the ledger (a pipeline closure over the raw arrays, or reading ledger._X, bypasses it)", "duplicate rows shared between training and evaluation", "dishonest index sets (positions not in time order)", "label construction from future prices"],
            "calls": [{"name": c["name"], "kind": c["kind"], "n_rows": int(len(c["index"])), "max_row": int(c["index"].max())} for c in ledger.calls]}


@checked_counts(positive=("n_train",), whole=("n_train",), error=InferenceError)
def structural_clean(ledger: FitLedger, n_train: int) -> dict:
    """NEGATIVE structural control: standardise and select on the training rows, tune with an in-training split."""
    train = np.arange(n_train)
    cut = int(0.7 * n_train)
    sc = ledger.standardize(train)
    sel = ledger.select_top_k(train, 2)

    def pick(A, b, Av, bv):
        best = min((0.01, 0.1, 1.0, 10.0), key=lambda lam: float(np.mean((bv - Av @ np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)) ** 2)))
        return best
    lam = ledger.tune("ridge_penalty", pick, np.arange(cut), np.arange(cut, n_train))
    return {"selected": sel, "settings": {"lambda": lam, **sc}}


@checked_counts(positive=("n_train",), whole=("n_train",), error=InferenceError)
def structural_leaky(ledger: FitLedger, n_train: int) -> dict:
    """POSITIVE structural control (planted leak): standardises on the WHOLE sample and tunes the penalty on rows after ``n_train``."""
    sc = ledger.standardize(np.arange(ledger.n))
    sel = ledger.select_top_k(np.arange(n_train), 2)

    def pick(A, b, Av, bv):
        return min((0.01, 0.1, 1.0, 10.0), key=lambda lam: float(np.mean((bv - Av @ np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ b)) ** 2)))
    lam = ledger.tune("ridge_penalty", pick, np.arange(n_train), np.arange(n_train, ledger.n))
    return {"selected": sel, "settings": {"lambda": lam, **sc}}


STRUCTURAL_CONTROLS = {"structural_clean": structural_clean, "structural_leaky": structural_leaky}


# ------------------------------------------------------------------------------------------------------------------ planted controls
@checked_counts(positive=("n_train", "k",), whole=("n_train", "k",), error=InferenceError)
def clean_screen(X: np.ndarray, y: np.ndarray, n_train: int, k: int = 2) -> dict:
    """NEGATIVE control: standardise with the training rows' mean and sd, keep the ``k`` features most correlated with ``y`` on the training rows."""
    mu, sd = X[:n_train].mean(axis=0), X[:n_train].std(axis=0) + 1e-12
    Z = (X[:n_train] - mu) / sd
    c = np.abs((Z * (y[:n_train] - y[:n_train].mean())[:, None]).mean(axis=0))
    return {"selected": sorted(np.argsort(-c)[:k].tolist()), "settings": {"mu": mu, "sd": sd}}


@checked_counts(positive=("n_train", "k",), whole=("n_train", "k",), error=InferenceError)
def leaky_screen(X: np.ndarray, y: np.ndarray, n_train: int, k: int = 2) -> dict:
    """POSITIVE control (a planted leak): standardises and ranks with the WHOLE sample, as a global scaler or a whole-sample selector would."""
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-12
    Z = (X - mu) / sd
    c = np.abs((Z * (y - y.mean())[:, None]).mean(axis=0))
    return {"selected": sorted(np.argsort(-c)[:k].tolist()), "settings": {"mu": mu, "sd": sd}}


@checked_counts(positive=("n_train",), whole=("n_train",), error=InferenceError)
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


@checked_counts(positive=("n_train",), whole=("n_train",), error=InferenceError)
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


# ---- harder planted controls (discrete outputs only, scramble-invariant statistics): used by the power study, not offered in the UI demonstration
def _train_marker(X: np.ndarray, n_train: int) -> dict:
    return {"mu": X[:n_train].mean(axis=0)}          # a legitimate training-only setting, so the sensitivity control is satisfied


def leaky_selection_only(X: np.ndarray, y: np.ndarray, n_train: int) -> dict:
    """POSITIVE control, hardest form: whole-sample correlation ranking with ONLY the selected indices as output (no continuous constant reveals the leak)."""
    Z = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)
    c = np.abs((Z * (y - y.mean())[:, None]).mean(axis=0))
    return {"selected": sorted(np.argsort(-c)[:2].tolist()), "settings": _train_marker(X, n_train)}


@checked_counts(positive=("n_train",), whole=("n_train",), error=InferenceError)
def leaky_tuning_discrete(X: np.ndarray, y: np.ndarray, n_train: int) -> dict:
    """POSITIVE control, hardest form: the ridge penalty is picked by the error on the rows after ``n_train`` and only the discrete penalty is returned."""
    best = min((0.01, 0.1, 1.0, 10.0, 100.0), key=lambda lam: float(np.mean((y[n_train:] - X[n_train:] @ np.linalg.solve(X[:n_train].T @ X[:n_train] + lam * np.eye(X.shape[1]), X[:n_train].T @ y[:n_train])) ** 2)))
    return {"selected": [], "settings": {"lambda": best, **_train_marker(X, n_train)}}


def leaky_sign_agreement(X: np.ndarray, y: np.ndarray, n_train: int) -> dict:
    """POSITIVE control: whole-sample sign agreement between features and label. Invariant to row permutation and positive row scaling (the old single scramble could not see it)."""
    s = np.abs((np.sign(X) * np.sign(y)[:, None]).mean(axis=0))
    return {"selected": sorted(np.argsort(-s)[:2].tolist()), "settings": _train_marker(X, n_train)}


def leaky_row_normalised(X: np.ndarray, y: np.ndarray, n_train: int) -> dict:
    """POSITIVE control: row-normalised features times sign(y), whole sample (invariant to positive per-row scaling)."""
    Z = X / np.linalg.norm(X, axis=1, keepdims=True)
    s = np.abs((Z * np.sign(y)[:, None]).mean(axis=0))
    return {"selected": sorted(np.argsort(-s)[:2].tolist()), "settings": _train_marker(X, n_train)}


@checked_counts(positive=("n_train",), whole=("n_train",), error=InferenceError)
def clean_selection_only(X: np.ndarray, y: np.ndarray, n_train: int) -> dict:
    """NEGATIVE control matching :func:`leaky_selection_only`: the same ranking on the training rows."""
    Z = (X[:n_train] - X[:n_train].mean(axis=0)) / (X[:n_train].std(axis=0) + 1e-12)
    c = np.abs((Z * (y[:n_train] - y[:n_train].mean())[:, None]).mean(axis=0))
    return {"selected": sorted(np.argsort(-c)[:2].tolist()), "settings": _train_marker(X, n_train)}


HARD_CONTROLS = {"leaky_selection_only": leaky_selection_only, "leaky_tuning_discrete": leaky_tuning_discrete, "leaky_sign_agreement": leaky_sign_agreement, "leaky_row_normalised": leaky_row_normalised,
                 "clean_selection_only": clean_selection_only}
ALL_CONTROLS = {**CONTROLS, **HARD_CONTROLS}
