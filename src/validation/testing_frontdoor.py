"""The single multiple-testing front door (PHASE II P28.3.08).

ONE entry point, :func:`multiple_testing`, and ONE result type, :class:`TestingResult`, over procedures that already exist; this module contains no statistical procedure of its own. It validates the input
(finite, in range, capped), calls the delegate, and attaches to the result what the guarantee NEEDS: the error rate controlled, the dependence assumption, regimes where the guarantee is void, and the delegate.

    bonferroni, holm, hochberg, bh, by      ``stats.inference.p_adjust``
    storey                                  ``stats.inference.storey_qvalues``
    romano_wolf                             ``stats.inference.romano_wolf`` (needs a returns matrix, not p-values)
    e_bh, e_bonferroni, e_lond, online_e_bh ``validation.sequential``
    lord_plus_plus, saffron                 ``validation.sequential`` (online, p-values)
    knockoff_selection                      PASS-THROUGH of a selection computed elsewhere (no knockoff construction exists in the repository yet: the row P28.3.03 is not implemented); the front door only
                                            records the FDR level and the design assumption the caller states. It cannot check that the selection was built correctly.

Same inputs through the old entry point and through this one give identical adjusted p-values and rejections (``tests/test_inference_testing_frontdoor.py``). Results do not claim more than the delegate: see ``valid_regimes`` / ``invalid_regimes``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ..stats import inference as si
from . import sequential as sq
from .dm_tests import InferenceError

MAX_TESTS = 100_000

SPECS: dict[str, dict] = {
    "bonferroni": {"input": "p", "error_rate": "FWER", "dependence": "arbitrary", "delegate": "stats.inference.p_adjust", "valid": "any joint distribution of the p-values; conservative when many are non-null",
                   "invalid": "p-values that are not valid (super-uniform) under their nulls"},
    "holm": {"input": "p", "error_rate": "FWER", "dependence": "arbitrary", "delegate": "stats.inference.p_adjust", "valid": "any joint distribution of the p-values", "invalid": "invalid p-values"},
    "hochberg": {"input": "p", "error_rate": "FWER", "dependence": "independence or non-negative dependence (MTP2); NOT arbitrary", "delegate": "stats.inference.p_adjust",
                 "valid": "independent p-values, or multivariate-totally-positive dependence", "invalid": "negatively dependent p-values (the guarantee is void; use holm)"},
    "bh": {"input": "p", "error_rate": "FDR", "dependence": "independence or positive regression dependence on a subset (PRDS)", "delegate": "stats.inference.p_adjust",
           "valid": "independent or PRDS p-values (e.g. one-sided tests of positively correlated Gaussian means)", "invalid": "arbitrary or negative dependence (use by or e_bh), invalid p-values"},
    "by": {"input": "p", "error_rate": "FDR", "dependence": "arbitrary", "delegate": "stats.inference.p_adjust", "valid": "any dependence; the price is a factor sum(1/i) in power", "invalid": "invalid p-values"},
    "storey": {"input": "p", "error_rate": "FDR (asymptotic, estimated pi0)", "dependence": "independence or weak dependence; asymptotic in the number of tests", "delegate": "stats.inference.storey_qvalues",
               "valid": "thousands of tests with weak dependence", "invalid": "few tests, strong dependence, or p-values whose null part is not uniform (pi0 is mis-estimated); the implemented pi0 rule is a simplification of the spline rule"},
    "romano_wolf": {"input": "returns", "error_rate": "FWER (asymptotic)", "dependence": "arbitrary cross-sectional dependence (used by the bootstrap); stationary, weakly dependent time series", "delegate": "stats.inference.romano_wolf",
                    "valid": "stationary weakly dependent returns with enough observations for the stationary bootstrap", "invalid": "short samples, heavy tails, non-stationarity (bootstrap not valid)"},
    "e_bh": {"input": "e", "error_rate": "FDR", "dependence": "arbitrary", "delegate": "validation.sequential.e_bh", "valid": "e-values (non-negative, expectation <= 1 under their nulls) under any dependence",
             "invalid": "quantities that are not e-values (for example 1/p)"},
    "e_bonferroni": {"input": "e", "error_rate": "FWER", "dependence": "arbitrary", "delegate": "validation.sequential.e_bonferroni", "valid": "e-values under any dependence", "invalid": "non e-values"},
    "e_lond": {"input": "e", "error_rate": "FDR (online, at every time)", "dependence": "arbitrary", "delegate": "validation.sequential.e_lond", "valid": "e-values arriving in a fixed order, any dependence",
               "invalid": "non e-values; more hypotheses than the gamma horizon"},
    "online_e_bh": {"input": "e", "error_rate": "FDR (online; accept-to-reject changes allowed)", "dependence": "arbitrary", "delegate": "validation.sequential.online_e_bh",
                    "valid": "e-values under any dependence", "invalid": "non e-values; a user who needs a decision at arrival (rejections can come later)"},
    "lord_plus_plus": {"input": "p", "error_rate": "FDR (online)", "dependence": "independence of the p-values", "delegate": "validation.sequential.lord_plus_plus", "valid": "independent p-values in a fixed order",
                       "invalid": "dependent p-values (use e_lond with e-values)"},
    "saffron": {"input": "p", "error_rate": "FDR (online)", "dependence": "independence of the p-values", "delegate": "validation.sequential.saffron", "valid": "independent p-values in a fixed order",
                "invalid": "dependent p-values"},
    "knockoff_selection": {"input": "selection", "error_rate": "none claimed or checked here: an externally supplied selection (an FDR statement, if any, belongs to the procedure that built it)", "dependence": "stated by the caller: fixed-X needs n >= 2p and Gaussian noise; model-X needs the covariate distribution",
                           "delegate": "caller-supplied (no knockoff implementation in the repository)", "valid": "designs for which the knockoff theorem holds and a correctly built knockoff filter",
                           "invalid": "serially dependent features (i.i.d. knockoffs are not valid; see P28.3.05), estimated covariance without a theorem"},
}
EXTERNAL_CLAIM = "externally supplied selection"      # the only label a pass-through selection may carry (no theorem, no FDR claim)
METHODS = tuple(SPECS)


@dataclass
class TestingResult:
    __test__ = False
    method: str
    error_rate: str
    alpha: float
    dependence_assumption: str
    valid_regimes: str
    invalid_regimes: str
    delegated_to: str
    n_tests: int
    rejected: list
    n_rejected: int
    adjusted_p: list | None = None
    extras: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"method": self.method, "error_rate": self.error_rate, "alpha": self.alpha, "dependence_assumption": self.dependence_assumption, "valid_regimes": self.valid_regimes,
                "invalid_regimes": self.invalid_regimes, "delegated_to": self.delegated_to, "n_tests": self.n_tests, "rejected": [bool(r) for r in self.rejected], "n_rejected": self.n_rejected,
                "adjusted_p": None if self.adjusted_p is None else [float(x) for x in self.adjusted_p], "extras": self.extras, "notes": self.notes}


def _vector(x: Any, name: str, lo: float, hi: float | None) -> np.ndarray:
    if isinstance(x, (str, bytes)):
        raise InferenceError(f"{name} must be a list of numbers")
    a = np.asarray(x)
    if a.dtype == bool or a.dtype.kind not in "iuf" or a.ndim != 1:
        raise InferenceError(f"{name} must be a one-dimensional list of numbers (no booleans or strings)")
    a = a.astype(float)
    if not 1 <= len(a) <= MAX_TESTS:
        raise InferenceError(f"{name} must hold between 1 and {MAX_TESTS} values")
    if not np.isfinite(a).all() or (a < lo).any() or (hi is not None and (a > hi).any()):
        raise InferenceError(f"{name} must be finite and within [{lo:g}, {'inf' if hi is None else format(hi, 'g')}]")
    return a


def multiple_testing(method: str, p: Any = None, e: Any = None, returns: Any = None, selection: Any = None, alpha: float = 0.05, **options) -> TestingResult:
    """Run ``method`` and return a :class:`TestingResult`. Give the input the method needs: ``p`` (p-values), ``e`` (e-values), ``returns`` (a T x K matrix, ``romano_wolf``) or ``selection`` (a boolean list,
    ``knockoff_selection``). ``options`` go to the delegate (``lam`` for storey and saffron, ``n_boot``/``block``/``seed``/``kind`` for romano_wolf)."""
    if method not in SPECS:
        raise InferenceError(f"method must be one of {list(METHODS)}")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) or not 0.0 < alpha < 1.0:
        raise InferenceError("alpha must be in (0, 1)")
    spec = SPECS[method]
    need = spec["input"]
    given = {"p": p, "e": e, "returns": returns, "selection": selection}
    if given[need] is None or any(v is not None for k, v in given.items() if k != need):
        raise InferenceError(f"{method} takes {need!r} and nothing else")
    allowed = {"storey": {"lam"}, "saffron": {"lam"}, "romano_wolf": {"n_boot", "block", "seed", "kind"}, "knockoff_selection": {"q", "design"}}.get(method, set())
    extra = set(options) - allowed
    if extra:
        raise InferenceError(f"{method} has no option {sorted(extra)[0]!r}")
    if "lam" in options:
        lam = options["lam"]
        if lam is None or isinstance(lam, (bool, np.bool_)) or not isinstance(lam, (int, float, np.integer, np.floating)) or not np.isfinite(float(lam)) or not 0.0 <= float(lam) < 1.0:
            raise InferenceError(f"lam must be a number in [0, 1) (the Storey estimate divides by 1 - lam), got {lam!r}")
    if "seed" in options:
        sd = options["seed"]
        if isinstance(sd, (bool, np.bool_)) or not isinstance(sd, (int, np.integer)) or sd < 0:
            raise InferenceError(f"seed must be an explicit non-negative whole number (None draws operating-system entropy), got {sd!r}")
    meta = dict(method=method, error_rate=spec["error_rate"], alpha=float(alpha), dependence_assumption=spec["dependence"], valid_regimes=spec["valid"], invalid_regimes=spec["invalid"], delegated_to=spec["delegate"])
    if need == "p":
        pv = _vector(p, "p", 0.0, 1.0)
        if method in ("bonferroni", "holm", "hochberg", "bh", "by"):
            adj = si.p_adjust(pv, method)
            return TestingResult(**meta, n_tests=len(pv), rejected=list(adj <= alpha), n_rejected=int((adj <= alpha).sum()), adjusted_p=list(adj))
        if method == "storey":
            r = si.storey_qvalues(pv, options.get("lam"))
            q = np.asarray(r["qvalues"])
            return TestingResult(**meta, n_tests=len(pv), rejected=list(q <= alpha), n_rejected=int((q <= alpha).sum()), adjusted_p=list(q), extras={"pi0": r["pi0"]}, notes=["adjusted_p holds q-values"])
        try:
            r = sq.lord_plus_plus(pv, alpha) if method == "lord_plus_plus" else sq.saffron(pv, alpha, **({"lam": options["lam"]} if "lam" in options else {}))
        except ValueError as exc:
            raise InferenceError(str(exc)) from None
        return TestingResult(**meta, n_tests=len(pv), rejected=list(r["rejected"]), n_rejected=int(r["n_rejected"]), extras={"levels": [float(x) for x in r["levels"]]} if "levels" in r else {},
                             notes=["online: the order of the p-values is the order of arrival"])
    if need == "e":
        ev = _vector(e, "e", 0.0, None)
        try:
            r = {"e_bh": sq.e_bh, "e_bonferroni": sq.e_bonferroni, "e_lond": sq.e_lond, "online_e_bh": sq.online_e_bh}[method](ev, alpha)
        except ValueError as exc:
            raise InferenceError(str(exc)) from None
        extras = {k: (None if r[k] is None else float(r[k])) for k in ("threshold_e",) if k in r}
        if method == "online_e_bh":
            extras["n_late"] = int(r.get("n_late", 0))
        return TestingResult(**meta, n_tests=len(ev), rejected=list(r["rejected"]), n_rejected=int(r["n_rejected"]), extras=extras,
                             notes=["an e-value is a non-negative statistic with expectation <= 1 under its null: do not pass 1/p"])
    if need == "returns":
        a = np.asarray(returns)
        if a.dtype == bool or a.dtype.kind not in "iuf" or a.ndim != 2 or not np.isfinite(a.astype(float)).all():
            raise InferenceError("returns must be a finite numeric T x K matrix")
        if a.shape[0] < 30 or not 2 <= a.shape[1] <= 200 or a.shape[0] > 50_000:
            raise InferenceError("returns needs 30 to 50000 rows and 2 to 200 columns")
        nb = options.get("n_boot", 1000)
        if isinstance(nb, bool) or not isinstance(nb, int) or not 50 <= nb <= 20_000:
            raise InferenceError("n_boot must be a whole number between 50 and 20000")
        tab = si.romano_wolf(pd.DataFrame(a.astype(float)), n_boot=nb, block=options.get("block"), seed=options.get("seed", 0), kind=options.get("kind", "stationary"))
        padj = tab["p_romano_wolf"].to_numpy()
        return TestingResult(**meta, n_tests=a.shape[1], rejected=list(padj <= alpha), n_rejected=int((padj <= alpha).sum()), adjusted_p=list(padj), extras={"t": [float(x) for x in tab["t"]]})
    sel = np.asarray(selection)
    if sel.dtype != bool or sel.ndim != 1 or not 1 <= len(sel) <= MAX_TESTS:
        raise InferenceError("selection must be a one-dimensional list of true/false")
    design = options.get("design")
    if not isinstance(design, str) or not design.strip():
        raise InferenceError("knockoff_selection is an externally supplied selection: state the design it was built under (design=...); an unstated design is refused because no guarantee can be attached to it")
    q = options.get("q", alpha)
    return TestingResult(**meta, n_tests=len(sel), rejected=list(sel), n_rejected=int(sel.sum()), extras={"q": float(q), "design": design.strip(), "claim": EXTERNAL_CLAIM},
                         notes=["externally supplied selection: pass-through of a selection computed elsewhere; this front door cannot verify that it was built by a valid knockoff filter, and it claims no error-rate guarantee for it"])
