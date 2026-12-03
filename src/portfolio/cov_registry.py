"""The catalogue of covariance estimators behind the Covariance research card and the comparison harness: one interface (``T x N`` array in, ``Estimate`` out), each with its assumptions and reference.

The estimators that already existed in the platform (``portfolio/covariance.py``, ``riskengine/covariance.py``, ``portfolio/dynamic_covariance.py``, ``ml/risk_models.py``) are *wrapped, not re-implemented*,
so that the new estimators are compared against exactly the code the optimisers use. Every estimate leaves through ``estimate`` -> ``check_and_repair``: symmetric, positive-definiteness reported, a repair
(the platform's documented spectrum clipping) is counted and described, never silent.

All covariances are **per period** (per return interval) unless ``estimate_dataframe(..., annualise=True)`` is asked for.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import cov_advanced as ca
from . import covariance as pc


@dataclass
class Spec:
    name: str
    label: str
    family: str                      # "existing" (wrapped) or "new" (this workstream)
    fn: object
    assumptions: list
    reference: str
    cost: str = "fast"               # fast | medium | slow
    min_assets: int = 2
    needs_more_obs_than_assets: bool = False
    params: dict = field(default_factory=dict)      # name -> (kind, default, lo, hi) for validation by the API

    def describe(self) -> dict:
        return {"name": self.name, "label": self.label, "family": self.family, "assumptions": list(self.assumptions), "reference": self.reference, "cost": self.cost, "min_assets": self.min_assets,
                "needs_more_obs_than_assets": self.needs_more_obs_than_assets, "params": {k: ({"kind": "choice", "default": v[1], "options": list(v[2])} if v[0] == "choice" else {"kind": v[0], "default": v[1], "min": v[2], "max": v[3]}) for k, v in self.params.items()}}


def _frame(x: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(np.asarray(x, dtype=float), columns=[f"a{i}" for i in range(np.asarray(x).shape[1])])


# ------------------------------------------------------------------------------------------------------------------------------ wrappers of existing code
def _sample(x, **p):
    return ca.Estimate("sample", ca.sample_covariance_array(x), {})


def _ewma(x, halflife: float = 60.0, **p):
    c = pc.ewma_covariance(_frame(x), halflife, annualise=False, min_periods=min(60, len(x) - 1))
    return ca.Estimate("ewma", c.to_numpy(), {"halflife": halflife})


def _lw(target):
    def fn(x, **p):
        c, d = pc.ledoit_wolf_shrinkage(_frame(x), target, annualise=False)
        return ca.Estimate(f"lw_{target}", c.to_numpy(), {"shrinkage_intensity": float(d), "target": target})
    return fn


def _pca_denoised(x, **p):
    return ca.Estimate("pca_denoised", pc.pca_denoised_covariance(_frame(x), annualise=False).to_numpy(), {})


def _factor_mp(x, **p):
    from ..ml.risk_models import factor_covariance

    c, k = factor_covariance(_frame(x), None)
    return ca.Estimate("factor_mp", c.to_numpy(), {"n_factors": int(k)})


def _graphical_lasso(x, alpha: float | None = None, **p):
    from ..riskengine.covariance import graphical_lasso_covariance

    r = graphical_lasso_covariance(_frame(x), alpha=alpha, annualise=False)
    return ca.Estimate("graphical_lasso", r["covariance"].to_numpy(), {"alpha": r["alpha"], "sparsity": r["sparsity"], "precision": r["precision"].to_numpy()})


def _dcc_garch(x, horizon: int = 21, **p):
    """One-window DCC-GARCH forecast (existing ``portfolio/dynamic_covariance.py``): a GARCH(1,1) per asset, the DCC correlation fitted on the standardised residuals, the average covariance over ``horizon`` days."""
    from . import dynamic_covariance as dc

    a = np.asarray(x, dtype=float)
    fits = [dc.fit_garch11(a[:, i]) for i in range(a.shape[1])]
    z = np.column_stack([g.std_resid for g in fits])
    dcc = dc.fit_dcc(z)
    q = dc.dcc_q_path(z, dcc.a, dcc.b, dcc.Qbar)
    nxt = np.array([g.omega + g.alpha * g.eps_last ** 2 + g.beta * g.sigma2_last for g in fits])
    paths = np.column_stack([dc.garch_variance_path(g, nxt[i], horizon) for i, g in enumerate(fits)])
    r = dc.dcc_correlation_forecast(q[-1], dcc, horizon)
    cov = dc.average_covariance(paths, r, np.array([g.scale for g in fits]))
    return ca.Estimate("dcc_garch", cov, {"dcc_a": dcc.a, "dcc_b": dcc.b, "persistence": dcc.a + dcc.b, "converged": dcc.success, "horizon": horizon})


# ------------------------------------------------------------------------------------------------------------------------------ the catalogue
LW_REF = "Ledoit and Wolf (2004a) JMVA 88(2):365-411; (2004b) J. Portfolio Management 30(4):110-119"
SPECS: dict[str, Spec] = {s.name: s for s in [
    Spec("sample", "Sample covariance", "existing", _sample, ["iid or weakly dependent returns with a constant covariance over the window", "needs T >> N: singular when T <= N"], "baseline", min_assets=1),
    Spec("ewma", "EWMA covariance", "existing", _ewma, ["the covariance drifts slowly; recent days matter more", "a single decay rate for every pair"], "RiskMetrics-style exponential weighting", params={"halflife": ("float", 60.0, 5.0, 500.0)}),
    Spec("lw_constant_correlation", "Ledoit-Wolf, constant-correlation target", "existing", _lw("constant_correlation"), ["linear shrinkage towards equal correlation", "intensity estimated analytically, asymptotics in T for fixed N"], LW_REF, min_assets=2),
    Spec("lw_identity", "Ledoit-Wolf, identity target", "existing", _lw("identity"), ["linear shrinkage towards a scaled identity", "optimal among linear combinations under Frobenius loss"], LW_REF),
    Spec("pca_denoised", "PCA / RMT denoised (existing)", "existing", _pca_denoised, ["eigenvalues below the Marchenko-Pastur upper bound with unit noise variance are averaged", "does not refit the noise variance (see rmt_clipping)"], "Laloux et al.; platform implementation"),
    Spec("factor_mp", "Statistical factor model (existing)", "existing", _factor_mp, ["B F B' + D with the factor count from the Marchenko-Pastur bound"], "platform implementation (ml/risk_models.py)", min_assets=3),
    Spec("graphical_lasso", "Graphical lasso (existing)", "existing", _graphical_lasso, ["Gaussian returns with a sparse precision matrix", "L1 penalty chosen by cross-validation unless given"], "Friedman, Hastie and Tibshirani (2008) Biostatistics 9(3):432-441", cost="medium", min_assets=3,
         params={"alpha": ("float", None, 0.001, 2.0)}),
    Spec("dcc_garch", "DCC-GARCH forecast (existing)", "existing", _dcc_garch, ["GARCH(1,1) volatilities with Engle's DCC correlation; two-step quasi-ML", "one fit per asset: slow, use few assets"], "Engle (2002) JBES 20(3):339-350", cost="slow", min_assets=2, needs_more_obs_than_assets=True,
         params={"horizon": ("int", 21, 1, 63)}),
    Spec("nonlinear_shrinkage", "Analytical nonlinear shrinkage", "new", ca.analytical_nonlinear_shrinkage, ["rotation-equivariant estimator: sample eigenvectors kept, eigenvalues replaced", "large-dimensional asymptotics (p and n large, p/n fixed); the paper advises against p < 12",
                                                                                                           "p > n branch not verified against the paper's appendix"], "Ledoit and Wolf (2020) Annals of Statistics 48(5):3043-3065", min_assets=12),
    Spec("rie", "Rotationally invariant estimator (Bun-Bouchaud-Potters)", "new", ca.rie_cleaning, ["same oracle target as nonlinear shrinkage, through the Stieltjes transform", "needs T > N + 1"], "Bun, Bouchaud and Potters (2017) Physics Reports 666:1-109", min_assets=5, needs_more_obs_than_assets=True),
    Spec("rmt_clipping", "Marchenko-Pastur eigenvalue clipping", "new", ca.rmt_clip_covariance, ["eigenvalues inside the Marchenko-Pastur bulk are noise and are averaged", "noise variance fitted by the trace rule", "q = N/T may exceed 1"], "Marchenko and Pastur (1967)", min_assets=3,
         params={"n_signal": ("int", None, 0, 200)}),
    Spec("eigenvector_regularised", "Eigenvector-regularised signal subspace", "new", ca.regularised_eigenvector_covariance, ["a low-dimensional signal subspace plus a flat noise floor", "the bootstrap-consensus subspace is more stable than the sample eigenvectors", "this construction is the module's own, not a published estimator"],
         "module construction; Marchenko-Pastur for the signal count", cost="medium", min_assets=4, params={"method": ("choice", "bootstrap", ["bootstrap", "soft_threshold", "none"], None), "n_boot": ("int", 50, 10, 200)}),
    Spec("poet", "POET", "new", ca.poet_covariance, ["approximate factor structure with a sparse idiosyncratic covariance", "strong (pervasive) factors; N and T large", "threshold constant chosen by cross-validation"], "Fan, Liao and Mincheva (2013) JRSS B 75(4):603-680", cost="medium", min_assets=6,
         params={"n_factors": ("int", None, 0, 30), "threshold": ("choice", "soft", ["soft", "hard"], None)}),
    Spec("factor_informed", "Factor-informed (PCA / market) covariance", "new", ca.factor_informed_covariance, ["B Sigma_f B' + D with D diagonal: no correlated residuals", "factors: principal components (Bai-Ng count) or the equal-weight market"], "Bai and Ng (2002) Econometrica 70(1):191-221; Sharpe (1963) for the single index", min_assets=3,
         params={"factors": ("choice", "pca", ["pca", "market"], None), "n_factors": ("int", None, 1, 30)}),
    Spec("dynamic_factor", "Dynamic (rolling) factor covariance", "new", ca.dynamic_factor_covariance, ["factor loadings from a rolling window, factor and residual variances exponentially weighted", "uses only the rows given"], "module construction on Bai-Ng factors", min_assets=3,
         params={"window": ("int", 252, 60, 2000), "halflife": ("float", 60.0, 5.0, 500.0), "n_factors": ("int", None, 1, 30)}),
    Spec("tyler", "Tyler's M-estimator (scatter)", "new", ca.tyler_scatter, ["elliptical returns of any radial law (distribution-free shape)", "shape only: the scale is fixed by a stated rule", "needs T > N"], "Tyler (1987) Annals of Statistics 15(1):234-251", min_assets=2, needs_more_obs_than_assets=True,
         params={"center": ("choice", "median", ["median", "mean", "zero"], None), "scale": ("choice", "trace", ["trace", "median"], None)}),
    Spec("huber", "Huber M-estimator (location and scatter)", "new", ca.huber_covariance, ["moderate outliers; consistent at the Gaussian", "affine equivariant, low breakdown point in high dimension"], "Maronna (1976) Annals of Statistics 4(1):51-67", min_assets=2, needs_more_obs_than_assets=True,
         params={"c2_quantile": ("float", 0.9, 0.5, 0.99)}),
    Spec("student_t", "Multivariate Student-t (EM)", "new", ca.student_t_covariance, ["returns multivariate t with common degrees of freedom", "covariance = nu/(nu-2) times the scatter, undefined for nu <= 2"], "Lange, Little and Taylor (1989) JASA 84(408):881-896", min_assets=2, needs_more_obs_than_assets=True,
         params={"nu": ("float", None, 2.1, 200.0)}),
    Spec("mcd", "Minimum covariance determinant", "new", ca.mcd_covariance, ["a majority of clean observations; heuristic FastMCD search", "needs T > N + 1; slow for large N"], "Rousseeuw and Van Driessen (1999) Technometrics 41(3):212-223 (scikit-learn)", cost="medium", min_assets=2, needs_more_obs_than_assets=True),
    Spec("glasso_stable", "Graphical lasso with stability selection", "new", ca.glasso_stability_selection, ["sparse Gaussian graphical model", "edges kept when selected on at least 70% of half-samples; refitted by constrained MLE"], "Meinshausen and Buhlmann (2010) JRSS B 72(4):417-473", cost="slow", min_assets=3,
         params={"alpha": ("float", None, 0.001, 2.0), "n_subsamples": ("int", 30, 10, 100), "threshold": ("float", 0.7, 0.51, 0.99)}),
    Spec("bayes_niw", "Bayesian normal-inverse-Wishart posterior mean", "new", ca.bayesian_covariance, ["conjugate Gaussian model; the posterior mean is a linear shrinkage towards the prior target", "the prior strength is a user's choice, or empirical Bayes (then not a pure posterior)"], "conjugate NIW (standard)", min_assets=2,
         params={"prior_obs": ("float", 10.0, 0.1, 5000.0), "prior_target": ("choice", "identity", ["identity", "diagonal", "constant_correlation"], None)}),
]}
LAB_METHODS = ("rmt_clipping", "poet", "tyler", "huber", "student_t", "bayes_niw", "factor_informed")


def names(family: str | None = None) -> list[str]:
    return [k for k, s in SPECS.items() if family is None or s.family == family]


def catalogue() -> list[dict]:
    return [s.describe() for s in SPECS.values()]


def validate_params(name: str, params: dict | None) -> dict:
    """Strictly validate and coerce a method's parameters against its declared ranges; unknown keys are an error."""
    spec = SPECS[name]
    out = {}
    for k, v in (params or {}).items():
        if k not in spec.params:
            raise ValueError(f"{name} has no parameter {k!r}; it takes {sorted(spec.params)}")
        kind, default, lo, hi = spec.params[k]
        if v is None:
            continue
        if kind == "choice":
            if v not in lo:
                raise ValueError(f"{name}.{k} must be one of {lo}")
            out[k] = v
            continue
        try:
            val = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{name}.{k} must be a number") from None
        if not np.isfinite(val) or not lo <= val <= hi:
            raise ValueError(f"{name}.{k} must be between {lo} and {hi}")
        out[k] = int(val) if kind == "int" else val
    return out


def estimate(name: str, x, params: dict | None = None, min_eigenvalue: float = 1e-10) -> tuple[ca.Estimate, ca.MatrixCheck]:
    """Estimate with the named method on the ``T x N`` array ``x`` and run the symmetry / PSD / conditioning check. Raises ``ValueError`` when the method cannot be applied (too few assets or rows, or a numerical breakdown on degenerate input: ``ZeroDivisionError`` / ``FloatingPointError`` are converted); the
    estimate's own repair, if any, is reported in the returned ``MatrixCheck`` (``repaired``, ``repair_relative_change``)."""
    if name not in SPECS:
        raise ValueError(f"unknown covariance method {name!r}; the methods are {sorted(SPECS)}")
    spec = SPECS[name]
    a = ca._as_array(x, 5)
    t, n = a.shape
    if n < spec.min_assets:
        raise ValueError(f"{spec.label} needs at least {spec.min_assets} assets (got {n})")
    if spec.needs_more_obs_than_assets and t <= n + 1:
        raise ValueError(f"{spec.label} needs more observations than assets (T = {t}, N = {n})")
    kwargs = validate_params(name, params)
    try:
        est = spec.fn(a, **kwargs)
    except (ZeroDivisionError, FloatingPointError) as error:                      # numerical breakdown on degenerate input (zero / constant / collinear columns): the registry's contract is ValueError
        raise ValueError(f"{spec.label} failed numerically on this input ({type(error).__name__}: {error}); the data are probably degenerate (zero, constant or collinear columns)") from error
    est.method = name
    cov, check = ca.check_and_repair(est.cov, min_eigenvalue)
    est.cov = cov
    return est, check


def estimate_dataframe(returns: pd.DataFrame, method: str, annualise: bool = True, params: dict | None = None) -> pd.DataFrame:
    """The estimate as an asset-by-asset ``DataFrame`` (annualised by 252 on request): the form the platform's optimisers take. Complete cases only. Used by the Portfolio lab for ``LAB_METHODS``."""
    clean = returns.dropna(how="any")
    est, _ = estimate(method, clean.to_numpy(dtype=float), params)
    out = pd.DataFrame(est.cov, index=clean.columns, columns=clean.columns)
    return out * pc.ANN if annualise else out
