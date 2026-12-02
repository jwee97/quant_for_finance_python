#!/usr/bin/env python
"""Seed ``tracking/requirements.csv`` from the Phase 0 audit and from verified work. Idempotent; keeps rows' other columns.

Two kinds of mapping:
* ``EXISTING``  capabilities found by reading symbol names and module docstrings: status *Existing — unverified* (the code exists; it has NOT been checked against this specification's acceptance criteria).
* ``VERIFIED``  work done in this assignment with its tests and the command that produced the evidence.
Everything else stays *Not started*. A row is matched by section and a regular expression on its text, so renumbering a bullet does not move a status to another requirement.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tracker as T  # noqa: E402

AUDIT_NOTE = "audit by symbol/docstring inspection only; not checked against this specification's acceptance criteria"

# (section prefix, regex on the requirement text, files, extra limitation)
EXISTING = [
    ("S05", r"^Point-in-time data snapshots", "src/ml/pit.py, src/fundamentals/pitstore.py", "PIT exists for ML features and fundamentals; no general DataSnapshot contract"),
    ("S05", r"^Observation timestamps and availability timestamps", "src/ml/pit.py, src/fundamentals/pitstore.py", ""),
    ("S05", r"^Data provenance and lineage", "src/ml/provenance.py, src/assets/provenance.py", ""),
    ("S05", r"^Exchange calendars", "src/instruments/calendars.py", ""),
    ("S07", r"^Rolling factor residualisation", "src/signals/pca_strategy.py", "PCA residuals only"),
    ("S07", r"^Graphical lasso", "src/riskengine/covariance.py", "a covariance estimator (graphical_lasso_covariance), not a network signal"),
    ("S08", r"^Linear covariance shrinkage", "src/portfolio/covariance.py", ""),
    ("S08", r"^Random matrix theory denoising", "src/portfolio/covariance.py, src/riskengine/covariance.py", "pca_denoised_covariance and detoning; eigenvalue cleaning by a Marchenko-Pastur edge not confirmed"),
    ("S08", r"^Dynamic conditional correlation GARCH", "src/portfolio/dynamic_covariance.py", ""),
    ("S08", r"^Sparse precision matrices", "src/riskengine/covariance.py", ""),
    ("S08", r"^Validate positive semidefiniteness", "src/portfolio/covariance.py", "is_positive_definite, nearest_positive_definite, condition_number"),
    ("S08", r"^Tail dependence and dynamic copulas", "src/probability/copulas.py", "static copulas and empirical tail dependence; no dynamic copula"),
    ("S09", r"^Bayesian online changepoint detection", "src/models/regimes.py, src/framework/regimes.py", "bocpd and BOCPDDetector exist; fidelity to Adams and MacKay unverified"),
    ("S09", r"^Strictly distinguish real-time filtered", "src/models/regimes.py", "forward_filter, backward_smooth and walk_forward_hmm exist; the separation is not enforced by an API contract"),
    ("S10", r"^Adaptive conformal prediction", "src/ml/calibration.py", "adaptive_conformal"),
    ("S10", r"^Time-series-aware conformal methods", "src/ml/calibration.py", "rolling_split_conformal"),
    ("S10", r"^Evaluate with CRPS", "src/forecast/scoring.py", "crps, pinball, pit, interval_hits exist; energy score not confirmed"),
    ("S12", r"^Portfolio liquidation horizon estimation", "src/algo/liquidation.py", "liquidation_horizon"),
    ("S13", r"^Cross-sectional and time-series IC", "src/alphalab/ic.py", ""),
    ("S13", r"^IC decay curves", "src/alphalab/ic.py", "lagged_ic, fit_decay"),
    ("S13", r"^Alpha half-life", "src/alphalab/ic.py", "fit_decay"),
    ("S13", r"^Conditional IC", "src/alphalab/ic.py", "ic_by_regime"),
    ("S13", r"^Signal breadth", "src/alphalab/breadth.py", ""),
    ("S13", r"^Effective independent bets", "src/alphalab/breadth.py", "effective_breadth"),
    ("S13", r"^Alpha capacity", "src/alphalab/capacity.py", ""),
    ("S13", r"^Factor crowding", "src/alphalab/capacity.py", "crowding_report"),
    ("S14", r"^Distribution shift detection", "src/ml/drift.py", "psi, ks, feature_drift, performance_drift"),
    ("S14", r"^Champion-challenger models", "src/ml/champion.py", "group-sequential alpha spending on a predeclared schedule of looks: complementary to the anytime-valid engine"),
    ("S14", r"^Model decay detection", "src/ml/drift.py", "performance_drift"),
    ("S14", r"^Prospective model evaluation", "src/ml/prospective.py", "commitment/settlement ledger"),
    ("S14", r"^Reproducible experiment tracking", "src/ml/registry.py", ""),
    ("S14", r"^Nested temporal validation", "src/ml/nested.py", ""),
    ("S14", r"^Hyperparameter optimisation", "src/ops/hpo.py", ""),
    ("S14", r"^Sensitivity analysis", "src/ml/sensitivity.py", ""),
    ("S15", r"^XBRL and iXBRL", "src/fundamentals/importer/xbrl.py", "earlier sessions; not re-audited here"),
    ("S15", r"^Historical restatements", "src/fundamentals/store.py", "earlier sessions; not re-audited here"),
    ("S15", r"^Manual filing ingestion", "src/fundamentals/manual.py", "earlier sessions; not re-audited here"),
    ("S15", r"^Filing publication timestamps", "src/fundamentals/pitstore.py", "earlier sessions; not re-audited here"),
    ("S16", r"^Arbitrage-constrained SVI", "src/derivatives/surface.py", "svi_butterfly_density, fit_svi_slice"),
    ("S16", r"^SSVI", "src/derivatives/surface.py", "fit_ssvi, ssvi_arbitrage_free"),
    ("S16", r"^Local volatility", "src/derivatives/surface.py", ""),
    ("S16", r"^Stochastic volatility", "src/derivatives/pricing.py, src/derivatives/levy.py", "Heston"),
    ("S16", r"^Risk-neutral density extraction", "src/derivatives/surface.py", ""),
    ("S16", r"^Model-free implied variance", "src/derivatives/surface.py", "variance_swap_strike, vix_style_index"),
    ("S16", r"^Deep hedging", "src/derivatives/deep_hedging.py", ""),
    ("S17", r"^Stochastic differential equations", "src/probability/montecarlo.py", "simulators for GBM, OU, Merton, GARCH"),
    ("S17", r"^Stochastic filtering", "src/econometrics/statespace.py", "Kalman filter and smoother"),
    ("S17", r"^Lévy processes", "src/derivatives/levy.py", "Merton, Kou, VG, NIG"),
    ("S17", r"^Jump diffusions", "src/derivatives/levy.py", "Merton, Kou"),
    ("S17", r"^Sinkhorn algorithms", "src/control/schrodinger.py", "sinkhorn for a Schrödinger bridge"),
    ("S17", r"^Distributionally robust optimisation", "src/ml/dro.py, src/portfolio/robust_wasserstein.py", ""),
    ("S17", r"^Bayesian model averaging", "src/ml/bma.py", ""),
    ("S17", r"^Hierarchical Bayesian models", "src/portfolio/hierarchical_bayes.py", ""),
    ("S17", r"^Hamilton-Jacobi-Bellman methods", "src/control/hjb.py", ""),
    ("S17", r"^Pontryagin methods", "src/control/pontryagin.py", ""),
    ("S17", r"^Peaks over threshold", "src/probability/evt.py", ""),
    ("S17", r"^Double/debiased machine learning", "src/causal/estimators.py", "dml_plr"),
    ("S17", r"^Cross-fitting", "src/causal/estimators.py", "cross_fit_residuals"),
    ("S18", r"^Mean-variance optimisation", "src/portfolio/mean_variance.py", ""),
    ("S18", r"^Black-Litterman", "src/portfolio/black_litterman.py", ""),
    ("S18", r"^Bayesian allocation", "src/portfolio/bayesian.py", ""),
    ("S18", r"^Hierarchical Risk Parity", "src/portfolio/hierarchical.py", ""),
    ("S18", r"^Risk parity", "src/portfolio/risk_parity.py", ""),
    ("S18", r"^CVaR optimisation", "src/equity/cvar_portfolio.py, src/risk/cvar.py", ""),
    ("S18", r"^Distributionally robust allocation", "src/portfolio/robust_wasserstein.py, src/ml/dro.py, src/ml/portfolio_alloc.py", "ML allocation round, this repository"),
    ("S18", r"^Marginal contribution to risk", "src/risk/contributions.py", ""),
    ("S18", r"^Transaction-cost-aware allocation", "src/ml/portfolio_alloc.py", ""),
    ("S18", r"^Turnover constraints", "src/ml/portfolio_alloc.py", ""),
    ("S18", r"^Leverage constraints", "src/ml/portfolio_alloc.py", ""),
]

SEQ_FILES = "src/validation/sequential.py, src/validation/sequential_sim.py, src/validation/evidence_engine.py, src/webapp/sequential_api.py, src/webapp/static/evidence_sequential.js"
SEQ_TESTS = "tests/test_sequential_evidence.py, tests/test_sequential_evidence_api.py, tests/test_evidence_engine_cpcv.py, tests/test_webapp_sequential_evidence_browser.py"
SEQ_EVID = ("pytest tests/test_sequential_evidence.py tests/test_sequential_evidence_api.py tests/test_evidence_engine_cpcv.py tests/test_webapp_sequential_evidence_browser.py: 68 passed (39 unit/simulation, 15 API, 7 CPCV/permutation, 7 browser); "
            "reports/sequential_simulations.json (seed 2026); docs/sequential_evidence.md")
YES = {"backend": "yes", "api": "yes", "ui": "yes", "unit_test": "yes", "integration_test": "yes", "numerical": "yes", "empirical": "n/a", "docs": "yes"}

# (regex on the S06 text, extra limitation). Empirical validation is n/a: these are statistical procedures verified against their guarantees by simulation, not claims about markets.
VERIFIED_S06 = [
    (r"^E-values", "e-values from p-values use a calibrator (weak); evidence collected as e-values is stronger"),
    (r"^E-processes", ""),
    (r"^Test martingales and supermartingales", "betting capital processes; null is conditional and observations must be bounded"),
    (r"^Anytime-valid hypothesis testing", "bounded observations and a conditional-mean null; fails when the conditional mean differs from the null (AR(1) simulation shows 21.7% false rejection)"),
    (r"^Confidence sequences", "bounded (betting) or sub-Gaussian (normal mixture) observations; covers the average conditional mean"),
    (r"^Sequential probability ratio tests", "simple-vs-simple Gaussian, known sigma, independence"),
    (r"^Mixture betting strategies", ""),
    (r"^Sequential mean and risk-adjusted return inference", "mean via betting CS; risk-adjusted via the conservative Sharpe composition"),
    (r"^Sequential Sharpe ratio inference", "no exact anytime-valid Sharpe interval exists without more assumptions; the composed bound is conservative and per period"),
    (r"^Online false discovery rate control", "LORD++/SAFFRON need independent p-values; e-LOND is valid under dependence but conservative"),
    (r"^LORD and SAFFRON", "independence assumed; SAFFRON FDR 0.082 (s.e. 0.013) at alpha 0.1 under correlation 0.5"),
    (r"^E-value-based multiple testing", ""),
    (r"^Sequential forecast comparison", "needs a declared bound on the loss difference"),
    (r"^Sequential VaR and Expected Shortfall backtesting", "ES test is conditional on the VaR forecast being correct; the ES construction is derived here, not claimed equal to the published e-statistics; clustering power is limited when breaches are rare"),
    (r"^Alpha deterioration monitoring", "run-length guarantee is approximate when the reference level is estimated from the same series"),
    (r"^Optional stopping robustness", "demonstrated by simulation on synthetic data"),
    (r"^Prospective model evidence accumulation", "only prospective (not replayed) commitments, thinned to non-overlapping horizons; no real prospective ledger exists in this repository yet, so the verification used simulated commitments"),
    (r"^Document dependence, boundedness", ""),
    (r"^Simulations of Type I error", "synthetic data only"),
]


def main() -> None:
    rows = T.read_rows()
    n_exist = n_ver = 0
    for rid, r in rows.items():
        sec = rid.split(".")[0]
        text = r["text"]
        for s, rx, files, lim in EXISTING:
            if sec == s and re.search(rx, text) and r["status"] in ("Not started", "Existing — unverified"):
                r.update(status="Existing — unverified", files=files, backend="yes", limitations=(lim + "; " if lim else "") + AUDIT_NOTE)
                n_exist += 1
                break
        if sec == "S06":
            if r["status"] in ("Verified", "Failed verification"):                      # an independent verdict is never overwritten by the seed
                continue
            for rx, lim in VERIFIED_S06:
                if re.search(rx, text):
                    r.update(status="Implemented — unverified", files=SEQ_FILES, tests=SEQ_TESTS, evidence=SEQ_EVID, limitations=lim, references="see RESEARCH_REGISTRY.md R1-R12", **YES)
                    n_ver += 1
                    break
    # the integration bullet: all of White, SPA, PBO, DSR, CPCV, permutation, block bootstrap (inside White/SPA), BH and the prospective ledger now run next to the e-values
    for rid, r in rows.items():
        if rid.startswith("S06") and r["text"].startswith("Integration with White") and r["status"] not in ("Verified", "Failed verification"):
            r.update(status="Implemented — unverified", files=SEQ_FILES, tests=SEQ_TESTS, evidence=SEQ_EVID, **YES,
                     limitations="the prospective ledger path was exercised with simulated commitments only; block bootstrap is used inside the Reality Check/SPA, not as a separate procedure")
        if rid.startswith("S22"):
            if r["text"].startswith("Statistical Evidence Lab"):
                r.update(status="In progress", files="src/webapp/static/evidence_sequential.js, src/webapp/sequential_api.py", tests="tests/test_webapp_sequential_evidence_browser.py", backend="yes", api="yes", ui="yes", unit_test="yes", integration_test="yes", numerical="n/a",
                         empirical="n/a", docs="yes", evidence="7 browser tests pass", limitations="covers the sequential evidence of section 6 only; the lab does not yet host the other statistical tools of the specification")
            if r["text"].startswith("Interactive time-series charts"):
                r["limitations"] = "sequential evidence charts exist (e-process, confidence band); the other chart families are tracked in their own labs"
    T.write_rows(rows)
    print(f"{n_exist} existing-unverified, {n_ver} verified")


if __name__ == "__main__":
    main()
