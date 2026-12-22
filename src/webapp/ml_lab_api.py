"""ML Lab expansion endpoints (MASTER_SPEC section 14): ``src/mllab`` behind strictly validated JSON bodies, built on :mod:`alpha_ml_common` (declarative request schemas, jobs for slow requests).

``GET  /api/mllab/catalog``      the S14 rows with what was reused and what is new, every analysis with its fields, limits, references with verification status, limitations
``POST /api/mllab/ablation``     ``kind``: feature_ablation, model_ablation, ladder, frontier
``POST /api/mllab/transfer``     ``kind``: cross_market, temporal, domain_adaptation, shift_detection
``POST /api/mllab/evaluation``   ``kind``: regime, economic, calibration, ensemble
``POST /api/mllab/stability``    ``kind``: features, importance, sensitivity, robustness
``POST /api/mllab/training``     ``kind``: hpo, nested, repro, champion, online, decay, continual, prospective, leakage

Sources: ``simulated`` (a seeded panel with a known truth: it shows whether a method recovers what was put in, and says nothing about any market), ``platform`` (the bundled daily prices, HISTORICAL, restricted to the
train and validation segments of the default plan: the protected test and forward segments of ML experiments are never read) and numbers typed into a request. Nothing here reads a saved ML experiment or the NVDA/MU
holdout. Requests are strictly validated, sizes are capped before anything is allocated, and slow requests run as background jobs with an honest estimate.
"""

from __future__ import annotations

from .alpha_ml_common import LabRoutes
from .ml_kinds_a import KINDS_MA
from .ml_kinds_b import KINDS_MB

ROWS = [
    ("S14.0.01", "Feature ablation", "new", "mllab.ablate.feature_ablation: refit without a group and permutation importance, HAC t and block-bootstrap intervals; duplicates and noise controls"),
    ("S14.0.02", "Model ablation", "new", "mllab.ablate.model_ablation / component_variants: one component removed at a time, paired HAC test against the full model"),
    ("S14.0.03", "Complexity frontiers", "reuse + new", "ml.complexity.RandomFeatureRidge (reused as the 'rff' family); mllab.frontier: in-sample versus out-of-sample IC, effective degrees of freedom of ridge, one-standard-error rule"),
    ("S14.0.04", "Linear versus nonlinear benchmark comparisons", "new", "mllab.ablate.benchmark_ladder: each model against the best simpler one, Holm-adjusted; linear / nonlinear / null worlds as controls"),
    ("S14.0.05", "Cross-market transfer learning", "reuse + new", "ml.transfer.run (the platform's disjoint-domain protocol, reused); mllab.shift.simulate_two_markets and cross_market"),
    ("S14.0.06", "Temporal transfer learning", "new", "mllab.shift.temporal_transfer: a frozen early fit against rolling refits across later windows"),
    ("S14.0.07", "Domain adaptation", "new", "mllab.shift.importance_weights (logistic density ratio) and coral (exact covariance match); covariate-shift and no-shift worlds"),
    ("S14.0.08", "Distribution shift detection", "reuse + new", "ml.drift.psi / ks_effective / panel_effective_n (reused); mllab.shift: BH over features, classifier two-sample test, MMD (closed form checked)"),
    ("S14.0.09", "Regime-conditioned evaluation", "reuse + new", "alphalab.signal_eval.conditional_ic (point-in-time expanding-quantile bins) on the model's out-of-sample IC; ml.regime_eval (the experiment-level declared-regime report) is NOT used"),
    ("S14.0.10", "Economic loss functions", "new", "mllab.economics.economic_scores: MSE, MAE, directional loss and net mean-variance utility with costs, side by side"),
    ("S14.0.11", "Utility-aware training", "new", "mllab.economics.train_utility: exact identity beta = OLS / (gamma sigma^2) when quadratic; cap and cost versions by L-BFGS"),
    ("S14.0.12", "Uncertainty calibration", "reuse + new", "mllab.uncertainty.interval_report: static Gaussian versus rolling conformal coverage with Wilson intervals, PIT (lab-level code; ml.calibration, the experiment-level calibration reports, is NOT used)"),
    ("S14.0.13", "Model disagreement analysis", "new", "mllab.uncertainty.disagreement: spread versus error, ensemble IC by disagreement tercile"),
    ("S14.0.14", "Ensemble diversity", "new", "mllab.uncertainty.ensemble_diversity: exact ambiguity decomposition and the equicorrelation closed form"),
    ("S14.0.15", "Feature stability", "new", "mllab.stability.feature_stability: PSI, shift, persistence, IC sign consistency by block"),
    ("S14.0.16", "Feature importance stability", "new", "mllab.stability.importance_stability (disjoint blocks: Kendall W, Jaccard) and stability_selection (Meinshausen-Buhlmann)"),
    ("S14.0.17", "Adversarial robustness", "new", "mllab.stability.linear_worst_case (closed forms) and attack_model / robustness_curve (projected-gradient attack against random noise)"),
    ("S14.0.18", "Sensitivity analysis", "reuse + new", "mllab.stability.input_sensitivity: derivative and first-order share (lab-level code; ml.sensitivity, the experiment-level neighbourhood analysis of saved experiments, is NOT used: it needs saved experiments, which the lab does not touch)"),
    ("S14.0.19", "Hyperparameter optimisation", "reuse + new", "ops.hpo.Study with its selection report (reused); the lab runs it on an early window and scores the chosen setting on later dates"),
    ("S14.0.20", "Nested temporal validation", "reuse + new", "mllab.leakage.nested_tuned_walk_forward: inner-window choice, outer block untouched (tested by rewriting its labels); lab-level code, ml.nested (the experiment-level nested validation) is NOT used"),
    ("S14.0.21", "Reproducible experiment tracking", "reuse + new", "every lab result carries a manifest (request hash, data hash when a panel was used, seed, versions) and 'repro' re-runs and compares; lab-level code, ml.registry experiment tracking is NOT used (the lab's only registry use is the prospective ledger's database)"),
    ("S14.0.22", "Champion-challenger models", "reuse + new", "mllab.online.champion_challenger: anytime-valid comparison with validation.sequential.compare_forecasters; lab-level code, ml.champion (the registry-based group-sequential champion-challenger) is NOT used"),
    ("S14.0.23", "Online learning", "new", "mllab.online: RLS (equals the batch forgetting ridge), online ridge on panels, Hedge with its regret bound"),
    ("S14.0.24", "Model decay detection", "reuse + new", "mllab.online.model_decay: CUSUM and e-detector from alphalab.monitor on the model's IC (ml.drift.performance_drift is NOT used)"),
    ("S14.0.25", "Continual learning", "new", "mllab.online.continual_linear: fine-tuning, replay, exact EWC, joint; forgetting measured"),
    ("S14.0.26", "Prospective model evaluation", "reuse + new", "ml.prospective ledger (reused); the lab commits a model's latest forecasts as 'model:<name>@<version>' and settles from prices when windows complete"),
    ("S14.0.27", "Leakage prevention and benchmarks before complex architectures", "reuse + new", "validation.leakage / ml.pit (reused for experiments); mllab.leakage audits (selection, tuning, overlap, graph, scaling) on null data with Wilson rates; ablate.benchmark_ladder runs are RECORDED (platform source) and mllab.gate makes the neural-training path (training_api.prepare, deep models) check for one: refused by default ('enforce', the owner's decision), 'flag' (warn and record) and 'off' (a recorded reason) only as explicit opt-ins"),
]
REFERENCES = {
    "gu_kelly_xiu_2020": {"ref": "Gu, S., Kelly, B. and Xiu, D. Empirical Asset Pricing via Machine Learning, Review of Financial Studies 33(5):2223-2273 (2020), doi 10.1093/rfs/hhaa009", "status": "record verified by search (abstract level); cited as the motivation for linear-versus-nonlinear comparisons; nothing of it is replicated"},
    "lopez_paz_oquab_2017": {"ref": "Lopez-Paz, D. and Oquab, M. Revisiting Classifier Two-Sample Tests, ICLR 2017, arXiv:1610.06545", "status": "record verified by search (abstract level); the cross-validated-AUC test with a permutation p-value is implemented from that description"},
    "gretton_et_al_2012": {"ref": "Gretton, A., Borgwardt, K. M., Rasch, M. J., Scholkopf, B. and Smola, A. A Kernel Two-Sample Test, JMLR 13:723-773 (2012)", "status": "record verified by search (abstract level); the unbiased MMD^2 with a Gaussian kernel is implemented and checked against a closed form derived here for two normals; the median heuristic is a convention"},
    "shimodaira_2000": {"ref": "Shimodaira, H. Improving predictive inference under covariate shift by weighting the log-likelihood function, Journal of Statistical Planning and Inference 90(2):227-244 (2000)", "status": "record verified by search (secondary descriptions; the paper's text was not opened)"},
    "sun_feng_saenko_2016": {"ref": "Sun, B., Feng, J. and Saenko, K. Return of Frustratingly Easy Domain Adaptation, AAAI 2016, pp. 2058-2065, doi 10.1609/aaai.v30i1.10306", "status": "record verified by search; CORAL implemented from the description (whiten with the source covariance, re-colour with the target's); its covariance-matching property is checked exactly"},
    "krogh_vedelsby_1995": {"ref": "Krogh, A. and Vedelsby, J. Neural Network Ensembles, Cross Validation, and Active Learning, NIPS 7 (1994 conference, published 1995), pp. 231-238", "status": "record verified by search; the full formula was not displayed by the search results: the decomposition used is the elementary algebraic identity (checked to rounding), attributed to the paper"},
    "meinshausen_buhlmann_2010": {"ref": "Meinshausen, N. and Buhlmann, P. Stability selection, J. Royal Statistical Society B 72(4):417-473 (2010), doi 10.1111/j.1467-9868.2010.00740.x", "status": "record verified by search; the subsampling scheme is implemented, the error bound is quoted from memory of the paper and its assumptions are NOT checked"},
    "goodfellow_et_al_2015": {"ref": "Goodfellow, I. J., Shlens, J. and Szegedy, C. Explaining and Harnessing Adversarial Examples, ICLR 2015, arXiv:1412.6572", "status": "record verified by search (abstract level); the linear-model closed forms are derived here (dual norm) and checked by brute force, not taken from the paper"},
    "kirkpatrick_et_al_2017": {"ref": "Kirkpatrick, J. et al. Overcoming catastrophic forgetting in neural networks, PNAS 114(13):3521-3526 (2017), doi 10.1073/pnas.1611835114", "status": "record verified by search; only the quadratic penalty idea is used, in its exact linear-Gaussian closed form with the curvature taken as X'X/n (the paper uses a diagonal Fisher on neural networks): not a replication"},
    "freund_schapire_1997": {"ref": "Freund, Y. and Schapire, R. E. A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting, J. Computer and System Sciences 55(1):119-139 (1997)", "status": "record verified by search; the regret bound ln(N)/eta + eta T/8 for losses in [0,1] is the standard Hedge result, checked here on random and adversarial sequences (the paper's exact statement was not opened)"},
    "campbell_thompson_2008": {"ref": "Campbell, J. Y. and Thompson, S. B. Review of Financial Studies 21(4):1509-1531 (2008)", "status": "record verified by search; the out-of-sample R^2 against a benchmark is the quantity used"},
    "kelly_malamud_zhou_2024": {"ref": "Kelly, B., Malamud, S. and Zhou, K. The Virtue of Complexity in Return Prediction, Journal of Finance (2024)", "status": "already in the repository (ml.complexity); reused as the 'rff' family; disputed claim, not replicated here"},
}
LIMITATIONS = [
    "Simulated panels are the only place where a method's output can be compared with a truth; a result on one says the code recovers what was put in, nothing about any market. Platform results are HISTORICAL, on a handful of bundled ETFs and 8 price features, and are restricted to the train and validation segments of the default plan: the protected test and forward segments (and the NVDA/MU final holdout) are not read.",
    "Cross-sectional rank ICs with a small universe (the bundled set has about ten assets) are noisy: check the t statistic and the number of assets before reading an IC. Rows of one date share market-wide shocks: p-values of row-level tests (KS, C2ST, MMD, PIT) are approximate and optimistic.",
    "Overlapping labels (horizon > 1) make neighbouring daily ICs dependent: HAC t statistics use horizon - 1 lags, itself approximate in short samples. Walk-forward uses a purge of `horizon` dates; no embargo beyond that.",
    "Model ablation and ablation of correlated features: refit ablation of one of two duplicates is small because the other substitutes; permutation importance is shared. Both are shown, neither is 'the' importance.",
    "A rank IC is blind to the scale of the forecast: heavy shrinkage keeps the IC and destroys the OOS R^2 and the economic scores; report both.",
    "Complexity frontiers, ladders and HPO use small models on small panels (training time capped at a few seconds per fit); a deep neural architecture is NOT trained by this lab. The ladder gate is what a complex model must pass before it is used, not a statement about any particular network. The gate is WIRED into every route that builds a neural model (mllab.gate: the ML API's experiment configuration, training_api.prepare, run_experiment): by default ('enforce', the owner's decision) a neural model without a recorded ladder run on ITS data (same horizon and forward-return target, its universe a subset of the ladder's, its dates inside the ladder's window, identical price history; a legacy record without a dataset identity does not count) is REFUSED; 'flag' (warn, record and train) and 'off' (only with a recorded reason) are explicit opt-ins, labelled in the response; an explicit QUANT_BENCHMARK_GATE=enforce is a floor no request can lower; the gate is a policy and integrity control, not a security boundary: it checks that a ladder record exists, not that the network beat it; ensemble members (in the `kind[setting=value;...]` grammar too) and nested models are covered, the model factory is a backstop for the CLI and re-runs, the gate covers the ML EXPERIMENT PATH and the backtest deep_window forecaster (same ladder rule on the backtest's prices) (the distributional networks, network GNN, deep hedging, the mathlib neural SDE, the Scenarios generators wgan_gp, factor_vae and diffusion, chronos / timesfm and the factor mlp are behind TASK-SPECIFIC benchmark policies, GET /api/ml/benchmark-policies: owner decision 1, Dec 22), a request-level mode applies to every sub-step of the request, refusals are logged, and every ML API response that builds a neural model carries its gate status; the ladder's panel uses the lab's price features, not the network's feature set, and the network is not required to win.",
    "Transfer: the cross-market result depends on two numbers (the cutoff and the evaluation start) fixed in advance; the simulated markets are linear. CORAL and importance weighting repair covariate shift only, never a changed labelling function.",
    "Stability selection's error bound is quoted with its assumptions (exchangeability, a selector no worse than random) which are not checked; the observed selection frequencies are what is reported.",
    "Continual learning here is the exact linear-Gaussian case (closed-form EWC); neural continual learning with a diagonal Fisher is not implemented.",
    "Online-learning regret bounds hold for losses in [0, 1] with immediate feedback; with a label horizon above 1 feedback is delayed and the bound is a guide.",
    "Prospective model evaluation needs elapsed time: a model fitted on bundled history for a past date is a replay and never counts; the ledger records it as such. model_created and the data and fit cutoffs are caller-supplied and cannot be proved here; the classification is conservative (a commitment written more than one business day after its decision is a replay).",
    "Leakage audits demonstrate and size the mistakes on pure-noise panels; they do not certify any platform experiment. The scaling audit measures no harm for a cross-sectional rank IC: reported as a negative result.",
    "No empirical alpha is claimed anywhere: unit tests and simulations show methods behave as designed, not that any model earns money.",
]
LIMITS = {"rows": 150000, "assets": 100, "days": 1500, "features": 12, "reps": 40, "trials": 40}


def ml_routes(app) -> LabRoutes:
    tabs = {}
    tabs.update(KINDS_MA())
    tabs.update(KINDS_MB())
    return LabRoutes(app, "mllab", "ML Lab expansion", tabs, ROWS, REFERENCES, LIMITATIONS, LIMITS)
