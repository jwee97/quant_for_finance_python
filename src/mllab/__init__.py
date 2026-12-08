"""The Machine Learning Lab expansion (MASTER_SPEC section 14).

    core        panels with a known truth, the point-in-time walk-forward harness, models, scores (rank IC, HAC t, OOS R^2)
    ablate      feature ablation (refit without a group, permutation importance, bootstrap intervals), model ablation, linear versus nonlinear benchmark ladders and the gate for complex models
    frontier    complexity frontiers: in-sample versus out-of-sample skill along a complexity path, effective degrees of freedom, the one-standard-error choice
    shift       distribution-shift detection (PSI, KS, classifier two-sample test, MMD), transfer across markets and time, domain adaptation (importance weights, CORAL)
    economics   economic loss functions and utility-aware training, regime-conditioned evaluation
    uncertainty calibration of forecast intervals (coverage with Wilson intervals, conformal), model disagreement and ensemble diversity (exact ambiguity decomposition)
    stability   feature stability and feature-importance stability (Kendall W, stability selection), sensitivity, adversarial robustness (closed forms for linear models)
    online      online learning (recursive least squares with forgetting, Hedge with its regret bound), continual learning (replay, elastic weight consolidation in closed form), model decay detection
    leakage     leakage audits (scaling, tuning, feature selection, graph construction, overlapping labels) on null data, and the benchmark gate for complex architectures

Existing modules that are reused rather than rewritten: ``src.ml.splitters`` (purged walk-forward), ``src.ml.transfer`` (cross-asset transfer protocol), ``src.ml.drift`` (PSI, KS), ``src.ops.hpo`` (hyperparameter search with selection report), ``src.ml.prospective`` (the commitment ledger), ``src.alphalab.monitor`` and ``signal_eval``. NOT used, although they cover neighbouring ground at experiment level: ``ml.calibration``, ``ml.regime_eval``, ``ml.sensitivity``, ``ml.nested``, ``ml.registry`` experiment tracking, ``ml.champion``.
"""
