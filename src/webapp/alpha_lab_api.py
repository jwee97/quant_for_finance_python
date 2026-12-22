"""Alpha Lab expansion endpoints (MASTER_SPEC section 13): ``src/alphalab`` (``signal_eval``, ``orthogonal``, ``interact``, ``crowding``, ``economics``, ``combine``, ``monitor``, ``discover``, ``lifecycle``,
``dashboard``) behind strictly validated JSON bodies.

``GET  /api/alphaexp/catalog``      the S13 rows with what was reused and what is new, every analysis with its fields, limits, references with verification status, limitations
``POST /api/alphaexp/ic``           ``kind``: cross_section, time_series, conditional, decay
``POST /api/alphaexp/factors``      ``kind``: orthogonalise, neutralise, marginal, redundancy, interactions, timing, crowding, bets
``POST /api/alphaexp/economics``    ``kind``: turnover, breakeven, capacity
``POST /api/alphaexp/combine``      ``kind``: combination, bayes, regime
``POST /api/alphaexp/evidence``     ``kind``: monitor, discovery, error_rates, prospective, lifecycle
``POST /api/alphaexp/dashboard``    ``kind``: compare

Sources: ``simulated`` (seeded synthetic worlds with a known truth: they show whether a method recovers what was put in and say nothing about any market), ``platform`` (the bundled daily prices, HISTORICAL,
restricted to the train and validation segments of the default plan: the protected test and forward segments are not read), ``user_file`` (numbers typed into a request). Requests are validated strictly
(booleans, strings, null and non-finite numbers are refused with a 400); sizes are capped before anything is allocated; requests the estimate puts above a few seconds run as background jobs.
"""

from __future__ import annotations

from dataclasses import replace

from .alpha_kinds_a import KINDS_A
from .alpha_kinds_data import EXTERNAL_FIELDS, EXTERNAL_KINDS
from .alpha_kinds_b import KINDS_B
from .alpha_ml_common import LabRoutes

ROWS = [
    ("S13.0.01", "Cross-sectional and time-series IC", "reuse + new", "ic.ic_series (reused); signal_eval.time_series_ic: per-asset IC over time, pooled within-asset IC, date-block bootstrap"),
    ("S13.0.02", "Rank IC", "reuse + new", "signal_eval.rank_ic_report: Spearman vs Pearson vs winsorised Pearson with HAC, and the (6/pi) asin(rho/2) link checked in the tests"),
    ("S13.0.03", "IC information ratio", "reuse + new", "ic.ic_summary (reused); signal_eval.ic_information_ratio: standard errors (iid, HAC) and a block bootstrap interval; closed form rho sqrt(N-1)/(1-rho^2) checked"),
    ("S13.0.04", "Conditional IC", "reuse + new", "ic.ic_by_regime (reused); signal_eval.conditional_ic: point-in-time expanding-quantile bins of a lagged state, regression of IC on the standardised state"),
    ("S13.0.05", "IC decay curves", "reuse + new", "ic.lagged_ic (reused); signal_eval.decay_report adds the fit and a bootstrap band"),
    ("S13.0.06", "Alpha half-life", "reuse + new", "ic.fit_decay (reused); half-life with a block-bootstrap interval; NaN for an insignificant first lag"),
    ("S13.0.07", "Factor orthogonalisation", "new", "orthogonal.orthogonalise: sequential (order matters) and symmetric (Loewdin) per date; Frobenius-closest property checked"),
    ("S13.0.08", "Factor neutralisation", "reuse + new", "factors._neutralise (OLS, reused as a check); orthogonal.neutralise: weighted least squares, group dummies, orthogonality to the exposures exact"),
    ("S13.0.09", "Marginal alpha contribution", "new", "orthogonal.marginal_sharpe: exact identity SR2(K+1) - SR2(K) = (alpha/sigma_eps)^2; leave_one_out; incremental_ic"),
    ("S13.0.10", "Alpha redundancy detection", "reuse + new", "factors.discovery (reused: clustering of signals); orthogonal.redundancy_report: VIF, clusters, effective number of signals"),
    ("S13.0.11", "Nonlinear factor interactions", "new", "interact.interaction_study (Fama-MacBeth product term, dependent double sort) and interact.friedman_h2 (model-agnostic H statistic)"),
    ("S13.0.12", "Factor timing", "new", "interact.factor_timing: walk-forward OOS R2 vs the expanding mean, Clark-West (reused), sign restriction, timing strategy net of costs"),
    ("S13.0.13", "Factor crowding", "reuse + new", "capacity.crowding_report (reused: similarity of books); crowding.comomentum (idea of Lou-Polk; NOT a replication)"),
    ("S13.0.14", "Signal breadth", "reuse + new", "breadth.effective_breadth (reused); crowding.alpha_bets for streams of alphas"),
    ("S13.0.15", "Effective independent bets", "reuse + new", "crowding.alpha_bets: K^2/sum C, participation ratio, Meucci ENB (cov_compare, reused), IR-implied number of bets"),
    ("S13.0.16", "Alpha capacity", "reuse + new", "capacity.impact_cost / capacity_curve (reused; cross-checked); economics.capacity_closed_form: break-even, net-share and profit-maximising capital in closed form"),
    ("S13.0.17", "Break-even transaction costs", "new", "economics.breakeven_cost: mean(gross)/mean(turnover), block bootstrap interval, the cost that keeps a t target, net Sharpe on a cost grid"),
    ("S13.0.18", "Alpha turnover", "reuse + new", "factors.evaluate_factor turnover (reused as a cross-check); economics.turnover_report: sqrt((1-phi)/2) closed form, position half-life"),
    ("S13.0.19", "Alpha combination", "reuse + new", "factors.combine_factors / alpha_model IC weighting (reused as baselines); combine.walk_forward_combination: equal, IC, IC-IR and optimal C^-1 rho weights, point in time"),
    ("S13.0.20", "Bayesian alpha weighting", "new", "combine.bayes_ic (empirical-Bayes normal-normal shrinkage, probability of being best), local_level_filter (Kalman, filtered only), bayes_weights"),
    ("S13.0.21", "Regime-conditioned alpha weighting", "new", "combine.regime_weights from regime-specific ICs and FILTERED probabilities; negative control in the tests"),
    ("S13.0.22", "Signal deterioration monitoring", "reuse + new", "validation.sequential.e_detector (reused); monitor.monitor_ic: Page CUSUM with simulation-calibrated threshold, Siegmund approximation compared"),
    ("S13.0.23", "Multiple-testing-adjusted alpha discovery", "reuse + new", "validation.multiple_testing and sequential e-BH (reused); discover.discover / simulate_discovery: Bonferroni, Holm, BH, BY, effective-test Sidak, Reality Check, e-BH with Wilson-interval error rates"),
    ("S13.0.24", "Prospective alpha validation", "reuse + new", "ml.prospective ledger and validation.evidence_engine.ledger_evidence (reused); lifecycle.commit_signal / settle_from_prices / prospective_evidence"),
    ("S13.0.25", "Alpha promotion and retirement criteria", "new", "lifecycle.Policy / evaluate_stage: declared thresholds, missing evidence fails, retirement overrides, hashed record"),
    ("S13.0.26", "Comparative research dashboards integrated with portfolio construction and statistical evidence", "reuse + new", "dashboard.compare_signals assembles the modules above with breadth.constrained_transfer (portfolio construction) and discover / monitor (statistical evidence)"),
]
REFERENCES = {
    "grinold_kahn": {"ref": "Grinold, R. C. and Kahn, R. N. Active Portfolio Management, 2nd ed. (2000); Advances in Active Portfolio Management (2019)", "status": "cited by the existing alphalab modules (RESEARCH_REGISTRY); the fundamental law, basic forecasting formula and transfer coefficient are implemented there; not re-read here"},
    "lou_polk_2022": {"ref": "Lou, D. and Polk, C. Comomentum: Inferring Arbitrage Activity from Return Correlations, Review of Financial Studies 35(7):3272-3302 (2022), doi 10.1093/rfs/hhab117", "status": "bibliographic record and abstract verified by search (the journal is RFS, not the Review of Asset Pricing Studies); the IDEA is implemented (average pairwise correlation of market-adjusted returns of the extreme groups); the paper's data, deciles, weekly returns and Fama-French residuals were NOT used: not a replication"},
    "haddad_kozak_santosh_2020": {"ref": "Haddad, V., Kozak, S. and Santosh, S. Factor Timing, Review of Financial Studies 33(5):1980-2018 (2020), doi 10.1093/rfs/hhaa017", "status": "record verified by search (abstract level; the published version lists a fourth author, Van Nieuwerburgh, in one index); the paper's SDF-based multi-factor method is NOT implemented: the factor-timing here is a single-factor walk-forward predictive regression"},
    "campbell_thompson_2008": {"ref": "Campbell, J. Y. and Thompson, S. B. Predicting Excess Stock Returns Out of Sample: Can Anything Beat the Historical Average?, Review of Financial Studies 21(4):1509-1531 (2008), doi 10.1093/rfs/hhm055", "status": "record verified by search (abstract level); the out-of-sample R^2 against the historical mean and the sign restriction are implemented from that description"},
    "harvey_liu_zhu_2016": {"ref": "Harvey, C. R., Liu, Y. and Zhu, H. ... and the Cross-Section of Expected Returns, Review of Financial Studies 29(1):5-68 (2016), doi 10.1093/rfs/hhv059", "status": "record verified by search (abstract level); only the rule of thumb |t| > 3 is used, as a labelled convention; their multiple-testing framework is NOT implemented"},
    "friedman_popescu_2008": {"ref": "Friedman, J. H. and Popescu, B. E. Predictive learning via rule ensembles, Annals of Applied Statistics 2(3):916-954 (2008), doi 10.1214/07-AOAS148", "status": "record verified by search; the pairwise H statistic is implemented from secondary descriptions (the paper's own equations were not opened) and checked on closed forms (additive 0, product 1, mixed 1/3)"},
    "meucci_2009": {"ref": "Meucci, A. Managing diversification, Risk (2009)", "status": "already in RESEARCH_REGISTRY (RC21; pages verified by search there, volume and issue not verified): effective number of bets reused from portfolio.cov_compare; not re-verified here"},
    "benjamini_hochberg_1995": {"ref": "Benjamini, Y. and Hochberg, Y. J. Royal Statistical Society B 57(1):289-300 (1995); Benjamini, Y. and Yekutieli, D. Annals of Statistics 29(4):1165-1188 (2001); Holm, S. Scandinavian Journal of Statistics 6:65-70 (1979); White, H. Econometrica 68(5):1097-1126 (2000)", "status": "classical procedures NOT re-verified here; the implementations are checked against statsmodels.multipletests (Holm, BH, BY) and the Reality Check is reused from validation.multiple_testing"},
    "wang_ramdas_2022": {"ref": "Wang, R. and Ramdas, A. False discovery rate control with e-values, Journal of the Royal Statistical Society B 84(3):822-852 (2022)", "status": "e-BH reused from validation.sequential (see RESEARCH_REGISTRY); not re-verified here"},
    "efron_morris_1973": {"ref": "Efron, B. and Morris, C. Stein's estimation rule and its competitors - an empirical Bayes approach, JASA 68:117-130 (1973)", "status": "classical, NOT re-verified here; the normal-normal empirical-Bayes shrinkage with a method-of-moments prior variance is the textbook form"},
    "page_1954": {"ref": "Page, E. S. Continuous inspection schemes, Biometrika 41:100-115 (1954); Siegmund, D. Sequential Analysis (1985)", "status": "classical, NOT re-verified here (also listed unverified as RG15); the CUSUM recursion is standard; the ARL approximation attributed to Siegmund is as recalled and is compared with simulation in the tests"},
}
LIMITATIONS = [
    "Simulated worlds are the only place where a method's output can be compared with a truth; a result on one says the code recovers what was put in, nothing about any market. Platform results are HISTORICAL, on a handful of bundled ETFs with a cross-section too thin for many cross-sectional statistics (check the number of assets before reading a t).",
    "Cross-sectional ICs of overlapping forward windows are dependent: t statistics here use Newey-West with horizon - 1 lags, which is itself approximate in short samples.",
    "Multiple-testing corrections cover the family tried in ONE request. They do not correct for other families, earlier looks at the same data, or earlier versions of the same signal; the platform's research log is the place to count those.",
    "The empirical-Bayes intervals ignore hyper-parameter uncertainty and under-cover (about 91.5% at nominal 95% with 15 signals in the studies).",
    "Regime-conditioned weighting is as good as the regime filter: the simulated study uses the world's TRUE filter parameters (an oracle), so its advantage is an upper bound; on platform data the regimes are quantile bins of trailing volatility.",
    "Comomentum is the idea of Lou and Polk, not a replication, on a small universe; high co-movement is not by itself evidence of crowding.",
    "Capacity rests on assumed impact coefficient and aggregate ADV (the platform holds no market-impact data); it is a hypothetical figure and moves with the square of those assumptions.",
    "Factor timing here is a single factor with one state variable; the multi-factor SDF-based timing of the literature is not implemented. Factor timing usually fails out of sample, and the studies include the negative control.",
    "Prospective validation needs elapsed time: a commitment of a signal built from bundled history is a replay and never counts. The only prospective evidence this build can hold is what is committed before outcomes are observed, from a data feed that is live; the demonstration ledger is a SIMULATION of the mechanics.",
    "The promotion policy's thresholds are conventions (defaults chosen for this platform), not theorems; they are meant to be changed deliberately and recorded.",
    "No empirical alpha is claimed anywhere: unit tests and simulations show methods behave as designed, not that any signal earns money.",
]
LIMITS = {"assets": 200, "days": 3000, "signals_per_request": 10, "reps": 80, "boot": 400}


def with_external_signal(tabs: dict) -> dict:
    """The analyses that score one named signal also accept the signal 'external' and the panel fields (a signal handed over by another workspace); the ledger and lifecycle analyses do not."""
    out = {}
    for tab, kinds in tabs.items():
        out[tab] = []
        for k in kinds:
            if k.id in EXTERNAL_KINDS and any(f.key == "signal" for f in k.fields):
                fields = [replace(f, options=list(f.options) + ["external"], help=f.help + " external: a panel handed over from another workspace (fields below)") if f.key == "signal" else f for f in k.fields] + EXTERNAL_FIELDS
                k = replace(k, fields=fields)
            out[tab].append(k)
    return out


def alpha_routes(app) -> LabRoutes:
    tabs = {}
    tabs.update(KINDS_A())
    tabs.update(KINDS_B())
    tabs = with_external_signal(tabs)
    return LabRoutes(app, "alphaexp", "Alpha Lab expansion", tabs, ROWS, REFERENCES, LIMITATIONS, LIMITS)
