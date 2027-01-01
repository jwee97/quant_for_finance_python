"""Machine-readable assumption-and-guarantee registry for the Phase II statistical methods (PHASE II P28.8.01).

Each entry states, for one method: the guarantee the THEOREM gives, the conditions that guarantee needs, what has been OBSERVED in this repository (a pointer into the simulation report, never a typed number),
the known failure modes, the regimes where the method is and is not valid, its implementation, and its references with a verification level (decision OD-17):

    unverified < bibliographic < full_text < sections_read < assumptions_checked < reproduced

``bibliographic`` means the citation was confirmed against a source by an earlier session (the requirements table marks it ``[web-verified]``); NO reference here has been read in full or reproduced, and a reference the
table marks UNVERIFIED stays ``unverified`` and is displayed as ``UNVERIFIED REFERENCE``. No citation is invented: the strings are those of ``tracking/phase_ii_requirements.csv``.

``evidence_class``: ``theorem`` (a proved finite-sample or asymptotic guarantee), ``simulation`` (support is a Monte Carlo under an assumed generator), ``empirical`` (observed on real data: none yet).
It extends ``validation.evidence_engine.all_assumptions`` (the sequential-evidence methods keep their entries there; :func:`catalogue` returns both).
"""

from __future__ import annotations

import json
from pathlib import Path

from .selection_leakage import CANNOT_DETECT as SL_CANNOT_DETECT
from .testing_frontdoor import SPECS as TESTING_SPECS

FDR_METHODS = ("bonferroni", "holm", "bh", "by", "storey", "e_bh")      # the procedures measured by study multiple_testing_front_door
LADDER = ("unverified", "bibliographic", "full_text", "sections_read", "assumptions_checked", "reproduced")
EVIDENCE_CLASSES = ("theorem", "simulation", "empirical")
FIELDS = ("method_id", "title", "theorem_guarantee", "conditions", "empirical_observation", "failure_modes", "valid_regimes", "invalid_regimes", "evidence_class", "references", "implementation", "simulation_studies")
REPORT = Path(__file__).resolve().parents[2] / "reports" / "phase2_inference_simulations.json"


def _ref(citation: str, level: str, doi: str | None = None, note: str | None = None) -> dict:
    """``source``: ``requirements_table`` (the string and its [web-verified] / UNVERIFIED flag are in tracking/phase_ii_requirements.csv) or ``crossref`` (bibliographic fields looked up on api.crossref.org on
    2026-12-23 by DOI, or by title search for the DOI shown; bibliographic only: nothing was read) or ``unlisted_unverified`` (not in the table and not found on Crossref: displayed as UNVERIFIED REFERENCE). ``level`` is never above ``bibliographic``."""
    return {"citation": citation, "verification_level": level, "label": "UNVERIFIED REFERENCE" if level == "unverified" else level, "source": "crossref" if doi else ("unlisted_unverified" if (note and level == "unverified") else "requirements_table"), "doi": doi, "note": note}


DM95 = _ref("Diebold & Mariano (1995) Comparing predictive accuracy, J. Business & Economic Statistics 13(3):253-263", "bibliographic")
HLN97 = _ref("Harvey, Leybourne & Newbold (1997) Testing the equality of prediction mean squared errors, Int. J. Forecasting 13(2):281-291", "bibliographic", "10.1016/s0169-2070(96)00719-4")
CW07 = _ref("Clark & West (2007) Approximately normal tests for equal predictive accuracy in nested models, J. Econometrics 138(1):291-311", "bibliographic", "10.2139/ssrn.874146",
            "title and authors confirmed on Crossref for the 2006 working-paper record (the DOI shown); the journal volume and pages were confirmed by the independent Wave 3 verifier, not re-checked here")
GW06 = _ref("Giacomini & White (2006) Tests of conditional predictive ability, Econometrica 74(6):1545-1578", "bibliographic")
HLN11 = _ref("Hansen, Lunde & Nason (2011) The model confidence set, Econometrica 79(2):453-497", "bibliographic")
PR94 = _ref("Politis & Romano (1994) The stationary bootstrap, JASA 89(428):1303-1313", "bibliographic")
PW04 = _ref("Politis & White (2004) Automatic block-length selection for the dependent bootstrap, Econometric Reviews 23(1):53-70", "bibliographic", "10.1081/etc-120028836",
            "the Patton-Politis-White (2009) correction, Econometric Reviews 28(4):372-375 (10.1080/07474930802459016), was also found on Crossref")
WR22 = _ref("Wang & Ramdas (2022) False discovery rate control with e-values, JRSS-B 84(3):822-852", "bibliographic")
BH95 = _ref("Benjamini & Hochberg (1995) Controlling the false discovery rate: a practical and powerful approach to multiple testing, JRSS-B 57(1):289-300", "bibliographic", "10.1111/j.2517-6161.1995.tb02031.x")
BY01 = _ref("Benjamini & Yekutieli (2001) The control of the false discovery rate in multiple testing under dependency, Annals of Statistics 29(4):1165-1188", "bibliographic", "10.1214/aos/1013699998")
HOCH88 = _ref("Hochberg (1988) A sharper Bonferroni procedure for multiple tests of significance, Biometrika 75(4):800-802", "bibliographic", "10.1093/biomet/75.4.800")
HOLM79 = _ref("Holm (1979) A simple sequentially rejective multiple test procedure, Scandinavian Journal of Statistics 6(2):65-70", "unverified", None, "the Crossref title search did not return this record: not confirmed")
ST02 = _ref("Storey (2002) A direct approach to false discovery rates, JRSS-B 64(3):479-498", "bibliographic", "10.1111/1467-9868.00346")
JM18 = _ref("Javanmard & Montanari (2018) Online rules for control of false discovery rate and false discovery exceedance, Annals of Statistics 46(2):526-554", "bibliographic", "10.1214/17-AOS1559")
XR24 = _ref("Xu & Ramdas (2024) Online multiple testing with e-values, AISTATS (PMLR 238)", "unverified", None, "e-LOND and online e-BH come from this paper; the Crossref search did not return it (conference proceedings): bibliographic details not confirmed")
RZW18 = _ref("Ramdas, Zrnic, Wainwright & Jordan (2018) SAFFRON: an adaptive algorithm for online control of the false discovery rate, ICML (PMLR 80)", "unverified", None, "not returned by the Crossref search (conference proceedings): not confirmed")
RW05 = _ref("Romano & Wolf (2005) Stepwise multiple testing as formalized data snooping, Econometrica 73(4):1237-1282", "bibliographic", "10.1111/j.1468-0262.2005.00615.x")
VW21 = _ref("Vovk & Wang (2021) E-values: calibration, combination and applications, Annals of Statistics 49(3):1736-1754", "bibliographic", "10.1214/20-AOS2020")
BC15 = _ref("Barber & Candes (2015) Controlling the false discovery rate via knockoffs, Annals of Statistics 43(5):2055-2085", "bibliographic")


def _e(method_id, title, theorem, conditions, empirical, failures, valid, invalid, cls, refs, impl, studies=()) -> dict:
    return {"method_id": method_id, "title": title, "theorem_guarantee": theorem, "conditions": conditions, "empirical_observation": empirical, "failure_modes": failures, "valid_regimes": valid,
            "invalid_regimes": invalid, "evidence_class": cls, "references": list(refs), "implementation": impl, "simulation_studies": list(studies)}


SEE = "Monte Carlo size/power/coverage with Monte Carlo standard errors: reports/phase2_inference_simulations.json (synthetic generators, 'simulation recovery under assumed generator'); none on real data."

REGISTRY: dict[str, dict] = {
    "diebold_mariano": _e("diebold_mariano", "Diebold-Mariano test of equal predictive accuracy (HAC)", "Asymptotically standard normal under equal expected loss (covariance-stationary loss differential, consistent long-run variance).",
                          ["covariance-stationary loss differential", "forecasts treated as given (known model or finite estimation window)", "long-run variance consistent at the stated lag (h - 1 for h-step forecasts)"], SEE,
                          ["over-rejects in small samples (HLN correction reduces, not removes, this)", "heavy tails (t3) distort size", "a lag below h - 1 under-estimates the variance", "nested models: undersized (use Clark-West)"],
                          "non-nested comparisons, n of a few hundred, light tails", "nested models; very short samples; expanding-window forecasts with estimated parameters of non-negligible noise", "theorem", [DM95, HLN97], "validation.dm_tests.diebold_mariano", ("dm_size_horizon", "dm_heavy_tail")),
    "harvey_leybourne_newbold": _e("harvey_leybourne_newbold", "Small-sample correction of the Diebold-Mariano statistic", "None as a theorem: a finite-sample correction of the variance bias of the DM statistic for h-step forecasts, referred to Student t(n-1).",
                                   ["rectangular kernel at lag h - 1 and the 1/n autocovariance divisor (the factor's derivation)"], SEE, ["approximate for other kernels", "not defined when n is too small for h"], "n <= 100 with horizons up to a few steps", "other kernels (approximation only), n close to 2h", "simulation", [HLN97], "validation.dm_tests.diebold_mariano(hln=True)", ("dm_size_horizon",)),
    "clark_west": _e("clark_west", "Clark-West MSPE-adjusted test for nested models", "Approximately standard normal under the null that the restricted model is the truth (the normal reference is an approximation: size is near, not exactly, nominal).",
                     ["nested models", "H0 the restricted model is the data-generating process", "rolling or recursive window with finite relative size"], SEE, ["not valid for non-nested models", "size can differ from nominal with long estimation windows"], "nested forecasting models, one-sided", "non-nested comparisons (use DM), non-nested via the adjustment alone", "simulation", [CW07], "validation.dm_tests.clark_west", ("clark_west_nested",)),
    "giacomini_white": _e("giacomini_white", "Giacomini-White test of conditional predictive ability", "chi-square(q) asymptotically for the Wald statistic of E[h_t d_t] = 0, with forecasts from a finite estimation window.",
                          ["finite (rolling or fixed) estimation window", "instruments known at the forecast origin", "mixing and moment conditions"], SEE, ["expanding windows are outside the theory (refused)", "many instruments relative to n inflate size", "collinear instruments: singular covariance"], "state-dependent accuracy with a few instruments and a few hundred observations",
                          "expanding-window forecasts, q large relative to n", "theorem", [GW06], "validation.dm_tests.giacomini_white", ("gw_size_power",)),
    "model_confidence_set": _e("model_confidence_set", "Model Confidence Set (T_R, T_max)", "Asymptotically P(M0 in MCS) >= 1 - alpha for the set M0 of best models (fixed m, n -> infinity, stationary weakly dependent loss differentials).",
                               ["stationary weakly dependent loss differentials", "fixed number of models", "valid block bootstrap"], SEE, ["finite-sample size below nominal (study mcs_size_power, 4000 replications per cell, alpha 0.10, i.i.d. chi-square(1) losses, B = 499, all-models-kept rate): T_R 0.901 / 0.9035 / 0.896 (m 2, n 100 / 250 / 500), 0.909 / 0.8985 / 0.9077 (m 3), 0.9015 / 0.893 / 0.8868 (m 5), the cell m 5, n 500 having its whole Wilson interval [0.8766, 0.8962] below 0.90; T_max 0.900 / 0.9052 / 0.9012 (m 2; at two models T_max IS T_R), 0.9175 / 0.9187 / 0.9163 (m 3), 0.957 / 0.9425 / 0.9297 (m 5; conservative); serially dependent losses (squared AR(1), rho 0.5, T_R, m 3): 0.807 / 0.8435 / 0.8658 at n 100 / 250 / 500: the guarantee does not transfer to dependent data. The T_max cell m 2, n 100 measured 0.8875 before the m = 2 fix of Wave 3h", "weak power with small n or many near-equal models", "equations implemented from the published algorithm, paper not read in full"],
                               "tens of models, a few hundred observations", "very short samples, non-stationary losses, models that differ by less than the noise", "simulation", [HLN11], "validation.model_confidence_set.model_confidence_set", ("mcs_size_power",)),
    "dependent_bootstrap": _e("dependent_bootstrap", "Moving, circular and stationary block bootstrap; subsampling", "Consistency of the bootstrap distribution of smooth functions of the mean for stationary weakly dependent data (asymptotic, no finite-sample coverage guarantee).",
                              ["stationarity", "weak dependence (mixing) and moment conditions", "block length growing slowly with n"], SEE, ["coverage below nominal at strong persistence and small n", "an iid bootstrap on dependent data under-covers (negative control)", "heavy tails / long memory break the rate"],
                              "short-memory stationary series with n of several hundred", "long memory, unit roots, heavy tails with infinite variance, structural breaks", "simulation", [PR94, PW04], "validation.dependent_resampling (delegating to probability.resampling)", ("bootstrap_coverage_ar1", "bootstrap_coverage_other")),
    "politis_white_block_length": _e("politis_white_block_length", "Automatic block-length selection (Politis-White with Patton-Politis-White correction)", "Asymptotic MSE-optimal block length; a rate result (b ~ n^(1/3)), not a coverage guarantee.", ["stationary, weakly dependent series"],
                                     "Compared with the closed-form AR(1) value in the tests (analytic).", ["noisy for short series", "flat-top lag selection can pick a short lag under strong persistence"], "n of a few hundred or more", "n < 30, non-stationary series", "theorem", [PW04], "probability.resampling.optimal_block_length", ()),
    "ljung_box_guard": _e("ljung_box_guard", "Serial-correlation guard refusing i.i.d. intervals", "None: a diagnostic. Q is asymptotically chi-square(m) under no serial correlation.", ["linear serial correlation only"], "Refuses i.i.d. intervals in the negative-control AR(1) tests.", ["no power against volatility clustering or nonlinear dependence: a pass is not evidence of independence"], "levels of returns", "volatility clustering alone", "theorem", [], "validation.dependent_resampling.require_dependence_aware", ()),
    "selection_leakage_test": _e("selection_leakage_test", "Future-scramble invariance test and structural fit-ledger audit for selection and tuning leakage",
                                 "None: a property test with an exact null. If selection/tuning/standardisation uses only rows before n_train, its output cannot change when the later rows are transformed: any change of a deterministic pipeline rejects 'uses training rows only' with type-I error 0. "
                                 "The evidential weight is in the POWER of the eight-transformation battery, which is measured only against the planted controls of this repository. 'passed' means no leak was visible to the battery, not that none exists.",
                                 ["the pipeline is deterministic given its inputs (12 calls; otherwise inconclusive)", "the output changes when the TRAINING rows are transformed (otherwise inconclusive: it ignores its data)", "at least 3 rounds (24 transformations); fewer is inconclusive, never passed",
                                  "structural audit: the pipeline routes every fit through the FitLedger"],
                                 "Measured detection and false-alarm rates with Wilson intervals for each planted control, at 1 and 3 rounds: study selection_leakage_controls (reports/phase2_inference_simulations.json). Synthetic controls only.",
                                 ["CANNOT SEE: " + "; ".join(SL_CANNOT_DETECT), "power against leaks of other forms is unknown", "a pipeline with only a discrete output that does not move with the training rows is inconclusive", "structural audit: invisible to data read by a route other than the ledger"],
                                 "any callable that maps (X, y, n_train) to a selection and settings; or a pipeline written against the FitLedger", "unseeded pipelines; pipelines that mutate inputs; label construction from future prices; overlapping labels without purge/embargo; look-ahead cross-validation inside the training window",
                                 "simulation", [], "validation.selection_leakage", ("selection_leakage_controls",)),
    "simulation_harness": _e("simulation_harness", "Deterministic Monte Carlo harness (seed per replication)", "None: infrastructure. Replication r uses SeedSequence(seed).spawn child r, so results do not depend on the number of workers.", ["generator and procedure are deterministic given their seed"],
                             "Determinism checked for 1 and 2 workers (tests).", ["Monte Carlo error: a rate over R replications has standard error sqrt(p(1-p)/R)"], "size/power/coverage studies", "none", "simulation", [], "validation.simulation_harness", ()),
}
REGISTRY["panel_interval"] = _e("panel_interval", "Cluster-robust (entity, time, two-way) interval for a panel mean",
                                "Asymptotic coverage as the number of clusters grows: CR1 cluster-robust variance of the mean with a Student t(G - 1) reference (two-way: Cameron-Gelbach-Miller V_entity + V_time - V_white, G = the smaller number of clusters).",
                                ["independence ACROSS clusters (any dependence within a cluster)", "many clusters (at least 5 are required; coverage is poor with a handful)", "two-way: independence across entities and periods jointly"],
                                "Coverage of the White, entity, time and two-way intervals under entity effects, common period shocks and AR(1) noise: study panel_interval_coverage (synthetic generator).",
                                ["the White (i.i.d.) interval under-covers when observations are clustered", "few clusters: undercoverage", "dependence across clusters (spatial, contagion beyond the period shock) is not handled", "the two-way variance estimate can be negative in small panels: it then falls back (fallback rule: the larger one-way variance, Cameron-Gelbach-Miller remedy), the reply says so (variance_adjustment) and the interval is wider than a two-way estimate would be; a zero variance (constant data) is refused, never reported as a zero-width interval"],
                                "panels with many entities and/or many periods", "fewer than 5 clusters; dependence across clusters; unbalanced panels with tiny clusters", "theorem", [], "validation.inference_report.panel_interval", ("panel_interval_coverage",))
REGISTRY["inference_report"] = _e("inference_report", "Programme report builder: every result names its inference method and lag/block/cluster", "None: a protocol check. A result without a complete inference stamp is refused.",
                                  ["each result carries inference.method and the parameter that method needs (lag: whole number >= 0, block: finite number >= 1, cluster: entity / time / two_way), a level strictly inside (0, 1) and a finite estimate", "an interval, if given, has positive width; for HAC, Diebold-Mariano, Giacomini-White, cluster and i.i.d. stamps (estimate +- critical value x se) it must contain the estimate", "an i.i.d. stamp needs a stated reason, commits to its series by digest, and build_report RE-RUNS the Ljung-Box guard on the series the result carries (30 to 20000 numbers; refused below p = 0.01, on a digest mismatch or with no series); a comparison-only i.i.d. stamp is refused as a result"], "Refusals tested (hostile stamps, results, routes); the i.i.d. guard is the Ljung-Box test (no power against volatility clustering or nonlinear dependence).",
                                  ["a stamp can be present, valid and wrong: the builder cannot check that the stated lag or block is the one the producer actually used", "percentile bootstrap and subsampling intervals need only be finite with positive width (they may legitimately not contain the estimate)", "only two producers (research.ts_forecast.comparison_report, distributional.evidence.compare_scores) are wired through the builder"], "any programme report assembled in Python or through /api/inference/report", "none", "theorem", [],
                                  "validation.inference_report.build_report", ())
# S28 / P26 rows whose code exists in the repository, and the registry entries that cover them: a test fails when a row reaches an implemented status without an entry here
ROW_COVERAGE = {"P28.3.08": ["mt_bh", "mt_by", "mt_holm", "mt_hochberg", "mt_bonferroni", "mt_storey", "mt_romano_wolf", "mt_e_bh", "mt_e_lond", "mt_knockoff_selection"], "P28.4.01": ["model_confidence_set"],
                "P28.4.02": ["giacomini_white"], "P28.4.03": ["diebold_mariano", "harvey_leybourne_newbold", "clark_west"], "P28.5.01": ["dependent_bootstrap", "politis_white_block_length"],
                "P28.5.02": ["dependent_bootstrap"], "P28.8.03": ["simulation_harness"], "P28.8.04": ["selection_leakage_test"], "P26.00.04": ["panel_interval", "inference_report", "ljung_box_guard"]}
for _m, _s in TESTING_SPECS.items():
    _refs = {"bonferroni": [], "holm": [HOLM79], "hochberg": [HOCH88], "bh": [BH95], "by": [BY01], "storey": [ST02], "e_bh": [WR22], "e_bonferroni": [VW21], "e_lond": [XR24], "online_e_bh": [XR24],
             "lord_plus_plus": [JM18], "saffron": [RZW18], "romano_wolf": [RW05], "knockoff_selection": [BC15]}.get(_m, [])
    REGISTRY[f"mt_{_m}"] = _e(f"mt_{_m}", f"Multiple testing: {_m}", f"{_s['error_rate']} control; dependence needed: {_s['dependence']}.", [_s["dependence"], "valid p-values (super-uniform under nulls)" if _s["input"] == "p" else "valid inputs of the stated kind"],
                              ("Equivalence with the delegate checked in tests; FDR / FWER and power through the front door measured in study multiple_testing_front_door (synthetic equicorrelated z-tests)." if _m in FDR_METHODS else "Equivalence with the delegate checked in tests.") if _m != "knockoff_selection" else "None: pass-through only.", [f"guarantee void in: {_s['invalid']}"], _s["valid"], _s["invalid"],
                              "simulation" if _m in ("storey", "romano_wolf") else "theorem", _refs, "validation.testing_frontdoor (" + _s["delegate"] + ")", ("multiple_testing_front_door",) if _m in FDR_METHODS else ())
REGISTRY["mt_knockoff_selection"].update({
    "title": "Externally supplied selection (pass-through; the repository has no knockoff filter)", "badge": "externally supplied selection", "guarantee_claimed": False,
    "theorem_guarantee": "None claimed or checked here. The knockoff theorem (Barber-Candes 2015) is a statement about a filter that is NOT implemented in this repository (P28.3.03 to P28.3.05 are Not started); a selection passed in is labelled, never certified.",
    "conditions": ["the caller states the design the selection was built under (design is required: an unstated design is refused)", "the selection was built by a correct knockoff filter outside this repository: not verifiable here"],
    "empirical_observation": "None: no knockoff construction, no simulation and no empirical study exists for this entry; it is a pass-through label.",
    "failure_modes": ["the front door cannot verify that the selection is a knockoff selection at all", "no FDR statement is made or checked", "serially dependent features: i.i.d. knockoffs are not valid (P28.3.05 not implemented)"],
    "evidence_class": "simulation"})        # the closest of the three allowed classes: NOT a theorem and NOT empirical; the real label is `badge`, and `guarantee_claimed` is false
REGISTRY["model_confidence_set"]["badge"] = "asymptotic only (finite-sample size below nominal)"
REGISTRY["mt_storey"]["failure_modes"].append("in the front-door simulation the false discovery rate exceeds the nominal level under strong positive equicorrelation and is slightly above it under independence (study multiple_testing_front_door): the q-values are an asymptotic, weak-dependence procedure")


def entry(method_id: str) -> dict:
    if method_id not in REGISTRY:
        raise KeyError(f"no assumption entry for {method_id!r}: every registered method needs one")
    return REGISTRY[method_id]


def simulation_report(path: Path | None = None) -> dict | None:
    p = path or REPORT
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def catalogue(with_observed: bool = True) -> dict:
    """Every entry, with ``observed`` filled from the saved simulation report (live numbers, none typed here), plus the sequential-evidence entries of ``evidence_engine.all_assumptions`` under ``sequential``."""
    rep = simulation_report() if with_observed else None
    out = []
    for e in REGISTRY.values():
        e = dict(e)
        e["observed"] = {k: rep["studies"][k]["summary"] for k in e["simulation_studies"] if rep and k in rep.get("studies", {}) and "summary" in rep["studies"][k]} if rep else {}
        out.append(e)
    try:
        from .evidence_engine import all_assumptions

        seq = {k: {"guarantee": v.get("guarantee"), "dependence": v.get("dependence"), "reference": v.get("reference")} for k, v in all_assumptions().items()}
    except Exception:                                                                    # pragma: no cover - the sequential engine is optional here
        seq = {}
    return {"methods": out, "sequential": seq, "ladder": list(LADDER), "evidence_classes": list(EVIDENCE_CLASSES), "report_available": rep is not None}
