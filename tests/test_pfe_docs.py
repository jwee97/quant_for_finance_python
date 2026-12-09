"""docs/portfolio_engine.md quotes only numbers that come from scripts/run_portfolio_studies.py: the generated block must equal what the committed JSON renders to, the studies are seeded (a cheap one is re-run and
compared), and the statistical claims the document makes about its own studies hold in the committed run."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_portfolio_studies", ROOT / "scripts" / "run_portfolio_studies.py")
studies = importlib.util.module_from_spec(spec)
spec.loader.exec_module(studies)
DOC = (ROOT / "docs" / "portfolio_engine.md").read_text()
DATA = json.loads((ROOT / "reports" / "portfolio_studies.json").read_text())


def test_the_generated_block_of_the_document_is_what_the_committed_json_renders_to():
    a, b = DOC.index(studies.BEGIN), DOC.index(studies.END) + len(studies.END)
    assert DOC[a:b] == studies.render_tables(DATA)
    assert DATA["quick"] is False and "generated_by" in DATA


def test_the_cheap_studies_are_seeded_and_reproduce():
    assert studies.study_solver(12) == studies.study_solver(12) or json.dumps(studies.study_solver(12), sort_keys=True, default=str) == json.dumps(studies.study_solver(12), sort_keys=True, default=str)
    a = studies.study_coverage(200)
    b = studies.study_coverage(200)
    assert a == b


def test_the_claims_made_about_the_committed_run_hold():
    s = DATA["studies"]
    sol = s["solver_certification"]
    assert sol["infeasible_detected"] == sol["infeasible_confirmed_by_independent_lp"]                       # every refusal is confirmed by an independent programme
    assert sol["worst_constraint_violation"] < 1e-7 and sol["optimal_and_certified"] >= 0.99 * (sol["problems"] - sol["infeasible_detected"])
    assert sol["worst_utility_shortfall_vs_slsqp"] > -1e-7
    for lev, cov in ((k, v) for k, v in s["ellipsoid_coverage"].items() if k in ("0.8", "0.9", "0.95")):
        assert cov["wilson"][0] <= float(lev) <= cov["wilson"][1], (lev, cov)                            # nominal coverage inside the Wilson interval
    for k, v in s["multiperiod"]["by_setting"].items():
        assert v["gain"]["lo"] >= -1e-12, k                                                                # a joint plan cannot be worse than the myopic path
    wf = s["walk_forward_historical"]["results"]
    for r in wf.values():
        assert all(t["failed_decisions"] == 0 for t in r["table"].values()) and all(t["max_constraint_violation"] < 1e-6 for k, t in r["table"].items() if k not in ("hrp", "nco", "risk_parity", "inverse_vol", "equal_weight"))
        for c in r["comparisons"].values():
            assert c["p_hac_holm"] >= c["p_hac"] - 1e-12 and c["p_bootstrap_holm"] >= c["p_bootstrap"] - 1e-12                                                    # the adjustment never lowers a p-value
    assert "does not claim" in DOC and "never read" in DOC


def test_the_prose_of_section_3_matches_the_committed_numbers():
    s = DATA["studies"]
    eq = {k: v for k, v in s["estimation_loss"]["by_window"].items() if k.startswith("means_equal")}
    diff = {k: v for k, v in s["estimation_loss"]["by_window"].items() if k.startswith("means_differ")}
    for k, rows in eq.items():                                                                             # nothing to estimate: every optimiser that uses the estimated mean is worse than 1/N
        for m in ("mean_variance_sample_mu", "mean_variance_bayes_stein", "robust_box1"):
            assert rows[m]["paired_loss_minus_equal_weight"]["lo"] > 0, (k, m)
        for m in ("min_variance", "risk_parity"):
            assert rows[m]["paired_loss_minus_equal_weight"]["hi"] < 0, (k, m)
    for k, rows in diff.items():                                                                           # real mean differences: the estimated mean pays, more with a longer window
        assert rows["mean_variance_bayes_stein"]["paired_loss_minus_equal_weight"]["mean"] < 0, k
    gaps = [diff[k]["mean_variance_sample_mu"]["paired_loss_minus_equal_weight"]["mean"] for k in sorted(diff, key=lambda x: int(x.split()[-1]))]
    assert gaps[0] > gaps[1] > gaps[2]
    for r in s["walk_forward_historical"]["results"].values():
        assert not any(c["outperforms"] for c in r["comparisons"].values())                                 # nothing is shown to beat 1/N after the adjustment
        assert all(c["p_bootstrap_holm"] > 0.05 for c in r["comparisons"].values())
    assert all(v["gain"]["mean"] > 0 and v["share_gain_positive"] == 1.0 for v in s["multiperiod"]["by_setting"].values())
    reg = s["regime"]["positive_control_regimes_exist"]
    assert all(reg[m]["vol_ratio"]["hi"] >= 1.0 for m in ("mixture", "blend", "current"))                  # no significant reduction of volatility anywhere
    alpha = s["alpha_combination"]
    assert alpha["independent_errors"]["share_blue_beats_best_single"] >= 0.9 and alpha["correlated_errors_0.8"]["share_blue_beats_best_single"] <= 0.1
    assert alpha["independent_errors"]["mse_equal_weight"]["mean"] > alpha["independent_errors"]["mse_blue_walk_forward"]["mean"]


def test_the_density_study_is_reported_with_its_pooled_family_and_without_an_alpha_claim():
    d = DATA["studies"]["density_walk_forward"]
    assert set(d["table"]) == {"equal_weight", "min_variance", "distributional_t_copula", "distributional_density_vol_scaled_normal"}
    assert "Pooled family" in DOC and "p Holm, pooled family" in DOC and "not\n  evidence of alpha" in DOC
    old = DATA["studies"]["walk_forward_historical"]["results"]["zero"]["comparisons"]
    assert len(old) == 8 and all(k in d["comparisons"] for k in ("distributional_t_copula", "distributional_density_vol_scaled_normal", "min_variance"))
    from src.ml.comparison import holm
    keys = list(old) + ["distributional_t_copula", "distributional_density_vol_scaled_normal"]
    pooled = dict(zip(keys, holm([old[k]["p_bootstrap"] if k in old else d["comparisons"][k]["p_bootstrap"] for k in keys])))
    assert f"{pooled['distributional_density_vol_scaled_normal']:.3g}" in DOC and pooled["min_variance"] > 0.05                     # min variance is 'significant' in the small family and not in the pooled one
    assert d["comparisons"]["min_variance"]["p_bootstrap_holm"] < 0.05 < old["min_variance"]["p_bootstrap_holm"]
