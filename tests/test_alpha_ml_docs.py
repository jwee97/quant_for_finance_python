"""The numbers quoted in docs/alpha_ml_lab.md are the numbers the committed script produced: the block between the markers is regenerated from reports/alpha_ml_studies.json and compared, quick studies are re-run
(seeded) and compared with the committed JSON, and the committed results satisfy the statements the document makes (closed forms, honest negatives)."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT))
    spec.loader.exec_module(mod)
    return mod


def _res():
    return json.loads((ROOT / "reports" / "alpha_ml_studies.json").read_text())


def test_the_numbers_block_of_the_document_is_generated_from_the_committed_json():
    doc_mod = _load("alpha_ml_studies_doc")
    doc = (ROOT / "docs" / "alpha_ml_lab.md").read_text()
    m = re.search(r"<!-- numbers:begin -->\n(.*?)\n<!-- numbers:end -->", doc, re.S)
    assert m and m.group(1).strip() == doc_mod.markdown(_res()).strip()
    assert set(_res()["studies"]) >= {"a_ic", "a_decay", "a_marginal", "a_economics", "a_combination", "a_bayes", "a_regime", "a_monitor", "a_discovery", "a_timing", "a_crowding_interactions", "m_ladder", "m_ablation_frontier",
                                      "m_shift_transfer", "m_uncertainty_ensemble", "m_stability_robustness", "m_online_economics", "m_leakage", "platform"}


def test_the_quick_studies_reproduce_the_committed_json():
    mod = _load("run_alpha_ml_studies")
    res = _res()
    for name in ("a_ic", "a_marginal", "a_economics", "a_bayes", "m_ablation_frontier"):
        fn = getattr(mod, name)
        got = json.loads(json.dumps(mod.r(fn(res["seed"])), default=str))
        assert got == res["studies"][name]["result"], name


def test_the_committed_results_agree_with_the_closed_forms_and_report_the_honest_negatives():
    s = {k: v["result"] for k, v in _res()["studies"].items()}
    a = s["a_ic"]
    assert abs(a["mean_pearson_ic"] - a["population_pearson_ic"]) < 0.003 and abs(a["mean_spearman_ic"] - a["population_spearman_ic"]) < 0.003 and abs(a["ic_ir_measured"] / a["ic_ir_closed_form"] - 1) < 0.03
    assert s["a_marginal"]["max_identity_gap_over_40_draws"] < 1e-9 and s["a_marginal"]["false_positive_rate_alpha_zero_at_5pct"]["wilson95"][0] < 0.05 < s["a_marginal"]["false_positive_rate_alpha_zero_at_5pct"]["wilson95"][1]
    for k, v in s["a_economics"].items():
        if k.startswith("phi"):
            assert abs(v["measured"] / v["closed_form_one_way_turnover"] - 1) < 0.02
    assert s["a_economics"]["capacity"]["relative_error"] < 1e-6
    c = s["a_combination"]["mean_oos_ic"]
    assert c["optimal"] >= max(c["equal"], c["ic"], c["icir"]) - 1e-9 and abs(c["optimal"] - s["a_combination"]["population_ic_of_optimal"]) < 0.01
    b = s["a_bayes"]
    assert b["mse_ratio_eb_over_raw"] < 0.9 and b["nominal_95_interval_coverage"]["rate"] < 0.95                    # the shrinkage helps and the interval is too narrow: both reported
    d = s["a_discovery"]
    assert d["all_null_30_signals"]["unadjusted_significant"]["fwer"]["rate"] > 0.6 and d["all_null_30_signals"]["holm"]["fwer"]["wilson95"][0] < 0.05
    assert d["5_real_of_30_ic_0.04"]["ebh"]["power"] <= d["5_real_of_30_ic_0.04"]["bh"]["power"]
    assert s["a_timing"]["no_predictability_80_worlds"]["mean_oos_r2"] < 0 and s["a_timing"]["planted_b_0.15"]["clark_west_p"] < 0.01
    m = s["m_ladder"]
    assert m["linear"]["ridge"]["earns_complexity"] and not m["linear"]["gbm"]["earns_complexity"] and not m["linear"]["forest"]["earns_complexity"]
    assert any(m["nonlinear"][k]["earns_complexity"] for k in ("forest", "gbm")) and m["nonlinear"]["ridge"]["ic"] < 0.05
    sh = s["m_shift_transfer"]
    assert abs(sh["mmd_closed_form"]["mean_unbiased_estimate_30_draws"] / sh["mmd_closed_form"]["closed_form"] - 1) < 0.1
    assert sh["cross_market_short_target_history"]["-0.9"]["verdict"] == "negative_transfer"
    da = sh["domain_adaptation_target_mse"]
    assert da["covariate_shift"]["mse_importance"] < 0.5 * da["covariate_shift"]["mse_unadapted"] and abs(da["no_shift"]["mse_importance"] / da["no_shift"]["mse_unadapted"] - 1) < 0.01
    lk = s["m_leakage"]
    assert all(lk[k]["leaky"]["share_significant"]["rate"] > lk[k]["honest"]["share_significant"]["rate"] + 0.15 for k in ("selection", "tuning", "overlap", "graph"))
    assert abs(lk["scaling"]["leaky"]["mean_ic"] - lk["scaling"]["honest"]["mean_ic"]) < 0.01                       # the scaling audit finds no harm: a negative result, reported
    ue = s["m_uncertainty_ensemble"]
    assert ue["coverage_after_2.5x_volatility_shock_last_block"]["static_gaussian"] < 0.6 < ue["coverage_after_2.5x_volatility_shock_last_block"]["rolling_conformal"]
    assert all(v["ambiguity_identity_gap"] < 1e-12 for v in ue["equicorrelated_ensemble_5_members"].values())
    assert s["platform"]["n_assets"] >= 5 and "protected test segment starts" in s["platform"]["description"]
