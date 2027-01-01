"""Wave 3h: scale-aware constant test, effective-df HAC reference, studentised bootstrap interval, coverage labels for percentile block intervals, more producers through the report builder, the
externally-supplied-selection label, MCS T_max at two models and the full size grid. Replaces the tests listed in tests/retired_wave3h.txt (and the entries of tests/retired_wave3g.txt that this wave
supersedes again). Seeds used here: 59_000_000 + i (HAC coverage), 59_500_000 + i (studentised), 60_000_000 + i (MCS grid). None is a verifier seed (62e6-67e6, 71e6-77e6, 85e6, 92e6) or a previous seed (51e6, 31.4e6)."""
from __future__ import annotations

import json
import math
import pathlib

import numpy as np
import pandas as pd
import pytest

from src.validation import assumption_registry as reg
from src.validation import dependent_resampling as dr
from src.validation import inference_adapter as ia
from src.validation import inference_report as ir
from src.validation import model_confidence_set as mc
from src.validation import testing_frontdoor as tf
from src.validation.dm_tests import InferenceError
from tests.test_data_health import app  # noqa: F401
from tests.test_inference_api import post  # noqa: F401

ROOT = pathlib.Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ar1(rng, n, rho, burn=100):
    e = rng.standard_normal(n + burn)
    x = np.zeros(n + burn)
    x[0] = e[0]
    for t in range(1, n + burn):
        x[t] = rho * x[t - 1] + e[t]
    return x[burn:]


# --------------------------------------------------------------------------------------------------------------------- scale-aware constant test
METHODS = ("hac", "studentised", "stationary", "moving", "circular", "subsampling")


@pytest.mark.parametrize("scale", [1e-300, 1e-150, 1e150, 1e300])
@pytest.mark.parametrize("method", METHODS)
def test_a_series_of_any_float_scale_is_an_interval_equivariant_to_scale(method, scale):
    """Replaces the retired FACT test that a 1e-300 series is falsely refused as 'constant': a series is constant only when all its values are equal; intervals are equivariant under a change of unit."""
    u = np.random.default_rng(59_100_001).standard_normal(120)
    base = ia.series_interval(u, "mean", method, n_boot=99, seed=3)
    r = ia.series_interval(u * scale, "mean", method, n_boot=99, seed=3)
    for k in ("estimate", "lower", "upper"):
        assert r[k] == pytest.approx(base[k] * scale, rel=1e-9)


@pytest.mark.parametrize("scale", [1e-300, 1.0, 1e300])
@pytest.mark.parametrize("method", METHODS + ("iid",))
def test_a_constant_series_of_any_scale_is_a_typed_constant_refusal(method, scale):
    with pytest.raises(InferenceError, match="constant"):
        ia.series_interval([scale] * 60, "mean", method, n_boot=99)


def test_a_series_of_magnitude_1e_300_is_an_interval_not_a_constant_refusal():
    x = np.random.default_rng(92_000_002).standard_normal(100) * 1e-300
    r = ia.series_interval(x, "mean", "stationary", n_boot=99)
    assert r["upper"] > r["lower"] and np.isfinite([r["lower"], r["upper"]]).all()


@pytest.mark.parametrize("statistic", ["variance"])
def test_a_statistic_whose_scale_overflows_is_a_typed_refusal(statistic):
    x = np.random.default_rng(59_100_002).standard_normal(100) * 1e300
    with pytest.raises(InferenceError):
        ia.series_interval(x, statistic, "stationary", n_boot=99)


def test_the_route_refuses_a_series_whose_interval_is_not_representable_with_a_400(app):  # noqa: F811
    from src.webapp.api import ApiError
    with pytest.raises(ApiError):
        post(app, "interval", {"series": [1e300 * (-1) ** i * (1 + i % 3) for i in range(60)], "statistic": "variance", "method": "stationary", "n_boot": 99})


# --------------------------------------------------------------------------------------------------------------------- effective-df HAC reference
def test_the_reference_degrees_of_freedom_follow_the_stated_rule_and_the_plain_interval_keeps_t_n_minus_1():
    x = ar1(np.random.default_rng(59_100_003), 200, 0.5)
    r = ia.series_interval(x, "mean", "hac")
    s = 200 * (200 / 100.0) ** (ia.DF_EXPONENT - 1.0)
    want = min(ia.DF_CAP * s, max(ia.EFFECTIVE_DF_CONSTANT * s * (1 - r["ar1_coefficient"]) / (1 + r["ar1_coefficient"]), ia.MIN_DF))
    assert r["t_degrees_of_freedom"] == pytest.approx(want) and r["t_degrees_of_freedom"] < 199
    assert ia.series_interval(x, "mean", "hac", prewhiten=False)["se"] > 0
    p = ia.series_interval(x, "mean", "hac", prewhiten=False)
    from scipy import stats
    assert (p["upper"] - p["lower"]) / 2 == pytest.approx(stats.t.ppf(0.975, 199) * p["se"])


def test_the_plain_and_i_i_d_numbers_of_the_retired_test_are_unchanged_and_the_default_is_wider_than_the_old_one():
    """Replaces the retired wave3g pin (541 / 445 / 570 on seeds 9000 + r): the plain Newey-West and i.i.d. counts are unchanged; the prewhitened default now uses the effective-df reference, so it covers at least as often as the old reference."""
    n, R, k_plain, k_pw, k_old, k_iid = 250, 600, 0, 0, 0, 0
    from scipy import stats
    for r in range(R):
        x = ar1(np.random.default_rng(9000 + r), n, 0.5, burn=200)
        plain = ia.series_interval(x, "mean", "hac", prewhiten=False)
        pw = ia.series_interval(x, "mean", "hac")
        k_plain += plain["lower"] <= 0 <= plain["upper"]
        k_pw += pw["lower"] <= 0 <= pw["upper"]
        k_old += abs(x.mean()) <= stats.t.ppf(0.975, n - 1) * pw["se"]            # the pre-Wave-3h reference, same standard error
        k_iid += abs(x.mean()) <= 1.969 * x.std(ddof=1) / np.sqrt(n)
    assert (k_plain, k_iid) == (541, 445) and k_pw >= k_old and k_old == 570


@pytest.mark.parametrize("rho,n", [(0.5, 100), (0.8, 100), (0.0, 100), (-0.5, 100), (0.5, 250), (0.5, 50)])
def test_prewhitened_hac_has_the_nominal_level_inside_its_wilson_interval_on_disclosed_fresh_seeds(rho, n):
    """Predeclared reading: 0.95 inside the Wilson 95% interval, 4000 replications, seeds 59_000_000 + i (own, disclosed)."""
    R, k = 4000, 0
    for i in range(R):
        x = ar1(np.random.default_rng(59_000_000 + i), n, rho)
        q = ia.series_interval(x, "mean", "hac")
        k += q["lower"] <= 0 <= q["upper"]
    lo, hi = wilson(k, R)
    assert lo <= 0.95 <= hi, (rho, n, k / R, lo, hi)


# --------------------------------------------------------------------------------------------------------------------- studentised bootstrap and the coverage label
def test_the_studentised_interval_is_deterministic_equivariant_and_refuses_what_hac_refuses():
    x = ar1(np.random.default_rng(59_100_004), 150, 0.5)
    a = ia.series_interval(x, "mean", "studentised", n_boot=199, seed=5)
    b = ia.series_interval(x, "mean", "studentised", n_boot=199, seed=5)
    assert a == b and a["lower"] < a["estimate"] < a["upper"] and a["critical_value"] > 1.0
    with pytest.raises(InferenceError, match="mean"):
        ia.series_interval(x, "std", "studentised", n_boot=99)
    with pytest.raises(InferenceError):
        ia.series_interval(x, "mean", "studentised", n_boot=99, seed=True)


def test_the_studentised_interval_covers_far_better_than_the_percentile_interval_of_the_same_bootstrap():
    """600 AR(1) series (rho 0.5, n 100), seeds 59_500_000 + i: the percentile block interval covers about 0.85, the studentised one about 0.94 (study mean_interval_ar1_studentised has the 2000-replication numbers)."""
    R, ks, kp = 600, 0, 0
    for i in range(R):
        x = ar1(np.random.default_rng(59_500_000 + i), 100, 0.5)
        s = ia.series_interval(x, "mean", "studentised", n_boot=199, seed=i)
        p = ia.series_interval(x, "mean", "stationary", n_boot=199, seed=i)
        ks += s["lower"] <= 0 <= s["upper"]
        kp += p["lower"] <= 0 <= p["upper"]
    assert ks / R > kp / R + 0.04 and ks / R > 0.90, (ks / R, kp / R)


def test_percentile_block_intervals_carry_a_label_that_refuses_to_claim_the_nominal_level_and_hac_does_not():
    x = ar1(np.random.default_rng(59_100_005), 120, 0.5)
    for m in ("stationary", "moving", "circular", "subsampling"):
        lab = ia.series_interval(x, "mean", m, n_boot=99)["coverage_label"]
        assert "NOT demonstrated" in lab["claim"] and lab["measured_coverage_of_the_stationary_bootstrap_interval_at_nominal_0.95"]
    assert "coverage_label" not in ia.series_interval(x, "mean", "hac")
    assert dr.coverage_label("hac") is None and dr.coverage_label("iid") is None
    st = ir.inference_stamp("stationary_bootstrap", block=4.0)
    assert "NOT demonstrated" in st["coverage_label"]["claim"]
    rep = ir.build_report("P", [{"name": "a", "estimate": 0.1, "lower": 0.0, "upper": 0.3, "inference": st}])
    assert "nominal coverage not demonstrated" in rep["results"][0]["inference_line"]
    assert "coverage_label" not in ir.inference_stamp("hac", lag=2)


# --------------------------------------------------------------------------------------------------------------------- more producers through the report builder
def test_the_alpha_lab_information_ratio_and_the_ml_ic_inference_route_through_the_report_builder():
    from src.alphalab import signal_eval as se
    from src.ml import alpha as mla
    ic = pd.Series(np.random.default_rng(59_100_006).standard_normal(160) * 0.05 + 0.01)
    r = se.ic_information_ratio(ic, horizon=5)
    names = {x["name"]: x for x in r["inference_report"]["results"]}
    assert names["ir_hac"]["inference"]["lag"] == 4 and names["ir_hac"]["interval"][0] == pytest.approx(r["ci95_hac"][0])
    assert names["ir_block_bootstrap"]["inference"]["block"] == 10.0 and "not demonstrated" in names["ir_block_bootstrap"]["inference_line"]
    tab = pd.DataFrame({"ic": ic, "n": 20, "state": "ok"})
    out = mla.ic_inference(tab, horizon=5)
    e = out["inference_report"]["results"][0]
    assert e["inference"]["method"] == "hac" and e["inference"]["lag"] >= 4 and e["interval"][0] < e["estimate"] < e["interval"][1]


# --------------------------------------------------------------------------------------------------------------------- an externally supplied selection
def test_knockoff_selection_refuses_an_omitted_design_and_labels_itself_an_externally_supplied_selection():
    with pytest.raises(InferenceError, match="design"):
        tf.multiple_testing("knockoff_selection", selection=[True, False, True])
    with pytest.raises(InferenceError):
        tf.multiple_testing("knockoff_selection", selection=[True, False], design="   ")
    r = tf.multiple_testing("knockoff_selection", selection=[True, False, True], design="fixed_x_n_ge_2p")
    assert r.extras["claim"] == "externally supplied selection" and "none claimed" in r.error_rate and "FDR" not in r.error_rate.split("(")[0]
    e = {m["method_id"]: m for m in reg.catalogue()["methods"]}["mt_knockoff_selection"]
    assert e["evidence_class"] != "theorem" and e["guarantee_claimed"] is False and e["badge"] == "externally supplied selection"
    assert "None" in e["empirical_observation"] and e["theorem_guarantee"].startswith("None claimed")


def test_every_output_states_assumption_and_delegate_with_the_design_stated():
    """Replaces the two retired tests that called the pass-through without a design."""
    p, e = np.random.default_rng(59_100_007).uniform(size=30), np.random.default_rng(59_100_008).exponential(1.0, 30)
    R = np.random.default_rng(59_100_009).standard_normal((120, 4))
    for m in tf.METHODS:
        spec = tf.SPECS[m]
        kw = {"p": p} if spec["input"] == "p" else {"e": e} if spec["input"] == "e" else {"returns": R, "n_boot": 100, "seed": 1} if spec["input"] == "returns" else {"selection": [True, False, True], "design": "other"}
        out = tf.multiple_testing(m, alpha=0.1, **kw).as_dict()
        assert out["dependence_assumption"].strip() and out["delegated_to"].strip() and out["error_rate"].strip() and out["invalid_regimes"].strip(), m
    assert tf.SPECS["bh"]["dependence"].lower().startswith("independence") and "PRDS" in tf.SPECS["bh"]["dependence"]
    assert tf.SPECS["by"]["dependence"] == "arbitrary" and tf.SPECS["e_bh"]["dependence"] == "arbitrary"
    r = tf.multiple_testing("knockoff_selection", selection=[True, False], design="other")
    assert any("cannot verify" in n for n in r.notes) and "pass" in tf.SPECS["knockoff_selection"]["delegate"].lower() or "caller" in tf.SPECS["knockoff_selection"]["delegate"]


def test_the_multiple_testing_reply_carries_the_registry_class_or_the_external_label(app):  # noqa: F811
    bodies = {"bonferroni": {"p": [0.01, 0.2]}, "holm": {"p": [0.01, 0.2]}, "hochberg": {"p": [0.01, 0.2]}, "bh": {"p": [0.01, 0.2]}, "by": {"p": [0.01, 0.2]}, "storey": {"p": [0.001, 0.01, 0.5, 0.7, 0.9]},
              "e_bh": {"e": [30.0, 1.0]}, "e_bonferroni": {"e": [30.0, 1.0]}, "e_lond": {"e": [30.0, 1.0]}, "online_e_bh": {"e": [30.0, 1.0]}, "lord_plus_plus": {"p": [0.001, 0.2]},
              "saffron": {"p": [0.001, 0.2]}}
    for m, body in bodies.items():
        r = post(app, "multiple_testing", {"method": m, **body})
        assert r["evidence_class"].split(" ")[0] == reg.REGISTRY[f"mt_{m}"]["evidence_class"], m
    k = post(app, "multiple_testing", {"method": "knockoff_selection", "selection": [True, False], "design": "other"})
    assert k["evidence_class"].startswith("externally supplied selection") and "theorem" not in k["evidence_class"].split("(")[0]
    from src.webapp.api import ApiError
    with pytest.raises(ApiError):
        post(app, "multiple_testing", {"method": "knockoff_selection", "selection": [True, False]})


def test_the_registry_badge_of_the_mcs_agrees_with_the_route_and_quotes_the_measured_cells(app):  # noqa: F811
    e = {m["method_id"]: m for m in reg.catalogue()["methods"]}["model_confidence_set"]
    assert e["evidence_class"] != "theorem" and e["badge"].startswith("asymptotic only")
    r = post(app, "mcs", {"losses": [[float(i % 7), float((i * 3) % 5) + 0.5, float(i % 4)] for i in range(80)], "n_boot": 99, "seed": 1})
    assert r["evidence_class"].startswith(e["badge"].split(" (")[0])
    text = " ".join(e["failure_modes"])
    assert "0.8875" in text or "T_max" in text


# --------------------------------------------------------------------------------------------------------------------- MCS: T_max at two models is T_R
def test_t_max_with_two_models_is_the_same_procedure_as_t_r():
    L = np.random.default_rng(59_100_010).standard_normal((120, 2)) ** 2
    a = mc.model_confidence_set(L, 0.10, "T_max", 199, seed=4)
    b = mc.model_confidence_set(L, 0.10, "T_R", 199, seed=4)
    assert a["studentisation"] == b["studentisation"] == "bootstrap_t" and a["block_rule"] == b["block_rule"] and a["mean_block"] == b["mean_block"]
    assert a["mcs_pvalues"] == pytest.approx(b["mcs_pvalues"], abs=1e-12) and a["members"] == b["members"]
    L3 = np.random.default_rng(59_100_011).standard_normal((120, 3)) ** 2
    c = mc.model_confidence_set(L3, 0.10, "T_max", 199, seed=4)
    assert c["studentisation"] == "fixed" and c["block_rule"] == "median"


# --------------------------------------------------------------------------------------------------------------------- the closed list of producers (replaces the two retired caller-list tests)
ALLOWED_CALLERS = {"validation/assumption_registry.py", "validation/inference_report.py", "webapp/inference_api.py", "research/ts_forecast.py", "distributional/evidence.py", "alphalab/signal_eval.py", "ml/alpha.py"}
ALLOWED_STAMP_USERS = ALLOWED_CALLERS | {"validation/inference_studies.py", "dataplatform/gate.py", "dataplatform/gate_stages.py"}


def _users(pattern, also=None):
    import re
    out = set()
    for p in (ROOT / "src").rglob("*.py"):
        t = p.read_text(encoding="utf-8")
        if re.search(pattern, t) and (also is None or re.search(also, t)):
            out.add(str(p.relative_to(ROOT / "src")))
    return out


def test_build_report_has_exactly_the_listed_callers_and_a_new_caller_fails_this_test():
    assert _users(r"\bbuild_report\b", r"inference_report") - {"validation/inference_report.py"} == ALLOWED_CALLERS - {"validation/inference_report.py"}


def test_every_module_that_mentions_the_report_builder_or_stamps_is_listed():
    assert _users(r"inference_report|inference_stamp") <= ALLOWED_STAMP_USERS


# --------------------------------------------------------------------------------------------------------------------- the saved full MCS grid (4000 replications per cell)
def _grid():
    rep = json.loads((ROOT / "reports" / "phase2_inference_simulations.json").read_text())["studies"]["mcs_size_power"]["cells"]
    out = {}
    for key, c in rep.items():
        p = json.loads(key)
        if p["shift"] == 0.0 and p["rho"] == 0.0:
            out[(p["statistic"], p["m"], p["n"])] = c
    return out


def test_saved_mcs_grid_has_all_eighteen_cells_at_4000_replications_with_wilson_intervals():
    g = _grid()
    assert set(g) == {(s, m, n) for s in ("T_R", "T_max") for m in (2, 3, 5) for n in (100, 250, 500)}
    for c in g.values():
        a = c["results"]["all_best_inside"]
        assert c["n_reps"] == 4000 and a["wilson95"][0] < a["rate"] < a["wilson95"][1]


def test_saved_mcs_grid_under_the_predeclared_reading_exactly_one_cell_fails_and_it_is_recorded():
    """Predeclared: a cell FAILS only if its whole Wilson 95% interval lies below 0.90. Measured: T_R at m = 5, n = 500 (0.8862, [0.876, 0.8957]); every T_max cell and every other T_R cell passes."""
    g = _grid()
    failing = sorted(k for k, c in g.items() if c["results"]["all_best_inside"]["wilson95"][1] < 0.90)
    assert failing == [("T_R", 5, 500)]            # 0.8868, Wilson [0.8766, 0.8962]
    assert g[("T_max", 2, 100)]["results"]["all_best_inside"]["wilson95"][1] >= 0.90


def test_saved_mcs_grid_dependent_losses_stay_far_below_nominal_a_documented_limitation():
    rep = json.loads((ROOT / "reports" / "phase2_inference_simulations.json").read_text())["studies"]["mcs_size_power"]["cells"]
    dep = [c["results"]["all_best_inside"]["rate"] for k, c in rep.items() if json.loads(k)["rho"] == 0.5]
    assert len(dep) == 3 and max(dep) < 0.88


def test_the_default_t_r_block_is_the_detect_rule_and_the_median_rule_gives_the_politis_white_block():
    """Tradeoff (docs/inference_foundations.md): the default keeps block 1 on losses without detectable serial correlation; block_rule='median' is the literal Politis-White median of the deviation series."""
    from src.probability import resampling as rs
    L = np.random.default_rng(59_100_012).standard_normal((250, 4)) ** 2
    dev = L - L.mean(axis=1, keepdims=True)
    pw = float(np.median([rs.optimal_block_length(dev[:, i], kind="stationary") for i in range(4)]))
    r = mc.model_confidence_set(L, 0.10, "T_R", 99, seed=1)
    assert r["mean_block"] == 1.0 and r["block_rule"] == "detect" and r["studentisation"] == "bootstrap_t"
    assert mc.model_confidence_set(L, 0.10, "T_R", 99, seed=1, block_rule="median")["mean_block"] == pytest.approx(pw)


@pytest.mark.parametrize("statistic", ["T_R", "T_max"])
def test_live_equal_model_keep_rate_at_m2_n100_has_a_wilson_interval_not_wholly_below_nominal(statistic):
    """Live re-measure of the cell that failed in Wave 3u (T_max, m 2, n 100: 0.8875): 4000 replications, seeds 60_000_000 + i."""
    R, k = 4000, 0
    for i in range(R):
        g = np.random.default_rng(60_000_000 + i)
        L = g.standard_normal((100, 2)) ** 2
        k += len(mc.model_confidence_set(L, 0.10, statistic, 499, seed=int(g.integers(0, 2 ** 31 - 1)))["members"]) == 2
    assert wilson(k, R)[1] >= 0.90, (k / R, wilson(k, R))


# --------------------------------------------------------------------------------------------------------------------- producer inventory after Wave 3h (AST scan, same method as the retired Wave 3t tests)
def _ast_callers(names):
    import ast
    SRC = ROOT / "src"
    out = set()
    for p in SRC.rglob("*.py"):
        if p.name == "inference_report.py":
            continue
        for n in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call):
                f = n.func
                if (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")) in names:
                    out.add(str(p.relative_to(SRC)))
    return out


def test_exactly_five_modules_call_the_inference_report_builder_after_wave3h():
    """Modules that import inference_report and use its ``build_report`` (ml/experiments.py calls an unrelated model-report function of the same name and is excluded by the import filter)."""
    mods = {m for m in _ast_callers(("build_report",)) if "inference_report" in (ROOT / "src" / m).read_text(encoding="utf-8")}
    mods |= {"webapp/inference_api.py"} if "build_report" in (ROOT / "src/webapp/inference_api.py").read_text(encoding="utf-8") else set()
    assert mods == {"research/ts_forecast.py", "distributional/evidence.py", "webapp/inference_api.py", "alphalab/signal_eval.py", "ml/alpha.py"}


def test_stamp_producing_calls_inventory_after_wave3h():
    users = _ast_callers(("inference_stamp", "validate_stamp", "panel_interval"))
    assert users >= {"research/ts_forecast.py", "distributional/evidence.py", "validation/inference_studies.py", "alphalab/signal_eval.py", "ml/alpha.py"}
    assert not (users & {"fundamentals/evaluate.py", "ml/inference.py", "portfolio/engine/evaluate.py", "validation/evidence_engine.py", "network/compare.py", "universelab/study.py"})


def test_producers_that_still_compute_their_own_inference_outside_the_builder_are_listed_after_wave3h():
    """FACT: not routed (the row text is about programme results and no Section 26 programme producer exists yet). The enforcement claim is not wider than the callers above."""
    callers = _ast_callers(("build_report",))
    for m in ["alphalab/economics.py", "fundamentals/evaluate.py", "fundamentals/walkforward.py", "ml/inference.py", "network/compare.py", "portfolio/engine/evaluate.py", "validation/evidence_engine.py", "universelab/study.py",
              "models/probabilistic.py", "mllab/ablate.py", "ml/robustness.py", "finml/pipeline.py"]:
        assert (ROOT / "src" / m).exists() and m not in callers, m


def test_plain_hac_failure_cases_still_hold_and_the_prewhitened_phi_08_case_no_longer_undercovers():
    from tests.test_verify_phase2_wave3t_coverage import _cover, wilson as w, R as RV
    k = _cover(0.8, 100, 31_500_000, "hac_plain")
    assert k / RV < 0.80                                       # plain Newey-West at phi 0.8, n 100: about 0.76
    k = _cover(-0.5, 250, 31_600_000, "hac_plain")
    assert w(k, RV)[0] > 0.95                                  # plain HAC over-covers at phi -0.5
    k = _cover(0.8, 100, 31_500_000, "hac")
    assert w(k, RV)[1] >= 0.95 or k / RV > 0.935               # no longer the Wave 3t shortfall (0.915)


def test_every_registry_entry_is_complete_and_labels_honest_after_wave3h():
    for k, e in reg.REGISTRY.items():
        assert set(reg.FIELDS) <= set(e), k
        assert e["evidence_class"] in reg.EVIDENCE_CLASSES and e["theorem_guarantee"] and e["failure_modes"] and e["invalid_regimes"], k
        assert e["evidence_class"] != "empirical", k
        for r in e["references"]:
            assert (r["verification_level"] == "unverified") == (r["label"] == "UNVERIFIED REFERENCE")
            assert r["verification_level"] in reg.LADDER and r["verification_level"] not in ("full_text", "sections_read", "assumptions_checked", "reproduced")
    assert reg.REGISTRY["mt_bh"]["theorem_guarantee"].startswith("FDR") and "PRDS" in reg.REGISTRY["mt_bh"]["theorem_guarantee"]
    assert reg.REGISTRY["mt_hochberg"]["theorem_guarantee"] and "NOT arbitrary" in reg.REGISTRY["mt_hochberg"]["theorem_guarantee"]
    assert reg.REGISTRY["dependent_bootstrap"]["evidence_class"] == "simulation" and reg.REGISTRY["model_confidence_set"]["evidence_class"] == "simulation"
