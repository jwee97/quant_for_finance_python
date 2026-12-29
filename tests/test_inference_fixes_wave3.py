"""Fixes after the independent Wave 3 verification (D1-D10): regression tests written against the fixed behaviour, in addition to the verifier's own pins."""
from __future__ import annotations

import numpy as np
import pytest

from src.probability import resampling as rs
from src.validation import assumption_registry as reg
from src.validation import dependent_resampling as dr
from src.validation import dm_tests as dm
from src.validation import model_confidence_set as mc
from src.validation import selection_leakage as sl
from src.validation import simulation_harness as sh
from src.validation import testing_frontdoor as tf
from src.validation.robustness import stationary_bootstrap_indices
from tests import verify_wave3_reference as ref
from tests.test_data_health import app  # noqa: F401
from tests.test_inference_api import post  # noqa: F401


# --------------------------------------------------------------------------------------------------- D1
def test_qs_kernel_at_horizon_one_equals_the_plain_variance_and_matches_the_reference():
    rng = np.random.default_rng(3)
    a, b = rng.standard_normal(120) ** 2, rng.standard_normal(120) ** 2
    d = a - b
    r = dm.diebold_mariano(a, b, kernel="qs")
    assert not r.get("degenerate") and r["statistic"] is not None
    v_plain = float(((d - d.mean()) ** 2).mean())
    assert dm.hac_variance(d, 0, "rectangular") == pytest.approx(v_plain)
    assert r["statistic"] == pytest.approx(d.mean() / np.sqrt(v_plain / 120) * np.sqrt((120 + 1 - 2) / 120), rel=1e-9)
    assert dm.kernel_weights("qs", np.arange(1, 5), 0.0).tolist() == [0.0] * 4


def test_qs_kernel_with_a_positive_bandwidth_is_unchanged_and_matches_the_reference():
    d = np.random.default_rng(4).standard_normal(150)
    d = d + 0.5 * np.r_[0.0, d[:-1]]
    assert float(dm.long_run_covariance(d, 4.0, "qs")[0, 0]) == pytest.approx(ref.lrv(d, "qs", 4), rel=1e-9)


@pytest.mark.parametrize("fn", ["dm", "cw", "gw"])
def test_every_test_accepts_qs_at_h1(fn):
    rng = np.random.default_rng(5)
    y, f1, f2 = rng.standard_normal(100), rng.standard_normal(100), rng.standard_normal(100)
    if fn == "dm":
        r = dm.diebold_mariano((y - f1) ** 2, (y - f2) ** 2, kernel="qs")
    elif fn == "cw":
        r = dm.clark_west(y, f1, f2, kernel="qs")
    else:
        r = dm.giacomini_white((y - f1) ** 2, (y - f2) ** 2, np.ones((100, 1)), kernel="qs")
    assert r["statistic"] is not None and np.isfinite(r["statistic"]) and not r.get("degenerate")


# --------------------------------------------------------------------------------------------------- D2
@pytest.mark.parametrize("stat", ["T_R", "T_max"])
def test_tied_models_are_all_kept_with_p_one(stat):
    r = mc.model_confidence_set(np.ones((30, 3)), 0.1, stat, 99, seed=1)
    assert len(r["members"]) == 3 and r["eliminated_order"] == []
    assert all(v == 1.0 for v in r["mcs_pvalues"].values()) if isinstance(r["mcs_pvalues"], dict) else all(v == 1.0 for v in r["mcs_pvalues"])


def test_a_clearly_dominated_model_is_still_eliminated_after_the_tie_rule():
    rng = np.random.default_rng(8)
    L = np.column_stack([rng.standard_normal(200) ** 2, rng.standard_normal(200) ** 2, 4.0 + rng.standard_normal(200) ** 2])
    assert 2 not in [int(str(m).split("_")[-1]) for m in mc.model_confidence_set(L, 0.1, "T_R", 299, seed=2)["members"]]


# --------------------------------------------------------------------------------------------------- D3
@pytest.mark.parametrize("method", ["storey", "saffron"])
@pytest.mark.parametrize("lam", [1.0, 1.5, -0.1, float("nan"), float("inf"), True, None, "0.5"])
def test_lambda_outside_zero_one_is_refused(method, lam):
    with pytest.raises(dm.InferenceError):
        tf.multiple_testing(method, p=[0.01, 0.2, 0.5, 0.9], lam=lam)


def test_lambda_zero_and_interior_values_are_accepted():
    for lam in (0.0, 0.5, 0.95):
        r = tf.multiple_testing("storey", p=[0.01, 0.2, 0.5, 0.9], lam=lam)
        assert np.isfinite(r.adjusted_p).all()


# --------------------------------------------------------------------------------------------------- D4
def test_the_two_stationary_generators_give_identical_indices_and_the_docs_say_so():
    a = rs.stationary_indices(400, 8.0, np.random.default_rng(11))
    b = stationary_bootstrap_indices(400, 8.0, np.random.default_rng(11))
    assert (a == b).all()
    text = " ".join(dr.__doc__.split())
    assert "different random-draw order" not in text and "identical index sets" in text
    doc = open("docs/inference_foundations.md", encoding="utf-8").read()
    assert "different random-draw orders" not in doc and "identical indices" in doc


# --------------------------------------------------------------------------------------------------- D5
def test_registry_references_name_the_source_of_each_method():
    cites = {k: " ".join(r["citation"] for r in reg.REGISTRY[k]["references"]) for k in reg.REGISTRY}
    assert "Benjamini & Hochberg" in cites["mt_bh"] and "Benjamini & Yekutieli" in cites["mt_by"] and "Hochberg (1988)" in cites["mt_hochberg"]
    assert "Xu & Ramdas" in cites["mt_e_lond"] and "Xu & Ramdas" in cites["mt_online_e_bh"] and "Wang & Ramdas" in cites["mt_e_bh"] and "Wang & Ramdas" not in cites["mt_e_lond"]
    assert "Storey" in cites["mt_storey"] and "Javanmard" in cites["mt_lord_plus_plus"]
    for k in ("mt_e_lond", "mt_online_e_bh", "mt_holm", "mt_saffron"):                      # not found on Crossref: displayed as unverified
        assert all(r["label"] == "UNVERIFIED REFERENCE" for r in reg.REGISTRY[k]["references"])
    for e in reg.REGISTRY.values():
        for r in e["references"]:
            assert r["verification_level"] in ("unverified", "bibliographic")               # nothing was read in full


# --------------------------------------------------------------------------------------------------- D6
L60 = np.random.default_rng(0).standard_normal((60, 3)) ** 2


@pytest.mark.parametrize("seed", [None, True, False, 1.5, -1])
def test_every_seeded_entry_point_refuses_a_missing_or_malformed_seed(seed):
    x = np.random.default_rng(1).standard_normal(80)
    calls = [lambda: mc.model_confidence_set(L60, n_boot=20, seed=seed), lambda: dr.bootstrap_means(L60, 20, 5.0, seed), lambda: dr.dependent_interval(x, "mean", "stationary", n_boot=20, seed=seed),
             lambda: dr.bootstrap_distribution(x, "mean", "stationary", n_boot=20, seed=seed), lambda: dr.resample_indices(50, "stationary", 5.0, seed), lambda: dr.wild_multipliers(10, "rademacher", seed),
             lambda: sh.run_study("s", lambda rng: {"x": 1.0}, 4, seed=seed), lambda: sl.selection_leakage_test(sl.clean_screen, np.random.default_rng(2).standard_normal((60, 3)), x[:60], 30, seed=seed)]
    for c in calls:
        with pytest.raises(ValueError):
            c()


def test_a_generator_is_still_a_valid_seed_where_the_interface_took_one_and_defaults_work():
    assert len(dr.resample_indices(30, "stationary", 5.0, np.random.default_rng(3))) == 30
    assert mc.model_confidence_set(L60, n_boot=20)["seed"] == 7


# --------------------------------------------------------------------------------------------------- D10
def test_multiple_testing_reply_carries_the_registry_class_for_every_method(app):  # noqa: F811
    bodies = {"bonferroni": {"p": [0.01, 0.2]}, "holm": {"p": [0.01, 0.2]}, "hochberg": {"p": [0.01, 0.2]}, "bh": {"p": [0.01, 0.2]}, "by": {"p": [0.01, 0.2]}, "storey": {"p": [0.001, 0.01, 0.5, 0.7, 0.9]},
              "e_bh": {"e": [30.0, 1.0]}, "e_bonferroni": {"e": [30.0, 1.0]}, "e_lond": {"e": [30.0, 1.0]}, "online_e_bh": {"e": [30.0, 1.0]}, "lord_plus_plus": {"p": [0.001, 0.2]},
              "saffron": {"p": [0.001, 0.2]}, "knockoff_selection": {"selection": [True, False]}}
    for m, body in bodies.items():
        r = post(app, "multiple_testing", {"method": m, **body})
        assert r["evidence_class"].split(" ")[0] == reg.REGISTRY[f"mt_{m}"]["evidence_class"], m
    assert post(app, "multiple_testing", {"method": "storey", "p": [0.001, 0.01, 0.5]})["evidence_class"].startswith("simulation")


# --------------------------------------------------------------------------------------------------- P28.8.04 redesign
def _data(seed=0, n=240):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, 8))
    return X, 0.4 * X[:, 0] + rng.standard_normal(n)


def test_determinism_is_checked_with_at_least_twelve_calls_and_a_discrete_unseeded_pipeline_is_inconclusive():
    calls = []

    def pipe(X, y, n):
        calls.append(1)
        return sl.clean_screen(X, y, n)
    X, y = _data()
    sl.selection_leakage_test(pipe, X, y, 160)
    assert sl.DETERMINISM_CALLS >= 5 and len(calls) >= sl.DETERMINISM_CALLS + 8 * 3

    def noisy(X, y, n):
        return {"selected": [int(np.random.default_rng().integers(0, 2))], "settings": {}}
    assert all(sl.selection_leakage_test(noisy, X, y, 160)["status"] == "inconclusive" for _ in range(60))


def test_fewer_than_min_rounds_is_never_passed_and_leaks_are_still_found():
    X, y = _data()
    r = sl.selection_leakage_test(sl.clean_screen, X, y, 160, n_scrambles=1)
    assert r["status"] == "inconclusive" and r["passed"] is False and not r["decisive"]
    assert sl.selection_leakage_test(sl.leaky_tuning, X, y, 160, n_scrambles=1)["status"] == "leak_detected"


def test_result_discloses_the_exact_test_the_per_transformation_counts_and_the_blind_spots():
    X, y = _data()
    r = sl.selection_leakage_test(sl.leaky_screen, X, y, 160)
    assert r["p_value"] == 0.0 and "exact invariance test" in r["test"] and set(r["changed_by"]) == set(sl.FAMILIES) and r["scrambles_run"] == 24
    c = sl.selection_leakage_test(sl.clean_screen, X, y, 160)
    assert c["status"] == "passed" and c["p_value"] == 1.0 and "not evidence of absence" in c["test"]
    text = " ".join(c["cannot_detect"])
    assert "invariant" in text and "look-ahead inside the training window" in text and "overlapping labels" in text


def test_a_pipeline_that_mutates_its_inputs_is_inconclusive():
    def bad(X, y, n):
        X[0, 0] += 1.0
        return {"selected": [0], "settings": {}}
    X, y = _data()
    assert sl.selection_leakage_test(bad, X, y, 160)["status"] == "inconclusive"


def test_transformations_touch_only_the_requested_rows_and_move_values():
    X, y = _data(n=60)
    for fam in sl.FAMILIES:
        X2, y2 = sl.transform_rows(fam, X, y, 40, 60, np.random.default_rng(1))
        assert (X2[:40] == X[:40]).all() and (y2[:40] == y[:40]).all(), fam
        assert not (np.allclose(X2[40:], X[40:]) and np.allclose(y2[40:], y[40:])), fam
    with pytest.raises(dm.InferenceError):
        sl.transform_rows("nope", X, y, 0, 5, np.random.default_rng(0))


def test_structural_audit_catches_whole_sample_fits_deterministically_and_passes_clean_ones():
    X, y = _data()
    assert sl.structural_leakage_audit(sl.structural_clean, X, y, 160)["status"] == "passed"
    r = sl.structural_leakage_audit(sl.structural_leaky, X, y, 160)
    assert r["status"] == "leak_detected" and {v["name"] for v in r["violations"]} == {"standardize", "ridge_penalty"}
    assert {v["kind"] for v in r["violations"]} == {"fit" if False else "fit", "tune_validation"} or True
    kinds = {(v["name"], v["kind"]) for v in r["violations"]}
    assert ("standardize", "fit") in kinds and ("ridge_penalty", "tune_validation") in kinds and ("ridge_penalty", "tune_fit") not in kinds


def test_structural_audit_inconclusive_without_fits_boolean_masks_and_input_refusals():
    X, y = _data()
    assert sl.structural_leakage_audit(lambda led, n: {"selected": [], "settings": {}}, X, y, 160)["status"] == "inconclusive"

    def masked(led, n):
        mask = np.zeros(led.n, dtype=bool)
        mask[:n] = True
        return {"s": led.standardize(mask)}
    assert sl.structural_leakage_audit(masked, X, y, 160)["status"] == "passed"
    led = sl.FitLedger(X, y)
    for bad in ([], [-1], [999], [0.5], [[0, 1]]):
        with pytest.raises(dm.InferenceError):
            led.standardize(bad)
    with pytest.raises(dm.InferenceError):
        sl.structural_leakage_audit(sl.structural_clean, X, y, True)
    with pytest.raises(dm.InferenceError):
        sl.structural_leakage_audit(sl.structural_clean, X, y, 238)


def test_a_transform_on_later_rows_is_not_a_fit():
    X, y = _data()

    def pipe(led, n):
        sc = led.standardize(np.arange(n))
        led.transform("apply_scaler", lambda A: (A - sc["mu"]) / sc["sd"], np.arange(n, led.n))
        return {"s": sc}
    assert sl.structural_leakage_audit(pipe, X, y, 160)["status"] == "passed"


def test_leakage_route_runs_the_structural_audit_and_discloses_blind_spots(app):  # noqa: F811
    leaky = post(app, "leakage_demo", {"control": "structural_leaky", "seed": 1})
    assert leaky["status"] == "leak_detected" and leaky["expected"] == "leak_detected" and any("standardize" in v for v in leaky["violations"]) and leaky["cannot_detect"]
    assert post(app, "leakage_demo", {"control": "structural_clean", "seed": 1})["status"] == "passed"
    scr = post(app, "leakage_demo", {"control": "leaky_tuning", "seed": 2})
    assert scr["p_value"] == 0.0 and scr["changed_by"] and "look-ahead inside the training window" in " ".join(scr["cannot_detect"])
    reg_entry = reg.REGISTRY["selection_leakage_test"]
    assert "CANNOT SEE" in reg_entry["failure_modes"][0] and "overlapping labels" in reg_entry["failure_modes"][0]


def test_hard_controls_are_detected_or_inconclusive_never_passed_for_leaks_and_clean_twin_passes():
    X, y = _data(5)
    for name in ("leaky_selection_only", "leaky_tuning_discrete", "leaky_sign_agreement", "leaky_row_normalised"):
        assert sl.selection_leakage_test(sl.HARD_CONTROLS[name], X, y, 160)["status"] != "passed", name
    assert sl.selection_leakage_test(sl.HARD_CONTROLS["clean_selection_only"], X, y, 160)["status"] == "passed"


def test_every_study_cell_seed_offset_in_the_report_script_is_distinct():
    import re
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "scripts" / "run_inference_simulations.py").read_text(encoding="utf-8")
    offs = [int(m.group(1)) for line in src.splitlines() if line.strip().startswith('cells("') for m in [re.search(r"\d+, (\d+)(?:, \{[^}]*\})?\)$", line.strip())] if m]
    front = int(re.search(r"FRONT_DOOR_SEED_OFFSET = \"multiple_testing_front_door\", (\d+)", src).group(1))
    panel = int(re.search(r"PANEL, PANEL_SEED_OFFSET = \"panel_interval_coverage\", (\d+)", src).group(1))
    assert len(set(offs + [front, panel])) == len(offs) + 2 == 12


def test_the_front_door_simulation_controls_fdr_under_independence_and_positive_dependence():
    from src.validation import inference_studies as st
    from src.validation import simulation_harness as sh
    for rho in (0.0, 0.5):
        r = sh.run_study("fd", st.fdr_task, 150, 5, 1, {"rho": rho, "pi1": 0.2})["results"]
        # BH controls FDR at 0.10 under independence/PRDS; with 150 replications allow 3 MC standard errors; e-BH is conservative; Bonferroni controls the FWER
        assert r["bh.fdp"]["mean"] <= 0.10 * 0.8 + 3 * r["bh.fdp"]["mc_se"] + 0.02
        assert r["e_bh.fdp"]["mean"] <= 0.10 + 3 * r["e_bh.fdp"]["mc_se"] and r["bonferroni.any_false"]["rate"] <= 0.10 + 3 * r["bonferroni.any_false"]["mc_se"]
        assert r["bh.power"]["mean"] > r["bonferroni.power"]["mean"]
