"""The verification-coverage tool (MASTER_SPEC section 23): the scanner attributes tests to code families only when a test reaches an imported name, the tagging rules are measured against hand-labelled
samples, the matrices add up, the regression check fails when a count falls, and the repository's own baseline holds."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import pytest

from scripts import verification_coverage as script
from src.research import verification_coverage as vc

ROOT = Path(__file__).resolve().parents[1]
LABELS = json.loads((ROOT / "tests" / "fixtures" / "verification_labels.json").read_text(encoding="utf-8"))


def _scan_text(tmp_path, text, name="test_x_sample.py"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text), encoding="utf-8")
    mods, pkgs = vc._src_index()
    out = vc.scan_file(p, mods, pkgs)
    for t in out:
        t.update(vc.classify(t))
    return out


def test_a_test_is_attributed_to_a_family_only_when_it_reaches_a_name_imported_from_it(tmp_path):
    ts = {t["name"]: t for t in _scan_text(tmp_path, """
        import numpy as np
        import pytest
        from src.validation.sequential import e_bh
        from src.derivatives import pricing as pr

        @pytest.fixture
        def world():
            return pr.bsm_price(100, 100, 1, 0.01, 0.0, 0.2, True)

        def helper(x):
            return e_bh(x, 0.05)

        def test_direct(world):
            assert world > 0

        def test_through_a_helper():
            assert helper([1.0]) is not None

        def test_reaches_nothing():
            assert np.zeros(2).sum() == 0
        """)}
    assert ts["test_direct"]["families"] == ["derivatives"] and ts["test_direct"]["modules"] == ["derivatives/pricing"]
    assert ts["test_through_a_helper"]["families"] == ["validation"]
    assert ts["test_reaches_nothing"]["families"] == [] and ts["test_reaches_nothing"]["file_families"] == ["derivatives", "validation"]


def test_class_methods_are_tests_and_nested_helpers_are_not(tmp_path):
    out = _scan_text(tmp_path, """
        from src.risk import performance as p

        class TestThing:
            def test_method(self):
                assert p

        def not_a_test():
            def test_inner():
                pass
        """)
    assert [t["name"] for t in out] == ["test_method"] and out[0]["class"] == "TestThing"


def test_tags_come_from_the_name_and_docstring_and_body_facts(tmp_path):
    out = {t["name"]: t for t in _scan_text(tmp_path, '''
        import pytest
        def test_closed_form_matches_the_analytic_value():
            pass
        def test_refuses_a_negative_volatility():
            with pytest.raises(ValueError):
                pass
        def test_something():
            """Same seed gives identical results, so the run is reproducible."""
        def test_inf_input():
            x = float("inf")
        def test_nothing_in_particular():
            assert True
        ''', "test_walk_forward_embargo.py")}
    assert "analytical_benchmarks" in out["test_closed_form_matches_the_analytic_value"]["categories"]
    assert "invalid_inputs" in out["test_refuses_a_negative_volatility"]["categories"]
    assert "reproducibility" in out["test_something"]["categories"]
    assert "extreme_values" in out["test_inf_input"]["categories"]
    assert out["test_nothing_in_particular"]["categories"] == []
    assert {"walk_forward", "embargo"} <= set(out["test_nothing_in_particular"]["empirical"])           # the file name speaks for the empirical requirement, never for a test category


def test_the_scan_finds_every_test_function_and_the_matrix_adds_up():
    tests = vc.scan()
    n = sum(len(__import__("re").findall(r"^\s*def (test\w*)\(", p.read_text(encoding="utf-8", errors="replace"), __import__("re").M)) for p in (ROOT / "tests").glob("test_*.py"))
    assert abs(len(tests) - n) <= 40, (len(tests), n)                                          # nested defs and conditionally defined tests account for the difference
    mx = vc.matrix()
    t = mx["totals"]
    assert t["tests_scanned"] == len(tests) and t["families"] == len(mx["families"]) == len(vc.families())
    assert len(mx["categories"]) == 15 and len(mx["techniques"]) == 11 and len(mx["empirical_requirements"]) == 11
    for r in mx["families"]:
        assert all(v >= 0 for v in r["categories"].values()) and r["categories_with_a_tagged_test"] + len(r["category_gaps"]) == 15
        assert r["tests_direct"] >= max(r["categories"].values())
        assert set(r["modules_without_direct_test"]) <= set(vc.families()[r["family"]]["modules"])
    model = [r for r in mx["families"] if r["kind"] == "model"]
    assert t["model_cells_with_a_tagged_test"] == sum(r["categories_with_a_tagged_test"] for r in model)
    assert {"derivatives", "network", "portfolio", "distributional"} <= {r["family"] for r in model}
    assert {"webapp", "utils"} <= {r["family"] for r in mx["families"] if r["kind"] == "infrastructure"}


def test_the_matrix_does_not_say_verified_and_shows_the_trackers_independent_status_beside_it():
    mx = vc.matrix()
    assert "adequacy" in mx["reading"] and "independent verification recorded in the tracker makes a family verified" in mx["reading"]
    d = {r["family"]: r for r in mx["families"]}["derivatives"]
    assert d["tracker"]["rows"] > 0 and d["tracker_verified_rows"] == d["tracker"]["status"].get("Verified", 0)
    assert vc.family_detail("derivatives")["examples"]["analytical_benchmarks"] and vc.family_detail("no_such_family") is None
    assert all(len(v) <= 5 for v in vc.family_detail("derivatives")["examples"].values())


def test_property_based_tests_are_counted_only_when_hypothesis_is_really_used():
    mx = vc.matrix()
    assert mx["totals"]["property_based_tests"] == sum(1 for t in vc.scan() if t["facts"]["hypothesis"])


def test_tagging_precision_on_the_hand_labelled_samples_meets_the_documented_floor():
    ev = vc.evaluate(LABELS["labels"])
    assert ev["labels_not_found"] == []
    assert (ev["categories"]["judged"], ev["techniques"]["judged"], ev["empirical"]["judged"]) == (60, 35, 33)
    assert ev["categories"]["precision"] >= 0.75 and ev["techniques"]["precision"] >= 0.55 and ev["empirical"]["precision"] >= 0.65
    rec = vc.evaluate_recall(LABELS["recall_sample"]["truth"])
    assert rec["tests"] == 30 and rec["recall"] is not None and 0.2 <= rec["recall"] <= 0.7                          # recall is poor and says so; the matrix is an upper bound on what is tagged, not on what exists


def test_regression_check_fails_when_a_count_falls_and_reports_improvements():
    base = vc.snapshot()
    assert vc.check_regressions(base, base) == {"ok": True, "failures": [], "improvements": []}
    worse = json.loads(json.dumps(base))
    fam = next(f for f, v in worse["families"].items() if v["categories"]["analytical_benchmarks"] > 0)
    worse["families"][fam]["categories"]["analytical_benchmarks"] -= 1
    res = vc.check_regressions(base, worse)
    assert not res["ok"] and any(f"{fam}.categories.analytical_benchmarks" in x for x in res["failures"])
    better = json.loads(json.dumps(base))
    better["families"][fam]["tests_direct"] += 3
    res = vc.check_regressions(base, better)
    assert res["ok"] and any("direct tests" in x for x in res["improvements"])
    gone = json.loads(json.dumps(base))
    del gone["families"][fam]
    assert any("has no tests or source" in x for x in vc.check_regressions(base, gone)["failures"])
    growing = json.loads(json.dumps(base))
    growing["families"][fam]["modules_without_direct_test"] += 1
    assert not vc.check_regressions(base, growing)["ok"]
    other_rules = {**base, "classifier_version": "0" * 12}
    r = vc.check_regressions(other_rules, base)
    assert not r["ok"] and "regenerate" in r["failures"][0]


def test_the_script_exit_codes_say_so_on_a_baseline_made_now(tmp_path, capsys):
    """The live comparison of the repository with the COMMITTED baseline is the CI script itself (python scripts/verification_coverage.py); a unit test of it would fail at every merge that removes or
    renames a test.  Here the baseline is made from the repository as it is now, so the test is about the script, not about the day's tests."""
    p = tmp_path / "baseline.json"
    assert script.main(["--baseline", str(p), "--update-baseline"]) == 0
    assert p.is_file() and vc.tests_path_for(p).is_file() and script.main(["--baseline", str(p)]) == 0
    assert "verification coverage: OK" in capsys.readouterr().out
    mutated = json.loads(p.read_text())
    fam = "derivatives"
    mutated["families"][fam]["tests_direct"] += 10 ** 6
    q = tmp_path / "mutated.json"
    q.write_text(json.dumps(mutated), encoding="utf-8")
    assert script.main(["--baseline", str(q)]) == 1
    out = capsys.readouterr().out
    assert "REGRESSION: derivatives: direct tests" in out and "FAILED" in out
    assert script.main(["--baseline", str(tmp_path / "missing.json")]) == 2
    assert script.main(["--report"]) == 0 and "classifier precision" in capsys.readouterr().out


def test_a_drop_names_the_tests_that_caused_it_and_a_rename_that_keeps_the_tags_is_not_a_cause():
    cur = vc.snapshot_tests()
    key, (fams, mask) = next((k, v) for k, v in cur["tests"].items() if v[0] and v[1] & 1)                         # a test that reaches a family and carries the first tag
    fam = cur["families"][fams[0]]
    tag = vc.TAG_KEYS[0]
    base_snap = vc.snapshot()
    worse = json.loads(json.dumps(base_snap))
    worse["families"][fam]["categories"][tag] = max(0, worse["families"][fam]["categories"][tag] - 1)
    base = json.loads(json.dumps(base_snap))
    base["families"][fam]["categories"][tag] += 1                                  # the baseline had one more tagged test than now
    # (a) the baseline had one more test (a ghost) with the same family and tag: it is reported as not found
    base_tests = json.loads(json.dumps(cur))
    ghost = key.split("::")[0] + "::test_a_ghost_that_was_removed"
    other_file = "tests/test_nowhere_at_all.py::test_ghost_in_another_file"
    base_tests["tests"][other_file] = [fams, mask]
    res = vc.check_regressions(base, vc.snapshot(), base_tests, cur)
    msg = " ".join(res["failures"])
    assert not res["ok"] and "caused by" in msg and other_file in msg and "not found" in msg
    # (b) the same ghost, but its file gained a test with the same family and tags: a rename, not a cause
    base_tests2 = json.loads(json.dumps(cur))
    del base_tests2["tests"][key]                                                  # in the baseline the test had the old name; today's name is `key`
    base_tests2["tests"][ghost] = [fams, mask]
    res2 = vc.check_regressions(base, vc.snapshot(), base_tests2, cur)
    assert ghost not in " ".join(res2["failures"])
    # (c) a test that lost its tag is named as such
    base_tests3 = json.loads(json.dumps(cur))
    cur3 = json.loads(json.dumps(cur))
    cur3["tests"][key][1] = mask & ~1
    res3 = vc.check_regressions(base, vc.snapshot(), base_tests3, cur3)
    assert key in " ".join(res3["failures"]) and "tag lost" in " ".join(res3["failures"])
    # without per-test detail the failures still stand, just without the explanation
    assert not vc.check_regressions(base, vc.snapshot())["ok"] and "caused by" not in " ".join(vc.check_regressions(base, vc.snapshot())["failures"])
    assert worse  # (kept for symmetry: a baseline with fewer tags is an improvement)
    assert vc.check_regressions(worse, vc.snapshot())["ok"]


def test_descriptive_totals_may_move_either_way_and_only_the_listed_totals_can_fail():
    base = vc.snapshot()
    other = json.loads(json.dumps(base))
    other["totals"]["tests_with_no_category_tag"] += 500
    other["totals"]["model_cells_thin"] += 500
    assert vc.check_regressions(other, vc.snapshot())["ok"] and vc.check_regressions(base, other)["ok"]
    assert set(vc.REGRESSION_TOTALS) <= set(base["totals"])
    dropped = json.loads(json.dumps(base))
    dropped["totals"]["test_files"] -= 1
    assert not vc.check_regressions(base, dropped)["ok"]


def test_the_committed_baseline_is_consistent_and_agrees_with_the_docs_without_comparing_with_the_live_repository():
    base = vc.load_baseline()
    assert base is not None and base["classifier_version"] == vc.classifier_version()
    detail = vc.load_baseline_tests(vc.tests_path_for(vc.BASELINE))
    assert detail is not None and len(detail["tests"]) == base["totals"]["tests_scanned"] and detail["tags"] == vc.TAG_KEYS
    assert base["totals"]["model_cells_thin"] + base["totals"]["model_cells_supported"] == base["totals"]["model_cells_with_a_tagged_test"]
    doc = (ROOT / "docs" / "research_observatory.md").read_text(encoding="utf-8")
    shown = f"{base['totals']['tests_scanned']:,}".replace(",", " ")
    assert f"<!--k:tests-->{shown} tests in <!--k:files-->{base['totals']['test_files']} files" in doc


def test_the_baseline_file_is_the_snapshot_of_a_scan_not_hand_edited():
    base = vc.load_baseline()
    assert base["totals"]["tests_scanned"] > 10000 and set(base["families"]) <= set(vc.snapshot()["families"])
    assert all(set(v) == {"tests_direct", "categories", "techniques", "empirical", "modules_without_direct_test"} for v in base["families"].values())


def test_unreadable_or_syntactically_broken_test_files_are_skipped_not_fatal(tmp_path):
    p = tmp_path / "test_broken.py"
    p.write_text("def test_x(:\n", encoding="utf-8")
    mods, pkgs = vc._src_index()
    assert vc.scan_file(p, mods, pkgs) == []
    assert vc.load_baseline(tmp_path / "nope.json") is None
    (tmp_path / "bad.json").write_text("{not json", encoding="utf-8")
    assert vc.load_baseline(tmp_path / "bad.json") is None


@pytest.mark.parametrize("name,expected", [("test_a_closed_form_check", True), ("test_plain", False)])
def test_classifier_is_case_insensitive_and_name_driven(name, expected):
    t = {"name": name, "doc": "", "class": None, "stem": "x", "facts": {"raises": False, "inf": False, "hypothesis": False}}
    assert ("analytical_benchmarks" in vc.classify(t)["categories"]) is expected


def test_a_package_imported_from_the_src_root_is_attributed_to_that_package(tmp_path):
    ts = _scan_text(tmp_path, """
        from src import signalbook as sb
        from src import cli

        def test_pkg():
            assert sb

        def test_loose_module():
            assert cli
        """)
    got = {t["name"]: t["families"] for t in ts}
    assert got == {"test_pkg": ["signalbook"], "test_loose_module": ["(root)"]}
    fam = {r["family"]: r for r in vc.matrix()["families"]}
    assert fam["signalbook"]["tests_direct"] >= 18


def test_the_matrix_separates_thin_cells_from_supported_ones_and_says_counts_are_approximate():
    mx = vc.matrix()
    t = mx["totals"]
    assert t["model_cells_thin"] + t["model_cells_supported"] == t["model_cells_with_a_tagged_test"] > 0
    assert "approximate in both directions" in mx["reading"] and "upper bound" not in mx["reading"]


def test_the_conservation_and_monte_carlo_rules_do_not_fire_on_look_alike_words():
    def tags(name, doc=""):
        t = {"name": name, "doc": doc, "class": None, "stem": "x", "facts": {"raises": False, "inf": False, "hypothesis": False}}
        return vc.classify(t)["techniques"]

    assert "conservation_accounting" not in tags("test_a_conservative_allocation_records_its_blend")
    assert "conservation_accounting" in tags("test_the_balance_sheet_identity_by_hand_and_the_accounting_check")
    assert "monte_carlo_ci" not in tags("test_hedge_ratio_recovers_the_true_beta")
    assert "monte_carlo_ci" in tags("test_a_sharpe_interval_covers_the_true_ratio_about_as_often_as_it_says")
    assert "gradient_verification" not in tags("test_overfitting_needs_falling_training_loss_in_the_gradient_monitor")
    assert "gradient_verification" in tags("test_the_analytic_gradient_matches_finite_differences")


def test_the_scan_reports_progress_while_it_runs_and_when_it_is_done():
    vc.scan()
    p = vc.PROGRESS
    assert p["state"] in ("done", "scanning", "starting") and (p["state"] != "done" or (p["files_done"] == p["files_total"] > 700 and p["tests_found"] > 10000))
    assert vc.is_cached()
