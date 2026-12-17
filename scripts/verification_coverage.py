"""CI-style verification-coverage check (MASTER_SPEC section 23).

``python scripts/verification_coverage.py``                  check: compare the repository with ``tracking/verification_coverage_baseline.json``; exit 1 if any count fell
``python scripts/verification_coverage.py --report``         print the totals, the model families with the most category gaps and the classifier's measured precision
``python scripts/verification_coverage.py --update-baseline`` write the baseline from the current repository (do this deliberately, after reviewing ``--check`` output; never to hide a drop)
``python scripts/verification_coverage.py --json PATH``      write the full matrices to PATH

What is counted: tests (``tests/test_*.py`` functions) attributed to a code family by the names they reach from ``src``, and tagged by a rule-based classifier (``src/research/verification_coverage.py``).
A count is not a verdict that a family is verified.  A failure names the tests that caused it (from ``tracking/verification_coverage_baseline.tests.json.gz``); a test renamed inside its file with its tags kept is not a cause.  Fails when: a family's direct test count or any category / technique / empirical count falls, the number of modules without a direct test
grows, a family disappears, or the baseline was made with other classifier rules.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.research import verification_coverage as vc  # noqa: E402


def report() -> None:
    mx = vc.matrix()
    t = mx["totals"]
    print(f"tests scanned: {t['tests_scanned']} in {t['test_files']} files; {t['tests_with_any_family']} reach a family; {t['tests_with_no_category_tag']} carry no category tag")
    print(f"model families: {t['model_families']}; cells (family x category) with at least one tagged test: {t['model_cells_with_a_tagged_test']} of {t['model_cells_total']}")
    print(f"model families with no direct test: {t['model_families_with_no_direct_test'] or 'none'}; property-based (hypothesis) tests: {t['property_based_tests']}")
    print("\nmodel families by number of category gaps (no tagged test found):")
    rows = sorted((r for r in mx["families"] if r["kind"] == "model"), key=lambda r: (-len(r["category_gaps"]), r["family"]))
    for r in rows[:15]:
        print(f"  {r['family']:<15} direct tests {r['tests_direct']:>5}  gaps {len(r['category_gaps']):>2}/15  modules without a direct test {len(r['modules_without_direct_test'])}/{r['modules']}  tracker rows {r['tracker']['rows']} (verified {r['tracker_verified_rows']})")
    labels = json.loads((ROOT / "tests" / "fixtures" / "verification_labels.json").read_text(encoding="utf-8"))
    ev = vc.evaluate(labels["labels"])
    print("\nclassifier precision on hand-labelled samples (one judge; see docs/research_observatory.md):")
    for g in ("categories", "techniques", "empirical"):
        print(f"  {g:<11} {ev[g]['correct']}/{ev[g]['judged']} = {ev[g]['precision']}")
    print("  category recall on a random sample:", vc.evaluate_recall(labels["recall_sample"]["truth"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--update-baseline", action="store_true")
    ap.add_argument("--json", metavar="PATH")
    ap.add_argument("--baseline", default=str(vc.BASELINE))
    a = ap.parse_args(argv)
    if a.json:
        Path(a.json).write_text(json.dumps(vc.matrix(), indent=1), encoding="utf-8")
        print("wrote", a.json)
    if a.report:
        report()
        return 0
    cur = vc.snapshot()
    path = Path(a.baseline)
    if a.update_baseline:
        path.write_text(json.dumps(cur, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        vc.save_baseline_tests(vc.tests_path_for(path), vc.snapshot_tests())
        print(f"baseline written: {cur['totals']}  (per-test detail: {vc.tests_path_for(path).name}); then refresh the documentation numbers: python scripts/observatory_report.py --write-docs")
        return 0
    base = vc.load_baseline(path)
    if base is None:
        print(f"no readable baseline at {path}; create one with --update-baseline", file=sys.stderr)
        return 2
    res = vc.check_regressions(base, cur, vc.load_baseline_tests(vc.tests_path_for(path)), vc.snapshot_tests() if base.get("classifier_version") == cur["classifier_version"] else None)
    for line in res["improvements"][:40]:
        print("improved:", line)
    if len(res["improvements"]) > 40:
        print(f"... and {len(res['improvements']) - 40} more improvements")
    for line in res["failures"]:
        print("REGRESSION:", line)
    print("verification coverage:", "OK" if res["ok"] else "FAILED", f"({cur['totals']['tests_scanned']} tests; {len(res['failures'])} regressions, {len(res['improvements'])} improvements)")
    if not res["ok"]:
        print("A drop caused by a deliberate removal or rewording of tests is accepted by regenerating the baseline: python scripts/verification_coverage.py --update-baseline (review the diff first), then python scripts/observatory_report.py --write-docs", file=sys.stderr)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
