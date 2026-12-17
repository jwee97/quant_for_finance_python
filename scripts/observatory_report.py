"""Print the numbers quoted in ``docs/research_observatory.md`` (registry coverage and the measured accuracy of the label rules): ``python scripts/observatory_report.py``.

``--write-docs`` rewrites the numbers marked in the documentation (registry numbers from the registry, test-count numbers from the committed baseline ``tracking/verification_coverage_baseline.json``, so that adding a test
elsewhere does not make the page stale; ``--live`` takes them from a scan instead); ``--check-docs`` lists the stale ones without writing.

Everything is read from ``RESEARCH_REGISTRY.md``, ``tracking/requirements.csv``, the repository's files and ``tests/fixtures/observatory_labels.json``; nothing is fetched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.research import observatory as ob  # noqa: E402
from src.research import verification_coverage as vc  # noqa: E402

DOC = ROOT / "docs" / "research_observatory.md"


def _pct(a: int, b: int) -> str:
    return f"{a} of {b} ({round(100 * a / b)}%)" if b else "none judged"


def _grp(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def test_numbers(snap: dict) -> dict:
    """The documentation numbers that depend on how many tests the repository has, computed from a verification-coverage SNAPSHOT (the committed baseline by default): the page and the baseline are
    regenerated together, and a test checks that they agree, so adding a test elsewhere never makes the page 'stale'."""
    t = snap["totals"]
    kinds = snap["family_kinds"]
    model = sorted(((f, sum(1 for v in b["categories"].values() if v == 0)) for f, b in snap["families"].items() if kinds.get(f) == "model"), key=lambda x: (-x[1], x[0]))
    return {"tests": _grp(t["tests_scanned"]), "files": t["test_files"], "direct": _grp(t["tests_with_any_family"]), "families": t["families"], "model_families": t["model_families"],
            "cells_cov": t["model_cells_with_a_tagged_test"], "cells_total": t["model_cells_total"], "cells_empty": t["model_cells_total"] - t["model_cells_with_a_tagged_test"],
            "cells_thin": t["model_cells_thin"], "cells_supp": t["model_cells_supported"], "no_tag": _grp(t["tests_with_no_category_tag"]),
            "gaps_top": ", ".join(f"{f} ({g} of 15)" for f, g in model[:6]), "hyp_tests": t["property_based_tests"]}


def doc_numbers(live: bool = False) -> dict:
    """Every number quoted in ``docs/research_observatory.md`` (markers ``<!--k:key-->123`` and ``<!--n:key-->text<!--/n-->`` and the table ``<!--t:fields-->``).  Registry numbers come from the
    registry; test-count numbers from the committed baseline (``live=True``: from a scan of the repository instead)."""
    recs = ob.records()
    cov = ob.coverage()
    li = cov["link_integrity"]
    labels = json.loads((ROOT / "tests" / "fixtures" / "observatory_labels.json").read_text(encoding="utf-8"))
    by = {r["id"]: r for r in recs}
    acc = {g: [sum(by[i][k] == lab[k] for i, lab in labels[g].items()) for k in ("reading_depth", "publication_status", "replication_status")] for g in ("labels", "heldout_labels")}
    vl = json.loads((ROOT / "tests" / "fixtures" / "verification_labels.json").read_text(encoding="utf-8"))
    ev = vc.evaluate(vl["labels"])
    rec = vc.evaluate_recall(vl["recall_sample"]["truth"])
    rd, mt, rp = cov["reading_depth"], cov["maturity"], cov["replication_status"]
    n = {"rows": len(recs), "bundled": len(cov["bundled_rows"]), "tracker_cited": cov["records_with_tracker_rows"],
         "rd_abstract": rd.get("abstract_only", 0), "rd_biblio": rd.get("bibliographic_only", 0), "rd_notread": rd.get("not_read", 0), "rd_part": rd.get("read_in_part", 0), "rd_mixed": rd.get("mixed", 0),
         "rd_notrec": rd.get("not_recorded", 0), "rd_full": rd.get("read_in_full", 0), "mat_est": mt.get("established", 0), "mat_prelim": mt.get("preliminary", 0),
         "rep_notrep": rp.get("not_replicated", 0), "rep_notimpl": rp.get("not_implemented", 0), "rep_notrec": rp.get("not_recorded", 0), "rep_done": rp.get("replicated", 0),
         "tok_total": li["code_tokens"], "tok_unres": li["code_tokens_unresolved_or_ambiguous"], "sym_checked": li["symbols_checked"], "no_impl": len(cov["records_without_implementation"]),
         "no_tests": len(cov["records_without_tests"]), "year_none": sum(1 for r in recs if r["year"] is None),
         **test_numbers(vc.snapshot() if live else (vc.load_baseline() or vc.snapshot())),
         "acc_tuned": f"reading depth {acc['labels'][0]}/60, publication {acc['labels'][1]}/60, replication {acc['labels'][2]}/60",
         "acc_held": f"reading depth {acc['heldout_labels'][0]}/40, publication {acc['heldout_labels'][1]}/40, replication {acc['heldout_labels'][2]}/40",
         "p_cat": _pct(ev["categories"]["correct"], ev["categories"]["judged"]), "p_tech": _pct(ev["techniques"]["correct"], ev["techniques"]["judged"]), "p_emp": _pct(ev["empirical"]["correct"], ev["empirical"]["judged"]),
         "recall": f"{rec['found']} of {rec['true_tags']} ({round(100 * rec['recall'])}%)", "recall_tests": rec["tests"]}
    rows = ["| Field | recorded | partial | not recorded |", "|---|---|---|---|"] + [f"| {f['label']} | {f['recorded']} | {f['partial']} | {f['not_recorded']} |" for f in cov["field_coverage"]]
    return {"n": n, "fields": "\n".join(rows)}


def write_docs(check: bool = False, live: bool = False) -> list[str]:
    """Rewrite the marked numbers of the documentation; with ``check`` only report the keys that differ (no write)."""
    import re

    text = DOC.read_text(encoding="utf-8")
    d = doc_numbers(live)
    stale: list[str] = []

    def sub(m):
        key = m.group(1)
        if key not in d["n"]:
            raise KeyError(f"documentation marker {key!r} has no number")
        new = str(d["n"][key])
        if m.group(2) != new:
            stale.append(f"{key}: docs {m.group(2)!r} -> {new!r}")
        return f"<!--n:{key}-->{new}<!--/n-->"

    text2 = re.sub(r"<!--n:(\w+)-->(.*?)<!--/n-->", sub, text)

    def sub_k(m):                                                                          # <!--k:key-->NUMBER : the number (digits, thin groups) right after the marker
        key = m.group(1)
        if key not in d["n"]:
            raise KeyError(f"documentation marker {key!r} has no number")
        new = str(d["n"][key])
        if m.group(2) != new:
            stale.append(f"{key}: docs {m.group(2)!r} -> {new!r}")
        return f"<!--k:{key}-->{new}"

    text2 = re.sub(r"<!--k:(\w+)-->([0-9](?:[0-9 ]*[0-9])?)", sub_k, text2)

    def table(m):
        if m.group(1) != d["fields"]:
            stale.append("field coverage table")
        return f"<!--t:fields-->\n{d['fields']}\n<!--/t-->"

    text2 = re.sub(r"<!--t:fields-->\n(.*?)\n<!--/t-->", table, text2, flags=re.S)
    if not check and text2 != text:
        DOC.write_text(text2, encoding="utf-8")
    return stale


def main() -> int:
    live = "--live" in sys.argv
    if "--write-docs" in sys.argv:
        stale = write_docs(live=live)
        print("documentation numbers refreshed:" if stale else "documentation numbers already current", *stale, sep="\n  ")
        return 0
    if "--check-docs" in sys.argv:
        stale = write_docs(check=True, live=live)
        print("documentation numbers stale:" if stale else "documentation numbers current", *stale, sep="\n  ")
        return 1 if stale else 0
    recs = {r["id"]: r for r in ob.records()}
    cov = ob.coverage()
    print(f"registry rows: {len(recs)}; rows citing several references (bundled): {len(cov['bundled_rows'])}; rows with at least one tracker row: {cov['records_with_tracker_rows']}")
    for key in ("reading_depth", "maturity", "replication_status"):
        print(f"{key}: {dict(sorted(cov[key].items()))}")
    pub: dict = {}
    for r in recs.values():
        pub[r["publication_status"]] = pub.get(r["publication_status"], 0) + 1
    print("publication_status:", dict(sorted(pub.items())))
    print("\nfield coverage (recorded / partial / not recorded):")
    for f in cov["field_coverage"]:
        print(f"  {f['label']:<32} {f['recorded']:>4} {f['partial']:>4} {f['not_recorded']:>4}")
    li = cov["link_integrity"]
    print(f"\nimplementation tokens: {li['code_tokens']}, unresolved or ambiguous: {li['code_tokens_unresolved_or_ambiguous']}; symbols looked up: {li['symbols_checked']}, not found: {len(li['symbols_not_found'])}")
    print(f"rows naming no implementation: {len(cov['records_without_implementation'])}; naming no tests: {len(cov['records_without_tests'])}")
    print("\nspecification priority topics (rows that mention them):")
    for p in cov["priority"]:
        print(f"  {p['label']:<55} {p['n_rows']:>3}  {', '.join(p['matched_rows'][:8])}")
    print("\nfoundational authors (rows whose reference column names them):")
    for p in cov["foundational"]:
        print(f"  {p['label']:<25} {p['n_rows']:>3}  {', '.join(p['matched_rows'][:8])}")
    labels = json.loads((ROOT / "tests" / "fixtures" / "observatory_labels.json").read_text(encoding="utf-8"))
    print("\nlabel rules against hand labels (tuned sample of 60; held-out sample of 40):")
    for group in ("labels", "heldout_labels"):
        for key in ("reading_depth", "publication_status", "replication_status"):
            ok = sum(recs[i][key] == lab[key] for i, lab in labels[group].items())
            print(f"  {group:<15} {key:<19} {ok}/{len(labels[group])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
