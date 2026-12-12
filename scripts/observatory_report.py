"""Print the numbers quoted in ``docs/research_observatory.md`` (registry coverage and the measured accuracy of the label rules): ``python scripts/observatory_report.py``.

Everything is read from ``RESEARCH_REGISTRY.md``, ``tracking/requirements.csv``, the repository's files and ``tests/fixtures/observatory_labels.json``; nothing is fetched.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.research import observatory as ob  # noqa: E402


def main() -> int:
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
