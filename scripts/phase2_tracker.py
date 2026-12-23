#!/usr/bin/env python
"""Phase II requirements tracker: tracking/phase_ii_requirements.csv -> PHASE_II_IMPLEMENTATION_TRACKER.md.

A SEPARATE denominator from ``scripts/tracker.py`` (the 474 rows of MASTER_SPEC sections 5-23). This tool never writes ``tracking/requirements.csv``; it only READS it (to validate that every
``overlaps_original`` id exists and that a duplicate is not counted twice).

    python scripts/phase2_tracker.py import FILE.csv     # merge a planning fragment (the 16 core planning columns, plus the optional related_original, overlap_notes and, for NEW rows only, limitations) into the csv: new ids keep the fragment status ('Not started', 'Blocked', 'Excluded — consolidation', 'Covered by original'),
                                                         # existing ids keep every manual column; a changed planning column is reported, never silently kept
    python scripts/phase2_tracker.py summary             # counts by status; the denominator excludes 'Covered by original' rows (reported separately)
    python scripts/phase2_tracker.py check               # exit 1 on any problem (same Verified rules as scripts/tracker.py, plus the Phase II integrity rules below)
    python scripts/phase2_tracker.py set ID STATUS [--files a,b] [--tests a,b] [--evidence text] [--limits text] [--<layer> yes|no|n/a]   (ID may be a prefix such as P31.)
    python scripts/phase2_tracker.py apply FILE.json [--allow-verified]                        # same JSON as tracker.py apply, with "match" a regex on the id (anchored) or the text
    python scripts/phase2_tracker.py render              # rewrite PHASE_II_IMPLEMENTATION_TRACKER.md

Verified rules (identical to ``scripts/tracker.py``): *Verified* / *Existing — verified* need every layer (backend, api, ui, unit_test, integration_test, numerical, empirical, docs) ``yes`` or ``n/a``
(reason in ``limitations``), non-empty ``evidence`` (names a command and result) and ``tests``, and every ``files`` / ``tests`` path must exist. Only an independent verification pass may use
``--allow-verified`` on ``apply``; ``set`` refuses Verified altogether.

Phase II integrity rules checked in addition:
  * ids are unique and look like ``P<section>.<subsection>.<nn>``;
  * ``classification`` is one of CLASSIFICATIONS; ``priority`` one of P0-P3 (or empty only for covered rows);
  * a 'Covered by original' row names at least one existing id of ``tracking/requirements.csv`` in ``overlaps_original`` (it is a pointer, not a requirement: it is out of the denominator and can
    never be Verified here: verify the original row instead);
  * a counted row must not copy an original requirement: if ``overlaps_original`` names an id the row must say what is NEW in ``text`` (checked loosely: ids listed => the status must be 'Covered by original'
    unless ``new_scope_over_original: <reason>`` appears in the row's text or limitations, which records an owner-visible decision);
  * ``depends_on`` ids (semicolon separated, ``P..`` ids) must exist;
  * Blocked and 'Excluded — consolidation' rows need a reason in ``limitations``; an excluded row is a work item that adds no capability (out of the denominator like 'Covered by original', never Verified here);
  * ``related_original`` ids must exist in tracking/requirements.csv; a Phase II id must never equal an original id.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "tracking" / "phase_ii_requirements.csv"
MD = ROOT / "PHASE_II_IMPLEMENTATION_TRACKER.md"
ORIGINAL = ROOT / "tracking" / "requirements.csv"          # READ ONLY

STATUSES = ["Not started", "Existing — unverified", "Existing — verified", "In progress", "Implemented — unverified", "Verified", "Blocked", "Failed verification", "Excluded — consolidation", "Covered by original"]
VERIFIED = ("Verified", "Existing — verified")
COVERED = "Covered by original"
EXCLUDED = "Excluded — consolidation"        # work item that adds no capability (a refactor of duplicate code): kept visible, out of the denominator, reason required in limitations, never Verified here
NOT_COUNTED = (COVERED, EXCLUDED)
LAYERS = ["backend", "api", "ui", "unit_test", "integration_test", "numerical", "empirical", "docs"]
CLASSIFICATIONS = ["ALREADY_VERIFIED", "IMPLEMENTED_UNVERIFIED", "PARTIAL", "IMPLEMENTED_DISCONNECTED", "MISSING", "BLOCKED_DATA_OR_DEPENDENCY", "INAPPROPRIATE_OR_REDUNDANT"]
PRIORITIES = ["P0", "P1", "P2", "P3"]
CORE_PLAN_COLUMNS = ["id", "section", "subsection", "text", "acceptance_criteria", "classification", "overlaps_original", "existing_modules", "existing_tests", "depends_on", "references",
                     "verification_methods", "data_requirements", "workstream", "priority", "status"]
OPTIONAL_PLAN_COLUMNS = ["related_original", "overlap_notes"]      # related_original: ids of original rows that are related but NOT restated (context, no double counting); overlap_notes: the audit's free-text statement of what the original covers and what is new
PLAN_COLUMNS = CORE_PLAN_COLUMNS + OPTIONAL_PLAN_COLUMNS
TRACK_COLUMNS = [*LAYERS, "files", "tests", "evidence", "limitations"]
COLUMNS = PLAN_COLUMNS + TRACK_COLUMNS
ID_RX = re.compile(r"^P\d{2}\.\d+\.\d{2}$")
LIST_SEP = re.compile(r"\s*;\s*")


def read_csv(path: Path) -> "OrderedDict[str, dict]":
    rows: "OrderedDict[str, dict]" = OrderedDict()
    if path.exists():
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                rows[r["id"]] = r
    return rows


def read_rows() -> "OrderedDict[str, dict]":
    return read_csv(CSV)


def write_rows(rows) -> None:
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows.values():
            w.writerow({c: r.get(c, "") for c in COLUMNS})


def original_ids() -> set[str]:
    return set(read_csv(ORIGINAL))


def ids_in(cell: str) -> list[str]:
    return [x for x in LIST_SEP.split((cell or "").strip()) if x]


def counted(rows) -> list[dict]:
    return [r for r in rows.values() if r["status"] not in NOT_COUNTED]


def import_fragment(path: str) -> int:
    frag = read_csv(Path(path))
    if not frag:
        print("fragment is empty or missing")
        return 1
    missing = [c for c in CORE_PLAN_COLUMNS if c not in next(iter(frag.values()))]
    if missing:
        print("fragment lacks planning columns:", missing)
        return 1
    rows = read_rows()
    added = changed = 0
    for rid, s in frag.items():
        if rid not in rows:
            base = {**{c: "" for c in COLUMNS}, **{c: s.get(c, "") for c in PLAN_COLUMNS}}
            base["status"] = s.get("status") or "Not started"
            base["limitations"] = s.get("limitations", "")            # optional fragment column, honoured for NEW rows only (e.g. the reason of a Blocked or Excluded row)
            for layer in LAYERS:
                base[layer] = "n/a" if base["status"] in NOT_COUNTED else "no"
            rows[rid] = base
            added += 1
        else:
            for c in PLAN_COLUMNS:
                if c != "status" and rows[rid].get(c, "") != s.get(c, ""):
                    rows[rid][c] = s.get(c, "")
                    rows[rid]["limitations"] = (rows[rid].get("limitations", "") + f" [planning column {c} changed: re-review]").strip()
                    changed += 1
    write_rows(OrderedDict(sorted(rows.items(), key=lambda kv: [int(p) for p in re.findall(r"\d+", kv[0])])))
    print(f"{len(frag)} fragment rows: {added} added, {changed} planning cells changed")
    return 0


def summary() -> None:
    rows = read_rows()
    c = Counter(r["status"] for r in rows.values())
    den = len(counted(rows))
    print(f"Phase II requirements (separate denominator; 'Covered by original' excluded): {den}")
    for s in STATUSES:
        if s not in NOT_COUNTED:
            print(f"  {s:26s} {c.get(s, 0):4d}")
    print(f"  (excluded) {EXCLUDED}: {c.get(EXCLUDED, 0)} work items that add no capability, not counted")
    print(f"  (excluded) {COVERED}: {c.get(COVERED, 0)} pointers to original rows, not counted")
    bad = {s: n for s, n in c.items() if s not in STATUSES}
    if bad:
        print("  UNKNOWN STATUS:", bad)
    by: dict = {}
    for r in counted(rows):
        by.setdefault(r["section"], Counter())[r["status"]] += 1
    print("\nby section (verified+existing-verified / counted):")
    for sec, cc in by.items():
        print(f"  {sec[:62]:62s} {sum(cc.get(v, 0) for v in VERIFIED):3d} / {sum(cc.values()):3d}   blocked {cc.get('Blocked', 0)}")
    k = Counter(r["classification"] for r in counted(rows))
    print("\nby classification (counted rows):", dict(sorted(k.items())))


def check() -> int:
    rows, bad = read_rows(), []
    orig = original_ids()
    seen: set[str] = set()
    with CSV.open(newline="") as f:
        for r in csv.DictReader(f):
            if r["id"] in seen:
                bad.append(f"{r['id']}: duplicate id")
            seen.add(r["id"])
    for rid, r in rows.items():
        if not ID_RX.match(rid):
            bad.append(f"{rid}: id must look like P31.2.03")
        if r["status"] not in STATUSES:
            bad.append(f"{rid}: unknown status {r['status']!r}")
        if r["classification"] not in CLASSIFICATIONS:
            bad.append(f"{rid}: unknown classification {r['classification']!r}")
        if r["status"] != COVERED and r["priority"] not in PRIORITIES:
            bad.append(f"{rid}: priority must be one of {PRIORITIES}")
        for dep in ids_in(r["depends_on"]):
            if dep not in rows:
                bad.append(f"{rid}: depends_on unknown id {dep}")
        ov = ids_in(r["overlaps_original"])
        for o in ov:
            if o not in orig:
                bad.append(f"{rid}: overlaps_original {o} is not a row of tracking/requirements.csv")
        if r["status"] == COVERED:
            if not ov:
                bad.append(f"{rid}: 'Covered by original' needs overlaps_original")
        elif ov and "new_scope_over_original" not in (r["limitations"] + r["text"]):
            bad.append(f"{rid}: counted row overlaps {ov}: mark it 'Covered by original' or record 'new_scope_over_original: reason' in its text or limitations")
        if r["status"] in ("Blocked", EXCLUDED) and not r["limitations"].strip():
            bad.append(f"{rid}: {r['status']} needs a reason in limitations")
        for rel in ids_in(r.get("related_original", "")):
            if rel not in orig:
                bad.append(f"{rid}: related_original {rel} is not a row of tracking/requirements.csv")
        if rid in orig:
            bad.append(f"{rid}: id equals an original requirement id")
        if r["status"] in VERIFIED:
            if not r["evidence"].strip() or not r["tests"].strip():
                bad.append(f"{rid}: {r['status']} needs evidence and tests")
            for layer in LAYERS:
                if r[layer] == "no":
                    bad.append(f"{rid}: {r['status']} but {layer} is 'no' (use yes or n/a)")
        for col in ("files", "tests"):
            for p in [x.strip() for x in r[col].split(",") if x.strip()]:
                if not (ROOT / p.split("::")[0]).exists():
                    bad.append(f"{rid}: {col} path does not exist: {p}")
    for b in bad:
        print(b)
    print(f"{len(bad)} problem(s) in {len(rows)} rows")
    return 1 if bad else 0


def render() -> None:
    rows = read_rows()
    c = Counter(r["status"] for r in rows.values())
    den = len(counted(rows))
    lines = ["# PHASE_II_IMPLEMENTATION_TRACKER", "",
             "Generated by `python scripts/phase2_tracker.py render` from `tracking/phase_ii_requirements.csv` (edit the csv or use `phase2_tracker.py set`, not this file). This is a SEPARATE denominator from",
             "`IMPLEMENTATION_TRACKER.md` (the 474 rows of `MASTER_SPEC.md` sections 5-23, untouched by this tool). Rows that duplicate an original requirement are pointers ('Covered by original'), excluded from the",
             "denominator here, and are verified only through their original id.", "", "## Counts", "", "| Status | Requirements |", "|---|---|"]
    lines += [f"| {s} | {c.get(s, 0)} |" for s in STATUSES if s not in NOT_COUNTED] + [f"| **Total (denominator)** | **{den}** |", f"| Excluded, consolidation work items (not counted) | {c.get(EXCLUDED, 0)} |", f"| Covered by original (excluded) | {c.get(COVERED, 0)} |", ""]
    k = Counter(r["classification"] for r in counted(rows))
    lines += ["## Audit classification of the counted rows", "", "| Classification | Rows |", "|---|---|"] + [f"| {x} | {k.get(x, 0)} |" for x in CLASSIFICATIONS] + [""]
    lines += ["## Acceptance criteria for *Verified*", "",
              "Each layer `yes` (or `n/a` with a reason in `limitations`), evidence naming a command and result, existing test files; only an independent pass may set Verified (`--allow-verified`). Simulation",
              "recovery is not empirical market validation: the `empirical` layer is `yes` only for a claim tested on real data, out of sample, with dependence-aware inference.", "",
              "## Traceability matrix", ""]
    sec = None
    for r in rows.values():
        if r["section"] != sec:
            sec = r["section"]
            lines += ["", f"### {sec}", "", "| ID | Requirement | Class | Pri | Status | B | A | U | UT | IT | NV | EV | D | Overlaps | Depends on | Evidence / limitation |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        mark = lambda v: {"yes": "✓", "no": "·", "n/a": "–"}.get(v, v)
        note = (r["evidence"] + (" — " if r["evidence"] and r["limitations"] else "") + r["limitations"]).replace("|", "/")
        lines.append(f"| {r['id']} | {r['text'][:90].replace('|', '/')} | {r['classification']} | {r['priority']} | {r['status']} | " + " | ".join(mark(r[k2]) for k2 in LAYERS)
                     + f" | {r['overlaps_original'].replace(';', ', ')} | {r['depends_on'].replace(';', ', ')} | {note[:160]} |")
    MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {MD.name}")


def _match(rid: str, r: dict, rx: str, sec: str) -> bool:
    return rid.startswith(sec) and (re.search(rx, rid) is not None or re.search(rx, r["text"]) is not None)


def apply_updates(argv: list[str]) -> int:
    path, allow = argv[0], "--allow-verified" in argv
    entries = json.loads(Path(path).read_text())
    rows = read_rows()
    unmatched, forbidden, changed = [], [], 0
    for e in entries:
        sec, rx = e.get("section", ""), e["match"]
        hit = [k for k, r in rows.items() if _match(k, r, rx, sec)]
        if not hit:
            unmatched.append(e["match"])
            continue
        if e.get("status") in VERIFIED and not allow:
            forbidden.append(e["match"])
            continue
        if e.get("status") not in STATUSES:
            unmatched.append(f"{e['match']} (unknown status {e.get('status')!r})")
            continue
        if e.get("status") in VERIFIED and any(rows[k]["status"] in NOT_COUNTED for k in hit):
            forbidden.append(f"{e['match']} (a 'Covered by original' or excluded row is not verified here)")
            continue
        for k in hit:
            r = rows[k]
            r["status"] = e["status"]
            for key in ("evidence", "limitations", "references"):
                if key in e:
                    r[key] = e[key]
            for key in ("files", "tests"):
                if key in e:
                    r[key] = ", ".join(e[key]) if isinstance(e[key], list) else e[key]
            for layer, v in (e.get("layers") or {}).items():
                if layer in LAYERS:
                    r[layer] = v
            changed += 1
    if unmatched or forbidden:
        print("NOT APPLIED (nothing written).")
        for m in unmatched:
            print("  no row matches:", m)
        for m in forbidden:
            print("  Verified needs --allow-verified (independent pass):", m)
        return 1
    write_rows(rows)
    print(f"{changed} row(s) updated from {path}")
    return 0


def set_status(argv: list[str]) -> int:
    rid, status, rest = argv[0], argv[1], argv[2:]
    if status not in STATUSES:
        print(f"status must be one of {STATUSES}")
        return 1
    if status in VERIFIED:
        print("set refuses Verified: use apply --allow-verified from an independent verification pass")
        return 1
    rows = read_rows()
    ids = [k for k in rows if k == rid or k.startswith(rid)]
    if not ids:
        print(f"no requirement matches {rid}")
        return 1
    opts = {rest[i].lstrip("-"): rest[i + 1] for i in range(0, len(rest) - 1, 2)}
    for k in ids:
        rows[k]["status"] = status
        for key in ("files", "tests", "evidence", "limits", "references"):
            if key in opts:
                rows[k]["limitations" if key == "limits" else key] = opts[key]
        for layer in LAYERS:
            if layer in opts:
                rows[k][layer] = opts[layer]
    write_rows(rows)
    print(f"{len(ids)} row(s) -> {status}")
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "summary"
    if cmd == "import":
        return import_fragment(argv[1])
    if cmd == "summary":
        summary()
        return 0
    if cmd == "render":
        render()
        return 0
    if cmd == "check":
        return check()
    if cmd == "apply":
        return apply_updates(argv[1:])
    if cmd == "set":
        return set_status(argv[1:])
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
