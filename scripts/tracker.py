#!/usr/bin/env python
"""Requirements tracker: MASTER_SPEC.md -> tracking/requirements.csv -> IMPLEMENTATION_TRACKER.md.

    python scripts/tracker.py sync       # add rows for new spec bullets, keep every manual column, flag rows whose bullet disappeared
    python scripts/tracker.py summary    # actual counts by status (the only completion figures this repository reports)
    python scripts/tracker.py render     # rewrite IMPLEMENTATION_TRACKER.md from the csv
    python scripts/tracker.py check      # fail if a status is unknown, a Verified row lacks evidence, or an evidence path does not exist
    python scripts/tracker.py apply FILE.json [--allow-verified]   # apply a workstream's updates (see below)
    python scripts/tracker.py set ID STATUS [--files a,b] [--tests a,b] [--evidence text] [--limits text]   (ID may be a prefix such as S06. for a block)

``apply`` reads a JSON list of ``{"section": "S08", "match": "<regex on the requirement text>", "status": ..., "files": [...], "tests": [...], "evidence": "...", "limitations": "...", "references": "...",
"layers": {"backend": "yes", ...}}``. A workstream that implemented something may set *Implemented — unverified*, *In progress*, *Blocked* or *Failed verification*; only an independent verification pass, run with
``--allow-verified``, may set *Verified*/*Existing — verified*. Every entry must match at least one row; unmatched entries are reported and nothing is written.

Requirement IDs are ``S<section>.<subsection>.<n>``: the section of MASTER_SPEC.md, the ``###`` subsection (0 when there is none) and the bullet's position within it. Reordering bullets
in the spec renumbers them, so append new bullets at the end of a subsection.
"""

from __future__ import annotations

import csv
import re
import sys
from collections import Counter, OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC, CSV, MD = ROOT / "MASTER_SPEC.md", ROOT / "tracking" / "requirements.csv", ROOT / "IMPLEMENTATION_TRACKER.md"
STATUSES = ["Not started", "Existing — unverified", "Existing — verified", "In progress", "Implemented — unverified", "Verified", "Blocked", "Failed verification"]
LAYERS = ["backend", "api", "ui", "unit_test", "integration_test", "numerical", "empirical", "docs"]                         # each: yes / no / n/a
COLUMNS = ["id", "section", "subsection", "text", "status", *LAYERS, "files", "tests", "references", "evidence", "limitations", "candidates"]
FIRST, LAST = 5, 23                                                                                                           # sections whose bullets are requirements


def parse_spec() -> "OrderedDict[str, dict]":
    out: "OrderedDict[str, dict]" = OrderedDict()
    section, sub, n = 0, "", 0
    sec_title = ""
    for line in SPEC.read_text().splitlines():
        m = re.match(r"^## (\d+)\. (.*)", line)
        if m:
            section, sec_title, sub, n = int(m.group(1)), m.group(2).strip(), "", 0
            continue
        m = re.match(r"^### ([\d.]+) ?(.*)", line)
        if m and FIRST <= section <= LAST:
            sub, n = m.group(1), 0
            sub_title = m.group(2).strip()
            sec_title_full = f"{sec_title} / {sub_title}" if sub_title else sec_title
            out[f"__title__{section}.{sub}"] = {"title": sec_title_full}
            continue
        if FIRST <= section <= LAST and line.startswith("- "):
            n += 1
            subkey = sub.split(".")[-1] if sub else "0"
            rid = f"S{section:02d}.{subkey}.{n:02d}"
            out[rid] = {"id": rid, "section": f"{section}. {sec_title}", "subsection": sub, "text": line[2:].strip()}
    return OrderedDict((k, v) for k, v in out.items() if not k.startswith("__title__"))


def read_rows() -> "OrderedDict[str, dict]":
    rows: "OrderedDict[str, dict]" = OrderedDict()
    if CSV.exists():
        with CSV.open(newline="") as f:
            for r in csv.DictReader(f):
                rows[r["id"]] = r
    return rows


def write_rows(rows) -> None:
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows.values():
            w.writerow({c: r.get(c, "") for c in COLUMNS})


def sync() -> None:
    spec, rows = parse_spec(), read_rows()
    added = removed = changed = 0
    for rid, s in spec.items():
        if rid not in rows:
            rows[rid] = {**{c: "" for c in COLUMNS}, **s, "status": "Not started", **{k: "no" for k in LAYERS}}
            added += 1
        elif rows[rid]["text"] != s["text"]:
            rows[rid]["text"] = s["text"]
            rows[rid]["limitations"] = (rows[rid].get("limitations", "") + " [spec text changed: re-verify]").strip()
            changed += 1
    for rid in list(rows):
        if rid not in spec:
            rows[rid]["limitations"] = (rows[rid].get("limitations", "") + " [bullet no longer in MASTER_SPEC.md]").strip()
            removed += 1
    write_rows(OrderedDict(sorted(rows.items())))
    print(f"{len(spec)} spec bullets; {added} rows added, {changed} texts changed, {removed} orphaned")


def counts(rows) -> Counter:
    return Counter(r["status"] for r in rows.values())


def summary() -> None:
    rows = read_rows()
    c = counts(rows)
    total = len(rows)
    print(f"requirements (spec bullets, sections {FIRST}-{LAST}): {total}")
    for s in STATUSES:
        print(f"  {s:26s} {c.get(s, 0):4d}")
    bad = {s: n for s, n in c.items() if s not in STATUSES}
    if bad:
        print("  UNKNOWN STATUS:", bad)
    by_sec: dict = {}
    for r in rows.values():
        by_sec.setdefault(r["section"], Counter())[r["status"]] += 1
    print("\nby section (verified+existing-verified / total):")
    for sec, cc in by_sec.items():
        print(f"  {sec[:62]:62s} {cc.get('Verified', 0) + cc.get('Existing — verified', 0):3d} / {sum(cc.values()):3d}   blocked {cc.get('Blocked', 0)}")


def check() -> int:
    rows, bad = read_rows(), []
    for rid, r in rows.items():
        if r["status"] not in STATUSES:
            bad.append(f"{rid}: unknown status {r['status']!r}")
        if r["status"] in ("Verified", "Existing — verified"):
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
    c = counts(rows)
    lines = ["# IMPLEMENTATION_TRACKER", "", "Generated by `python scripts/tracker.py render` from `tracking/requirements.csv` (edit the csv or use `tracker.py set`, not this file). The denominator is the number of",
             "bullets in `MASTER_SPEC.md` sections 5–23; nothing here is a percentage of anything else.", "", "## Counts", "", "| Status | Requirements |", "|---|---|"]
    lines += [f"| {s} | {c.get(s, 0)} |" for s in STATUSES] + [f"| **Total** | **{len(rows)}** |", ""]
    lines += ["## Acceptance criteria for *Verified*", "",
              "A row may be *Verified* only if each applicable layer below is `yes` (or `n/a` with a reason in `limitations`), the evidence column names the command and result, and `tests` lists files that exist:",
              "backend · api · ui · unit_test · integration_test · numerical (analytical/limiting/recovery) · empirical (only for empirical claims, on non-synthetic data and out of sample) · docs.", "",
              "## Requirements traceability matrix", ""]
    sec = None
    for r in rows.values():
        if r["section"] != sec:
            sec = r["section"]
            lines += ["", f"### {sec}", "", "| ID | Requirement | Status | B | A | U | UT | IT | NV | EV | D | Files | Tests | Evidence / limitation |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        mark = lambda v: {"yes": "✓", "no": "·", "n/a": "–"}.get(v, v)
        note = (r["evidence"] + (" — " if r["evidence"] and r["limitations"] else "") + r["limitations"]).replace("|", "/")
        lines.append(f"| {r['id']} | {r['text'][:90].replace('|', '/')} | {r['status']} | " + " | ".join(mark(r[k]) for k in LAYERS) + f" | {r['files'].replace(',', '<br>')} | {r['tests'].replace(',', '<br>')} | {note[:200]} |")
    MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {MD.relative_to(ROOT)}")


def apply_updates(argv: list[str]) -> int:
    import json

    path, allow = argv[0], "--allow-verified" in argv
    entries = json.loads(Path(path).read_text())
    rows = read_rows()
    unmatched, forbidden, changed = [], [], 0
    for e in entries:
        sec, rx = e.get("section", ""), e["match"]
        hit = [k for k, r in rows.items() if k.startswith(sec) and re.search(rx, r["text"])]
        if not hit:
            unmatched.append(e["match"])
            continue
        if e.get("status") in ("Verified", "Existing — verified") and not allow:
            forbidden.append(e["match"])
            continue
        if e.get("status") not in STATUSES:
            unmatched.append(f"{e['match']} (unknown status {e.get('status')!r})")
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


def set_status(argv: list[str]) -> None:
    rid, status, rest = argv[0], argv[1], argv[2:]
    if status not in STATUSES:
        raise SystemExit(f"status must be one of {STATUSES}")
    rows = read_rows()
    ids = [k for k in rows if k == rid or k.startswith(rid)]
    if not ids:
        raise SystemExit(f"no requirement matches {rid}")
    opts = {}
    for i in range(0, len(rest), 2):
        opts[rest[i].lstrip("-")] = rest[i + 1]
    for k in ids:
        rows[k]["status"] = status
        for key in ("files", "tests", "evidence", "limits", "references", "candidates"):
            if key in opts:
                rows[k]["limitations" if key == "limits" else key] = opts[key]
        for layer in LAYERS:
            if layer in opts:
                rows[k][layer] = opts[layer]
    write_rows(rows)
    print(f"{len(ids)} row(s) -> {status}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if cmd == "sync":
        sync()
    elif cmd == "summary":
        summary()
    elif cmd == "render":
        render()
    elif cmd == "check":
        sys.exit(check())
    elif cmd == "apply":
        sys.exit(apply_updates(sys.argv[2:]))
    elif cmd == "set":
        set_status(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
