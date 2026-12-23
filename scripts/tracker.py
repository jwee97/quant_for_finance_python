#!/usr/bin/env python
"""Requirements tracker: MASTER_SPEC.md -> tracking/requirements.csv -> IMPLEMENTATION_TRACKER.md.

    python scripts/tracker.py sync       # add rows for new spec bullets, keep every manual column, flag rows whose bullet disappeared
    python scripts/tracker.py summary    # actual counts by status (the only completion figures this repository reports)
    python scripts/tracker.py render     # rewrite IMPLEMENTATION_TRACKER.md from the csv
    python scripts/tracker.py check      # fail if a status is unknown, a Verified row lacks evidence, or an evidence path does not exist
    python scripts/tracker.py apply FILE.json [--allow-verified]   # apply a workstream's updates (see below)
    python scripts/tracker.py set ID STATUS [--files a,b] [--tests a,b] [--evidence text] [--limits text]   (ID may be a prefix such as S06. for a block)
    python scripts/tracker.py audit-layers [--json] [--ids] [--strict]   # advisory: non-Verified rows whose layer cells all read yes/n/a, Verified rows with no recorded evidence commit

Additive evidence metadata (optional; see docs/tracker_evidence_semantics.md).  The csv layer columns are NOT reinterpreted: they record which acceptance layers have been built and covered
(a precondition gate for *Verified*), not whether the criterion passed.  Per-layer outcomes and the commit the evidence was obtained on live in the sidecar ``tracking/layer_results.json``
(never in the csv).  An update entry may carry ``"layer_results": {"unit_test": "passed", "numerical": "failed", ...}`` (values: passed, failed, not_assessed, not_applicable,
historical_requires_reverification), ``"evidence_commit": "<sha>"`` and ``"evidence_date": "YYYY-MM-DD"``.  When ``evidence_commit`` is absent, ``git rev-parse HEAD`` at apply time is recorded
and marked ``apply_head`` (where the tracker was updated, not necessarily the tree the tests ran on).  Old update files without these keys apply exactly as before.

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
META = ROOT / "tracking" / "layer_results.json"                                                                              # additive sidecar (never rewrites the csv columns)
LAYER_RESULT_VALUES = ["passed", "failed", "not_assessed", "not_applicable", "historical_requires_reverification"]
VERIFIED_STATUSES = ("Verified", "Existing — verified")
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


def read_meta() -> dict:
    import json

    if not META.exists():
        return {}
    return json.loads(META.read_text(encoding="utf-8")).get("rows", {})


def write_meta(meta: dict) -> None:
    import json

    META.parent.mkdir(parents=True, exist_ok=True)
    doc = {"schema": 1, "note": "Additive evidence metadata; the csv layer columns are not reinterpreted. See docs/tracker_evidence_semantics.md.", "rows": dict(sorted(meta.items()))}
    META.write_text(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def git_head() -> tuple[str, bool]:
    """(HEAD sha or '', working tree dirty).  Empty sha when git is unavailable."""
    import subprocess

    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
        return sha, dirty
    except Exception:
        return "", False


def layers_look_complete(r: dict) -> bool:
    """True when every layer cell reads yes or n/a, i.e. what ``check`` demands of a Verified row (so a reader of the csv alone cannot tell it from one)."""
    return all(r.get(k) in ("yes", "n/a") for k in LAYERS)


def audit_layers(argv: list[str]) -> int:
    import json

    rows, meta = read_rows(), read_meta()
    by_status: dict = {}
    for rid, r in rows.items():
        d = by_status.setdefault(r["status"], {"rows": 0, "all_yes": 0, "yes_or_na": 0, "any_no": 0, "with_layer_results": 0, "with_evidence_commit": 0, "ids_looking_verified": []})
        d["rows"] += 1
        vals = [r[k] for k in LAYERS]
        d["all_yes"] += all(v == "yes" for v in vals)
        d["yes_or_na"] += layers_look_complete(r)
        d["any_no"] += any(v == "no" for v in vals)
        m = meta.get(rid, {})
        d["with_layer_results"] += bool(m.get("layer_results"))
        d["with_evidence_commit"] += bool(m.get("evidence_commit"))
        if r["status"] not in VERIFIED_STATUSES and layers_look_complete(r):
            lr = m.get("layer_results") or {}
            flagged = any(v in ("failed", "not_assessed", "historical_requires_reverification") for v in lr.values())
            if not flagged:
                d["ids_looking_verified"].append(rid)
    misleading = {s: d["ids_looking_verified"] for s, d in by_status.items() if s not in VERIFIED_STATUSES}
    no_commit = [rid for rid, r in rows.items() if r["status"] in VERIFIED_STATUSES and not (meta.get(rid, {}).get("evidence_commit"))]
    inconsistent = [rid for rid, r in rows.items() if r["status"] in VERIFIED_STATUSES
                    and any(v in ("failed", "not_assessed", "historical_requires_reverification") for v in (meta.get(rid, {}).get("layer_results") or {}).values())]
    out = {"rows": len(rows), "by_status": {s: {k: v for k, v in d.items() if k != "ids_looking_verified"} | {"unflagged_looking_verified": len(d["ids_looking_verified"])} for s, d in by_status.items()},
           "non_verified_unflagged_looking_verified": sum(len(v) for v in misleading.values()),
           "verified_without_evidence_commit": len(no_commit), "verified_with_contradicting_layer_results": inconsistent,
           "sidecar_rows": len(meta)}
    if "--json" in argv:
        full = dict(out)
        full["ids_non_verified_looking_verified"] = misleading
        full["ids_verified_without_evidence_commit"] = no_commit
        print(json.dumps(full, indent=1, sort_keys=True, ensure_ascii=False))
    else:
        print(f"layer audit over {len(rows)} rows (advisory; no status is changed)")
        print(f"  {'status':26s} {'rows':>5s} {'all yes':>8s} {'yes/n-a':>8s} {'any no':>7s} {'unflagged looks-verified':>25s} {'layer_results':>14s} {'evid. commit':>13s}")
        for s in STATUSES:
            d = by_status.get(s)
            if d:
                print(f"  {s:26s} {d['rows']:5d} {d['all_yes']:8d} {d['yes_or_na']:8d} {d['any_no']:7d} {len(d['ids_looking_verified']) if s not in VERIFIED_STATUSES else 0:25d} {d['with_layer_results']:14d} {d['with_evidence_commit']:13d}")
        print(f"non-Verified rows whose layer cells all read yes/n-a and carry no failed/not_assessed flag: {out['non_verified_unflagged_looking_verified']}")
        print(f"Verified rows with no recorded evidence_commit: {len(no_commit)} of {sum(1 for r in rows.values() if r['status'] in VERIFIED_STATUSES)}")
        if inconsistent:
            print(f"Verified rows whose layer_results contradict Verified: {inconsistent}")
        if "--ids" in argv:
            for s, ids in misleading.items():
                if ids:
                    print(f"  {s}: {', '.join(ids)}")
    return 1 if ("--strict" in argv and (out["non_verified_unflagged_looking_verified"] or no_commit or inconsistent)) else 0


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
    for rid, m in read_meta().items():                                                     # optional sidecar: validated only when present
        if rid not in rows:
            bad.append(f"layer_results.json: unknown requirement {rid}")
        for k, v in (m.get("layer_results") or {}).items():
            if k not in LAYERS or v not in LAYER_RESULT_VALUES:
                bad.append(f"layer_results.json: {rid}: invalid layer result {k}={v!r}")
    for b in bad:
        print(b)
    print(f"{len(bad)} problem(s) in {len(rows)} rows")
    return 1 if bad else 0


def render_layer_section(rows) -> list[str]:
    """Additive section: what the layer cells do and do not say, and the recorded per-layer results (sidecar).  The matrix above is unchanged."""
    meta = read_meta()
    ok = [rid for rid in rows if meta.get(rid, {}).get("layer_results")]
    out = ["", "## Layer results and evidence commits (additive)", "",
           "The ✓ / · / – marks in the matrix above record which acceptance layers have been built and covered by tests (the precondition `tracker.py check` enforces for *Verified*); they do not record that the",
           "criterion passed, and a row that failed independent verification keeps its marks. Per-layer outcomes (passed, failed, not_assessed, not_applicable, historical_requires_reverification) and the commit the",
           "evidence was obtained on are recorded in `tracking/layer_results.json` when an update supplies them; rows without an entry are *legacy* (unclassified, nothing is inferred). See `docs/tracker_evidence_semantics.md`.", "",
           "| Status | Rows | Layer cells all yes / n-a | With recorded layer results | With recorded evidence commit |", "|---|---|---|---|---|"]
    for st in STATUSES:
        rs = [r for r in rows.values() if r["status"] == st]
        out.append(f"| {st} | {len(rs)} | {sum(layers_look_complete(r) for r in rs)} | {sum(bool(meta.get(r['id'], {}).get('layer_results')) for r in rs)} | {sum(bool(meta.get(r['id'], {}).get('evidence_commit')) for r in rs)} |")
    if ok:
        out += ["", "| ID | Status | " + " | ".join(LAYERS) + " | Evidence commit | Source |", "|---|---|" + "---|" * (len(LAYERS) + 2)]
        for rid in ok:
            m = meta[rid]
            lr = m["layer_results"]
            out.append(f"| {rid} | {rows[rid]['status']} | " + " | ".join(lr.get(k, "") for k in LAYERS) + f" | {m.get('evidence_commit', '')[:12]} | {m.get('evidence_commit_source', '')} |")
    return out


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
    lines += render_layer_section(rows)
    MD.write_text("\n".join(lines) + "\n")
    print(f"wrote {MD.relative_to(ROOT) if MD.is_relative_to(ROOT) else MD}")


def apply_updates(argv: list[str]) -> int:
    import json

    path, allow = argv[0], "--allow-verified" in argv
    entries = json.loads(Path(path).read_text())
    rows = read_rows()
    unmatched, forbidden, changed = [], [], 0
    meta = read_meta()
    head, dirty = git_head()
    import datetime as _dt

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
        lr = e.get("layer_results") or {}
        badlr = [f"{k}={v!r}" for k, v in lr.items() if k not in LAYERS or v not in LAYER_RESULT_VALUES]
        if badlr:
            unmatched.append(f"{e['match']} (invalid layer_results {badlr}; layers {LAYERS}, values {LAYER_RESULT_VALUES})")
            continue
        for k in hit:
            r = rows[k]
            m = meta.setdefault(k, {})
            if lr:
                m["layer_results"] = {**m.get("layer_results", {}), **lr}
            if e.get("evidence_commit"):
                m["evidence_commit"], m["evidence_commit_source"], m["evidence_tree_dirty"] = e["evidence_commit"], "explicit", False
            elif head:
                m["evidence_commit"], m["evidence_commit_source"], m["evidence_tree_dirty"] = head, "apply_head", dirty
            m["evidence_date"] = e.get("evidence_date") or _dt.datetime.now(_dt.timezone.utc).date().isoformat()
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
    write_meta(meta)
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
    elif cmd == "audit-layers":
        sys.exit(audit_layers(sys.argv[2:]))
    elif cmd == "set":
        set_status(sys.argv[2:])
    else:
        raise SystemExit(__doc__)
