#!/usr/bin/env python
"""Phase II consolidation: merge the three planning parts into one normalised requirement set and generate the planning documents.

Inputs (read only): ``docs/phase_ii/part_{a,b,c}/requirements_{a,b,c}.csv`` and the part audits, programme skeletons and data-source notes; ``tracking/requirements.csv`` (read only, to resolve original ids).
Outputs (deterministic, no timestamps): ``docs/phase_ii/merged_requirements.csv`` (the fragment imported by ``scripts/phase2_tracker.py import``) and the root documents
``PHASE_II_SOURCE_AUDIT.md``, ``PHASE_II_MASTER_SPEC.md``, ``PHASE_II_ARCHITECTURE.md``, ``PHASE_II_IMPLEMENTATION_PLAN.md``, ``PHASE_II_RESEARCH_PROGRAMMES.md``, ``PHASE_II_DATA_REQUIREMENTS.md``
(hand-written text lives in ``docs/phase_ii/templates/*.md`` with ``{{block}}`` placeholders that this script fills from the merged data, so counts and tables can never drift from the csv).

    python scripts/phase2_consolidate.py            # write the fragment and the documents
    python scripts/phase2_consolidate.py --check    # exit 1 when a committed output differs from a regeneration (staleness guard) or the merged set is invalid

Normalisation rules (every one is recorded in the master specification, section "Duplicate and overlap resolution"):
  * ``depends_on`` separators are unified to ``;`` and the literal ``none`` is dropped (part B used ``,``; parts A and B wrote ``none``).
  * Parts A and B wrote free text in ``overlaps_original``. The ids that exist in tracking/requirements.csv are extracted (ranges such as ``S08.0.01-S08.0.24`` expanded) into ``related_original`` and the full text is kept
    in ``overlap_notes``; ``overlaps_original`` stays empty for them: their rows are the REMAINDER not covered by those originals (the authors' own statement), so they are not restatements. Part C wrote clean ids and keeps them.
  * ``section`` and ``subsection`` get one scheme (``NN. Title`` and ``NN.SS Name``).
  * The three consolidation rows are 'Excluded — consolidation'; the vol-cube calibration row P30.6.06 is Blocked; every Blocked row carries its data requirement as reason.
  * Explicit cross-part dependencies (CROSS_PART_DEPENDS) are added where two parts touch the same object.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import re
import sys
from collections import OrderedDict, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "docs" / "phase_ii"
TEMPLATES = PHASE / "templates"
FRAGMENT = PHASE / "merged_requirements.csv"
ORIGINAL = ROOT / "tracking" / "requirements.csv"

_spec = importlib.util.spec_from_file_location("phase2_tracker", ROOT / "scripts" / "phase2_tracker.py")
p2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p2)

PARTS = {"a": PHASE / "part_a" / "requirements_a.csv", "b": PHASE / "part_b" / "requirements_b.csv", "c": PHASE / "part_c" / "requirements_c.csv"}
SECTION_TITLES = {24: "Research Data Infrastructure", 25: "Unified Experiment Orchestration", 26: "End-to-End Empirical Research", 27: "Advanced Market Microstructure",
                  28: "Advanced Statistical Learning", 29: "Advanced Time-Series Modelling", 30: "Additional Mathematical Models", 31: "Mathematical Visualisation"}

EXCLUDE_CONSOLIDATION = {
    "P27.8.05": "Consolidation of duplicate Almgren-Chriss and zero-intelligence-book code: adds no capability (regression-verified refactor); kept as a work item, out of the denominator (decision CP-01).",
    "P28.4.04": "Consolidation of four Diebold-Mariano code paths behind one signature: adds no capability (regression-verified refactor); kept as a work item, out of the denominator (decision CP-01).",
    "P28.5.01": "Consolidation of the block-bootstrap index kernels into one: adds no capability (regression-verified refactor); kept as a work item, out of the denominator (decision CP-01).",
    "P30.2.05": "Decision record, not a capability (INAPPROPRIATE_OR_REDUNDANT): no standalone neural HJB/BSDE solver is created; the constraint is enforced through the benchmark policy registry (P25.06.01); kept visible, out of the denominator (decision CP-01).",
}
BLOCK_OVERRIDE = {"P30.6.06": "Blocked: no cap/floor or swaption volatility cube on the platform and no free source provides one (docs/free_data.md); needs an owner decision on a licensed data source (OD-14). Mathematical calibration on synthetic vols is P30.6.03 and is not blocked."}
CROSS_PART_DEPENDS = {                       # id -> extra depends_on ids, with the decision id that explains it in the master specification
    "P26.00.04": (["P28.4.03", "P28.5.02"], "CP-02"),
    "P24.09.01": (["P27.1.01"], "CP-03"),
    "P27.1.04": (["P24.09.01"], "CP-03"),
    "P24.14.02": (["P31.1.01"], "CP-04"),
    "P30.6.06": (["P24.05.01"], "CP-06"),
}
REMOVE_DEPENDS = {"P24.05.01": (["P24.12.01"], "CP-05")}      # id -> depends_on edges dropped to break a cycle found in the merged graph
CROSS_PART_NOTES = {
    "CP-01": "P27.8.05, P28.4.04, P28.5.01 are redundancy-consolidation rows and P30.2.05 is a decision record (all INAPPROPRIATE_OR_REDUNDANT). They restate neither an original nor each other, but add no capability: they are 'Excluded — consolidation' (visible work items, out of the denominator, never Verified here). P30.2.05 was counted by part C and is excluded here by the same rule (consolidator's judgement). Alternative if the owner prefers them counted: denominator +4 (OD-04).",
    "CP-02": "P26.00.04 (programme-level dependence-aware inference helpers) now depends on P28.4.03 (independent verification of DM/Clark-West/HLN) and P28.5.02 (independent verification of dependent-bootstrap coverage): programmes must not use inference helpers that have not been verified. P26.00.04 did not depend on anything in part A; part B owns the verification rows, so there is one implementation and one verification, not two.",
    "CP-03": "One event schema and one event store: P27.1.01 defines the canonical MBO message schema, P24.09.01 stores event-level data (Parquet by instrument and date) using that schema, and the P27.1.04 file loader writes into that store. Without this link part A and part B would each define an event format.",
    "CP-05": "Cycle in part A: P24.05.01 (dataset catalogue) depended on P24.12.01 (lineage graph) which depends on P24.05.01. The edge P24.05.01 -> P24.12.01 is dropped: the catalogue lists each version with its single parent (already provided by DatasetVersions.lineage); the multi-parent lineage graph (P24.12.01) extends the catalogue, not the other way round. Found by the acyclicity check of this script, not by the authors.",
    "CP-06": "Resolution of the `X:` notes of roadmap_c.md (Section 24 data, Section 25 orchestration, benchmark gates). They do not occur in requirements_c.csv. By design Section 30/31 library rows are tier 1 (no certificate, never promotable; architecture section 3.4) and need no Section 25 or gate rows. The one real cross-part dependency is empirical calibration: audit S30 section 5 says it stays Blocked until Section 24 provides a dataset contract, so P30.6.06 now depends on P24.05.01 (dataset catalogue and versions). Any Section 30 model later run as a formal study goes through the DAG (P25.01.04, P25.06.01) like any other component.",
    "CP-04": "P24.14.02 (dataset provenance labels: historical, live, user, synthetic) depends on P31.1.01 (viz origin object: analytical, synthetic, empirical) so the two taxonomies share one origin object (kind + source id + method key + seed or dataset id + as-of); a dataset label maps onto 'empirical' or 'synthetic' and never the reverse.",
}

_ID = re.compile(r"S\d{2}\.\d+\.\d{2}")
_RANGE = re.compile(r"(S\d{2})\.(\d+)\.(\d{1,2})\s*-\s*(?:(S\d{2})\.(\d+)\.)?(\d{1,2})")


def key_of(i: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", i)]


def original_ids() -> list[str]:
    with ORIGINAL.open(newline="") as f:
        return [r["id"] for r in csv.DictReader(f)]


def extract_original_ids(text: str, orig: set[str]) -> list[str]:
    """Original ids named in a free-text note: explicit ids, plus ranges (S08.0.01-S08.0.24, S21.0.16-18, S09.0.8-11) expanded to the ids that exist."""
    found: set[str] = set(m for m in _ID.findall(text) if m in orig)
    for m in _RANGE.finditer(text):
        s1, mid1, lo, s2, mid2, hi = m.groups()
        if s2 and (s2 != s1 or mid2 != mid1):
            continue
        for n in range(int(lo), int(hi) + 1):
            cand = f"{s1}.{mid1}.{n:02d}"
            if cand in orig:
                found.add(cand)
    return sorted(found, key=key_of)


def _split_ids(cell: str) -> list[str]:
    return [x for x in re.split(r"\s*[;,]\s*", (cell or "").strip()) if x and x.lower() != "none"]


def load_parts() -> "OrderedDict[str, dict]":
    rows: "OrderedDict[str, dict]" = OrderedDict()
    for part, path in PARTS.items():
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                if r["id"] in rows:
                    raise ValueError(f"ID collision between parts: {r['id']}")
                r = dict(r)
                r["_part"] = part
                rows[r["id"]] = r
    return rows


def _section(r: dict) -> tuple[int, str, str]:
    n = int(re.match(r"P(\d{2})", r["id"]).group(1))
    sub = r["subsection"].strip()
    if r["_part"] == "a":
        num, _, name = sub.partition(" ")
        sub = f"{n}.{num} {name}".strip()
    elif r["_part"] == "c":
        sub = sub if sub.startswith(str(n)) else f"{n}.{sub}"
    return n, f"{n}. {SECTION_TITLES[n]}", sub


def merged_rows() -> "OrderedDict[str, dict]":
    orig = set(original_ids())
    rows = load_parts()
    out: "OrderedDict[str, dict]" = OrderedDict()
    for rid, r in rows.items():
        n, sec, sub = _section(r)
        o = {c: r.get(c, "") for c in p2.PLAN_COLUMNS}
        o.update(section=sec, subsection=sub, related_original="", overlap_notes="", limitations="")
        o["depends_on"] = ";".join(_split_ids(r["depends_on"]))
        if r["_part"] in ("a", "b"):
            notes = r["overlaps_original"].strip()
            o["overlaps_original"] = ""
            o["overlap_notes"] = "" if notes.lower() == "none" else notes
            o["related_original"] = ";".join(extract_original_ids(notes, orig))
        else:
            o["overlaps_original"] = ";".join(_split_ids(r["overlaps_original"]))
        if rid in EXCLUDE_CONSOLIDATION:
            o["status"], o["limitations"] = p2.EXCLUDED, EXCLUDE_CONSOLIDATION[rid]
        if rid in BLOCK_OVERRIDE:
            o["status"], o["limitations"] = "Blocked", BLOCK_OVERRIDE[rid]
        elif o["status"] == "Blocked":
            o["limitations"] = "Blocked: " + (r["data_requirements"].strip() or "see roadmap blockers")
        if rid in CROSS_PART_DEPENDS:
            extra, _ = CROSS_PART_DEPENDS[rid]
            o["depends_on"] = ";".join(dict.fromkeys(_split_ids(o["depends_on"]) + extra))
        if rid in REMOVE_DEPENDS:
            gone, _ = REMOVE_DEPENDS[rid]
            o["depends_on"] = ";".join(d for d in _split_ids(o["depends_on"]) if d not in gone)
        o["_n"], o["_part"] = n, r["_part"]
        out[rid] = o
    ordered = sorted(out.values(), key=lambda r: (r["_n"], key_of(r["id"])))
    return OrderedDict((r["id"], r) for r in ordered)


# ---------------------------------------------------------------- graph

def graph(rows) -> tuple[dict[str, list[str]], dict[str, int]]:
    deps = {rid: p2.ids_in(r["depends_on"]) for rid, r in rows.items()}
    unknown = [(a, d) for a, ds in deps.items() for d in ds if d not in rows]
    if unknown:
        raise ValueError(f"depends_on does not resolve: {unknown[:5]}")
    level: dict[str, int] = {}
    remaining = set(rows)
    while remaining:
        ready = [r for r in remaining if all(d in level for d in deps[r])]
        if not ready:
            raise ValueError(f"dependency cycle among {sorted(remaining)[:8]}")
        for r in ready:
            level[r] = 1 + max((level[d] for d in deps[r]), default=0)
        remaining -= set(ready)
    return deps, level


def critical_path(rows, deps, level) -> list[str]:
    end = max(level, key=lambda r: (level[r], [-x for x in key_of(r)]))
    path = [end]
    while deps[path[-1]]:
        path.append(max(deps[path[-1]], key=lambda d: (level[d], [-x for x in key_of(d)])))
    return path[::-1]


# ---------------------------------------------------------------- markdown helpers

def demote(text: str, by: int, drop_title: bool = True) -> str:
    out, fence = [], False
    for i, line in enumerate(text.splitlines()):
        if line.startswith("```"):
            fence = not fence
        if drop_title and i == 0 and line.startswith("# "):
            continue
        if not fence and line.startswith("#"):
            line = "#" * by + line
        out.append(line)
    return "\n".join(out).strip("\n")


def md_table(head: list[str], body: list[list]) -> str:
    esc = lambda v: str(v).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(esc(c) for c in r) + " |" for r in body])


def counted(rows):
    return [r for r in rows.values() if r["status"] not in p2.NOT_COUNTED]


def b_counts(rows) -> str:
    from collections import Counter
    secs = sorted({r["_n"] for r in rows.values()})
    stat = [s for s in p2.STATUSES if s not in p2.NOT_COUNTED]
    body = []
    for n in secs:
        sub = [r for r in rows.values() if r["_n"] == n]
        c = Counter(r["status"] for r in sub)
        body.append([f"{n}. {SECTION_TITLES[n]}", len(sub)] + [c.get(s, 0) for s in stat] + [c.get(p2.EXCLUDED, 0), c.get(p2.COVERED, 0), len([r for r in sub if r["status"] not in p2.NOT_COUNTED])])
    tot = Counter(r["status"] for r in rows.values())
    body.append(["**Total**", len(rows)] + [tot.get(s, 0) for s in stat] + [tot.get(p2.EXCLUDED, 0), tot.get(p2.COVERED, 0), len(counted(rows))])
    return md_table(["Section", "Rows in file"] + stat + ["Excluded (consolidation)", "Covered by original (pointer)", "**Counted**"], body)


def b_class_priority(rows) -> str:
    from collections import Counter
    cl = Counter(r["classification"] for r in counted(rows))
    pr = Counter(r["priority"] for r in counted(rows))
    secs = sorted({r["_n"] for r in rows.values()})
    body = [[x, cl.get(x, 0)] for x in p2.CLASSIFICATIONS]
    t1 = md_table(["Classification (counted rows)", "Rows"], body)
    t2 = md_table(["Priority (counted rows)", "Rows"], [[x, pr.get(x, 0)] for x in p2.PRIORITIES])
    body3 = []
    for n in secs:
        c = Counter(r["classification"] for r in counted(rows) if r["_n"] == n)
        body3.append([f"{n}"] + [c.get(x, 0) for x in p2.CLASSIFICATIONS])
    t3 = md_table(["Section"] + [x.replace("_", " ").title() for x in p2.CLASSIFICATIONS], body3)
    return "\n\n".join([t1, t2, "By section and classification:\n\n" + t3])


def b_requirements(rows) -> str:
    out, sec, sub = [], None, None
    for r in rows.values():
        if r["section"] != sec:
            sec = r["section"]
            out.append(f"\n## {sec}\n")
            sub = None
        if r["subsection"] != sub:
            sub = r["subsection"]
            out.append(f"\n### {sub}\n")
        out.append(f"#### {r['id']} | {r['classification']} | {r['priority'] or '-'} | {r['status']}\n")
        out.append(f"**Requirement.** {r['text']}\n")
        out.append(f"**Acceptance criteria.** {r['acceptance_criteria']}\n")
        rows_md = [("Overlaps (restated by this row; covered by the original)", r["overlaps_original"]), ("Related originals (context; this row is the remainder)", r["related_original"]),
                   ("Overlap notes (audit statement)", r["overlap_notes"]), ("Existing modules", r["existing_modules"]), ("Existing tests", r["existing_tests"]), ("Depends on", r["depends_on"]),
                   ("References", r["references"]), ("Verification methods", r["verification_methods"]), ("Data requirements", r["data_requirements"]), ("Workstream", r["workstream"]),
                   ("Reason (Blocked or excluded)", r["limitations"])]
        out += [f"- {k}: {v}" for k, v in rows_md if v]
        out.append("")
    return "\n".join(out)


def b_dup_resolution(rows) -> str:
    pointers = [r for r in rows.values() if r["status"] == p2.COVERED]
    nso = [r for r in rows.values() if "new_scope_over_original" in r["text"] + r["limitations"] and r["status"] not in p2.NOT_COUNTED]
    ex = [r for r in rows.values() if r["status"] == p2.EXCLUDED]
    parts = []
    parts.append("### Excluded consolidation rows\n\n" + md_table(["Row", "Decision", "Reason"], [[r["id"], "Excluded — consolidation (out of the denominator)", r["limitations"]] for r in ex]))
    changed = {"CP-01": ", ".join(EXCLUDE_CONSOLIDATION)}
    for i, (extra, d) in CROSS_PART_DEPENDS.items():
        changed[d] = (changed.get(d, "") + ("; " if d in changed else "") + f"{i} += {' '.join(extra)}")
    for i, (gone, d) in REMOVE_DEPENDS.items():
        changed[d] = f"{i} -= {' '.join(gone)}"
    parts.append("### Cross-part links and graph repairs (decisions CP-01 to CP-06)\n\n" + md_table(["Decision", "Rows changed", "Reason"], [[k, changed.get(k, ""), v] for k, v in CROSS_PART_NOTES.items()]))
    parts.append(f"### Part-C pointer rows 'Covered by original' ({len(pointers)}, excluded from the denominator)\n\nEach is a pointer to original rows that already own the capability; verify the original row, never the pointer.\n\n"
                 + md_table(["Row", "Original rows", "Capability"], [[r["id"], r["overlaps_original"], r["text"][:150]] for r in pointers]))
    parts.append(f"### Rows kept as counted with `new_scope_over_original` ({len(nso)})\n\nThe original row stays under its own id and status; the Phase II row covers a different obligation and says which.\n\n"
                 + md_table(["Row", "Original rows", "New scope (reason, verbatim from the row)"], [[r["id"], r["overlaps_original"], r["text"][r["text"].find("[new_scope_over_original"):]] for r in nso]))
    ra = [r for r in rows.values() if r["related_original"]]
    parts.append(f"### Related originals (parts A and B)\n\n{len(ra)} counted or excluded rows name original rows that they relate to without restating (`related_original`; the free-text statement of what the original covers and what is new is kept in `overlap_notes`). "
                 "Where an original row is Implemented-unverified, Failed verification or In progress, the Phase II row never marks it Verified; the original row keeps its own remediation and verification path (the owner's rule: do not mark existing requirements as Verified because a new implementation exists).")
    return "\n\n".join(parts)


def b_waves(rows) -> str:
    deps, level = graph(rows)
    by: dict[int, list[str]] = defaultdict(list)
    for r, l in level.items():
        by[l].append(r)
    body = [[l, len(v), " ".join(sorted(v, key=key_of))] for l, v in sorted(by.items())]
    cp = critical_path(rows, deps, level)
    return md_table(["Level", "Rows", "Row ids (rows within a level can run in parallel in different workstreams)"], body) + f"\n\nLongest dependency chain ({len(cp)} rows): " + " -> ".join(cp) + "."


def b_section_edges(rows) -> str:
    deps, _ = graph(rows)
    cnt: dict[tuple[int, int], int] = defaultdict(int)
    for a, ds in deps.items():
        for d in ds:
            if rows[a]["_n"] != rows[d]["_n"]:
                cnt[(rows[a]["_n"], rows[d]["_n"])] += 1
    lines = ["```mermaid", "flowchart LR"] + [f"  S{n}[\"S{n} {SECTION_TITLES[n]}\"]" for n in sorted(SECTION_TITLES)]
    lines += [f"  S{d} -->|{c} edges| S{a}" for (a, d), c in sorted(cnt.items())] + ["```"]
    body = [[f"S{a} depends on S{d}", c] for (a, d), c in sorted(cnt.items())]
    return "\n".join(lines) + "\n\nCross-section dependency edges (computed from `depends_on`):\n\n" + md_table(["Edge", "Count"], body)


def b_workstreams(rows) -> str:
    _, level = graph(rows)
    ws: dict[str, list[str]] = defaultdict(list)
    for r in rows.values():
        ws[r["workstream"]].append(r["id"])
    body = [[w, len(v), f"{min(level[i] for i in v)}-{max(level[i] for i in v)}", v[0] + (" ... " + v[-1] if len(v) > 1 else "")] for w, v in sorted(ws.items())]
    return md_table(["Workstream", "Rows", "Dependency levels spanned", "First ... last row"], body)


def b_blocked(rows) -> str:
    return md_table(["Row", "Class", "Reason (verbatim from limitations)"], [[r["id"], r["classification"], r["limitations"]] for r in rows.values() if r["status"] == "Blocked"])


def b_p0(rows) -> str:
    return md_table(["Row", "Class", "Status", "Requirement"], [[r["id"], r["classification"], r["status"], r["text"][:140]] for r in rows.values() if r["priority"] == "P0" and r["status"] not in p2.NOT_COUNTED])


def b_data_by_section(rows) -> str:
    out, sec = [], None
    for r in rows.values():
        if r["section"] != sec:
            sec = r["section"]
            out += ["", f"### {sec}", "", "| Row | Status | Data requirement (verbatim) |", "|---|---|---|"]
        out.append(f"| {r['id']} | {r['status']} | {r['data_requirements'].replace('|', '/').replace(chr(10), ' ') or '-'} |")
    return "\n".join(out)


def b_programme_verdict(rows) -> str:
    text = (PHASE / "part_a" / "programmes_s26.md").read_text()
    body = []
    for m in re.finditer(r"## Programme (\d+): (.+?)\n\n\* \*\*Data verdict\*\*: (\S+)", text):
        k = int(m.group(1))
        ids = [r for r in rows.values() if r["id"].startswith(f"P26.{k:02d}.")]
        body.append([k, m.group(2), m.group(3), ", ".join(f"{r['id'][-2:]}:{r['status']}" for r in ids)])
    return md_table(["#", "Programme", "Data verdict (part A audit)", "Row status (.01 protocol .02 simulation .03 historical .04 report)"], body)


def b_audit(name: str):
    def f(rows):
        sec = {"s24": ("a", 24), "s25": ("a", 25), "s26": ("a", 26), "s27": ("b", 27), "s28": ("b", 28), "s29": ("b", 29), "s30": ("c", 30), "s31": ("c", 31)}[name]
        return demote((PHASE / f"part_{sec[0]}" / f"audit_{name}.md").read_text(), 2)
    return f


def b_file(path: str, by: int):
    return lambda rows: demote((PHASE / path).read_text(), by)


def b_audit_counts(rows) -> str:
    from collections import Counter
    body = []
    for n in sorted(SECTION_TITLES):
        c = Counter(r["classification"] for r in counted(rows) if r["_n"] == n)
        body.append([f"S{n} {SECTION_TITLES[n]}", sum(c.values())] + [c.get(x, 0) for x in p2.CLASSIFICATIONS])
    return md_table(["Section (counted rows)", "Total"] + [x.replace("_", " ").title() for x in p2.CLASSIFICATIONS], body)


def b_cross_part_ids(rows) -> str:
    return md_table(["Decision", "Explanation"], [[k, v] for k, v in CROSS_PART_NOTES.items()])


BLOCKS = {"counts": b_counts, "class_priority": b_class_priority, "requirements": b_requirements, "dup_resolution": b_dup_resolution, "waves": b_waves, "section_edges": b_section_edges,
          "workstreams": b_workstreams, "blocked": b_blocked, "p0": b_p0, "data_by_section": b_data_by_section, "programme_verdict": b_programme_verdict, "audit_counts": b_audit_counts,
          "cross_part_ids": b_cross_part_ids,
          **{f"audit_{s}": b_audit(s) for s in ("s24", "s25", "s26", "s27", "s28", "s29", "s30", "s31")},
          "programmes_body": b_file("part_a/programmes_s26.md", 1), "data_sources_body": b_file("part_a/data_sources_s24.md", 1), "roadmap_a": b_file("part_a/roadmap_a.md", 2),
          "roadmap_b": b_file("part_b/roadmap_b.md", 2), "roadmap_c": b_file("part_c/roadmap_c.md", 2)}

DOCS = {"PHASE_II_SOURCE_AUDIT.md": "source_audit.md", "PHASE_II_MASTER_SPEC.md": "master_spec.md", "PHASE_II_ARCHITECTURE.md": "architecture.md", "PHASE_II_IMPLEMENTATION_PLAN.md": "implementation_plan.md",
        "PHASE_II_RESEARCH_PROGRAMMES.md": "research_programmes.md", "PHASE_II_DATA_REQUIREMENTS.md": "data_requirements.md", "PHASE_II_OPEN_ITEMS.md": "open_items.md"}


def render_template(name: str, rows) -> str:
    text = (TEMPLATES / name).read_text()

    def sub(m):
        k = m.group(1)
        if k not in BLOCKS:
            raise KeyError(f"template {name}: unknown block {k}")
        return BLOCKS[k](rows)

    return re.sub(r"\{\{(\w+)\}\}", sub, text).rstrip("\n") + "\n"


def fragment_text(rows) -> str:
    import io
    buf = io.StringIO()
    cols = p2.PLAN_COLUMNS + ["limitations"]
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows.values():
        w.writerow({c: r.get(c, "") for c in cols})
    return buf.getvalue()


def outputs(rows) -> dict[Path, str]:
    out = {FRAGMENT: fragment_text(rows)}
    for doc, tpl in DOCS.items():
        out[ROOT / doc] = render_template(tpl, rows)
    return out


def validate(rows) -> list[str]:
    problems, orig = [], set(original_ids())
    graph(rows)
    for rid, r in rows.items():
        if rid in orig:
            problems.append(f"{rid} equals an original id")
        if r["status"] == "Blocked" and not r["limitations"].strip():
            problems.append(f"{rid}: Blocked without reason")
    return problems


def main(argv: list[str]) -> int:
    rows = merged_rows()
    bad = validate(rows)
    outs = outputs(rows)
    if "--check" in argv:
        for path, text in outs.items():
            if not path.exists() or path.read_text() != text:
                bad.append(f"stale or missing: {path.relative_to(ROOT)}")
        for b in bad:
            print(b)
        print(f"{len(bad)} problem(s)")
        return 1 if bad else 0
    if bad:
        print("\n".join(bad))
        return 1
    for path, text in outs.items():
        path.write_text(text)
        print("wrote", path.relative_to(ROOT), hashlib.sha256(text.encode()).hexdigest()[:12])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
