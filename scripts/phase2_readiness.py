"""Generated tables of PHASE_II_WAVE1_READINESS.md (owner return list items 4, 5, 7 and 11), so that the document cannot go stale.

Everything between ``<!-- BEGIN GENERATED:name -->`` and ``<!-- END GENERATED:name -->`` in ``PHASE_II_WAVE1_READINESS.md`` is produced here from

* ``tracking/phase_ii_requirements.csv`` (P0/P1 identifiers, statuses, workstreams, dependency graph, critical paths);
* ``scripts/check_architecture.py`` (the import graph of ``src``: the module-level cycle, the packages that can reach it, the simulation of the proposed new packages, the exact LAYERS diff);
* ``docs/phase_ii/wave1_reference_register.csv`` (the reference register).

Nothing is hand-copied. This script only READS the tracker, the source tree and the architecture checker; it writes only the marked blocks of the readiness document.

    python scripts/phase2_readiness.py --check    # exit 1 and name the stale block when the document differs from what the sources now produce
    python scripts/phase2_readiness.py --write    # rewrite the marked blocks
    python scripts/phase2_readiness.py --print NAME
"""

from __future__ import annotations

import argparse
import csv
import difflib
import importlib.util
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "PHASE_II_WAVE1_READINESS.md"
REGISTER = ROOT / "docs" / "phase_ii" / "wave1_reference_register.csv"
ARCH = ROOT / "scripts" / "check_architecture.py"
ID_RX = re.compile(r"P\d{2}\.\d+\.\d{2}")

LADDER = ("identified", "bibliographically verified", "methodologically reviewed", "implemented", "numerically reproduced", "empirically replicated", "extended")
UNVERIFIED = "UNVERIFIED REFERENCE"

# Proposed new packages (owner decisions OD-15 and OD-24). ``imports`` is the complete module-level import allowlist proposed for the package; ``layer`` is the proposed LAYERS entry.
PROPOSED = OrderedDict([
    ("dataplatform", {"layer": 2, "imports": ("utils", "data"), "merged": True,
                      "role": "MERGED (P24.01.01-.03, P24.02.01, P24.06.01): provider registry, rights registry, immutable raw store, quality framework; its real module-level imports are utils and data, and marketdata/instruments are imported lazily (OD-01, OD-02, OD-03, OD-09, OD-24)"}),
    ("rates", {"layer": 3, "imports": ("utils", "references", "numerics", "probability", "stats", "econometrics", "control"),
               "role": "short-rate and curve models (Vasicek, CIR moved by re-export, Hull-White, HJM, LMM), discount-callable interfaces (OD-15)"}),
])


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


p2 = _load("phase2_tracker")
pc = _load("phase2_consolidate")
ca = _load("check_architecture")


def md_table(head: list[str], body: list[list]) -> str:
    esc = lambda v: str(v).replace("|", "/").replace("\n", " ")
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(esc(c) for c in r) + " |" for r in body])


def rows() -> "OrderedDict[str, dict]":
    return p2.read_rows()


def p01(rs) -> list[dict]:
    """The rows with priority P0 or P1 that are counted (consolidation rows and original-row pointers carry no priority and are excluded by status)."""
    return [r for r in rs.values() if r["priority"] in ("P0", "P1") and r["status"] not in p2.NOT_COUNTED]


def key_of(i: str) -> list[int]:
    return [int(x) for x in re.findall(r"\d+", i)]


def short(text: str, n: int = 78) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


# ------------------------------------------------------------------------------------------------------------------ P0 / P1 tables
def gen_counts(rs) -> str:
    sel = p01(rs)
    stat = [s for s in p2.STATUSES if s not in p2.NOT_COUNTED]
    c = Counter((r["priority"], r["status"]) for r in sel)
    body = [[p, sum(c[(p, s)] for s in stat)] + [c[(p, s)] for s in stat] for p in ("P0", "P1")]
    body.append(["**P0+P1**", len(sel)] + [sum(c[(p, s)] for p in ("P0", "P1")) for s in stat])
    counted = p2.counted(rs)
    other = Counter(r["priority"] for r in counted)
    head = ["Priority", "Rows"] + stat
    tail = f"\nAll counted Phase II rows by priority: P0 {other['P0']}, P1 {other['P1']}, P2 {other['P2']}, P3 {other['P3']} (total {len(counted)}). The CSV has {len(rs)} rows; {len(rs) - len(counted)} are consolidation work items or pointers to original rows and are not counted."
    return md_table(head, body) + "\n" + tail


def gen_p01_tables(rs) -> str:
    by: dict = defaultdict(list)
    for r in p01(rs):
        by[r["section"]].append(r)
    out = []
    for sec in sorted(by, key=lambda s: int(re.match(r"\d+", s).group())):
        lst = sorted(by[sec], key=lambda r: key_of(r["id"]))
        out.append(f"**Section {sec}** ({len(lst)} rows: P0 {sum(r['priority'] == 'P0' for r in lst)}, P1 {sum(r['priority'] == 'P1' for r in lst)})\n")
        out.append(md_table(["Id", "Pri", "Status", "Workstream", "depends_on", "Requirement (abridged)"],
                            [[r["id"], r["priority"], r["status"], r["workstream"], r["depends_on"].replace(";", ", ") or "none", short(r["text"])] for r in lst]))
        out.append("")
    return "\n".join(out).rstrip()


# ------------------------------------------------------------------------------------------------------------------ dependency graph
def _levels(ids, deps) -> dict[str, int]:
    level: dict[str, int] = {}
    remaining = set(ids)
    while remaining:
        ready = [r for r in remaining if all(d in level for d in deps[r])]
        if not ready:
            raise ValueError(f"dependency cycle among {sorted(remaining)[:8]}")
        for r in ready:
            level[r] = 1 + max((level[d] for d in deps[r]), default=0)
        remaining -= set(ready)
    return level


def _chain(end: str, deps, level) -> list[str]:
    path = [end]
    while deps[path[-1]]:
        path.append(max(deps[path[-1]], key=lambda d: (level[d], [-x for x in key_of(d)])))
    return path[::-1]


def graph_data(rs) -> dict:
    deps, level = pc.graph(rs)
    S = {r["id"] for r in p01(rs)}
    rdeps = {i: [d for d in deps[i] if d in S] for i in S}
    rlevel = _levels(S, rdeps)
    end_r = max(rlevel, key=lambda r: (rlevel[r], [-x for x in key_of(r)]))
    end_f = max(level, key=lambda r: (level[r], [-x for x in key_of(r)]))
    end_p = max(S, key=lambda r: (level[r], [-x for x in key_of(r)]))
    closure: set[str] = set()
    stack = list(S)
    while stack:
        x = stack.pop()
        for d in deps[x]:
            if d not in closure:
                closure.add(d)
                stack.append(d)
    return {"deps": deps, "level": level, "S": S, "rdeps": rdeps, "rlevel": rlevel, "chain_restricted": _chain(end_r, rdeps, rlevel),
            "chain_to_p01": _chain(end_p, deps, level), "chain_full": _chain(end_f, deps, level), "pulled_in": sorted(closure - S, key=key_of)}


def gen_graph(rs) -> str:
    g = graph_data(rs)
    S, rlevel, level = g["S"], g["rlevel"], g["level"]
    by_level: dict[int, list[str]] = defaultdict(list)
    for i in S:
        by_level[rlevel[i]].append(i)
    lines = [f"The graph has one node per row of `tracking/phase_ii_requirements.csv` ({len(rs)} rows) and one edge per `depends_on` entry; it is acyclic. {len(S)} rows are P0 or P1.\n",
             "**P0/P1-restricted graph** (edges between P0/P1 rows only; level = longest chain from a P0/P1 row without a P0/P1 prerequisite):\n",
             md_table(["Level", "Rows", "P0/P1 row ids"], [[k, len(v), " ".join(sorted(v, key=key_of))] for k, v in sorted(by_level.items())]), ""]

    def chain_text(c):
        return " -> ".join(c)

    lines += [f"* Longest chain inside the P0/P1 subgraph ({len(g['chain_restricted'])} rows): `{chain_text(g['chain_restricted'])}`.",
              f"* Longest chain in the FULL graph that ends at a P0/P1 row ({len(g['chain_to_p01'])} rows; it passes through P2/P3 rows where the dependency requires it): `{chain_text(g['chain_to_p01'])}`.",
              f"* Longest chain in the full graph overall ({len(g['chain_full'])} rows): `{chain_text(g['chain_full'])}`.",
              f"* Rows that are NOT P0/P1 but are transitive prerequisites of some P0/P1 row ({len(g['pulled_in'])}): {' '.join(g['pulled_in']) or 'none'}. They cannot be skipped if their dependants are to be built.",
              "* P0/P1 rows without any prerequisite (can start first): " + " ".join(sorted((i for i in S if not g["deps"][i]), key=key_of)) + ".", ""]
    # Mermaid, grouped by section
    by_sec: dict[str, list[str]] = defaultdict(list)
    for i in sorted(S, key=key_of):
        by_sec[rs[i]["section"].split(".")[0]].append(i)
    node = lambda i: "n" + i.replace(".", "_")
    mm = ["```mermaid", "flowchart LR"]
    for sec in sorted(by_sec, key=int):
        mm.append(f'  subgraph S{sec}["Section {sec}"]')
        for i in by_sec[sec]:
            mm.append(f'    {node(i)}["{i} {rs[i]["priority"]}"]')
        mm.append("  end")
    for i in sorted(S, key=key_of):
        for d in g["rdeps"][i]:
            mm.append(f"  {node(d)} --> {node(i)}")
    mm.append("  classDef p0 fill:#f9d6d5,stroke:#a33;")
    mm.append("  class " + ",".join(node(i) for i in sorted(S, key=key_of) if rs[i]["priority"] == "P0") + " p0;")
    mm.append("```")
    lines += ["Restricted graph (arrows point from prerequisite to dependant; P0 rows are shaded):", ""] + mm
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------------------ architecture
def _graphs():
    edges = ca.build_edges()
    g = ca.package_graph(edges, include_deferred=False)
    cyc = ca.strongly_connected(g)
    members = set(sum(cyc, []))
    rev: dict[str, set[str]] = defaultdict(set)
    for a, bs in g.items():
        for b in bs:
            rev[b].add(a)
    seen, stack = set(members), list(members)
    while stack:
        x = stack.pop()
        for y in rev.get(x, ()):
            if y not in seen:
                seen.add(y)
                stack.append(y)
    return edges, g, cyc, members, seen


def _with_new(edges, extra: list[tuple[str, str]]):
    return edges + [ca.Edge("SIMULATED", 0, a, b, f"src.{b}", False) for a, b in extra]


def simulate(edges, name: str, layer: int, imports, layers) -> dict:
    """Worst case for a new package at ``layer``: every existing package at the same or a higher layer imports it at module level (the layer rule allows exactly that), and it imports its allowlist."""
    importers = [p for p, l in layers.items() if l >= layer and p not in PROPOSED and p != "__main__" and p not in imports]      # a package on the allowlist must NOT import the new one back (same-layer imports go one way only)
    extra = [(p, name) for p in importers] + [(name, d) for d in imports]
    new_layers = {**layers, name: layer}
    report = ca.analyse(_with_new(edges, extra), new_layers, [*layers, name])
    own_up = [u for u in report["upward"] if u["file"] == "SIMULATED"]
    return {"importers": len(importers), "cycles": report["cycles_module_level"], "own_upward": own_up}


def layers_diff() -> str:
    text = ARCH.read_text()
    new = text
    for pkg, spec in PROPOSED.items():
        if spec.get("merged"):
            continue
        marker = {2: '"store": 2, "cashflow": 2,', 3: '"books": 3, "algo": 3,'}[spec["layer"]]
        assert new.count(marker) == 1, marker
        new = new.replace(marker, marker + f' "{pkg}": {spec["layer"]},')
    return "".join(difflib.unified_diff(text.splitlines(True), new.splitlines(True), "a/scripts/check_architecture.py", "b/scripts/check_architecture.py", n=0))


def gen_layers(rs) -> str:
    edges, g, cyc, members, reach = _graphs()
    layers = ca.LAYERS
    base = [sorted(c) for c in cyc]
    lines = [f"Baseline (current tree, `python scripts/check_architecture.py`): {len(edges)} cross-package imports; module-level import cycle(s): `{base}`.", "",
             f"Packages that can reach that cycle by module-level imports ({len(reach)}): {', '.join(sorted(reach))}. A new package P joins the cycle only if it can reach the cycle AND the cycle can reach it; "
             "every package at a higher layer may legally import P, so the cycle reaches P as soon as one cycle member does. The safe rule is therefore: **a new package may import at module level only packages outside this set.**", "",
             "Layer 0-3 packages outside the set (the permitted import targets): " + ", ".join(sorted(p for p, l in layers.items() if l <= 3 and p not in reach)) + ".", "",
             "Simulation, worst case (every package at the same or a higher layer, except the allowlisted packages themselves, imports the new package at module level; the new package imports exactly its allowlist). Result must equal the baseline cycle and must add no upward import. Rule that goes with it: a package on an allowlist never imports the new package back:", ""]
    body = []
    for name, spec in PROPOSED.items():
        s = simulate(edges, name, spec["layer"], spec["imports"], layers)
        bad = [d for d in spec["imports"] if d in reach]
        body.append([name, spec["layer"], ", ".join(spec["imports"]), s["importers"], "none" if not bad else ", ".join(bad), "unchanged" if [sorted(c) for c in s["cycles"]] == base else "CHANGED", len(s["own_upward"])])
    lines.append(md_table(["Package", "Layer", "Module-level import allowlist", "Simulated importers", "Allowlist members that reach the cycle", "Cycle", "Upward imports of its own"], body))
    lines += ["", "Negative controls (the simulation must detect a package that WOULD join the cycle):", ""]
    ctrl = []
    for label, name, layer, imports in (("dataplatform that also imported `marketdata` at module level (it imports it lazily)", "dataplatform", 2, (*PROPOSED["dataplatform"]["imports"], "marketdata")),
                                        ("rates that also imports `derivatives` (a cycle member)", "rates", 3, (*PROPOSED["rates"]["imports"], "derivatives"))):
        s = simulate(edges, name, layer, imports, layers)
        grown = sorted(set(sum(map(list, s["cycles"]), [])) - members)
        ctrl.append([label, "joins the cycle: " + ", ".join(grown) if grown else "NOT DETECTED", len(s["own_upward"])])
    lines.append(md_table(["Variant", "Result", "Upward imports of its own"], ctrl))
    lines += ["", "Exact proposed `LAYERS` diff (not applied). `experiment: 6` and `dataplatform: 2` are already merged into `LAYERS`, so only `rates` remains to be added; the `dataplatform` row above is an after-the-fact check of the merged package against the same rule:", "", "```diff", layers_diff().rstrip(), "```"]
    return "\n".join(lines)



# ------------------------------------------------------------------------------------------------------------------ identity demonstration (OD-05)
def gen_identity_demo(rs) -> str:
    """Observed, deterministic evidence for the OD-05 section: which edits of a synthetic bundle change the CURRENT ``ExperimentManager`` data key and which change a content hash
    (the existing ``ml.provenance.input_manifest`` is used as the prototype of the proposed ``dataset_hash``). Read-only; no database is touched."""
    import numpy as np
    import pandas as pd

    sys.path.insert(0, str(ROOT))
    from src.framework.data import MarketBundle
    from src.ml import provenance as pv

    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(0)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (400, 3)), axis=0)), index=idx, columns=list("ABC"))

    def make(**over) -> MarketBundle:
        base = dict(prices=px, returns=px.pct_change().fillna(0.0), investable=pd.DataFrame(True, index=idx, columns=px.columns), volume=pd.DataFrame(1e6, index=idx, columns=px.columns),
                    macro=pd.DataFrame({"vix": np.linspace(10, 30, 400)}, index=idx), macro_meta={"vix": {"release_lag_days": 1}}, asset_class={c: "equity" for c in px.columns}, name="demo")
        base.update(over)
        return MarketBundle(**base)

    key = lambda b: f"{b.name}|{b.prices.shape}|{b.index[0].date()}|{b.index[-1].date()}|{b.as_market().data_version}"
    chash = lambda b: pv.input_manifest(b)["sha256"]
    ref = make()
    px_old = px.copy()
    px_old.iloc[10, 0] *= 1.5                                   # row 10 of 400: far outside the last 250 rows the current key hashes
    macro2 = ref.macro.copy()
    macro2.iloc[5, 0] += 1.0
    inv2 = ref.investable.copy()
    inv2.iloc[3, 1] = False
    cases = [("one price changed in row 10 of 400 (outside the last 250 rows)", make(prices=px_old)),
             ("every volume value changed", make(volume=ref.volume + 5.0)),
             ("one macro value changed (restated)", make(macro=macro2)),
             ("macro release lag changed 1 -> 5 days", make(macro_meta={"vix": {"release_lag_days": 5}})),
             ("one investable flag changed", make(investable=inv2)),
             ("asset class label changed", make(asset_class={c: "etf" for c in px.columns})),
             ("bundle renamed only (contents identical)", make(name="renamed"))]
    body = []
    for label, b in cases:
        body.append([label, "yes" if key(b) == key(ref) else "no", "yes" if chash(b) == chash(ref) else "no"])
    return md_table(["Edit of a 400 x 3 synthetic bundle", "Current data key unchanged (stale reuse possible)", "Content hash unchanged"], body)

# ------------------------------------------------------------------------------------------------------------------ reference register
def read_register() -> list[dict]:
    with REGISTER.open(newline="") as f:
        return list(csv.DictReader(f))


NO_REFERENCE = re.compile(r"^(not applicable|none)\b", re.I)


INTERNAL = re.compile(r"^(PHASE_II_[A-Z_]+\.md|docs/|src/|scripts/|tests/|tracking/|data/)")      # repository documents and paths are not research references


def fragments(cell: str) -> list[str]:
    return [x.strip() for x in cell.split(";") if x.strip() and not INTERNAL.match(x.strip())]


def register_coverage(rs) -> list[tuple[str, str]]:
    """(row id, fragment) pairs of P0/P1 reference cells that no register entry matches (empty list = complete)."""
    reg = read_register()
    rx = [re.compile(e["match"]) for e in reg]
    missing = []
    for r in p01(rs):
        cell = r["references"].strip()
        if not cell or NO_REFERENCE.match(cell):
            continue
        for frag in fragments(cell):
            if not any(x.search(frag) for x in rx):
                missing.append((r["id"], frag))
    return missing


def gen_register(rs) -> str:
    reg = read_register()
    sel = p01(rs)
    body = []
    for e in reg:
        rx = re.compile(e["match"])
        cited = sorted({r["id"] for r in sel if any(rx.search(f) for f in fragments(r["references"]))}, key=key_of)
        body.append([e["key"], e["citation"], e["kind"], e["status"], e["doi"] or "none", e["evidence"], ", ".join(cited) if cited else "(none of P0/P1)"])
    counts = Counter(e["status"] for e in reg)
    head = ", ".join(f"{s}: {counts.get(s, 0)}" for s in (*LADDER, UNVERIFIED) if counts.get(s, 0))
    return f"{len(reg)} register entries. Status counts: {head}.\n\n" + md_table(["Key", "Citation as cited by the requirement rows", "Kind", "Status", "DOI / identifier", "Evidence", "Cited by P0/P1 rows"], body)


# ------------------------------------------------------------------------------------------------------------------ document plumbing
GENERATORS = {"counts": gen_counts, "p01_tables": gen_p01_tables, "graph": gen_graph, "layers": gen_layers, "register": gen_register, "identity_demo": gen_identity_demo}


def block_rx(name: str):
    return re.compile(rf"(<!-- BEGIN GENERATED:{name} -->\n)(.*?)(\n<!-- END GENERATED:{name} -->)", re.S)


def expected_blocks() -> dict[str, str]:
    rs = rows()
    return {n: f(rs) for n, f in GENERATORS.items()}


def render(text: str, blocks: dict[str, str]) -> str:
    for name, body in blocks.items():
        rx = block_rx(name)
        if not rx.search(text):
            raise SystemExit(f"{DOC.name} has no GENERATED:{name} block")
        text = rx.sub(lambda m: m.group(1) + body + m.group(3), text, count=1)
    return text


def stale_blocks(text: str | None = None) -> list[str]:
    text = DOC.read_text() if text is None else text
    out = []
    for name, body in expected_blocks().items():
        m = block_rx(name).search(text)
        if not m or m.group(2) != body:
            out.append(name)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--print", dest="show", default=None)
    a = ap.parse_args(argv)
    blocks = expected_blocks()
    if a.show:
        print(blocks[a.show])
        return 0
    if a.write:
        DOC.write_text(render(DOC.read_text(), blocks))
        print(f"rewrote {len(blocks)} generated blocks in {DOC.name}")
        return 0
    stale = stale_blocks()
    missing = register_coverage(rows())
    for n in stale:
        print(f"STALE: block '{n}' of {DOC.name}: run python scripts/phase2_readiness.py --write")
    for rid, frag in missing:
        print(f"REGISTER GAP: {rid}: {frag[:100]}")
    print(f"{len(stale)} stale block(s), {len(missing)} unregistered reference(s)")
    return 1 if stale or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
