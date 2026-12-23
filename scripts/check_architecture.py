"""Import-graph checker for the module boundaries of ``src`` (MASTER_SPEC section 21, "Module boundaries and dependency direction").

What it does
------------
It parses every ``src/**/*.py`` with :mod:`ast` (nothing is imported or executed), resolves absolute and relative ``src.*`` imports to the sub-package they reach, and records each one with its file,
line and whether it is a *module-level* import (run when the module loads) or a *deferred* one (inside a function or an ``if TYPE_CHECKING`` block, run only on use). It then checks the graph against
:data:`LAYERS`, an explicit map from each sub-package to a layer number, and the rule

    a module may import from its own layer and from lower layers, never from a higher one.

Three kinds of finding are produced:

``upward``   an import that goes to a higher layer (a violation of the declared direction);
``cycle``    a strongly connected component of the module-level package graph with more than one package (an import-time cycle risk; deferred imports are drawn separately);
``unmapped`` a sub-package of ``src`` that has no layer (the map must be kept complete).

The map is a statement of the *intended* direction, not a description of what the code does: the code base grew without one, and many ``upward`` findings exist today. They are recorded in
``config/architecture_baseline.json`` (keyed by importing file, imported module and deferred / module-level, so line numbers may move) and the test ``tests/test_architecture.py`` fails on any finding that is not in the
baseline (a new violation) and on any baseline entry that no longer occurs (a fixed one: shrink the baseline with ``--write-baseline``). The baseline is a ratchet, not an approval.

Usage::

    python scripts/check_architecture.py                  # print the report, exit 1 on a finding outside the baseline
    python scripts/check_architecture.py --write-baseline # rewrite config/architecture_baseline.json from the present graph
    python scripts/check_architecture.py --json reports/architecture.json
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "config" / "architecture_baseline.json"

# Layer 0 is the lowest. A package may import only from layers <= its own. The numbers express intent (what should depend on what), grouped by role:
#   0 foundation        helpers with no domain knowledge
#   1 mathematics       probability, statistics, econometrics, control, causal inference
#   2 data / contracts  market data, instruments, ledger, features, stores
#   3 models            pricing, forecasting, signal and model code that works on arrays/frames
#   4 decisions         portfolio construction, risk, back-testing, execution simulation, the engine
#   5 research          machine-learning pipeline, labs (alpha, ML, fundamentals), validation, strategies, the framework
#   6 orchestration     research sessions and database, operations, the asset-class studios, the assistant
#   7 interface         web application, command line
# History of the map: drawn from each package's role; revised once after reading what three packages contain (``ops`` is the research-operations toolkit that ``ml`` and ``framework`` use, so it
# sits at 5; ``algo`` is execution-algorithm formulas, so 3; ``swaps`` is built on the engine's lifecycle, so 4). Nothing else was moved to make a finding disappear.
LAYERS: dict[str, int] = {
    "utils": 0, "references": 0, "numerics": 0,
    "probability": 1, "stats": 1, "econometrics": 1, "causal": 1, "control": 1, "distributed": 1,
    "data": 2, "marketdata": 2, "dataplatform": 2, "instruments": 2, "ledger": 2, "features": 2, "store": 2, "cashflow": 2,
    "models": 3, "derivatives": 3, "signals": 3, "signalbook": 3, "forecast": 3, "equity": 3, "finml": 3, "rl": 3,
    "microstructure": 3, "scenarios": 3, "network": 3, "mathlib": 3, "systemic": 3, "books": 3, "algo": 3,
    "backtest": 4, "engine": 4, "swaps": 4, "portfolio": 4, "risk": 4, "riskengine": 4, "execution_sim": 4,
    "ml": 5, "mllab": 5, "benchmarks": 5, "alphalab": 5, "fundamentals": 5, "validation": 5, "distributional": 5, "strategies": 5, "framework": 5, "universelab": 5,
    "ops": 5, "research": 6, "experiment": 6, "research_db": 6, "assets": 6, "assistant": 6,
    "webapp": 7, "cli": 7, "__main__": 7,
}
ROOT_MODULES = {"__init__": 0, "cli": 7, "__main__": 7}      # modules directly under src/: the entry points; ``src/__init__.py`` is the package initialiser that EVERY import of anything under src executes first, so it is foundation (layer 0)
LAYER_NAMES = {0: "foundation", 1: "mathematics", 2: "data and contracts", 3: "models", 4: "decisions", 5: "research", 6: "orchestration", 7: "interface"}


@dataclass(frozen=True)
class Edge:
    src_file: str          # path relative to the repository root
    line: int
    src_pkg: str
    dst_pkg: str
    dst_module: str
    deferred: bool         # inside a function / TYPE_CHECKING block

    def key(self) -> str:
        return f"{self.src_file} -> {self.dst_module} [{'deferred' if self.deferred else 'module-level'}]"


def _pkg_of(parts: list[str]) -> str:
    """Sub-package of ``src`` that a dotted module path (starting with 'src') belongs to; modules directly under src are their own unit."""
    return parts[1] if len(parts) > 1 else "__init__"


class _Visitor(ast.NodeVisitor):
    def __init__(self, module_parts: list[str], is_init: bool):
        self.mod = module_parts
        self.pkg_parts = module_parts if is_init else module_parts[:-1]
        self.depth = 0                                 # > 0: inside a function or class body method / TYPE_CHECKING
        self.found: list[tuple[int, list[str], bool]] = []

    def _function(self, node):
        self.depth += 1
        self.generic_visit(node)
        self.depth -= 1

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _function

    def visit_If(self, node):
        test = ast.unparse(node.test)
        if test in ("TYPE_CHECKING", "typing.TYPE_CHECKING"):
            self.depth += 1
            for child in node.body:
                self.visit(child)
            self.depth -= 1
            for child in node.orelse:
                self.visit(child)
        else:
            self.generic_visit(node)

    def visit_Import(self, node):
        for a in node.names:
            parts = a.name.split(".")
            if parts[0] == "src":
                self.found.append((node.lineno, parts, self.depth > 0))

    def visit_ImportFrom(self, node):
        if node.level:
            keep = len(self.pkg_parts) - (node.level - 1)
            if keep < 1:
                return
            base = self.pkg_parts[:keep] + (node.module.split(".") if node.module else [])
        elif node.module and node.module.split(".")[0] == "src":
            base = node.module.split(".")
        else:
            return
        if len(base) == 1:                             # ``from src import x`` / ``from .. import x`` at the top: each name is a sub-package or module
            for a in node.names:
                self.found.append((node.lineno, base + [a.name], self.depth > 0))
        else:
            self.found.append((node.lineno, base, self.depth > 0))


def build_edges(src_dir: Path | None = None, repo_root: Path | None = None) -> list[Edge]:
    """Every import between different sub-packages of ``src_dir`` (default: the repository's ``src``)."""
    src = src_dir or ROOT / "src"
    repo = repo_root or src.parent
    edges: list[Edge] = []
    for path in sorted(src.rglob("*.py")):
        rel = path.relative_to(repo)
        parts = list(rel.with_suffix("").parts)
        is_init = parts[-1] == "__init__"
        parts[0] = "src"
        if is_init:
            own = _pkg_of(parts[:-1]) if len(parts) > 2 else "__init__"
        else:
            own = _pkg_of(parts)
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        v = _Visitor(parts[:-1] if is_init else parts, is_init)
        v.visit(tree)
        for line, target, deferred in v.found:
            dst = _pkg_of(target)
            if dst != own:
                edges.append(Edge(str(rel).replace("\\", "/"), line, own, dst, ".".join(target), deferred))
    return edges


def layer_of(pkg: str, layers: dict[str, int]) -> int | None:
    return layers.get(pkg, ROOT_MODULES.get(pkg))


def upward_violations(edges: list[Edge], layers: dict[str, int]) -> list[Edge]:
    out = []
    for e in edges:
        a, b = layer_of(e.src_pkg, layers), layer_of(e.dst_pkg, layers)
        if a is not None and b is not None and b > a:
            out.append(e)
    return out


def strongly_connected(graph: dict[str, set[str]]) -> list[list[str]]:
    """Tarjan's algorithm, iterative; components with more than one node, each sorted."""
    index, low, on, stack, comps, counter = {}, {}, set(), [], [], [0]
    nodes = set(graph) | {w for vs in graph.values() for w in vs}
    for root in sorted(nodes):
        if root in index:
            continue
        work = [(root, iter(sorted(graph.get(root, ()))))]
        index[root] = low[root] = counter[0]
        counter[0] += 1
        stack.append(root)
        on.add(root)
        while work:
            node, it = work[-1]
            advanced = False
            for w in it:
                if w not in index:
                    index[w] = low[w] = counter[0]
                    counter[0] += 1
                    stack.append(w)
                    on.add(w)
                    work.append((w, iter(sorted(graph.get(w, ())))))
                    advanced = True
                    break
                if w in on:
                    low[node] = min(low[node], index[w])
            if advanced:
                continue
            work.pop()
            if work:
                low[work[-1][0]] = min(low[work[-1][0]], low[node])
            if low[node] == index[node]:
                comp = []
                while True:
                    w = stack.pop()
                    on.discard(w)
                    comp.append(w)
                    if w == node:
                        break
                if len(comp) > 1:
                    comps.append(sorted(comp))
    return sorted(comps)


def package_graph(edges: list[Edge], include_deferred: bool) -> dict[str, set[str]]:
    g: dict[str, set[str]] = defaultdict(set)
    for e in edges:
        if include_deferred or not e.deferred:
            g[e.src_pkg].add(e.dst_pkg)
    return dict(g)


def analyse(edges: list[Edge], layers: dict[str, int] | None = None, packages: list[str] | None = None) -> dict:
    layers = layers or LAYERS
    up = upward_violations(edges, layers)
    seen = set(packages or [])
    unmapped = sorted(p for p in seen if layer_of(p, layers) is None)
    return {
        "edges": len(edges),
        "module_level_edges": sum(1 for e in edges if not e.deferred),
        "deferred_edges": sum(1 for e in edges if e.deferred),
        "upward": [
            {"file": e.src_file, "line": e.line, "from": e.src_pkg, "from_layer": layer_of(e.src_pkg, layers), "to": e.dst_pkg, "to_layer": layer_of(e.dst_pkg, layers), "module": e.dst_module, "deferred": e.deferred}
            for e in sorted(up, key=lambda x: (x.src_file, x.line))
        ],
        "cycles_module_level": strongly_connected(package_graph(edges, include_deferred=False)),
        "cycles_including_deferred": strongly_connected(package_graph(edges, include_deferred=True)),
        "unmapped": unmapped,
    }


def violation_keys(report: dict) -> set[str]:
    """One key per (importing file, imported MODULE, deferred or module-level): a second upward import from a file that already has one, and a listed deferred import turned module-level, are new keys."""
    return {f"{u['file']} -> {u['module']} [{'deferred' if u['deferred'] else 'module-level'}]" for u in report["upward"]}


def packages_of(src_dir: Path) -> list[str]:
    names = set()
    for p in src_dir.iterdir():
        if p.is_dir() and (p / "__init__.py").exists():
            names.add(p.name)
        elif p.suffix == ".py":
            names.add(p.stem)
    return sorted(names)


def load_baseline(path: Path = BASELINE) -> set[str]:
    if not path.exists():
        return set()
    return set(json.loads(path.read_text(encoding="utf-8")).get("upward_imports", []))


def load_baseline_cycle(path: Path = BASELINE) -> set[str]:
    if not path.exists():
        return set()
    return set(json.loads(path.read_text(encoding="utf-8")).get("module_level_cycle_packages", []))


def cycle_packages(report: dict) -> set[str]:
    return {p for comp in report["cycles_module_level"] for p in comp}


def compare_to_baseline(report: dict, baseline: set[str], baseline_cycle: set[str] | None = None) -> tuple[list[str], list[str]]:
    """(new findings not in the baseline, baseline entries that no longer occur). A package that joins the import-time cycle is a new finding; one that leaves it is a fixed one."""
    now = violation_keys(report)
    new, fixed = set(now - baseline), set(baseline - now)
    if baseline_cycle is not None:
        cyc = cycle_packages(report)
        new |= {f"import-time cycle gained: {p}" for p in cyc - baseline_cycle}
        fixed |= {f"import-time cycle left: {p}" for p in baseline_cycle - cyc}
    return sorted(new), sorted(fixed)


def summary_by_pair(report: dict) -> list[tuple[str, str, int, int]]:
    pairs: dict[tuple[str, str], list[bool]] = defaultdict(list)
    for u in report["upward"]:
        pairs[(u["from"], u["to"])].append(u["deferred"])
    return sorted(((a, b, len(v), sum(1 for d in v if not d)) for (a, b), v in pairs.items()), key=lambda r: (-r[2], r[0], r[1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--src", type=Path, default=ROOT / "src")
    args = ap.parse_args(argv)
    edges = build_edges(args.src)
    report = analyse(edges, packages=packages_of(args.src))
    new, fixed = compare_to_baseline(report, load_baseline(), load_baseline_cycle())
    print(f"{report['edges']} cross-package imports ({report['module_level_edges']} at module level, {report['deferred_edges']} deferred)")
    print(f"upward imports (against the layer map): {len(report['upward'])} in {len(violation_keys(report))} (importing file, imported module, kind) entries")
    for a, b, n, top in summary_by_pair(report)[:25]:
        print(f"  {a} (layer {layer_of(a, LAYERS)}) -> {b} (layer {layer_of(b, LAYERS)}): {n} imports, {top} at module level")
    print(f"import-time cycles between packages (module-level imports): {report['cycles_module_level']}")
    print(f"cycles when deferred imports are counted too: {report['cycles_including_deferred']}")
    print(f"packages without a layer: {report['unmapped']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"layers": LAYERS, "layer_names": LAYER_NAMES, **report}, indent=1, default=list), encoding="utf-8")
    if args.write_baseline:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        BASELINE.write_text(json.dumps({"note": "Known upward imports (importing file -> imported package) against scripts/check_architecture.py LAYERS. A ratchet: the test fails on any new one and on any that was fixed but left here.", "module_level_cycle_packages": sorted(cycle_packages(report)), "upward_imports": sorted(violation_keys(report))}, indent=1) + "\n", encoding="utf-8")
        print(f"baseline written: {len(violation_keys(report))} entries")
        return 0
    if new:
        print("NEW upward imports not in the baseline:")
        for k in new:
            print("  ", k)
    if fixed:
        print("baseline entries that no longer occur (run --write-baseline):")
        for k in fixed:
            print("  ", k)
    if report["unmapped"]:
        print("unmapped packages must be added to LAYERS")
    return 1 if (new or fixed or report["unmapped"]) else 0


if __name__ == "__main__":
    sys.exit(main())
