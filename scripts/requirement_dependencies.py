#!/usr/bin/env python
"""Lightweight requirement dependency inventory and regression-impact flagging.

    python scripts/requirement_dependencies.py [generate]      # write tracking/requirement_dependencies.json and docs/requirement_dependencies.md
    python scripts/requirement_dependencies.py generate --check  # exit 1 when the committed JSON does not cover the same 474 ids / modules table as a fresh build
    python scripts/requirement_dependencies.py impact --paths src/utils/timeparse.py src/benchmarks/policy.py [--json] [--status Verified]
    python scripts/requirement_dependencies.py impact --since <commit> [--json]

What it is.  A READ of the repository, built with ``ast`` and text matching; nothing is executed or imported from ``src`` and nothing in the tracker is ever written.  For each of the rows of
``tracking/requirements.csv`` it records (a) its declared files and tests, (b) the static import closure of its declared ``src`` modules (``import`` / ``from ... import`` statements anywhere in a
file, relative imports resolved; dynamic ``importlib`` use, ``__import__`` and string-keyed registries are NOT seen; implicit execution of parent-package ``__init__`` files is not followed unless
imported explicitly), (c) the import closure of the ``src`` modules its test files import (the code the existing evidence actually exercised), and the categories below.

Categories (all matched on the row's declared files, its closure or its requirement text; a match is a DEPENDENCY, not a defect and not evidence):
  research contracts      src/research/contracts.py, adapters.py (typed research objects and the adapters that build them)
  provenance/availability timeparse, PitStore and the point-in-time modules, lineage, provenance, datalayer, universe_pit, integrity, units
  benchmark policies      src/benchmarks/policy.py and runners.py, src/mllab/gate.py; policy ids that appear literally in the row's declared files
  statistical inference   keyword families (e-processes, Diebold-Mariano, bootstrap, FDR/multiple testing, HAC, conformal, ...) found in the row's declared files and text
  api routes              ``/api/...`` literals in src/webapp modules (f-string prefixes expanded with the module's ROUTES tuple): routes of declared webapp modules, and of webapp modules that import a declared module
  frontend consumers      static js files declared by the row, and js files whose ``/api/`` literals hit those routes
  hand-offs               rows of the workspace that is a ``from``/``to`` of an entry of ``workspaces_api.HANDOFFS`` (basis "section"), or rows that declare a hand-off module (basis "file")
  verification evidence   tests listed (existing / missing), independent ``test_verify_*`` files, ``evidence_commit`` from ``tracking/layer_results.json`` when recorded, commit hashes quoted in the
                          evidence text (unstructured), and the last commit that changed the row in ``tracking/requirements.csv``

``impact`` lists rows whose declared files or tests contain a changed path (``direct``), whose declared-source import closure contains it (``transitive``), or whose tests' import closure contains it
(``evidence_only``: the row's own code does not import it but the tests that support its evidence do).  It only FLAGS evidence for review: it never changes a status, never downgrades and never promotes.
``evidence_vs_change`` compares the evidence reference time (the recorded evidence commit, else the last commit that changed the row) with the commit time of the last change to the path
(uncommitted changes count as now).  ``predates`` means review is advised; ``not_before`` means the evidence is not older than the change (still not a proof that it covers it).
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKER = ROOT / "tracking" / "requirements.csv"
META = ROOT / "tracking" / "layer_results.json"
OUT_JSON = ROOT / "tracking" / "requirement_dependencies.json"
OUT_MD = ROOT / "docs" / "requirement_dependencies.md"
SCHEMA = 1

CONTRACT_MODULES = ("src/research/contracts.py", "src/research/adapters.py")
PROVENANCE_MODULES = ("src/utils/timeparse.py", "src/fundamentals/pitstore.py", "src/fundamentals/pit.py", "src/fundamentals/lineage.py", "src/assets/provenance.py", "src/research/datalayer.py",
                      "src/research/universe_pit.py", "src/research/integrity.py", "src/research/units.py", "src/research/store.py")
BENCHMARK_MODULES = ("src/benchmarks/policy.py", "src/benchmarks/runners.py", "src/mllab/gate.py")
HANDOFF_MODULES = ("src/webapp/handoff.py", "src/webapp/workspaces_api.py", "src/webapp/integration_api.py", "src/webapp/integration_inputs.py", "src/webapp/portfolio_engine_integration.py",
                   "src/webapp/static/integration_handoffs.js", "src/webapp/static/workspaces.js")
INFERENCE = {
    "e-process / confidence sequence": r"e[-_ ]?process|confidence[-_ ]sequence|\bsequential_evidence\b|\bville\b|betting",
    "Diebold-Mariano / paired loss test": r"diebold|\bdm_test\b|paired_loss_test|skill_test",
    "bootstrap / resampling": r"bootstrap|stationary_bootstrap|block_bootstrap|jackknife",
    "multiple testing / FDR": r"benjamini|\bfdr\b|e-?bh\b|holm|bonferroni|\blord\b|saffron|multiple[-_ ]test|reality[-_ ]check|\bspa\b|romano",
    "HAC / Newey-West": r"newey|\bhac\b|heteroskedasticity[-_ ]and[-_ ]autocorrelation",
    "conformal prediction": r"conformal|\baci\b",
    "deflated Sharpe / selection bias": r"deflated[-_ ]sharpe|probabilistic[-_ ]sharpe|\bdsr\b|\bpbo\b|backtest[-_ ]overfit",
    "permutation / randomisation test": r"permutation[-_ ]test|randomi[sz]ation[-_ ]test|placebo",
    "cointegration / unit root": r"cointegrat|engle[-_ ]granger|johansen|\badf\b|dickey",
    "likelihood ratio / information criteria": r"likelihood[-_ ]ratio|\baic\b|\bbic\b|information criteri",
    "Bayesian model comparison": r"bayes factor|marginal likelihood|bayesian model (?:averaging|comparison|selection)",
}
API_RE = re.compile(r"/api/[A-Za-z0-9_\-/]*")
COMMIT_IN_TEXT = re.compile(r"(?:commit|at|@|sha)\s+(?=[0-9a-f]*\d)[0-9a-f]{7,40}\b")


# ---------------------------------------------------------------------------------------------------------------------------------------------- git helpers
def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except Exception:
        return ""


def head() -> tuple[str, bool]:
    sha = git("rev-parse", "HEAD").strip()
    dirty = bool(git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!tracking/requirement_dependencies.json", ":!docs/requirement_dependencies.md").strip())
    return sha, dirty


def commit_time(rev: str) -> int | None:
    out = git("show", "-s", "--format=%ct", rev).strip()
    return int(out) if out.isdigit() else None


def row_last_changed() -> dict:
    """{row id: (commit sha, commit time)} of the newest commit whose diff adds a line for the row in tracking/requirements.csv (a proxy for 'the row's evidence was last touched')."""
    out = git("log", "--format=COMMIT %H %ct", "-p", "-U0", "--no-color", "--", "tracking/requirements.csv")
    res: dict = {}
    sha, ts = "", 0
    for line in out.splitlines():
        if line.startswith("COMMIT "):
            parts = line[7:].split()
            sha, ts = parts[0], int(parts[1])
        elif line.startswith("+S") and "," in line:
            rid = line[1:line.index(",")]
            if rid not in res:                                              # git log lists newest first
                res[rid] = (sha, ts)
    return res


# ---------------------------------------------------------------------------------------------------------------------------------------------- import graph
class Graph:
    """Static module-level import graph of src/**/*.py (edges to other src modules only)."""

    def __init__(self) -> None:
        self.files = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py") if "__pycache__" not in p.parts)
        self.by_dotted = {self.dotted(f): f for f in self.files}
        self._edges: dict = {}
        self._closure: dict = {}

    @staticmethod
    def dotted(path: str) -> str:
        p = path[:-3].replace("/", ".")
        return p[: -len(".__init__")] if p.endswith(".__init__") else p

    def imports_of(self, path: str) -> list:
        """Direct src-module imports of a python file (src or tests), sorted, resolved to repository paths."""
        if path in self._edges:
            return self._edges[path]
        try:
            tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        except (OSError, SyntaxError, UnicodeDecodeError):
            self._edges[path] = []
            return []
        pkg = self.dotted(path).split(".")
        if not path.endswith("__init__.py"):
            pkg = pkg[:-1]
        found: set = set()

        def add(name: str) -> bool:
            f = self.by_dotted.get(name)
            if f:
                found.add(f)
            return bool(f)

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name == "src" or a.name.startswith("src."):
                        add(a.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    base = pkg[: len(pkg) - (node.level - 1)] if node.level - 1 <= len(pkg) else []
                    mod = ".".join(base + ([node.module] if node.module else []))
                else:
                    mod = node.module or ""
                if not (mod == "src" or mod.startswith("src.")):
                    continue
                for a in node.names:
                    if not add(f"{mod}.{a.name}"):
                        add(mod)
        out = sorted(found - {path})
        self._edges[path] = out
        return out

    def closure(self, start: str) -> frozenset:
        """All src modules reachable from ``start`` (excluding ``start`` itself unless a cycle returns to it)."""
        if start in self._closure:
            return self._closure[start]
        seen: set = set()
        stack = list(self.imports_of(start))
        while stack:
            m = stack.pop()
            if m in seen:
                continue
            seen.add(m)
            stack.extend(self.imports_of(m))
        res = frozenset(seen)
        self._closure[start] = res
        return res

    def closure_of(self, starts) -> frozenset:
        acc: set = set()
        for s in starts:
            acc |= self.closure(s)
        return frozenset(acc - set(starts))


# ---------------------------------------------------------------------------------------------------------------------------------------------- webapp routes, hand-offs, policies
def _consts(node) -> list:
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def webapp_routes(g: Graph) -> dict:
    """{webapp module path: {'routes': [...], 'prefixes': [...]}}.  A '/api/' literal ending in '/' (or the constant head of an f-string) is a prefix; a module-level ROUTES tuple of plain names expands each prefix."""
    res: dict = {}
    for f in g.files:
        if not f.startswith("src/webapp/") or "/static/" in f:
            continue
        try:
            tree = ast.parse((ROOT / f).read_text(encoding="utf-8"))
        except (OSError, SyntaxError):
            continue
        routes, prefixes, names = set(), set(), []
        for node in ast.walk(tree):
            if isinstance(node, ast.JoinedStr):
                head_ = node.values[0] if node.values else None
                if isinstance(head_, ast.Constant) and isinstance(head_.value, str) and re.match(r"/api/[A-Za-z0-9_\-]", head_.value):
                    prefixes.add(head_.value)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and re.match(r"/api/[A-Za-z0-9_\-]", node.value) and " " not in node.value and len(node.value) < 120:
                (prefixes if node.value.endswith("/") else routes).add(node.value)
            elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "ROUTES" for t in node.targets) and isinstance(node.value, (ast.Tuple, ast.List)):
                names = [c for c in _consts(node.value) if re.fullmatch(r"[A-Za-z0-9_\-]+", c)]
        if names:
            for p in list(prefixes):
                routes |= {p + n for n in names}
        if routes or prefixes:
            res[f] = {"routes": sorted(routes), "prefixes": sorted(prefixes)}
    return res


def workspaces_and_handoffs() -> tuple[list, list]:
    path = ROOT / "src/webapp/workspaces_api.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return [], []
    vals = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("WORKSPACES", "HANDOFFS"):
            try:
                vals[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return vals.get("WORKSPACES", []), vals.get("HANDOFFS", [])


def policy_ids() -> list:
    try:
        tree = ast.parse((ROOT / "src/benchmarks/policy.py").read_text(encoding="utf-8"))
    except (OSError, SyntaxError):
        return []
    ids = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_add" and n.args and isinstance(n.args[0], ast.Call) and n.args[0].args and isinstance(n.args[0].args[0], ast.Constant):
            ids.append(n.args[0].args[0].value)
    return sorted(set(ids))


def js_api_literals() -> dict:
    """{js path: sorted '/api/...' literals}."""
    out: dict = {}
    for p in sorted((ROOT / "src/webapp/static").glob("*.js")):
        lits = sorted(set(x.rstrip("'\"`") for x in API_RE.findall(p.read_text(encoding="utf-8", errors="replace"))))
        if lits:
            out[p.relative_to(ROOT).as_posix()] = lits
    return out


_TEXT: dict = {}


def text_of(path: str) -> str:
    if path not in _TEXT:
        try:
            _TEXT[path] = (ROOT / path).read_text(encoding="utf-8", errors="replace")
        except OSError:
            _TEXT[path] = ""
    return _TEXT[path]


# ---------------------------------------------------------------------------------------------------------------------------------------------- build
def split(cell: str) -> list:
    return [x.strip() for x in cell.split(",") if x.strip()]


def build() -> dict:
    with TRACKER.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    g = Graph()
    routes = webapp_routes(g)
    workspaces, handoffs = workspaces_and_handoffs()
    pids = policy_ids()
    js_lits = js_api_literals()
    meta = json.loads(META.read_text(encoding="utf-8")).get("rows", {}) if META.exists() else {}
    changed = row_last_changed()
    sha, dirty = head()
    section_ws = defaultdict(list)
    for w in workspaces:
        for s in w[3]:
            section_ws[s].append(w[0])
    rx = {k: re.compile(v, re.I) for k, v in INFERENCE.items()}
    _meth: dict = {}

    def methods_in(path: str) -> frozenset:
        if path not in _meth:
            t = text_of(path)
            _meth[path] = frozenset(k for k, v in rx.items() if v.search(t))
        return _meth[path]

    def routes_of(mods) -> list:
        out = set()
        for m in mods:
            r = routes.get(m)
            if r:
                out |= set(r["routes"]) | set(r["prefixes"])
        return sorted(out)

    _jc: dict = {}

    def js_consumers(rts) -> list:
        key = tuple(rts)
        if key not in _jc:
            _jc[key] = _js_consumers(rts)
        return _jc[key]

    def _js_consumers(rts) -> list:
        out = set()
        for js, lits in js_lits.items():
            for lit in lits:
                if any(lit == r or (r.endswith("/") and lit.startswith(r)) or (lit.endswith("/") and r.startswith(lit)) for r in rts):
                    out.add(js)
        return sorted(out)

    modules: dict = {}                                                      # path -> index (compact closure lists)
    closures: dict = {}                                                     # module -> closure (filled after the loop)

    def idx(paths) -> list:                                                 # module paths for now; replaced by indices into the sorted module table at the end
        for p in paths:
            modules.setdefault(p, 0)
        return sorted(paths)

    # webapp importers: webapp module -> direct imports
    webapp_direct = {m: set(g.imports_of(m)) for m in routes}
    out_rows: dict = {}
    for r in rows:
        files, tests = split(r["files"]), split(r["tests"])
        src_py = sorted(p for p in files if p.startswith("src/") and p.endswith(".py") and p in g.by_dotted.values())
        js = sorted(p for p in files if p.endswith(".js"))
        test_py = sorted(p for p in tests if p.endswith(".py") and (ROOT / p).exists())
        clo = g.closure_of(src_py)
        test_imports = set()
        for t in test_py:
            test_imports |= set(g.imports_of(t))
        for p in list(src_py) + sorted(test_imports):
            closures.setdefault(p, None)
        text = r["text"]
        meth = set().union(*(methods_in(p) for p in src_py if not p.startswith("src/webapp/")), set()) | {k for k, v in rx.items() if v.search(text)}   # webapp glue modules carry catalogs that name every method
        all_src = set(src_py) | clo
        direct_imp = set().union(*(set(g.imports_of(p)) for p in src_py)) if src_py else set()

        def tiers(cands) -> dict:
            """{module: 'declared' (named in the row's files) | 'direct' (imported directly by one) | 'closure' (reached only transitively)}"""
            return {p: ("declared" if p in src_py else "direct" if p in direct_imp else "closure") for p in sorted(cands) if p in all_src}

        webapp_declared = sorted(m for m in src_py if m in routes)
        importers = sorted(m for m, d in webapp_direct.items() if d & set(src_py) and m not in webapp_declared)
        decl_routes, imp_routes = routes_of(webapp_declared), routes_of(importers)
        sec = r["id"].split(".")[0]
        ho_basis, ho_ids = [], []
        for h in handoffs:
            names = {w for w in section_ws.get(sec, [])}
            if h.get("from") in names or h.get("to") in names:
                ho_ids.append(h["id"])
        if ho_ids:
            ho_basis.append("section")
        if set(files) & set(HANDOFF_MODULES):
            ho_basis.append("file")
            ho_ids = sorted(set(ho_ids) | {h["id"] for h in handoffs})
        m = meta.get(r["id"], {})
        tests_missing = sorted(p for p in tests if not (ROOT / p.split("::")[0]).exists())
        ch = changed.get(r["id"])
        out_rows[r["id"]] = {
            "status": r["status"], "section": sec,
            "declared": {"src": src_py, "js": js, "tests": tests},
            "import_closure_size": len(clo), "test_imports": idx(test_imports),
            "research_contracts": tiers(CONTRACT_MODULES),
            "provenance_availability": tiers(PROVENANCE_MODULES),
            "benchmark": {"modules": tiers(BENCHMARK_MODULES), "policy_ids": sorted(i for i in pids if any(f'"{i}"' in text_of(p) or f"'{i}'" in text_of(p) for p in src_py))},
            "inference_methods": sorted(meth),
            "api": {"declared_modules": webapp_declared, "declared_routes": decl_routes, "importing_modules": importers, "importing_route_count": len(imp_routes)},
            "frontend": {"declared_js": js, "consuming_js_declared_routes": [j for j in js_consumers(decl_routes) if j not in js], "consuming_js_importer_routes_count": len([j for j in js_consumers(imp_routes) if j not in js and j not in js_consumers(decl_routes)])},
            "handoffs": {"ids": sorted(ho_ids), "basis": ho_basis},
            "evidence": {"tests_listed": len(tests), "tests_missing": tests_missing, "independent_verify_tests": sorted(p for p in tests if Path(p).name.startswith("test_verify_")),
                         "evidence_commit": m.get("evidence_commit", ""), "evidence_commit_source": m.get("evidence_commit_source", ""),
                         "commits_quoted_in_evidence_text": len(COMMIT_IN_TEXT.findall(r["evidence"])), "row_last_changed_commit": ch[0] if ch else ""},
        }
    closure_table = {}
    for p in sorted(closures):
        if p in g.by_dotted.values():
            closure_table[p] = idx(g.closure(p))
    order = {p: i for i, p in enumerate(sorted(modules))}
    for r_ in out_rows.values():
        r_["test_imports"] = sorted(order[p] for p in r_["test_imports"])
    closure_table = {p: sorted(order[q] for q in v) for p, v in closure_table.items()}
    modules = order
    tracker_hash = hashlib.sha256(TRACKER.read_bytes()).hexdigest()
    return {"schema": SCHEMA, "generated_against": {"commit": sha, "working_tree_dirty": dirty, "tracker_sha256": tracker_hash, "rows": len(rows)},
            "limitations": ["static AST imports only (no importlib/__import__, no implicit parent-package __init__ execution)", "inference methods and policy ids are keyword matches on declared files and requirement text",
                            "API routes are '/api/...' string literals in src/webapp (prefixes expanded with ROUTES tuples); handlers are not resolved to routes by call graph",
                            "section-level hand-off membership is coarse: a row of a workspace that takes part in a hand-off is listed whether or not the row concerns the hand-off",
                            "a dependency is not a defect and not evidence: nothing here changes or implies a status"],
            "modules": [p for p, _ in sorted(modules.items(), key=lambda kv: kv[1])], "closures": {p: closure_table[p] for p in sorted(closure_table)}, "policies": pids,
            "routes": {k: v for k, v in sorted(routes.items())}, "handoffs": [h["id"] for h in handoffs], "rows": out_rows}


def row_closure(d: dict, r: dict) -> set:
    """Import closure (module paths) of the row's declared src modules, excluding those modules."""
    mods, tab = d["modules"], d["closures"]
    decl = set(r["declared"]["src"])
    out: set = set()
    for p in decl:
        out |= {mods[i] for i in tab.get(p, [])}
    return out - decl


def row_test_closure(d: dict, r: dict) -> set:
    """src modules the row's tests import, directly or transitively (what the existing evidence exercised)."""
    mods, tab = d["modules"], d["closures"]
    out: set = set()
    for i in r["test_imports"]:
        m = mods[i]
        out.add(m)
        out |= {mods[j] for j in tab.get(m, [])}
    return out


def render_md(d: dict) -> str:
    rows, mods = d["rows"], d["modules"]
    ga = d["generated_against"]
    L = ["# Requirement dependency inventory", "",
         f"Generated by `python scripts/requirement_dependencies.py` against commit `{ga['commit']}` (working tree dirty at generation: {ga['working_tree_dirty']}; tracker sha256 `{ga['tracker_sha256'][:16]}`), {ga['rows']} rows. "
         "Data: `tracking/requirement_dependencies.json`. This is a static read of the repository: it lists what each requirement depends on so that a critical fix can FLAG evidence for review. It never changes a status, "
         "never downgrades and never promotes a requirement, and a dependency is neither a defect nor evidence.", "",
         "## Limits", ""] + [f"* {x}" for x in d["limitations"]] + ["", "## Coverage", "", "| Category | Rows with at least one link |", "|---|---|"]
    n = len(rows)

    def near(t: dict) -> list:
        return [p for p, v in t.items() if v != "closure"]

    cats = [("shared src modules (declared)", lambda r: r["declared"]["src"]), ("import closure beyond declared", lambda r: r["import_closure_size"]), ("research contracts (declared or direct import)", lambda r: near(r["research_contracts"])), ("research contracts (any, via closure)", lambda r: r["research_contracts"]),
            ("provenance / availability (declared or direct import)", lambda r: near(r["provenance_availability"])), ("provenance / availability (any, via closure)", lambda r: r["provenance_availability"]),
            ("benchmark modules (declared or direct import) or policy ids", lambda r: near(r["benchmark"]["modules"]) or r["benchmark"]["policy_ids"]), ("benchmark modules (any, via closure)", lambda r: r["benchmark"]["modules"]),
            ("statistical inference method", lambda r: r["inference_methods"]), ("API route (declared module)", lambda r: r["api"]["declared_routes"]),
            ("API module importing a declared module", lambda r: r["api"]["importing_modules"]), ("frontend js (declared or consuming)", lambda r: r["frontend"]["declared_js"] or r["frontend"]["consuming_js_declared_routes"]),
            ("hand-off", lambda r: r["handoffs"]["ids"]), ("tests listed", lambda r: r["evidence"]["tests_listed"]), ("independent test_verify_* file", lambda r: r["evidence"]["independent_verify_tests"]),
            ("recorded evidence commit (sidecar)", lambda r: r["evidence"]["evidence_commit"])]
    for name, fn in cats:
        L.append(f"| {name} | {sum(bool(fn(r)) for r in rows.values())} of {n} |")
    fan = Counter()
    for r in rows.values():
        for p in r["declared"]["src"]:
            fan[p] += 1
    L += ["", "## Most widely shared declared modules (rows that name the module in `files`)", "", "| Module | Rows |", "|---|---|"]
    L += [f"| `{p}` | {c} |" for p, c in sorted(fan.items(), key=lambda kv: (-kv[1], kv[0]))[:25]]
    cfan = Counter()
    for r in rows.values():
        for m_ in row_closure(d, r):
            cfan[m_] += 1
    L += ["", "## Modules reached by the most rows through the import closure", "", "| Module | Rows |", "|---|---|"]
    L += [f"| `{p}` | {c} |" for p, c in sorted(cfan.items(), key=lambda kv: (-kv[1], kv[0]))[:25]]
    L += ["", "## Hand-offs and the sections they involve", "", "| Hand-off | Rows linked |", "|---|---|"]
    hc = Counter(h for r in rows.values() for h in r["handoffs"]["ids"])
    L += [f"| `{h}` | {hc.get(h, 0)} |" for h in d["handoffs"]]
    L += ["", "## Impact mode", "", "```", "python scripts/requirement_dependencies.py impact --paths src/utils/timeparse.py src/benchmarks/policy.py", "python scripts/requirement_dependencies.py impact --since <commit> --json", "```", "",
          "Groups: `direct` (changed path is in the row's declared files or tests), `transitive` (in the import closure of its declared src modules), `evidence_only` (in the import closure of the src modules its tests import but not "
          "of its own code). `evidence_vs_change`: `predates` = the evidence reference (recorded evidence commit, else the last commit that changed the row) is older than the last change to the path: review advised; "
          "`not_before` = not older; `unknown`. Flags are advisory: re-verification decides, and a shared test that still passes is not by itself evidence for the affected row.", ""]
    return "\n".join(L)


def generate(check: bool = False) -> int:
    d = build()
    if check:
        if not OUT_JSON.exists():
            print("missing", OUT_JSON)
            return 1
        old = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        problems = []
        if sorted(old["rows"]) != sorted(d["rows"]):
            problems.append("row id set differs")
        if old.get("schema") != SCHEMA:
            problems.append("schema differs")
        for p in problems:
            print(p)
        print(f"{len(problems)} problem(s); committed inventory generated against {old['generated_against']['commit'][:12]}")
        return 1 if problems else 0
    OUT_JSON.write_text(json.dumps(d, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    OUT_MD.write_text(render_md(d) + "\n", encoding="utf-8")
    print(f"wrote {OUT_JSON.relative_to(ROOT)} and {OUT_MD.relative_to(ROOT)} ({len(d['rows'])} rows, {len(d['modules'])} modules) against {d['generated_against']['commit'][:12]}")
    return 0


# ---------------------------------------------------------------------------------------------------------------------------------------------- impact
def changed_paths_since(rev: str) -> list:
    out = git("diff", "--name-only", rev).splitlines() + git("ls-files", "--others", "--exclude-standard").splitlines()
    return sorted({p for p in out if p})


def path_change_time(path: str, dirty: set) -> int | None:
    if path in dirty:
        return int(time.time())
    out = git("log", "-1", "--format=%ct", "--", path).strip()
    return int(out) if out.isdigit() else None


def impact(paths: list, status: str | None = None, d: dict | None = None, now_dirty: set | None = None) -> dict:
    d = d or build()
    mods = d["modules"]
    dirty = now_dirty if now_dirty is not None else {ln[3:].strip() for ln in git("status", "--porcelain").splitlines()}
    paths = sorted(set(paths))
    times = {p: path_change_time(p, dirty) for p in paths}
    changed = row_last_changed()
    meta = json.loads(META.read_text(encoding="utf-8")).get("rows", {}) if META.exists() else {}
    pset = set(paths)
    res: dict = {"paths": paths, "generated_against": d["generated_against"]["commit"], "direct": [], "transitive": [], "evidence_only": []}
    for rid, r in d["rows"].items():
        if status and r["status"] != status:
            continue
        decl = set(r["declared"]["src"]) | set(r["declared"]["js"]) | set(r["declared"]["tests"])
        d_hit = sorted(pset & decl)
        t_hit = sorted(pset & row_closure(d, r) - set(d_hit))
        e_hit = sorted(pset & (row_test_closure(d, r) - set(r["declared"]["src"])) - set(d_hit) - set(t_hit))
        for kind, hit in (("direct", d_hit), ("transitive", t_hit), ("evidence_only", e_hit)):
            if not hit:
                continue
            m = meta.get(rid, {})
            ref_time, ref_src = None, ""
            if m.get("evidence_commit"):
                ref_time, ref_src = commit_time(m["evidence_commit"]), "evidence_commit"
            if ref_time is None and rid in changed:
                ref_time, ref_src = changed[rid][1], "row_last_changed"
            ch_t = max([t for t in (times[p] for p in hit) if t is not None], default=None)
            verdict = "unknown" if ref_time is None or ch_t is None else ("predates" if ref_time < ch_t else "not_before")
            res[kind].append({"id": rid, "status": r["status"], "paths": hit, "evidence_reference": ref_src, "evidence_vs_change": verdict})
            break                                                           # a row is listed once, at its strongest relationship
    return res


def format_impact(res: dict) -> str:
    L = [f"impact of {len(res['paths'])} changed path(s) (inventory built from the live repository; advisory only, no status is changed)"]
    for p in res["paths"]:
        L.append(f"  {p}")
    for kind in ("direct", "transitive", "evidence_only"):
        rows = res[kind]
        c = Counter(r["status"] for r in rows)
        L.append(f"\n{kind}: {len(rows)} row(s)  " + ", ".join(f"{s} {n}" for s, n in sorted(c.items())))
        sections = Counter(r["id"].split(".")[0] for r in rows)
        L.append("  sections: " + ", ".join(f"{s}:{n}" for s, n in sorted(sections.items())))
        flagged = [r for r in rows if r["evidence_vs_change"] == "predates"]
        L.append(f"  evidence predates the change (review advised): {len(flagged)}; unknown: {sum(r['evidence_vs_change'] == 'unknown' for r in rows)}")
        for r in rows[:60]:
            L.append(f"    {r['id']:10s} {r['status']:26s} {r['evidence_vs_change']:11s} {', '.join(r['paths'])[:80]}")
        if len(rows) > 60:
            L.append(f"    ... {len(rows) - 60} more (use --json)")
    return "\n".join(L)


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    g_ = sub.add_parser("generate")
    g_.add_argument("--check", action="store_true")
    i_ = sub.add_parser("impact")
    i_.add_argument("--paths", nargs="*", default=[])
    i_.add_argument("--since", default="")
    i_.add_argument("--status", default=None)
    i_.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in (None, "generate"):
        return generate(check=bool(getattr(a, "check", False)))
    paths = list(a.paths) + (changed_paths_since(a.since) if a.since else [])
    if not paths:
        print("give --paths or --since", file=sys.stderr)
        return 2
    res = impact(paths, a.status)
    print(json.dumps(res, indent=1, ensure_ascii=False) if a.json else format_impact(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
