"""API consistency audit of ``src/webapp`` (MASTER_SPEC section 21, "API consistency" and "Shared abstractions").

Static (AST) and runtime findings, printed and optionally written as JSON (``--json``):

* duplicated request-parsing helpers: functions of the same name defined in three or more API modules, and groups of functions with an identical body (a copy that should be the shared
  ``src/webapp/typed.py`` reader);
* local helpers that have the name of a shared reader but a DIFFERENT body (a divergence in behaviour: reported, because a client sees two rules for the same kind of field);
* the route table of a real ``App``: how many GET and POST routes each module contributes and how many routes the app has in total.

Exit status 1 when a module defines a byte-identical copy of a shared reader (``tests/test_webapp_typed.py`` runs this as a ratchet).
"""

from __future__ import annotations

import argparse
import ast
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
WEBAPP = ROOT / "src" / "webapp"
SHARED = {"_only": "only", "_num": "num", "_bool": "boolean", "_choice": "choice", "_str": "text"}
# Every local reader that keeps its own body although a shared one exists, and why. A NEW divergent reader that is not listed here fails tests/test_webapp_typed.py: migrate it to typed.py or say why not.
DIVERGENCE_REASONS = {
    ("api.py", "_choice"): "coerces to str and treats None or '' as the default (the page sends blank selects); typed.choice is strict",
    ("data_api.py", "_choice"): "same: str() coercion and blank = default, part of the data page's contract",
    ("ml_api.py", "_num"): "reads a raw value for a nested path (not a body key) and rounds an integer setting (2.6 -> 3); a different function with the same name",
    ("ml_api.py", "_only"): "its refusal text ('does not take [...]') is part of the tested contract of the machine-learning routes",
    ("ml_strategy_api.py", "_num"): "not a request reader: converts a value for output (None / non-finite -> None)",
    ("observatory_api.py", "_bool"): "reads query strings ('true'/'false') as well as bodies; another workstream's file, not edited here",
    ("observatory_api.py", "_choice"): "takes the raw value and a label, not (body, key); another workstream's file, not edited here",
    ("observatory_api.py", "_only"): "identical to typed.only; another workstream's file, not edited here (migrate when that workstream next touches it)",
    ("regimes_api.py", "_choice"): "argument order (default, options) differs from typed.choice (options, default): same checks, 10 call sites",
    ("regimes_api.py", "_num"): "also refuses values above that card's MAX_ABS through its own _scalar reader",
}



def _norm(fn: ast.FunctionDef) -> str:
    body = fn.body
    if body and isinstance(body[0], ast.Expr) and isinstance(getattr(body[0], "value", None), ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    a = fn.args
    return ast.dump(ast.Module(body=body, type_ignores=[])) + "|" + ",".join(x.arg for x in a.posonlyargs + a.args + a.kwonlyargs) + "|" + ast.dump(ast.Tuple(elts=a.defaults, ctx=ast.Load()))


def scan(webapp: Path = WEBAPP) -> dict:
    by_name: dict[str, list[str]] = collections.defaultdict(list)
    by_body: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    shared_norm: dict[str, str] = {}
    typed = webapp / "typed.py"
    if typed.exists():
        for n in ast.parse(typed.read_text(encoding="utf-8")).body:
            if isinstance(n, ast.FunctionDef):
                shared_norm[n.name] = _norm(n)
    local_copies, divergent = [], []
    for p in sorted(webapp.glob("*.py")):
        if p.name == "typed.py":
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        for n in tree.body:                                                       # module-level helpers only (methods are not request readers)
            if not isinstance(n, ast.FunctionDef):
                continue
            by_name[n.name].append(p.name)
            norm = _norm(n)
            if len(norm) > 200:
                by_body[hashlib.md5(norm.encode()).hexdigest()].append((p.name, n.name))
            if n.name in SHARED:
                if shared_norm.get(SHARED[n.name]) == norm:
                    local_copies.append((p.name, n.name))
                else:
                    divergent.append((p.name, n.name))
    return {
        "same_name_in_3plus_modules": {k: sorted(set(v)) for k, v in by_name.items() if len(set(v)) >= 3 and k.startswith("_") and not k.startswith("__")},
        "identical_bodies": [v for v in by_body.values() if len({m for m, _ in v}) > 1],
        "identical_copies_of_shared_readers": local_copies,
        "divergent_local_readers": sorted(divergent),
        "undocumented_divergent_readers": sorted(d for d in divergent if d not in DIVERGENCE_REASONS),
        "documented_divergent_readers": {f"{m}:{n}": DIVERGENCE_REASONS[(m, n)] for m, n in sorted(divergent) if (m, n) in DIVERGENCE_REASONS},
    }


def routes() -> dict:
    from tests.app_roots import isolated_root                                       # noqa: PLC0415
    import tempfile
    from src.utils.config import load_config
    from src.webapp.api import App
    cfg = load_config()
    with tempfile.TemporaryDirectory() as d:
        app = App(cfg, root=isolated_root(Path(d), cfg))
        owners: dict[str, collections.Counter] = {"GET": collections.Counter(), "POST": collections.Counter()}
        for kind, table in (("GET", app.extra_get), ("POST", app.extra_post)):
            for path, fn in table.items():
                mod = getattr(getattr(fn, "__self__", None), "__class__", None)
                owners[kind][(mod.__module__.rsplit(".", 1)[-1] if mod else getattr(fn, "__module__", "?").rsplit(".", 1)[-1])] += 1
        return {"get": len(app.extra_get), "post": len(app.extra_post), "by_module": {k: dict(v) for k, v in owners.items()}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    ap.add_argument("--routes", action="store_true", help="also build an App and count its routes (slower)")
    args = ap.parse_args(argv)
    result = scan()
    if args.routes:
        result["routes"] = routes()
    print(f"helpers named alike in 3+ API modules: {len(result['same_name_in_3plus_modules'])}")
    for k, v in sorted(result["same_name_in_3plus_modules"].items(), key=lambda kv: -len(kv[1]))[:12]:
        print(f"  {k}: {len(v)} modules")
    print(f"groups of identical function bodies across modules: {len(result['identical_bodies'])}")
    print(f"byte-identical local copies of a shared reader: {result['identical_copies_of_shared_readers']}")
    print(f"local readers named like a shared one but behaving differently: {len(result['divergent_local_readers'])}, undocumented: {result['undocumented_divergent_readers']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 1 if result["identical_copies_of_shared_readers"] or result["undocumented_divergent_readers"] else 0


if __name__ == "__main__":
    sys.exit(main())
