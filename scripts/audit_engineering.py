"""Static engineering audit of ``src`` (MASTER_SPEC section 21: type safety, numerical precision, error handling, logging, caching, reproducibility).

``python scripts/audit_engineering.py`` parses every ``src/**/*.py`` (nothing is imported) and writes ``reports/engineering_audit.json``; ``docs/engineering_architecture.md`` quotes these numbers and a test
(``tests/test_engineering_docs.py``) recomputes them, so the document cannot drift from the code. Counts are of syntax, not of behaviour:

* annotation coverage: public functions and methods (name not starting with ``_``) whose every parameter (``self`` and ``cls`` excepted) and return value is annotated, per top-level package;
* ``print`` calls outside the command line (``cli.py`` and ``__main__``): library code should log, not print;
* ``except`` handlers that hide an error: bare ``except:`` and ``except Exception: pass`` / ``except BaseException: pass`` (a handler whose body is only ``pass``);
* ``np.random.seed`` / ``random.seed`` calls (global random state: a reproducibility hazard when code runs in threads) and ``default_rng()`` calls with no argument (an unseeded generator);
* ``float32`` / ``np.float16`` mentions (reduced precision) by package; ``lru_cache`` / ``functools.cache`` users (module-level caches).
"""

from __future__ import annotations

import ast
import collections
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
SKIP_PRINT = {"cli.py", "__main__.py"}


def _pkg(path: Path, src: Path) -> str:
    parts = path.relative_to(src).parts
    return parts[0] if len(parts) > 1 else path.stem


def audit(src: Path = SRC) -> dict:
    ann = collections.defaultdict(lambda: [0, 0])                 # package -> [fully annotated public functions, public functions]
    prints = collections.Counter()
    hidden = {"bare_except": [], "except_exception_pass": []}
    seeds = {"global_seed": [], "unseeded_default_rng": []}
    f32 = collections.Counter()
    caches = []
    n_files = 0
    for path in sorted(src.rglob("*.py")):
        n_files += 1
        rel = str(path.relative_to(src.parent))
        pkg = _pkg(path, src)
        text = path.read_text(encoding="utf-8")
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        if "float32" in text or "float16" in text:
            f32[pkg] += text.count("float32") + text.count("float16")
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_"):
                    a = node.args
                    params = [x for x in a.posonlyargs + a.args + a.kwonlyargs if x.arg not in ("self", "cls")] + [x for x in (a.vararg, a.kwarg) if x is not None]
                    ann[pkg][1] += 1
                    if all(p.annotation is not None for p in params) and node.returns is not None:
                        ann[pkg][0] += 1
                for d in node.decorator_list:
                    name = ast.unparse(d)
                    if "lru_cache" in name or name in ("cache", "functools.cache"):
                        caches.append(f"{rel}:{node.lineno} {node.name}")
            elif isinstance(node, ast.Call):
                fn = ast.unparse(node.func)
                if fn == "print" and path.name not in SKIP_PRINT:
                    prints[pkg] += 1
                if fn in ("np.random.seed", "numpy.random.seed", "random.seed"):
                    seeds["global_seed"].append(f"{rel}:{node.lineno}")
                if fn.endswith("default_rng") and not node.args and not node.keywords:
                    seeds["unseeded_default_rng"].append(f"{rel}:{node.lineno}")
            elif isinstance(node, ast.ExceptHandler):
                if node.type is None:
                    hidden["bare_except"].append(f"{rel}:{node.lineno}")
                elif ast.unparse(node.type) in ("Exception", "BaseException") and len(node.body) == 1 and isinstance(node.body[0], ast.Pass):
                    hidden["except_exception_pass"].append(f"{rel}:{node.lineno}")
    total_ok = sum(v[0] for v in ann.values())
    total = sum(v[1] for v in ann.values())
    return {
        "files": n_files,
        "annotation": {"fully_annotated_public_functions": total_ok, "public_functions": total, "fraction": round(total_ok / total, 4) if total else None,
                       "by_package": {k: {"annotated": v[0], "public": v[1], "fraction": round(v[0] / v[1], 3) if v[1] else None} for k, v in sorted(ann.items())}},
        "print_calls_outside_cli": {"total": sum(prints.values()), "by_package": dict(prints.most_common())},
        "hidden_errors": {k: {"count": len(v), "examples": v[:8]} for k, v in hidden.items()},
        "randomness": {k: {"count": len(v), "examples": v[:8]} for k, v in seeds.items()},
        "reduced_precision_mentions": dict(f32.most_common()),
        "cached_functions": {"count": len(caches), "examples": caches[:16]},
    }


def main(argv=None) -> int:
    out = ROOT / "reports" / "engineering_audit.json"
    data = audit()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    a = data["annotation"]
    print(f"{data['files']} files; fully annotated public functions {a['fully_annotated_public_functions']}/{a['public_functions']} ({a['fraction']:.1%})")
    print(f"print calls outside the CLI: {data['print_calls_outside_cli']['total']}; bare except: {data['hidden_errors']['bare_except']['count']}; except Exception: pass: {data['hidden_errors']['except_exception_pass']['count']}")
    print(f"global seeds: {data['randomness']['global_seed']['count']}; unseeded default_rng(): {data['randomness']['unseeded_default_rng']['count']}; cached functions: {data['cached_functions']['count']}")
    print(f"packages mentioning float32/float16: {data['reduced_precision_mentions']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
