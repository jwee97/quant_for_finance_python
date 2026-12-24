"""Static audit of count and direction parameters (lag, shift, embargo, purge, delay, skip, lead, offset, gap, horizon, lookback, forward, hold) of the public callables in ``src``.

A negative lag, embargo, skip or horizon moves a value in the wrong direction in time: ``prices.shift(-1)`` stamps a date with a later price. A refusal has to sit at the callable that a caller
reaches, before the parameter is used. For every public function and public method this script (pure ``ast``, deterministic, no import of ``src``) lists each direction-bearing parameter and each
other count parameter, whether it reaches a sink (``shift``, ``rolling``, ``diff``, ``head``/``tail``, a slice bound, ``range``, ``np.roll``, ``iloc``, ``searchsorted`` ...), directly or through a
local name assigned from it, and whether it is guarded:

``decorator``  named by ``checked_counts(...)`` or ``time_fields(...)``;
``raise``      tested by an ``if`` / ``assert`` that raises, or passed to a validator call (``positive_int``, ``finite_number`` ...), before its first use;
``clamp``      only used through ``max(..., 0)`` or ``abs`` (a soft guard: the sign is dropped, not refused);
``none``       nothing of the kind.

``python scripts/count_guard_audit.py`` prints the totals; ``--json`` prints the full list as JSON; ``--unguarded`` prints the keys of the direction-bearing parameters that reach a sink and are not guarded
(the set that ``tests/test_count_guard_audit.py`` ratchets). A key is ``path:Qualified.name:param``.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIRECTION = {"lag", "shift", "embargo", "purge", "delay", "skip", "lead", "offset", "gap", "horizon", "lookback", "forward", "hold", "latency"}
COUNT = {"window", "n", "steps", "periods", "span", "k", "bars", "days", "length", "size", "min_periods", "min_obs", "min_train", "step", "stride", "depth", "order", "max_lag", "nlags", "block", "blocks", "folds", "splits"}
SINK_METHODS = {"shift", "rolling", "diff", "pct_change", "head", "tail", "roll", "arange", "iloc", "take", "searchsorted", "get_indexer", "ewm", "expanding", "nlargest", "nsmallest", "repeat", "tile",
                "zeros", "ones", "empty", "full", "linspace", "islice", "range", "reshape", "split", "array_split"}
VALIDATORS = ("positive_int", "finite_number", "finite_limit", "non_negative", "require", "validate", "_check", "horizon_days", "check_count", "as_count", "int_arg", "_positive", "_count", "whole_number")
EXACT_VALIDATORS = {"_int", "_count", "_whole", "_nonneg"}                          # module-private validators that raise a domain error (a SurpriseError, a RegistryError ...)
CLAMP = {"max", "min", "abs"}


def _tokens(name: str) -> set[str]:
    out = set()
    for t in name.lower().split("_"):
        out.add(t)
        if t.endswith("s"):
            out.add(t[:-1])
    return out


def _is_direction(name: str) -> bool:
    return bool(_tokens(name) & DIRECTION)


def _is_count(name: str, arg: ast.arg, default) -> bool:
    if name in COUNT or (_tokens(name) & {"window", "steps", "periods", "span", "bars", "lags"}):
        return True
    ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
    if ann in ("int", "int | None") and name not in ("seed", "random_state", "decimals", "digits"):
        return True
    return False


def _names(node: ast.AST) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _decorator_names(func) -> set[str]:
    out: set[str] = set()
    for d in func.decorator_list:
        if isinstance(d, ast.Call):
            fname = ast.unparse(d.func)
            if fname.split(".")[-1] in ("checked_counts", "time_fields"):
                for n in ast.walk(d):
                    if isinstance(n, ast.Constant) and isinstance(n.value, str):
                        out.add(n.value)
    return out


def _sink_exprs(func) -> list[ast.AST]:
    """Every expression that sits in a sink: a call of a sink method, a ``range``, a slice, a subscript index."""
    out: list[ast.AST] = []
    for n in ast.walk(func):
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            if name in SINK_METHODS:
                out.extend(list(n.args) + [k.value for k in n.keywords])
                if name in ("rolling", "ewm"):
                    pass
            if name in ("rolling", "shift", "diff", "pct_change") or name in SINK_METHODS:
                continue
        elif isinstance(n, ast.Subscript):
            out.append(n.slice)
    return out


def _tainted(func, param: str) -> set[str]:
    """Local names whose value comes from ``param`` (one assignment chain, fixed point)."""
    taint = {param}
    changed = True
    while changed:
        changed = False
        for n in ast.walk(func):
            targets, value = [], None
            if isinstance(n, ast.Assign):
                targets, value = n.targets, n.value
            elif isinstance(n, (ast.AnnAssign, ast.AugAssign)) and n.value is not None:
                targets, value = [n.target], n.value
            elif isinstance(n, ast.NamedExpr):
                targets, value = [n.target], n.value
            if value is None:
                continue
            if _names(value) & taint:
                for t in targets:
                    for nm in _names(t) if not isinstance(t, ast.Name) else {t.id}:
                        if nm not in taint:
                            taint.add(nm)
                            changed = True
    return taint


def _reaches_sink(func, param: str) -> tuple[bool, int]:
    taint = _tainted(func, param)
    first = 10**9
    hit = False
    for e in _sink_exprs(func):
        if _names(e) & taint:
            hit = True
            first = min(first, getattr(e, "lineno", first))
    return hit, first


def _guard(func, param: str, first_sink: int) -> str:
    if param in _decorator_names(func):
        return "decorator"
    taint = _tainted(func, param)
    for n in ast.walk(func):
        line = getattr(n, "lineno", 0)
        if isinstance(n, ast.If) and param in _names(n.test) and any(isinstance(b, ast.Raise) for b in ast.walk(ast.Module(body=n.body, type_ignores=[]))) and line <= first_sink:
            return "raise"
        if isinstance(n, ast.Assert) and param in _names(n.test) and line <= first_sink:
            return "raise"
        if isinstance(n, ast.Call):
            f = n.func
            name = f.attr if isinstance(f, ast.Attribute) else (f.id if isinstance(f, ast.Name) else "")
            if (name in EXACT_VALIDATORS or any(v in name for v in VALIDATORS)) and any(param in _names(a) for a in list(n.args) + [k.value for k in n.keywords]) and getattr(n, "lineno", 0) <= first_sink:
                return "raise"
    # a clamp: every use of the parameter is inside max/min/abs
    uses = [n for n in ast.walk(func) if isinstance(n, ast.Name) and n.id in taint and isinstance(n.ctx, ast.Load)]
    if uses:
        clamped = 0
        for call in ast.walk(func):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id in CLAMP and _names(call) & taint:
                clamped += 1
        if clamped and clamped >= 1 and all(any(u in list(ast.walk(c)) for c in ast.walk(func) if isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and c.func.id in CLAMP) for u in uses):
            return "clamp"
    return "none"


def _callables(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            yield node.name, node
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not sub.name.startswith("_") or sub.name == "__init__"):
                    yield f"{node.name}.{sub.name}", sub


def audit(root: Path = ROOT) -> list[dict]:
    rows = []
    for p in sorted((root / "src").rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for qual, func in _callables(tree):
            a = func.args
            pos = a.posonlyargs + a.args
            defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
            pairs = list(zip(pos, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))
            for arg, default in pairs:
                name = arg.arg
                if name in ("self", "cls"):
                    continue
                direction = _is_direction(name)
                if not (direction or _is_count(name, arg, default)):
                    continue
                reach, first = _reaches_sink(func, name)
                guard = _guard(func, name, first) if reach or direction else "n/a"
                rows.append({"key": f"{rel}:{qual}:{name}", "kind": "direction" if direction else "count", "reaches_sink": reach, "guard": guard, "line": func.lineno})
    return rows


def unguarded(rows: list[dict], kind: str = "direction") -> list[str]:
    return sorted(r["key"] for r in rows if r["kind"] == kind and r["reaches_sink"] and r["guard"] in ("none",))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--json", action="store_true", help="print the full list as JSON")
    ap.add_argument("--unguarded", action="store_true", help="print the unguarded direction-bearing keys")
    args = ap.parse_args(argv)
    rows = audit()
    if args.json:
        print(json.dumps(rows, indent=1))
        return 0
    if args.unguarded:
        print("\n".join(unguarded(rows)))
        return 0
    for kind in ("direction", "count"):
        sel = [r for r in rows if r["kind"] == kind]
        reach = [r for r in sel if r["reaches_sink"]]
        by: dict[str, int] = {}
        for r in reach:
            by[r["guard"]] = by.get(r["guard"], 0) + 1
        print(f"{kind}: {len(sel)} parameters in {len({r['key'].rsplit(':', 1)[0] for r in sel})} callables; {len(reach)} reach a sink; guard {dict(sorted(by.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
