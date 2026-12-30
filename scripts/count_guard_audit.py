"""Static audit of count and direction parameters (lag, shift, embargo, purge, delay, skip, lead, offset, gap, horizon, lookback, forward, hold, latency, delta) of the public callables in ``src``.

WHAT THIS IS: a NAME-BASED TRIPWIRE, not a lock and not a proof that every path is guarded. A negative lag, embargo, skip or horizon moves a value in the wrong direction in time:
``prices.shift(-1)`` stamps a date with a later price. A refusal has to sit at the callable that a caller reaches, before the parameter is used. For every public function and public method this
script (pure ``ast``, deterministic, no import of ``src``) lists each parameter whose NAME contains a direction word (or is a count by name or ``int`` annotation), whether it reaches a sink
(``shift``, ``rolling``, ``diff``, ``head``/``tail``, a slice bound, ``range``, ``np.roll``, ``iloc``, ``searchsorted`` ...), and whether it is guarded.

Reach: directly, through a local name assigned from it (to a fixed point), through a lambda default, through ``functools.partial``, ``getattr(x, 'shift')(..)``, ``eval``, an import alias of a sink
(``from itertools import islice as take_n``), a bound method object (``s = x.shift; s(lag)``), one level of pass-through to a private function of the SAME module (a callee whose own parameter reaches a
sink unguarded), through ``self.attr = param`` read in another method of the class, and through a direction-named key of ``**kwargs`` (``kw['lag']``, ``kw.get('lag')``).

Guard: ``decorator`` (``checked_counts(...)`` / ``time_fields(...)`` naming it); ``raise`` (a LIVE ``if`` before the first use whose test COMPARES the parameter with any comparison except an identity
test and raises, or a validator call such as ``positive_int`` / ``finite_number`` / ``parse_duration``). Not a guard: an ``assert`` (removed under ``python -O``), a refusal conditional on another flag (``if strict and lag < 0``), a type check, a ``None`` check, a branch under ``if False`` / ``while False``, a guard in a nested
``def``, a raise inside a ``try`` whose handler swallows ``ValueError`` / ``Exception``, and a validator or decorator that is DEFINED in the same module without ever raising (a local no-op ``positive_int``).
``clamp`` (only used through ``max/min/abs``: the sign is dropped, not refused); ``none``.

WHAT IT CANNOT SEE (listed in KNOWN_LIMITATIONS.md): a direction-bearing parameter whose name has no direction word and no ``int`` annotation (``back``, ``prior``, ``days_ago``, a Cyrillic homoglyph), a parameter
forwarded through two or more hops or to another module, ``getattr`` with a computed name, ``setattr``, a dict or list of callables, ``operator.methodcaller``, a time shift through an offset or index arithmetic,
a class or dataclass attribute, ``*args``, a module constant, a guard that is present but wrong (an upper bound only, an absurd lower bound, a comparison with another parameter, a clamp by assignment, a
condition that is always false but not a literal), and whether a negative value is meaningful. Nothing here replaces the per-function tests.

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
DIRECTION = {"ahead", "lag", "shift", "embargo", "purge", "delay", "skip", "lead", "offset", "gap", "horizon", "lookback", "forward", "hold", "latency"}
COUNT = {"window", "n", "steps", "periods", "span", "k", "bars", "days", "length", "size", "min_periods", "min_obs", "min_train", "step", "stride", "depth", "order", "max_lag", "nlags", "block", "blocks", "folds", "splits"}
SINK_METHODS = {"shift", "rolling", "diff", "pct_change", "head", "tail", "roll", "arange", "iloc", "take", "searchsorted", "get_indexer", "ewm", "expanding", "nlargest", "nsmallest", "repeat", "tile",
                "zeros", "ones", "empty", "full", "linspace", "islice", "range", "reshape", "split", "array_split"}
VALIDATORS = ("parse_duration", "positive_int", "finite_number", "finite_limit", "non_negative", "require", "validate", "_check", "horizon_days", "check_count", "as_count", "int_arg", "_positive", "_count", "whole_number")
EXACT_VALIDATORS = {"_int", "_count", "_whole", "_nonneg"}                          # module-private validators that raise a domain error (a SurpriseError, a RegistryError ...)
CLAMP = {"max", "abs"}                                                   # min(lag, K) keeps a negative lag: an upper bound only is no sign guard


def _tokens(name: str) -> set[str]:
    out = set()
    for t in name.lower().split("_"):
        out.add(t)
        if t.endswith("s"):
            out.add(t[:-1])
    return out


LONG_STEMS = ("shift", "offset", "embargo", "purge", "lookback", "horizon", "latency", "delay")     # long enough to match inside a concatenated name (``timeshift``, ``dayoffset``) with no false hit


TIME_STEP = re.compile(r"^(dt|delta_t\w*|delta_time\w*|time_?delta|dt_\w+|\w+_dt)$")           # a time step by name (``dt``, ``delta_t``); a bare ``delta`` is an option or shrinkage parameter, not a time


def _is_direction(name: str) -> bool:
    low = name.lower()
    return bool(_tokens(name) & DIRECTION) or any(st in low for st in LONG_STEMS) or bool(TIME_STEP.match(low))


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
            if fname.split(".")[-1] in ("checked_counts", "time_fields") and _is_real_validator(fname.split(".")[-1]):
                for n in ast.walk(d):
                    if isinstance(n, ast.Constant) and isinstance(n.value, str):
                        out.add(n.value)
    return out


_CTX: dict = {"alias": {}, "local": {}}                    # per file: import / local-variable aliases of a sink name, and the functions defined in the module


def _set_context(tree: ast.Module) -> None:
    alias, local = {}, {}
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom):
            for a in n.names:
                if a.asname and a.name in SINK_METHODS:
                    alias[a.asname] = a.name                                    # from itertools import islice as take_n
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            v = n.value
            if isinstance(v, ast.Attribute) and v.attr in SINK_METHODS:
                alias[n.targets[0].id] = v.attr                                   # s = x.shift ; s(lag)
            elif isinstance(v, ast.Name) and v.id in SINK_METHODS:
                alias[n.targets[0].id] = v.id
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            local[n.name] = n
    _CTX["alias"], _CTX["local"] = alias, local


def _is_real_validator(name: str) -> bool:
    """A validator or decorator name counts only if it is not DEFINED in the same module as a function that never raises (a local ``positive_int`` that returns its argument is no validator)."""
    d = _CTX["local"].get(name)
    return d is None or any(isinstance(x, ast.Raise) for x in ast.walk(d)) or any(isinstance(x, ast.Call) and _call_name(x) in EXACT_VALIDATORS | {"finite_number"} for x in ast.walk(d))


def _call_name(n: ast.Call) -> str:
    f = n.func
    if isinstance(f, ast.Name) and f.id in _CTX["alias"]:
        return _CTX["alias"][f.id]
    if isinstance(f, ast.Attribute):
        return f.attr
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "getattr" and len(f.args) >= 2 and isinstance(f.args[1], ast.Constant) and isinstance(f.args[1].value, str):
        return f.args[1].value                                                          # getattr(x, 'shift')(n)
    return ""


def _sink_exprs(func) -> list[ast.AST]:
    """Every expression that sits in a sink: a call of a sink method (also through getattr with a literal name, functools.partial and eval), a ``range``, a slice, a subscript index."""
    out: list[ast.AST] = []
    for n in ast.walk(func):
        if isinstance(n, ast.Call):
            name = _call_name(n)
            if name in SINK_METHODS:
                out.extend(list(n.args) + [k.value for k in n.keywords])
            elif name == "partial" and n.args:
                first = n.args[0]
                fn = first.attr if isinstance(first, ast.Attribute) else (first.id if isinstance(first, ast.Name) else "")
                if fn in SINK_METHODS:
                    out.extend(list(n.args[1:]) + [k.value for k in n.keywords])
            elif name in ("eval", "exec"):
                out.extend(list(n.args))
        elif isinstance(n, ast.Subscript):
            out.append(n.slice)
    return out


def _tainted(func, param: str) -> set[str]:
    """Local names whose value comes from ``param`` (assignment chain to a fixed point, lambda and nested-def default arguments)."""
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
            elif isinstance(n, (ast.For, ast.AsyncFor)):                                 # for l in lags: ... shift(l)
                targets, value = [n.target], n.iter
            elif isinstance(n, ast.comprehension):                                       # [x.shift(l) for l in lags]
                targets, value = [n.target], n.iter
            elif isinstance(n, (ast.Lambda, ast.FunctionDef)) and n is not func:
                a = n.args
                pos = a.posonlyargs + a.args
                for arg, d in list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + [(k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]:
                    if _names(d) & taint and arg.arg not in taint:
                        taint.add(arg.arg)
                        changed = True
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
    # a local lambda / nested def whose own parameter reaches a sink, called with the tainted value (``g = lambda k: x.shift(k); g(lag)``)
    closures: dict[str, list[str]] = {}
    for n in ast.walk(func):
        c = None
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n is not func:
            c, nm = n, n.name
        elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Lambda) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            c, nm = n.value, n.targets[0].id
        if c is not None:
            hot = [a.arg for a in c.args.posonlyargs + c.args.args + c.args.kwonlyargs if any(_names(e) & _tainted(c, a.arg) for e in _sink_exprs(c))]
            if hot:
                closures[nm] = [a.arg for a in c.args.posonlyargs + c.args.args] if False else hot
                closures[nm + "\0pos"] = [a.arg for a in c.args.posonlyargs + c.args.args]
    for n in ast.walk(func):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in closures:
            pos = closures[n.func.id + "\0pos"]
            bound = [(pos[i], a) for i, a in enumerate(n.args) if i < len(pos)] + [(k.arg, k.value) for k in n.keywords]
            if any(pn in closures[n.func.id] and (_names(a) & taint) for pn, a in bound):
                hit = True
                first = min(first, getattr(n, "lineno", first))
    return hit, first


def _swallows(h: ast.ExceptHandler) -> bool:
    caught = {ast.unparse(h.type)} if h.type is not None and not isinstance(h.type, ast.Tuple) else ({ast.unparse(e) for e in h.type.elts} if h.type is not None else {"BaseException"})
    return bool(caught & {"ValueError", "Exception", "BaseException", "ArithmeticError", "TypeError"}) and not any(isinstance(x, ast.Raise) for x in ast.walk(ast.Module(body=h.body, type_ignores=[])))


def _own_nodes(func):
    """The nodes of ``func`` that run when it runs: nested ``def`` / ``lambda`` bodies and branches under a constant-false ``if`` are left out (a guard there never runs)."""
    stack = list(ast.iter_child_nodes(func))
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(n, (ast.If, ast.While)) and isinstance(n.test, ast.Constant) and not n.test.value:
            stack.extend(n.orelse)
            continue
        if isinstance(n, ast.Try) and any(_swallows(h) for h in n.handlers):          # a raise inside a try whose handler swallows ValueError / Exception never reaches the caller
            stack.extend(n.orelse + n.finalbody + [x for h in n.handlers for x in h.body])
            continue
        stack.extend(ast.iter_child_nodes(n))


def _tests_the_value(test: ast.AST, names: set[str]) -> bool:
    """A comparison that involves the parameter and is not an identity test (``lag is None`` refuses nothing about the sign); a bare type check (``isinstance``) is not a comparison."""
    for c in ast.walk(test):
        if isinstance(c, ast.Compare) and (_names(c) & names) and not all(isinstance(o, (ast.Is, ast.IsNot)) for o in c.ops):
            return True
    return False


def _unconditional(test: ast.AST, taint: set[str]) -> bool:
    """A refusal that fires only when ANOTHER flag is also set (``if strict and lag < 0: raise``) refuses nothing by default: every conjunct of a top-level ``and`` must itself concern the value."""
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
        return all(_names(v) & taint for v in test.values)
    return True


def _always_reached(func, node, taint: set[str]) -> bool:
    """False when ``node`` (a raise-guard) sits under a branch / with-block that does not itself test the value: ``if strict:`` then ``if lag < 0: raise`` (nested flag), the ``else`` of an unrelated ``if``, a
    walrus flag ``if (s := strict):`` and ``with contextlib.suppress(ValueError):`` all refuse nothing by default. An ancestor ``if`` whose test mentions the value (``if lag is not None:``) is fine."""
    parents = {}
    for p in ast.walk(func):
        for c in ast.iter_child_nodes(p):
            parents[c] = p
    cur = node
    while cur is not func and cur in parents:
        par = parents[cur]
        if isinstance(par, (ast.If, ast.While)) and par is not func and not (_names(par.test) & taint):
            return False
        if isinstance(par, (ast.With, ast.AsyncWith)):
            for item in par.items:
                ce = item.context_expr
                if isinstance(ce, ast.Call) and _call_name(ce) in ("suppress", "contextlib.suppress"):
                    return False
        cur = par
    return True


def _guard(func, param: str, first_sink: int) -> str:
    if param in _decorator_names(func):
        return "decorator"
    taint = _tainted(func, param)
    for n in _own_nodes(func):
        line = getattr(n, "lineno", 0)
        if isinstance(n, ast.If) and _tests_the_value(n.test, {param}) and _unconditional(n.test, taint) and any(isinstance(b, ast.Raise) for b in ast.walk(ast.Module(body=n.body, type_ignores=[]))) and line <= first_sink and _always_reached(func, n, taint):
            return "raise"
        if isinstance(n, ast.Call):
            name = _call_name(n)
            if (name in EXACT_VALIDATORS or any(v in name for v in VALIDATORS)) and _is_real_validator(name) and any(param in _names(a) for a in list(n.args) + [k.value for k in n.keywords]) and getattr(n, "lineno", 0) <= first_sink:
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


class _Rename(ast.NodeTransformer):
    """Replace ``kw['lag']`` / ``kw.get('lag')`` (kw = the ``**kwargs`` name) and ``self.attr`` by a plain name, so that the single-name taint and guard code applies to them."""

    def __init__(self, kwname: str | None, selfattrs: set[str]):
        self.kwname, self.selfattrs = kwname, selfattrs

    def visit_Subscript(self, node):
        self.generic_visit(node)
        if self.kwname and isinstance(node.value, ast.Name) and node.value.id == self.kwname and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            return ast.copy_location(ast.Name(id=f"{self.kwname}:{node.slice.value}", ctx=ast.Load()), node)
        return node

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if self.kwname and isinstance(f, ast.Attribute) and f.attr == "get" and isinstance(f.value, ast.Name) and f.value.id == self.kwname and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            return ast.copy_location(ast.Name(id=f"{self.kwname}:{node.args[0].value}", ctx=ast.Load()), node)
        return node

    def visit_Attribute(self, node):
        self.generic_visit(node)
        if isinstance(node.value, ast.Name) and node.value.id == "self" and node.attr in self.selfattrs:
            return ast.copy_location(ast.Name(id=f"self.{node.attr}", ctx=node.ctx), node)
        return node


def _callables(tree: ast.Module):
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            yield node.name, node, None
            returned = {n.id for r in ast.walk(node) if isinstance(r, ast.Return) and r.value is not None for n in ast.walk(r.value) if isinstance(n, ast.Name)}
            for inner in ast.walk(node):                                                  # a public closure the function hands to its caller is public API too
                if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)) and inner is not node and not inner.name.startswith("_") and inner.name in returned:
                    yield f"{node.name}.{inner.name}", inner, None
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not sub.name.startswith("_") or sub.name == "__init__"):
                    yield f"{node.name}.{sub.name}", sub, node


def _params(func):
    a = func.args
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    return list(zip(pos, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults))


def _helpers(tree: ast.Module) -> dict[str, ast.AST]:
    """Private module-level functions and private methods (by bare name): the callees a public parameter is followed into, one level."""
    out: dict[str, ast.AST] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("_") and not node.name.startswith("__"):
            out.setdefault(node.name, node)
    return out


def _through_helper(func, taint: set[str], helpers: dict) -> tuple[bool, int]:
    """The tainted value is passed (positionally or by keyword) to a private helper whose matching parameter reaches a sink with no guard of its own."""
    for call in ast.walk(func):
        if not isinstance(call, ast.Call):
            continue
        f = call.func
        name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id in ("self", "cls") else "")
        callee = helpers.get(name)
        if callee is None or callee is func:
            continue
        names = [a.arg for a in callee.args.posonlyargs + callee.args.args]
        if names and names[0] in ("self", "cls") and isinstance(f, ast.Attribute):
            names = names[1:]
        bound = [(names[i], a) for i, a in enumerate(call.args) if i < len(names)] + [(k.arg, k.value) for k in call.keywords if k.arg]
        for pname, expr in bound:
            if _names(expr) & taint:
                hit, first = _reaches_sink(callee, pname)
                if hit and _guard(callee, pname, first) == "none":
                    return True, call.lineno
    return False, 10**9


def _dir_names(func) -> set[str]:
    kw = func.args.kwarg.arg if func.args.kwarg else None
    out: set[str] = set()
    if kw:
        for n in ast.walk(func):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and _is_direction(n.value):
                out.add(n.value)
    return out


def audit(root: Path = ROOT) -> list[dict]:
    rows = []
    for p in sorted((root / "src").rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        try:
            tree = ast.parse(p.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        _set_context(tree)
        helpers = _helpers(tree)
        for qual, func, cls in _callables(tree):
            pairs = _params(func)
            # self.attr = <parameter> in this method, read by another method of the class
            attr_of: dict[str, set[str]] = {}
            if cls is not None:
                for n in ast.walk(func):
                    if isinstance(n, ast.Assign):
                        for t in n.targets:
                            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                                for arg, _ in pairs:
                                    if arg.arg in _names(n.value):
                                        attr_of.setdefault(arg.arg, set()).add(t.attr)
            kwkeys = _dir_names(func)
            work = [(arg.arg, arg, default, func) for arg, default in pairs]
            if kwkeys:
                tr = _Rename(func.args.kwarg.arg, set())
                renamed = tr.visit(__import__("copy").deepcopy(func))
                work += [(f"{func.args.kwarg.arg}:{k}", None, None, renamed) for k in sorted(kwkeys)]
            for name, arg, default, fn in work:
                if name in ("self", "cls"):
                    continue
                direction = _is_direction(name.split(":")[-1]) if arg is None else _is_direction(name)
                if arg is not None and not (direction or _is_count(name, arg, default)):
                    continue
                reach, first = _reaches_sink(fn, name)
                if not reach:
                    hit, first2 = _through_helper(fn, _tainted(fn, name), helpers)
                    if hit:
                        reach, first = True, first2
                if not reach and name in attr_of and cls is not None:
                    for other in cls.body:
                        if isinstance(other, (ast.FunctionDef, ast.AsyncFunctionDef)) and other is not func:
                            for attr in attr_of[name]:
                                o2 = _Rename(None, {attr}).visit(__import__("copy").deepcopy(other))
                                hit, _f = _reaches_sink(o2, f"self.{attr}")
                                if hit and _guard(o2, f"self.{attr}", _f) == "none":
                                    reach, first = True, 10**9
                guard = _guard(fn, name, first) if reach or direction else "n/a"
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
