"""Developer-time scan behind the route guard (S14.0.27 A-001, round 7): does a dispatch-table handler reach the saved-experiment store?

``reaches_experiment_store(handler)`` follows, from the handler: functools.partial / callable objects (``__call__``) / bound methods / ``__wrapped__`` / closure cells; every call AND every mere reference (alias, callback, dict value)
that resolves at runtime to a function, method, partial or callable object defined in ``src`` or ``tests``; attribute chains such as ``self.research.ml.method`` (resolved on the live objects with ``inspect.getattr_static``, so
nothing is executed); ``getattr(x, 'literal' + 'fold')``; dict / list / tuple module globals holding bound methods. The set of Registry reader methods is DERIVED from ``src/ml/registry.py`` by AST (every method that takes an
experiment id or row, touches the experiments table or files, or calls such a method), not typed by hand.

WHAT A STATIC SCAN CANNOT SEE (documented, not hidden): a reader chosen by a computed name on a non-Registry object (``getattr(obj, name)`` with a name built at run time from request data), code reached only through
``eval``/``exec``/``importlib`` or a C extension, a handler whose source is unavailable and that is NOT defined in this repository (treated as no access), data read through a path assembled from request text without naming the
experiments directory, and any object whose class is replaced after the scan. The runtime backstop (``benchmarks.validation_status.note_consulted``, driven by ``tests/test_s14027_route_runtime_backstop.py``) covers some of these
by observing real reads, but only for the routes and bodies that test drives.
"""
from __future__ import annotations

import ast
import functools
import inspect
import logging
import textwrap
import types
from pathlib import Path

REGISTRY_SOURCE = Path(__file__).resolve().parents[1] / "ml" / "registry.py"
ID_ARGS = frozenset({"exp_id", "experiment_id", "eid", "row", "exp", "experiment"})
STORE_STRINGS = ("returns.parquet", "predictions.parquet", "benchmark_status.json", "report.json", "FROM experiments", "FROM metrics")
GENERIC_REGISTRY_NAMES = frozenset({"report", "root"})                                      # counted only on a receiver that is a Registry
MAX_CONTAINER = 25
_IN_REPO = ("src.", "tests.")


def registry_reader_names() -> frozenset:
    """Names of ``Registry`` methods that read the experiment store, derived by AST (fixed point over ``self.<m>(...)`` calls)."""
    tree = ast.parse(REGISTRY_SOURCE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Registry")
    methods = {n.name: n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not (n.name.startswith("__") or n.name in ("_conn", "_migrate", "_lock"))}
    direct = set()
    for name, fn in methods.items():
        args = {a.arg for a in fn.args.args + fn.args.kwonlyargs}
        text = ast.unparse(fn)
        if (args & ID_ARGS) or any(s in text for s in STORE_STRINGS) or '"experiments"' in text or "'experiments'" in text:
            direct.add(name)
    direct = {n for n in direct if "status" not in n and "tomb" not in n}                    # consulting / sealing a status is not reading the experiment
    changed = True
    while changed:
        changed = False
        for name, fn in methods.items():
            if name in direct:
                continue
            called = {c.func.attr for c in ast.walk(fn) if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name) and c.func.value.id == "self"}
            if "status" in name or "tomb" in name:
                continue
            if called & direct:
                direct.add(name)
                changed = True
    return frozenset(direct)


_READERS: frozenset | None = None


def readers() -> frozenset:
    global _READERS
    if _READERS is None:
        _READERS = registry_reader_names()
    return _READERS


# ------------------------------------------------------------------------------------------------------------------ static helpers
def _fold(node, aliases=None, _d=0):
    """Constant-fold a string expression (literal, ``+`` concatenation, f-string of constants, ``"".join`` / ``"%s"`` / ``.format`` of constants, a local name bound to a foldable expression); ``None`` when it cannot be folded."""
    if _d > 6:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name) and aliases and node.id in aliases:
        return _fold(aliases[node.id], aliases, _d + 1)
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Div)):
        a, b = _fold(node.left, aliases, _d + 1), _fold(node.right, aliases, _d + 1)
        return a + ("/" if isinstance(node.op, ast.Div) else "") + b if a is not None and b is not None else None
    if isinstance(node, ast.JoinedStr):
        parts = [_fold(v.value if isinstance(v, ast.FormattedValue) else v, aliases, _d + 1) for v in node.values]
        return "".join(parts) if all(p is not None for p in parts) else None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "join" and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
        sep = _fold(node.func.value, aliases, _d + 1)
        parts = [_fold(e, aliases, _d + 1) for e in node.args[0].elts]
        return sep.join(parts) if sep is not None and all(p is not None for p in parts) else None
    return None


def _is_registry_obj(obj) -> bool:
    return any(c.__name__ == "Registry" for c in type(obj).__mro__) or (inspect.isclass(obj) and any(c.__name__ == "Registry" for c in obj.__mro__))


def _in_repo(obj) -> bool:
    mod = getattr(obj, "__module__", None) or getattr(getattr(obj, "__func__", None), "__module__", None) or ""
    return mod.startswith(_IN_REPO) or mod in ("src", "tests")


def _static_attr(obj, name):
    """``getattr`` without running properties or descriptors that execute code: instance dict, then the class MRO."""
    try:
        d = object.__getattribute__(obj, "__dict__")
        if name in d:
            got = d[name]
            return got.__func__ if isinstance(got, (staticmethod, classmethod)) else got                # R9-6: Class.static(...) / Class.cls(...): the function body, not the raw descriptor
    except (AttributeError, TypeError):                                                     # an object without an instance __dict__ (slots, builtins): fall back to the class
        pass
    try:
        attr = inspect.getattr_static(obj, name)
    except AttributeError:
        return None
    if isinstance(attr, (staticmethod, classmethod)):
        return attr.__func__
    if isinstance(attr, types.FunctionType) and not inspect.isclass(obj):
        return types.MethodType(attr, obj)
    if isinstance(attr, property):
        return None
    return attr


def _property_getter(base, name):
    try:
        attr = inspect.getattr_static(base, name)
    except AttributeError:
        return None
    return attr.fget if isinstance(attr, property) and attr.fget is not None else None


def _returned_object(fn, depth):
    """The first resolvable ``return <expr>`` of a repository function, resolved in that function's own environment (not executed)."""
    src = _source(fn)
    tree = _parse(src) if src else None
    if tree is None:
        return None
    env = _Env(fn)
    for a in ast.walk(tree):
        if isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name):
            env.aliases[a.targets[0].id] = a.value
    env.add_imports(tree)
    for a in ast.walk(tree):
        if isinstance(a, ast.Return) and a.value is not None:
            got = env.resolve(a.value, depth)
            if got is not None:
                return got
    return None


def _property_value(fget, base, depth):
    """What a property statically returns: the first ``return <expr>`` of its source resolved against the instance (not executed)."""
    src = _source(fget)
    tree = _parse(src) if src else None
    if tree is None:
        return None
    env = _Env(types.MethodType(fget, base))
    for a in ast.walk(tree):
        if isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name):
            env.aliases[a.targets[0].id] = a.value
    for a in ast.walk(tree):
        if isinstance(a, ast.Return) and a.value is not None:
            got = env.resolve(a.value, depth)
            if got is not None:
                return got
    return None


class _Env:
    """What a name means inside the handler being scanned: its owner (``self``), closure cells, globals and local ``x = <expr>`` aliases."""

    def __init__(self, f):
        self.f = inspect.unwrap(f)
        raw = self.f.__func__ if inspect.ismethod(self.f) else self.f
        self.owner = getattr(self.f, "__self__", None)
        self.globals = getattr(raw, "__globals__", {}) or {}
        self.closure = {}
        code = getattr(raw, "__code__", None)
        for n, cell in zip(getattr(code, "co_freevars", ()), getattr(raw, "__closure__", None) or ()):
            try:
                self.closure[n] = cell.cell_contents
            except ValueError:
                pass
        self.aliases: dict[str, ast.AST] = {}
        self.imports: dict[str, object] = {}

    def add_imports(self, tree) -> None:
        """Function-local ``import`` / ``from ... import`` statements bind names the closure and globals do not hold; resolve them (repository modules only)."""
        import importlib
        import importlib.util

        pkg = (getattr(self.f, "__module__", None) or "")
        for n in ast.walk(tree):
            try:
                if isinstance(n, ast.ImportFrom):
                    name = ("." * n.level) + (n.module or "")
                    mod = importlib.util.resolve_name(name, pkg.rpartition(".")[0] if n.level else None) if n.level else (n.module or "")
                    if not mod.startswith(_IN_REPO) and mod not in ("src", "tests"):
                        continue
                    m = importlib.import_module(mod)
                    for a in n.names:
                        self.imports[a.asname or a.name] = getattr(m, a.name, None) if hasattr(m, a.name) else importlib.import_module(f"{mod}.{a.name}")
                elif isinstance(n, ast.Import):
                    for a in n.names:
                        if a.name.startswith(_IN_REPO) or a.name in ("src", "tests"):
                            self.imports[a.asname or a.name.split(".")[0]] = importlib.import_module(a.name if a.asname else a.name.split(".")[0])
            except Exception:                                                               # noqa: BLE001 - an import that fails here fails at run time too
                continue

    def lookup(self, name):
        if name == "self" and self.owner is not None:
            return self.owner
        if name in self.imports:
            return self.imports[name]
        if name in self.closure:
            return self.closure[name]
        if name in self.globals:
            return self.globals[name]
        return getattr(__builtins__, name, None) if not isinstance(__builtins__, dict) else __builtins__.get(name)

    def resolve(self, node, depth=4):
        """The live object an expression denotes, or ``None``."""
        if depth < 0:
            return None
        if isinstance(node, ast.Name):
            if node.id in self.aliases:
                return self.resolve(self.aliases[node.id], depth - 1)
            return self.lookup(node.id)
        if isinstance(node, ast.Attribute):
            base = self.resolve(node.value, depth - 1)
            if base is None:
                return None
            got = _static_attr(base, node.attr)
            if got is None:
                prop = _property_getter(base, node.attr)
                if prop is not None:                                                         # a property: do not run it, read what it returns
                    return _property_value(prop, base, depth - 1)
            return got
        if isinstance(node, ast.Subscript):
            base = self.resolve(node.value, depth - 1)
            key = _fold(node.slice) if not isinstance(node.slice, ast.Constant) else node.slice.value
            if isinstance(base, dict):
                return base.get(key)
            if isinstance(base, (list, tuple)) and isinstance(key, int):
                return base[key] if -len(base) <= key < len(base) else None
            return None
        if isinstance(node, ast.Call):                                                      # functools.partial(f, ...) written inline, or a factory we cannot run
            fn = self.resolve(node.func, depth - 1)
            if fn is functools.partial and node.args:
                return self.resolve(node.args[0], depth - 1)
            if inspect.isclass(fn) and _in_repo(fn):                                          # R9-7: ``Cls(...)``: an instance is stood for by its class (class attribute lookup finds its methods)
                return fn
            if isinstance(fn, (types.FunctionType, types.MethodType)) and _in_repo(fn) and depth > 0:   # R9-7: one-level return-type propagation: what a factory in another module returns
                return _returned_object(fn, depth - 1)
            return None
        return None


def _targets(obj) -> list:
    """The callables behind an object: partial -> func, callable instance -> ``type.__call__`` bound, wrapped -> original, bound method -> itself."""
    out, stack, seen = [], [obj], set()
    while stack:
        o = stack.pop()
        if o is None or id(o) in seen:
            continue
        seen.add(id(o))
        if isinstance(o, functools.partial):
            stack.append(o.func)
            stack.extend(a for a in list(o.args) + list(o.keywords.values()) if callable(a))
        elif isinstance(o, (types.FunctionType, types.MethodType)):
            out.append(o)
            if getattr(o, "__wrapped__", None) is not None:
                stack.append(o.__wrapped__)
        elif inspect.isclass(o) or isinstance(o, (types.BuiltinFunctionType, types.ModuleType)):
            continue
        elif callable(o) and _in_repo(type(o)):
            call = _static_attr(o, "__call__")
            if call is not None:
                stack.append(call)
        elif isinstance(o, (dict, list, tuple, set, frozenset)):
            if len(o) <= MAX_CONTAINER:                                                      # a small dispatch table; a container of dozens of handlers is the route table itself (jobs/retry re-dispatches through the wrapped table)
                stack.extend(o.values() if isinstance(o, dict) else list(o))
    return out


def _log(msg):                                                                              # developer aid: ``QUANT_STATUS_SCAN_DEBUG=1`` prints why a handler was flagged
    import os

    if os.environ.get("QUANT_STATUS_SCAN_DEBUG"):
        logging.getLogger(__name__).warning("status_scan: %s", msg)


def _source(f):
    raw = f.__func__ if inspect.ismethod(f) else f
    try:
        return textwrap.dedent(inspect.getsource(raw))
    except (OSError, TypeError):
        return None


def reaches_experiment_store(handler, depth: int = 7, _seen: set | None = None) -> bool:
    seen = set() if _seen is None else _seen
    for f in _targets(handler):
        raw = f.__func__ if inspect.ismethod(f) else f
        key = (id(raw), id(getattr(f, "__self__", None)))
        if key in seen or depth < 0:
            continue
        seen.add(key)
        src = _source(f)
        if src is None:
            if _in_repo(f):
                _log(f"no source: {getattr(f, '__qualname__', f)}")
                return True                                                                  # a repository function whose source cannot be read: fail closed
            continue
        tree = _parse(src)
        if tree is None:
            _log(f"unparsable source: {getattr(f, '__qualname__', f)}")
            return True
        env = _Env(f)
        for a in ast.walk(tree):                                                             # local aliases first: ``g = registry.get_experiment`` / ``r = self.registry``
            if isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name):
                env.aliases[a.targets[0].id] = a.value
        env.add_imports(tree)
        if _scan(tree, env, readers()):
            return True
        refs = []
        for n in ast.walk(tree):
            if isinstance(n, (ast.Name, ast.Attribute, ast.Subscript, ast.Call)):
                node = n.func if isinstance(n, ast.Call) else n
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Call):                      # R9-7: ``Cls(...)(x)``: the constructed instance is called, so its __call__ runs
                    cls = env.resolve(n.func)
                    call = _static_attr(cls, "__call__") if inspect.isclass(cls) and _in_repo(cls) else None
                    if call is not None:
                        refs.append(call)
                obj = env.resolve(node)
                if obj is not None:
                    refs.append(obj)
                if isinstance(node, ast.Attribute):                                          # the body of a property is code that runs: scan it too
                    base = env.resolve(node.value)
                    fget = _property_getter(base, node.attr) if base is not None else None
                    if fget is not None and _in_repo(fget):
                        refs.append(types.MethodType(fget, base))
        for obj in refs:
            for t in _targets(obj):
                if _holds_reader(t):
                    _log(f"{getattr(f, '__qualname__', f)} holds reader {t.__name__}")
                    return True
                if _in_repo(t) and reaches_experiment_store(t, depth - 1, seen):                    # a bound Registry reader reached as a value (alias, dict entry, callback)
                    return True
        for cell in env.closure.values():
            for t in _targets(cell) if callable(cell) else ():
                if _in_repo(t) and reaches_experiment_store(t, depth - 1, seen):
                    return True
    return False


def _parse(src: str):
    """The AST of a function's source; for a lambda embedded in a larger expression (a dict entry, a call argument) the shortest parsable ``lambda ...`` expression starting at the first ``lambda``."""
    try:
        return ast.parse(src)
    except SyntaxError:
        pass
    i = src.find("lambda")
    if i < 0:
        return None
    text = src[i:]
    for end in range(len(text), 6, -1):
        try:
            return ast.parse(text[:end].strip().rstrip(","), mode="eval")
        except SyntaxError:
            continue
    return None


def _holds_reader(t) -> bool:
    return isinstance(t, types.MethodType) and t.__name__ in readers() and (_is_registry_obj(t.__self__) or "reg" in type(t.__self__).__name__.lower())


def _receiver_is_registry(node, env: _Env) -> bool:
    text = ast.unparse(node).lower()
    for _ in range(3):                                                                       # expand a local alias of the receiver
        if isinstance(node, ast.Name) and node.id in env.aliases:
            node = env.aliases[node.id]
            text += " " + ast.unparse(node).lower()
        else:
            break
    if "registry" in text:
        return True
    obj = env.resolve(node)
    return obj is not None and _is_registry_obj(obj)


NAME_CALLERS = frozenset({"methodcaller", "attrgetter", "getattr", "callmethod", "invoke"})


def _callee_name(node) -> str:
    return node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else ""


def _docstrings(tree) -> set:
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Module)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
            out.add(id(n.body[0].value))
    return out


def _scan(tree, env: _Env, names: frozenset) -> bool:
    docs = _docstrings(tree)
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr in names and (n.attr not in GENERIC_REGISTRY_NAMES or True):
            if _receiver_is_registry(n.value, env):
                _log(f"{env.f.__qualname__}: reader attribute {ast.unparse(n)[:80]}")
                return True
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr" and len(n.args) >= 2 and _receiver_is_registry(n.args[0], env):
            folded = _fold(n.args[1])
            if folded is None or folded in names:                                            # a computed attribute name on a Registry: unknown reader, fail closed
                _log(f"{env.f.__qualname__}: getattr on a Registry")
                return True
        if isinstance(n, ast.Constant) and id(n) not in docs and isinstance(n.value, str) and any(s in n.value for s in STORE_STRINGS):
            _log(f"{env.f.__qualname__}: store string {n.value[:60]!r}")
            return True
        if isinstance(n, (ast.BinOp, ast.JoinedStr, ast.Call)) and id(n) not in docs:                  # R8-5: a store file name assembled from parts ('returns' + '.parquet', f-string, join, a local name)
            folded = _fold(n, env.aliases)
            if folded is not None and any(s in folded for s in STORE_STRINGS):
                _log(f"{env.f.__qualname__}: folded store string {folded[:60]!r}")
                return True
        if isinstance(n, ast.Call) and _callee_name(n.func) in NAME_CALLERS:                           # R8-7: a method named by a string literal (operator.methodcaller / attrgetter / getattr on anything)
            for arg in n.args:
                folded = _fold(arg, env.aliases)
                if folded is not None and (folded in names or any(folded.endswith("." + r) for r in names)) and folded not in GENERIC_REGISTRY_NAMES:
                    _log(f"{env.f.__qualname__}: reader named by a string {folded!r}")
                    return True
        if isinstance(n, ast.Name) and n.id in ("load_run", "_experiment_returns"):
            return True
        if isinstance(n, ast.Attribute) and n.attr in ("load_run", "_experiment_returns"):
            return True
    return False
