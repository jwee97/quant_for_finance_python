"""The strict time-gate guard, rebuilt in round 20 and again in round 21 (a gate counts only if it is a REAL gate callable, see ``gate_callables``; the round-21 list of rejected idioms is in tests/test_verify_section5r21_pins.py) (the round-16 guard only looked for SOME gate call that mentioned the parameter's NAME, so a gate in a dead branch, behind a flag, swallowed by try/except or
contextlib.suppress, in a never-called nested def, or applied to ``len(as_of)`` passed it).

A function is GATED for a time parameter ``p`` when a gate call applied to ``p`` ITSELF dominates every use of ``p``: walking the body in order, the first statement that mentions ``p`` must be (or consist of) a
gate on every path, and it must not sit in a dead branch, a loop, a nested def or lambda, a ``try`` whose handler swallows the error, or a ``with suppress(...)``. A branch condition is accepted only when it is the
parameter's own ``is None`` test or the ``naive_clock`` policy parameter whose default is ``'refuse'`` (a flag defaulting off is not a gate). A decorator named ``_strict*`` / ``_gate*`` gates every time parameter.

Which parameters are time parameters: by NAME (the old list plus ts, at, since, until, day, date, dates, decision_times, start_time, end_time, ...), by ANNOTATION (Timestamp, datetime, date, DatetimeIndex, np.datetime64,
TimeLike) and by a date-like string DEFAULT.
"""
from __future__ import annotations

import ast
import functools
import re
from pathlib import Path

TIME_NAMES = re.compile(
    r"^(known_at|known_time|known|as_of|asof|as_of_date|recorded_at|available_at|decision_ts|data_cutoff|effective|start|end|knowledge_time|publication_time|received_at|created_at|timestamp|known_ts|"
    r"event_time|effective_date|decision_time|valid_time|model_created|fit_cutoff|label_start|"
    r"ts|at|since|until|day|date|dates|when|decision_times|start_time|end_time|valid_from|valid_to|observed_at|published_at|retrieved_at|ingested_at|revision_time|cutoff|"
    r"decision_date|decision_dates|known_dates|asof_date|t_start|t_end|from_date|to_date|start_date|end_date)$")
TIME_ANNOTATION = re.compile(r"Timestamp|datetime|\bdate\b|DatetimeIndex|TimeLike|datetime64")
DATE_DEFAULT = re.compile(r"^\d{4}-\d{2}")
# A parameter handed directly to one of these calls IS a time input whatever it is called (round 21: detection is by usage as well as by name / annotation / default).
PARSE_CALLS = {"parse", "to_datetime", "Timestamp", "as_timestamp", "as_datetime", "parse_time", "fromisoformat", "strptime", "as_datetime_index", "time_index", "time_series", "time_list", "DatetimeIndex",
               "isoparse", "fromtimestamp"}
# The roots: gate functions defined in src/utils/timeparse.py (checked to exist by the guard's own tests). Every other gate is DERIVED: a function that calls a gate on one of its own parameters.
BASE_GATES = {"refuse_naive_clock_time", "refuse_naive_clock_times", "refuse_naive_clock_text", "utc_clock_timestamp"}
SCALAR_GATES = {"refuse_naive_clock_time", "utc_clock_timestamp"}             # judge ONE value
TEXT_GATES = {"refuse_naive_clock_text"}                                         # judge text only: a collection or a Timestamp object passes unjudged
COLLECTION_NAME = re.compile(r"(dates|times|_ts|timestamps|index|idx|decision_times|known_dates|decision_dates)$|^(dates|times|idx)$")
COLLECTION_ANNOTATION = re.compile(r"list|List|Sequence|Iterable|Index|Series|ndarray|array|tuple|Tuple|Mapping|dict|Dict|Collection|set|Set")
SAFE_CONTEXTS = {"open", "Lock", "RLock", "catch_warnings", "errstate", "option_context", "no_grad", "connect", "cursor", "TemporaryDirectory", "NamedTemporaryFile", "ThreadPoolExecutor",
                 "closing", "nullcontext", "redirect_stdout", "redirect_stderr", "chdir", "patch", "object", "setitem", "ZipFile", "TarFile", "Popen", "ExitStack", "_txn", "flock", "timer"}
# round 22: time keys read from a request mapping (the shape of an API route handler)
REQUEST_KEYS = re.compile(r"^(as_of|asof|as_of_date|since|until|from|to|day|date|dates|start|end|decision_time|known_at|cutoff|timestamp|ts|at|when|expiry|chain_date|development_end|"
                          r".+_(end|start|date|dates|time|times|at|ts|from|until|asof|as_of))$")
REQUEST_OWNERS = re.compile(r"^(body|req|request|query|params|kw|kwargs|payload|form|qs|args)$")
ROOT = Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=1)
def _index() -> dict:
    """name -> every FunctionDef of that name under src/ (module functions and methods)."""
    out: dict = {}
    for f in sorted((ROOT / "src").rglob("*.py")):
        try:
            tree = ast.parse(f.read_text(encoding="utf-8"))
        except SyntaxError:
            continue
        for c in ast.walk(tree):
            if isinstance(c, ast.ClassDef):
                for n in c.body:
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        _OWNER[id(n)] = c.name
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                out.setdefault(n.name, []).append((f, n))
    return out


_OWNER: dict = {}
_CTX: dict = {"path": None, "cls": None}


def _params(fn) -> set:
    a = fn.args
    return {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} | ({a.vararg.arg} if a.vararg else set()) | ({a.kwarg.arg} if a.kwarg else set())


_NODES: dict = {}
_LOCALS: dict = {}


def _own_nodes(fn):
    """The nodes of ``fn``'s body that are not inside a nested def / lambda (cached per function node)."""
    got = _NODES.get(id(fn))
    if got is None:
        got = []
        stack = list(fn.body)
        while stack:
            n = stack.pop()
            got.append(n)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                continue
            stack.extend(ast.iter_child_nodes(n))
        _NODES[id(fn)] = (fn, got)                                                                      # keep ``fn`` alive so its id is not reused
        return got
    return got[1]


def _local_names(fn) -> set:
    """Names bound inside ``fn`` itself (nested defs, assignments, imports, loop targets): a call to such a name is NOT a call to the module-level gate of the same name."""
    if id(fn) in _LOCALS:
        return _LOCALS[id(fn)][1]
    out = set()
    for n in _own_nodes(fn):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out.add(n.name)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out.update((a.asname or a.name).split(".")[0] for a in n.names)
    out |= _params(fn)
    _LOCALS[id(fn)] = (fn, out)
    return out


def _scopes(name: str, via_self: bool, path, cls) -> list:
    """The definitions a call of ``name`` can mean, nearest first: the same class (``self.name``), the same file, the same package directory, then every definition under src/."""
    idx = _index().get(name, [])
    out = []
    if path is not None:
        if via_self and cls is not None:
            out.append([(f, d) for f, d in idx if f == path and _OWNER.get(id(d)) == cls])
        out.append([(f, d) for f, d in idx if f == path])
        out.append([(f, d) for f, d in idx if f.parent == path.parent])
    out.append(list(idx))
    return out


def _resolves_to_gate(name: str, via_self: bool, path=None, cls=None, seen: frozenset = frozenset()) -> bool:
    """Is a call of ``name`` a call of a real gate? A base gate, or: the NEAREST non-empty set of definitions (see :func:`_scopes`) ALL derive a gate (they call a gate on one of their own parameters)."""
    if name in BASE_GATES:
        return True
    for defs in _scopes(name, via_self, path, cls):
        if defs:
            return all(_def_ok(d, f, seen) for f, d in defs)
    return False


_MEMO: dict = {}


def _def_ok(fn, f, seen: frozenset) -> bool:
    """A definition derives a gate: it calls a gate on one of its own parameters, or on a loop variable over one (``for n, v in times.items()``). Cycles count as not proved."""
    k = id(fn)
    if k in _MEMO:
        return _MEMO[k]
    if k in seen:
        return False
    seen = seen | {k}
    ps = _params(fn)
    derived = set(ps)
    for n in _own_nodes(fn):
        if isinstance(n, ast.For) and any(isinstance(x, ast.Name) and x.id in ps for x in ast.walk(n.iter)):
            derived |= {x.id for x in ast.walk(n.target) if isinstance(x, ast.Name)}
    local = _local_names(fn) - ps
    ok = False
    for n in _own_nodes(fn):
        if isinstance(n, ast.Call) and _call_name(n) not in local:
            args = list(n.args) + [kw.value for kw in n.keywords]
            if any(_direct_names(x) & derived for x in args):
                via_self = isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id in ("self", "cls")
                if _resolves_to_gate(_call_name(n), via_self, f, _OWNER.get(id(fn)), seen):
                    ok = True
                    break
    if ok or not seen - {k}:                                                                            # a proved gate is final; a failure is final only outside a cycle
        _MEMO[k] = ok
    return ok


def _call_name(c: ast.Call) -> str:
    f = c.func
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")


def _direct_names(a) -> set:
    """The names an argument expression carries AS ITSELF: a bare name, or names inside a tuple / list / set / dict / starred literal; NOT names under another call (``len(as_of)``) or an operation."""
    if isinstance(a, ast.Name):
        return {a.id}
    if isinstance(a, (ast.Tuple, ast.List, ast.Set)):
        return set().union(*[_direct_names(e) for e in a.elts]) if a.elts else set()
    if isinstance(a, ast.Dict):
        return set().union(*[_direct_names(e) for e in a.values]) if a.values else set()
    if isinstance(a, ast.Starred):
        return _direct_names(a.value)
    return set()


def _walk_eval(node, p: str | None = None):
    """The sub-nodes of an expression that are CERTAIN to be evaluated when the expression is: not a lambda, a comprehension / generator, the branches of a conditional expression, or the later operands of and/or."""
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        if isinstance(n, (ast.Lambda, ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp, ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(n, ast.IfExp):
            stack.append(n.test)
            if p is not None and _only_none_test(n.test, p):                                              # ``eff if known is None else gate(known)``: the branch that READS the given value is the one that must gate
                stack.append(n.orelse if isinstance(n.test.ops[0], ast.Is) else n.body)
            continue
        if isinstance(n, ast.BoolOp):
            stack.append(n.values[0])
            continue
        stack.extend(ast.iter_child_nodes(n))


@functools.lru_cache(maxsize=None)
def gate_callables() -> frozenset:
    """Every function NAME under src/ all of whose definitions derive a gate (used to recognise a time parameter by its being handed to one). Not proved: that the call dominates every path inside the callee."""
    idx = _index()
    for b in BASE_GATES:
        assert any(f.name == "timeparse.py" for f, _ in idx.get(b, [])), f"base gate {b} not found in src/utils/timeparse.py"
    return frozenset(BASE_GATES | {name for name, defs in idx.items() if name not in BASE_GATES and all(_def_ok(d, f, frozenset()) for f, d in defs)})


def time_params(fn) -> list[str]:
    a = fn.args
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    out = []
    used = set()
    for n in _own_nodes(fn):
        if isinstance(n, ast.Call) and _call_name(n) in PARSE_CALLS | BASE_GATES:
            for x in list(n.args) + [k.value for k in n.keywords]:
                used |= _direct_names(x)
    for arg, d in list(zip(pos, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults)):
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        dv = d.value if isinstance(d, ast.Constant) and isinstance(d.value, str) else ""
        if arg.arg in ("self", "cls", "naive_clock", "tz_policy", "error", "name"):
            continue
        if TIME_NAMES.match(arg.arg) or TIME_ANNOTATION.search(ann) or DATE_DEFAULT.match(dv) or arg.arg in used:
            out.append(arg.arg)
    for var in (a.vararg, a.kwarg):                                                                   # *args / **kwargs forwarded straight into a parse or gate call
        if var is not None and var.arg in used:
            out.append(var.arg)
    out += [lab for lab, _n, _v in request_reads(fn)]
    return out


def _const_str(n) -> str | None:
    return n.value if isinstance(n, ast.Constant) and isinstance(n.value, str) else None


def request_reads(fn) -> list:
    """Time-named keys a function READS FROM A REQUEST-SHAPED PARAMETER: ``body.get('day')``, ``body['as_of']``, ``kw['as_of']``, ``getattr(req, 'as_of')`` and a tuple-unpack ``as_of, = args`` of a parameter.
    Returns ``(label, read node, bound variable or None)``; the label is ``'<owner>:<key>'``, so a key is never confused with a parameter. Round 22: the API handlers read their times this way, so a parameter-only
    guard never listed them (the round-21 ``development_end`` / ``chain_date`` defects lived there)."""
    ps = _params(fn)
    out = []
    parents = {}
    for n in _own_nodes(fn):
        for c in ast.iter_child_nodes(n):
            parents[id(c)] = n
    for n in _own_nodes(fn):
        key = owner = None
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in ("get", "pop", "getlist", "getfirst") and n.args and _const_str(n.args[0]) and isinstance(n.func.value, ast.Name):
            key, owner = _const_str(n.args[0]), n.func.value.id
        elif isinstance(n, ast.Subscript) and _const_str(n.slice) and isinstance(n.value, ast.Name) and isinstance(n.ctx, ast.Load):
            key, owner = _const_str(n.slice), n.value.id
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "getattr" and len(n.args) >= 2 and _const_str(n.args[1]) and isinstance(n.args[0], ast.Name):
            key, owner = _const_str(n.args[1]), n.args[0].id
        if key and owner in ps and REQUEST_OWNERS.match(owner) and REQUEST_KEYS.match(key):
            par = parents.get(id(n))
            var = par.targets[0].id if isinstance(par, ast.Assign) and len(par.targets) == 1 and isinstance(par.targets[0], ast.Name) and par.value is n else None
            out.append((f"{owner}:{key}", n, var))
        elif isinstance(n, ast.Assign) and isinstance(n.value, ast.Name) and n.value.id in ps and n.value.id not in ("self", "cls") and len(n.targets) == 1 and isinstance(n.targets[0], (ast.Tuple, ast.List)):
            for e in n.targets[0].elts:                                                              # as_of, = args
                if isinstance(e, ast.Name) and REQUEST_KEYS.match(e.id) and n.value.id in ("args", "a", "argv", "vals", "values", "params"):
                    out.append((f"{n.value.id}:{e.id}", n, e.id))
    return out


def _mentions(node, p: str) -> bool:
    """A USE of ``p``: a bare ``p is None`` / ``p is not None`` test is not a use of the value."""
    skip = {id(c.left) for c in ast.walk(node) if isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], (ast.Is, ast.IsNot)) and isinstance(c.comparators[0], ast.Constant)
            and c.comparators[0].value is None and isinstance(c.left, ast.Name)}
    return any(isinstance(n, ast.Name) and n.id == p and id(n) not in skip for n in ast.walk(node))


def _policy_default_is_refuse(fn) -> bool:
    """The ``naive_clock`` parameter exists, defaults to 'refuse' and is never rebound in the body."""
    a = fn.args
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    ok = False
    for arg, d in list(zip(pos, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults)):
        if arg.arg == "naive_clock":
            ok = isinstance(d, ast.Constant) and d.value == "refuse"
    if not ok:
        return False
    for n in _own_nodes(fn):
        if isinstance(n, ast.Name) and n.id == "naive_clock" and isinstance(n.ctx, ast.Store):
            return False                                                                              # rebound policy variable
    return True


def _consumes_policy(name: str) -> bool:
    """A callee that takes a ``naive_clock`` parameter AND reads it (an ignored policy gates nothing); every definition of the name must."""
    defs = _index().get(name, [])
    if not defs:
        return False
    for _, fn in defs:
        if "naive_clock" not in _params(fn):
            return False
        if not any(isinstance(n, ast.Name) and n.id == "naive_clock" and isinstance(n.ctx, ast.Load) for n in _own_nodes(fn)):
            return False
    return True


def _is_collection_param(fn, p: str) -> bool:
    """A parameter that holds a COLLECTION of times (by name, annotation or iteration): a scalar or text gate applied to it judges nothing per element."""
    if fn is None:
        return False
    for arg in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
        if arg.arg == p:
            if COLLECTION_NAME.search(p) or (arg.annotation is not None and COLLECTION_ANNOTATION.search(ast.unparse(arg.annotation))):
                return True
    return any(isinstance(n, ast.For) and isinstance(n.iter, ast.Name) and n.iter.id == p for n in _own_nodes(fn))


def _policy_expr_ok(e, policy_ok: bool) -> bool:
    """The policy handed to a gate: the literal 'refuse', this function's own ``naive_clock`` parameter (default 'refuse', never rebound) or a store's ``self.naive_clock``; a hard-coded 'utc' or any other
    variable is a legacy bypass, not a gate."""
    if isinstance(e, ast.Constant):
        return e.value == "refuse"
    if isinstance(e, ast.Name):
        return e.id == "naive_clock" and policy_ok
    return isinstance(e, ast.Attribute) and e.attr == "naive_clock" and isinstance(e.value, ast.Name) and e.value.id in ("self", "cls")


def _gate_call_on(node, p: str, fn=None, policy_ok: bool = False):
    """The call (certain to run, see :func:`_walk_eval`) that applies a REAL gate callable to ``p`` directly, or hands ``p`` to a callee that consumes a ``naive_clock`` policy together with this function
    parameter (default 'refuse', never rebound; a literal such as ``naive_clock='utc'`` is not forwarding); None when there is none. A scalar or text gate counts only when ``p`` itself (not a wrapper
    ``(p,)`` / ``[p]``) is its first argument and ``p`` is not a collection; a policy argument other than 'refuse' / the function's own parameter is a bypass."""
    local = _local_names(fn) if fn is not None else set()
    found = []
    for n in _walk_eval(node, p):
        if isinstance(n, ast.Call):
            name = _call_name(n)
            args = list(n.args) + [k.value for k in n.keywords]
            direct = any(p in _direct_names(a) for a in args)
            if not direct:
                continue
            if isinstance(n.func, ast.Name) and name in local:
                continue                                                                              # shadowed: a local def / assignment / parameter, not the module gate
            pol = next((k.value for k in n.keywords if k.arg == "naive_clock"), n.args[3] if name == "utc_clock_timestamp" and len(n.args) > 3 else None)
            if pol is not None and not _policy_expr_ok(pol, policy_ok) and not (isinstance(pol, ast.Name) and pol.id == "naive_clock"):
                continue
            if name in SCALAR_GATES | TEXT_GATES and (not (n.args and isinstance(n.args[0], ast.Name) and n.args[0].id == p) or _is_collection_param(fn, p)):
                continue                                                                              # wrong arity: a wrapper, or a scalar / text gate on a collection
            via_self = isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id in ("self", "cls")
            if _resolves_to_gate(name, via_self, _CTX["path"], _CTX["cls"]):
                found.append(n)
                continue
            fwd = any(k.arg == "naive_clock" and isinstance(k.value, ast.Name) and k.value.id == "naive_clock" for k in n.keywords) or any(isinstance(a, ast.Name) and a.id == "naive_clock" for a in n.args)
            if policy_ok and fwd and _consumes_policy(name):
                found.append(n)
    return min(found, key=lambda c: (c.lineno, c.col_offset)) if found else None                    # the EARLIEST one: a later second call does not excuse a use before the first


def _used_before(stmt, p: str, g) -> bool:
    """A Load of ``p`` that is evaluated before the gate call ``g`` in the same statement (source order is evaluation order for calls, tuples, lists and dicts) and is not inside ``g``."""
    skip = {id(c.left) for c in ast.walk(stmt) if isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], (ast.Is, ast.IsNot)) and isinstance(c.comparators[0], ast.Constant) and c.comparators[0].value is None}
    inside = {id(x) for x in ast.walk(g)}
    pos = (g.lineno, g.col_offset)
    return any(isinstance(n, ast.Name) and n.id == p and isinstance(n.ctx, ast.Load) and id(n) not in inside and id(n) not in skip and (n.lineno, n.col_offset) < pos for n in ast.walk(stmt))


def _rebound_after_gate(fn, p: str, policy_ok: bool) -> bool:
    """``p`` is assigned a different value after the gate ran (``as_of = body['when']``, ``as_of = other``, ``as_of = str(as_of) + ' 10:00'``): the value used later is not the gated one. Allowed: the gate's own
    result, a parse of ``p`` (``as_timestamp(p)``) and a method call on ``p`` (``p.normalize()``)."""
    lines = [c.lineno for c in _own_nodes(fn) if isinstance(c, ast.Call) and _gate_call_on(c, p, fn, policy_ok) is not None]
    if not lines:
        return False
    first = min(lines)

    def fine(v) -> bool:
        if isinstance(v, ast.IfExp):
            return all(fine(x) or (isinstance(x, ast.Constant) and x.value is None) for x in (v.body, v.orelse))
        if isinstance(v, ast.Call):
            f = v.func
            if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == p:
                return True
            if _call_name(v) in PARSE_CALLS | BASE_GATES | {"_stamp", "_iso", "_ts"} and any(isinstance(a, ast.Name) and a.id == p for a in v.args[:1]):
                return True
            return _gate_call_on(v, p, fn, policy_ok) is not None
        return isinstance(v, ast.Name) and v.id == p
    for n in _own_nodes(fn):
        if isinstance(n, ast.Assign) and n.lineno > first and any(isinstance(t, ast.Name) and t.id == p for t in n.targets) and not fine(n.value):
            return True
        if isinstance(n, ast.AugAssign) and n.lineno > first and isinstance(n.target, ast.Name) and n.target.id == p:
            return True
        if isinstance(n, ast.AnnAssign) and n.lineno > first and isinstance(n.target, ast.Name) and n.target.id == p and n.value is not None and not fine(n.value):
            return True
    return False


def _context_safe(e) -> bool:
    """A ``with`` item that cannot swallow the gate's error: a non-call (a lock, a file object), a known standard context, or a context function defined under src/ whose body has no try / suppress. Anything else
    (an unknown or custom context manager, whose ``__exit__`` may return True) is unsafe."""
    if not isinstance(e, ast.Call):
        return True
    name = _call_name(e)
    if name in ("suppress", "ignore"):
        return False
    if name in SAFE_CONTEXTS:
        return True
    defs = _index().get(name, [])
    return bool(defs) and all(not any(isinstance(x, (ast.Try, ast.ExceptHandler)) or (isinstance(x, ast.Call) and _call_name(x) in ("suppress", "ignore")) for x in ast.walk(d)) for _, d in defs)


def _const_truth(test):
    if isinstance(test, ast.Constant):
        return bool(test.value)
    return None


def _always_raises(block) -> bool:
    for s in block:
        if isinstance(s, ast.Raise):
            return True
        if isinstance(s, ast.If):
            t = _const_truth(s.test)
            if t is True and _always_raises(s.body):
                return True
            if t is None and s.orelse and _always_raises(s.body) and _always_raises(s.orelse):
                return True
    return False


def _swallows(handler: ast.ExceptHandler) -> bool:
    return not _always_raises(handler.body)


def _atom_ok(t, p: str, policy_ok: bool) -> bool:
    """An accepted condition atom: ``p is not None`` (None = not given) or the ``naive_clock`` policy test whose default is 'refuse' (``== 'refuse'`` / ``!= 'utc'``)."""
    if isinstance(t, ast.Compare) and len(t.ops) == 1:
        if isinstance(t.left, ast.Name) and t.left.id == p and isinstance(t.ops[0], ast.IsNot) and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None:
            return True
        if isinstance(t.left, ast.Name) and t.left.id == "tz_policy" and isinstance(t.ops[0], ast.Is) and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None:
            return True                                                                               # `tz_policy is None`: a stated zone policy is the documented zone choice (a different contract from the default)
        if isinstance(t.left, ast.Attribute) and t.left.attr == "naive_clock" and isinstance(t.comparators[0], ast.Constant):      # self.naive_clock == 'refuse' (the store's own policy, default 'refuse')
            v = t.comparators[0].value
            return (isinstance(t.ops[0], ast.Eq) and v == "refuse") or (isinstance(t.ops[0], ast.NotEq) and v == "utc")
        if policy_ok and isinstance(t.left, ast.Name) and t.left.id == "naive_clock" and isinstance(t.comparators[0], ast.Constant):
            v = t.comparators[0].value
            return (isinstance(t.ops[0], ast.Eq) and v == "refuse") or (isinstance(t.ops[0], ast.NotEq) and v == "utc")
    return False


def _test_ok(t, p: str, policy_ok: bool) -> bool:
    if isinstance(t, ast.BoolOp) and isinstance(t.op, ast.And):
        return all(_test_ok(v, p, policy_ok) for v in t.values)
    return _atom_ok(t, p, policy_ok)


def _stmt_gates(s, p: str, fn, policy_ok: bool) -> bool:
    """True when statement ``s`` itself gates ``p`` on every path through it."""
    if isinstance(s, (ast.Expr, ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Return)):
        g = _gate_call_on(s, p, fn, policy_ok)
        return g is not None and not _used_before(s, p, g)
    if isinstance(s, ast.If):
        truth = _const_truth(s.test)
        if truth is True:
            return _block_gates(s.body, p, fn, policy_ok, True)
        if truth is False:
            return _block_gates(s.orelse, p, fn, policy_ok, True) if s.orelse else False
        if _test_ok(s.test, p, policy_ok):
            return _block_gates(s.body, p, fn, policy_ok, True)
        if _only_none_test(s.test, p) and isinstance(s.test.ops[0], ast.Is):
            return _block_gates(s.orelse, p, fn, policy_ok, True) and not _loads(s.body, p)
        return bool(s.orelse) and _block_gates(s.body, p, fn, policy_ok, True) and _block_gates(s.orelse, p, fn, policy_ok, True)
    if isinstance(s, ast.Try):
        if any(_swallows(h) for h in s.handlers):
            return False
        if _block_gates(s.body, p, fn, policy_ok, True):
            return True
        return _block_gates(s.finalbody, p, fn, policy_ok, True) and not any(_mentions(x, p) for x in s.body)      # a gate in ``finally`` runs AFTER the body: it cannot dominate a use inside it
    if isinstance(s, (ast.With, ast.AsyncWith)):
        if not all(_context_safe(i.context_expr) for i in s.items):
            return False
        return _block_gates(s.body, p, fn, policy_ok, True)
    return False                                                                                      # loops, match, nested defs: a gate there does not dominate


def _only_none_test(t, p: str) -> bool:
    return isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], (ast.Is, ast.IsNot)) and isinstance(t.left, ast.Name) and t.left.id == p \
        and isinstance(t.comparators[0], ast.Constant) and t.comparators[0].value is None


def _block_gates(block, p: str, fn, policy_ok: bool, strict: bool = False) -> bool:
    """``strict``: the block must itself contain the dominating gate; otherwise a block that never mentions ``p`` is fine (nothing to gate)."""
    for s in block:
        if _stmt_gates(s, p, fn, policy_ok):
            return True
        if isinstance(s, ast.If) and _const_truth(s.test) is False and not s.orelse:
            continue                                                                                  # dead branch: neither gate nor use
        if isinstance(s, ast.If) and _only_none_test(s.test, p) and isinstance(s.test.ops[0], ast.Is) and not _loads(s.body, p) and not s.orelse:
            continue                                                                                  # `if p is None: p = default` (the body never reads the given value)
        if _mentions(s, p):
            return False                                                                              # used before any dominating gate
    return not strict


def _loads(block, p: str) -> bool:
    return any(isinstance(n, ast.Name) and n.id == p and isinstance(n.ctx, ast.Load) for s in block for n in ast.walk(s))


def _decorator_gates(fn, p: str) -> bool:
    """A decorator gates ``p`` when it RESOLVES (same file first, then src/) to definitions that ALL call a base gate somewhere in their body (the wrapper included) AND name the parameter as a string
    (``bound.arguments.get("day")``). A decorator that merely has a gate-sounding name proves nothing."""
    path = _CTX["path"]
    for d in fn.decorator_list:
        c = d.func if isinstance(d, ast.Call) else d
        name = c.id if isinstance(c, ast.Name) else (c.attr if isinstance(c, ast.Attribute) else "")
        for defs in _scopes(name, False, path, None):
            if defs:
                if all(any(isinstance(x, ast.Call) and _call_name(x) in BASE_GATES for x in ast.walk(df)) and any(isinstance(x, ast.Constant) and x.value == p for x in ast.walk(df)) for _, df in defs):
                    return True
                break
    return False


def _find_block(block, node):
    """``(block, index)`` of the statement that contains ``node``, descending into compound statements."""
    for i, s in enumerate(block):
        if any(x is node for x in ast.walk(s)):
            for attr in ("body", "orelse", "finalbody"):
                inner = getattr(s, attr, None)
                if isinstance(inner, list) and isinstance(s, (ast.If, ast.Try, ast.With, ast.AsyncWith, ast.For, ast.While)):
                    got = _find_block(inner, node)
                    if got:
                        return got
            for h in getattr(s, "handlers", []):
                got = _find_block(h.body, node)
                if got:
                    return got
            return block, i
    return None


def _request_gated(fn, label: str, policy_ok: bool) -> bool:
    """A time read from a request mapping is gated when the read sits inside a gate call (``gate(str(body.get('day')), ...)``) or its variable is gated before any later use."""
    parents = {}
    for n in _own_nodes(fn):
        for c in ast.iter_child_nodes(n):
            parents[id(c)] = n
    for lab, node, var in request_reads(fn):
        if lab != label:
            continue
        cur, ok = node, False
        while id(cur) in parents:
            cur = parents[id(cur)]
            if isinstance(cur, ast.Call) and _resolves_to_gate(_call_name(cur), isinstance(cur.func, ast.Attribute), _CTX["path"], _CTX["cls"]) and _call_name(cur) not in _local_names(fn):
                pol = next((k.value for k in cur.keywords if k.arg == "naive_clock"), None)
                if pol is None or _policy_expr_ok(pol, policy_ok):
                    ok = True
                    break
            if isinstance(cur, ast.stmt):
                break
        if ok:
            continue
        if var is None:
            return False
        got = _find_block(fn.body, node)
        if not got:
            return False
        block, i = got
        if not _block_gates(block[i + 1:], var, fn, policy_ok, strict=True):
            return False
    return True


def is_gated(fn, names: list[str], path: Path | None = None, cls: str | None = None) -> bool:
    """Every time parameter in ``names`` is gated before any use (see the module docstring). ``path`` / ``cls`` (the file and class the function is defined in) let a call resolve to the NEAREST definitions of its name. A decorator counts only when it resolves to a definition that calls a base gate and names the parameter (``_decorator_gates``); a name such as ``_strict*`` proves nothing."""
    policy_ok = _policy_default_is_refuse(fn)
    _index()
    _CTX["path"], _CTX["cls"] = (Path(path).resolve() if path is not None else None), cls
    try:
        return all(_request_gated(fn, p, policy_ok) if ":" in p else (_decorator_gates(fn, p) or (_block_gates(fn.body, p, fn, policy_ok) and not _rebound_after_gate(fn, p, policy_ok))) for p in names)
    finally:
        _CTX["path"] = _CTX["cls"] = None
