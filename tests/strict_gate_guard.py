"""The strict time-gate guard, rebuilt in round 20 (the round-16 guard only looked for SOME gate call that mentioned the parameter's NAME, so a gate in a dead branch, behind a flag, swallowed by try/except or
contextlib.suppress, in a never-called nested def, or applied to ``len(as_of)`` passed it).

A function is GATED for a time parameter ``p`` when a gate call applied to ``p`` ITSELF dominates every use of ``p``: walking the body in order, the first statement that mentions ``p`` must be (or consist of) a
gate on every path, and it must not sit in a dead branch, a loop, a nested def or lambda, a ``try`` whose handler swallows the error, or a ``with suppress(...)``. A branch condition is accepted only when it is the
parameter's own ``is None`` test or the ``naive_clock`` policy parameter whose default is ``'refuse'`` (a flag defaulting off is not a gate). A decorator named ``_strict*`` / ``_gate*`` gates every time parameter.

Which parameters are time parameters: by NAME (the old list plus ts, at, since, until, day, date, dates, decision_times, start_time, end_time, ...), by ANNOTATION (Timestamp, datetime, date, DatetimeIndex, np.datetime64,
TimeLike) and by a date-like string DEFAULT.
"""
from __future__ import annotations

import ast
import re

TIME_NAMES = re.compile(
    r"^(known_at|known_time|known|as_of|asof|as_of_date|recorded_at|available_at|decision_ts|data_cutoff|effective|start|end|knowledge_time|publication_time|received_at|created_at|timestamp|known_ts|"
    r"event_time|effective_date|decision_time|valid_time|model_created|fit_cutoff|label_start|"
    r"ts|at|since|until|day|date|dates|when|decision_times|start_time|end_time|valid_from|valid_to|observed_at|published_at|retrieved_at|ingested_at|revision_time|cutoff|"
    r"decision_date|decision_dates|known_dates|asof_date|t_start|t_end|from_date|to_date|start_date|end_date)$")
TIME_ANNOTATION = re.compile(r"Timestamp|datetime|\bdate\b|DatetimeIndex|TimeLike|datetime64")
DATE_DEFAULT = re.compile(r"^\d{4}-\d{2}")
GATE_NAMES = {"refuse_zoneless_known", "refuse_naive_clock_time", "refuse_naive_clock_times", "_tk", "_te"}


def _is_gate_name(n: str) -> bool:
    return n in GATE_NAMES or n.startswith("_gate") or n.startswith("refuse_")


def _call_name(c: ast.Call) -> str:
    f = c.func
    return f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")


def time_params(fn) -> list[str]:
    a = fn.args
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    out = []
    for arg, d in list(zip(pos, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults)):
        ann = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        dv = d.value if isinstance(d, ast.Constant) and isinstance(d.value, str) else ""
        if arg.arg in ("self", "cls"):
            continue
        if TIME_NAMES.match(arg.arg) or TIME_ANNOTATION.search(ann) or DATE_DEFAULT.match(dv):
            out.append(arg.arg)
    return out


def _mentions(node, p: str) -> bool:
    """A USE of ``p``: a bare ``p is None`` / ``p is not None`` test is not a use of the value."""
    skip = {id(c.left) for c in ast.walk(node) if isinstance(c, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], (ast.Is, ast.IsNot)) and isinstance(c.comparators[0], ast.Constant)
            and c.comparators[0].value is None and isinstance(c.left, ast.Name)}
    return any(isinstance(n, ast.Name) and n.id == p and id(n) not in skip for n in ast.walk(node))


def _policy_default_is_refuse(fn) -> bool:
    a = fn.args
    pos = a.posonlyargs + a.args
    defaults = [None] * (len(pos) - len(a.defaults)) + list(a.defaults)
    for arg, d in list(zip(pos, defaults)) + list(zip(a.kwonlyargs, a.kw_defaults)):
        if arg.arg == "naive_clock":
            return isinstance(d, ast.Constant) and d.value == "refuse"
    return False


def _direct_names(a) -> set:
    """The parameter names an argument expression carries AS ITSELF: a bare name, or names inside a tuple / list / set / dict / starred literal; NOT names under another call (``len(as_of)``) or an operation."""
    if isinstance(a, ast.Name):
        return {a.id}
    if isinstance(a, (ast.Tuple, ast.List, ast.Set)):
        return set().union(*[_direct_names(e) for e in a.elts]) if a.elts else set()
    if isinstance(a, ast.Dict):
        return set().union(*[_direct_names(e) for e in a.values]) if a.values else set()
    if isinstance(a, ast.Starred):
        return _direct_names(a.value)
    return set()


def _gate_call_on(node, p: str) -> bool:
    """A call in ``node`` itself (not inside a nested def / lambda) that applies a gate to ``p`` directly, or forwards ``p`` to a callee together with a ``naive_clock=`` policy."""
    stack = [node]
    while stack:
        n = stack.pop()
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            continue
        if isinstance(n, ast.Call):
            args = list(n.args) + [k.value for k in n.keywords]
            direct = any(p in _direct_names(a) for a in args)
            policy = any(k.arg == "naive_clock" for k in n.keywords) or any(isinstance(a, ast.Name) and a.id == "naive_clock" for a in args)          # the callee receives the policy, so it gates
            if direct and (_is_gate_name(_call_name(n)) or policy):
                return True
        stack.extend(ast.iter_child_nodes(n))
    return False


def _const_truth(test):
    if isinstance(test, ast.Constant):
        return bool(test.value)
    return None


def _swallows(handler: ast.ExceptHandler) -> bool:
    return not any(isinstance(n, ast.Raise) for n in ast.walk(handler))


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
        return _gate_call_on(s, p)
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
        return _block_gates(s.body, p, fn, policy_ok, True) or _block_gates(s.finalbody, p, fn, policy_ok, True)
    if isinstance(s, (ast.With, ast.AsyncWith)):
        if any(isinstance(i.context_expr, ast.Call) and _call_name(i.context_expr) in ("suppress", "ignore") for i in s.items):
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


def decorator_gates(fn) -> bool:
    for d in fn.decorator_list:
        n = d.id if isinstance(d, ast.Name) else (d.attr if isinstance(d, ast.Attribute) else (_call_name(d) if isinstance(d, ast.Call) else ""))
        if n.startswith("_strict") or n.startswith("_gate") or n == "gated":
            return True
    return False


def is_gated(fn, names: list[str]) -> bool:
    """Every time parameter in ``names`` is gated before any use (see the module docstring)."""
    if decorator_gates(fn):
        return True
    policy_ok = _policy_default_is_refuse(fn)
    body = fn.body
    return all(_block_gates(body, p, fn, policy_ok) for p in names)
