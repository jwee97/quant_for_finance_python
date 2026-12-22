"""Repository guard for the numeric-timestamp defect class (a number read by pandas as nanoseconds since 1970 passes every look-ahead guard silently; 'now' reads the wall clock; np.str_ raises a raw TypeError).

The cure is ONE choke point, ``src/utils/timeparse.py``. This test walks the AST of every guarded module (it is not a hand-maintained list of functions) and fails when a module calls ``pd.Timestamp(``,
``pd.to_datetime(``, ``pd.DatetimeIndex(`` or ``np.datetime64(`` on a non-literal argument outside the shared primitive, unless the call is listed with a reason in ``tests/time_parse_allowlist.txt``.

Exempt without a listing: a literal argument (a string or number constant, a list/tuple of literals, an empty list); a call with an explicit ``format=`` or ``unit=`` (the caller states how a number or string is read:
``unit='s'`` of ``time.time()`` is not a guess about nanoseconds). Allowlist line: ``path::enclosing function::unparsed call | reason``. A stale entry (no such call any more) also fails, so the list cannot rot."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST = Path(__file__).with_name("time_parse_allowlist.txt")
GUARDED = ["src/research", "src/data", "src/ml/prospective.py", "src/webapp/datalayer_api.py", "src/webapp/datacontracts_api.py", "src/webapp/health_api.py"]
PRIMITIVE = "src/utils/timeparse.py"
CALLS = {("pd", "Timestamp"), ("pd", "to_datetime"), ("pd", "DatetimeIndex"), ("np", "datetime64"), ("pandas", "Timestamp"), ("pandas", "to_datetime"), ("pandas", "DatetimeIndex"), ("numpy", "datetime64")}


def _literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_literal(e) for e in node.elts)
    return isinstance(node, ast.UnaryOp) and _literal(node.operand)


class _Visitor(ast.NodeVisitor):
    def __init__(self, path: str):
        self.path, self.stack, self.hits = path, [], []

    def _scope(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

    def visit_Call(self, node: ast.Call):
        f = node.func
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and (f.value.id, f.attr) in CALLS:
            args = list(node.args) + [k.value for k in node.keywords if k.arg in (None, "data", "arg", "values", "ts_input")]
            explicit = any(k.arg in ("format", "unit") for k in node.keywords)
            if args and not explicit and not all(_literal(a) for a in args):
                self.hits.append(f"{self.path}::{'.'.join(self.stack) or '<module>'}::{ast.unparse(node)}")
        self.generic_visit(node)


def _files():
    for g in GUARDED:
        p = ROOT / g
        yield from ([p] if p.is_file() else sorted(p.rglob("*.py")))


def _found() -> list[str]:
    out = []
    for p in _files():
        rel = p.relative_to(ROOT).as_posix()
        if rel == PRIMITIVE:
            continue
        v = _Visitor(rel)
        v.visit(ast.parse(p.read_text(encoding="utf-8")))
        out += v.hits
    return out


def _allowed() -> dict[str, str]:
    out = {}
    for line in ALLOWLIST.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, _, reason = line.rpartition(" | ")
        assert key and reason.strip(), f"allowlist line needs 'key | reason': {line[:80]}"
        out[key.strip()] = reason.strip()
    return out


def test_no_guarded_module_parses_a_time_outside_the_shared_primitive_unless_listed_with_a_reason():
    allowed = _allowed()
    new = sorted({h for h in _found() if h not in allowed})
    assert not new, "route these through src/utils/timeparse (parse_time / time_index / time_list / time_series), or list them in tests/time_parse_allowlist.txt with a one-line reason:\n" + "\n".join(new)


def test_the_allowlist_has_no_stale_entries():
    found = set(_found())
    stale = sorted(k for k in _allowed() if k not in found)
    assert not stale, "stale allowlist entries (the call no longer exists):\n" + "\n".join(stale)


def test_the_guard_detects_a_planted_violation(tmp_path):
    src = "import pandas as pd\ndef f(x):\n    return pd.Timestamp(x)\ndef g():\n    return pd.Timestamp('2030-01-01'), pd.to_datetime([1, 2], unit='s')\n"
    v = _Visitor("planted.py")
    v.visit(ast.parse(src))
    assert v.hits == ["planted.py::f::pd.Timestamp(x)"]


def test_the_primitive_refuses_what_the_guard_exists_for():
    import numpy as np

    from src.utils import timeparse as tp

    for bad in (20300228, 20300228.0, True, np.int64(20300228), "now", "Today", np.bool_(True)):
        with pytest.raises(ValueError):
            tp.parse_time(bad)
    assert tp.parse_time(np.str_("2030-02-28")).isoformat() == "2030-02-28T00:00:00"


def test_research_and_ml_share_the_one_primitive_not_copies():
    from src.ml import prospective as pr
    from src.research import contracts as rc
    from src.utils import timeparse as tp

    assert pr.NUMERIC_TIME_MESSAGE is tp.NUMERIC_TIME_MESSAGE and rc.NUMERIC_TIME_MESSAGE is tp.NUMERIC_TIME_MESSAGE and pr._NUMERIC_TIME_MESSAGE is tp.NUMERIC_TIME_MESSAGE
    assert rc.is_numeric_time is tp.is_numeric_time and rc.RELATIVE_TIME_WORDS is tp.RELATIVE_TIME_WORDS
