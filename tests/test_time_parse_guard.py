"""Repository guard for the numeric-timestamp defect class (a number read by pandas as nanoseconds since 1970 passes every look-ahead guard silently; 'now' reads the wall clock; np.str_ raises a raw TypeError).

The cure is ONE choke point, ``src/utils/timeparse.py`` (``parse_time`` / ``time_index`` ... strict; ``as_timestamp`` / ``as_datetime`` / ``as_datetime_index`` drop-ins that keep pandas semantics). This test walks the AST of
EVERY module under ``src/`` (no hand-maintained package list) and fails when a module reads a time with ``pandas.Timestamp`` / ``pandas.to_datetime`` / ``pandas.DatetimeIndex`` / ``numpy.datetime64`` on a non-literal
value, or casts with ``astype('datetime64...')`` / ``dtype='datetime64...'``, outside the shared primitive, unless the call is listed with a reason in ``tests/time_parse_allowlist.txt``.

The matcher resolves names, so it is not fooled by: ``import pandas as pdx``; ``from pandas import to_datetime as td``; ``from numpy import datetime64``; ``getattr(pd, 'Timestamp')(x)``; an alias assignment
``T = pd.Timestamp``; the function passed as a value (``map(pd.Timestamp, xs)``, ``s.apply(pd.to_datetime)``); ``astype('datetime64[ns]')``.

Exempt without a listing: a call whose input arguments are all literals (a string/number constant, a list/tuple of literals, an empty list; ``pd.Timestamp(year=2030, month=1, day=1)``) and a call with a literal, non-None
``unit=`` or ``format=`` (the caller states how a number or string is read). ``unit=None``, ``format=None``, ``unit=u`` (a variable) and ``pd.Timestamp(year=y, ...)`` are NOT exempt. Allowlist line:
``path::enclosing scope::unparsed call | reason`` (one line, one reason, no wildcards). A stale entry (no such call any more) also fails, so the list cannot rot."""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
ALLOWLIST = Path(__file__).with_name("time_parse_allowlist.txt")
SRC_ROOT = "src"
PRIMITIVE = "src/utils/timeparse.py"
TARGETS = {"pandas.Timestamp", "pandas.to_datetime", "pandas.DatetimeIndex", "numpy.datetime64"}
MODULES = {"pandas", "numpy"}
OPTION_KEYWORDS = {"tz", "utc", "errors", "dayfirst", "yearfirst", "exact", "cache", "origin", "name", "freq", "dtype", "copy", "closed", "normalize", "infer_datetime_format"}
DATETIME_DTYPE = re.compile(r"^\s*(datetime64|[<>=]?M8)", re.I)
NOT_VALUE_CALLS = {"isinstance", "issubclass", "issubdtype", "isdtype", "hasattr", "getattr", "setattr", "type", "Optional", "Union", "cast"}


def _literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_literal(e) for e in node.elts)
    return isinstance(node, ast.UnaryOp) and _literal(node.operand)


class _Visitor(ast.NodeVisitor):
    """Collects flagged call sites into ``hits`` (strings) and ``sites`` ((call node, canonical target or None, kind))."""

    def __init__(self, path: str):
        self.path, self.stack, self.hits, self.sites = path, [], [], []
        self.mods: dict[str, str] = {}                       # local name -> 'pandas' | 'numpy'
        self.names: dict[str, str] = {}                      # local name -> canonical target ('pandas.Timestamp' ...)

    # ---------------------------------------------------------------- name resolution (imports, aliases, getattr)
    def _resolve(self, node) -> str | None:
        if isinstance(node, ast.Name):
            return self.names.get(node.id)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in self.mods:
            c = f"{self.mods[node.value.id]}.{node.attr}"
            return c if c in TARGETS else None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            m, a = node.args[0], node.args[1]
            if isinstance(m, ast.Name) and m.id in self.mods and isinstance(a, ast.Constant) and isinstance(a.value, str):
                c = f"{self.mods[m.id]}.{a.value}"
                return c if c in TARGETS else None
        return None

    def _collect(self, tree: ast.AST) -> None:
        for _ in range(3):                                   # fixpoint for chains of alias assignments
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    for a in n.names:
                        if a.name.split(".")[0] in MODULES and "." not in a.name:
                            self.mods[a.asname or a.name] = a.name
                elif isinstance(n, ast.ImportFrom) and n.module in MODULES and n.level == 0:
                    for a in n.names:
                        if f"{n.module}.{a.name}" in TARGETS:
                            self.names[a.asname or a.name] = f"{n.module}.{a.name}"
                elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                    value = n.value
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    c = self._resolve(value) if value is not None else None
                    if c:
                        for t in targets:
                            if isinstance(t, ast.Name):
                                self.names[t.id] = c

    def visit_Module(self, node):
        self._collect(node)
        self.generic_visit(node)

    def _scope(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

    def _flag(self, node, target, kind):
        self.sites.append((node, target, kind))
        self.hits.append(f"{self.path}::{'.'.join(self.stack) or '<module>'}::{ast.unparse(node)}")

    def visit_Call(self, node: ast.Call):
        target = self._resolve(node.func)
        if target:
            args = list(node.args) + [k.value for k in node.keywords if k.arg is None or k.arg not in OPTION_KEYWORDS | {"unit", "format"}]
            stated = any(k.arg in ("format", "unit") and isinstance(k.value, ast.Constant) and k.value.value is not None for k in node.keywords)
            if args and not stated and not all(_literal(a) for a in args):
                self._flag(node, target, "call")
        else:
            f = node.func
            name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
            if name == "astype" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and DATETIME_DTYPE.match(node.args[0].value):
                self._flag(node, None, "astype")
            elif any(k.arg == "dtype" and isinstance(k.value, ast.Constant) and isinstance(k.value.value, str) and DATETIME_DTYPE.match(k.value.value) for k in node.keywords) and (node.args or node.keywords):
                self._flag(node, None, "dtype")
            elif name not in NOT_VALUE_CALLS:
                refs = [a for a in list(node.args) + [k.value for k in node.keywords] if self._resolve(a)]
                if refs:
                    self._flag(node, self._resolve(refs[0]), "reference")
        self.generic_visit(node)


def _files():
    yield from sorted((ROOT / SRC_ROOT).rglob("*.py"))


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


# ------------------------------------------------------------------------------------------------------------------------------ self-test: the matcher resolves names, so a renamed import or an alias does not hide a call
def _hits(src: str) -> list[str]:
    v = _Visitor("x.py")
    v.visit(ast.parse(src))
    return v.hits


PD = "import pandas as pd\n"
EVASIONS = {
    "import pandas as pdx": "import pandas as pdx\ndef f(x):\n    return pdx.to_datetime(x)\n",
    "import pandas (no alias)": "import pandas\ndef f(x):\n    return pandas.Timestamp(x)\n",
    "from pandas import to_datetime as td": "from pandas import to_datetime as td\ndef f(x):\n    return td(x)\n",
    "from pandas import Timestamp": "from pandas import Timestamp\ndef f(x):\n    return Timestamp(x)\n",
    "from pandas import DatetimeIndex as DI": "from pandas import DatetimeIndex as DI\ndef f(x):\n    return DI(x)\n",
    "import numpy as npy": "import numpy as npy\ndef f(x):\n    return npy.datetime64(x)\n",
    "from numpy import datetime64": "from numpy import datetime64\ndef f(x):\n    return datetime64(x)\n",
    "from numpy import datetime64 as dt64": "from numpy import datetime64 as dt64\ndef f(x):\n    return dt64(x, 'D')\n",
    "getattr(pd, 'Timestamp')(x)": PD + "def f(x):\n    return getattr(pd, 'Timestamp')(x)\n",
    "getattr(pd, 'to_datetime')(x)": PD + "def f(x):\n    return getattr(pd, 'to_datetime')(x)\n",
    "map(pd.Timestamp, xs)": PD + "def f(xs):\n    return list(map(pd.Timestamp, xs))\n",
    "s.apply(pd.Timestamp)": PD + "def f(s):\n    return s.apply(pd.Timestamp)\n",
    "s.map(pd.to_datetime)": PD + "def f(s):\n    return s.map(pd.to_datetime)\n",
    "functools.partial(pd.Timestamp)": PD + "import functools\ndef f():\n    return functools.partial(pd.Timestamp)\n",
    "T = pd.Timestamp; T(x)": PD + "T = pd.Timestamp\ndef f(x):\n    return T(x)\n",
    "chain alias U = T": PD + "T = pd.Timestamp\nU = T\ndef f(x):\n    return U(x)\n",
    "alias of getattr": PD + "T = getattr(pd, 'Timestamp')\ndef f(x):\n    return T(x)\n",
    "annotated alias": PD + "T: object = pd.to_datetime\ndef f(x):\n    return T(x)\n",
    "astype('datetime64[ns]')": "def f(s):\n    return s.astype('datetime64[ns]')\n",
    "astype('M8[ns]')": "def f(s):\n    return s.astype('M8[ns]')\n",
    "astype('<M8[ns]')": "def f(s):\n    return s.astype('<M8[ns]')\n",
    "np.asarray(x, dtype='datetime64[ns]')": "import numpy as np\ndef f(x):\n    return np.asarray(x, dtype='datetime64[ns]')\n",
    "pd.Series(x, dtype='datetime64[ns]')": PD + "def f(x):\n    return pd.Series(x, dtype='datetime64[ns]')\n",
    "unit=u (variable)": PD + "def f(x, u):\n    return pd.to_datetime(x, unit=u)\n",
    "unit=None": PD + "def f(x):\n    return pd.to_datetime(x, unit=None)\n",
    "format=None": PD + "def f(x):\n    return pd.to_datetime(x, format=None)\n",
    "format=fmt (variable)": PD + "def f(x, fmt):\n    return pd.Timestamp(x, format=fmt)\n",
    "pd.Timestamp(year=y, month=1, day=1)": PD + "def f(y):\n    return pd.Timestamp(year=y, month=1, day=1)\n",
    "pd.Timestamp(2030, m, 1)": PD + "def f(m):\n    return pd.Timestamp(2030, m, 1)\n",
    "keyword arg=x": PD + "def f(x):\n    return pd.to_datetime(arg=x)\n",
    "**kw": PD + "def f(kw):\n    return pd.to_datetime(**kw)\n",
    "*args": PD + "def f(a):\n    return pd.Timestamp(*a)\n",
    "lambda": PD + "g = lambda x: pd.Timestamp(x)\n",
    "method on a class": PD + "class A:\n    def m(self, x):\n        return pd.DatetimeIndex([x])\n",
    "nested in comprehension": PD + "def f(xs):\n    return [pd.Timestamp(x) for x in xs]\n",
    "np.datetime64('now')-style from a variable": "import numpy as np\ndef f(w):\n    return np.datetime64(w)\n",
}


@pytest.mark.parametrize("name", list(EVASIONS))
def test_the_guard_catches_this_evasion(name):
    assert _hits(EVASIONS[name]), f"the guard did not flag: {name}"


CLEAN = {
    "string literal": PD + "x = pd.Timestamp('2030-01-01')\n",
    "numeric literal with a literal unit": PD + "x = pd.to_datetime(1.7e9, unit='s')\n",
    "to_datetime of a variable with a literal unit": PD + "def f(x):\n    return pd.to_datetime(x, unit='ns')\n",
    "to_datetime of a variable with a literal format": PD + "def f(x):\n    return pd.to_datetime(x, format='%Y%m%d')\n",
    "components all literal": PD + "x = pd.Timestamp(year=2030, month=1, day=1)\n",
    "positional components all literal": PD + "x = pd.Timestamp(2030, 1, 1)\n",
    "list of literals": PD + "x = pd.DatetimeIndex(['2030-01-01', '2030-01-02'])\n",
    "empty list": PD + "x = pd.DatetimeIndex([])\n",
    "isinstance check": PD + "def f(x):\n    return isinstance(x, pd.Timestamp)\n",
    "type annotation": PD + "def f(x: pd.Timestamp) -> pd.Timestamp:\n    return x\n",
    "attribute of the class": PD + "x = pd.Timestamp.max\n",
    "np.issubdtype with datetime64": "import numpy as np\ndef f(t):\n    return np.issubdtype(t.dtype, np.datetime64)\n",
    "another library's to_datetime": "import other\ndef f(x):\n    return other.to_datetime(x)\n",
    "a shadowing name that is not pandas": "def f(pd, x):\n    return x.Timestamp\n",
    "the shared primitive": "from src.utils.timeparse import as_timestamp, as_datetime\ndef f(x):\n    return as_timestamp(x), as_datetime(x)\n",
    "astype of a non-datetime dtype": "def f(s):\n    return s.astype('float64')\n",
    "tz and utc options are not the input": PD + "def f():\n    return pd.Timestamp('2030-01-01', tz='UTC'), pd.to_datetime('2030-01-01', utc=True)\n",
}


@pytest.mark.parametrize("name", list(CLEAN))
def test_the_guard_does_not_flag_this_clean_use(name):
    assert _hits(CLEAN[name]) == [], f"false positive: {name}"


def test_the_guard_walks_every_module_of_src_not_a_list_of_packages():
    files = {p.relative_to(ROOT).as_posix() for p in _files()}
    assert files == {p.relative_to(ROOT).as_posix() for p in (ROOT / "src").rglob("*.py")} and len(files) > 400
    assert not [n for n in globals() if n.upper() == "GUARDED"]


def test_the_allowlist_is_reviewed_entry_by_entry_no_wildcards_no_per_file_entries():
    for key, reason in _allowed().items():
        parts = key.split("::")
        assert len(parts) >= 3 and parts[0].startswith("src/") and parts[0].endswith(".py"), f"not a path::scope::call key: {key}"
        assert "*" not in parts[0] and "*" not in parts[1], f"a wildcard in the path or scope is a blanket exemption: {key}"
        assert parts[2].strip() and len(reason) >= 25, f"an entry needs a real one-line reason: {key}"
    allowed = _allowed()
    per_file = {}
    for key in allowed:
        per_file.setdefault(key.split("::")[0], []).append(key)
    assert all(len(v) <= 10 for v in per_file.values()), "more than 10 allowlisted calls in one file: route them through src/utils/timeparse instead"
    assert len(allowed) <= 10, "the allowlist grew: route the call through src/utils/timeparse (as_timestamp / as_datetime / as_datetime_index / as_datetime64 / parse_time ...) instead of listing it"
