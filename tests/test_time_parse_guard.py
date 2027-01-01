"""Repository guard for the numeric-timestamp defect class (a number read by pandas as nanoseconds since 1970 passes every look-ahead guard silently; 'now' reads the wall clock; np.str_ raises a raw TypeError).

The cure is ONE choke point, ``src/utils/timeparse.py`` (``parse_time`` / ``time_index`` ... strict; ``as_timestamp`` / ``as_datetime`` / ``as_datetime_index`` drop-ins that keep pandas semantics). This test walks the AST of
EVERY module under ``src/`` (no hand-maintained package list) and fails when a module reads a time with ``pandas.Timestamp`` / ``pandas.to_datetime`` / ``pandas.DatetimeIndex`` / ``numpy.datetime64`` on a non-literal
value, or casts with ``astype('datetime64...')`` / ``dtype='datetime64...'``, outside the shared primitive, unless the call is listed with a reason in ``tests/time_parse_allowlist.txt``.

The matcher resolves names, so it is not fooled by: ``import pandas as pdx``; ``from pandas import to_datetime as td``; ``from numpy import datetime64``; ``getattr(pd, 'Timestamp')(x)``; an alias assignment
``T = pd.Timestamp``; the function passed as a value (``map(pd.Timestamp, xs)``, ``s.apply(pd.to_datetime)``); ``astype('datetime64[ns]')``.

Round 6 extended the matcher (hardening, each form below has a pin in tests/test_verify_section5_round6_time.py): module aliases (``P = pd``), dynamic imports (``importlib.import_module('pandas')``, ``__import__``,
``sys.modules['pandas']``), ``getattr(pd, <variable>)``, the function stored as a value (dict / list / tuple / set element, default argument, conditional expression, ``return``, a class attribute), ``Timestamp.__call__``,
``.fromisoformat(x)`` of any class, ``read_csv(parse_dates=...)``, deep pandas imports (``pandas.core.tools.datetimes``, ``pandas._libs.tslibs``), ``from pandas import *``, a datetime dtype named by a module constant, an
f-string, a dict of dtypes, ``np.dtype('M8[ns]')``, a positional dtype or ``.view('M8[ns]')``, and ``pd.date_range / bdate_range / Period / PeriodIndex / Timedelta / to_timedelta`` whose argument is a bare PARAMETER of
the enclosing function (an untrusted value passed straight through; a parsed one is a call, so it passes). Limits that stay: a value passed through an intermediate variable, a function reached through an object
attribute (``self.parse(x)`` is caught only where ``parse`` is assigned in a class body), and a dtype built at run time from non-constant parts.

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
TARGETS = {"pandas.Timestamp", "pandas.to_datetime", "pandas.DatetimeIndex", "numpy.datetime64", "dateutil.parse", "arrow.get", "pendulum.parse", "pendulum.from_format", "pendulum.instance"}
MODULES = {"pandas", "numpy", "dateutil", "pyarrow", "arrow", "pendulum"}
OPTION_KEYWORDS = {"tz", "utc", "errors", "dayfirst", "yearfirst", "exact", "cache", "origin", "name", "freq", "dtype", "copy", "closed", "normalize", "infer_datetime_format"}
DATETIME_DTYPE = re.compile(r"^\s*(datetime64|[<>=]?M8|timedelta64\[ns\]|[<>=]?m8\[ns\])", re.I)
TARGETS_PARAM = {"pandas.date_range", "pandas.bdate_range", "pandas.Period", "pandas.PeriodIndex", "pandas.Timedelta", "pandas.to_timedelta", "numpy.timedelta64", "pandas.period_range", "pandas.interval_range", "pandas.timedelta_range"}      # flagged when an argument is a bare parameter of the enclosing function
ALL_TARGETS = TARGETS | TARGETS_PARAM
DYNAMIC_IMPORTS = {"importlib.import_module", "__import__", "import_module"}
STDLIB_PARSE_METHODS = {"strptime", "fromtimestamp", "utcfromtimestamp", "fromordinal", "mktime", "fromisocalendar"}             # a stdlib time read from text / a number: flagged when any argument is not a literal
PYARROW_TIME_TYPES = {"timestamp", "date32", "date64"}
READERS_WITH_DATES = {"read_csv", "read_sql", "read_sql_query", "read_sql_table", "read_excel", "read_table", "read_fwf", "read_html", "read_clipboard"}      # a parse_dates= that is not False/None reads text through pandas' own parser
DATEUTIL_NAMES = {"parse", "isoparse"}
SQL_CALLS = {"sql", "execute", "executemany", "executescript", "query", "read_sql", "read_sql_query", "read_sql_table", "from_query"}
SQL_TIME_TEXT = re.compile(r"cast\s*\(.*\bas\s+(timestamp|timestamptz|date|datetime|time)\b|::\s*(timestamp|timestamptz|date|datetime)\b|\b(strptime|try_strptime|to_timestamp|strftime|julianday|unixepoch|datetime|date|timestamp)\s*\(", re.I | re.S)
STR_TIME_METHODS = {"to_datetime", "to_date", "to_time", "strptime"}                    # polars: pl.col('a').str.to_datetime() converts TEXT into instants
EMAIL_PARSERS = {"parsedate", "parsedate_tz", "parsedate_to_datetime", "mktime_tz"}                # stdlib email.utils: RFC 2822 text to an instant, with its own zone rules
BUSDAY_FUNCS = {"busday_offset", "busday_count", "is_busday"}                                      # numpy business-day functions coerce TEXT to datetime64[D]
PANDAS_ARRAY_PARSERS = {"array_to_datetime", "objects_to_datetime64", "array_to_datetime_object", "_from_sequence", "_from_sequence_not_strict", "DatetimeArray"}       # pandas array constructors and the C parser behind to_datetime
POLARS_TIME_TYPES = {"Datetime", "Date", "Time"}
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
        self.returns: dict[str, str] = {}                    # name of a lambda / one-line def -> canonical target it RETURNS (g = lambda: pd.Timestamp; g()(x))
        self.attr_names: dict[str, str] = {}                 # attribute name (self.parse) -> canonical target it was assigned
        self.dt_mods: set[str] = set()                       # local names of the stdlib datetime module
        self.dt_classes: set[str] = set()                    # local names of datetime.datetime / datetime.date
        self.int_params: list[set[str]] = []                 # parameters annotated int (datetime(year, ...) of an int either builds the date or raises: it cannot be misread as nanoseconds)
        self.dtype_params: list[set[str]] = []               # parameters whose default is a datetime dtype string ('datetime64[ns]')
        self.dtype_consts: set[str] = set()                  # module-level names bound to a datetime dtype string
        self.params: list[set[str]] = []                     # parameter names of the enclosing functions
        self.kinds: list[str] = []                           # 'function' | 'class'
        self.flagged: set[int] = set()
        self.skip: set[int] = set()                          # nodes inside isinstance(...) and the like: a class used as a TYPE, not as a function

    # ---------------------------------------------------------------- name resolution (imports, aliases, getattr, dynamic imports)
    def _module_of(self, node) -> str | None:
        if isinstance(node, ast.Name):
            return self.mods.get(node.id)
        if isinstance(node, ast.Attribute):                   # pd.core.tools.datetimes / pd._libs.tslibs.timestamps / dateutil.parser: a sub-module is the same package
            return self._module_of(node.value)
        if isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
            fn = ast.unparse(node.func)
            if fn in DYNAMIC_IMPORTS or fn.endswith(".import_module"):
                m = node.args[0].value.split(".")[0]
                return m if m in MODULES else None
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id in ("globals", "locals", "vars") \
                and not node.value.args and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):                    # globals()['pd']: the module bound to that name
            return self.mods.get(node.slice.value)
        if isinstance(node, ast.Subscript) and ast.unparse(node.value).endswith("sys.modules") and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            m = node.slice.value.split(".")[0]
            return m if m in MODULES else None
        return None

    def _resolve(self, node) -> str | None:
        """The canonical name (any of ALL_TARGETS) a node refers to, or None."""
        if isinstance(node, ast.Name):
            return self.names.get(node.id)
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):          # pd.__dict__['Timestamp'], vars(pd)['to_datetime']
            base = node.value
            mod = self._module_of(base.value) if isinstance(base, ast.Attribute) and base.attr == "__dict__" else (
                self._module_of(base.args[0]) if isinstance(base, ast.Call) and isinstance(base.func, ast.Name) and base.func.id == "vars" and len(base.args) == 1 else None)
            if mod and mod != "dateutil":
                c = f"{mod}.{node.slice.value}"
                return c if c in ALL_TARGETS else None
        if isinstance(node, ast.Attribute) and node.attr in DATEUTIL_NAMES and isinstance(node.value, ast.Call) and self._module_of(node.value.func) == "dateutil":       # dateutil.parser.parser().parse
            return "dateutil.parse"
        if isinstance(node, ast.Attribute):
            m = self._module_of(node.value)
            if m == "dateutil":
                return "dateutil.parse" if node.attr in DATEUTIL_NAMES else None
            if m:
                c = f"{m}.{node.attr}"
                return c if c in ALL_TARGETS else None
            if node.attr in self.attr_names:                  # self.parse = pd.Timestamp in one method, self.parse(x) in another
                return self.attr_names[node.attr]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in self.returns and not node.args:        # g()(x) with g returning the class
            return self.returns[node.func.id]
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id in ("globals", "locals", "vars") \
                and not node.value.args and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
            return self.names.get(node.slice.value)                                                   # globals()['T'] for an aliased target
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            m, a = self._module_of(node.args[0]), node.args[1]
            if m and isinstance(a, ast.Constant) and isinstance(a.value, str):
                c = f"{m}.{a.value}"
                return c if c in ALL_TARGETS else None
        return None

    def _collect(self, tree: ast.AST) -> None:
        for _ in range(3):                                   # fixpoint for chains of alias assignments
            for n in ast.walk(tree):
                if isinstance(n, ast.Import):
                    for a in n.names:
                        if a.name.split(".")[0] in MODULES:
                            if "." not in a.name:
                                self.mods[a.asname or a.name] = a.name
                            elif a.asname:                   # import pandas.core.tools.datetimes as t: t.to_datetime is pandas.to_datetime
                                self.mods[a.asname] = a.name.split(".")[0]
                            else:                            # import dateutil.parser binds the name dateutil
                                self.mods[a.name.split(".")[0]] = a.name.split(".")[0]
                        elif a.name == "datetime":
                            self.dt_mods.add(a.asname or a.name)
                elif isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in MODULES and n.level == 0:
                    root = n.module.split(".")[0]
                    for a in n.names:
                        if root == "dateutil":
                            if n.module == "dateutil" and a.name == "parser":
                                self.mods[a.asname or a.name] = "dateutil"          # from dateutil import parser
                            elif a.name in DATEUTIL_NAMES:
                                self.names[a.asname or a.name] = "dateutil.parse"    # from dateutil.parser import parse
                        elif f"{root}.{a.name}" in ALL_TARGETS:
                            self.names[a.asname or a.name] = f"{root}.{a.name}"
                        elif root == "pandas" and a.name in ("tslib", "tslibs", "arrays", "_libs", "core"):
                            self.mods[a.asname or a.name] = "pandas"                   # from pandas._libs import tslib
                        elif root == "pyarrow" and a.name in PYARROW_TIME_TYPES:
                            self.mods[a.asname or a.name] = "pyarrow"
                elif isinstance(n, ast.ImportFrom) and n.module == "datetime" and n.level == 0:
                    for a in n.names:
                        if a.name in ("datetime", "date"):
                            self.dt_classes.add(a.asname or a.name)
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    body = [b for b in n.body if not (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant))]
                    if len(body) == 1 and isinstance(body[0], ast.Return) and body[0].value is not None and not n.args.args:
                        c = self._resolve(body[0].value)
                        if c:
                            self.returns[n.name] = c
                elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                    value = n.value
                    if isinstance(value, ast.Lambda) and not value.args.args:
                        cl = self._resolve(value.body)
                        for t in (n.targets if isinstance(n, ast.Assign) else [n.target]):
                            if cl and isinstance(t, ast.Name):
                                self.returns[t.id] = cl
                    targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                    c = self._resolve(value) if value is not None else None
                    m = self._module_of(value) if value is not None else None
                    for t in targets:
                        if isinstance(t, ast.Attribute) and c:
                            self.attr_names[t.attr] = c
                        if isinstance(t, ast.Name):
                            if c:
                                self.names[t.id] = c
                            if m:                           # P = pd
                                self.mods[t.id] = m
                            if isinstance(value, ast.Constant) and isinstance(value.value, str) and DATETIME_DTYPE.match(value.value):
                                self.dtype_consts.add(t.id)

    def visit_Module(self, node):
        self._collect(node)
        for n in ast.walk(node):                             # from pandas import *
            if isinstance(n, ast.ImportFrom) and n.module and n.module.split(".")[0] in MODULES and any(a.name == "*" for a in n.names):
                self._flag(n, None, "star import")
        self.generic_visit(node)

    def _scope(self, node):
        self.stack.append(node.name)
        self.kinds.append("class" if isinstance(node, ast.ClassDef) else "function")
        self.params.append(set())
        self.dtype_params.append(set())
        self.int_params.append(set())
        if not isinstance(node, ast.ClassDef):
            self._skip_tree(node.returns)
            a = node.args
            self.params[-1] = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs} | ({a.vararg.arg} if a.vararg else set())
            self.int_params[-1] = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs if isinstance(x.annotation, ast.Name) and x.annotation.id == "int"}
            pos = a.posonlyargs + a.args
            pairs = list(zip(pos[len(pos) - len(a.defaults):], a.defaults)) + [(k, d) for k, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None]
            self.dtype_params[-1] = ({k.arg for k, d in pairs if isinstance(d, ast.Constant) and isinstance(d.value, str) and DATETIME_DTYPE.match(d.value)})
            for d in list(a.defaults) + [d for d in a.kw_defaults if d is not None]:        # function as a default argument
                self._reference(d, "default argument")
            self._lookahead_forms(node)
        self.generic_visit(node)
        self.stack.pop()
        self.kinds.pop()
        self.params.pop()
        self.dtype_params.pop()
        self.int_params.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scope

    # names of functions that build a LABEL on purpose: a forward shift there is the label (the function name says so)
    LABEL_FUNCTION = re.compile(r"label|target|forward|fwd|outcome|realised|realized|future|ahead|settle|payoff|lead", re.I)
    PARSERS = {"as_timestamp", "parse_time", "to_datetime", "Timestamp", "as_datetime", "time_index", "time_series", "parse_clock", "ns_clamped"}
    DATE_KEY = re.compile(r"(filing|filed|known_at|known_time|available|publication|published|accepted)", re.I)

    def _index_sources(self, func):
        """Names (and expressions) that hold an index position which is -1 when a lookup finds no earlier label: ``get_indexer(..., method=...)`` (also wrapped in int() / np.int64 / .item(), subscripted,
        or tuple-unpacked) and ``searchsorted(...) - 1``."""
        def core(x):
            while True:
                if isinstance(x, ast.Subscript):
                    x = x.value
                elif isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id in ("int", "np.int64") and x.args:
                    x = x.args[0]
                elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr in ("item", "tolist", "astype", "to_numpy") and not x.args:
                    x = x.func.value
                elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr in ("astype",) and x.args:
                    x = x.func.value
                elif isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and isinstance(x.func.value, ast.Attribute) and x.func.value.attr in ("np",):
                    return x
                else:
                    return x

        def source(x) -> bool:
            x = core(x)
            if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "get_indexer" and any(k.arg == "method" for k in x.keywords):
                return True
            if isinstance(x, ast.BinOp) and isinstance(x.op, ast.Sub) and isinstance(x.right, ast.Constant) and x.right.value == 1:
                left = core(x.left)
                return isinstance(left, ast.Call) and ((isinstance(left.func, ast.Attribute) and left.func.attr == "searchsorted") or (isinstance(left.func, ast.Name) and left.func.id == "searchsorted"))
            return False
        names = {}
        for n in ast.walk(func):
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                value = n.value
                if value is None or not source(value):
                    continue
                for t in targets:
                    for leaf in ast.walk(t):
                        if isinstance(leaf, ast.Name):
                            names[leaf.id] = value
        return source, names

    def _lookahead_forms(self, func) -> None:
        """Spellings of a look-ahead that no time-parse rule sees (rounds 11-12): an index from ``get_indexer(method=...)`` or ``searchsorted(...) - 1`` that is -1 when the instant precedes the first label (and
        ``x[-1]`` is then the LAST row) used with no check of THAT index against 0 or -1; ``reindex`` / ``fillna(method='bfill'|'nearest')``; ``merge_asof(direction='forward'|'nearest')``; ``shift(-n)`` and
        ``rolling(center=True)`` outside a function whose name says it builds a label or a forward quantity; ``max`` / ``min`` / ``sorted`` of date TEXT (``'2023-8-4' > '2023-11-03'`` as text)."""
        source, names = self._index_sources(func)
        compared = set()                                          # names checked against 0 / -1 / 1, or clamped (clip / max / min / where), or validated by a count check
        validated = {x.value for d in getattr(func, "decorator_list", []) for x in ast.walk(d) if isinstance(x, ast.Constant) and isinstance(x.value, str)}
        for c in ast.walk(func):
            if isinstance(c, ast.Compare):
                parts = [c.left, *c.comparators]
                if any(isinstance(k, ast.Constant) and k.value in (0, -1, 1) for k in parts):
                    compared |= {x.id for k in parts for x in ast.walk(k) if isinstance(x, ast.Name)}
            elif isinstance(c, ast.Call):
                callee = c.func.attr if isinstance(c.func, ast.Attribute) else getattr(c.func, "id", "")
                if callee in ("clip", "max", "min", "maximum", "minimum", "where", "positive_int", "finite_number", "finite_limit", "checked_counts", "int_in_range"):
                    compared |= {x.id for a in [*c.args, *[k.value for k in c.keywords]] for x in ast.walk(a) if isinstance(x, ast.Name)}
        compared |= validated
        for n in ast.walk(func):
            if isinstance(n, ast.Subscript):
                idx = n.slice
                if source(idx) or (isinstance(idx, ast.Name) and idx.id in names and idx.id not in compared):
                    self._flag(n, None, "an index from get_indexer(method=...) / searchsorted()-1 used without a check against 0 or -1")
                    continue
                if isinstance(idx, ast.Name) is False and any(isinstance(x, ast.Name) and x.id in names and x.id not in compared for x in ast.walk(idx)):
                    self._flag(n, None, "an index from get_indexer(method=...) / searchsorted()-1 used without a check against 0 or -1")
            if not isinstance(n, ast.Call):
                continue
            kw = {k.arg: k.value for k in n.keywords if k.arg}
            fname = n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else "")
            const = lambda key: kw[key].value if key in kw and isinstance(kw[key], ast.Constant) else None   # noqa: E731
            if const("method") in ("bfill", "backfill", "nearest"):
                self._flag(n, None, "a backward fill / nearest lookup reads a LATER label")
            if fname == "merge_asof" and const("direction") in ("forward", "nearest"):
                self._flag(n, None, "merge_asof(direction='forward'/'nearest') reads a later row")
            if fname == "rolling" and const("center") is True:
                self._flag(n, None, "a centred rolling window reads later rows")
            if fname == "shift":
                first = n.args[0] if n.args else kw.get("periods")
                params = {a.arg for a in [*func.args.args, *func.args.kwonlyargs]} if hasattr(func, "args") else set()
                if isinstance(first, ast.UnaryOp) and isinstance(first.op, ast.USub):           # shift(-<parameter>): the SIGN of a caller's count picks the direction, so a negative one reads later rows
                    used = {x.id for x in ast.walk(first.operand) if isinstance(x, ast.Name)} & params
                    if used and not (used & compared) and not self.LABEL_FUNCTION.search(".".join(self.stack)):
                        self._flag(n, None, "shift(-count) with an unchecked count parameter: a negative count reads later rows")
            if fname in ("max", "min", "sorted"):
                key = kw.get("key")
                parts = []
                if key is not None and isinstance(key, ast.Lambda):
                    parts.append(key.body)
                for arg in n.args[:1]:
                    if isinstance(arg, (ast.GeneratorExp, ast.ListComp, ast.SetComp)):
                        parts.append(arg.elt)
                for part in parts:
                    text_key = any(isinstance(x, ast.Subscript) and isinstance(x.slice, ast.Constant) and isinstance(x.slice.value, str) and self.DATE_KEY.search(x.slice.value) for x in ast.walk(part))
                    parsed = any(isinstance(x, ast.Call) and (x.func.attr if isinstance(x.func, ast.Attribute) else getattr(x.func, "id", "")) not in ("str", "len") for x in ast.walk(part))      # the date is passed to a parser or converter, not compared as text
                    if text_key and not parsed:
                        self._flag(n, None, "max / min / sorted of date text compares strings, not instants")

    def _skip_tree(self, node):
        if node is not None:
            self.skip.update(id(x) for x in ast.walk(node))

    def visit_Subscript(self, node):                           # dict[pd.Timestamp, float]: a generic type argument
        self._skip_tree(node.slice)
        self.generic_visit(node)

    def visit_AnnAssign(self, node):
        self._skip_tree(node.annotation)
        self.generic_visit(node)

    def visit_arg(self, node):
        self._skip_tree(node.annotation)
        self.generic_visit(node)

    def visit_Lambda(self, node):
        self.params.append({x.arg for x in node.args.args})
        self.dtype_params.append(set())
        self.int_params.append(set())
        self.kinds.append("function")
        self.generic_visit(node)
        self.params.pop()
        self.dtype_params.pop()
        self.int_params.pop()
        self.kinds.pop()

    @staticmethod
    def _root(node):
        """The Name at the base of ``x``, ``x.a``, ``x['a']``, ``x[0].a`` (or None)."""
        while isinstance(node, (ast.Attribute, ast.Subscript)):
            node = node.value
        return node if isinstance(node, ast.Name) else None

    def _is_param(self, name_node) -> bool:
        return any(name_node.id in p for p in self.params)

    def _flag(self, node, target, kind):
        if id(node) in self.flagged:
            return
        self.flagged.add(id(node))
        self.sites.append((node, target, kind))
        self.hits.append(f"{self.path}::{'.'.join(self.stack) or '<module>'}::{ast.unparse(node)}")

    def _reference(self, node, kind):
        """A function value handed on without being called here (stored, returned, chosen): flag when it is a target."""
        if node is not None and id(node) not in self.skip and self._resolve(node):
            self._flag(node, self._resolve(node), kind)

    # ---------------------------------------------------------------- functions stored as values
    def visit_Dict(self, node):
        for v in node.values:
            self._reference(v, "stored in a dict")
        self.generic_visit(node)

    def _seq(self, node):
        for v in node.elts:
            self._reference(v, "stored in a sequence")
        self.generic_visit(node)

    visit_List = visit_Tuple = visit_Set = _seq

    def visit_IfExp(self, node):
        self._reference(node.body, "chosen by a conditional")
        self._reference(node.orelse, "chosen by a conditional")
        self.generic_visit(node)

    def visit_Return(self, node):
        self._reference(node.value, "returned")
        self.generic_visit(node)

    def visit_Assign(self, node):
        if self.kinds and self.kinds[-1] == "class":          # a class attribute called through self / the class
            self._reference(node.value, "class attribute")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        f = node.func
        target = self._resolve(f)
        name = f.id if isinstance(f, ast.Name) else (f.attr if isinstance(f, ast.Attribute) else "")
        if name in SQL_CALLS and node.args and SQL_TIME_TEXT.search(" ".join(x.value for x in ast.walk(node.args[0]) if isinstance(x, ast.Constant) and isinstance(x.value, str))):
            self._flag(node, None, "SQL text-to-time conversion")                                # duckdb / sqlite turn text into an instant inside the query: no strict gate
        elif isinstance(f, ast.Attribute) and f.attr in STR_TIME_METHODS and isinstance(f.value, ast.Attribute) and f.value.attr == "str":
            self._flag(node, None, "str accessor text-to-time conversion")
        if name in ("cast", "array", "scalar", "chunked_array", "from_pandas", "from_arrays") and any(self._pyarrow_time_type(x) for a in list(node.args) + [k.value for k in node.keywords] for x in ast.walk(a)):          # table.cast(pa.timestamp('ns')): typing.cast is not this
            self._flag(node, None, "pyarrow time cast")
        elif self._extra_forms(node, f, name):
            return self.generic_visit(node)
        if name in NOT_VALUE_CALLS:
            for a in node.args:
                self.skip.update(id(x) for x in ast.walk(a))
        if isinstance(f, ast.Attribute) and f.attr == "__call__" and self._resolve(f.value):
            self._flag(node, self._resolve(f.value), "__call__")
        elif target in TARGETS_PARAM:
            names = [a for a in list(node.args) + [k.value for k in node.keywords if k.arg in (None, "start", "end", "data", "value", "arg", "ordinal")] if isinstance(a, (ast.Name, ast.Attribute, ast.Subscript))]
            if any(self._is_param(self._root(a)) for a in names if self._root(a) is not None):          # x, self.lag, cfg['lag'], x[0]
                self._flag(node, target, "parameter passed straight to a time constructor")
        elif target:
            args = list(node.args) + [k.value for k in node.keywords if k.arg is None or k.arg not in OPTION_KEYWORDS | {"unit", "format"}]
            stated = any(k.arg in ("format", "unit") and isinstance(k.value, ast.Constant) and k.value.value is not None for k in node.keywords)
            if args and not stated and not all(_literal(a) for a in args):
                self._flag(node, target, "call")
        elif name == "fromisoformat" and node.args and isinstance(node.args[0], ast.Name) and self._is_param(node.args[0]):       # datetime / date / Timestamp .fromisoformat(x) of an untrusted parameter: no numeric guard, no 'now' guard, no NaT
            self._flag(node, None, "fromisoformat")
        elif name in READERS_WITH_DATES and any(k.arg == "parse_dates" and not (isinstance(k.value, ast.Constant) and not k.value.value) for k in node.keywords):
            self._flag(node, None, f"{name}(parse_dates)")
        elif name == "getattr" and len(node.args) >= 2 and self._module_of(node.args[0]) and not isinstance(node.args[1], ast.Constant):
            self._flag(node, None, "getattr with a variable name")
        elif self._dtype_call(node, name):
            self._flag(node, None, "astype" if name == "astype" else "dtype")
        elif name not in NOT_VALUE_CALLS:
            refs = [a for a in list(node.args) + [k.value for k in node.keywords] if self._resolve(a)]
            if refs:
                self._flag(node, self._resolve(refs[0]), "reference")
        self.generic_visit(node)

    def _pyarrow_time_type(self, x) -> bool:
        return isinstance(x, ast.Call) and ((isinstance(x.func, ast.Attribute) and x.func.attr in PYARROW_TIME_TYPES and self._module_of(x.func.value) == "pyarrow")
                                            or (isinstance(x.func, ast.Name) and self.mods.get(x.func.id) == "pyarrow" and x.func.id in PYARROW_TIME_TYPES))

    def _is_dt_class(self, f) -> bool:
        if isinstance(f, ast.Name):
            return f.id in self.dt_classes
        return isinstance(f, ast.Attribute) and f.attr in ("datetime", "date") and isinstance(f.value, ast.Name) and f.value.id in self.dt_mods

    def _extra_forms(self, node: ast.Call, f, name: str) -> bool:
        """Further ways to build an instant from untrusted input; True when the call was flagged here."""
        args = list(node.args) + [k.value for k in node.keywords]
        nonliteral = bool(args) and not all(_literal(a) for a in args)
        if isinstance(f, ast.Name) and f.id in ("eval", "exec") and args and not (isinstance(args[0], ast.Call) and ast.unparse(args[0].func) == "compile"):       # eval('pd.Timestamp')(x): code built from text
            self._flag(node, None, "eval")
        elif name == "read_json" and ((isinstance(f, ast.Attribute) and self._module_of(f.value) == "pandas" and not any(k.arg == "convert_dates" for k in node.keywords))
                                      or any(k.arg == "convert_dates" and not (isinstance(k.value, ast.Constant) and not k.value.value) for k in node.keywords)):                       # the default is convert_dates=True
            self._flag(node, None, "read_json(convert_dates)")
        elif isinstance(f, ast.Attribute) and name in STDLIB_PARSE_METHODS and nonliteral:        # datetime.strptime / fromtimestamp / utcfromtimestamp / fromordinal, time.mktime / strptime
            self._flag(node, None, name)
        elif self._is_dt_class(f) and (any(isinstance(a, ast.Starred) and any(isinstance(n, ast.Name) and self._is_param(n) for n in ast.walk(a)) for a in node.args) or any(isinstance(a, ast.Name) and self._is_param(a) and not any(a.id in p for p in self.int_params) for a in args)):      # datetime(year, ...) with an un-annotated parameter
            self._flag(node, None, "datetime(...) from a parameter")
        elif nonliteral and isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "type" and len(f.args) == 1 and any(isinstance(n, ast.Name) and self._is_param(n) and n.id not in ("self", "cls") for n in ast.walk(f.args[0])):
            self._flag(node, None, "type(<parameter>)(x)")                                           # the class of an element of an untrusted index, called on a value: a Timestamp constructor in disguise
        elif nonliteral and ((isinstance(f, ast.Call) and isinstance(f.func, ast.Name) and f.func.id == "type" and len(f.args) == 1 and isinstance(f.args[0], ast.Call) and self._resolve(f.args[0].func))
                             or (isinstance(f, ast.Attribute) and f.attr == "__class__" and isinstance(f.value, ast.Call) and self._resolve(f.value.func))):         # type(pd.Timestamp('2030'))(x), pd.Timestamp('2030').__class__(x)
            self._flag(node, None, "class of a time object called")
        elif nonliteral and name in EMAIL_PARSERS and (isinstance(f, ast.Name) or ast.unparse(f).startswith(("email.", "utils.", "eu."))):
            self._flag(node, None, "email.utils date parser")
        elif name in BUSDAY_FUNCS and isinstance(f, ast.Attribute) and self._module_of(f.value) == "numpy" and any(isinstance(x, (ast.Name, ast.Attribute, ast.Subscript)) and self._root(x) is not None and self._is_param(self._root(x)) for x in args):
            self._flag(node, None, "numpy business-day function on text")
        elif name in ("cast", "strptime") and any(isinstance(x, ast.Attribute) and x.attr in POLARS_TIME_TYPES and isinstance(x.value, ast.Name) and x.value.id in ("pl", "polars")
                                                  for a in args for x in ast.walk(a)):
            self._flag(node, None, "polars cast to a time type")
        elif nonliteral and name in PANDAS_ARRAY_PARSERS and ((isinstance(f, ast.Attribute) and self._module_of(f.value) == "pandas") or (isinstance(f, ast.Name) and f.id == "DatetimeArray")):
            self._flag(node, None, "pandas array / C-level date parser")
        else:
            return False
        return True

    # ---------------------------------------------------------------- datetime dtypes
    def _is_dtype_expr(self, a) -> bool:
        if isinstance(a, ast.Constant):
            return isinstance(a.value, str) and bool(DATETIME_DTYPE.match(a.value))
        if isinstance(a, ast.Name):
            return a.id in self.dtype_consts or any(a.id in p for p in self.dtype_params)
        if isinstance(a, ast.JoinedStr):                       # f'datetime64[{u}]'
            first = a.values[0] if a.values else None
            return isinstance(first, ast.Constant) and isinstance(first.value, str) and bool(DATETIME_DTYPE.match(first.value))
        if isinstance(a, ast.Dict):                           # astype({'d': 'datetime64[ns]'})
            return any(v is not None and self._is_dtype_expr(v) for v in a.values)
        if isinstance(a, ast.Call) and ast.unparse(a.func).split(".")[-1] == "DatetimeTZDtype":
            return True
        if isinstance(a, ast.Call) and ast.unparse(a.func).split(".")[-1] in ("dtype", "pandas_dtype") and a.args:
            return self._is_dtype_expr(a.args[0])
        return False

    def _dtype_call(self, node: ast.Call, name: str) -> bool:
        if name in NOT_VALUE_CALLS or name in ("dtype", "pandas_dtype", "issubdtype", "isdtype"):
            return False
        if name in ("astype", "view") and node.args and self._is_dtype_expr(node.args[0]):
            return True
        if any(k.arg == "dtype" and self._is_dtype_expr(k.value) for k in node.keywords) and (node.args or node.keywords):
            return True
        return name in ("asarray", "array", "ascontiguousarray", "zeros", "empty", "full", "ones", "fromiter", "frombuffer", "arange") and len(node.args) >= 2 and self._is_dtype_expr(node.args[1])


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
    "read_json with convert_dates=False": "import pandas as pd\ndef f(p):\n    return pd.read_json(p, convert_dates=False)\n",
    "a method called read_json": "class A:\n    def f(self, k):\n        return self.read_json(k, 'x')\n",
    "read_sql without parse_dates": "import pandas as pd\ndef f(q, c):\n    return pd.read_sql(q, c)\n",
    "type(self)(...)": "class A:\n    def f(self, ch):\n        return type(self)(**ch)\n",
    "datetime(*literal)": "import datetime as dt\nx = dt.datetime(*(2030, 1, 1))\n",
    "datetime(*local)": "import datetime as dt\ndef f(s):\n    parts = [int(p) for p in s.split('-')]\n    return dt.date(*parts)\n",
    "period_range of literals": "import pandas as pd\nx = pd.period_range('2030-01', periods=3, freq='M')\n",
    "astype timedelta64[D]": "def f(s):\n    return s.astype('timedelta64[D]')\n",
    "datetime.date of an int-annotated year": "import datetime as dt\ndef f(year: int):\n    return dt.date(year, 1, 1)\n",
    "datetime.date of literals": "from datetime import date\nx = date(2030, 1, 1)\n",
    "datetime.fromtimestamp of a literal": "import datetime as dt\nx = dt.datetime.fromtimestamp(0)\n",
    "exec of a compiled file (a plugin loader)": "def f(p, ns):\n    exec(compile(p.read_text(), str(p), 'exec'), ns)\n",
    "net.eval() of a model": "def f(net):\n    return net.eval()\n",
    "typing.cast": "from typing import cast\ndef f(x):\n    return cast(int, x)\n",
    "dtype parameter that is not a datetime dtype": "def f(s, d='float64'):\n    return s.astype(d)\n",
    "np.timedelta64 of literals": "import numpy as np\nx = np.timedelta64(120, 'D')\n",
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
    "a tuple of classes inside isinstance": PD + "def f(x):\n    return isinstance(x, (pd.Timestamp, str))\n",
    "a class in a generic annotation": PD + "def f(x: dict[pd.Timestamp, float] | None = None) -> list[pd.Timestamp]:\n    y: dict[pd.Timestamp, float] = {}\n    return []\n",
    "date_range of a PARSED parameter": "import pandas as pd\nfrom src.utils.timeparse import as_timestamp\ndef f(start):\n    return pd.date_range(as_timestamp(start, name='start'), periods=3)\n",
    "Timedelta of keywords and a duration helper": PD + "from src.utils.timeparse import parse_duration\ndef f(step, h):\n    return pd.Timedelta(days=1), pd.Timedelta(hours=h), parse_duration(step)\n",
    "date_range of a local, derived value": PD + "def f(x):\n    first = x.index[0]\n    return pd.date_range(first, periods=3)\n",
    "a dtype that is not a datetime": "import numpy as np\ndef f(x):\n    return np.asarray(x, 'float64'), x.view('i8'), x.astype({'a': 'float64'})\n",
    "astype of a constant that is not a datetime dtype": "KIND = 'float64'\ndef f(s):\n    return s.astype(KIND)\n",
    "read_csv without parse_dates": PD + "def f(p):\n    return pd.read_csv(p, dtype=str)\n",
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


# Round 7 hardening: forms that read a time from untrusted text or a number without going through pandas' datetime constructors (each also has a pin in tests/test_verify_section5_round7_time.py).
NEW_FORMS = {
    "self.parse alias": "import pandas as pd\nclass A:\n    def __init__(self):\n        self.parse = pd.Timestamp\n    def f(self, x):\n        return self.parse(x)\n",
    "eval": "import pandas as pd\ndef f(x):\n    return eval('pd.Timestamp')(x)\n",
    "astype dtype parameter": "def f(s, d='datetime64[ns]'):\n    return s.astype(d)\n",
    "read_json convert_dates": "import pandas as pd\ndef f(x):\n    return pd.read_json(x, convert_dates=['d'])\n",
    "pyarrow cast": "import pyarrow as pa\ndef f(t):\n    return t.cast(pa.timestamp('ns'))\n",
    "pyarrow from-import cast": "from pyarrow import timestamp\ndef f(t):\n    return t.cast(timestamp('ns'))\n",
    "fromordinal": "import datetime as dt\ndef f(x):\n    return dt.date.fromordinal(x)\n",
    "strptime": "import datetime as dt\ndef f(x):\n    return dt.datetime.strptime(x, '%Y')\n",
    "fromtimestamp": "from datetime import datetime\ndef f(x):\n    return datetime.fromtimestamp(x)\n",
    "mktime": "import time\ndef f(t):\n    return time.mktime(t)\n",
    "datetime(year) from a parameter": "from datetime import datetime\ndef f(y):\n    return datetime(y, 1, 1)\n",
    "np.timedelta64 of a parameter": "import numpy as np\ndef f(x):\n    return np.timedelta64(x, 's')\n",
    "dateutil parser": "from dateutil import parser\ndef f(x):\n    return parser.parse(x)\n",
    "dateutil parse from-import": "from dateutil.parser import parse as p\ndef f(x):\n    return p(x)\n",
    "deep pandas path": "import pandas as pd\ndef f(x):\n    return pd.core.tools.datetimes.to_datetime(x)\n",
    "type(...)(x)": "import pandas as pd\ndef f(x):\n    return type(pd.Timestamp('2030-01-01'))(x)\n",
    "__class__(x)": "import pandas as pd\ndef f(x):\n    return pd.Timestamp('2030-01-01').__class__(x)\n",
}


@pytest.mark.parametrize("name", list(NEW_FORMS))
def test_the_guard_flags_the_round_7_forms(name):
    assert _hits(NEW_FORMS[name]), name


# Round 8 hardening (each form also has a pin in tests/test_verify_section5_round8_time.py).
NEW_FORMS_8 = {
    "read_json default": "import pandas as pd\ndef f(p):\n    return pd.read_json(p)\n",
    "read_excel(parse_dates)": "import pandas as pd\ndef f(p, c):\n    return pd.read_excel(p, parse_dates=c)\n",
    "read_sql_query(parse_dates)": "import pandas as pd\ndef f(q, k, c):\n    return pd.read_sql_query(q, k, parse_dates=c)\n",
    "Timedelta(self.x)": "import pandas as pd\nclass A:\n    def f(self):\n        return pd.Timedelta(self.lag)\n",
    "to_timedelta(cfg['x'])": "import pandas as pd\ndef f(cfg):\n    return pd.to_timedelta(cfg['lag'])\n",
    "Timedelta(x[0])": "import pandas as pd\ndef f(x):\n    return pd.Timedelta(x[0])\n",
    "astype timedelta64[ns]": "def f(s):\n    return s.astype('timedelta64[ns]')\n",
    "timedelta_range(start=x)": "import pandas as pd\ndef f(x):\n    return pd.timedelta_range(start=x, periods=3)\n",
    "pa.array(type=pa.timestamp)": "import pyarrow as pa\ndef f(x):\n    return pa.array(x, type=pa.timestamp('s'))\n",
    "astype(DatetimeTZDtype)": "import pandas as pd\ndef f(s):\n    return s.astype(pd.DatetimeTZDtype(tz='UTC'))\n",
    "pd.__dict__": "import pandas as pd\ndef f(x):\n    return pd.__dict__['Timestamp'](x)\n",
    "vars(pd)": "import pandas as pd\ndef f(x):\n    return vars(pd)['to_datetime'](x)\n",
    "dateutil parser().parse": "import dateutil.parser as dp\ndef f(x):\n    return dp.parser().parse(x)\n",
    "dateutil isoparse": "from dateutil import parser\ndef f(x):\n    return parser.isoparse(x)\n",
    "datetime(*x)": "import datetime as dt\ndef f(x):\n    return dt.datetime(*x)\n",
    "type(idx[0])(x)": "def f(idx, x):\n    return type(idx[0])(x)\n",
}


@pytest.mark.parametrize("name", list(NEW_FORMS_8))
def test_the_guard_flags_the_round_8_forms(name):
    assert _hits(NEW_FORMS_8[name]), name


# ------------------------------------------------------------------------------------------------------------------------------ round 11: a padded index lookup used without a -1 check
ROUND11_EVASIONS = {
    "get_indexer(method='pad')[0] as an index": "def f(dates, d):\n    return dates[dates.get_indexer([d], method='pad')[0]]\n",
    "get_indexer(method='ffill') through a variable": "def f(dates, d):\n    i = dates.get_indexer([d], method='ffill')[0]\n    return dates[i]\n",
    "get_indexer(method='pad') whole array as an index": "def f(dates, d):\n    return dates[dates.get_indexer([d], method='pad')]\n",
}
ROUND11_CLEAN = {
    "pad lookup with a -1 check": "def f(dates, d):\n    i = dates.get_indexer([d], method='pad')[0]\n    if i < 0:\n        raise ValueError('before')\n    return dates[i]\n",
    "exact get_indexer": "def f(dates, d):\n    return dates[dates.get_indexer([d])[0]]\n",
}


@pytest.mark.parametrize("name", sorted(ROUND11_EVASIONS))
def test_the_guard_flags_an_unchecked_padded_index_lookup(name):
    assert _hits(ROUND11_EVASIONS[name]), name


@pytest.mark.parametrize("name", sorted(ROUND11_CLEAN))
def test_the_guard_accepts_a_checked_or_exact_index_lookup(name):
    assert not _hits(ROUND11_CLEAN[name]), name
