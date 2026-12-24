"""Layer 3 of the genuine-calculation proof (PHASE_II P31.1.03): a static lint for hard-coded research outputs.

``scan_js(text, name)`` flags, in a visualisation script, (a) an array literal of three or more numeric literals, (b) a data-bearing key (``values``, ``xs``, ``counts``, ``edges``, ``points``, ``lo``,
``hi``, ``series`` ...) given a numeric array literal, and, for the files in ``CLIENT_NO_MATH`` (the shared viz framework), (c) any use of ``Math.random`` / ``Math.exp`` / ``Math.log`` /
``Math.sqrt`` / ``Math.pow`` / ``**``: the browser formats and draws, it does not compute research numbers.
``scan_py(source, name)`` flags, in a server builder, a numeric literal (or a list of numeric literals) placed under a data-bearing key of a payload dict or as a data keyword of a series call.

Every legitimate hit (tick-step ladders, colour channels, default form values, chart geometry, ...) is listed in ALLOW with the reason; an entry that no longer matches anything is itself a failure
(``stale_allowlist``) so the list cannot rot. Mathematical constants inside expressions (``math.log(10.0)``, ``4.0 * sigma``) are not in a data position and are not flagged: the recomputation
(``recompute.py``) is what proves their use. The lint finds a planted series; it cannot find a number fabricated by a computation: that is layers 1 and 2.
"""

from __future__ import annotations

import ast
import re

NUM = r"-?\d+(?:\.\d+)?(?:e[-+]?\d+)?"
ARRAY = re.compile(r"\[\s*" + NUM + r"(?:\s*,\s*" + NUM + r"){2,}\s*\]", re.I)
KEY_NAMES = {"values", "xs", "ys", "counts", "edges", "points", "data", "lo", "hi", "mean", "series", "y", "x", "low", "high", "point"}
CLIENT_NO_MATH = ("viz.js",)
DATA_KEYS = {"x", "y", "lo", "hi", "value", "values", "xs", "ys", "counts", "edges", "points", "data", "mean", "level", "series"}

ALLOW = [  # (file, text found on the flagged line, reason)
    ("app.js", "for (const w of [92, 78, 64])", "widths in percent of the loading skeleton bars: presentation"),
    ("charts.js", "[1, 2, 2.5, 5, 10].map", "tick-step mantissa ladder of the axis: presentation"),
    ("charts.js", "[1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000]", "tick-step ladder of a count axis: presentation"),
    ("charts.js", "[1, 1.5, 2, 3, 4, 5, 7.5]", "tick-step ladders of a log axis: presentation"),
    ("charts.js", "[1, 2, 3, 6].find", "month tick steps of a date axis: presentation"),
    ("charts.js", "[1, 2, 5, 10].find", "year tick steps of a date axis: presentation"),
    ("charts.js", "[128, 128, 128]", "neutral grey fallback for an unparsable colour: presentation"),
    ("charts.js", "[0, 0.5, 1]", "gradient stop offsets of the colour legend: presentation"),
    ("charts_ec.js", "[4, 4, 0, 0]", "border radius of a bar: presentation"),
    ("charts_ec.js", "[2, 2, 0, 0]", "border radius of a bar: presentation"),
    ("charts_ec.js", "[0, 0, 2, 2]", "border radius of a bar: presentation"),
    ("charts_ec.js", "x: [1", "ECharts custom-series dimension indexes (which columns of a row are x and y), not data"),
    ("charts_ec.js", "[128, 128, 128]", "neutral grey fallback for an unparsable colour: presentation"),
    ("charts_ec.js", "[0, 0.5, 1]", "gradient stop offsets of the colour legend: presentation"),
    ("datacontracts.js", "[0.1, 0.5, 0.9]", "quantile LEVELS of an example request form (the contract demonstration page), not a result"),
    ("distributional.js", "Predictive variance by distance from the data", "row indexes of a table (0, 1, 2) selecting server fields, not data"),
    ("execution_realism.js", "body.latencies = [0, 5, 20, 60]", "the latency grid REQUESTED from the server (an input to the study), not an output"),
    ("forecast.js", "F.plan ? F.plan.horizons : [5, 10, 21, 63]", "fallback horizons in trading days when the plan has not loaded: a request setting"),
    ("forecast.js", "[1, 2, 3, 5, 10, 15, 21, 42, 63].filter", "candidate horizon steps used to PICK which server fan points to label: selection, not data"),
    ("fundamentals_enter.js", "for (const k of [3, 2, 1])", "year offsets for pre-filling the data-entry form's period columns"),
    ("fundamentals_expansion.js", "const typedReturns = () => { const r = lcg(11)", "PRE-EXISTING: builds synthetic demonstration rows typed into the form from a seeded LCG on a user click; they are sent to the server as the user's input and labelled; flagged here for the verifier, not research output"),
    ("fundamentals_expansion.js", "Segment records JSON [{ticker", "default example text of a data-entry form: three typed segment records the user can edit and send, labelled as the form's input; not a research output"),
    ("fundamentals_expansion.js", "Relations JSON [{src, dst", "example JSON text shown as the form's default input"),
    ("importance.js", "for (const n of [...new Set([5, 10, 15, 20, valid.length]", "candidate sizes (top-N features) offered in a selector; they choose how many server-ranked rows to show, they are not data"),
    ("inference_foundations.js", "f.losses = Array.from({ length: 200 }", "WAVE 3 DEMONSTRATION INPUT, not a research output: the 'Load a synthetic example' button fills the form's text area with 200 x 4 loss rows from a seeded client-side generator (squared normals, one model shifted by 0.6); the rows are then POSTED to the server, which computes every result and reports its own origin; the button is labelled synthetic. Flagged here because it is a client-side generator of numbers (owner of the file: Wave 3), kept out of the framework script"),
    ("options.js", "want = [7, 30, 60, 120, 240]", "target expiries (days) used to pick which surface slices to draw: selection, not data"),
    ("options.js", "dens.drop_pct[n]", "row indexes selecting server fields of a table: not data"),
    ("options_lab.js", "Correlation (spot, volatility, rate) 3x3 JSON", "default text of an input form field: a request setting"),
    ("scenarios.js", "S.plan ? S.plan.horizons : [5, 10, 21, 63]", "fallback horizons in trading days when the plan has not loaded: a request setting"),
    ("surface3d.js", "[1, 3, 5].map", "hex-colour channel offsets: presentation"),
    ("systemic.js", "Factor correlation", "default text of an input form field: a request setting"),
    ("systemic.js", "Exposures JSON", "default text of an input form field: a request setting"),
    ("tradechart.js", "for (const step of [1, 2, 3, 6, 12, 24, 60])", "month tick steps of a date axis: presentation"),
    ("tune.js", "T.plan ? T.plan.holdouts : [0.2, 0.3, 0.4]", "fallback holdout fractions when the plan has not loaded: a request setting"),
]
PY_ALLOW = [  # (file, key, literal, reason)
    ("builders.py", "level", "0.95", "the declared nominal level of the Dvoretzky-Kiefer-Wolfowitz band: the same constant is inside its half-width formula (alpha = 0.05) and is recomputed in recompute.py"),
]


# ------------------------------------------------------------------------------------------------------------------------------------ JavaScript: a tokeniser, then token-level rules
_TOKEN = re.compile(r"""
    (?P<ws>\s+)|(?P<lc>//[^\n]*)|(?P<bc>/\*.*?\*/)
  |(?P<str>'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*")
  |(?P<tpl>`(?:\\.|[^`\\])*`)
  |(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
  |(?P<id>[A-Za-z_$][\w$]*)
  |(?P<op>\*\*=?|=>|\.\.\.|[-+*/%=<>!&|?:.,;()\[\]{}~^])
""", re.X | re.S)
LAYOUT_MATH = ("min", "max", "abs", "floor", "ceil", "round")           # the only Math members the framework script may use: they place and bound marks, they do not compute research numbers
NUMLIST_STR = re.compile(r"^\s*" + NUM + r"(?:[\s,;]+" + NUM + r"){2,}\s*$", re.I)
NUMARRAY_IN_STR = re.compile(r"\[\s*" + NUM + r"(?:\s*,\s*" + NUM + r"){2,}\s*\]", re.I)
NUMERIC_STR = re.compile(r"^\s*" + NUM + r"\s*$", re.I)


def tokens(text: str) -> list[tuple]:
    """``[(kind, value, line)]`` without whitespace and comments. A regex literal or an unterminated string degrades to operator tokens, which can only make the scan stricter, never blind."""
    out, pos, line = [], 0, 1
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if not m:
            out.append(("op", text[pos], line))
            pos += 1
            continue
        kind, val = m.lastgroup, m.group()
        if kind not in ("ws", "lc", "bc"):
            out.append((kind, val, line))
        line += val.count("\n")
        pos = m.end()
    return out


def _array_spans(toks: list) -> list[tuple[int, int]]:
    stack, spans = [], []
    for i, (k, v, _) in enumerate(toks):
        if k == "op" and v == "[":
            stack.append(i)
        elif k == "op" and v == "]" and stack:
            spans.append((stack.pop(), i))
    return spans


def _top_level_items(toks: list, a: int, b: int) -> list[list]:
    """The comma-separated items of the bracket pair at toks[a], toks[b] (nested brackets stay inside their item)."""
    items, cur, depth = [], [], 0
    for t in toks[a + 1:b]:
        if t[0] == "op" and t[1] in "([{":
            depth += 1
        elif t[0] == "op" and t[1] in ")]}":
            depth -= 1
        if t[0] == "op" and t[1] == "," and depth == 0:
            items.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        items.append(cur)
    return items


def _is_numeric_item(item: list) -> bool:
    if item and item[0][0] == "op" and item[0][1] in "+-":
        item = item[1:]
    if len(item) == 1 and item[0][0] == "num":
        return True
    return len(item) >= 3 and item[0][0] == "id" and item[0][1] in ("Number", "parseFloat") and item[1][1] == "(" and item[2][0] == "str" and bool(NUMERIC_STR.match(item[2][1][1:-1]))


def _formula_of_literals(toks: list, i: int) -> int | None:
    """If toks[i] opens ``Array.from({length ...}, (params) => BODY)`` whose BODY is arithmetic over numeric literals and the arrow's own parameters only, return the line, else None."""
    if not (toks[i][1] == "Array" and i + 2 < len(toks) and toks[i + 1][1] == "." and toks[i + 2][1] == "from"):
        return None
    j, depth = i + 3, 0
    while j < len(toks):
        if toks[j][1] == "=>" and depth == 1:
            break
        depth += (toks[j][1] in "([{") - (toks[j][1] in ")]}") if toks[j][0] == "op" else 0
        j += 1
    else:
        return None
    k = j - 1
    params = set()
    if toks[k][1] == ")":
        k -= 1
        while k > i and toks[k][1] != "(":
            if toks[k][0] == "id":
                params.add(toks[k][1])
            k -= 1
    elif toks[k][0] == "id":
        params.add(toks[k][1])
    body, depth, m = [], 0, j + 1
    if m < len(toks) and toks[m][1] == "{":
        return None                                                                           # a block body is not a single formula; other rules and layers 1-2 cover it
    while m < len(toks):
        t = toks[m]
        if t[0] == "op" and t[1] in "([{":
            depth += 1
        elif t[0] == "op" and t[1] in ")]}":
            if depth == 0:
                break
            depth -= 1
        body.append(t)
        m += 1
    lits = sum(t[0] == "num" for t in body)
    ids = {t[1] for t in body if t[0] == "id"}
    ops = [t for t in body if t[0] == "op" and t[1] in ("*", "+", "-", "/", "**", "%")]
    only_arith = all(t[0] in ("num", "id") or (t[0] == "op" and t[1] in "+-*/%()**") for t in body)
    return toks[i][2] if only_arith and lits >= 2 and ops and ids <= params else None


def scan_js(text: str, name: str) -> list[dict]:
    lines = text.splitlines()
    toks = tokens(text)
    hits, seen = [], set()

    def add(line: int, why: str):
        if (line, why) not in seen:
            seen.add((line, why))
            hits.append({"file": name, "line": line, "text": lines[line - 1].strip() if 0 < line <= len(lines) else "", "why": why})

    # (a) an array literal with three or more numeric elements, on one line or over many; Number('0.12') / parseFloat('0.12') elements count
    for a, b in _array_spans(toks):
        items = _top_level_items(toks, a, b)
        if sum(_is_numeric_item(it) for it in items) >= 3:
            add(toks[a][2], "array of numeric literals")
    # (b) a data-bearing key given an array that starts with a number
    for i in range(len(toks) - 3):
        if toks[i][0] in ("id", "str") and toks[i + 1][1] == ":" and toks[i + 2][1] == "[":
            key = toks[i][1].strip("'\"")
            j = i + 3
            if j < len(toks) and toks[j][0] == "op" and toks[j][1] in "+-":
                j += 1
            if key.lower() in KEY_NAMES and j < len(toks) and toks[j][0] == "num":
                add(toks[i][2], "numeric array under a data-bearing key")
    # (c) a string or template that holds a JSON array of numbers (also over several lines), or a plain list of numbers that is split into values
    for i, (k, v, ln) in enumerate(toks):
        if k in ("str", "tpl"):
            body = v[1:-1]
            split = i + 2 < len(toks) and toks[i + 1][1] == "." and toks[i + 2][1] == "split"
            if NUMARRAY_IN_STR.search(body) or (split and NUMLIST_STR.match(body)):
                add(ln, "numbers hidden in a string or template")
    # (d) Array.from({length}, (_, i) => formula of literals): a generated series
    for i, t in enumerate(toks):
        if t[0] == "id" and t[1] == "Array":
            line = _formula_of_literals(toks, i)
            if line is not None:
                add(line, "a series generated by a formula of numeric literals")
    # (e) the shared viz script computes nothing: only the layout members of Math, and no ** operator
    if name in CLIENT_NO_MATH:
        for i, (k, v, ln) in enumerate(toks):
            if k == "id" and v == "Math":
                nxt = toks[i + 1] if i + 1 < len(toks) else ("", "", ln)
                member = toks[i + 2][1] if i + 2 < len(toks) else ""
                if not (nxt[1] == "." and member in LAYOUT_MATH):
                    add(ln, "the shared viz script uses Math beyond the layout members (min, max, abs, floor, ceil, round): a research number must come from the payload")
            elif k == "op" and v in ("**", "**="):
                add(ln, "the shared viz script uses ** (computation of a research number)")
    return sorted(hits, key=lambda h: (h["line"], h["why"]))


def apply_allowlist_js(hits: list[dict]) -> tuple[list[dict], list[tuple]]:
    """(hits that are not allowed, allowlist entries that matched nothing)."""
    used, bad = set(), []
    for h in hits:
        for k, (f, frag, _why) in enumerate(ALLOW):
            if h["file"] == f and frag in h["text"]:
                used.add(k)
                break
        else:
            bad.append(h)
    return bad, [e for k, e in enumerate(ALLOW) if k not in used]


def _is_num(n: ast.AST) -> bool:
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
        n = n.operand
    return isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool)


def _numeric_seq(v: ast.AST) -> bool:
    return isinstance(v, (ast.List, ast.Tuple, ast.Set)) and sum(_is_num(e) for e in v.elts) >= 3


def _literal_only(node: ast.AST, targets: set) -> bool:
    """True when the expression holds numeric constants, the comprehension's own targets and arithmetic only: a series generated from literals."""
    if _is_num(node):
        return True
    if isinstance(node, ast.Name):
        return node.id in targets
    if isinstance(node, ast.BinOp):
        return _literal_only(node.left, targets) and _literal_only(node.right, targets)
    if isinstance(node, ast.UnaryOp):
        return _literal_only(node.operand, targets)
    return False


def _has_literal(node: ast.AST) -> bool:
    return any(_is_num(n) for n in ast.walk(node))


def _literal_iter(it: ast.AST) -> bool:
    if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
        return all(_is_num(a) for a in it.args)
    return isinstance(it, (ast.List, ast.Tuple)) and all(_is_num(e) for e in it.elts)


def scan_py(source: str, name: str) -> list[dict]:
    """Rules: (1) a numeric literal, or a list of three or more, under a data-bearing key of a payload dict or call keyword; (2) a list / tuple / set of three or more numeric literals under ANY key or bound to a
    variable; (3) a comprehension whose elements are arithmetic over literals and its own loop variable, iterating a literal range or list (a generated series)."""
    hits = []

    def add(node, key, lit, why):
        if not any(f == name and k == key and lit == l for f, k, l, _ in PY_ALLOW):
            hits.append({"file": name, "line": node.lineno, "key": key, "literal": lit, "why": why})

    for node in ast.walk(ast.parse(source)):
        pairs = []
        if isinstance(node, ast.Dict):
            pairs = [(k.value, v) for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        elif isinstance(node, ast.Call):
            pairs = [(k.arg, k.value) for k in node.keywords if k.arg]
        for key, v in pairs:
            if key in DATA_KEYS and _is_num(v):
                add(v, key, ast.unparse(v), "a numeric literal in a data-bearing position of a payload")
            elif _numeric_seq(v):
                add(v, key, ast.unparse(v), "a list of numeric literals in a payload")
        if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None and _numeric_seq(node.value):
            tgt = node.targets[0] if isinstance(node, ast.Assign) else node.target
            add(node.value, getattr(tgt, "id", ast.unparse(tgt)), ast.unparse(node.value), "a list of numeric literals bound to a variable")
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp)):
            gens = node.generators
            targets = {n.id for g in gens for n in ast.walk(g.target) if isinstance(n, ast.Name)}
            if gens and all(_literal_iter(g.iter) for g in gens) and _literal_only(node.elt, targets) and _has_literal(node.elt):
                add(node, "<comprehension>", ast.unparse(node), "a series generated from numeric literals")
    return hits
