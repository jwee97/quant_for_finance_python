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

ALLOW = [  # (file, source text, reason). The text must cover the exact flagged construct on its line (not merely occur on the same line): a second array on the line is reported on its own.
    ("app.js", "for (const w of [92, 78, 64])", "widths in percent of the loading skeleton bars: presentation"),
    ("charts.js", "[1, 2, 2.5, 5, 10].map", "tick-step mantissa ladder of the axis: presentation"),
    ("charts.js", "[1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000]", "tick-step ladder of a count axis: presentation"),
    ("charts.js", "[[1, 1.5, 2, 3, 4, 5, 7.5], [1, 2, 5], [1, 3], [1]]", "tick-step ladders of a log axis (one ladder per number of decades): presentation"),
    ("charts.js", "[1, 2, 3, 6].find", "month tick steps of a date axis: presentation"),
    ("charts.js", "[1, 2, 5, 10].find", "year tick steps of a date axis: presentation"),
    ("charts.js", "[128, 128, 128]", "neutral grey fallback for an unparsable colour: presentation"),
    ("charts.js", "[0, 0.5, 1]", "gradient stop offsets of the colour legend: presentation"),
    ("charts_ec.js", "[4, 4, 0, 0]", "border radius of a bar: presentation"),
    ("charts_ec.js", "[0, 0, 4, 4]", "border radius of a bar: presentation"),
    ("charts_ec.js", "[2, 2, 0, 0]", "border radius of a bar: presentation"),
    ("charts_ec.js", "[0, 0, 2, 2]", "border radius of a bar: presentation"),
    ("charts_ec.js", "x: [1, 2]", "ECharts custom-series dimension indexes (which columns of a row are x and y), not data"),
    ("charts_ec.js", "[128, 128, 128]", "neutral grey fallback for an unparsable colour: presentation"),
    ("charts_ec.js", "[0, 0.5, 1]", "gradient stop offsets of the colour legend: presentation"),
    ("datacontracts.js", "levels: [0.1, 0.5, 0.9], values: [-0.02, 0.01, 0.04]", "an EXAMPLE contract typed into the contract-validator demonstration form: quantile LEVELS [0.1, 0.5, 0.9] (a request setting) and invented example VALUES [-0.02, 0.01, 0.04], declared in the same record as 'quantiles of a fixed illustrative density'; the validator checks shape, ordering and provenance of the typed record, it computes no research result and nothing drawn from it is a chart"),
    ("distributional.js", "[0, 1, 2]", "row indexes of a table (0, 1, 2) selecting server fields, not data"),
    ("execution_realism.js", "body.latencies = [0, 5, 20, 60]", "the latency grid REQUESTED from the server (an input to the study), not an output"),
    ("forecast.js", "F.plan ? F.plan.horizons : [5, 10, 21, 63]", "fallback horizons in trading days when the plan has not loaded: a request setting"),
    ("forecast.js", "[1, 2, 3, 5, 10, 15, 21, 42, 63].filter", "candidate horizon steps used to PICK which server fan points to label: selection, not data"),
    ("fundamentals_enter.js", "for (const k of [3, 2, 1])", "year offsets for pre-filling the data-entry form's period columns"),
    ("fundamentals_expansion.js", "[1, 2, 3, 4, 5, 6, 7, 8].map((i) => \"S\" + i)", "PRE-EXISTING: typedReturns builds synthetic demonstration rows typed into the form from a seeded LCG on a user click; they are sent to the server as the user's input and labelled; this entry covers the supplier numbering S1..S8 on that line: labels, not data"),
    ("fundamentals_expansion.js", "[[\"Cloud\", 600, 540, 500], [\"Devices\", 300, 270, 270], [\"Services\", 100, 90, 90]]", "default example text of a data-entry form: three typed segment records (an invented company 'G') the user can edit and send, labelled as the form's input; not a research output"),
    ("fundamentals_expansion.js", "[3, 4, 5, 6, 7, 8]", "indexes of the example suppliers that the typed demonstration rows give a relation to: labels, not data"),
    ("importance.js", "[5, 10, 15, 20, valid.length]", "candidate sizes (top-N features) offered in a selector; they choose how many server-ranked rows to show, they are not data"),
    ("inference_foundations.js", "[0, 1, 2, 3].map((j) =>", "column indexes of the 4 models of the Wave 3 DEMONSTRATION INPUT (the 'Load a synthetic example' button: a seeded client-side generator fills the form's text area with squared normals, model 3 shifted by 0.6); the rows are POSTED as the user's input, which the server reports as user_provided (it cannot know how they were made), so the page itself labels the result 'Synthetic example (unedited)' while the form is exactly as the button left it and 'Your numbers' once the user changes anything; flagged as a client-side generator of numbers (owner of the file: Wave 3), not a research output"),
    ("options.js", "[7, 30, 60, 120, 240]", "target expiries (days) used to pick which surface slices to draw: selection, not data"),
    ("options.js", "[1, 2, 4, 5, 9, 14, 19, 29]", "row indexes selecting server fields of a table: not data"),
    ("options_lab.js", '"[[1, -0.7, 0.1], [-0.7, 1, -0.05], [0.1, -0.05, 1]]"', "default text of an input form field (a correlation matrix, labelled HYPOTHETICAL unless you estimated it): a request setting"),
    ("rates.js", "[[\"dlam\", 0.05, 6, \"The decay\"], [\"horizon\", 1, 250, \"The horizon\"], [\"test_days\", 100, 5000, \"The test window\"], [\"step\", 1, 60, \"The step\"]]", "name, minimum, maximum and label of four input sliders: form limits, not data"),
    ("scenarios.js", "S.plan ? S.plan.horizons : [5, 10, 21, 63]", "fallback horizons in trading days when the plan has not loaded: a request setting"),
    ("surface3d.js", "[1, 3, 5].map", "hex-colour channel offsets: presentation"),
    ("systemic.js", '"[[10000000,0,0],[0,10000000,0],[0,0,10000000]]"', "default text of an input form field (a gamma matrix): a request setting"),
    ("systemic.js", '"[[0,0,0],[3,0,0],[0,3,0]]"', "default text of an input form field (exposures): a request setting"),
    ("tradechart.js", "for (const step of [1, 2, 3, 6, 12, 24, 60])", "month tick steps of a date axis: presentation"),
    ("tune.js", "T.plan ? T.plan.holdouts : [0.2, 0.3, 0.4]", "fallback holdout fractions when the plan has not loaded: a request setting"),
    ("workspaces.js", "[0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]", "the SHA-256 initial hash values (fractional parts of the square roots of the first eight primes): a mathematical constant of the checksum, not data"),
]
PY_ALLOW = [  # (file, key, literal, reason)
    ("builders.py", "level", "0.95", "the declared nominal level of the Dvoretzky-Kiefer-Wolfowitz band: the same constant is inside its half-width formula (alpha = 0.05) and is recomputed in recompute.py"),
]


# ------------------------------------------------------------------------------------------------------------------------------------ JavaScript: a tokeniser, then token-level rules
_TOKEN = re.compile(r"""
    (?P<ws>\s+)|(?P<lc>//[^\n]*)|(?P<bc>/\*.*?\*/)
  |(?P<str>'(?:\\.|[^'\\\n])*'|"(?:\\.|[^"\\\n])*")
  |(?P<tpl>`(?:\\.|[^`\\])*`)
  |(?P<num>0[xX][0-9a-fA-F]+|0[bB][01]+|0[oO][0-7]+|(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)
  |(?P<id>[A-Za-z_$][\w$]*)
  |(?P<op>\*\*=?|=>|\.\.\.|[-+*/%=<>!&|?:.,;()\[\]{}~^])
""", re.X | re.S)
_REGEX = re.compile(r"/(?![/*])(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\n\[])+/[A-Za-z]*")
_REGEX_AFTER_ID = {"return", "typeof", "case", "of", "in", "instanceof", "delete", "void", "throw", "new", "else", "do", "yield", "await"}
LAYOUT_MATH = ("min", "max", "abs", "floor", "ceil", "round")           # the only Math members the framework script may use: they place and bound marks, they do not compute research numbers
NUMLIST_STR = re.compile(r"^\s*" + NUM + r"(?:[\s,;]+" + NUM + r"){2,}\s*$", re.I)
NUMLISTPART_STR = re.compile(r"^[\s,;]*(?:" + NUM + r"[\s,;]*)+$", re.I)
NUMARRAY_IN_STR = re.compile(r"\[\s*" + NUM + r"(?:\s*,\s*" + NUM + r"){2,}\s*\]", re.I)
NUMERIC_STR = re.compile(r"^\s*" + NUM + r"\s*$", re.I)


def _tokenise(text: str) -> list[tuple]:
    """``[(kind, value, line, start, end)]`` without whitespace and comments. A ``/`` that cannot be a division (after an operator, an opening bracket, a keyword or at the start) opens a regular-expression
    literal, which is matched as ONE token, so a regex that ends in ``//`` (``/https?:\\/\\//``) can no longer be read as a line comment that hides the rest of its line. An unterminated string degrades to
    operator tokens, which can only make the scan stricter, never blind."""
    out, pos, line = [], 0, 1
    while pos < len(text):
        prev = next((t for t in reversed(out)), None)
        if text[pos] == "/" and not text.startswith(("//", "/*"), pos) and (prev is None or (prev[0] == "op" and prev[1] not in (")", "]", "}")) or (prev[0] == "id" and prev[1] in _REGEX_AFTER_ID)):
            rm = _REGEX.match(text, pos)
            if rm:
                out.append(("re", rm.group(), line, pos, rm.end()))
                pos = rm.end()
                continue
        m = _TOKEN.match(text, pos)
        if not m:
            out.append(("op", text[pos], line, pos, pos + 1))
            pos += 1
            continue
        kind, val = m.lastgroup, m.group()
        if kind not in ("ws", "lc", "bc"):
            out.append((kind, val, line, pos, m.end()))
        line += val.count("\n")
        pos = m.end()
    return out


def tokens(text: str) -> list[tuple]:
    """``[(kind, value, line)]``: the token stream of ``_tokenise`` without the offsets."""
    return [(k, v, ln) for k, v, ln, _s, _e in _tokenise(text)]


def _array_spans(toks: list) -> list[tuple[int, int]]:
    stack, spans = [], []
    for i, t in enumerate(toks):
        if t[0] == "op" and t[1] == "[":
            stack.append(i)
        elif t[0] == "op" and t[1] == "]" and stack:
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


def _arrow_formula(toks: list, j: int):
    """For the ``=>`` at toks[j]: ``(params, body_tokens, end_index)`` when the body is one expression."""
    k = j - 1
    params = set()
    if toks[k][1] == ")":
        k -= 1
        while k >= 0 and toks[k][1] != "(":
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
        elif t[0] == "op" and t[1] in (",", ";") and depth == 0:
            break
        body.append(t)
        m += 1
    return params, body, m


def scan_js(text: str, name: str) -> list[dict]:
    """The hits of every rule over one script. A hit carries ``line``, ``text`` (its first line, stripped), ``why`` and the exact extent of the flagged construct inside ``lines_text`` (``lo``, ``hi``), so
    that an allowlist entry can be tied to that construct and not to the line around it."""
    lines = text.splitlines()
    full = _tokenise(text)
    toks = [(k, v, ln) for k, v, ln, _s, _e in full]
    line_off = [0]
    for ln in text.splitlines(keepends=True):
        line_off.append(line_off[-1] + len(ln))
    hits, seen = [], set()

    def add(a: int, b: int, why: str, start: int | None = None, stop: int | None = None):
        """The construct from token a to token b inclusive (or, for text inside a string, the characters start:stop of the source)."""
        s0, s1 = full[a][3] if start is None else start, full[b][4] if stop is None else stop
        line = text.count("\n", 0, s0) + 1
        if (s0, s1, why) in seen:
            return
        seen.add((s0, s1, why))
        end_line = text.count("\n", 0, s1) + 1
        first = line_off[line - 1]
        last = line_off[end_line] if end_line < len(line_off) else len(text)
        hits.append({"file": name, "line": line, "text": lines[line - 1].strip() if 0 < line <= len(lines) else "", "why": why, "lines_text": text[first:last], "lo": s0 - first, "hi": s1 - first})

    # (a) an array literal with three or more numeric elements, on one line or over many; Number('0.12') / parseFloat('0.12') elements count
    for a, b in _array_spans(toks):
        items = _top_level_items(toks, a, b)
        if sum(_is_numeric_item(it) for it in items) >= 3:
            add(a, b, "array of numeric literals")
        # (h) three or more tuples of numbers, however the elements are grouped: [[x, y], [x, y], [x, y]]
        tuples = 0
        for it in items:
            if len(it) >= 2 and it[0][1] == "[" and it[-1][1] == "]":
                inner = _top_level_items(it, 0, len(it) - 1)
                tuples += sum(_is_numeric_item(x) for x in inner) >= 2
        if tuples >= 3:
            add(a, b, "array of tuples of numeric literals")
    # (b) a data-bearing key given an array that starts with a number
    spans = dict(_array_spans(toks))
    for i in range(len(toks) - 3):
        if toks[i][0] in ("id", "str") and toks[i + 1][1] == ":" and toks[i + 2][1] == "[":
            key = toks[i][1].strip("'\"")
            j = i + 3
            if j < len(toks) and toks[j][0] == "op" and toks[j][1] in "+-":
                j += 1
            if key.lower() in KEY_NAMES and j < len(toks) and toks[j][0] == "num":
                add(i, spans.get(i + 2, i + 2), "numeric array under a data-bearing key")
    # (c) a string or template that holds a JSON array of numbers (also over several lines), or a plain list of numbers that is split into values
    for i, (k, v, ln) in enumerate(toks):
        if k in ("str", "tpl"):
            body = v[1:-1]
            split = i + 2 < len(toks) and toks[i + 1][1] == "." and toks[i + 2][1] == "split"
            m = NUMARRAY_IN_STR.search(body)
            if m and not re.sub(r"[\s\[\],.eE+\-\d]", "", body):                                    # the whole string is numbers and brackets: a numeric JSON text, flagged as a whole
                add(i, i, "numbers hidden in a string or template")
            elif m:
                add(i, i, "numbers hidden in a string or template", full[i][3] + 1 + m.start(), full[i][3] + 1 + m.end())
            elif split and NUMLIST_STR.match(body):
                add(i, i, "numbers hidden in a string or template")
    # (f) numbers hidden in a concatenation of strings ('0.1,' + '0.2,' + '0.3'): three or more numbers over the parts
    i = 0
    while i < len(toks):
        if toks[i][0] == "str" and NUMLISTPART_STR.match(toks[i][1][1:-1]):
            j = i
            while j + 2 < len(toks) and toks[j + 1][1] == "+" and toks[j + 2][0] == "str" and NUMLISTPART_STR.match(toks[j + 2][1][1:-1]):
                j += 2
            if j > i and len(re.findall(NUM, " ".join(t[1][1:-1] for t in toks[i:j + 1] if t[0] == "str"))) >= 3:
                add(i, j, "numbers hidden in a concatenation of strings")
            i = j + 1
        else:
            i += 1
    # (d) a series generated from an index range by a formula of numeric literals: Array.from({length}, (_, i) => 0.3 * i + 0.1), Array(n).fill(0).map(...), [...Array(n).keys()].map(...)
    for j, t in enumerate(toks):
        if t[0] == "op" and t[1] == "=>":
            f = _arrow_formula(toks, j)
            if not f:
                continue
            params, body, m = f
            start = next((q for q in range(j - 1, max(-1, j - 40), -1) if toks[q][0] == "id" and toks[q][1] == "Array"), None)
            if start is None:
                continue
            lits = sum(x[0] == "num" for x in body)
            ids = {x[1] for x in body if x[0] == "id"}
            ops = [x for x in body if x[0] == "op" and x[1] in ("*", "+", "-", "/", "**", "%")]
            only_arith = all(x[0] in ("num", "id") or (x[0] == "op" and x[1] in ("+", "-", "*", "/", "%", "(", ")", "**")) for x in body)
            if only_arith and lits >= 2 and ops and ids <= params:
                add(start, min(m, len(toks) - 1), "a series generated by a formula of numeric literals")
    # (e) the shared viz script computes nothing: only the layout members of Math, and no ** operator
    if name in CLIENT_NO_MATH:
        for i, (k, v, ln) in enumerate(toks):
            if k == "id" and v == "Math":
                nxt = toks[i + 1] if i + 1 < len(toks) else ("", "", ln)
                member = toks[i + 2][1] if i + 2 < len(toks) else ""
                if not (nxt[1] == "." and member in LAYOUT_MATH):
                    add(i, i, "the shared viz script uses Math beyond the layout members (min, max, abs, floor, ceil, round): a research number must come from the payload")
            elif k == "op" and v in ("**", "**="):
                add(i, i, "the shared viz script uses ** (computation of a research number)")
    return sorted(hits, key=lambda h: (h["line"], h["lo"], h["why"]))


def apply_allowlist_js(hits: list[dict]) -> tuple[list[dict], list[tuple]]:
    """(hits that are not allowed, allowlist entries that matched nothing). An entry allows a hit only when the entry's fragment occurs in the hit's own source lines AND that occurrence covers the exact
    extent of the flagged construct: a second construct on the same line, outside the fragment, is NOT absorbed."""
    used, bad = set(), []
    for h in hits:
        for k, (f, frag, _why) in enumerate(ALLOW):
            if h["file"] != f:
                continue
            lt = h["lines_text"]
            at = lt.find(frag)
            while at != -1:
                if at <= h["lo"] and at + len(frag) >= h["hi"]:
                    used.add(k)
                    break
                at = lt.find(frag, at + 1)
            if k in used and at != -1:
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


def _literal_generator(node: ast.AST) -> bool:
    """np.arange / np.linspace / range called with numeric literals only: an index range written out in full."""
    if isinstance(node, ast.Call) and node.args and not node.keywords:
        fn = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id if isinstance(node.func, ast.Name) else ""
        return fn in ("arange", "linspace", "range", "logspace") and all(_is_num(a) for a in node.args)
    return False


def _series_formula(node: ast.AST) -> bool:
    """A BinOp tree whose leaves are numeric literals and at least one literal index range: ``np.arange(5) * 0.3 + 0.1``."""
    leaves, gen = [], [False]

    def walk(n):
        if isinstance(n, ast.BinOp):
            walk(n.left)
            walk(n.right)
        elif isinstance(n, ast.UnaryOp):
            walk(n.operand)
        elif _literal_generator(n):
            gen[0] = True
        elif _is_num(n):
            leaves.append(n)
        else:
            leaves.append(None)

    walk(node)
    return isinstance(node, ast.BinOp) and gen[0] and all(x is not None for x in leaves) and bool(leaves)


NUMERIC_SEQ_ELEMENTS = 2


def scan_py(source: str, name: str) -> list[dict]:
    """Rules: (1) a numeric literal, or a list of three or more, under a data-bearing key of a payload dict or call keyword; (2) a list / tuple / set of three or more numeric literals ANYWHERE (under any key, bound to
    a variable, or wrapped in a call such as ``np.array([...])``); (3) three or more tuples of numbers (pairs); (4) a comprehension, list, set or dict, whose elements are arithmetic over literals and its own loop
    variable, iterating a literal range or list; (5) a literal index range combined with literals by arithmetic (``np.arange(5) * 0.3 + 0.1``); (6) a string constant that holds a list of three or more numbers
    (``json.loads('[0.1, 0.2, 0.3]')``, ``'0.1 0.2 0.3'.split()``). A tripwire: a number written as an ordinary scalar, or built across several statements, is not seen (layers 1 and 2 cover computed numbers)."""
    hits = []
    seen = set()

    def add(node, key, lit, why):
        if not any(f == name and k == key and lit == l for f, k, l, _ in PY_ALLOW) and (node.lineno, node.col_offset, why) not in seen:
            seen.add((node.lineno, node.col_offset, why))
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
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            if _numeric_seq(node):
                add(node, "<sequence>", ast.unparse(node), "a list of numeric literals")
            elif len(node.elts) >= 3 and sum(isinstance(e, (ast.List, ast.Tuple)) and sum(_is_num(x) for x in e.elts) >= NUMERIC_SEQ_ELEMENTS for e in node.elts) >= 3:
                add(node, "<sequence>", ast.unparse(node), "three or more tuples of numeric literals")
        if isinstance(node, ast.BinOp) and _series_formula(node):
            add(node, "<formula>", ast.unparse(node), "a series generated from a literal index range")
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and (NUMARRAY_IN_STR.search(node.value) or NUMLIST_STR.match(node.value)):
            add(node, "<string>", node.value[:60], "numbers hidden in a string constant")
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            gens = node.generators
            targets = {n.id for g in gens for n in ast.walk(g.target) if isinstance(n, ast.Name)}
            elt = node.value if isinstance(node, ast.DictComp) else node.elt
            if gens and all(_literal_iter(g.iter) for g in gens) and _literal_only(elt, targets) and _has_literal(elt):
                add(node, "<comprehension>", ast.unparse(node), "a series generated from numeric literals")
    return hits
