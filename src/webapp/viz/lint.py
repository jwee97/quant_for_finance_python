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
KEYED = re.compile(r"\b(values|xs|ys|counts|edges|points|data|lo|hi|mean|series|y|x|low|high|point)\s*:\s*\[\s*" + NUM, re.I)
MATH = re.compile(r"Math\.(random|exp|log|log10|log2|sqrt|pow|erf)\b|\*\*")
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
    ("fundamentals_expansion.js", "Relations JSON [{src, dst", "example JSON text shown as the form's default input"),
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


def _strip_comment(line: str) -> str:
    return re.sub(r"(?<!:)//.*$", "", line)


def _blank_block_comments(text: str) -> str:
    return re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), text, flags=re.S)


def scan_js(text: str, name: str) -> list[dict]:
    hits = []
    lines = text.splitlines()
    for i, (raw, blank) in enumerate(zip(lines, _blank_block_comments(text).splitlines()), 1):
        line = _strip_comment(blank)
        for rx, why in ((ARRAY, "array of numeric literals"), (KEYED, "numeric array under a data-bearing key")):
            m = rx.search(line)
            if m:
                hits.append({"file": name, "line": i, "text": raw.strip(), "why": why})
                break
        if name in CLIENT_NO_MATH and MATH.search(line):
            hits.append({"file": name, "line": i, "text": raw.strip(), "why": "the shared viz script computes a research number (Math.random/exp/log/sqrt/pow or **)"})
    return hits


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


def scan_py(source: str, name: str) -> list[dict]:
    hits = []
    for node in ast.walk(ast.parse(source)):
        pairs = []
        if isinstance(node, ast.Dict):
            pairs = [(k.value, v) for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant) and isinstance(k.value, str)]
        elif isinstance(node, ast.Call):
            pairs = [(k.arg, k.value) for k in node.keywords if k.arg]
        for key, v in pairs:
            if key not in DATA_KEYS:
                continue
            if _is_num(v):
                lit = ast.unparse(v)
            elif isinstance(v, (ast.List, ast.Tuple)) and sum(_is_num(e) for e in v.elts) >= 3:
                lit = ast.unparse(v)
            else:
                continue
            if not any(f == name and k == key and lit == l for f, k, l, _ in PY_ALLOW):
                hits.append({"file": name, "line": v.lineno, "key": key, "literal": lit, "why": "a numeric literal in a data-bearing position of a payload"})
    return hits
