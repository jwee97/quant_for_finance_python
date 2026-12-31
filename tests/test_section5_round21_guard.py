"""Round-21 enforcement of the strict time-gate guard (tests/strict_gate_guard.py, rebuilt again in round 21): a gate counts only if it is a REAL gate callable (resolved to timeparse's base gates or to a definition that
calls one on its own parameter), dominates every use of the parameter, and is not an idiom that merely looks like one. Supersedes tests/test_section5_round20_guard.py (its lists are the round-20 state; see tests/retired_round17.txt)."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.strict_gate_guard import BASE_GATES, gate_callables, is_gated, time_params

ROOT = Path(__file__).resolve().parents[1]
STRICT_SCOPE = ("src/research", "src/marketdata", "src/dataplatform", "src/fundamentals/pitstore.py", "src/fundamentals/pit.py", "src/fundamentals/store.py", "src/fundamentals/lab", "src/ml/provenance.py", "src/ml/pit.py")
ALL = ["src/research", "src/dataplatform", "src/marketdata", "src/ml", "src/fundamentals", "src/portfolio", "src/strategies", "src/engine", "src/execution_sim", "src/ledger", "src/signals", "src/alphalab"]
FROZEN_EXEMPT = 67
FROZEN_PREFIXES = 9


def _lines(name: str) -> dict:
    out = {}
    for ln in (ROOT / "tests" / name).read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            k, reason = ln.split(" | ", 1)
            assert len(reason) >= 20, k
            out[k] = reason
    return out


def _flagged() -> set:
    found: dict = {}
    for p in ALL:
        q = ROOT / p
        for f in sorted(q.rglob("*.py")):
            tree = ast.parse(f.read_text(encoding="utf-8"))
            owner = {id(n): c.name for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for n in c.body}
            for n in ast.walk(tree):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not n.name.startswith("_") or n.name in ("__init__", "__post_init__")):
                    names = time_params(n)
                    if names:
                        k = f"{f.relative_to(ROOT).as_posix()}:{n.name}"
                        found[k] = is_gated(n, names, f, owner.get(id(n))) and found.get(k, True)
    return {k for k, g in found.items() if not g}


def _in_scope(key: str) -> bool:
    return key.startswith(STRICT_SCOPE)


def test_every_time_parameter_in_the_strict_scope_has_a_real_dominating_gate_or_a_listed_reason():
    listed = _lines("strict_time_gate_exempt_r21.txt")
    flagged = {k for k in _flagged() if _in_scope(k)}
    assert flagged <= set(listed), f"ungated time parameter in the strict scope (gate it before any use with a real gate, or list it with a reason): {sorted(flagged - set(listed))}"
    assert set(listed) <= flagged, f"listed but gated (or gone) now, remove from tests/strict_time_gate_exempt_r21.txt: {sorted(set(listed) - flagged)}"
    assert len(listed) <= FROZEN_EXEMPT, "the round-21 exempt list may only shrink"


def test_every_flagged_function_outside_the_strict_scope_sits_under_a_listed_package_prefix():
    prefixes = _lines("strict_time_gate_scope_r21.txt")
    assert len(prefixes) <= FROZEN_PREFIXES, "the out-of-scope prefix list may only shrink"
    flagged = {k for k in _flagged() if not _in_scope(k)}
    stray = sorted(k for k in flagged if not any(k.startswith(p) for p in prefixes))
    assert not stray, f"flagged outside the strict scope and under no listed prefix: {stray[:20]}"
    assert all(any(k.startswith(p) for k in flagged) for p in prefixes), "a listed prefix no longer matches any flagged function: remove it so the list shrinks"
    assert not any(p.startswith("src/fundamentals/lab") for p in prefixes)


def test_the_base_gates_exist_in_timeparse_and_derived_gates_are_found():
    assert {"refuse_naive_clock_time", "refuse_naive_clock_times", "refuse_naive_clock_text", "utc_clock_timestamp"} <= BASE_GATES
    gates = gate_callables()
    assert {"_gate_vintage", "_gate_text_clock", "refuse_zoneless_known", "step_panel"} <= gates
    assert "refuse_nothing" not in gates and "parse_time" not in gates and "as_timestamp" not in gates


_G = "from src.utils.timeparse import refuse_naive_clock_time\n"
BAD = [
    "def f(as_of, k):\n    x = (refuse_naive_clock_time(as_of, 'a', ValueError) if k else None)\n    return parse(as_of)\n",
    "def f(as_of, k):\n    k and refuse_naive_clock_time(as_of, 'a', ValueError)\n    return parse(as_of)\n",
    "def f(as_of):\n    try:\n        x = parse(as_of)\n    finally:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return x\n",
    "def f(as_of, naive_clock='refuse'):\n    naive_clock = 'utc'\n    if naive_clock == 'refuse':\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return parse(as_of)\n",
    "def f(as_of):\n    def refuse_naive_clock_time(*a, **k): pass\n    refuse_naive_clock_time(as_of, 'a', ValueError)\n    return parse(as_of)\n",
    "def f(as_of):\n    refuse_nothing(as_of)\n    return parse(as_of)\n",
    "def f(as_of):\n    return parse(as_of, naive_clock='utc')\n",
    "def f(t):\n    return parse(t)\n",                                                                       # a differently named time parameter (usage)
    "def f(*args):\n    return parse(*args)\n",                                                                # forwarded varargs
    "def f(**kw):\n    return parse(**kw)\n",                                                                  # forwarded kwargs
    "@_strict_fake\ndef f(as_of):\n    return parse(as_of)\n",
    "def f(as_of):\n    try:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    except ValueError:\n        if False:\n            raise\n    return parse(as_of)\n",
    "def f(as_of):\n    try:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    except ValueError:\n        def g():\n            raise\n    return parse(as_of)\n",
    "def f(as_of):\n    g = (refuse_naive_clock_time(as_of, 'a', ValueError) for _ in [1])\n    return parse(as_of)\n",
    "def f(as_of):\n    [refuse_naive_clock_time(as_of, 'a', ValueError) for _ in []]\n    return parse(as_of)\n",
    "def f(as_of):\n    h = lambda: refuse_naive_clock_time(as_of, 'a', ValueError)\n    return parse(as_of)\n",
    "def f(as_of):\n    while as_of is None:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return parse(as_of)\n",
    "def f(as_of):\n    if as_of is None or refuse_naive_clock_time(as_of, 'a', ValueError):\n        pass\n    return parse(as_of)\n",
    "def f(as_of):\n    assert refuse_naive_clock_time(as_of, 'a', ValueError) or True\n    return parse(as_of)\n",
]
GOOD = [
    "def f(as_of):\n    refuse_naive_clock_time(as_of, 'a', ValueError)\n    return parse(as_of)\n",
    "def f(as_of=None, naive_clock='refuse'):\n    if as_of is not None and naive_clock == 'refuse':\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return parse(as_of)\n",
    "def f(known=None):\n    k = 1 if known is None else refuse_naive_clock_time(known, 'k', ValueError)\n    return parse(known)\n",
    "def f(as_of):\n    try:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    except ValueError as e:\n        raise RuntimeError('x') from e\n    return parse(as_of)\n",
    "def f(ts):\n    refuse_naive_clock_time(ts, 'ts', ValueError)\n    return ts\n",
]


def _verdict(src: str) -> bool:
    fn = [n for n in ast.walk(ast.parse(_G + src)) if isinstance(n, ast.FunctionDef)][0]
    return is_gated(fn, time_params(fn))


@pytest.mark.parametrize("src", BAD)
def test_the_guard_refuses_this_non_dominating_idiom(src):
    fn = [n for n in ast.walk(ast.parse(_G + src)) if isinstance(n, ast.FunctionDef)][0]
    names = time_params(fn)
    assert names and not is_gated(fn, names)


@pytest.mark.parametrize("src", GOOD)
def test_the_guard_accepts_a_real_dominating_gate(src):
    assert _verdict(src)
