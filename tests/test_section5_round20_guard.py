"""Round-20 enforcement of the rebuilt strict time-gate guard (tests/strict_gate_guard.py).

The round-16 guard accepted any gate CALL that mentioned the parameter's name (a gate in a dead branch, behind a flag defaulting off, swallowed by try/except or contextlib.suppress, in a never-called nested def, or
applied to ``len(as_of)`` passed), and its name pattern missed ts, at, since, until, day, date, decision_times, start_time, end_time. The rebuilt guard needs a DOMINATING gate on the parameter itself, and finds time
parameters by name, by annotation and by a date-like default. This file (1) runs it over the strict scope and requires every flagged function to be gated, listed with a reason, or (2) outside the scope under a
listed package prefix with a reason; (3) freezes both lists (they may only shrink); (4) holds its own evasion corpus so the guard cannot be quietly weakened.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from tests.strict_gate_guard import is_gated, time_params

ROOT = Path(__file__).resolve().parents[1]
STRICT_SCOPE = ("src/research", "src/marketdata", "src/dataplatform", "src/fundamentals/pitstore.py", "src/fundamentals/pit.py", "src/fundamentals/store.py", "src/ml/provenance.py", "src/ml/pit.py")
ALL = ["src/research", "src/dataplatform", "src/marketdata", "src/ml", "src/fundamentals", "src/portfolio", "src/strategies", "src/engine", "src/execution_sim", "src/ledger", "src/signals", "src/alphalab"]
FROZEN_R20_EXEMPT = 10
FROZEN_SCOPE_PREFIXES = 13


def _lines(name: str) -> dict:
    out = {}
    for ln in (ROOT / "tests" / name).read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            k, reason = ln.split(" | ", 1)
            assert len(reason) >= 20, k
            out[k] = reason
    return out


def _flagged() -> dict:
    found: dict = {}
    for p in ALL:
        q = ROOT / p
        for f in (sorted(q.rglob("*.py")) if q.is_dir() else [q]):
            for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and (not n.name.startswith("_") or n.name in ("__init__", "__post_init__")):
                    names = time_params(n)
                    if names:
                        k = f"{f.relative_to(ROOT).as_posix()}:{n.name}"
                        found[k] = is_gated(n, names) and found.get(k, True)
    return {k for k, g in found.items() if not g}


def _in_scope(key: str) -> bool:
    return any(key.startswith(s) for s in STRICT_SCOPE)


def test_every_time_parameter_in_the_strict_scope_has_a_dominating_gate_or_a_listed_reason():
    old = {ln.split(" | ")[0] for ln in (ROOT / "tests" / "strict_time_gate_exempt.txt").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    r20 = _lines("strict_time_gate_exempt_r20.txt")
    flagged = {k for k in _flagged() if _in_scope(k)}
    assert flagged <= old | set(r20), f"ungated time parameter in the strict scope (gate it before any use, or list it with a reason): {sorted(flagged - old - set(r20))}"
    assert set(r20) <= flagged, f"listed but gated (or gone) now, remove from tests/strict_time_gate_exempt_r20.txt: {sorted(set(r20) - flagged)}"
    assert len(r20) <= FROZEN_R20_EXEMPT, "the round-20 exempt list may only shrink"


def test_every_flagged_function_outside_the_strict_scope_sits_under_a_listed_package_prefix():
    prefixes = _lines("strict_time_gate_scope_r20.txt")
    assert len(prefixes) <= FROZEN_SCOPE_PREFIXES, "the out-of-scope prefix list may only shrink"
    flagged = {k for k in _flagged() if not _in_scope(k)}
    old = {ln.split(" | ")[0] for ln in (ROOT / "tests" / "strict_time_gate_exempt.txt").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    stray = sorted(k for k in flagged - old if not any(k.startswith(p) for p in prefixes))
    assert not stray, f"flagged outside the strict scope and under no listed prefix: {stray[:20]}"
    assert all(any(k.startswith(p) for k in flagged) for p in prefixes), "a listed prefix no longer matches any flagged function: remove it so the list shrinks"


_G = "from src.utils.timeparse import refuse_naive_clock_time\n"
BAD = [
    "def f(as_of):\n    if False:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of, check=False):\n    if check:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of):\n    try:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    except ValueError:\n        pass\n    return as_of\n",
    "def f(as_of):\n    def inner():\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of):\n    refuse_naive_clock_time(len(as_of), 'a', ValueError)\n    return as_of\n",
    "import contextlib\ndef f(as_of):\n    with contextlib.suppress(ValueError):\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of):\n    x = as_of\n    refuse_naive_clock_time(as_of, 'a', ValueError)\n    return x\n",                                  # used before the gate
    "def f(as_of, items):\n    for i in items:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",                 # a loop may not run
    "def f(as_of):\n    while False:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of):\n    g = lambda: refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of, mode='x'):\n    if mode == 'strict':\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",                  # a flag that is not the naive_clock policy
    "def f(as_of, naive_clock='utc'):\n    if naive_clock == 'refuse':\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",             # the policy default is not 'refuse'
    "def f(as_of):\n    refuse_naive_clock_time('2024-01-01', 'a', ValueError)\n    return as_of\n",                                       # a gate on something else
    "def f(ts):\n    return ts\n",                                                                                                    # the widened name list
    "def f(when: 'pd.Timestamp'):\n    return when\n",                                                                                # by annotation
    "def f(x='2024-01-02'):\n    return x\n",                                                                                         # by date-like default
]
GOOD = [
    "def f(as_of):\n    refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(as_of=None, naive_clock='refuse'):\n    if as_of is not None and naive_clock == 'refuse':\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    return as_of\n",
    "def f(ts, items):\n    n = len(items)\n    refuse_naive_clock_time(ts, 'ts', ValueError)\n    return n, ts\n",
    "def f(as_of):\n    try:\n        refuse_naive_clock_time(as_of, 'a', ValueError)\n    except ValueError as e:\n        raise RuntimeError('x') from e\n    return as_of\n",
    "def f(dates, naive_clock='refuse'):\n    _gate(naive_clock, dates=dates)\n    return dates\n",
]


def _verdict(src: str) -> bool:
    fn = [n for n in ast.walk(ast.parse(_G + src)) if isinstance(n, ast.FunctionDef)][0]
    return is_gated(fn, time_params(fn))


@pytest.mark.parametrize("src", BAD)
def test_the_rebuilt_guard_refuses_this_evasion_or_missing_gate(src):
    assert not _verdict(src)


@pytest.mark.parametrize("src", GOOD)
def test_the_rebuilt_guard_accepts_a_real_dominating_gate(src):
    assert _verdict(src)
