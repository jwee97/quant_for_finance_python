"""The count and direction audit (``scripts/count_guard_audit.py``) as a ratchet.

A lag, embargo, skip, delay, horizon, lookback, offset, gap, lead, hold or latency that reaches a shift, slice, rolling window, range or index must be refused when it is negative (or a flag, or not a whole
number) BEFORE it is used: ``prices.shift(-1)`` stamps a date with a later price. The audit lists every public callable's such parameters; this test fails when

* a direction-bearing parameter that reaches a sink is neither guarded (``checked_counts``, ``time_fields``, a raise or a validator call before the use) nor allowlisted with a reason
  (``tests/count_guard_allowlist.txt``), or an allowlisted one is guarded now (stale: remove the line);
* a count parameter is unguarded and not in ``tests/count_guard_count_ledger.txt``: that ledger records what was unguarded when the audit was introduced and may only SHRINK (a stale line fails too).

The detector itself is mutation-tested on a synthetic tree.
"""
from __future__ import annotations

import importlib.util
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("count_guard_audit", ROOT / "scripts" / "count_guard_audit.py")
audit_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_mod)


@pytest.fixture(scope="module")
def rows():
    return audit_mod.audit()


def _lines(name):
    return [ln.strip() for ln in (ROOT / "tests" / name).read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def test_every_direction_parameter_that_reaches_a_sink_is_guarded_or_allowlisted_with_a_reason(rows):
    allowed = {}
    for ln in _lines("count_guard_allowlist.txt"):
        key, reason = ln.split(" | ", 1)
        assert len(reason) >= 25, f"{key}: the reason is too short to be a reason"
        allowed[key] = reason
    unguarded = set(audit_mod.unguarded(rows, "direction"))
    assert not unguarded - set(allowed), f"direction-bearing parameters that reach a shift/slice/rolling/range/index sink with no guard (decorate with @checked_counts, or allowlist with a reason): {sorted(unguarded - set(allowed))[:20]}"
    assert not set(allowed) - unguarded, f"allowlisted but guarded (or gone) now, remove from tests/count_guard_allowlist.txt: {sorted(set(allowed) - unguarded)[:20]}"


def test_the_count_ledger_only_shrinks(rows):
    ledger = set(_lines("count_guard_count_ledger.txt"))
    now = set(audit_mod.unguarded(rows, "count"))
    assert not now - ledger, f"a count parameter that reaches a sink is unguarded and not in the ledger (new code must guard it): {sorted(now - ledger)[:20]}"
    assert not ledger - now, f"guarded (or gone) now: remove these lines from tests/count_guard_count_ledger.txt so the ledger shrinks: {sorted(ledger - now)[:20]}"


def test_the_audit_is_deterministic_and_covers_the_package(rows):
    again = audit_mod.audit()
    assert [r["key"] for r in rows] == [r["key"] for r in again] and [r["guard"] for r in rows] == [r["guard"] for r in again]
    direction = [r for r in rows if r["kind"] == "direction"]
    assert len(direction) > 800 and len({r["key"].rsplit(":", 1)[0] for r in direction}) > 700
    assert sum(r["guard"] == "decorator" for r in direction) > 250, "the direction-bearing parameters that checked_counts guards were 51 before round 13"


def _tree(tmp_path, body: str):
    (tmp_path / "src").mkdir(exist_ok=True)
    (tmp_path / "src" / "m.py").write_text(textwrap.dedent(body), encoding="utf-8")
    return audit_mod.audit(tmp_path)


@pytest.mark.parametrize("body,expected", [
    ("def f(x, lag=1):\n    return x.shift(lag)\n", "none"),
    ("def f(x, lag=1):\n    y = lag + 1\n    return x.shift(y)\n", "none"),
    ("def f(x, embargo=5):\n    return x[:-embargo]\n", "none"),
    ("def f(x, horizon=5):\n    return range(horizon)\n", "none"),
    ("def f(x, lookback=5):\n    return x.rolling(lookback).mean()\n", "none"),
    ("from src.utils.numeric import checked_counts\n@checked_counts(non_negative=('lag',), whole=('lag',))\ndef f(x, lag=1):\n    return x.shift(lag)\n", "decorator"),
    ("def f(x, lag=1):\n    if lag < 0:\n        raise ValueError('lag')\n    return x.shift(lag)\n", "raise"),
    ("def f(x, lag=1):\n    lag = positive_int(lag, 'lag', 0)\n    return x.shift(lag)\n", "raise"),
    ("def f(x, lag=1):\n    return x.shift(max(lag, 0))\n", "clamp"),
])
def test_the_detector_flags_an_unguarded_sink_use_and_accepts_every_form_of_guard(tmp_path, body, expected):
    got = _tree(tmp_path, body)
    name = next(r for r in got if r["key"].endswith(("lag", "embargo", "horizon", "lookback")))
    assert name["reaches_sink"] and name["guard"] == expected, name


def test_a_parameter_that_never_reaches_a_sink_is_not_flagged_and_a_private_function_is_skipped(tmp_path):
    got = _tree(tmp_path, "def f(x, lag=1):\n    return str(lag)\n\ndef _g(x, lag=1):\n    return x.shift(lag)\n")
    assert [r for r in got if r["guard"] == "none" and r["reaches_sink"]] == [] and all("_g" not in r["key"] for r in got)


def test_a_guard_that_runs_after_the_use_does_not_count(tmp_path):
    got = _tree(tmp_path, "def f(x, lag=1):\n    out = x.shift(lag)\n    if lag < 0:\n        raise ValueError('lag')\n    return out\n")
    assert next(r for r in got if r["key"].endswith(":lag"))["guard"] == "none"
