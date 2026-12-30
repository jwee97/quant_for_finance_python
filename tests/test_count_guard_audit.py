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


# The frozen anchor of the dated tiers lives in THIS file (a literal) and in the frozen entry files; the editable ledger cannot create a tier, raise a count or add an entry.
FROZEN_TIERS = {"2026-12-24": ("tests/count_guard_detected_r15_frozen.txt", 102), "2026-12-25": ("tests/count_guard_detected_r16_frozen.txt", 6), "2026-12-26": ("tests/count_guard_detected_r17_frozen.txt", 99), "2026-12-29": ("tests/count_guard_detected_r18_frozen.txt", 2)}


def _tiers():
    """(strict entries, detected entries with their tier headers)."""
    strict = _lines("count_guard_count_ledger.txt")
    tiers, cur = [], None
    for ln in (ROOT / "tests" / "count_guard_count_ledger_detected.txt").read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln.startswith("# TIER "):
            cur = {"header": ln, "count": int(ln.rsplit(" COUNT ", 1)[1]), "entries": []}
            tiers.append(cur)
        elif ln and not ln.startswith("#"):
            assert cur is not None, "a detected-tier entry needs a dated '# TIER <date> <reason> COUNT <n>' header above it"
            cur["entries"].append(ln)
    return strict, tiers


def test_the_count_ledger_only_shrinks(rows):
    strict, tiers = _tiers()
    ledger = set(strict) | {e for t in tiers for e in t["entries"]}
    now = set(audit_mod.unguarded(rows, "count"))
    assert not now - ledger, f"a count parameter that reaches a sink is unguarded and not in the ledger (new code must guard it): {sorted(now - ledger)[:20]}"
    assert not ledger - now, f"guarded (or gone) now: remove these lines from the ledger tiers so they shrink: {sorted(ledger - now)[:20]}"


def test_the_strict_tier_is_literally_shrink_only_and_every_detected_tier_is_dated_and_capped():
    base = {ln.strip() for ln in (ROOT / "tests" / "count_guard_count_ledger_r13_baseline.txt").read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")}
    strict, tiers = _tiers()
    assert len(base) == 1030, "the frozen round-13 baseline must not be edited"
    assert set(strict) <= base, f"the strict tier may only hold entries of the frozen round-13 baseline: {sorted(set(strict) - base)[:10]}"
    assert len(strict) == len(set(strict)) <= 1030
    seen = set()
    for t in tiers:
        assert __import__("re").search(r"\d{4}-\d{2}-\d{2}", t["header"]), "a detected tier is dated"
        assert len(t["entries"]) <= t["count"], f"a detected tier may only shrink: {t['header']} now holds {len(t['entries'])}"
        assert not (set(t["entries"]) & base), "an entry of the frozen baseline belongs to the strict tier"
        assert not (set(t["entries"]) & seen), "an entry is in one tier only"
        seen |= set(t["entries"])
    assert not (set(strict) & seen)



def test_the_dated_tiers_are_bound_to_a_frozen_anchor_outside_the_editable_ledger():
    import re
    strict, tiers = _tiers()
    frozen = {}
    for date, (fname, n) in FROZEN_TIERS.items():
        entries = set(_lines(Path(fname).name))
        assert len(entries) == n, f"the frozen tier {date} must hold exactly {n} entries (never edited)"
        frozen[date] = entries
    assert [re.search(r"\d{4}-\d{2}-\d{2}", t["header"]).group(0) for t in tiers] == sorted(FROZEN_TIERS), "an unknown or missing tier header (a new tier needs a reviewed FROZEN_TIERS entry and a frozen file)"
    for t in tiers:
        date = re.search(r"\d{4}-\d{2}-\d{2}", t["header"]).group(0)
        assert t["count"] == FROZEN_TIERS[date][1], "a tier header COUNT may not be edited"
        assert set(t["entries"]) <= frozen[date], f"an entry that is not in the frozen {date} set: {sorted(set(t['entries']) - frozen[date])[:5]}"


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
