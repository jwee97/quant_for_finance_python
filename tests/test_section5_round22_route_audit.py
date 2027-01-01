"""Round 22 route audit: time-named keys read from a REQUEST mapping in src/webapp (the shape the parameter-only guard never saw; the round-21 ``development_end`` / ``chain_date`` defects lived there).

``tests/route_time_audit_r22.txt`` lists, with a reason each, every function whose request time read the guard cannot prove gated. The list may only shrink (FROZEN_AUDIT); a new handler that reads a time key must gate it."""
from __future__ import annotations

import ast
from pathlib import Path

from tests.strict_gate_guard import is_gated, request_reads

ROOT = Path(__file__).resolve().parents[1]
FROZEN_AUDIT = 42


def _audit() -> dict:
    out = {}
    for ln in (ROOT / "tests" / "route_time_audit_r22.txt").read_text(encoding="utf-8").splitlines():
        if ln.strip() and not ln.startswith("#"):
            k, reason = ln.split(" | ", 1)
            assert len(reason) >= 25, k
            out[k] = reason
    return out


def _ungated() -> set:
    found = set()
    for f in sorted((ROOT / "src" / "webapp").rglob("*.py")):
        tree = ast.parse(f.read_text(encoding="utf-8"))
        owner = {id(n): c.name for c in ast.walk(tree) if isinstance(c, ast.ClassDef) for n in c.body}
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                reads = request_reads(n)
                if reads and not is_gated(n, sorted({lab for lab, _n, _v in reads}), f, owner.get(id(n))):
                    found.add(f"{f.relative_to(ROOT).as_posix()}:{n.name}")
    return found


def test_every_request_time_read_in_the_routes_is_gated_or_audited_with_a_reason():
    listed, found = _audit(), _ungated()
    assert found <= set(listed), f"a route handler reads a time key from the request without a gate the guard can see (gate it, or review and list it): {sorted(found - set(listed))}"
    assert set(listed) <= found, f"listed but gated (or gone) now, remove from tests/route_time_audit_r22.txt: {sorted(set(listed) - found)}"
    assert len(listed) <= FROZEN_AUDIT


def test_the_round_22_gated_route_readers_convert_offsets_and_refuse_zone_less_clock_text():
    import pytest
    from src.webapp.universe import UniverseBuilder
    from src.webapp.data_api import ApiError, DataApi
    for text, day in (("2023-02-10T00:30:00+05:00", "2023-02-09"), ("2023-02-10T23:30:00-05:00", "2023-02-11"), ("2023-02-10", "2023-02-10")):
        assert UniverseBuilder.start_for(_FakeSource(), text) == day
        assert DataApi._chain_date({"chain_source": "massive_past", "chain_date": text}) == day
    for bad in ("2023-02-10 10:00", "2023-02-10T10:00:00"):
        with pytest.raises(ValueError):
            UniverseBuilder.start_for(_FakeSource(), bad)
        with pytest.raises(ApiError):
            DataApi._chain_date({"chain_source": "massive_past", "chain_date": bad})


class _FakeSource:
    default_years = 0
