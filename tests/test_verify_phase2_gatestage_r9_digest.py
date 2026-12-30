"""INDEPENDENT verification (gate stage round 9): what the mapping digest covers. Every constant named by the round-8 fixer must change the digest when edited (held); the regular expressions and tables that DEFINE
what a number, a blob and a tabular key are must too (pinned where they do not). NOT written by the implementer."""
from __future__ import annotations

import re

import pytest

from src.dataplatform import gate, gate_stages as S, route_classes


@pytest.mark.parametrize("const", ["DISPLAY_MAX_POINTS", "DISPLAY_TOTAL_POINTS", "COLUMN_MIN_LEN", "BLOB_MIN_CHARS", "HEX_MIN_CHARS", "WALK_MAX_DEPTH", "WALK_MAX_NODES", "STAT_MAX_NODES", "STAT_MAX_TEXT"])
def test_each_numeric_threshold_changes_the_digest(monkeypatch, const):
    before = S.mapping_digest()
    monkeypatch.setattr(gate, const, getattr(gate, const) + 1)
    assert S.mapping_digest() != before


def test_display_limits_and_tabular_keys_change_the_digest(monkeypatch):
    before = S.mapping_digest()
    monkeypatch.setitem(route_classes.DISPLAY_LIMITS, "/api/crypto/carry", (9999, 400, "x"))
    assert S.mapping_digest() != before
    monkeypatch.undo()
    monkeypatch.setitem(route_classes.DISPLAY_LIMITS, "/api/crypto/overview", (9999, 9999, "x"))
    assert S.mapping_digest() != before
    monkeypatch.undo()
    monkeypatch.setattr(gate, "_TABULAR_KEYS", set(gate._TABULAR_KEYS) | {"zzz"})
    assert S.mapping_digest() != before


@pytest.mark.parametrize("attr, new", [
    ("_NUMTOKEN", re.compile(r"(?!x)x")),
    ("_B64", re.compile(r"(?!x)x")),
    ("_HEX", re.compile(r"(?!x)x")),
])
def test_the_patterns_that_define_a_number_and_a_blob_change_the_digest(monkeypatch, attr, new):
    before = S.mapping_digest()
    monkeypatch.setattr(gate, attr, new)
    assert S.mapping_digest() != before
