"""Behaviour added by the Phase II wave 1 fixer: newline-safe patterns, nested secret redaction, structured audit findings, huge-integer refusal, quality input refusals."""
from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.dataplatform import quality as Q
from src.dataplatform.rawstore import RawStore, RawStoreError, SECRET_PARAMS
from src.experiment import validate_spec
from src.experiment import config as C
from src.research.context import TICKER

KW = dict(provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z")


@pytest.mark.parametrize("t", ["SPY", "^GSPC", "BRK.B", "EURUSD=X", "ES-F", "A", "A" * 12])
def test_legitimate_tickers_unchanged(t):
    assert TICKER.fullmatch(t)


@pytest.mark.parametrize("t", ["SPY\n", "spy", "", "A" * 13, " SPY", "SP Y"])
def test_bad_tickers_refused(t):
    assert not TICKER.fullmatch(t)


@pytest.mark.parametrize("ident", ["abc\n", "a b"])
def test_ident_refuses_newline_and_space(ident):
    assert not C.IDENT.fullmatch(ident)


def test_ticker_regexes_have_no_dollar_anchor():
    for rx in (TICKER, C.IDENT):
        assert "$" not in rx.pattern


def test_nested_redaction_mixed_case_headers_tuples_and_stable_plain_hash():
    s = RawStore(tempfile.mkdtemp())
    rec = s.put(b"b", params={"Authorization": "Bearer LEAK-AAAAAA", "h": {"X-Api-Key": "LEAK-BBBBBB", "ok": 1}, "l": ({"Token": "LEAK-CCCCCC"}, [{"password": "LEAK-DDDDDD"}]), "q": "abc"}, **KW)
    text = json.dumps(rec.as_dict())
    assert "LEAK" not in text
    assert rec.params["h"]["ok"] == 1 and rec.params["q"] == "abc"
    a = s.put(b"c", params={"n": {"x": 1, "y": [1, 2]}, "s": "v"}, **KW)
    b = s.put(b"c", params={"n": {"x": 1, "y": [1, 2]}, "s": "v"}, **KW)
    assert a.fetch_id == b.fetch_id and a.params == {"n": {"x": 1, "y": [1, 2]}, "s": "v"}


def test_exists_refuses_newline_address_and_accepts_real():
    s = RawStore(tempfile.mkdtemp())
    with pytest.raises(RawStoreError):
        s.exists("a" * 64 + "\n")
    assert s.exists("a" * 64) is False


def test_audit_reports_malformed_records_as_findings():
    root = Path(tempfile.mkdtemp())
    (root / "fetches").mkdir()
    (root / "fetches" / ("b" * 64 + ".json")).write_text("[1]")
    (root / "fetches" / ("c" * 64 + ".json")).write_text("null")
    a = RawStore(root).audit()
    assert a["ok"] is False and {p["kind"] for p in a["problems"]} == {"record_malformed"} and a["errors"] == 2


def test_huge_integer_is_a_structured_refusal_not_a_traceback():
    text = '{"spec_version": 1, "root_seed": ' + "9" * 4301 + ', "nodes": []}'
    v = validate_spec(text)
    assert v.ok is False and any(i.code == "size" for i in v.issues)
    with pytest.raises(C.ConfigError):
        C.loads_strict(text)


def test_quality_refusals():
    idx = pd.bdate_range("2024-01-02", periods=5)
    with pytest.raises(Q.QualityError):
        Q.assess(pd.DataFrame({"close": range(5)}, index=idx).rename(columns={"close": "a"}).assign(b=1).rename(columns={"b": "a"}), "d", as_of="2024-02-01")
    with pytest.raises(Q.QualityError):
        Q.assess(pd.DataFrame(index=idx), "n", as_of="2024-02-01")
    assert Q.assess(pd.DataFrame({"close": [1.0, 2, 3, 4, 5]}, index=idx), "ok", as_of="2024-02-01").as_dict()["rows"] == 5
