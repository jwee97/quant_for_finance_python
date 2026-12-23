"""Strict-xfail pins for defects found by the independent verification of Phase II wave 1 (P24.01.*, P24.02.01, P24.06.01, P25.01.01, P25.02.01).

Each test states the CORRECT behaviour and currently fails for the stated reason; strict xfail means the suite goes red the day a fix lands, so the pin must then be removed and the row re-verified.
Confirm the reason with ``pytest tests/test_verify_phase2_pins.py --runxfail``.
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.dataplatform import quality as Q
from src.dataplatform import registry as R
from src.dataplatform.rawstore import RawStore, RawStoreError
from src.experiment import REGISTRY, validate_spec

pin = pytest.mark.xfail(strict=True, raises=(AssertionError, ValueError, KeyError, AttributeError, IndexError, RecursionError))
KW = dict(provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z")


def _spec(node_id="a"):
    c = REGISTRY.get("data.ml_experiment_report")
    return {"spec_version": 1, "nodes": [{"id": node_id, "kind": c.kind, "component": c.id, "gate": c.gate(), "config": {"run_id": "r1"}}]}


@pin
def test_PIN1_node_id_with_a_trailing_newline_is_refused():
    """src/experiment/validate.py NAME = ^[a-z][a-z0-9_]{0,39}$ : '$' matches before a final newline, so id 'a\\n' is accepted and stored: two spellings of one node, a control character in an identifier."""
    assert not validate_spec(_spec("a\n")).ok


@pin
def test_PIN1b_edge_reference_with_a_trailing_newline_is_refused_or_canonicalised_to_the_same_hash():
    """Same cause (REF regex): an edge written 'snap.snapshot\\n' is accepted and hashes differently from 'snap.snapshot'."""
    from tests.test_verify_phase2_experiment_dag import platform_chain
    a, b = platform_chain(), platform_chain()
    b["edges"][0]["from"] = b["edges"][0]["from"] + "\n"
    va, vb = validate_spec(a), validate_spec(b)
    assert (not vb.ok) or vb.spec_hash == va.spec_hash


@pin
def test_PIN2_validate_spec_never_raises_for_a_huge_integer_in_json_text():
    """validate_spec's contract: 'Never raises for bad input'. json.loads raises a plain ValueError (4300-digit limit) which loads_strict does not catch; the CLI prints a traceback."""
    text = '{"spec_version": 1, "root_seed": ' + "9" * 4301 + ', "nodes": []}'
    v = validate_spec(text)
    assert v.ok is False


@pin
def test_PIN3_a_ticker_with_a_trailing_newline_is_refused_in_a_config():
    """research.context.TICKER ends in '$' (matches before a final newline); the experiment config accepts 'SPY\\n' and records it in the canonical config."""
    out, errs = REGISTRY.get("data.snapshot").check_config({"dataset": "ds1", "assets": ["SPY\n"], "start": "2020-01-01", "end": "2021-01-01", "as_of": "2021-01-01"})
    assert errs, out


@pin
def test_PIN4_a_licence_whose_terms_were_not_read_grants_nothing_including_attribution():
    """Licence.permits('attribution') ignores 'verified': an unread-terms record with attribution_required='no' says no attribution is needed. Every other right is refused when verified is False."""
    lic = R.Licence(note="terms NOT read", attribution_required="no")
    assert not lic.permits("attribution")


@pin
def test_PIN5_a_content_address_with_a_trailing_newline_is_refused():
    """rawstore.SHA = ^[0-9a-f]{64}$ accepts '<sha>\\n' (the '$' newline quirk): exists()/get()/record() treat it as a valid address."""
    s = RawStore(tempfile.mkdtemp())
    try:
        s.exists("a" * 64 + "\n")
    except RawStoreError:
        return
    raise AssertionError("a content address with a trailing newline was accepted")


@pin
def test_PIN6_a_credential_named_key_nested_in_params_never_reaches_the_stored_record():
    """_redact_request masks credential-named keys only at the top level; a nested dict is str()-ed and stored, secret value included, unless the value is also a configured secret."""
    s = RawStore(tempfile.mkdtemp())
    rec = s.put(b"b", params={"auth": {"api_key": "LEAK-NESTED-123456"}, "headers": [{"token": "LEAK-LIST-654321"}]}, **KW)
    text = json.dumps(rec.as_dict())
    assert "LEAK-NESTED" not in text and "LEAK-LIST" not in text


@pin
@pytest.mark.parametrize("content", ["[1, 2, 3]", '"text"', "null", "5"])
def test_PIN7_audit_reports_a_fetch_record_that_is_not_a_json_object_instead_of_raising(content):
    """RawStore.audit() is the tamper detector: a record file replaced by valid JSON that is not an object raises AttributeError (the API route answers 500, the CLI a traceback) instead of an audit problem."""
    root = Path(tempfile.mkdtemp())
    (root / "fetches").mkdir()
    (root / "fetches" / (("b" * 64) + ".json")).write_text(content)
    a = RawStore(root).audit()
    assert a["ok"] is False


@pin
def test_PIN7b_audit_reports_a_self_consistent_record_with_missing_or_malformed_fields_instead_of_raising():
    """A record whose own hash was recomputed but that lacks 'sha256' (KeyError) or carries a non-hex sha256 (RawStoreError) escapes audit() as an exception."""
    from src.dataplatform.rawstore import _canon, sha256_hex
    root = Path(tempfile.mkdtemp())
    (root / "fetches").mkdir()
    rec = {"a": 1, "fetch_id": "b" * 64}
    rec["record_sha256"] = sha256_hex(_canon({k: v for k, v in rec.items() if k != "record_sha256"}).encode())
    (root / "fetches" / (("b" * 64) + ".json")).write_text(json.dumps(rec))
    assert RawStore(root).audit()["ok"] is False


@pin
def test_PIN8_assess_refuses_duplicate_column_names_with_a_quality_error():
    """Q.assess on a frame with two 'close' columns raises pandas' ValueError ('Grouper ... not 1-dimensional') instead of QualityError."""
    idx = pd.bdate_range("2024-01-02", periods=10)
    d = pd.DataFrame({"close": range(1, 11)}, index=idx)
    try:
        Q.assess(pd.concat([d, d], axis=1), "dup", as_of="2024-02-01")
    except Q.QualityError:
        return
    raise AssertionError("no QualityError")


@pin
def test_PIN9_assess_refuses_a_frame_without_columns_with_a_quality_error():
    """Q.assess on a frame that has a time index and no columns raises IndexError (cols[:1] is empty); IndexError is not translated to HTTP 400 by the server."""
    try:
        Q.assess(pd.DataFrame(index=pd.bdate_range("2024-01-02", periods=5)), "nocols", as_of="2024-02-01")
    except Q.QualityError:
        return
    raise AssertionError("no QualityError")
