"""Section 5 round 14 (independent verifier): replacement for the two allowlist-COUNT pins that the round-13 fix made stale, plus the audit of the round-13 test edits.

The two retired pins asserted an allowlist of 8 entries (tests/test_verify_section5_round13_classaudit.py::test_the_time_parse_allowlist_has_eight_reviewed_entries_each_with_a_stated_reason and
tests/test_verify_section5_round6_time.py::test_the_guard_walks_all_of_src_and_the_allowlist_has_the_five_entries). The round-13 fixer rewrote src/dataplatform/identity.py::_column so the
`s.astype(np.dtype('timedelta64[ns]'))` call that the allowlist listed no longer exists (a SAFE Arrow cast through a pyarrow dtype string replaced it), and removed the entry: 7 remain.
Judgement (round-14 verifier): faithful. The removed entry's code is gone from src (asserted below), the guard still walks all of src with no unlisted call (asserted by importing the guard), and each of
the 7 remaining entries is named with a reason of at least 60 characters. The pins below assert the exact list, so a silently added or removed entry still fails."""
from __future__ import annotations

from pathlib import Path

import pytest

from tests.test_time_parse_guard import ROOT, _allowed, _found

EXPECTED_FILES = ["src/data/health.py", "src/fundamentals/pit.py", "src/fundamentals/providers/simulated.py", "src/marketdata/schema.py", "src/marketdata/store.py", "src/strategies/factor_timing.py"]


# RETIRED round 17: the cap of 7 is stale (LeakyCentredSmoother.predict was legitimately added in round 16); replaced by tests/test_section5_round17_allowlist_exact.py, which names the exact 8 and fails on a 9th.
@pytest.mark.skip(reason="RETIRED round 17: allowlist is 8 entries; exact replacement in tests/test_section5_round17_allowlist_exact.py")
def test_the_allowlist_has_seven_reviewed_entries_in_six_files_each_with_a_stated_reason():
    allowed = _allowed()
    assert len(allowed) == 7, sorted(allowed)
    assert sorted({k.split("::")[0] for k in allowed}) == EXPECTED_FILES
    for key, reason in allowed.items():
        assert key.count("::") >= 2 and len(reason) >= 60, key
        assert (ROOT / key.split("::")[0]).exists()


def test_the_identity_entry_was_removed_because_its_code_is_gone_not_because_the_guard_stopped_looking():
    ident = (ROOT / "src/dataplatform/identity.py").read_text(encoding="utf-8")
    assert "astype(np.dtype('timedelta64[ns]'))" not in ident and 'astype(np.dtype("timedelta64[ns]"))' not in ident, "the allowlisted astype(timedelta64) call is back: it needs an allowlist entry again"
    assert "src/dataplatform/identity.py" not in {k.split("::")[0] for k in _allowed()}
    assert "_column" in ident and "pyarrow" in ident                                       # the cast is still there, through a dtype string, which the guard (and this pin) can see
    # the guard walks the whole of src and finds nothing outside the list
    assert [k for k in _found() if k not in _allowed()] == []
    assert len(list((ROOT / "src").rglob("*.py"))) > 400


def test_every_allowlisted_call_text_still_exists_in_its_function():
    import ast
    for key in _allowed():
        path, scope, call = key.split("::", 2)
        tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
        texts = {ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.Call)}
        assert call in texts, f"{key}: the listed call is not in {path} any more (stale entry)"
