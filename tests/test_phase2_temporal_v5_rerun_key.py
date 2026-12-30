"""Temporal round 6: the SAME unedited test bodies of the round-4 and round-5 verifier files, collected under THIS module so that the autouse key fixture is the one below (a varied 32-byte key) instead of the
trivial 'ab'*32 the originals set, which the stricter trivial-key refusal in src/experiment/verdict._seal_key legitimately supersedes. The originals are listed in tests/retired_temporal5.txt where they fail only
for that reason. Tests that name a trivial key explicitly (the key-length matrix) are replaced by tests/test_phase2_temporal_v5_fixes.py."""
from __future__ import annotations

import pytest

from src.ml.deep import integrity
from tests.test_verify_phase2_temporal4_replacements import *  # noqa: F401,F403
from tests.test_verify_phase2_temporal4_verdict import *  # noqa: F401,F403
from tests.test_verify_phase2_temporal5_verdict import *  # noqa: F401,F403

VARIED = "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41"


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", VARIED)
    integrity._cache.clear()
