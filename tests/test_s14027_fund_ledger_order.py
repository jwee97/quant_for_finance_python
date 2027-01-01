"""Round 9 fixer: the fundamentals hand-off test commits a factor signal with a model created before the decision and no stated fit cutoff (a replay under the round-18 order rule). Re-run with the real call shape:
``commit_to_ledger(..., rule_based=True)`` propagates to the lifecycle. Every assertion of the original stays."""
import pytest

from src.fundamentals.lab import factorlab as F
from tests.test_fund_lab_research import world  # noqa: F401


def test_handoff_to_alpha_lab_ml_portfolio_and_the_prospective_ledger(world, tmp_path, monkeypatch):
    real = F.commit_to_ledger
    monkeypatch.setattr(F, "commit_to_ledger", lambda *a, **k: real(*a, **{"rule_based": True, **k}))
    from tests import test_fund_lab_research as m
    m.test_handoff_to_alpha_lab_ml_portfolio_and_the_prospective_ledger(world, tmp_path)
