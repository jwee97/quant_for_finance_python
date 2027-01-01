"""S14.0.27 round 9 fixer: the alpha ledger through the REAL production call shape (no wrapper, no patched commit). ``lifecycle.commit_signal`` defaults the fit cutoff to the decision date, so a signal whose model was
created BEFORE the decision is, by the round-18 order rule, a replay unless the caller states the true timeline. The call shape now lets a caller say so: ``fit_cutoff`` and ``model_created`` explicitly, or
``rule_based=True`` for a fixed rule never fitted after it was written (``factorlab.commit_to_ledger`` propagates the same arguments). The order rule itself is NOT relaxed: each shape that violates it is a replay."""
import pandas as pd
import pytest

from src.alphalab import lifecycle as lc
from src.alphalab.world import simulate_alpha_world
from src.ml import registry as rg


@pytest.fixture(scope="module")
def sig():
    return simulate_alpha_world(n_assets=40, n_days=140, betas=(0.25,), phi=(0.3,), seed=3)["signals"]["signal_0"]


@pytest.fixture
def reg(tmp_path):
    return rg.Registry(tmp_path / "ml")


def _evening(ts):
    return (pd.Timestamp(ts) + pd.Timedelta(hours=20)).timestamp()


def test_default_fit_cutoff_with_an_earlier_model_creation_is_a_replay_the_rule_is_intact(reg, sig):
    d = sig.index[20]
    r = lc.commit_signal(reg, "m", "1", d, sig.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=_evening(d))
    assert r["classification"] == "replay" and "fit cutoff is after the model's creation" in r["why"]


def test_an_explicit_true_timeline_is_prospective(reg, sig):
    d = sig.index[21]
    r = lc.commit_signal(reg, "m", "1", d, sig.loc[d], 1, fit_cutoff=d - pd.Timedelta(days=7), model_created=d - pd.Timedelta(days=5), now=_evening(d))
    assert r["classification"] == "prospective"


def test_a_fixed_rule_written_before_the_decision_is_prospective_when_committed_on_time(reg, sig):
    d = sig.index[22]
    r = lc.commit_signal(reg, "m", "1", d, sig.loc[d], 1, model_created=d - pd.Timedelta(days=5), rule_based=True, now=_evening(d))
    assert r["classification"] == "prospective"


def test_a_fixed_rule_committed_after_its_outcome_was_observable_is_still_a_replay(reg, sig):
    d = sig.index[23]
    r = lc.commit_signal(reg, "m", "1", d, sig.loc[d], 1, model_created=d - pd.Timedelta(days=5), rule_based=True, now=_evening(sig.index[40]))
    assert r["classification"] == "replay"


def test_rule_based_without_a_model_creation_is_a_replay_and_never_a_free_pass(reg, sig):
    d = sig.index[24]
    assert lc.commit_signal(reg, "m", "1", d, sig.loc[d], 1, rule_based=True, now=_evening(d))["classification"] == "replay"


def test_a_stated_fit_cutoff_after_the_creation_stays_a_replay_even_with_rule_based(reg, sig):
    d = sig.index[25]
    r = lc.commit_signal(reg, "m", "1", d, sig.loc[d], 1, fit_cutoff=d, model_created=d - pd.Timedelta(days=5), rule_based=True, now=_evening(d))
    assert r["classification"] == "replay"                                                       # an explicit fit cutoff always wins over the rule_based default


def test_factorlab_commit_to_ledger_propagates_the_timeline(tmp_path):
    from src.fundamentals.lab import factorlab as F
    from src.fundamentals.lab.book import simulate_world
    registry = rg.Registry(tmp_path / "ml")
    P = F.factor_panel(F.factor_events(simulate_world(80, 12, 11, lag_jitter=75), ["gross_profitability"]), "gross_profitability", pd.date_range("2012-06-30", "2021-06-30", freq="ME"))
    sealed = simulate_world(80, 12, 11, lag_jitter=75).seal("platform")
    Q = F.factor_panel(F.factor_events(sealed, ["gross_profitability"]), "gross_profitability", P.index)
    d = P.index[40]
    now = (d + pd.Timedelta(hours=20)).timestamp()
    old = F.commit_to_ledger(registry, "fund_gp", "1", d, Q.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=now)
    assert old["classification"] == "replay"
    d2 = P.index[41]
    ok = F.commit_to_ledger(registry, "fund_gp", "1", d2, Q.loc[d2], 1, model_created=d2 - pd.Timedelta(days=5), rule_based=True, now=(d2 + pd.Timedelta(hours=20)).timestamp())
    assert ok["classification"] == "prospective"
