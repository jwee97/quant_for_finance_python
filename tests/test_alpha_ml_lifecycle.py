"""S13.0.24-25: prospective alpha validation on the immutable ledger (replays never count; incomplete windows do not settle) and the promotion / retirement rule set (missing evidence fails, retirement overrides, deterministic record)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.alphalab import lifecycle as lc
from src.alphalab.world import simulate_alpha_world
from src.ml import prospective as pr, registry as rg


@pytest.fixture
def reg(tmp_path):
    return rg.Registry(tmp_path / "ml")


@pytest.fixture(scope="module")
def world():
    return simulate_alpha_world(n_assets=40, n_days=140, betas=(0.25,), phi=(0.3,), seed=3)


def _evening(ts):
    return (pd.Timestamp(ts) + pd.Timedelta(hours=20)).timestamp()


def test_strategy_version_naming_and_validation():
    assert lc.strategy_version("mom", "2") == "alpha:mom@2"
    with pytest.raises(ValueError):
        lc.strategy_version(" ", "1")


# RETIRED (S14.0.27 round 9): commits a model created before the decision with no stated fit cutoff (defaults to the decision date): a fit after the model creation, a replay under the round-18 order rule; the same body runs with the real call shape (rule_based=True) in tests/test_s14027_alpha_ledger_order.py
@pytest.mark.skip(reason="RETIRED: see tests/test_s14027_alpha_ledger_order.py")
def test_commit_before_the_outcome_is_prospective_and_after_is_a_replay(reg, world):
    sig = world["signals"]["signal_0"]
    d = sig.index[20]
    ok = lc.commit_signal(reg, "m", "1", d, sig.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=_evening(d))
    assert ok["classification"] == "prospective"
    d2 = sig.index[21]
    late = lc.commit_signal(reg, "m", "1", d2, sig.loc[d2], 1, model_created=d2 - pd.Timedelta(days=5), now=_evening(sig.index[30]))
    assert late["classification"] == "replay" and "not before" in late["why"]
    nomodel = lc.commit_signal(reg, "m", "1", sig.index[22], sig.loc[sig.index[22]], 1, now=_evening(sig.index[22]))
    assert nomodel["classification"] == "replay"                                                    # no record that the model existed before the commitment
    again = lc.commit_signal(reg, "m", "1", d, sig.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=_evening(d))
    assert again["status"] == "unchanged"
    with pytest.raises(pr.CommitmentConflict):
        lc.commit_signal(reg, "m", "1", d, sig.loc[d] * 2 + 1, 1, model_created=d - pd.Timedelta(days=5), now=_evening(d))
    with pytest.raises(ValueError):
        lc.commit_signal(reg, "m", "1", d, sig.loc[d].iloc[:3], 1)


def test_settlement_needs_a_complete_window_and_matches_the_price_ratio(reg, world):
    sig, px = world["signals"]["signal_0"], world["prices"]
    d = sig.index[50]
    c = lc.commit_signal(reg, "m", "1", d, sig.loc[d], 5, model_created=d - pd.Timedelta(days=5), now=_evening(d))
    with pytest.raises(ValueError, match="not complete"):
        lc.settle_from_prices(reg, c["commitment_id"], d, 5, px.iloc[:54])                         # only 3 days after the decision
    s = lc.settle_from_prices(reg, c["commitment_id"], d, 5, px)
    assert s["status"] == "settled" and s["version"] == 1
    with reg._conn() as conn:
        out = __import__("json").loads(conn.execute("SELECT outcomes FROM settlements WHERE commitment_id=?", (c["commitment_id"],)).fetchone()["outcomes"])
    a = px.columns[0]
    assert out[a] == pytest.approx(px.iloc[55][a] / px.iloc[50][a] - 1)
    with pytest.raises(ValueError):
        lc.settle_from_prices(reg, c["commitment_id"], pd.Timestamp("1999-01-01"), 5, px)


# RETIRED (S14.0.27 round 9): commits a model created before the decision with no stated fit cutoff (defaults to the decision date): a fit after the model creation, a replay under the round-18 order rule; the same body runs with the real call shape (rule_based=True) in tests/test_s14027_alpha_ledger_order.py
@pytest.mark.skip(reason="RETIRED: see tests/test_s14027_alpha_ledger_order.py")
def test_prospective_evidence_counts_only_prospective_and_finds_planted_skill(reg, world):
    sig, px = world["signals"]["signal_0"], world["prices"]
    for i in range(10, 110):                                                                        # 100 decisions committed the evening of each decision day
        d = sig.index[i]
        c = lc.commit_signal(reg, "m", "1", d, sig.loc[d], 1, model_created=d - pd.Timedelta(days=5), now=_evening(d))
        lc.settle_from_prices(reg, c["commitment_id"], d, 1, px)
    for i in range(110, 120):                                                                        # ten replays: committed long after the fact (a backtest in disguise)
        d = sig.index[i]
        c = lc.commit_signal(reg, "m", "1", d, sig.loc[d] * 0 + np.arange(40), 1, model_created=d - pd.Timedelta(days=5), now=_evening(sig.index[130]))
        lc.settle_from_prices(reg, c["commitment_id"], d, 1, px)
    out = lc.prospective_evidence(reg, "m", "1", horizon=1)
    assert out["counts"]["prospective"]["settled"] == 100 and out["counts"]["replay"]["settled"] == 10
    ev = out["evidence"]
    assert ev["eligibility"] == "ok" and ev["n_used"] == 100 and ev["analysis"]["mixture"]["final_e"] > 20          # a strong planted signal gives a large e-value on prospective decisions only
    summ = lc.evidence_summary(out)
    assert summ["prospective_decisions"] == 100 and summ["prospective_e"] > 20 and summ["mean_settled_ic"] > 0.1
    empty = lc.prospective_evidence(reg, "never_committed", "1")
    assert lc.evidence_summary(empty)["prospective_e"] is None
    assert empty["evidence"]["eligibility"] == "insufficient"


# ------------------------------------------------------------------------------------------------------------- promotion policy
GOOD = dict(n_dates=900, t_hac=4.2, adjusted_pass=True, ic_stability=0.8, incremental_share=0.8, marginal_t=3.1, breakeven_bps=25.0, turnover_per_year=20.0)


def test_research_to_candidate_requires_every_criterion_and_missing_evidence_fails():
    r = lc.evaluate_stage("research", GOOD, assumed_cost_bps=5.0)
    assert r["decision"] == "promote" and r["to_stage"] == "candidate" and all(c["passed"] for c in r["checks"])
    for key in GOOD:                                                                                # dropping any single piece of evidence blocks the promotion
        ev = {k: v for k, v in GOOD.items() if k != key}
        out = lc.evaluate_stage("research", ev, assumed_cost_bps=5.0)
        assert out["decision"] == "hold", key
        assert any(c["status"] == "missing" for c in out["checks"])
    weak = dict(GOOD, t_hac=2.4)
    assert lc.evaluate_stage("research", weak)["decision"] == "hold"
    assert lc.evaluate_stage("research", dict(GOOD, adjusted_pass=False))["decision"] == "hold"
    assert lc.evaluate_stage("research", dict(GOOD, t_hac=-4.2))["decision"] == "promote"           # a strong NEGATIVE IC is the same evidence (the signal is used inverted)
    assert lc.evaluate_stage("research", dict(GOOD, breakeven_bps=8.0), assumed_cost_bps=5.0)["decision"] == "hold"      # 8 bp < 2 x 5 bp


def test_promotion_is_monotone_in_the_evidence():
    base = lc.evaluate_stage("research", GOOD)
    for k, better in (("t_hac", 6.0), ("n_dates", 2000), ("ic_stability", 0.95), ("breakeven_bps", 100.0), ("turnover_per_year", 5.0), ("marginal_t", 5.0), ("incremental_share", 0.95)):
        assert lc.evaluate_stage("research", dict(GOOD, **{k: better}))["decision"] == base["decision"] == "promote"


def test_candidate_paper_live_need_prospective_evidence_and_replays_do_not_substitute():
    cand = dict(prospective_decisions=35, prospective_e=40.0, decay_alarms=0, breakeven_bps=25.0, marginal_t=3.0)
    assert lc.evaluate_stage("candidate", cand)["to_stage"] == "paper"
    assert lc.evaluate_stage("candidate", dict(cand, prospective_decisions=10))["decision"] == "hold"
    assert lc.evaluate_stage("candidate", {k: v for k, v in cand.items() if k != "prospective_e"})["decision"] == "hold"
    paper = dict(cand, prospective_decisions=70, capacity=5e8, owner_signoff=True)
    assert lc.evaluate_stage("paper", paper, planned_capital=1e8)["to_stage"] == "live"
    assert lc.evaluate_stage("paper", dict(paper, owner_signoff=False), planned_capital=1e8)["decision"] == "hold"
    assert lc.evaluate_stage("paper", dict(paper, capacity=1.5e8), planned_capital=1e8)["decision"] == "hold"     # capacity must be 2 x the planned capital


def test_retirement_triggers_override_promotion_and_need_positive_evidence():
    cand = dict(prospective_decisions=35, prospective_e=40.0, decay_alarms=0, breakeven_bps=25.0, marginal_t=3.0)
    out = lc.evaluate_stage("candidate", dict(cand, decay_alarms=1))
    assert out["decision"] == "retire" and out["to_stage"] == "retired" and "deterioration_alarm" in out["reasons"][0]
    assert lc.evaluate_stage("live", dict(cand, marginal_t=0.4))["decision"] == "retire"            # adds nothing to the others
    assert lc.evaluate_stage("paper", dict(cand, breakeven_bps=4.0), assumed_cost_bps=5.0)["decision"] == "retire"
    assert lc.evaluate_stage("live", {})["decision"] == "hold"                                      # nothing is known: no positive evidence to retire on
    assert lc.evaluate_stage("live", dict(cand, prospective_e_against=50.0))["decision"] == "retire"
    assert lc.evaluate_stage("live", dict(capacity=5e7), planned_capital=1e8)["decision"] == "retire"
    r = lc.evaluate_stage("retired", GOOD)
    assert r["decision"] == "hold" and r["to_stage"] == "retired"
    with pytest.raises(ValueError):
        lc.evaluate_stage("nonsense", {})


def test_decision_record_hash_is_deterministic_and_sensitive():
    a = lc.evaluate_stage("research", GOOD)
    b = lc.evaluate_stage("research", dict(reversed(list(GOOD.items()))))
    assert a["hash"] == b["hash"]
    assert lc.evaluate_stage("research", dict(GOOD, t_hac=4.3))["hash"] != a["hash"]
    assert lc.evaluate_stage("research", GOOD, lc.Policy(min_abs_t=2.5))["hash"] != a["hash"]
    off = lc.Policy(min_marginal_t=None, require_adjusted=False)
    names = {c["criterion"] for c in lc.evaluate_stage("research", GOOD, off)["checks"]}
    assert "marginal_t" not in names and "multiple_testing" not in names
