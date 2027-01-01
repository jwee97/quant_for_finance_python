"""RETIRED-premise replacements (S14.0.27 round 9 fixer) for two tests of tests/test_verify_mllab_existing.py. Their helper commits a fit cutoff of 2024-02-10 with a model creation of 2024-02-01: the fit is AFTER the model's creation,
which the round-18 prospective-order rule (commit 8eac5c1) classifies as a replay (it is not the zone-less clock gate). The bodies below are the originals with the model created on 2024-02-15 (after the fit cutoff, before the
decision); every assertion is kept, and a test shows the old shape is a replay."""
import pandas as pd
import pytest
from scipy import stats

from src.ml import prospective as pr, registry as rg
from tests.test_verify_mllab_existing import AFTER, BEFORE, DEC, F, SV, _Reg, reg  # noqa: F401


def _commit(reg, *, now=BEFORE, sv=SV, **over):
    kw = dict(strategy_version=sv, decision_ts=DEC, universe_version="u", horizon=3, forecasts=F, data_cutoff=DEC, fit_cutoff=DEC - pd.Timedelta(days=20), model_created=pd.Timestamp("2024-02-15"),
              label_start=DEC + pd.offsets.BDay(1), actor="v", now=now)
    kw.update(over)
    return pr.commit(reg, **kw)


def test_the_old_helper_shape_is_a_replay_under_the_order_rule():
    assert _commit(_Reg(), model_created=pd.Timestamp("2024-02-01"))["classification"] == "replay"


def test_classification_table_on_a_simulated_clock():
    assert _commit(_Reg(), now=BEFORE)["classification"] == "prospective"
    cases = [("late", dict(now=AFTER)), ("no model time", dict(model_created=None)), ("model after commit", dict(model_created=pd.Timestamp("2024-03-02"))), ("data cutoff after decision", dict(data_cutoff=DEC + pd.Timedelta(days=1))),
             ("no data cutoff", dict(data_cutoff=None)), ("fit after decision", dict(fit_cutoff=DEC + pd.Timedelta(days=1))), ("no fit cutoff", dict(fit_cutoff=None))]
    for name, over in cases:
        r = _commit(_Reg(), **over)
        assert r["classification"] == "replay", name


def test_prospective_commitments_count_once_per_decision_day_and_settlement_is_appended_in_versions(reg):
    ok = _commit(reg, now=BEFORE)
    assert ok["classification"] == "prospective"
    pr.settle(reg, ok["commitment_id"], {"A": 0.1, "B": -0.2, "C": 0.05, "D": 0.0}, actor="v")
    c = pr.counts(reg, SV)
    assert c["prospective"] == {"committed": 1, "settled": 1, "distinct_settled_days": 1}
    ev = pr.evaluate(reg, SV)
    exp = stats.spearmanr([0.3, -0.1, 0.2, 0.0], [0.1, -0.2, 0.05, 0.0]).statistic
    assert ev["ic_first_observed"]["mean"] == pytest.approx(exp, abs=1e-12)
    with pytest.raises(pr.LedgerError):
        pr.settle(reg, ok["commitment_id"], {"A": 0.5, "B": 0.1, "C": -0.3, "D": 0.0}, actor="v")        # a revision needs a reason
    pr.settle(reg, ok["commitment_id"], {"A": 0.5, "B": 0.1, "C": -0.3, "D": 0.0}, reason="data vendor correction", actor="v")
    assert pr.evaluate(reg, SV)["n_revised"] == 1 and pr.evaluate(reg, SV)["ic_first_observed"]["mean"] == pytest.approx(exp, abs=1e-12)


def test_legitimate_prospective_commitments_still_count_when_written_before_the_first_return_day():
    """Replacement for the retired test of the same name in tests/test_verify_mllab_round2.py: identical timing assertions, but the model is created after its fit cutoff (round-18 order rule)."""
    from tests import test_verify_mllab_round2 as m
    def c(**over):
        base = dict(model_created=pd.Timestamp("2024-02-15"))
        base.update(over)
        return m._c(**base)
    assert c(now=m.BEFORE)["classification"] == "prospective"
    assert c(now=m.BEFORE, label_start=m.DEC + pd.offsets.BDay(5))["classification"] == "prospective"
    assert c(now=pd.Timestamp("2024-03-03 12:00").timestamp(), label_start=m.DEC + pd.offsets.BDay(5))["classification"] == "prospective"
    assert c(now=m.MON_AM, label_start=m.DEC + pd.offsets.BDay(5))["classification"] == "replay"
    assert c(now=pd.Timestamp("2024-03-05 12:00").timestamp(), label_start=m.DEC + pd.offsets.BDay(5))["classification"] == "replay"
    assert c(now=m.BEFORE, decision_ts=pd.Timestamp("2099-01-02"), data_cutoff=pd.Timestamp("2099-01-02"), fit_cutoff=pd.Timestamp("2024-01-15"), label_start=None)["classification"] == "prospective"


def test_the_ledger_is_still_immutable_and_idempotent_after_the_fix():
    """Replacement for the retired test of the same name: identical assertions with the model created on the fit cutoff (order rule)."""
    import pytest
    from tests import test_verify_mllab_round2 as m
    reg = m._fresh()
    kw = dict(strategy_version=m.SV, decision_ts=m.DEC, universe_version="u", horizon=3, forecasts=m.F, data_cutoff=m.DEC, fit_cutoff=m.DEC, model_created=m.DEC, actor="v")
    a = m.pr.commit(reg, now=m.BEFORE, **kw)
    assert a["classification"] == "prospective"
    assert m.pr.commit(reg, now=m.LATE, **kw)["status"] == "unchanged"
    with pytest.raises(m.pr.CommitmentConflict):
        m.pr.commit(reg, now=m.BEFORE, **{**kw, "forecasts": {**m.F, "A": 5.0}})
    assert m.pr.counts(reg, m.SV)["prospective"]["committed"] == 1
