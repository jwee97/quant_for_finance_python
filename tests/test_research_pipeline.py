"""The research pipeline as a checked chain (src/research/pipeline.py): stage order, look-ahead, prospective-vs-historical status, ledger adapter, incremental evidence equal to batch evidence."""
import numpy as np
import pandas as pd
import pytest

from src.ml import prospective as pr
from src.ml import registry as rg
from src.research import pipeline as P
from src.validation import sequential as sq

D = "2030-01-02 16:00"


def full_run(mode="batch", recorded="2030-01-02 17:00"):
    run = P.PipelineRun("r1", D, mode)
    kw = {"recorded_at": recorded} if mode == "prospective" else {}
    prev = None
    for i, stage in enumerate(P.STAGES):
        as_of = pd.Timestamp(D) - pd.Timedelta(hours=len(P.PRE_DECISION) - i) if stage in P.PRE_DECISION else pd.Timestamp(D) + pd.Timedelta(days=1 + i)
        k = kw if stage in P.PRE_DECISION else {}
        run.add(stage, f"a_{stage}", as_of, parents=(prev,) if prev else (), content={"s": stage}, **k)
        prev = f"a_{stage}"
    return run


# RETIRED round 17: the strict scalar-time gate legitimately changed this test's premise (it feeds zone-less clock times to PipelineRun.add). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_verify_phase2_section5r17_legacy.py; skip is applied by tests/retired_round17.txt.
def test_complete_batch_chain_validates_and_digest_is_content_defined():
    r = full_run()
    assert r.complete and r.skipped == [] and r.problems() == []
    assert full_run().digest() == r.digest()
    r2 = full_run()
    r2.records["a_data"] = P.StageRecord("data", "a_data", r2.records["a_data"].as_of, (), "different")
    assert r2.digest() != r.digest()
    assert r.lineage("a_retraining")[0] == "a_monitoring" and r.lineage("a_retraining")[-1] == "a_data" and len(r.lineage("a_retraining")) == 12


def test_stage_order_and_parent_rules():
    run = P.PipelineRun("r", D)
    run.add("data", "d", "2030-01-01")
    run.add("forecasts", "f", "2030-01-02", parents=("d",))
    with pytest.raises(P.PipelineError, match="not before"):
        run.add("features", "x", "2030-01-02", parents=("f",))              # a feature cannot come after a forecast it feeds
    with pytest.raises(P.PipelineError, match="not recorded"):
        run.add("portfolio", "p", "2030-01-02", parents=("ghost",))
    with pytest.raises(P.PipelineError, match="already recorded"):
        run.add("data", "d", "2030-01-01")                                   # append-only
    with pytest.raises(P.PipelineError, match="unknown stage"):
        run.add("alpha", "z", "2030-01-02")


def test_lookahead_before_the_decision_is_flagged():
    run = P.PipelineRun("r", D)
    run.add("data", "d", "2030-01-01")
    run.add("features", "f", "2030-01-03", parents=("d",))                   # dated after the 2030-01-02 decision
    assert any("look-ahead" in p for p in run.problems())
    with pytest.raises(P.PipelineError):
        run.validate()


# RETIRED round 17: the strict scalar-time gate legitimately changed this test's premise (it feeds zone-less clock times to PipelineRun.add). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_verify_phase2_section5r17_legacy.py; skip is applied by tests/retired_round17.txt.
def test_child_may_not_describe_an_earlier_instant_than_its_parent():
    run = P.PipelineRun("r", D)
    run.add("data", "d", "2030-01-02 10:00")
    run.add("features", "f", "2030-01-02 09:00", parents=("d",))
    assert any("before its parent" in p for p in run.problems())


# RETIRED round 17: the strict scalar-time gate legitimately changed this test's premise (it feeds zone-less clock times to PipelineRun.add). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_verify_phase2_section5r17_legacy.py; skip is applied by tests/retired_round17.txt.
def test_outcomes_must_follow_the_decision_and_retraining_must_follow_monitoring():
    run = P.PipelineRun("r", D)
    run.add("data", "d", "2030-01-01")
    run.add("forecasts", "f", "2030-01-02", parents=("d",))
    run.add("outcomes", "o", D, parents=("f",))                              # realised AT the decision instant
    assert any("not after the decision" in p for p in run.problems())
    run.add("retraining", "t", "2030-02-01", parents=("o",))
    assert any("monitoring" in p for p in run.problems())


def test_orphans_are_flagged():
    run = P.PipelineRun("r", D)
    run.add("forecasts", "f", "2030-01-02")
    assert any("no parent" in p for p in run.problems())


# RETIRED round 17: the strict scalar-time gate legitimately changed this test's premise (it feeds zone-less clock times to PipelineRun.add). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_verify_phase2_section5r17_legacy.py; skip is applied by tests/retired_round17.txt.
def test_prospective_run_must_be_recorded_before_its_first_outcome():
    ok = full_run("prospective", recorded="2030-01-02 17:00")
    assert ok.problems() == []
    late = full_run("prospective", recorded="2030-06-01")                    # written down after the outcomes: historical evidence
    assert any("historical, not prospective" in p for p in late.problems())
    run = P.PipelineRun("r", D, "prospective")
    run.add("data", "d", "2030-01-01")
    assert any("no recorded_at" in p for p in run.problems())
    assert full_run("batch", ).problems() == []                              # a batch run needs no recording times


def test_mode_validated():
    with pytest.raises(P.PipelineError):
        P.PipelineRun("r", D, "live")


# RETIRED round 17: the strict scalar-time gate legitimately changed this test's premise (it feeds zone-less clock times to PipelineRun.add). The unchanged body runs under the explicit legacy policy naive_clock='utc' in tests/test_verify_phase2_section5r17_legacy.py; skip is applied by tests/retired_round17.txt.
def test_ledger_commitment_becomes_a_prospective_run(tmp_path):
    reg = rg.Registry(tmp_path / "ml")
    d = pd.Timestamp("2030-01-02")
    at = d.normalize().timestamp() + 9 * 3600
    c = pr.commit(reg, strategy_version="s-v1", decision_ts=d, universe_version="u1", horizon=5, forecasts={"A": 0.01, "B": -0.02}, weights={"A": 0.6, "B": 0.4}, data_cutoff="2030-01-01", fit_cutoff="2029-12-28",
                  model_created="2029-12-29", actor="t", now=at)
    pr.settle(reg, c["commitment_id"], {"A": 0.02, "B": -0.01}, actor="t", now=at + 9 * 86400)
    row = pr._rows(reg, "s-v1")[0]
    st = pr._settlements(reg, [row["commitment_id"]])[row["commitment_id"]][0]
    run = P.from_ledger(row, st)
    assert run.mode == "prospective" and run.present == ["data", "forecasts", "portfolio", "outcomes"], run.summary()
    assert run.problems() == [], run.problems()
    assert run.lineage(next(k for k in run.records if k.endswith("#v1")))[-1].endswith(":data")
    only = P.from_ledger({**row, "weights": None})
    assert only.present == ["data", "forecasts"] and only.problems() == []


def test_stream_evaluator_equals_batch_and_the_past_is_not_revised_by_the_future():
    rng = np.random.default_rng(3)
    x = np.clip(0.03 + rng.normal(0, 0.05, 80), -0.2, 0.2)
    ev = P.StreamEvaluator(-0.2, 0.2, null_mean=0.0, grid=101)
    path = []
    for v in x:
        path.append(ev.append(v))
    assert path[0]["note"] and path[0]["final_e"] == 1.0
    for n in (10, 40, 80):
        b = sq.sequential_mean_test(x[:n], 0.0, -0.2, 0.2, alpha=0.05, side="greater", grid=101, every=n)["mixture"]
        assert path[n - 1]["final_e"] == pytest.approx(b["final_e"], rel=1e-12)
    # predictability: the e-process value at n computed on the FULL series equals the final value computed on the prefix
    full = sq.sequential_mean_test(x, 0.0, -0.2, 0.2, alpha=0.05, side="greater", grid=101, every=1)
    for n in (10, 40, 80):
        assert np.exp(np.asarray(full["log_e_mixture"])[n - 1]) == pytest.approx(path[n - 1]["final_e"], rel=1e-9)


def test_stream_evaluator_refuses_out_of_bounds_and_non_finite():
    ev = P.StreamEvaluator(-0.1, 0.1)
    for bad in (0.5, float("nan"), float("inf")):
        with pytest.raises(P.PipelineError):
            ev.append(bad)
    with pytest.raises(P.PipelineError):
        P.StreamEvaluator(1, 1)
    assert ev.values == []


def test_stream_evaluator_rejects_a_real_effect_and_not_a_null():
    rng = np.random.default_rng(11)
    eff = P.StreamEvaluator(-0.2, 0.2)
    for v in np.clip(0.05 + rng.normal(0, 0.03, 300), -0.2, 0.2):
        last = eff.append(v)
    assert last["rejected"] is True
    null = P.StreamEvaluator(-0.2, 0.2)
    for v in np.clip(rng.normal(0, 0.03, 300), -0.2, 0.2):
        last = null.append(v)
    assert last["rejected"] is False
