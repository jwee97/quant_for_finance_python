"""INDEPENDENT re-verification (round 9) of S14.0.27 vs amended A-001: replacement for the premise of tests/test_verify_s14027_amended_downstream.py::test_a_mixed_formal_and_exploratory_lineage_takes_the_weakest_tier.
That test builds its FORMAL node with ``judge(..., "formal", policy_id=...)``; since ``judge`` was tightened (it cannot look a benchmark record up, so a formal output of a policy-gated node is refused with the instruction to use
``judge_benchmarked``) the premise is stale, not the behaviour under test. The same assertion is made here with a formal node produced by ``judge_benchmarked`` over a real passing record (synthetic evidence), in both
join orders, plus mutation controls (a formal-only join stays formal; the formal node with a FAILED record is refused). The old test is left untouched."""
from __future__ import annotations

import pytest

from src.benchmarks import policy as bp
from src.experiment.verdict import judge, judge_benchmarked
from tests.test_verify_phase2_temporal_v2r2_tiers import ENF, PERM, _comp, evidence  # noqa: F401

PID = "ml.forward_return.neural"


def _world(tmp_path):
    c = _comp(PID)
    passed = bp.record(tmp_path, evidence(PID))
    failed = bp.record(tmp_path, evidence(PID, good=False, spec={"model": "y", "seed": 2}))
    _, raw = judge("s", "data.snapshot", [], "h0", None, env=PERM)
    return c, passed["identity"]["hash"], failed["identity"]["hash"], raw


def test_the_old_shape_is_refused_by_judge_and_that_is_the_stale_premise(tmp_path):
    c, hp, hf, raw = _world(tmp_path)
    v, ff = judge("ff", c.id, [raw], "h2", "formal", policy_id=PID, env=PERM)
    assert v.refused and ff is None and "judge_benchmarked" in " ".join(v.reasons)


def test_a_formal_node_over_a_passing_record_joined_with_an_exploratory_node_takes_the_weakest_tier_in_both_orders(tmp_path):
    c, hp, hf, raw = _world(tmp_path)
    kw = dict(benchmark_root=tmp_path, env=PERM)
    v, ff = judge_benchmarked("ff", c.id, [raw], "h2", "formal", benchmark_identity=hp, **kw)
    assert v.final_verdict == "run_formal" and ff.label.tier == "formal"
    v, fe = judge_benchmarked("fe", c.id, [raw], "h1", "exploratory", **kw)
    assert fe.label.tier == "exploratory"
    for order, key in (([ff, fe], "j1"), ([fe, ff], "j2")):
        v, joined = judge(key, "features.build", order, "h" + key, None, env=PERM)
        assert v.final_verdict != "refused" and joined.label.tier == "exploratory" and joined.label.claim_bearing is True


def test_control_a_join_of_formal_nodes_only_stays_formal_and_a_failed_record_cannot_make_the_formal_node(tmp_path):
    c, hp, hf, raw = _world(tmp_path)
    kw = dict(benchmark_root=tmp_path, env=PERM)
    _, a = judge_benchmarked("a", c.id, [raw], "ha", "formal", benchmark_identity=hp, **kw)
    _, b = judge_benchmarked("b", c.id, [raw], "hb", "formal", benchmark_identity=hp, **kw)
    v, joined = judge("j", "features.build", [a, b], "hj", None, env=PERM)
    assert joined.label.tier == "formal"
    v, bad = judge_benchmarked("bad", c.id, [raw], "hx", "formal", benchmark_identity=hf, **kw)
    assert v.refused and bad is None
