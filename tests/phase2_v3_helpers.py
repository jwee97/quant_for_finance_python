"""Shared fixtures of the temporal-v3 verification files: REAL stored benchmark records (benchmarks.policy.record on a temp root, no monkeypatching of find_record) and the five-node chain used by the manifest tests.
Synthetic only. Written by the independent verifier."""
from __future__ import annotations

import tempfile

from src.benchmarks import policy as bp
from src.experiment import REGISTRY, validate_spec
from src.experiment import cache as cc
from src.experiment.verdict import EnvironmentRestrictions, judge, judge_benchmarked

PERM = EnvironmentRestrictions.from_environ({})
ENF = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "enforce"})
FLAG = EnvironmentRestrictions.from_environ({"QUANT_BENCHMARK_GATE": "flag"})
POL = "ml.forward_return.neural"


def evidence(pid, *, good=True, spec=None):
    p = bp.get(pid)
    mk = p.primary_metric
    sign = 1 if p.lower_is_better else -1
    base = {}
    for b in p.baselines_required:
        row = {m: 1.0 for m in p.metrics}
        row[mk], row["n_eval"] = 1.0, 40
        base[b] = row
    cand = {m: 1.0 for m in p.metrics}
    cand["name"], cand["n_eval"] = "candidate", 40
    cand[mk] = 1.0 - sign * 0.5 * (1 if good else -1)
    if p.economic:
        for m, d in p.economic["metrics"]:
            for b in p.baselines_required:
                base[b][m] = 1.0
            cand[m] = 0.5 if (d == "lower") == good else 1.5
    paired = {b: {"p_one_sided": 0.01 if good else 0.9} for b in p.baselines_required}
    return bp.build_evidence(pid, spec or {"model": "lstm", "seed": 1}, base, cand, paired, {"n_eval": 40}, {"candidate": {"trials": 3}}, "simulated")


def real_record(root=None, pid=POL, *, good=True, spec=None):
    """Store a real record (the verdict is recomputed from its numbers); returns (root, identity hash)."""
    root = root or tempfile.mkdtemp()
    rec = bp.record(root, evidence(pid, good=good, spec=spec))
    return root, rec["identity"]["hash"], rec


def formal_artifact(payload, node="fc", env=ENF):
    ph = cc._payload_hash(payload)
    _, snap = judge("snap", "data.snapshot", [], ph, None, env=env)
    root, ident, _ = real_record()
    v, a = judge_benchmarked(node, "forecast.ml_neural", [snap], ph, "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=env)
    assert a is not None and a.label.tier == "formal", v.reasons
    return a
