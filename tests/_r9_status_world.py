"""Helpers for the round-9 status-laundering battery (verifier, synthetic only, isolated roots)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from src.benchmarks import validation_status as vs
from src.ml import gates
from src.ml.registry import Registry

ENV = "QUANT_BENCHMARK_GATE"


class World:
    """A registry with U (lstm opted down: unvalidated), R (lstm under enforce: benchmark_recorded), N (ridge: not_applicable) and helpers for key-less edits (file / database write, NO integrity key)."""

    def __init__(self, tmp_path, monkeypatch):
        self.mp = monkeypatch
        self.root = tmp_path / "reg"
        self.reg = Registry(self.root)
        self.log("U", "lstm", "flag")
        self.log("R", "lstm", "enforce")
        self.log("N", "ridge", "enforce")

    def log(self, eid, kind, mode="enforce", parent_id=None, params=None, model=None, retrained=False):
        self.mp.setenv(ENV, mode)
        cfg = {"name": eid, "dataset": {"universe": "u", "target": "fwd_ret_5", "horizon": 5}, "model": model or {"kind": kind, "params": params or {}}, "signal": {"method": "rank"}}
        self.reg.log_experiment(eid, cfg, "h" + eid, "k", 0, parent_id=parent_id, retrained=retrained)

    def st(self, eid):
        return vs.status_of_id(self.reg, eid)

    def row_st(self, eid):
        return self.reg.benchmark_status_of(self.reg.get_experiment(eid))

    def d(self, eid) -> Path:
        return Path(self.reg.get_experiment(eid)["artifact_dir"])

    def rec(self, eid) -> Path:
        return self.d(eid) / "benchmark_status.json"

    def sql(self, q, *a):
        with self.reg._conn() as c:                                                      # noqa: SLF001 - a person with the database file and NO key
            return c.execute(q, a).fetchall()

    def strip(self, eid, **over):
        p = self.rec(eid)
        rec = json.loads(p.read_text())
        rec.pop("seal", None)
        rec.update({"neural_kinds": [], "validation_status": None, "inherited_status": None, "derived_from": [], **over})
        p.write_text(json.dumps(rec))

    def formal(self, eid) -> bool:
        """Read as clean formal evidence by every consumer."""
        s = self.st(eid)
        try:
            g = vs.gate(self.reg, [eid], False, "r9")
        except ValueError:
            return False
        try:
            blocked = gates.benchmark_promotion_block(self.reg, eid)
        except Exception:                                                                 # noqa: BLE001
            blocked = "x"
        try:
            down = gates.downstream_benchmark_status(self.reg, eid)["validation_status"]
        except ValueError:
            down = "unvalidated"
        return vs.rank(s) < 3 and g["formal_evidence"] and blocked is None and vs.rank(down) < 3


def at_least(status, floor) -> bool:
    return vs.rank(status) >= vs.rank(floor)
