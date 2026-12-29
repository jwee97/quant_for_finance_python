"""One-off, operator-run migration: seal legacy ``benchmark_status.json`` records of neural experiments (S14.0.27 A-001, round 6).

Ordinary reads (``Registry.benchmark_status_of``) NEVER trust an unsealed or missing status record of a neural experiment: it reads ``unvalidated``. A record written before seals existed can be migrated once, with
this tool, on the machine that holds the integrity key. The tool

* touches only experiments whose model kind is a neural architecture (or an ensemble) and whose record is unsealed or missing;
* seals an existing unsealed record WITH ITS CURRENT CONTENT only after verifying that the benchmark evidence it relies on exists: a ``gate_mode`` of ``enforce`` AND a recorded benchmark ladder (the ladder file of
  the app root contains a ladder at the experiment's horizon). It never upgrades: a record that says (or implies) unvalidated stays unvalidated and is sealed as such;
* for a missing record or one without that evidence, with ``--seal-unvalidated``, writes a sealed record with ``validation_status: unvalidated`` (a fail-closed record that survives the key rotation); without the
  flag such experiments are only reported;
* is a DRY RUN unless ``--apply`` is given, and prints one line per experiment (nothing is deleted; a ``.pre_seal`` copy of every rewritten record is kept).

It does not touch protected holdout data, and it is a trust step: whoever can run it can seal. Run it only after reviewing the dry run.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def plan(registry, app_root: Path) -> list[dict]:
    from src.ml import registry as reg
    from src.mllab import gate as bench_gate

    out = []
    for row in registry.list_experiments(limit=100000):
        full = registry.get_experiment(row["id"])
        kind = full.get("model_kind")
        neural = kind == "model_ensemble" or bool(bench_gate.neural_in(bench_gate.model_kinds({"kind": kind})))
        if not neural:
            continue
        path = Path(str(full.get("artifact_dir") or "")) / "benchmark_status.json"
        rec = None
        if path.is_file():
            try:
                rec = json.loads(path.read_text())
            except (ValueError, OSError):
                rec = None
            if isinstance(rec, dict) and reg.seal_ok(full["id"], rec) is True:
                continue                                                                     # already sealed and valid
            if isinstance(rec, dict) and "seal" in rec and rec.get("seal"):
                out.append({"id": full["id"], "path": path, "action": "report", "why": "a seal is present but does not verify (edited record): not migrated"})
                continue
        ladder = bench_gate.find(app_root, int(full.get("horizon") or 0)) if full.get("horizon") else None
        enforced = isinstance(rec, dict) and rec.get("gate_mode") == "enforce" and not rec.get("validation_status") and not rec.get("inherited_status")
        if isinstance(rec, dict) and enforced and ladder is not None:
            out.append({"id": full["id"], "path": path, "action": "seal_as_is", "rec": rec, "why": f"enforce gate recorded and a ladder exists at horizon {full.get('horizon')}"})
        else:
            why = "no record" if rec is None else ("record is not an enforce-gate record without inherited weakness" if not enforced else f"no benchmark ladder at horizon {full.get('horizon')} in {app_root}")
            out.append({"id": full["id"], "path": path, "action": "seal_unvalidated", "rec": rec or {}, "why": why})
    return out


def apply(items: list[dict], registry, seal_unvalidated: bool) -> int:
    from src.ml import registry as reg
    from src.mllab import gate as bench_gate

    n = 0
    for it in items:
        if it["action"] == "report" or (it["action"] == "seal_unvalidated" and not seal_unvalidated):
            continue
        path: Path = it["path"]
        rec = dict(it.get("rec") or {})
        if path.is_file():
            shutil.copy2(path, path.with_name(path.name + ".pre_seal"))
        if it["action"] == "seal_unvalidated":
            row = registry.get_experiment(it["id"])
            kinds = sorted(bench_gate.model_kinds({"kind": row.get("model_kind")}))
            rec = {**rec, "model_kinds": rec.get("model_kinds") or kinds, "neural_kinds": rec.get("neural_kinds") or bench_gate.neural_in(kinds), "validation_status": "unvalidated"}
        rec.pop("seal", None)
        rec["seal"] = reg.status_seal(it["id"], rec)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec, indent=1))
        n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registry", required=True, help="the ML registry root (holds registry.db and experiments/)")
    ap.add_argument("--app-root", default=None, help="the app root whose mllab/ladders.jsonl holds the benchmark ladders (default: QUANT_APP_ROOT or the repository root)")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--seal-unvalidated", action="store_true", help="also write sealed UNVALIDATED records for missing records / records without ladder evidence")
    args = ap.parse_args(argv)
    from src.ml.registry import Registry
    from src.mllab import gate as bench_gate

    registry = Registry(args.registry)
    app_root = Path(args.app_root) if args.app_root else bench_gate.app_root()
    items = plan(registry, app_root)
    for it in items:
        print(f"{it['action']:16s} {it['id']}  {it['why']}")
    if not args.apply:
        print(f"dry run: {len(items)} experiment(s) need attention; nothing written")
        return 0
    n = apply(items, registry, args.seal_unvalidated)
    print(f"sealed {n} record(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
