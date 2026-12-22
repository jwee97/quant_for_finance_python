"""Verify a pre-registration plan (exit 0 only if every check passes).

    python scripts/preregistration_verify.py docs/preregistration/semis_prospective_holdout_v1.plan.json [--freeze PATH] [--text PATH] [--as-of ISO_TIMESTAMP]

Without a freeze record the plan must be a draft or awaiting owner approval and passes only the structural checks (``frozen: false``). With one, every SHA-256 digest is recomputed, the freeze
time, the holdout start rule, the approval and the consumed-holdout overlap are checked. A plan whose hashes or freeze time do not match, whose holdout starts on or before the freeze, or that
reuses the consumed holdout is refused (exit 1). Reads no market data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.research import prereg as pr  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("plan")
    ap.add_argument("--freeze", default=None, help="freeze record (default: <plan>.freeze.json next to the plan if it exists)")
    ap.add_argument("--text", default=None)
    ap.add_argument("--as-of", default=None, help="the freeze must not be later than this timestamp")
    a = ap.parse_args(argv)
    plan = Path(a.plan)
    freeze = Path(a.freeze) if a.freeze else plan.with_name(plan.name.replace(".plan.json", ".freeze.json"))
    try:
        rep = pr.verify_plan(plan, freeze if freeze.exists() else None, a.text, as_of=a.as_of)
    except pr.PreregError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=1))
        return 1
    print(json.dumps(rep, indent=1))
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
