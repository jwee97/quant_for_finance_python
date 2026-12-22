"""Freeze an owner-approved pre-registration plan: compute the immutable SHA-256 digests and write the freeze record.

    python scripts/preregistration_freeze.py PLAN.plan.json --approved-by NAME --approved-at ISO --approved-text-sha256 HEX64 --frozen-at ISO --model-artifact-sha256 HEX64 [--universe-file FILE] [--out PATH]

THIS TOOL HAS NOT BEEN RUN for semis_prospective_holdout_v1 and must not be run until the owner has approved the plan (docs/preregistration/APPROVAL_REQUIRED.md). ``--frozen-at`` is explicit on purpose:
a hash proves the files did not change since it was computed, not when; the owner records the freeze time and the commit hash outside the working tree. The tool refuses a plan that is not
'awaiting_owner_approval', an approval that names a different text digest, a freeze earlier than the approval, and uncommitted changes to the declared code paths. After it writes the record, change the plan's
``status`` to ``frozen`` (a volatile key that the content digest excludes), commit both files, and run scripts/preregistration_verify.py.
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
    ap.add_argument("--text", default=None)
    ap.add_argument("--approved-by", required=True)
    ap.add_argument("--approved-at", required=True)
    ap.add_argument("--approved-text-sha256", required=True)
    ap.add_argument("--frozen-at", required=True)
    ap.add_argument("--model-artifact-sha256", default=None)
    ap.add_argument("--universe-file", default=None, help="text file, one ticker per line: the universe at freeze")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    plan = Path(a.plan)
    out = Path(a.out) if a.out else plan.with_name(plan.name.replace(".plan.json", ".freeze.json"))
    if out.exists():
        print(f"refusing to overwrite the existing freeze record {out}", file=sys.stderr)
        return 1
    universe = [t.strip().upper() for t in Path(a.universe_file).read_text().splitlines() if t.strip()] if a.universe_file else None
    try:
        rec = pr.freeze_plan(plan, a.frozen_at, {"approved_by": a.approved_by, "approved_at": a.approved_at, "approved_plan_text_sha256": a.approved_text_sha256}, a.text,
                             universe_at_freeze=universe, model_artifact_sha256=a.model_artifact_sha256)
    except pr.PreregError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out}; holdout starts {rec['holdout_start']}; record_sha256 {rec['record_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
