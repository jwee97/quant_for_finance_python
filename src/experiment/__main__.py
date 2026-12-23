"""Command line: ``python -m src.experiment validate SPEC.json`` (``-`` reads standard input) and ``python -m src.experiment components``.

``validate`` prints the verdict as canonical JSON (sorted keys, ASCII; no length guard on quoted text) (the same object ``POST /api/experiment/validate`` returns in ``data``) and exits 0 when the spec is valid, 1 when it is not, 2 when the file cannot be read.
Nothing is run, stored or sent.
"""

from __future__ import annotations

import argparse
import json
import sys

from .registry import REGISTRY
from .validate import validate_spec


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.experiment", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="validate an experiment DAG spec (read-only)")
    v.add_argument("file", help="path to a JSON spec, or - for standard input")
    sub.add_parser("components", help="list the node-type table")
    args = ap.parse_args(argv)
    if args.cmd == "components":
        print(json.dumps([c.as_dict() for c in REGISTRY], indent=2, sort_keys=True))
        return 0
    try:
        text = sys.stdin.read() if args.file == "-" else open(args.file, encoding="utf-8").read()
    except (OSError, UnicodeDecodeError) as exc:
        print(f"cannot read the spec: {exc}", file=sys.stderr)
        return 2
    verdict = validate_spec(text).as_dict()
    # the verdict is a STATEMENT about the spec, not hashed data: print it with the canonical spelling (sorted keys, no spaces, ASCII) but without the 4000-character string guard of ``canonical_json``, which would
    # refuse to print a verdict that quotes an over-long key / kind / component (the library and the API answer such a spec normally; W1C-S1). Same bytes as canonical_json for every verdict it could print.
    print(json.dumps(verdict, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=True))
    return 0 if verdict["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
