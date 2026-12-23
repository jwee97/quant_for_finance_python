"""``python -m src.dataplatform audit ROOT`` (raw-store integrity audit, exit 1 on a problem), ``registry`` (the registry as JSON, no network) and ``quality FILE.csv`` (dimension report of one CSV with a date index)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m src.dataplatform")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("audit", help="verify every object and fetch record of a raw store")
    a.add_argument("root", nargs="?", default="data/user/rawstore")
    r = sub.add_parser("registry", help="print the provider registry with its capability evidence (no network request)")
    r.add_argument("--as-of", default=None)
    q = sub.add_parser("quality", help="data-quality dimension report of a CSV file (first column = dates)")
    q.add_argument("csv")
    q.add_argument("--asset-class", default="equity")
    args = ap.parse_args(argv)
    if args.cmd == "audit":
        from .rawstore import RawStore

        rep = RawStore(Path(args.root)).audit()
        print(json.dumps(rep, indent=1))
        return 0 if rep["ok"] else 1
    if args.cmd == "registry":
        from . import registry

        print(json.dumps(registry.build(as_of=args.as_of), indent=1, default=str))
        return 0
    import pandas as pd

    from ..utils.timeparse import read_csv_times
    from .quality import assess

    frame = read_csv_times(args.csv, [0], index_col=0)
    print(json.dumps(assess(frame, Path(args.csv).stem, asset_class=args.asset_class).as_dict(), indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
