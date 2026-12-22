"""Order-independence smoke: run a representative set of test files in two (or more) shuffled orders and in the file order, and require IDENTICAL outcomes per test.

    python scripts/test_order_smoke.py                       # the 46 files of tests/fixtures/order_smoke_files.txt, seeds 11 and 22
    python scripts/test_order_smoke.py --seeds 5 6 7 --files tests/test_a.py tests/test_b.py

Shuffling is ``tests/order_plugin.py`` (modules, then classes, then functions, with ``random.Random(seed)``; the cases of one parametrised function keep their order). Each run is a separate pytest process with
OMP/OpenBLAS/MKL threads fixed to 1 and ``-p no:cacheprovider``; the outcome map ``{nodeid: outcome}`` of each run is written to ``reports/order_smoke/`` and compared. Exit status 0 only if every run finished and
the maps are identical (a test that is slow, flaky for another reason, or order dependent shows up as a difference and is listed). This is a smoke, not a proof: it exercises two permutations.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run(files: list[str], seed: int | None, out: Path, timeout: int) -> dict:
    env = {**os.environ, "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    cmd = [sys.executable, "-m", "pytest", *files, "-q", "-o", "addopts=", "-p", "no:cacheprovider", "-p", "tests.order_plugin", "--order-report", str(out), "--tb=line", "-rf"]
    if seed is not None:
        cmd += ["--order-seed", str(seed)]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    tail = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    outcomes = json.loads(out.read_text()) if out.exists() else {}
    return {"seed": seed, "seconds": round(time.time() - t0, 1), "exit": proc.returncode, "summary": tail, "outcomes": outcomes}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="*", help="test files (default: tests/fixtures/order_smoke_files.txt)")
    ap.add_argument("--seeds", nargs="*", type=int, default=[11, 22])
    ap.add_argument("--no-baseline-order", action="store_true", help="skip the run in file order")
    ap.add_argument("--timeout", type=int, default=3000)
    args = ap.parse_args()
    files = args.files or [ln.strip() for ln in (ROOT / "tests/fixtures/order_smoke_files.txt").read_text().splitlines() if ln.strip()]
    out_dir = ROOT / "reports" / "order_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in ([] if args.no_baseline_order else [None]) + list(args.seeds):
        r = run(files, seed, out_dir / f"outcomes_{'file_order' if seed is None else seed}.json", args.timeout)
        runs.append(r)
        print(f"order {'file order' if seed is None else 'seed ' + str(seed)}: {r['summary']}  ({r['seconds']} s, {len(r['outcomes'])} tests)", flush=True)
    ref = runs[0]["outcomes"]
    differ = sorted({k for r in runs[1:] for k in set(ref) | set(r["outcomes"]) if ref.get(k) != r["outcomes"].get(k)})
    print(f"files: {len(files)}; tests compared: {len(ref)}; tests whose outcome differs between orders: {len(differ)}")
    for k in differ[:40]:
        print("  DIFFERS", k, [r["outcomes"].get(k) for r in runs])
    (out_dir / "summary.json").write_text(json.dumps({"files": len(files), "runs": [{k: v for k, v in r.items() if k != "outcomes"} for r in runs], "differing": differ}, indent=1))
    return 0 if not differ and all(r["exit"] in (0, 1) for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
