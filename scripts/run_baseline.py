#!/usr/bin/env python
"""Resumable full-suite baseline: the test files are split into chunks, each chunk runs under pytest-xdist, and its summary is written to reports/baseline/chunks/NNN.txt plus a line in
reports/baseline/status.csv. Chunks already recorded are skipped, so an interrupted run (a container restart) loses at most one chunk.

    python scripts/run_baseline.py [--chunk-size 12] [--workers 4] [--only-failed]
    python scripts/run_baseline.py --report        # print totals from status.csv
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "baseline"
CHUNKS = OUT / "chunks"
STATUS = OUT / "status.csv"


def read_status() -> dict:
    if not STATUS.exists():
        return {}
    with STATUS.open() as f:
        return {r["chunk"]: r for r in csv.DictReader(f)}


def append(row: dict) -> None:
    new = not STATUS.exists()
    with STATUS.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["chunk", "files", "exit", "passed", "failed", "errors", "skipped", "seconds", "first_file", "last_file"])
        if new:
            w.writeheader()
        w.writerow(row)


def summarise(text: str) -> dict:
    import re

    out = {"passed": 0, "failed": 0, "errors": 0, "skipped": 0}
    line = [ln for ln in text.splitlines() if re.search(r"\d+ (passed|failed|error)", ln)]
    if line:
        for n, k in re.findall(r"(\d+) (passed|failed|errors?|skipped)", line[-1]):
            out["errors" if k.startswith("error") else k] = int(n)
    return out


def report() -> None:
    rows = list(read_status().values())
    tot = {k: sum(int(r[k]) for r in rows) for k in ("passed", "failed", "errors", "skipped")}
    print(f"{len(rows)} chunks recorded: {tot}; chunks with a non-zero exit: {[r['chunk'] for r in rows if r['exit'] != '0']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    if a.report:
        report()
        return 0
    CHUNKS.mkdir(parents=True, exist_ok=True)
    files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").rglob("test_*.py"))
    groups = [files[i:i + a.chunk_size] for i in range(0, len(files), a.chunk_size)]
    done = read_status()
    for n, g in enumerate(groups):
        name = f"{n:03d}"
        if name in done:
            continue
        t0 = time.time()
        cmd = [sys.executable, "-m", "pytest", *g, "-q", "-p", "no:cacheprovider", "-n", str(a.workers), "--dist", "loadfile", "-o", "addopts=", "-x", "--maxfail=50"]
        cmd = [c for c in cmd if c != "-x"]
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        text = p.stdout + p.stderr
        (CHUNKS / f"{name}.txt").write_text(text[-20000:])
        s = summarise(text)
        append({"chunk": name, "files": len(g), "exit": p.returncode, **s, "seconds": round(time.time() - t0), "first_file": g[0], "last_file": g[-1]})
        print(f"chunk {name}: exit {p.returncode} {s} in {round(time.time() - t0)} s", flush=True)
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
