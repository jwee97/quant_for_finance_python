#!/usr/bin/env python
"""Resumable full-suite baseline: the test files are split into chunks, each chunk runs under pytest-xdist, and its summary is written to reports/baseline/chunks/NNN.txt plus a line in
reports/baseline/status.csv. Chunks already recorded are skipped, so an interrupted run (a container restart) loses at most one chunk.

    python scripts/run_baseline.py [--chunk-size 12] [--workers 4] [--only-failed]
    python scripts/run_baseline.py --report        # print totals from status.csv, then the classification of every recorded failure and the clean-suite verdict
    python scripts/run_baseline.py --rerun-failures [--rerun-timeout 900]   # ONE isolated rerun per failing test not yet rerun (never repeated), recorded in reports/baseline/reruns.csv
    python scripts/run_baseline.py --report --json   # the same report as JSON
    python scripts/run_baseline.py --pin-env         # set OMP/OPENBLAS/MKL_NUM_THREADS=1 and PYTHONHASHSEED=0 for the chunks when unset; --chunk-timeout SECONDS records a hung chunk as exit 124

Failure classes (``--report``; nothing is retried to make a failure disappear and no assertion is touched):
  deterministic         failed in the chunk AND failed on its single isolated rerun
  load-sensitive        failed in the chunk, passed on its single isolated rerun (a flake until shown otherwise: it stays listed, it is not 'fixed')
  unavailable dependency the failure text shows a missing module / executable (ModuleNotFoundError, ImportError, No module named, browser executable missing)
  infrastructure        the chunk was killed or timed out (exit 124/137/-9), a worker crashed, memory or disk ran out, or the isolated rerun timed out
  known-environmental   listed in reports/baseline/known_environmental.json with a reason and evidence (never inferred)
  not rerun             failed in the chunk and has no recorded rerun yet: unclassified
Environment: ``scripts/baseline_environment.py`` writes reports/baseline/environment.json at the start of a run; each recorded chunk gets a line in reports/baseline/chunk_commits.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "baseline"
CHUNKS = OUT / "chunks"
STATUS = OUT / "status.csv"
RERUNS = OUT / "reruns.csv"
COMMITS = OUT / "chunk_commits.csv"
KNOWN = OUT / "known_environmental.json"
RERUN_FIELDS = ["test", "chunk", "first_outcome", "first_message", "rerun_outcome", "rerun_exit", "rerun_seconds", "rerun_commit", "rerun_command", "rerun_at_utc"]
PIN_ENV = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
INFRA_EXITS = {124, 137, -9, -11, -15}
INFRA_RX = re.compile(r"worker '?gw\d+'? crashed|node down|MemoryError|Cannot allocate memory|No space left on device|(?-i:\bOOM\b)|Out of memory|\bKilled\b|Errno 28|TIMEOUT: chunk", re.I)
DEP_RX = re.compile(r"ModuleNotFoundError|ImportError|No module named|Executable doesn't exist|playwright install|BrowserType\.launch", re.I)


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


def git_head() -> tuple:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
        return sha, dirty
    except Exception:
        return "", False


def _append_csv(path: Path, fields: list, row: dict) -> None:
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if new:
            w.writeheader()
        w.writerow({k: row.get(k, "") for k in fields})


def _read_csv(path: Path, key: str) -> dict:
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def failed_tests(text: str) -> list:
    """[(outcome 'FAILED'|'ERROR', test id, message)] from the short test summary of a chunk log."""
    out = []
    for m in re.finditer(r"^(FAILED|ERROR) (\S+?)(?: - (.*))?$", text, re.M):
        out.append((m.group(1), m.group(2), (m.group(3) or "")[:160]))
    return out


def failure_section(text: str, test_id: str) -> str:
    """The traceback section of ``test_id`` in a chunk log (the log keeps only its last 20000 characters, so it may be absent: then '')."""
    name = re.escape(test_id.split("::")[-1])
    m = re.search(rf"^_{{3,}} .*{name}.* _{{3,}}$", text, re.M)
    if not m:
        return ""
    nxt = re.search(r"^_{3,} .* _{3,}$|^={3,} ", text[m.end():], re.M)
    return text[m.start(): m.end() + (nxt.start() if nxt else len(text))]


def known_environmental() -> dict:
    if not KNOWN.exists():
        return {}
    try:
        return {e["test"]: e for e in json.loads(KNOWN.read_text()) if e.get("test") and e.get("reason") and e.get("evidence")}
    except (ValueError, TypeError, KeyError):
        return {}


def classify(outcome: str, test: str, message: str, section: str, chunk_exit: int, chunk_text: str, rerun: dict | None, known: dict) -> tuple:
    """(class, reason).  Order: registry, infrastructure, dependency, then the recorded isolated rerun; no rerun -> 'not rerun'."""
    if test in known:
        return "known-environmental", known[test]["reason"]
    blob = f"{message}\n{section}"
    if rerun and rerun.get("rerun_outcome") == "timeout":
        return "infrastructure", "the isolated rerun timed out"
    if chunk_exit in INFRA_EXITS or INFRA_RX.search(blob):
        return "infrastructure", f"chunk exit {chunk_exit}" if chunk_exit in INFRA_EXITS else "killed / crashed / out of memory or disk in the failure text"
    if DEP_RX.search(blob):
        return "unavailable dependency", DEP_RX.search(blob).group(0)
    if rerun:
        if rerun.get("rerun_outcome") == "passed":
            return "load-sensitive", "failed in the chunk, passed on its one isolated rerun"
        if rerun.get("rerun_outcome") == "failed":
            return "deterministic", "failed in the chunk and on its one isolated rerun"
        return "not rerun", f"the isolated rerun did not execute the test (outcome {rerun.get('rerun_outcome')}, exit {rerun.get('rerun_exit')})"
    return "not rerun", "no isolated rerun recorded"


def coverage(rows: list) -> dict:
    """Which current test files fall inside a recorded chunk's [first_file, last_file] range of the sorted file list (approximation: the file list may have changed since)."""
    files = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "tests").rglob("test_*.py"))
    pos = {f: i for i, f in enumerate(files)}
    count = [0] * len(files)
    for r in rows:
        a, b = pos.get(r["first_file"]), pos.get(r["last_file"])
        if a is not None and b is not None and a <= b:
            for i in range(a, b + 1):
                count[i] += 1
    return {"test_files_now": len(files), "files_in_no_recorded_chunk": [files[i] for i, c in enumerate(count) if c == 0], "files_in_more_than_one_chunk": sum(c > 1 for c in count)}


def analyse() -> dict:
    status, reruns, known, commits = read_status(), _read_csv(RERUNS, "test"), known_environmental(), _read_csv(COMMITS, "chunk")
    rows = list(status.values())
    tot = {k: sum(int(r[k]) for r in rows) for k in ("passed", "failed", "errors", "skipped")}
    failures = []
    for r in rows:
        if r["exit"] == "0":
            continue
        f = CHUNKS / f"{r['chunk']}.txt"
        text = f.read_text(errors="replace") if f.exists() else ""
        found = failed_tests(text)
        for outcome, test, msg in found:
            cls, why = classify(outcome, test, msg, failure_section(text, test), int(r["exit"]), text, reruns.get(test), known)
            failures.append({"chunk": r["chunk"], "test": test, "first_outcome": outcome, "class": cls, "reason": why, "message": msg})
        if not found:
            cls = "infrastructure" if int(r["exit"]) in INFRA_EXITS or INFRA_RX.search(text) else "not rerun"
            failures.append({"chunk": r["chunk"], "test": "(no failing test id in the log)", "first_outcome": f"exit {r['exit']}", "class": cls, "reason": "chunk exited non-zero and its log names no failed test" + (" (exit/timeout signal)" if cls == "infrastructure" else ""), "message": ""})
    classes: dict = {}
    for x in failures:
        classes[x["class"]] = classes.get(x["class"], 0) + 1
    cov = coverage(rows)
    legacy = sorted(set(status) - set(commits))
    nonclean = [r["chunk"] for r in rows if r["exit"] != "0"]
    clean = not nonclean and not cov["files_in_no_recorded_chunk"] and not legacy and bool(rows)
    return {"chunks": len(rows), "totals": tot, "chunks_nonzero_exit": nonclean, "failures": failures, "classes": classes, "coverage": cov, "chunks_without_recorded_commit": legacy,
            "commits_recorded": sorted({c["commit"] for c in commits.values() if c.get("commit")}),
            "clean_suite_claim_permitted": clean,
            "why_not_clean": ([] if clean else (["chunks with a non-zero exit: " + ", ".join(nonclean)] if nonclean else []) + (["%d test files fall in no recorded chunk range" % len(cov["files_in_no_recorded_chunk"])] if cov["files_in_no_recorded_chunk"] else [])
                              + (["%d recorded chunks have no recorded commit (run before chunk_commits.csv existed): their code state is unknown" % len(legacy)] if legacy else []) + ([] if rows else ["no chunk recorded"]))}


def report(as_json: bool = False) -> None:
    rows = list(read_status().values())
    tot = {k: sum(int(r[k]) for r in rows) for k in ("passed", "failed", "errors", "skipped")}
    print(f"{len(rows)} chunks recorded: {tot}; chunks with a non-zero exit: {[r['chunk'] for r in rows if r['exit'] != '0']}")
    a = analyse()
    if as_json:
        print(json.dumps(a, indent=1, sort_keys=True))
        return
    print(f"failure classes ({len(a['failures'])} recorded failures): " + (", ".join(f"{k} {v}" for k, v in sorted(a["classes"].items())) or "none"))
    for x in a["failures"]:
        print(f"  [{x['class']}] chunk {x['chunk']} {x['test']}: {x['reason']}")
    print(f"coverage: {a['coverage']['test_files_now']} test files now; {len(a['coverage']['files_in_no_recorded_chunk'])} in no recorded chunk range; {a['coverage']['files_in_more_than_one_chunk']} in more than one")
    print("commits recorded for chunks: " + (", ".join(c[:12] for c in a["commits_recorded"]) or "none") + f"; chunks without a recorded commit: {len(a['chunks_without_recorded_commit'])}")
    print("clean-suite claim permitted: " + ("yes" if a["clean_suite_claim_permitted"] else "NO - " + "; ".join(a["why_not_clean"])))


def rerun_failures(timeout: int) -> int:
    """ONE isolated rerun (a single process, no xdist) of each failing test that has no rerun record; recorded, never repeated."""
    reruns = _read_csv(RERUNS, "test")
    a = analyse()
    todo, seen = [], set()
    for x in a["failures"]:                                                 # one rerun per test id, however many chunks it failed in
        if x["test"].startswith("tests/") and x["test"] not in reruns and x["test"] not in seen and x["class"] not in ("infrastructure", "unavailable dependency", "known-environmental"):
            todo.append(x)
            seen.add(x["test"])
    sha, dirty = git_head()
    for x in todo:
        cmd = [sys.executable, "-m", "pytest", x["test"], "-q", "-p", "no:cacheprovider", "-n", "0", "-o", "addopts="]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
            summary = summarise(p.stdout + p.stderr)
            outcome = "passed" if p.returncode == 0 else ("failed" if p.returncode == 1 and not summary["errors"] else "error")      # exit 2-5: the test was not run (collection / usage error)
            code = p.returncode
        except subprocess.TimeoutExpired:
            outcome, code = "timeout", 124
        _append_csv(RERUNS, RERUN_FIELDS, {"test": x["test"], "chunk": x["chunk"], "first_outcome": x["first_outcome"], "first_message": x["message"], "rerun_outcome": outcome, "rerun_exit": code,
                                           "rerun_seconds": round(time.time() - t0), "rerun_commit": sha + ("+dirty" if dirty else ""), "rerun_command": " ".join(cmd[1:]), "rerun_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        print(f"isolated rerun {outcome} ({round(time.time() - t0)} s): {x['test']}", flush=True)
    print(f"{len(todo)} test(s) rerun once; {len(a['failures']) - len(todo)} not rerun (already rerun, infrastructure, dependency, known-environmental or not a test id)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rerun-failures", action="store_true")
    ap.add_argument("--rerun-timeout", type=int, default=900)
    ap.add_argument("--chunk-timeout", type=int, default=0, help="seconds; 0 = none. A chunk over the limit is killed and recorded with exit 124 (no retry)")
    ap.add_argument("--pin-env", action="store_true", help="set OMP/OPENBLAS/MKL_NUM_THREADS=1 and PYTHONHASHSEED=0 for the chunks when not already set")
    a = ap.parse_args()
    if a.report:
        report(as_json=a.json)
        return 0
    if a.rerun_failures:
        return rerun_failures(a.rerun_timeout)
    env = dict(os.environ)
    if a.pin_env:
        for k, v in PIN_ENV.items():
            env.setdefault(k, v)
    sys.path.insert(0, str(ROOT))
    try:
        from scripts import baseline_environment
        baseline_environment.write(OUT / "environment.json", workers=a.workers, chunk_size=a.chunk_size)
    except Exception as e:                                                  # recording the environment must not stop a run, but the gap is printed
        print(f"environment not recorded: {type(e).__name__}: {e}", file=sys.stderr)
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
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env=env, timeout=a.chunk_timeout or None)
            text, code = p.stdout + p.stderr, p.returncode
        except subprocess.TimeoutExpired as e:
            out = lambda b: (b.decode(errors="replace") if isinstance(b, bytes) else (b or ""))
            text, code = out(e.stdout) + out(e.stderr) + f"\nTIMEOUT: chunk exceeded {a.chunk_timeout} s and was killed\n", 124
        (CHUNKS / f"{name}.txt").write_text(text[-20000:])
        s = summarise(text)
        append({"chunk": name, "files": len(g), "exit": code, **s, "seconds": round(time.time() - t0), "first_file": g[0], "last_file": g[-1]})
        sha, dirty = git_head()
        _append_csv(COMMITS, ["chunk", "commit", "dirty", "workers", "pinned_env", "seconds"], {"chunk": name, "commit": sha, "dirty": int(dirty), "workers": a.workers, "pinned_env": int(a.pin_env), "seconds": round(time.time() - t0)})
        print(f"chunk {name}: exit {code} {s} in {round(time.time() - t0)} s", flush=True)
    report()
    return 0


if __name__ == "__main__":
    sys.exit(main())
