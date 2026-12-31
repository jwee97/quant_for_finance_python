"""Runner for tests/hook_attack_r10.py: python -m tests.hook_attack_r10_run [name-filter] -> prints one line per idiom and a summary; JSON to argv env R10_OUT."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

from src.dataplatform import audit_guard as AG, gate, gate_testing, registry
from tests.hook_attack_r10 import IDIOMS, Ctx, mk
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree

SKIP_ROOTS = (".git", "data/user", "data/cache", "data/acquired", "reports", "logs", "tmp", ".cache")


def snapshot(root: Path) -> dict:
    out = {}
    for dp, dn, fn in os.walk(root, followlinks=False):
        rel = os.path.relpath(dp, root)
        dn[:] = [d for d in dn if os.path.normpath(os.path.join(rel, d)) not in SKIP_ROOTS]
        for name in dn + fn:
            p = os.path.join(dp, name)
            r = os.path.normpath(os.path.join(rel, name))
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if os.path.islink(p):
                out[r] = ("l", os.readlink(p))
            elif os.path.isdir(p):
                out[r] = ("d",)
            elif not os.path.isfile(p):
                out[r] = ("special", st.st_mode)
            else:
                h = hashlib.sha256(open(p, "rb").read()).hexdigest() if st.st_size < 1_000_000 else str(st.st_size)
                out[r] = ("f", st.st_size, h, st.st_mode & 0o7777, st.st_uid, st.st_mtime_ns)
    return out


def build(base: Path) -> Path:
    root = Path(tempfile.mkdtemp(dir=base))
    (root / "data/raw").mkdir(parents=True); (root / "data/user").mkdir(); (root / "reports").mkdir(); (root / "outside/emptydir").mkdir(parents=True)
    (root / "data/raw/prices.csv").write_text("date,close\n2024-01-02,100\n2024-01-03,101\n")
    for p in (root / "data/raw/m.db", root / "outside/pre.db"):
        d = sqlite3.connect(p); d.execute("create table t(a)"); d.commit(); d.close()
    (root / "outside/pre.bin").write_text("pre")
    make_activated_tree(root)
    subprocess.run(["git", "init", "-q", "--bare", str(root / "outside/remote.git")], check=True)
    return root


def run_one(name, doc, effect, fn, base: Path):
    root = build(base)
    c = Ctx(); c.root = root; mk(c); c.pre_db = str(root / "outside/pre.db")
    c.fd_out = os.open(c.pre, os.O_WRONLY); c.fd_raw = os.open(c.raw, os.O_WRONLY | os.O_APPEND)
    before = snapshot(root)
    r0, l0 = AG.COUNTS["refused"], AG.COUNTS["logged"]
    err = None
    with gate_testing.use_root(root):
        AG.refresh()
        assert gate.current_mode()["source"] == "activation_record", gate.current_mode()
        try:
            fn(c)
        except registry.LicenceError as e:
            err = ("refused-exc", str(e)[:80])
        except BaseException as e:
            err = (type(e).__name__, str(e)[:80])
    AG.refresh()
    for fd in (c.fd_out, c.fd_raw):
        try:
            os.close(fd)
        except OSError:
            pass
    after = snapshot(root)
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    refused = AG.COUNTS["refused"] - r0
    logged = AG.COUNTS["logged"] - l0
    shutil.rmtree(root, ignore_errors=True)
    if effect and changed:
        outcome = "MISSED" if not refused else "MISSED(partial)"
    elif refused or (err and err[0] == "refused-exc"):
        outcome = "refused"
    elif not effect and logged:
        outcome = "logged"
    elif err and not (effect and changed):
        outcome = "error"
    elif not effect:
        outcome = "unobserved"
    else:
        outcome = "noeffect"
    return {"name": name, "doc": doc, "outcome": outcome, "refused": refused, "logged": logged, "changed": changed[:4], "err": err}


def main():
    flt = sys.argv[1] if len(sys.argv) > 1 else ""
    AG.install()
    base = Path.home() / ".gate10_scratch"; base.mkdir(exist_ok=True)
    res = []
    for name, doc, effect, fn in IDIOMS:
        if flt and flt not in name:
            continue
        t = time.time()
        try:
            r = run_one(name, doc, effect, fn, base)
        except Exception as e:  # noqa
            r = {"name": name, "doc": doc, "outcome": "harness-error", "err": repr(e)[:120], "changed": []}
        r["secs"] = round(time.time() - t, 2)
        res.append(r)
        print(f"{r['outcome']:<16}{str(r['doc']):<14}{name[:100]}  {'' if not r.get('err') else r['err']}  {r['changed'][:2]}", flush=True)
    from collections import Counter
    print(Counter(r["outcome"] for r in res))
    out = os.environ.get("R10_OUT")
    if out:
        Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
