"""The Training monitor reads run folders that a training process is writing. A file that is renamed or removed between the directory scan and its ``stat`` used to raise ``FileNotFoundError`` out of ``list_runs`` /
``detail`` (an ``HTTP 500 /api/training/runs`` seen in a baseline chunk, 1 call in about 5 000 under a writer that renames checkpoints). The readers now treat a vanished file as absent."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

import pytest

from src.ml.deep import runs


def _make(tmp_path: Path) -> tuple[Path, Path]:
    fit = runs.base(tmp_path) / "run_abc" / "fit0"
    fit.mkdir(parents=True)
    (fit / "metrics.jsonl").write_text(json.dumps({"type": "start", "epochs": 3}) + "\n", encoding="utf-8")
    (fit / "last.pt").write_bytes(b"x" * 64)
    return tmp_path, fit


def test_a_file_that_vanishes_between_the_scan_and_the_stat_is_not_a_500(tmp_path, monkeypatch):
    """Deterministic: ``Path.stat`` of ``*.next.pt`` fails exactly as it does when the training process renames the file after ``rglob`` listed it."""
    root, fit = _make(tmp_path)
    (fit / "last.next.pt").write_bytes(b"y" * 10)
    real = Path.stat

    def stat(self, *a, **k):
        if self.name == "last.next.pt":
            raise FileNotFoundError(2, "No such file or directory", str(self))
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "stat", stat)
    listing = runs.list_runs(root)
    assert [r["id"] for r in listing] == ["run_abc"] and listing[0]["disk_bytes"] >= 64          # the vanished file is simply not counted
    assert runs._mtime(fit / "last.next.pt") == 0.0


def test_a_checkpoint_listing_skips_a_file_removed_since_the_scan(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from src.ml.deep.checkpoint import CheckpointManager

    _, fit = _make(tmp_path)
    torch.save({"model": {}, "epoch": 0}, fit / "a.pt")
    real = Path.stat

    def stat(self, *a, **k):
        if self.name == "a.pt":
            raise FileNotFoundError(2, "gone", str(self))
        return real(self, *a, **k)

    monkeypatch.setattr(Path, "stat", stat)
    assert all(e["file"] != "a.pt" for e in CheckpointManager(fit).listing())


def test_listing_runs_while_a_writer_renames_files_never_raises(tmp_path):
    """Stress (bounded to 3 s): a writer thread replaces ``last.pt`` through ``last.next.pt`` and creates and removes a temp file while the monitor lists the run."""
    root, fit = _make(tmp_path)
    stop = threading.Event()

    def churn():
        i = 0
        while not stop.is_set():
            tmp = fit / f"w{i % 5}.next.pt"
            tmp.write_bytes(b"x" * 100)
            os.replace(tmp, fit / "last.pt")
            junk = fit / "junk.tmp"
            junk.write_text("y")
            junk.unlink()
            i += 1

    writer = threading.Thread(target=churn, daemon=True)
    writer.start()
    errors, calls, end = [], 0, time.monotonic() + 3.0
    try:
        while time.monotonic() < end:
            try:
                runs.list_runs(root)
                runs.detail(root, "run_abc")
            except Exception as error:                                                                      # noqa: BLE001 - the assertion below reports it
                errors.append(repr(error))
            calls += 1
    finally:
        stop.set()
        writer.join(5)
    assert calls > 50 and not errors, (calls, errors[:3])


def test_two_threads_replacing_one_file_never_leave_a_torn_or_foreign_document(tmp_path):
    """``atomic_write_text`` used one temp name per PROCESS, so two threads of the app writing the same ``request.json`` / ``controls.json`` shared a temp file and could publish a mixture of both. The name is now per thread too."""
    from src.ml.deep.commit import atomic_write_text

    target = tmp_path / "request.json"
    docs = {i: json.dumps({"writer": i, "pad": str(i) * 20000}) for i in range(4)}
    stop = threading.Event()
    bad: list[str] = []

    def write(i):
        while not stop.is_set():
            atomic_write_text(target, docs[i], durable=False)

    def read():
        while not stop.is_set():
            try:
                text = target.read_text(encoding="utf-8")
            except FileNotFoundError:
                continue
            if text not in docs.values():
                bad.append(text[:60])

    threads = [threading.Thread(target=write, args=(i,), daemon=True) for i in docs] + [threading.Thread(target=read, daemon=True)]
    for t in threads:
        t.start()
    time.sleep(2.0)
    stop.set()
    for t in threads:
        t.join(5)
    assert not bad, bad[:3]
    assert not list(tmp_path.glob("*.tmp*"))
