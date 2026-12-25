"""INDEPENDENT verification (round 4) of the acquisition helper (src/data/acquisition.py) and of the downloaders that bypass it. Not written by the implementer. Synthetic only (no network: fetchers are patched).
Strict xfail pins fail under --runxfail for the stated reason; controls pass today."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from src.data.acquisition import acquisition_dir, committed_dir, working_dir

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------------------------------- controls
def test_control_acquired_directory_is_ignored_and_raw_is_tracked():
    assert subprocess.run(["git", "check-ignore", "-q", "data/acquired/x/y.csv"], cwd=ROOT).returncode == 0
    assert subprocess.run(["git", "ls-files", "data/raw"], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def test_control_helper_matrix(tmp_path):
    c = committed_dir(tmp_path, "g")
    c.mkdir(parents=True)
    for n in ("A", "B"):
        (c / n).write_text("1")
    assert working_dir(tmp_path, "g", ["A", "B"]) == c
    assert working_dir(tmp_path, "g", ["A", "B"], refresh=True) == acquisition_dir(tmp_path, "g")
    assert working_dir(tmp_path, "g", ["A", "B", "C"]) == acquisition_dir(tmp_path, "g")          # partial committed set: acquired, never the tracked dir
    a = acquisition_dir(tmp_path, "g")
    a.mkdir(parents=True)
    (a / "A").write_text("2")
    assert working_dir(tmp_path, "g", ["A", "B"]) == c                                              # partial acquired set does not shadow a complete committed one
    (a / "B").write_text("2")
    assert working_dir(tmp_path, "g", ["A", "B"]) == a                                              # a complete acquired set takes precedence over the committed record (reproducibility note)
    assert working_dir(tmp_path, "g", []) == a


def test_control_the_ensure_helpers_never_return_the_tracked_dir_on_a_forced_refresh(tmp_path):
    for g in ("macro", "crypto", "altdata"):
        assert working_dir(tmp_path, g, ["x"], refresh=True).relative_to(tmp_path).parts[:2] == ("data", "acquired")


# ---------------------------------------------------------------------------------------------------------------------------- pins
@pytest.mark.xfail(strict=True, reason="V4-Q1: path traversal in the group: acquisition_dir(root, '..', 'raw', 'macro') is data/acquired/../raw/macro = the TRACKED data/raw/macro; a forced refresh then writes into tracked data. No group is validated")
def test_a_group_with_dotdot_cannot_reach_the_tracked_directory(tmp_path):
    try:
        d = working_dir(tmp_path, ("..", "raw", "macro"), ["x"], refresh=True)
    except (ValueError, OSError):
        return
    assert not str(d.resolve()).startswith(str((tmp_path / "data" / "raw").resolve()))


@pytest.mark.xfail(strict=True, reason="V4-Q2: an ABSOLUTE group replaces the whole prefix (Path('/a') / '/etc' == '/etc'), so the 'acquisition directory' can be any directory on the machine")
def test_an_absolute_group_cannot_leave_the_acquired_tree(tmp_path):
    try:
        d = acquisition_dir(tmp_path, str(tmp_path / "elsewhere"))
    except (ValueError, OSError):
        return
    assert (tmp_path / "data" / "acquired").resolve() in d.resolve().parents or d.resolve() == (tmp_path / "data" / "acquired").resolve()


@pytest.mark.xfail(strict=True, reason="V4-Q3: data/acquired may be a symlink to data/raw (or a group inside it): the helper never resolves the path, so 'acquired' writes land in the tracked directory")
def test_a_symlinked_acquired_directory_into_raw_is_refused(tmp_path):
    (tmp_path / "data" / "raw" / "macro").mkdir(parents=True)
    (tmp_path / "data" / "acquired").symlink_to(tmp_path / "data" / "raw")
    try:
        d = working_dir(tmp_path, "macro", ["x"], refresh=True)
    except (ValueError, OSError):
        return
    assert not d.resolve().is_relative_to((tmp_path / "data" / "raw").resolve())


def _fake_config(root):
    class C:
        pass
    c = C()
    c.root = Path(root)
    c.path = lambda k: Path(root) / "data" / k
    return c


@pytest.mark.xfail(strict=True, reason="V4-Q4: the macro downloader writes a CSV with DataFrame.to_csv(path) directly (not temp file + rename): a write that fails half-way leaves a truncated file that exists(), so working_dir/ensure treat the set as complete and a reader consumes a partial series")
def test_a_failed_download_write_leaves_no_partial_file(tmp_path, monkeypatch):
    from src.data import macro as M
    spec = M.MacroSeriesSpec(id="ZZ1", source="fred", frequency="monthly", release_lag_days=1, feature="t")
    d = M.MacroDownloader(tmp_path / "raw", tmp_path / "meta", max_retries=1, backoff_seconds=0)
    monkeypatch.setattr(d, "_fetch_fred", lambda s: pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-02-01"]), "value": [1.0, 2.0]}))
    orig = pd.DataFrame.to_csv

    def broken(self, path=None, *a, **k):
        Path(path).write_text("date,val")                 # partial content
        raise OSError("disk full")
    monkeypatch.setattr(pd.DataFrame, "to_csv", broken)
    with pytest.raises(OSError):
        d.download_one(spec, force=True)
    monkeypatch.setattr(pd.DataFrame, "to_csv", orig)
    assert not (tmp_path / "raw" / "ZZ1.csv").exists()


def _bypassers():
    out = []
    for base in ("src", "experiments", "scripts"):
        for p in (ROOT / base).rglob("*.py"):
            t = p.read_text(errors="ignore")
            if p.name in ("acquisition.py", "macro.py", "download.py", "altdata.py", "crypto.py", "documents.py"):
                continue
            tracked_raw = re.search(r'"data"\s*/\s*"raw"|path\("raw"\)|cfg\.path\(.raw.\)', t)
            writes = re.search(r"download_all\(|Downloader\(|ensure_fomc_corpus\(", t)
            if tracked_raw and writes:
                out.append(p.relative_to(ROOT).as_posix())
    return sorted(out)


@pytest.mark.xfail(strict=True, reason="V4-Q5: three callers still point a downloader at the TRACKED data/raw: src/framework/data.py (missing framework FRED series -> data/raw/framework), experiments/stage15_macro.py (--download / --force overwrite data/raw/macro) and experiments/stage28_text.py (ensure_fomc_corpus into data/raw/text/fomc). They are not mapped by gate_scripts, are not found by the writer scan (the write is inside a helper class) and the round-3 documentation says only that readers bypassing the helper do not see acquired data")
def test_no_caller_points_a_downloader_at_the_tracked_raw_directory():
    assert _bypassers() == []


def test_control_the_bypassers_are_exactly_the_three_named(  ):
    assert _bypassers() == ["experiments/stage15_macro.py", "experiments/stage28_text.py", "src/framework/data.py"]


def test_control_a_forced_macro_refresh_rewrites_the_tracked_metadata_manifest_documented_limitation(tmp_path, monkeypatch):
    """Documented in KNOWN_LIMITATIONS (manifests still tracked): after a refresh into data/acquired the TRACKED data/metadata/macro_manifest.json describes the acquired files, not the committed ones."""
    from src.data import macro as M
    root = tmp_path
    (root / "data" / "metadata").mkdir(parents=True)
    spec = M.MacroSeriesSpec(id="ZZ2", source="fred", frequency="monthly", release_lag_days=1, feature="t")
    monkeypatch.setattr(M, "load_specs", lambda cfg: [spec])
    monkeypatch.setattr(M.MacroDownloader, "_fetch_fred", lambda self, s: pd.DataFrame({"date": pd.to_datetime(["2020-01-01", "2020-02-01"]), "value": [1.0, 2.0]}))
    M.ensure_macro_raw(_fake_config(root), force=True)
    assert (root / "data" / "acquired" / "macro" / "ZZ2.csv").exists() and not (root / "data" / "raw").exists()
    assert (root / "data" / "metadata" / "macro_manifest.json").exists()
