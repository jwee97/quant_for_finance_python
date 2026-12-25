"""Where NEW acquisitions go (owner directive, Dec 23: future acquisitions to ignored local storage; gate findings V3-G-C1 and V4-Q1..Q4).

``data/raw`` is tracked by git (218 files of unknown or restricted redistribution rights): anything a downloader writes there ends up one ``git add -A`` from the repository, which is a repository-bundling and
redistribution concern. New acquisitions are therefore written under ``data/acquired`` (ignored by ``.gitignore``). The committed files are NEVER moved, rewritten or deleted: a reader still uses a committed set
when it is complete, so no existing workflow changes; only the place a download (or a forced refresh) writes to changes. One helper, used by every downloader, so the rule is kept in one place.

Hardening (round 4): a group is a relative path of plain names (no ``..``, no absolute part, no backslash), the acquired directory and every existing component below it must not be a symbolic link, and the resolved
path must stay inside ``data/acquired`` (never inside the tracked ``data/raw``). Every acquisition write goes through :func:`atomic_write_bytes` / :func:`atomic_to_csv` (temporary file in the same directory, fsync,
``os.replace``), so a failed write never leaves a truncated file that a later ``exists()`` check would count as present."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable

ACQUIRED = "acquired"      # data/acquired/...  (ignored by git)
COMMITTED = "raw"          # data/raw/...       (tracked by git: never written by a downloader from now on)


def _parts(group) -> tuple:
    """The validated path components of a group: a name, a ``"a/b"`` string or a tuple of names."""
    if group in ((), "", None):
        return ()
    raw = (group,) if isinstance(group, str) else tuple(group)
    out = []
    for g in raw:
        if not isinstance(g, str):
            raise ValueError(f"a group is made of names, not {type(g).__name__}")
        for name in (g.split("/") if g else [""]):
            if name in ("", ".", "..") or "\\" in name or "\x00" in name or Path(name).is_absolute() or ":" in name:
                raise ValueError(f"unsafe acquisition group component {name!r}: a group is a relative path of plain names")
            out.append(name)
    return tuple(out)


def _check_inside(root: Path, base: Path, target: Path) -> Path:
    """Refuse a symbolic link anywhere from ``base`` down to ``target`` (existing components) and a resolved path that leaves ``base``."""
    chain = [base, *[base.joinpath(*target.relative_to(base).parts[:i]) for i in range(1, len(target.relative_to(base).parts) + 1)]]
    for q in chain:
        if q.is_symlink():
            raise OSError(f"{q} is a symbolic link: an acquisition directory must be a real directory")
    if not target.resolve().is_relative_to(base.resolve()):
        raise ValueError(f"{target} resolves outside {base}")
    if target.resolve().is_relative_to((root / "data" / COMMITTED).resolve()):
        raise ValueError(f"{target} resolves into the tracked data/raw")
    return target


def acquisition_dir(root: str | Path, *group) -> Path:
    """The ignored directory a downloader writes into (not created here). Validated: see the module docstring."""
    root = Path(root)
    base = root / "data" / ACQUIRED
    parts = _parts(tuple(group))
    return _check_inside(root, base, base.joinpath(*parts))


def committed_dir(root: str | Path, *group) -> Path:
    return Path(root) / "data" / COMMITTED / Path(*_parts(tuple(group))) if group else Path(root) / "data" / COMMITTED


def working_dir(root: str | Path, group, names: Iterable[str], refresh: bool = False) -> Path:
    """The directory to READ and (if anything is missing) to WRITE for a set of files: the acquired directory when it holds the whole set, else the committed one when it holds the whole set (nothing is
    acquired, the committed files stay untouched), else the acquired directory (a download writes there). ``refresh`` (a forced re-download) always returns the acquired directory, never the tracked one."""
    parts = _parts(group)
    names = list(names)
    acquired, committed = acquisition_dir(root, *parts), committed_dir(root, *parts)
    if refresh:
        return acquired
    for d in (acquired, committed):
        if names and all((d / n).exists() for n in names):
            return d
    return acquired


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so that the file either has all of it or does not exist (temporary file in the same directory, fsync, ``os.replace``)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def atomic_to_csv(frame, path: str | Path, **kwargs) -> None:
    """``frame.to_csv(path, **kwargs)`` through a temporary file and ``os.replace``: a write that fails half-way leaves no file at ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".part", dir=path.parent)
    os.close(fd)
    try:
        frame.to_csv(tmp, **kwargs)
        with open(tmp, "rb") as handle:
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
