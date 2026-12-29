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


_BEFORE_OPEN_HOOK = None          # test seam only: called between the first validation and the descriptor walk (a swap race is simulated there). Always None in production.


def _anchor(path: Path):
    """(``.../data/acquired``, the components below it) for a path under the ignored acquisition directory, else (None, None)."""
    parts = Path(os.path.abspath(path)).parts
    for i in range(len(parts) - 1):
        if parts[i] == "data" and parts[i + 1] == "acquired":
            return Path(*parts[: i + 2]), parts[i + 2:]
    return None, None


def _guard_target(path: Path) -> None:
    """Validate the TARGET of a write (V5-Q1): no symlink among the directories below ``data/acquired`` and nothing resolving into ``data/raw``. Called by the atomic writers themselves, so a caller that composes the path, or a swap after
    :func:`acquisition_dir`, is caught."""
    base, rest = _anchor(path)
    if base is not None:
        for link in (base.parent, base):                                                          # V6-Q1: 'data' and 'data/acquired' themselves are never links either
            if link.is_symlink():
                raise OSError(f"{link} is a symlink: refused (acquisitions never follow a link)")
        cur = base
        for part in rest[:-1]:
            cur = cur / part
            if cur.is_symlink():
                raise OSError(f"{cur} is a symlink: refused (acquisitions never follow a link)")
        if cur.exists() and not cur.resolve().is_relative_to(base.resolve()):
            raise OSError(f"{path} resolves outside data/acquired: refused")
    parent = Path(os.path.abspath(path)).parent
    if parent.exists():
        rp = parent.resolve().parts
        if any(rp[i] == "data" and rp[i + 1] == "raw" for i in range(len(rp) - 1)):
            raise ValueError(f"{path} resolves into the tracked data/raw: new acquisitions never write there")


def _open_parent(path: Path):
    """A directory descriptor for the target's parent, opened component by component with O_NOFOLLOW below ``data/acquired`` (None when the target is not under it or the platform has no O_NOFOLLOW). The write and the rename then go
    through this descriptor, so a swap of a directory for a symlink after the check cannot redirect them."""
    base, rest = _anchor(path)
    if base is None or not hasattr(os, "O_NOFOLLOW") or os.name == "nt":
        return None
    fd = os.open(base.parent.parent, os.O_RDONLY | os.O_DIRECTORY)                            # the directory above 'data' (may legitimately sit behind a link, e.g. /tmp)
    try:
        for part in (base.parent.name, base.name, *rest[:-1]):                                  # V6-Q1: 'data' and 'acquired' are opened without following a link too
            nxt = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)       # raises OSError (ELOOP / ENOTDIR) for a symlink
            os.close(fd)
            fd = nxt
    except BaseException:
        os.close(fd)
        raise
    return fd


def _prepare(path: str | Path):
    path = Path(os.path.abspath(path))
    _guard_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if _BEFORE_OPEN_HOOK is not None:
        _BEFORE_OPEN_HOOK(path)
    _guard_target(path)
    return path, _open_parent(path)


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write ``data`` to ``path`` so that the file either has all of it or does not exist (temporary file in the same directory, fsync, rename). The target is validated here (V5-Q1) and, below ``data/acquired``, written and renamed
    through a no-follow directory descriptor."""
    path, dfd = _prepare(path)
    tmpname = f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.part"
    try:
        if dfd is not None:
            fd = os.open(tmpname, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=dfd)
        else:
            fd = os.open(path.parent / tmpname, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(data)
                handle.flush()
                os.fsync(handle.fileno())
            if dfd is not None:
                os.replace(tmpname, path.name, src_dir_fd=dfd, dst_dir_fd=dfd)
            else:
                _guard_target(path)
                os.replace(path.parent / tmpname, path)
        except BaseException:
            try:
                os.unlink(tmpname, dir_fd=dfd) if dfd is not None else os.unlink(path.parent / tmpname)
            except OSError:
                pass
            raise
    finally:
        if dfd is not None:
            os.close(dfd)


def atomic_to_csv(frame, path: str | Path, **kwargs) -> None:
    """``frame.to_csv(path, **kwargs)`` through a temporary file and a rename: a write that fails half-way leaves no file at ``path``. Validated like :func:`atomic_write_bytes`."""
    path, dfd = _prepare(path)
    tmpname = f".{path.name}.{os.getpid()}.{os.urandom(4).hex()}.part"
    via = f"/proc/self/fd/{dfd}/{tmpname}" if dfd is not None and os.path.isdir("/proc/self/fd") else str(path.parent / tmpname)
    try:
        try:
            frame.to_csv(via, **kwargs)
            with open(via, "rb") as handle:
                os.fsync(handle.fileno())
            if dfd is not None:
                os.replace(tmpname, path.name, src_dir_fd=dfd, dst_dir_fd=dfd)
            else:
                _guard_target(path)
                os.replace(path.parent / tmpname, path)
        except BaseException:
            try:
                os.unlink(tmpname, dir_fd=dfd) if dfd is not None else os.unlink(path.parent / tmpname)
            except OSError:
                pass
            raise
    finally:
        if dfd is not None:
            os.close(dfd)
