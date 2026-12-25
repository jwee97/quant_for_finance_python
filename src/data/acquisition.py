"""Where NEW acquisitions go (owner directive, Dec 23: future acquisitions to ignored local storage; gate finding V3-G-C1).

``data/raw`` is tracked by git (218 files of unknown or restricted redistribution rights): anything a downloader writes there ends up one ``git add -A`` from the repository, which is a repository-bundling and
redistribution concern. New acquisitions are therefore written under ``data/acquired`` (ignored by ``.gitignore``). The committed files are NEVER moved, rewritten or deleted: a reader still uses a committed set
when it is complete, so no existing workflow changes; only the place a download (or a forced refresh) writes to changes. One helper, used by every downloader, so the rule is kept in one place."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

ACQUIRED = "acquired"      # data/acquired/...  (ignored by git)
COMMITTED = "raw"          # data/raw/...       (tracked by git: never written by a downloader from now on)


def acquisition_dir(root: str | Path, *group: str) -> Path:
    """The ignored directory a downloader writes into (not created here)."""
    return Path(root) / "data" / ACQUIRED / Path(*group) if group else Path(root) / "data" / ACQUIRED


def committed_dir(root: str | Path, *group: str) -> Path:
    return Path(root) / "data" / COMMITTED / Path(*group) if group else Path(root) / "data" / COMMITTED


def working_dir(root: str | Path, group: str | tuple, names: Iterable[str], refresh: bool = False) -> Path:
    """The directory to READ and (if anything is missing) to WRITE for a set of files: the acquired directory when it holds the whole set, else the committed one when it holds the whole set (nothing is
    acquired, the committed files stay untouched), else the acquired directory (a download writes there). ``refresh`` (a forced re-download) always returns the acquired directory, never the tracked one."""
    parts = (group,) if isinstance(group, str) and group else tuple(group) if not isinstance(group, str) else ()
    names = list(names)
    acquired, committed = acquisition_dir(root, *parts), committed_dir(root, *parts)
    if refresh:
        return acquired
    for d in (acquired, committed):
        if names and all((d / n).exists() for n in names):
            return d
    return acquired
