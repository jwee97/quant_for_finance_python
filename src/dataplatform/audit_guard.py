"""Runtime enforcement of the licence gate for in-process writers (round 9): a ``sys.addaudithook`` guard.

Why. The static writer scan (``gate.scan``) is a tripwire over idioms: whatever list of idioms it knows, a fresh one gets through (the round-9 verifier detected 76.7 per cent of 321 fresh idioms). The audit hook is
idiom-independent: CPython raises an audit event for every file open, rename, removal, ``shutil`` copy / move / archive, subprocess start, socket connect and library load, whatever API reached it
(``open``, ``os.writev``, ``mailbox``, ``dbm.dumb``, ``scipy.io.mmwrite``, a third-party library written in Python). This module is the PRIMARY control for in-process writers; the static scan stays as the commit-time
gate (scripts, reports and committed data have no request to refuse).

What it does, only while the activation record is in force (valid or invalid: the gate fails closed) and never in shadow:

* refuses a write, delete, rename, copy, move, archive or symlink whose target is outside the explicit allowed write roots (``ALLOWED_WRITE_ROOTS``, the system temporary directories, the user's cache directories,
  ``__pycache__``) or that touches the tracked provider data (``LICENSED_ROOTS``: ``data/raw``, ``data/metadata``, ``data/processed``, ``data/features``), by ANY API;
* refuses a command (``subprocess``, ``os.system``, ``os.exec*``, ``os.posix_spawn``, ``os.spawn*``) that runs an upload, archive, copy or in-place-edit tool (``gate.command_writes``, the same table the static scan uses);
* logs (and does not refuse) a connection to a non-loopback address and a native library load, because a refusal would also block acquisition (data coming IN) and every imported extension module; a deployment can set
  ``deny_egress=True`` to refuse the connection too.

Limits, stated plainly. An audit hook cannot be removed in-process once installed (it is inert unless the gate is enforcing). It cannot see: a child process (a Python child started by the program has no hook), native
code that writes directly (a C extension calling ``write(2)``), the bytes sent on an open socket (only the connect is audited), a write through a file descriptor that was opened before the hook was installed or
through ``dir_fd`` with a relative path, or a program that never calls :func:`install`. It decides by the TARGET PATH, not by the content: it cannot know that bytes written to an allowed root are licensed data, so an
export is stopped by the destination (anything outside the allowed roots) and by the route gate, and an internal copy inside the allowed roots is allowed. ``install`` is called by ``server.start`` and by the ledger entry
points; a script run from the command line is covered only by the static scan.
"""

from __future__ import annotations

import os
import shlex
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from . import gate
from .registry import LicenceError

ALLOWED_WRITE_ROOTS = ("data/user", "data/acquired", "data/cache", "reports", "logs", ".cache", ".pytest_cache", ".hypothesis", ".mypy_cache", ".ruff_cache", "tmp")
LICENSED_ROOTS = ("data/raw", "data/metadata", "data/processed", "data/features")
ALLOWED_SYSTEM_ROOTS = ("/tmp", "/var/tmp", "/dev", "/proc/self", "/dev/shm")
ALLOWED_FILE_PATTERNS = (".coverage",)                                  # a file in the repository root whose name starts so (coverage data)
REFRESH_SECONDS = 1.0                                                   # how long the enforcing / shadow decision is reused (it stats a file and may run git)

LOG: deque = deque(maxlen=2000)                                          # refusals and logged-only events: (time, event, target, decision); never file content, a key or a request body
COUNTS = {"refused": 0, "logged": 0}
_STATE = {"installed": False, "deny_egress": False, "checked": 0.0, "enforcing": False, "root": None}
_LOCAL = threading.local()
_PYC = (".pyc", ".pyo")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_PATH_EVENTS = {"os.remove": (0,), "os.rmdir": (0,), "os.truncate": (0,), "os.mkdir": (0,), "os.rename": (0, 1), "os.symlink": (1,), "os.link": (1,), "shutil.copyfile": (1,), "shutil.copymode": (1,),
                "shutil.copystat": (1,), "shutil.copytree": (1,), "shutil.move": (0, 1), "shutil.rmtree": (0,), "shutil.unpack_archive": (1,)}
_SOURCE_PROTECTED = {"os.rename": (0,), "shutil.move": (0,), "os.remove": (0,), "os.rmdir": (0,), "shutil.rmtree": (0,)}                  # a source that is removed by the operation
_COMMAND_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn")
_SHELLS = ("sh", "bash", "dash", "zsh", "ksh")


def _root() -> Path:
    return Path(os.path.realpath(gate._repo_root()))


def _enforcing() -> bool:
    if gate.computing_activation():                                        # the gate's own git call while it validates the record: keep the last decision, do not re-enter
        return _STATE["enforcing"]
    now = time.monotonic()
    if now - _STATE["checked"] > REFRESH_SECONDS or _STATE["root"] != gate.tree_marker():
        _LOCAL.busy = True
        try:
            _STATE["enforcing"] = gate.current_mode()["source"] in gate.ENFORCING_SOURCES
        except Exception:                                                  # fail closed when a record file exists; without one (a mis-set environment variable) there is nothing to enforce
            _STATE["enforcing"] = os.path.lexists(gate._repo_root() / "config" / "gate_activation.json")
        finally:
            _LOCAL.busy = False
        _STATE["checked"], _STATE["root"] = now, gate.tree_marker()
    return _STATE["enforcing"]


def refresh() -> None:
    """Forget the cached enforcing decision (tests and a stage 5 switch)."""
    _STATE["checked"] = 0.0


def _under(path: str, roots) -> bool:
    return any(path == r or path.startswith(r + os.sep) for r in roots)


def _system_roots() -> tuple:
    home = os.path.expanduser("~")
    return tuple({os.path.realpath(x) for x in (*ALLOWED_SYSTEM_ROOTS, tempfile.gettempdir(), os.path.join(home, ".cache"), os.path.join(home, ".config", "matplotlib"), os.path.join(home, ".local", "share"),
                                                 os.path.join(home, ".ccr"), os.path.join(home, ".numba"))})


def _resolve(path, dir_fd):
    """A relative path given with a directory descriptor (``shutil.rmtree``, ``os.rename(dir_fd=)``) is joined to the directory the descriptor names (Linux ``/proc/self/fd``); when that cannot be read the path is
    returned unchanged and, being relative, will be resolved against the working directory (documented limit)."""
    if isinstance(path, (str, bytes, os.PathLike)) and isinstance(dir_fd, int) and dir_fd >= 0 and not os.path.isabs(os.fsdecode(path)):
        try:
            return os.path.join(os.readlink(f"/proc/self/fd/{dir_fd}"), os.fsdecode(path))
        except OSError:
            return path
    return path


_DIRFD_ARGS = {"os.remove": {0: 1}, "os.rmdir": {0: 1}, "os.mkdir": {0: 2}, "os.rename": {0: 2, 1: 3}, "os.symlink": {1: 2}, "os.link": {0: 2, 1: 3}, "shutil.rmtree": {0: 1}}   # event: {path index: dir_fd index}


def classify_path(target, write: bool = True) -> str:
    """``allowed``, ``licensed`` (tracked provider data: never written, moved or removed) or ``outside`` (not under an allowed write root)."""
    if not isinstance(target, (str, bytes, os.PathLike)):
        return "allowed"                                                   # a file descriptor: opened earlier, not visible here
    path = os.fsdecode(target)
    if not path:
        return "allowed"
    real = os.path.realpath(path)
    root = str(_root())
    if _under(real, [os.path.join(root, r) for r in LICENSED_ROOTS]):
        return "licensed"
    if real.endswith(_PYC) or f"{os.sep}__pycache__{os.sep}" in real + os.sep:
        return "allowed"
    if _under(real, [os.path.join(root, r) for r in ALLOWED_WRITE_ROOTS]) or _under(real, _system_roots()):
        return "allowed"
    if os.path.dirname(real) == root and os.path.basename(real).startswith(ALLOWED_FILE_PATTERNS):
        return "allowed"
    return "outside"


def _refuse(event: str, target, why: str):
    COUNTS["refused"] += 1
    LOG.append((time.time(), event, os.fsdecode(target) if isinstance(target, (str, bytes, os.PathLike)) else str(target)[:80], "refused: " + why))
    raise LicenceError(f"{event}: refused by the licence gate's runtime guard: {why}")


def _opening_for_write(mode, flags) -> bool:
    if isinstance(flags, int) and flags & _WRITE_FLAGS:
        return True
    return isinstance(mode, str) and any(c in mode for c in "wax+")


def _command_parts(event: str, args: tuple):
    if event == "os.system":
        return [os.fsdecode(args[0])] if args and isinstance(args[0], (str, bytes, os.PathLike)) else []
    argv = args[1] if len(args) > 1 and isinstance(args[1], (list, tuple)) else (args[2] if event == "os.spawn" and len(args) > 2 and isinstance(args[2], (list, tuple)) else [])
    argv = [os.fsdecode(a) for a in argv if isinstance(a, (str, bytes, os.PathLike))]
    prog = os.path.basename(os.fsdecode(args[0] if event != "os.spawn" else args[1])) if args else ""
    if prog in _SHELLS and "-c" in argv:
        return [argv[argv.index("-c") + 1]] if argv.index("-c") + 1 < len(argv) else []
    return [prog, *argv[1:]] if prog else argv


def _check(event: str, args: tuple) -> None:
    if event == "open":
        path, mode, flags = (args + (None, None, None))[:3]
        if _opening_for_write(mode, flags):
            kind = classify_path(path)
            if kind != "allowed":
                _refuse(event, path, "a file opened for writing in the tracked provider data" if kind == "licensed" else "a file opened for writing outside the allowed write roots")
        return
    if event == "sqlite3.connect" and args:                                  # a database the C library opens itself: read or write is not visible, so only a NEW file outside the allowed roots is refused
        db = os.fsdecode(args[0]) if isinstance(args[0], (str, bytes, os.PathLike)) else ""
        db = db[5:].split("?")[0] if db.startswith("file:") else db
        if db and ":memory:" not in db and not os.path.exists(db) and classify_path(db) != "allowed":
            _refuse(event, db, "a database created outside the allowed write roots")
        return
    if event in _PATH_EVENTS:
        for i in _PATH_EVENTS[event]:
            if i < len(args):
                fdi = _DIRFD_ARGS.get(event, {}).get(i)
                kind = classify_path(_resolve(args[i], args[fdi] if fdi is not None and fdi < len(args) else None))
                if kind == "licensed":
                    _refuse(event, args[i], "the operation changes the tracked provider data")
                if kind == "outside" and event not in ("os.mkdir",):
                    _refuse(event, args[i], "the operation writes outside the allowed write roots")
        for i in _SOURCE_PROTECTED.get(event, ()):
            if i < len(args) and classify_path(_resolve(args[i], args[_DIRFD_ARGS[event][i]] if event in _DIRFD_ARGS and _DIRFD_ARGS[event].get(i) is not None and _DIRFD_ARGS[event][i] < len(args) else None)) == "licensed":
                _refuse(event, args[i], "the operation removes or moves the tracked provider data")
        return
    if event == "shutil.make_archive" and args:
        kind = classify_path(os.fsdecode(args[0]) + "." + str(args[1] if len(args) > 1 else "zip"))
        if kind != "allowed":
            _refuse(event, args[0], "an archive written outside the allowed write roots")
        return
    if event in _COMMAND_EVENTS:
        parts = _command_parts(event, args)
        if parts and os.path.basename(parts[0]) == "git":                  # a local git add / commit writes inside the repository's own history (a child process the hook cannot see anyway) and the test and ledger tooling uses them; only a push leaves the machine
            writes = "push" in parts[1:]
        else:
            writes = gate.command_writes(parts)
        if writes:
            _refuse(event, args[0] if args else "", "the command runs an upload, archive, copy or in-place-edit tool")
        return
    if event in ("socket.connect", "socket.sendto", "socket.sendmsg") and len(args) > 1:
        addr = args[1]
        host = addr[0] if isinstance(addr, tuple) and addr else (addr if isinstance(addr, (str, bytes)) else "")
        host = host.decode() if isinstance(host, bytes) else host
        if host and not (host in ("localhost", "::1", "") or host.startswith("127.") or host.startswith("/") or host.startswith("\0")):
            if _STATE["deny_egress"]:
                _refuse(event, str(host), "a connection to a non-loopback address while egress is denied")
            COUNTS["logged"] += 1
            LOG.append((time.time(), event, str(host), "logged"))
        return
    if event == "ctypes.dlopen":
        COUNTS["logged"] += 1
        LOG.append((time.time(), event, str(args[0])[:80] if args else "", "logged"))


_WATCHED = frozenset(("open", "os.remove", "os.rmdir", "os.truncate", "os.mkdir", "os.rename", "os.symlink", "os.link", "shutil.copyfile", "shutil.copymode", "shutil.copystat", "shutil.copytree", "shutil.move",
                      "shutil.rmtree", "shutil.unpack_archive", "shutil.make_archive", "sqlite3.connect", "subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "socket.connect", "socket.sendto",
                      "socket.sendmsg", "ctypes.dlopen"))


def _hook(event: str, args: tuple) -> None:
    if event not in _WATCHED or getattr(_LOCAL, "busy", False):                # the fast path: nearly every audit event is not one of ours
        return
    if not _enforcing():
        return
    _LOCAL.busy = True                                                      # the checks themselves resolve paths and may open files: they must not be audited recursively
    try:
        _check(event, args)
    finally:
        _LOCAL.busy = False


def install(deny_egress: bool = False) -> bool:
    """Install the hook once per process (idempotent; it cannot be removed). Returns True when this call installed it. Inert unless the gate is enforcing."""
    if deny_egress:
        _STATE["deny_egress"] = True
    if _STATE["installed"]:
        return False
    sys.addaudithook(_hook)
    _STATE["installed"] = True
    return True


def installed() -> bool:
    return bool(_STATE["installed"])


def shell_command(text: str) -> list:
    """The tokens of a shell command line (used by tests); an unparsable line is returned whole."""
    try:
        return shlex.split(text)
    except ValueError:
        return [text]
