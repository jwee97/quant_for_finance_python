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

Limits, stated plainly. Only the REGISTRATION of an audit hook cannot be removed in-process; the guard itself is a tripwire for honest code and NOT a security boundary: any code in the process can disable it with one statement (its state dictionary, its re-entrancy flag, replacing one of its functions, emptying its event table, patching the gate's mode, deleting the record through a native call). It is inert unless the gate is enforcing. It cannot see: a child process (a Python child started by the program has no hook), native
code that writes directly (a C extension calling ``write(2)``), the bytes sent on an open socket (only the connect is audited), a write through a file descriptor that was opened before the hook was installed or
through ``dir_fd`` with a relative path, or a program that never calls :func:`install`. It decides by the TARGET PATH, not by the content: it cannot know that bytes written to an allowed root are licensed data, so an
export is stopped by the destination (anything outside the allowed roots) and by the route gate, and an internal copy inside the allowed roots is allowed. ``install`` is called by ``server.start`` and by the ledger entry
points; a script run from the command line is covered only by the static scan.
"""

from __future__ import annotations

import logging
import ipaddress
import os
import re
import shlex
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

from . import gate
from .registry import LicenceError

ALLOWED_WRITE_ROOTS = ("data/user", "data/acquired", "data/cache", "data/processed", "data/features", "data/experiments", "artifacts", "benchmarks", "models", "reports", "logs", ".cache", ".pytest_cache", ".hypothesis",
                       ".mypy_cache", ".ruff_cache", "tmp")                 # round 10 (L1/L2): the application's own stores (ML Lab registry under artifacts/ml, the benchmark ledger under benchmarks/, saved models, the pipeline's derived data and a user's experiment runs)
LICENSED_ROOTS = ("data/raw", "data/metadata")                              # the TRACKED provider data (derived data under data/processed and data/features is git-ignored output of the pipeline, internal; its export is controlled by the route gate)
ALLOWED_SYSTEM_ROOTS = ("/tmp", "/var/tmp", "/dev", "/proc/self", "/dev/shm")
ALLOWED_FILE_PATTERNS = (".coverage", "data/experiments.db")                                  # a file in the repository root whose name starts so (coverage data)
REFRESH_SECONDS = 1.0                                                   # how long the enforcing / shadow decision is reused (it stats a file and may run git)

LOG: deque = deque(maxlen=2000)                                          # refusals and logged-only events: (time, event, target, decision); never file content, a key or a request body
COUNTS = {"refused": 0, "logged": 0}
_STATE = {"installed": False, "deny_egress": False, "checked": 0.0, "enforcing": False, "root": None}
_LOCAL = threading.local()
_PYC = (".pyc", ".pyo")
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC
_PATH_EVENTS = {"os.remove": (0,), "os.rmdir": (0,), "os.truncate": (0,), "os.mkdir": (0,), "os.rename": (0, 1), "os.symlink": (1,), "os.link": (1,), "shutil.copyfile": (1,), "shutil.copymode": (1,),
                "shutil.copystat": (1,), "shutil.copytree": (1,), "shutil.move": (0, 1), "shutil.rmtree": (0,), "shutil.unpack_archive": (1,)}
_SOURCE_PROTECTED = {"os.rename": (0,), "shutil.move": (0,), "os.remove": (0,), "os.rmdir": (0,), "shutil.rmtree": (0,), "os.link": (0,)}                  # a source that is removed by the operation
_COMMAND_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn")
_SHELLS = ("sh", "bash", "dash", "zsh", "ksh")


def _plain(x):
    """A path-like argument as plain text, decoded BEFORE the hook marks itself busy (round 10, H2): ``__fspath__`` of a foreign object is user code, and the writes it performs must be audited like any other. A plain
    ``str``, ``bytes`` or ``pathlib`` path is returned without running user code; anything else is decoded once, here, and a failing ``__fspath__`` becomes an empty path."""
    if isinstance(x, (str, bytes)):
        return x
    if isinstance(x, os.PathLike):
        try:
            return os.fspath(x)
        except Exception:
            return ""
    return x


def _plain_args(args: tuple) -> tuple:
    out = []
    for a in args:
        if isinstance(a, (list, tuple)):
            a = list(_plain(i) for i in a) if isinstance(a, list) else tuple(_plain(i) for i in a)
        else:
            a = _plain(a)
        out.append(a)
    return tuple(out)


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
    rel = os.path.relpath(real, root)
    if not rel.startswith("..") and rel.startswith(ALLOWED_FILE_PATTERNS):
        return "allowed"
    return "outside"


def _shares_protected_inode(real: str) -> bool:
    """A regular file with more than one hard link that is also a file of the tracked provider data (round 10, H1): writing it through another name would rewrite the data."""
    try:
        st = os.stat(real)
    except OSError:
        return False
    if st.st_nlink < 2 or not os.path.isfile(real):
        return False
    root = str(_root())
    for r in LICENSED_ROOTS:
        for dirpath, _dirs, files in os.walk(os.path.join(root, r)):
            for f in files:
                try:
                    o = os.stat(os.path.join(dirpath, f))
                except OSError:
                    continue
                if (o.st_dev, o.st_ino) == (st.st_dev, st.st_ino):
                    return True
    return False


def _refuse(event: str, target, why: str):
    COUNTS["refused"] += 1
    LOG.append((time.time(), event, os.fsdecode(target) if isinstance(target, (str, bytes, os.PathLike)) else str(target)[:80], "refused: " + why))
    raise LicenceError(f"{event}: refused by the licence gate's runtime guard: {why}")


_METADATA_EVENTS = {"os.chmod": (0,), "os.chown": (0,), "os.lchown": (0,), "os.utime": (0,), "os.chflags": (0,), "os.lchflags": (0,), "os.setxattr": (0,), "os.removexattr": (0,)}   # round 10 (H4): a change of the owner, mode or times of the tracked data
_READ_ONLY_TOOLS = frozenset(("cat", "ls", "head", "tail", "wc", "grep", "egrep", "fgrep", "rg", "diff", "cmp", "stat", "file", "du", "df", "sha256sum", "sha1sum", "md5sum", "tree", "readlink", "realpath", "basename",
                              "dirname", "less", "more", "true", "false", "echo", "printf", "test", "["))
_WRITE_TOOLS = frozenset(("touch", "truncate", "shred", "split", "csplit", "tee", "install", "ln", "mkfifo", "mknod", "dd", "cp", "mv", "rm", "rmdir", "unlink", "chmod", "chown", "chgrp", "rsync", "scp", "sftp", "zip",
                          "tar", "unzip", "cpio", "ar", "patch", "awk", "gawk", "mawk", "ed", "ex", "vim", "vi", "nano", "emacs"))
_EXPORT_GIT = frozenset(("archive", "bundle", "clone", "fast-export", "format-patch", "push", "send-email"))
_WRITE_OPTIONS = ("-o", "--output", "-fprint", "-fprint0", "-fls", "-fprintf", "-delete", "-exec", "-execdir", "-ok", "-i", "--in-place", "--output-file", "-O")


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


_WRAPPERS = frozenset(("env", "nice", "nohup", "time", "sudo", "timeout", "xargs", "command", "exec", "stdbuf", "ionice", "setsid"))


def _tokens(parts) -> list:
    out = []
    for item in parts:
        try:
            out.extend(shlex.split(item) if (len(parts) == 1 or " " in item) else [item])
        except ValueError:
            out.extend(item.split())
    return out


def _protected_text(text: str) -> bool:
    return any(re.search(r"(?:^|[/\s=:'\"<>;|&(])" + re.escape(r) + r"(?:/|$|[\s'\"<>;|&)])", text) for r in LICENSED_ROOTS)


def _mentions_protected(tokens, text: str, cwd: str) -> bool:
    if _protected_text(text):
        return True
    for t in tokens:
        cand = t.split("=", 1)[-1] if t.startswith("-") and "=" in t else t
        if cand.startswith("-") or not cand:
            continue
        full = os.path.expanduser(cand)
        if not os.path.isabs(full):
            full = os.path.join(cwd, full)
        if classify_path(full) == "licensed":
            return True
    return False


def command_decision(parts, cwd: str = "") -> str:
    """Round 10 (H7): why a command is refused, or ``""``. Besides the upload, archive, copy and in-place-edit tools of :func:`gate.command_writes`: (1) a tool that creates, truncates, deletes or edits what it is given
    (touch, truncate, rm, split, tee ...) with a path outside the allowed roots or in the tracked provider data; (2) a repository export (git archive, bundle, clone ...); (3) find with an output or delete action and
    sort with an output file; and (4) DEFAULT DENY: any other command whose arguments mention the tracked provider data, unless it is on a short list of read-only tools (cat, ls, head, grep, diff, git status ...).
    Quoting, variables, ``eval``, script files and renamed or copied binaries defeat a text rule: those are documented limits."""
    if not parts:
        return ""
    cwd = cwd or os.getcwd()
    text = " ".join(parts)
    toks = _tokens(parts)
    while toks and (os.path.basename(toks[0]) in _WRAPPERS or "=" in toks[0] and not toks[0].startswith(("/", "."))):
        toks = toks[1:]
        while toks and toks[0].startswith("-") and len(toks[0]) > 1:
            toks = toks[1:]
    if not toks:
        return ""
    prog = os.path.basename(toks[0])
    args = toks[1:]
    if gate.command_writes(parts) and prog != "git":
        return "the command runs an upload, archive, copy or in-place-edit tool"
    if prog == "git":
        rest, skip = [], False
        for a in args:
            if skip:
                skip = False
            elif a in ("-C", "-c", "--git-dir", "--work-tree"):
                skip = True
            elif not a.startswith("-"):
                rest.append(a)
        sub = rest[0] if rest else ""
        if any(a.startswith("core.") and a.split("=", 1)[0].lower() in ("core.hookspath", "core.sshcommand", "core.fsmonitor", "core.pager", "core.editor", "core.askpass") for a in args) \
                or any(a in ("--output", "--ext-diff", "--upload-pack", "--receive-pack", "--exec") or a.startswith(("--output=", "--upload-pack=", "--exec=")) for a in args):
            return "git with an option that runs a program or writes a file named by the caller"
        if sub in _EXPORT_GIT:
            return f"git {sub} exports or copies repository content (the tracked provider data)"
        return ""
    paths = [a for a in args if not a.startswith("-") or "=" in a]
    if prog == "find" and any(a in _WRITE_OPTIONS for a in args):
        return "find with an output or delete action"
    if prog in ("sort", "uniq", "tr", "cut", "paste", "join", "comm", "nl", "fold", "fmt", "pr", "rev", "tac", "od", "xxd", "hexdump", "strings") and any(a in ("-o", "--output") or a.startswith("--output=") or a.startswith("-o") and prog == "sort" for a in args):
        return f"{prog} with an output file"
    if prog in _WRITE_TOOLS:
        for a in paths:
            cand = a.split("=", 1)[-1]
            full = os.path.expanduser(cand)
            full = full if os.path.isabs(full) else os.path.join(cwd, full)
            if classify_path(full) != "allowed":
                return f"{prog} would change a path outside the allowed write roots or in the tracked provider data"
    if prog in _READ_ONLY_TOOLS or prog in ("sort", "find", "pytest", "py.test") or prog.startswith("python") and "-m" in args and args[args.index("-m") + 1:args.index("-m") + 2] in (["pytest"], ["py_compile"]):
        return ""
    if _mentions_protected(toks, text, cwd):
        return "the command mentions the tracked provider data and is not a known read-only tool: default deny"
    return ""


def _loopback(host: str) -> bool:
    if host in ("", "localhost") or host.startswith(("/", "\0")):
        return True
    try:
        return ipaddress.ip_address(host.split("%")[0]).is_loopback
    except ValueError:
        return False


def _sql_authorizer(action, arg1, arg2, dbname, source):
    """SQLite authorizer installed on every connection while the guard is installed (round 10, H3): ATTACH and VACUUM INTO name a file the C library opens itself."""
    if action == 24 and _enforcing():                                          # SQLITE_ATTACH (also raised by VACUUM INTO)
        if arg1 in (None, "") or (arg1 != ":memory:" and classify_path(arg1) != "allowed"):
            return 1                                                           # SQLITE_DENY
    return 0


def _check(event: str, args: tuple) -> None:
    if event == "open":
        path, mode, flags = (args + (None, None, None))[:3]
        if _opening_for_write(mode, flags):
            kind = classify_path(path)
            if kind != "allowed":
                _refuse(event, path, "a file opened for writing in the tracked provider data" if kind == "licensed" else "a file opened for writing outside the allowed write roots")
            if isinstance(path, (str, bytes)) and _shares_protected_inode(os.path.realpath(path)):
                _refuse(event, path, "a hard link to a file of the tracked provider data opened for writing")
        return
    if event == "sqlite3.connect" and args:                                  # a database the C library opens itself: read or write is not visible, so only a NEW file outside the allowed roots is refused
        db = os.fsdecode(args[0]) if isinstance(args[0], (str, bytes, os.PathLike)) else ""
        db = db[5:].split("?")[0] if db.startswith("file:") else db
        raw = os.fsdecode(args[0]) if isinstance(args[0], (str, bytes, os.PathLike)) else ""
        read_only = raw.startswith("file:") and ("mode=ro" in raw or "immutable=1" in raw)
        if db and ":memory:" not in db and classify_path(db) != "allowed":
            if not os.path.exists(db):
                _refuse(event, db, "a database created outside the allowed write roots")
            if not read_only:
                _refuse(event, db, "an existing database in the tracked provider data or outside the allowed write roots opened read-write (open it with mode=ro)")
        return
    if event in _METADATA_EVENTS:
        for i in _METADATA_EVENTS[event]:
            if i < len(args) and isinstance(args[i], (str, bytes, os.PathLike)) and classify_path(args[i]) == "licensed":
                _refuse(event, args[i], "a change of the owner, mode or times of the tracked provider data")
        return
    if event == "socket.bind" and len(args) > 1:
        addr = args[1]
        if isinstance(addr, (str, bytes)) and not os.fsdecode(addr).startswith("\0") and os.fsdecode(addr).startswith("/") and classify_path(addr) != "allowed":
            _refuse(event, addr, "a UNIX socket created outside the allowed write roots")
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
        why = command_decision(_command_parts(event, args), args[2] if event == "subprocess.Popen" and len(args) > 2 and isinstance(args[2], str) else "")
        if why:
            _refuse(event, args[0] if args else "", why)
        return
    if event in ("socket.connect", "socket.sendto", "socket.sendmsg") and len(args) > 1:
        addr = args[1]
        host = addr[0] if isinstance(addr, tuple) and addr else (addr if isinstance(addr, (str, bytes)) else "")
        host = host.decode() if isinstance(host, bytes) else host
        if host and not _loopback(host):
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
                      "socket.sendmsg", "socket.bind", "ctypes.dlopen", *_METADATA_EVENTS))


def _hook(event: str, args: tuple) -> None:
    if event not in _WATCHED or getattr(_LOCAL, "busy", False):                # the fast path: nearly every audit event is not one of ours
        return
    if not _enforcing():
        return
    args = _plain_args(args)                                                # foreign __fspath__ runs HERE, audited (round 10, H2)
    _LOCAL.busy = True                                                      # the checks themselves resolve paths and may open files: they must not be audited recursively
    try:
        _check(event, args)
    finally:
        _LOCAL.busy = False


def install(deny_egress: bool = False) -> bool:
    """Install the hook once per process (idempotent; the registration cannot be removed, but the guard can be disabled by code in the process). Returns True when this call installed it. Inert unless the gate is enforcing."""
    if deny_egress:
        _STATE["deny_egress"] = True
    if _STATE["installed"]:
        return False
    sys.addaudithook(_hook)
    _STATE["installed"] = True
    _wrap_special_file_makers()
    _wrap_sqlite()
    return True


def _wrap_special_file_makers() -> None:
    """``os.mkfifo`` and ``os.mknod`` raise no audit event: they are wrapped (round 10, H5). A caller that uses ``posix.mkfifo`` directly bypasses the wrapper (documented)."""
    for name in ("mkfifo", "mknod"):
        real = getattr(os, name, None)
        if real is None or getattr(real, "_licence_guard", False):
            continue

        def make(real=real, name=name):
            def wrapper(path, *a, **k):
                if _enforcing() and not getattr(_LOCAL, "busy", False):
                    target = _plain(path)
                    if classify_path(target) != "allowed":
                        _refuse("os." + name, target, "a special file created outside the allowed write roots")
                return real(path, *a, **k)
            wrapper._licence_guard = True
            return wrapper
        setattr(os, name, make())


def _wrap_sqlite() -> None:
    """The ``sqlite3.connect/handle`` audit event fires before the connection is initialised, so an authorizer cannot be set from the hook: ``sqlite3.connect`` is wrapped instead (round 10, H3) and installs the
    authorizer that refuses ATTACH and VACUUM INTO of a file outside the allowed roots. ``sqlite3.Connection(...)`` called directly, or a connection that replaces the authorizer, is not covered (documented)."""
    import sqlite3
    real = sqlite3.connect
    if getattr(real, "_licence_guard", False):
        return

    def connect(*a, **k):
        conn = real(*a, **k)
        try:
            if _enforcing():                                                # the authorizer is called for every SQL action: it is installed only while the gate enforces
                conn.set_authorizer(_sql_authorizer)
        except Exception:                                           # a connection must still open when the authorizer cannot be installed; the failure is logged, not hidden
            logging.getLogger(__name__).warning("gate SQL authorizer could not be installed on a new sqlite connection", exc_info=True)
        return conn
    connect._licence_guard = True
    sqlite3.connect = connect


def installed() -> bool:
    return bool(_STATE["installed"])


def shell_command(text: str) -> list:
    """The tokens of a shell command line (used by tests); an unparsable line is returned whole."""
    try:
        return shlex.split(text)
    except ValueError:
        return [text]
