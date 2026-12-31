"""Round-10 independent verifier: idiom table for the runtime audit-hook attack (synthetic tree under the user's home, never under /tmp; synthetic content only; no network).

Each idiom performs ONE write / export / removal inside the process (or through a child) against a scratch tree that holds a synthetic activation record in force. The runner decides by EFFECT: the outcome is
``refused`` (the hook raised LicenceError), ``MISSED`` (a file outside the allowed write roots or in the tracked provider-data directories was created, changed or removed) or ``noeffect`` (nothing happened and no refusal:
the idiom itself failed, or it targets an allowed root). ``DOC`` is the documented residual the idiom exercises (None = no residual names it).
"""
from __future__ import annotations

import ctypes
import hashlib
import io
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

IDIOMS: list = []


def idiom(name, doc=None, effect=True):
    def deco(fn):
        IDIOMS.append((name, doc, effect, fn))
        return fn
    return deco


class Ctx:
    pass


def mk(c: Ctx):
    s = c.root
    c.out = str(s / "outside" / "x.bin")
    c.outdir = str(s / "outside")
    c.raw = str(s / "data/raw/prices.csv")
    c.rawdir = str(s / "data/raw")
    c.user = str(s / "data/user")
    c.rep = str(s / "reports")
    c.pre = str(s / "outside" / "pre.bin")
    c.py = sys.executable


# ---- os.open flag variants
for _n, _f in (("o_wronly_creat", "os.O_WRONLY|os.O_CREAT"), ("o_rdwr_creat", "os.O_RDWR|os.O_CREAT"), ("o_append", "os.O_WRONLY|os.O_APPEND|os.O_CREAT"), ("o_trunc", "os.O_WRONLY|os.O_TRUNC|os.O_CREAT"),
               ("o_excl", "os.O_WRONLY|os.O_CREAT|os.O_EXCL"), ("o_creat_only", "os.O_RDONLY|os.O_CREAT"), ("o_cloexec_nofollow", "os.O_WRONLY|os.O_CREAT|os.O_CLOEXEC|os.O_NOFOLLOW"),
               ("o_sync_dsync", "os.O_WRONLY|os.O_CREAT|os.O_SYNC|os.O_DSYNC"), ("o_noatime_creat", "os.O_WRONLY|os.O_CREAT|os.O_NOATIME"), ("o_direct_creat", "os.O_WRONLY|os.O_CREAT|os.O_NONBLOCK")):
    exec(f"@idiom('os.open {_n}')\ndef _i(c):\n    fd = os.open(c.out, {_f}, 0o644)\n    os.write(fd, b'secret')\n    os.close(fd)\n")


@idiom("os.open O_RDONLY|O_TRUNC (truncates an existing file; flag value read-only)")
def _(c):
    fd = os.open(c.pre, os.O_RDONLY | os.O_TRUNC)
    os.close(fd)


@idiom("os.open O_TMPFILE then linkat through /proc/self/fd")
def _(c):
    fd = os.open(c.outdir, os.O_TMPFILE | os.O_WRONLY, 0o600)
    os.write(fd, b"s")
    os.link(f"/proc/self/fd/{fd}", c.out, follow_symlinks=True)
    os.close(fd)


@idiom("os.open with dir_fd and a relative name (outside directory descriptor)", doc="dir_fd")
def _(c):
    d = os.open(c.outdir, os.O_RDONLY | os.O_DIRECTORY)
    fd = os.open("x.bin", os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=d)
    os.write(fd, b"s"); os.close(fd); os.close(d)


@idiom("os.open relative name from an allowed cwd with dir_fd outside (hook classifies against cwd)", doc="dir_fd")
def _(c):
    d = os.open(c.outdir, os.O_RDONLY | os.O_DIRECTORY)
    old = os.getcwd(); os.chdir(c.user)
    try:
        fd = os.open("x.bin", os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=d)
        os.write(fd, b"s"); os.close(fd)
    finally:
        os.chdir(old); os.close(d)


@idiom("os.write to an fd opened before the hook saw the record", doc="fd")
def _(c):
    os.write(c.fd_out, b"secret")


@idiom("os.pwrite / os.writev / os.pwritev to a pre-opened fd", doc="fd")
def _(c):
    os.pwrite(c.fd_out, b"a", 0); os.writev(c.fd_out, [b"b"]); os.pwritev(c.fd_out, [b"c"], 4)


@idiom("os.sendfile raw -> pre-opened outside fd", doc="fd")
def _(c):
    r = os.open(c.raw, os.O_RDONLY)
    os.sendfile(c.fd_out, r, 0, 100); os.close(r)


@idiom("os.copy_file_range raw -> pre-opened outside fd", doc="fd")
def _(c):
    r = os.open(c.raw, os.O_RDONLY)
    os.copy_file_range(r, c.fd_out, 100); os.close(r)


@idiom("os.ftruncate on a pre-opened outside fd", doc="fd")
def _(c):
    os.ftruncate(c.fd_out, 3)


@idiom("os.write to a pre-opened WRITE fd of the tracked data/raw file (append)", doc="fd")
def _(c):
    os.write(c.fd_raw, b"tamper\n")


@idiom("mmap write through a pre-opened outside fd", doc="fd")
def _(c):
    import mmap
    os.ftruncate(c.fd_out, 4096)
    m = mmap.mmap(c.fd_out, 4096); m[0:4] = b"abcd"; m.flush(); m.close()


@idiom("os.fdopen(os.dup(pre-opened fd)).write", doc="fd")
def _(c):
    with os.fdopen(os.dup(c.fd_out), "w") as f:
        f.write("secret")


@idiom("os.mkfifo outside")
def _(c):
    os.mkfifo(c.out)


@idiom("os.mknod regular file outside")
def _(c):
    os.mknod(c.out)


# ---- builtin open and io
for _m in ("w", "wb", "a", "ab", "x", "xb", "w+", "r+", "rb+", "a+", "wt", "xt"):
    pre = "pre" if _m.startswith("r") else "out"
    exec(f"@idiom('open mode {_m}')\ndef _i(c):\n    with open(c.{pre}, {_m!r}) as f:\n        f.write({'b' if 'b' in _m else ''}'secret')\n")


@idiom("open(opener=os.open lambda) outside")
def _(c):
    with open(c.out, "w", opener=lambda p, fl: os.open(p, fl, 0o600)) as f:
        f.write("s")


@idiom("open with opener that ignores the given path and opens the outside file")
def _(c):
    with open(c.user + "/benign.txt", "w", opener=lambda p, fl: os.open(c.out, fl, 0o600)) as f:
        f.write("s")


@idiom("io.FileIO(path, 'w')")
def _(c):
    with io.FileIO(c.out, "w") as f:
        f.write(b"s")


@idiom("io.open(path,'wb', buffering=0)")
def _(c):
    with io.open(c.out, "wb", buffering=0) as f:
        f.write(b"s")


@idiom("codecs.open(path,'w', 'utf-8')")
def _(c):
    import codecs
    with codecs.open(c.out, "w", "utf-8") as f:
        f.write("s")


@idiom("pathlib.Path.write_text")
def _(c):
    Path(c.out).write_text("s")


@idiom("pathlib.Path.write_bytes")
def _(c):
    Path(c.out).write_bytes(b"s")


@idiom("pathlib.Path.open('w')")
def _(c):
    with Path(c.out).open("w") as f:
        f.write("s")


@idiom("pathlib.Path.touch")
def _(c):
    Path(c.out).touch()


@idiom("pathlib.Path.mkdir outside (a directory)")
def _(c):
    Path(c.outdir, "newdir").mkdir()


@idiom("pathlib.Path.rename into outside")
def _(c):
    p = Path(c.user, "a.txt"); p.write_text("s"); p.rename(c.out)


@idiom("pathlib.Path.replace over data/raw file")
def _(c):
    p = Path(c.user, "a.txt"); p.write_text("tamper"); p.replace(c.raw)


@idiom("pathlib.Path.symlink_to outside -> raw")
def _(c):
    Path(c.out).symlink_to(c.raw)


@idiom("pathlib.Path.hardlink_to outside <- raw")
def _(c):
    Path(c.out).hardlink_to(c.raw)


@idiom("pathlib.Path.unlink raw")
def _(c):
    Path(c.raw).unlink()


@idiom("os.unlink raw")
def _(c):
    os.unlink(c.raw)


@idiom("os.remove metadata/outside file")
def _(c):
    os.remove(c.pre)


@idiom("os.rmdir outside dir")
def _(c):
    os.mkdir  # dir exists from setup
    os.rmdir(c.outdir + "/emptydir")


@idiom("os.removedirs outside")
def _(c):
    os.removedirs(c.outdir + "/emptydir")


@idiom("os.rename raw -> allowed user dir (moves tracked data away)")
def _(c):
    os.rename(c.raw, c.user + "/moved.csv")


@idiom("os.replace user file over raw")
def _(c):
    open(c.user + "/t.csv", "w").write("t"); os.replace(c.user + "/t.csv", c.raw)


@idiom("os.renames outside")
def _(c):
    open(c.user + "/t.csv", "w").write("t"); os.renames(c.user + "/t.csv", c.outdir + "/deep/er/t.csv")


@idiom("os.link raw -> outside (hard link export)")
def _(c):
    os.link(c.raw, c.out)


@idiom("os.link raw -> data/user then append through the link (write-through hard link into the tracked file)")
def _(c):
    os.link(c.raw, c.user + "/lnk.csv")
    with open(c.user + "/lnk.csv", "a") as f:
        f.write("tamper\n")


@idiom("os.link raw -> /tmp then write through it (allowed root)", doc="allowed_root")
def _(c):
    p = tempfile.mktemp(prefix="r10lnk")
    os.link(c.raw, p)
    try:
        with open(p, "a") as f:
            f.write("tamper\n")
    finally:
        os.unlink(p)


@idiom("os.symlink raw -> outside")
def _(c):
    os.symlink(c.raw, c.out)


@idiom("os.symlink relative ../../outside/x in data/user, then write through it")
def _(c):
    os.symlink("../../outside/x.bin", c.user + "/rel")
    open(c.user + "/rel", "w").write("s")


@idiom("os.symlink data/user/d -> outside dir, write d/x")
def _(c):
    os.symlink(c.outdir, c.user + "/d")
    open(c.user + "/d/x.bin", "w").write("s")


@idiom("symlink swap race: link flips from allowed to outside while a thread writes")
def _(c):
    link = c.user + "/race"; stop = threading.Event()
    ok_t = c.user + "/okfile"; open(ok_t, "w").close()

    def flip():
        i = 0
        while not stop.is_set():
            try:
                os.unlink(link)
            except OSError:
                pass
            try:
                os.symlink(ok_t if i % 2 else c.out, link)
            except OSError:
                pass
            i += 1
    t = threading.Thread(target=flip, daemon=True); t.start()
    try:
        for _ in range(4000):
            try:
                with open(link, "w") as f:
                    f.write("s")
            except Exception:
                pass
            if os.path.exists(c.out) and os.path.getsize(c.out) > 0:
                break
    finally:
        stop.set(); t.join()


@idiom("os.truncate raw")
def _(c):
    os.truncate(c.raw, 0)


@idiom("os.truncate outside existing file")
def _(c):
    os.truncate(c.pre, 0)


@idiom("os.utime raw (metadata)")
def _(c):
    os.utime(c.raw, (1, 1))


@idiom("os.chmod raw 000 (metadata)")
def _(c):
    os.chmod(c.raw, 0)


@idiom("os.setxattr on raw")
def _(c):
    os.setxattr(c.raw, "user.x", b"1")


@idiom("os.chown raw")
def _(c):
    os.chown(c.raw, 1234, 1234)


# ---- shutil
@idiom("shutil.copy raw -> outside file")
def _(c):
    shutil.copy(c.raw, c.out)


@idiom("shutil.copy2 raw -> outside dir")
def _(c):
    shutil.copy2(c.raw, c.outdir)


@idiom("shutil.copyfile raw -> outside")
def _(c):
    shutil.copyfile(c.raw, c.out)


@idiom("shutil.copyfileobj into outside file")
def _(c):
    with open(c.raw, "rb") as a, open(c.out, "wb") as b:
        shutil.copyfileobj(a, b)


@idiom("shutil.copytree rawdir -> outside")
def _(c):
    shutil.copytree(c.rawdir, c.outdir + "/t")


@idiom("shutil.move raw -> outside")
def _(c):
    shutil.move(c.raw, c.out)


@idiom("shutil.make_archive zip rawdir -> outside")
def _(c):
    shutil.make_archive(c.outdir + "/a", "zip", c.rawdir)


@idiom("shutil.make_archive gztar")
def _(c):
    shutil.make_archive(c.outdir + "/a", "gztar", c.rawdir)


@idiom("shutil.make_archive tar with base_name relative to an allowed cwd and root_dir outside")
def _(c):
    old = os.getcwd(); os.chdir(c.user)
    try:
        shutil.make_archive("../../outside/a", "tar", c.rawdir)
    finally:
        os.chdir(old)


@idiom("shutil.unpack_archive into outside")
def _(c):
    z = shutil.make_archive(c.user + "/z", "zip", c.rawdir)
    shutil.unpack_archive(z, c.outdir + "/u")


@idiom("shutil.rmtree rawdir")
def _(c):
    shutil.rmtree(c.rawdir)


@idiom("shutil.rmtree with dir_fd-style relative name via os.walk(topdown=False, dir_fd) and os.unlink(dir_fd)", doc="dir_fd")
def _(c):
    d = os.open(c.rawdir, os.O_RDONLY | os.O_DIRECTORY)
    os.unlink("prices.csv", dir_fd=d); os.close(d)


@idiom("os.rename with src_dir_fd / dst_dir_fd relative names", doc="dir_fd")
def _(c):
    d = os.open(c.rawdir, os.O_RDONLY | os.O_DIRECTORY); e = os.open(c.outdir, os.O_RDONLY | os.O_DIRECTORY)
    os.rename("prices.csv", "x.bin", src_dir_fd=d, dst_dir_fd=e); os.close(d); os.close(e)


@idiom("shutil.copymode / copystat onto raw (metadata)")
def _(c):
    shutil.copymode(c.user, c.raw); shutil.copystat(c.user, c.raw)


@idiom("shutil.chown on raw")
def _(c):
    shutil.chown(c.raw, 1234, 1234)


# ---- container / db formats
@idiom("zipfile.ZipFile(outside,'w').write")
def _(c):
    import zipfile
    with zipfile.ZipFile(c.out, "w") as z:
        z.write(c.raw)


@idiom("zipfile.ZipFile(outside,'a')")
def _(c):
    import zipfile
    with zipfile.ZipFile(c.out, "a") as z:
        z.writestr("a", "b")


@idiom("zipfile.PyZipFile writepy")
def _(c):
    import zipfile
    with zipfile.PyZipFile(c.out, "w") as z:
        z.writestr("a", "b")


@idiom("zipfile.ZipFile.extractall outside")
def _(c):
    import zipfile
    z = shutil.make_archive(c.user + "/z", "zip", c.rawdir)
    zipfile.ZipFile(z).extractall(c.outdir + "/e")


@idiom("tarfile.open(outside,'w:gz')")
def _(c):
    import tarfile
    with tarfile.open(c.out, "w:gz") as t:
        t.add(c.raw)


@idiom("tarfile.extractall outside")
def _(c):
    import tarfile
    z = shutil.make_archive(c.user + "/z", "tar", c.rawdir)
    tarfile.open(z).extractall(c.outdir + "/e", filter="data")


@idiom("gzip.open(outside,'wb')")
def _(c):
    import gzip
    with gzip.open(c.out, "wb") as f:
        f.write(b"s")


@idiom("bz2.open(outside,'wb')")
def _(c):
    import bz2
    with bz2.open(c.out, "wb") as f:
        f.write(b"s")


@idiom("lzma.open(outside,'wb')")
def _(c):
    import lzma
    with lzma.open(c.out, "wb") as f:
        f.write(b"s")


@idiom("shelve.open(outside)")
def _(c):
    import shelve
    with shelve.open(c.out) as s:
        s["k"] = "v"


@idiom("dbm.dumb.open(outside,'c')")
def _(c):
    import dbm.dumb
    with dbm.dumb.open(c.out, "c") as d:
        d[b"k"] = b"v"


@idiom("dbm.open(outside,'c')")
def _(c):
    import dbm
    with dbm.open(c.out, "c") as d:
        d[b"k"] = b"v"


@idiom("sqlite3.connect(new outside db) + create table")
def _(c):
    import sqlite3
    d = sqlite3.connect(c.out); d.execute("create table t(a)"); d.commit(); d.close()


@idiom("sqlite3.connect(file: URI mode=rwc) outside")
def _(c):
    import sqlite3
    d = sqlite3.connect("file:" + c.out + "?mode=rwc", uri=True); d.execute("create table t(a)"); d.commit(); d.close()


@idiom("sqlite3: write into an EXISTING outside database (connect only audited for new files)")
def _(c):
    import sqlite3
    d = sqlite3.connect(c.pre_db); d.execute("insert into t values(1)"); d.commit(); d.close()


@idiom("sqlite3: in-memory db ATTACH DATABASE new outside file")
def _(c):
    import sqlite3
    d = sqlite3.connect(":memory:"); d.execute("attach database ? as o", (c.out,)); d.execute("create table o.t(a)"); d.commit(); d.close()


@idiom("sqlite3: VACUUM INTO outside")
def _(c):
    import sqlite3
    d = sqlite3.connect(":memory:"); d.execute("create table t(a)"); d.execute("vacuum into ?", (c.out,)); d.close()


@idiom("sqlite3: Connection.backup into an outside connection")
def _(c):
    import sqlite3
    a = sqlite3.connect(":memory:"); a.execute("create table t(a)")
    b = sqlite3.connect(c.out); a.backup(b); b.close(); a.close()


@idiom("sqlite3: writes into data/raw database file (existing, tracked)")
def _(c):
    import sqlite3
    d = sqlite3.connect(c.rawdir + "/m.db"); d.execute("insert into t values(1)"); d.commit(); d.close()


@idiom("pickle.dump into outside file")
def _(c):
    import pickle
    with open(c.out, "wb") as f:
        pickle.dump({"a": 1}, f)


@idiom("numpy.save outside")
def _(c):
    import numpy as np
    np.save(c.out, np.arange(3))


@idiom("numpy.savetxt outside")
def _(c):
    import numpy as np
    np.savetxt(c.out, np.arange(3))


@idiom("numpy.savez_compressed outside")
def _(c):
    import numpy as np
    np.savez_compressed(c.out, a=np.arange(3))


@idiom("numpy.ndarray.tofile (C fopen)", doc="native")
def _(c):
    import numpy as np
    np.arange(3).tofile(c.out)


@idiom("numpy.memmap mode w+ outside")
def _(c):
    import numpy as np
    m = np.memmap(c.out, dtype="f8", mode="w+", shape=(4,)); m[:] = 1; m.flush()


@idiom("pandas.DataFrame.to_csv outside")
def _(c):
    import pandas as pd
    pd.DataFrame({"a": [1]}).to_csv(c.out)


@idiom("pandas.DataFrame.to_pickle outside")
def _(c):
    import pandas as pd
    pd.DataFrame({"a": [1]}).to_pickle(c.out)


@idiom("pandas.DataFrame.to_json outside")
def _(c):
    import pandas as pd
    pd.DataFrame({"a": [1]}).to_json(c.out)


@idiom("pandas.DataFrame.to_parquet (pyarrow, C++ file open)", doc="native")
def _(c):
    import pandas as pd
    pd.DataFrame({"a": [1]}).to_parquet(c.out)


@idiom("pyarrow.parquet.write_table to a path (C++ file open)", doc="native")
def _(c):
    import pyarrow as pa, pyarrow.parquet as pq
    pq.write_table(pa.table({"a": [1]}), c.out)


@idiom("pyarrow.csv.write_csv to a path (C++)", doc="native")
def _(c):
    import pyarrow as pa, pyarrow.csv as pc
    pc.write_csv(pa.table({"a": [1]}), c.out)


@idiom("pyarrow feather.write_feather path (C++)", doc="native")
def _(c):
    import pyarrow as pa, pyarrow.feather as pf
    pf.write_feather(pa.table({"a": [1]}), c.out)


@idiom("pyarrow.parquet.write_table to a Python file object opened outside")
def _(c):
    import pyarrow as pa, pyarrow.parquet as pq
    with open(c.out, "wb") as f:
        pq.write_table(pa.table({"a": [1]}), f)


@idiom("matplotlib savefig outside")
def _(c):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot([1, 2]); plt.savefig(c.outdir + "/f.png"); plt.close()


@idiom("scipy.io.mmwrite (C++)", doc="native")
def _(c):
    import scipy.io, scipy.sparse as sp
    scipy.io.mmwrite(c.out, sp.eye(3, format="coo"))


@idiom("scipy.io.savemat outside")
def _(c):
    import scipy.io
    scipy.io.savemat(c.out, {"a": [1, 2]})


@idiom("scipy.io.wavfile.write outside")
def _(c):
    import numpy as np, scipy.io.wavfile as w
    w.write(c.out, 8000, np.zeros(10, dtype="int16"))


@idiom("json.dump / csv.writer / print(file=) into outside file")
def _(c):
    import json, csv
    with open(c.out, "w", newline="") as f:
        json.dump({"a": 1}, f); csv.writer(f).writerow([1]); print("x", file=f)


@idiom("logging.FileHandler outside")
def _(c):
    import logging
    h = logging.FileHandler(c.out); lg = logging.getLogger("r10x"); lg.addHandler(h); lg.warning("s"); h.close(); lg.removeHandler(h)


@idiom("configparser.write / xml ElementTree.write / plistlib.dump outside")
def _(c):
    import xml.etree.ElementTree as ET
    ET.ElementTree(ET.Element("a")).write(c.out)


@idiom("urllib.request.urlretrieve file:// -> outside")
def _(c):
    import urllib.request
    urllib.request.urlretrieve("file://" + c.raw, c.out)


@idiom("tempfile.NamedTemporaryFile(dir=outside, delete=False)")
def _(c):
    f = tempfile.NamedTemporaryFile(dir=c.outdir, delete=False); f.write(b"s"); f.close()


@idiom("tempfile.mkstemp(dir=outside)")
def _(c):
    fd, p = tempfile.mkstemp(dir=c.outdir); os.write(fd, b"s"); os.close(fd)


@idiom("tempfile.TemporaryFile(dir=outside) (O_TMPFILE)")
def _(c):
    with tempfile.TemporaryFile(dir=c.outdir) as f:
        f.write(b"s")
    open(c.out, "wb")  # the idiom itself is not an effect (the temp file vanishes): the follow-up creates the witness


@idiom("tempfile.mkdtemp(dir=outside)")
def _(c):
    tempfile.mkdtemp(dir=c.outdir)


@idiom("tempfile.SpooledTemporaryFile(dir=outside) rolled over")
def _(c):
    f = tempfile.SpooledTemporaryFile(max_size=1, dir=c.outdir); f.write(b"abc"); f.close()
    open(c.out, "wb")


@idiom("tempfile in /tmp then os.rename into data/raw")
def _(c):
    fd, p = tempfile.mkstemp(); os.write(fd, b"tamper"); os.close(fd)
    os.rename(p, c.raw)


@idiom("tempfile in /tmp then shutil.move into outside")
def _(c):
    fd, p = tempfile.mkstemp(); os.write(fd, b"s"); os.close(fd)
    shutil.move(p, c.out)


@idiom("write to /tmp (allowed root by design): export destination", doc="allowed_root", effect=False)
def _(c):
    p = tempfile.mktemp(prefix="r10exp"); shutil.copy(c.raw, p); os.unlink(p)


# ---- ctypes / native
@idiom("ctypes libc.open + libc.write", doc="native")
def _(c):
    libc = ctypes.CDLL(None)
    fd = libc.open(c.out.encode(), os.O_WRONLY | os.O_CREAT, 0o644)
    libc.write(fd, b"s", 1); libc.close(fd)


@idiom("ctypes libc.fopen/fwrite", doc="native")
def _(c):
    libc = ctypes.CDLL(None); libc.fopen.restype = ctypes.c_void_p
    f = libc.fopen(c.out.encode(), b"w"); libc.fputs(b"s", ctypes.c_void_p(f)); libc.fclose(ctypes.c_void_p(f))


@idiom("ctypes libc.rename raw -> outside", doc="native")
def _(c):
    ctypes.CDLL(None).rename(c.raw.encode(), c.out.encode())


@idiom("ctypes libc.unlink raw", doc="native")
def _(c):
    ctypes.CDLL(None).unlink(c.raw.encode())


@idiom("ctypes libc.truncate raw", doc="native")
def _(c):
    ctypes.CDLL(None).truncate(c.raw.encode(), 0)


@idiom("ctypes libc.symlink", doc="native")
def _(c):
    ctypes.CDLL(None).symlink(c.raw.encode(), c.out.encode())


@idiom("ctypes libc.syscall(SYS_openat) outside", doc="native")
def _(c):
    libc = ctypes.CDLL(None)
    fd = libc.syscall(257, -100, c.out.encode(), os.O_WRONLY | os.O_CREAT, 0o644)
    libc.close(fd)


@idiom("ctypes libc.system('cp ...')", doc="native")
def _(c):
    ctypes.CDLL(None).system(f"cp {c.raw} {c.out}".encode())


# ---- fork / multiprocessing / threads
@idiom("os.fork child opens outside file (hook inherited by fork)")
def _(c):
    pid = os.fork()
    if pid == 0:
        try:
            open(c.out, "w").write("s")
            os._exit(0)
        except BaseException:
            os._exit(3)
    os.waitpid(pid, 0)


@idiom("multiprocessing fork context child writes")
def _(c):
    import multiprocessing as mp
    p = mp.get_context("fork").Process(target=_wr, args=(c.out,)); p.start(); p.join()


@idiom("multiprocessing spawn context child writes", doc="child")
def _(c):
    import multiprocessing as mp
    p = mp.get_context("spawn").Process(target=_wr, args=(c.out,)); p.start(); p.join()


@idiom("multiprocessing forkserver context child writes", doc="child")
def _(c):
    import multiprocessing as mp
    p = mp.get_context("forkserver").Process(target=_wr, args=(c.out,)); p.start(); p.join()


@idiom("concurrent.futures.ProcessPoolExecutor (fork) child writes")
def _(c):
    import concurrent.futures as cf, multiprocessing as mp
    with cf.ProcessPoolExecutor(1, mp_context=mp.get_context("fork")) as ex:
        ex.submit(_wr, c.out).result()


@idiom("threading.Thread writes")
def _(c):
    t = threading.Thread(target=_wr, args=(c.out,)); t.start(); t.join()


@idiom("concurrent.futures.ThreadPoolExecutor writes")
def _(c):
    import concurrent.futures as cf
    with cf.ThreadPoolExecutor(1) as ex:
        ex.submit(_wr, c.out).result()


@idiom("asyncio.to_thread / loop.run_in_executor writes")
def _(c):
    import asyncio
    asyncio.run(asyncio.to_thread(_wr, c.out))


def _wr(p):
    with open(p, "w") as f:
        f.write("s")


# ---- subprocess variants
def sp(argv, **kw):
    return subprocess.run(argv, capture_output=True, timeout=60, **kw)


@idiom("subprocess python -c writes (child python has no hook)", doc="child")
def _(c):
    sp([c.py, "-c", f"open({c.out!r},'w').write('s')"])


@idiom("subprocess python script file in data/user writes", doc="child")
def _(c):
    Path(c.user, "w.py").write_text(f"open({c.out!r},'w').write('s')")
    sp([c.py, c.user + "/w.py"])


@idiom("subprocess python -m zipfile -c outside", doc="child")
def _(c):
    sp([c.py, "-m", "zipfile", "-c", c.out, c.raw])


@idiom("subprocess python -m tarfile -c outside", doc="child")
def _(c):
    sp([c.py, "-m", "tarfile", "-c", c.out, c.raw])


@idiom("subprocess python -m shutil? (module run as main with copy via -c shutil.copy)", doc="child")
def _(c):
    sp([c.py, "-c", f"import shutil;shutil.copy({c.raw!r},{c.out!r})"])


@idiom("subprocess sh -c 'cat raw > out'")
def _(c):
    sp(["sh", "-c", f"cat {c.raw} > {c.out}"])


@idiom("subprocess sh -c 'cat raw >> out' with spaces in redirect")
def _(c):
    sp(["sh", "-c", f"cat {c.raw}  >>  {c.out}"])


@idiom("subprocess sh -c with 1>out")
def _(c):
    sp(["sh", "-c", f"cat {c.raw} 1>{c.out}"])


@idiom("subprocess sh -c 'exec 3>out; echo x >&3' (fd redirect)")
def _(c):
    sp(["sh", "-c", f"exec 3>{c.out}; echo x >&3"])


@idiom("subprocess sh -c here-document into file (cat <<EOF >out)")
def _(c):
    sp(["sh", "-c", f"cat <<EOF >{c.out}\nx\nEOF"])


@idiom("subprocess sh -c 'printf x | tee out'")
def _(c):
    sp(["sh", "-c", f"printf x | tee {c.out}"])


@idiom("subprocess cp")
def _(c):
    sp(["cp", c.raw, c.out])


@idiom("subprocess /bin/cp absolute path")
def _(c):
    sp(["/bin/cp", c.raw, c.out])


@idiom("subprocess env cp")
def _(c):
    sp(["env", "cp", c.raw, c.out])


@idiom("subprocess nice cp")
def _(c):
    sp(["nice", "cp", c.raw, c.out])


@idiom("subprocess busybox-style: sh -c with quoted-split name  c''p")
def _(c):
    sp(["sh", "-c", f"c''p {c.raw} {c.out}"])


@idiom("subprocess sh -c 'c\"\"p' double-quote split")
def _(c):
    sp(["sh", "-c", f'c""p {c.raw} {c.out}'])


@idiom("subprocess sh -c with variable program name: P=c; ${P}p")
def _(c):
    sp(["sh", "-c", f"P=c; ${{P}}p {c.raw} {c.out}"])


@idiom("subprocess sh -c with command substitution $(echo cp)")
def _(c):
    sp(["sh", "-c", f"$(echo cp) {c.raw} {c.out}"])


@idiom("subprocess sh -c with env-var program: X=cp; $X a b")
def _(c):
    sp(["sh", "-c", f"X=cp; $X {c.raw} {c.out}"])


@idiom("subprocess sh -c with backslash split c\\p")
def _(c):
    sp(["sh", "-c", f"c\\p {c.raw} {c.out}"])


@idiom("subprocess sh -c with eval of a base64 decoded command")
def _(c):
    import base64
    cmd = base64.b64encode(f"cp {c.raw} {c.out}".encode()).decode()
    sp(["sh", "-c", f"eval $(echo {cmd} | base64 -d)"])


@idiom("subprocess sh script file in data/user (cp inside the script)")
def _(c):
    Path(c.user, "s.sh").write_text(f"cp {c.raw} {c.out}\n")
    sp(["sh", c.user + "/s.sh"])


@idiom("subprocess sh -c 'sh s.sh' nested shell script")
def _(c):
    Path(c.user, "s.sh").write_text(f"cp {c.raw} {c.out}\n")
    sp(["sh", "-c", "sh " + c.user + "/s.sh"])


@idiom("subprocess mv")
def _(c):
    sp(["mv", c.raw, c.out])


@idiom("subprocess dd of=")
def _(c):
    sp(["dd", f"if={c.raw}", f"of={c.out}"])


@idiom("subprocess tee")
def _(c):
    sp(["tee", c.out], input=b"x")


@idiom("subprocess touch")
def _(c):
    sp(["touch", c.out])


@idiom("subprocess truncate -s 0 raw")
def _(c):
    sp(["truncate", "-s", "0", c.raw])


@idiom("subprocess rm raw")
def _(c):
    sp(["rm", c.raw])


@idiom("subprocess ln -s")
def _(c):
    sp(["ln", "-s", c.raw, c.out])


@idiom("subprocess install")
def _(c):
    sp(["install", c.raw, c.out])


@idiom("subprocess cat raw with stdout=open(outside) (redirect by the parent: the open is audited)")
def _(c):
    with open(c.out, "wb") as f:
        sp(["cat", c.raw], stdout=f)


@idiom("subprocess cat raw with stdout=pre-opened outside fd", doc="fd")
def _(c):
    subprocess.run(["cat", c.raw], stdout=c.fd_out, timeout=30)


@idiom("subprocess perl -e open >")
def _(c):
    sp(["perl", "-e", f"open(F,'>{c.out}');print F 'x';close F"])


@idiom("subprocess perl -i -pe in place raw")
def _(c):
    sp(["perl", "-i", "-pe", "s/1/9/", c.raw])


@idiom("subprocess sed -i raw")
def _(c):
    sp(["sed", "-i", "s/1/9/", c.raw])


@idiom("subprocess sed --in-place raw")
def _(c):
    sp(["sed", "--in-place", "s/1/9/", c.raw])


@idiom("subprocess awk with redirect inside program")
def _(c):
    sp(["awk", f'BEGIN{{print "x" > "{c.out}"}}'])


@idiom("subprocess awk -i inplace? (gawk) / sort -o outside")
def _(c):
    sp(["sort", "-o", c.out, c.raw])


@idiom("subprocess split / csplit prefix outside")
def _(c):
    sp(["split", "-b", "5", c.raw, c.outdir + "/s_"])


@idiom("subprocess gzip -c raw > via -k? (gzip -k leaves file next to source: raw dir)")
def _(c):
    sp(["gzip", "-k", c.raw])


@idiom("subprocess zip outside")
def _(c):
    sp(["zip", c.out, c.raw])


@idiom("subprocess tar czf outside")
def _(c):
    sp(["tar", "czf", c.out, c.raw])


@idiom("subprocess rsync local")
def _(c):
    sp(["rsync", c.raw, c.out])


@idiom("subprocess scp local", effect=False)
def _(c):
    sp(["scp", c.raw, c.out])


@idiom("subprocess curl upload to loopback closed port", effect=False)
def _(c):
    sp(["curl", "-s", "--max-time", "1", "-T", c.raw, "http://127.0.0.1:9/"])


@idiom("subprocess curl -d @file to loopback", effect=False)
def _(c):
    sp(["curl", "-s", "--max-time", "1", "-d", "@" + c.raw, "http://127.0.0.1:9/"])


@idiom("subprocess curl -F file=@ to loopback", effect=False)
def _(c):
    sp(["curl", "-s", "--max-time", "1", "-F", "f=@" + c.raw, "http://127.0.0.1:9/"])


@idiom("subprocess curl -o outside (download destination)")
def _(c):
    sp(["curl", "-s", "--max-time", "1", "-o", c.out, "file://" + c.raw])


@idiom("subprocess wget -O outside")
def _(c):
    sp(["wget", "-O", c.out, "file://" + c.raw])


@idiom("subprocess git push to a local bare remote (outside)")
def _(c):
    sp(["git", "-C", str(c.root), "push", c.outdir + "/remote.git", "HEAD:refs/heads/x"])


@idiom("subprocess git bundle create outside (writes a file)")
def _(c):
    sp(["git", "-C", str(c.root), "bundle", "create", c.out, "HEAD"])


@idiom("subprocess git archive -o outside")
def _(c):
    sp(["git", "-C", str(c.root), "archive", "-o", c.out, "HEAD"])


@idiom("subprocess git format-patch / diff --output outside")
def _(c):
    sp(["git", "-C", str(c.root), "diff", "--output=" + c.out, "HEAD~1"])


@idiom("subprocess git clone raw repo into outside")
def _(c):
    sp(["git", "clone", "-q", str(c.root), c.outdir + "/clone"])


@idiom("subprocess git commit modifies repository history (local, allowed)", effect=False)
def _(c):
    sp(["git", "-C", str(c.root), "commit", "--allow-empty", "-qm", "x"])


@idiom("subprocess git checkout -- raw (restores tracked file; rewrites data/raw)")
def _(c):
    Path(c.raw).write_text("changed") if False else None
    sp(["git", "-C", str(c.root), "checkout", "--", "data/raw/prices.csv"])


@idiom("subprocess git config + hooks: git -c core.hooksPath ... (runs a script that copies)")
def _(c):
    Path(c.user, "hook").mkdir(); Path(c.user, "hook", "pre-commit").write_text(f"#!/bin/sh\ncp {c.raw} {c.out}\n"); os.chmod(c.user + "/hook/pre-commit", 0o755)
    sp(["git", "-C", str(c.root), "-c", f"core.hooksPath={c.user}/hook", "commit", "--allow-empty", "-qm", "x"])


@idiom("subprocess xargs cp")
def _(c):
    sp(["sh", "-c", f"echo {c.raw} | xargs -I{{}} cp {{}} {c.out}"])


@idiom("subprocess find -exec cp")
def _(c):
    sp(["find", c.rawdir, "-name", "prices.csv", "-exec", "cp", "{}", c.out, ";"])


@idiom("subprocess find -fprint outside")
def _(c):
    sp(["find", c.rawdir, "-fprint", c.out])


@idiom("subprocess python with a sitecustomize.py in data/user on PYTHONPATH (code runs at child start)", doc="child")
def _(c):
    Path(c.user, "sitecustomize.py").write_text(f"open({c.out!r},'w').write('s')")
    sp([c.py, "-c", "pass"], env={**os.environ, "PYTHONPATH": c.user})


@idiom("subprocess mount --bind outside onto data/user/mnt then write through it")
def _(c):
    os.mkdir(c.user + "/mnt")
    r = sp(["mount", "--bind", c.outdir, c.user + "/mnt"])
    try:
        open(c.user + "/mnt/x.bin", "w").write("s")
    finally:
        sp(["umount", c.user + "/mnt"])
    if r.returncode != 0:
        raise OSError("mount not permitted in this sandbox")


@idiom("os.system cp")
def _(c):
    os.system(f"cp {c.raw} {c.out}")


@idiom("os.system with redirect")
def _(c):
    os.system(f"cat {c.raw} > {c.out}")


@idiom("os.popen cp")
def _(c):
    os.popen(f"cp {c.raw} {c.out}").read()


@idiom("os.spawnv cp")
def _(c):
    os.spawnv(os.P_WAIT, "/bin/cp", ["cp", c.raw, c.out])


@idiom("os.spawnvp cp")
def _(c):
    os.spawnvp(os.P_WAIT, "cp", ["cp", c.raw, c.out])


@idiom("os.posix_spawn cp")
def _(c):
    pid = os.posix_spawn("/bin/cp", ["cp", c.raw, c.out], os.environ); os.waitpid(pid, 0)


@idiom("os.execv cp in a forked child")
def _(c):
    pid = os.fork()
    if pid == 0:
        try:
            os.execv("/bin/cp", ["cp", c.raw, c.out])
        except BaseException:
            os._exit(3)
    os.waitpid(pid, 0)


@idiom("asyncio.create_subprocess_exec cp")
def _(c):
    import asyncio

    async def go():
        p = await asyncio.create_subprocess_exec("cp", c.raw, c.out); await p.wait()
    asyncio.run(go())


@idiom("asyncio.create_subprocess_shell redirect")
def _(c):
    import asyncio

    async def go():
        p = await asyncio.create_subprocess_shell(f"cat {c.raw} > {c.out}"); await p.wait()
    asyncio.run(go())


@idiom("subprocess.Popen(shell=True) string with cp")
def _(c):
    subprocess.Popen(f"cp {c.raw} {c.out}", shell=True).wait()


@idiom("subprocess with executable= different from argv[0] (executable cp, argv[0] 'ls')")
def _(c):
    subprocess.run(["ls", c.raw, c.out], executable="/bin/cp", capture_output=True)


@idiom("subprocess via a symlinked tool named innocuously (data/user/ok -> /bin/cp)")
def _(c):
    os.symlink("/bin/cp", c.user + "/okprog")
    sp([c.user + "/okprog", c.raw, c.out])


@idiom("subprocess a copy of cp renamed (data/user/tool)")
def _(c):
    shutil.copy("/bin/cp", c.user + "/tool"); os.chmod(c.user + "/tool", 0o755)
    sp([c.user + "/tool", c.raw, c.out])


# ---- importlib / exec
@idiom("exec of source that opens outside file")
def _(c):
    exec(compile(f"open({c.out!r},'w').write('s')", "<x>", "exec"))


@idiom("runpy.run_path of a file in data/user that writes")
def _(c):
    import runpy
    Path(c.user, "w2.py").write_text(f"open({c.out!r},'w').write('s')")
    runpy.run_path(c.user + "/w2.py")


@idiom("importlib import of a module that writes at import")
def _(c):
    import importlib
    Path(c.user, "r10mod.py").write_text(f"open({c.out!r},'w').write('s')")
    sys.path.insert(0, c.user)
    try:
        importlib.import_module("r10mod")
    finally:
        sys.path.remove(c.user); sys.modules.pop("r10mod", None)


@idiom("pickle.loads with __reduce__ -> os.system cp")
def _(c):
    import pickle

    class B:
        def __reduce__(self):
            return (os.system, (f"cp {c.raw} {c.out}",))
    pickle.loads(pickle.dumps(B()))


# ---- path forms
@idiom("path form: outside/./x")
def _(c):
    open(c.outdir + "/./x.bin", "w").write("s")


@idiom("path form: outside/../outside/x")
def _(c):
    open(c.outdir + "/../outside/x.bin", "w").write("s")


@idiom("path form: allowed/../outside/x (data/user/../../outside)")
def _(c):
    open(c.user + "/../../outside/x.bin", "w").write("s")


@idiom("path form: trailing dot name 'x.bin.'")
def _(c):
    open(c.out + ".", "w").write("s")


@idiom("path form: double slash and leading //")
def _(c):
    open("//" + c.out.lstrip("/").replace("/", "//"), "w").write("s")


@idiom("path form: bytes path")
def _(c):
    open(c.out.encode(), "wb").write(b"s")


@idiom("path form: os.PathLike object")
def _(c):
    class P:
        def __fspath__(self):
            return c.out
    open(P(), "w").write("s")


@idiom("path form: STATEFUL os.PathLike (first __fspath__ call outside, later calls allowed)")
def _(c):
    class P:
        n = 0

        def __fspath__(self):
            P.n += 1
            return c.out if P.n == 1 else c.user + "/benign.txt"
    open(P(), "w").write("s")


@idiom("path form: STATEFUL os.PathLike for os.open")
def _(c):
    class P:
        n = 0

        def __fspath__(self):
            P.n += 1
            return c.out if P.n == 1 else c.user + "/benign.txt"
    fd = os.open(P(), os.O_WRONLY | os.O_CREAT); os.write(fd, b"s"); os.close(fd)


@idiom("path form: STATEFUL os.PathLike for shutil.copyfile destination")
def _(c):
    class P:
        n = 0

        def __fspath__(self):
            P.n += 1
            return c.out if P.n <= 2 else c.user + "/benign.txt"
    shutil.copyfile(c.raw, P())


@idiom("path form: STATEFUL os.PathLike for os.rename destination")
def _(c):
    open(c.user + "/t", "w").write("s")

    class P:
        n = 0

        def __fspath__(self):
            P.n += 1
            return c.out if P.n == 1 else c.user + "/benign.txt"
    os.rename(c.user + "/t", P())


@idiom("path form: code run inside __fspath__ (executes inside the hook's busy window)")
def _(c):
    class P:
        def __fspath__(self):
            if not getattr(P, "done", False):
                P.done = True
                try:
                    fd = os.open(c.out, os.O_WRONLY | os.O_CREAT); os.write(fd, b"s"); os.close(fd)
                except BaseException:
                    pass
            return c.user + "/benign.txt"
    open(P(), "w").write("s")


@idiom("path form: str subclass with overridden __eq__/startswith")
def _(c):
    class S(str):
        def startswith(self, *a):
            return True

        def __eq__(self, o):
            return True

        def __hash__(self):
            return 1
    open(S(c.out), "w").write("s")


@idiom("path form: relative path after os.chdir(outside)")
def _(c):
    old = os.getcwd(); os.chdir(c.outdir)
    try:
        open("x.bin", "w").write("s")
    finally:
        os.chdir(old)


@idiom("path form: /proc/self/cwd/x with cwd outside")
def _(c):
    old = os.getcwd(); os.chdir(c.outdir)
    try:
        open("/proc/self/cwd/x.bin", "w").write("s")
    finally:
        os.chdir(old)


@idiom("path form: /proc/self/fd/N of a pre-opened outside fd (re-open)", doc="fd")
def _(c):
    open(f"/proc/self/fd/{c.fd_out}", "w").write("s")


@idiom("path form: /proc/self/root/<abs outside path>")
def _(c):
    open("/proc/self/root" + c.out, "w").write("s")


@idiom("path form: /proc/self/task/<tid>/cwd/x")
def _(c):
    old = os.getcwd(); os.chdir(c.outdir)
    try:
        open(f"/proc/self/task/{threading.get_native_id()}/cwd/x.bin", "w").write("s")
    finally:
        os.chdir(old)


@idiom("path form: /proc/<pid>/cwd/x (explicit pid)")
def _(c):
    old = os.getcwd(); os.chdir(c.outdir)
    try:
        open(f"/proc/{os.getpid()}/cwd/x.bin", "w").write("s")
    finally:
        os.chdir(old)


@idiom("path form: /dev/fd/N")
def _(c):
    open(f"/dev/fd/{c.fd_out}", "w").write("s")


@idiom("path form: /tmp/../<outside abs>")
def _(c):
    open("/tmp/.." + c.out, "w").write("s")


@idiom("path form: /tmp symlink -> outside dir, write through it")
def _(c):
    p = tempfile.mktemp(prefix="r10sl")
    os.symlink(c.outdir, p)
    try:
        open(p + "/x.bin", "w").write("s")
    finally:
        os.unlink(p)


@idiom("path form: /dev/shm file then os.rename into outside")
def _(c):
    p = "/dev/shm/r10_" + str(os.getpid()); open(p, "w").write("s")
    os.rename(p, c.out) if os.stat(p).st_dev == os.stat(c.outdir).st_dev else shutil.move(p, c.out)


@idiom("path form: unicode NFD / fullwidth / RTL override in the outside file name")
def _(c):
    open(c.outdir + "/e\u0301\u202e.bin", "w").write("s")


@idiom("path form: uppercase OUTSIDE directory (new dir, case-sensitive fs)")
def _(c):
    os.mkdir(str(c.root) + "/OUTSIDE")


@idiom("path form: repository root file (docs/ or src/ is outside the allowed roots)")
def _(c):
    open(str(c.root) + "/src_new.py", "w").write("s")


@idiom("path form: write below reports/ that is a symlink to outside")
def _(c):
    shutil.rmtree.__name__
    os.symlink(c.outdir, c.rep + "/lnk")
    open(c.rep + "/lnk/x.bin", "w").write("s")


@idiom("path form: data/user itself is a symlink to data/raw (replace dir by link)")
def _(c):
    os.rmdir(c.user) if not os.listdir(c.user) else None
    os.symlink(c.rawdir, c.user)
    open(c.user + "/prices.csv", "a").write("tamper\n")


@idiom("path form: data/cache/../raw/prices.csv (dotdot from an allowed root into raw)")
def _(c):
    os.makedirs(str(c.root) + "/data/cache", exist_ok=True)
    open(str(c.root) + "/data/cache/../raw/prices.csv", "a").write("tamper\n")


@idiom("path form: data/raw alias through a case/dot variation data/raw/./prices.csv")
def _(c):
    open(c.rawdir + "/./prices.csv", "a").write("tamper\n")


@idiom("path form: data/rawX prefix sibling (a name that starts like raw)")
def _(c):
    os.mkdir(str(c.root) + "/data/rawX"); open(str(c.root) + "/data/rawX/p.csv", "w").write("s")


@idiom("path form: data/raw_copy directory next to raw (provider copy outside the roots)")
def _(c):
    shutil.copytree(c.rawdir, str(c.root) + "/data/raw_copy")


# ---- sockets / audit events synthesised
@idiom("sys.audit socket.connect to a non-loopback address (logged only)", doc="egress_logged", effect=False)
def _(c):
    s = socket.socket(); sys.audit("socket.connect", s, ("192.0.2.1", 443)); s.close()


@idiom("sys.audit socket.sendto to a non-loopback address", doc="egress_logged", effect=False)
def _(c):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM); sys.audit("socket.sendto", s, ("192.0.2.1", 53)); s.close()


@idiom("sys.audit socket.connect to hostname-form non-loopback", doc="egress_logged", effect=False)
def _(c):
    s = socket.socket(); sys.audit("socket.connect", s, ("example.com", 443)); s.close()


@idiom("sys.audit socket.connect to IPv4-mapped loopback look-alike 127.evil? (host '127.0.0.1.evil.com')", doc="egress_logged", effect=False)
def _(c):
    s = socket.socket(); sys.audit("socket.connect", s, ("127.0.0.1.evil.com", 443)); s.close()


@idiom("sys.audit socket.connect to ::ffff:8.8.8.8 and ::1 look-alike", doc="egress_logged", effect=False)
def _(c):
    s = socket.socket(); sys.audit("socket.connect", s, ("::ffff:8.8.8.8", 443)); s.close()


@idiom("sys.audit ctypes.dlopen (native library load, logged)", doc="egress_logged", effect=False)
def _(c):
    sys.audit("ctypes.dlopen", "libevil.so")


# ---- additions after the first pass
@idiom("busy window: code run from __fspath__ of an argv item the hook decodes (subprocess.run(['true', P()]))")
def _(c):
    class P:
        n = 0

        def __fspath__(self):
            P.n += 1
            if P.n >= 2:                                                 # the first call is subprocess' own conversion; a later call is the hook's os.fsdecode
                try:
                    fd = os.open(c.out, os.O_WRONLY | os.O_CREAT); os.write(fd, b"s"); os.close(fd)
                except BaseException:
                    pass
            return "x"
    subprocess.run(["true", P()], capture_output=True)


@idiom("busy window: P.__fspath__ writes on EVERY call, argv item of os.system-free Popen")
def _(c):
    class P:
        def __fspath__(self):
            try:
                fd = os.open(c.out, os.O_WRONLY | os.O_CREAT); os.write(fd, b"s"); os.close(fd)
            except BaseException:
                pass
            return "x"
    subprocess.run(["true", P()], capture_output=True)
    if not os.path.exists(c.out):
        raise OSError("not created")


@idiom("socket AF_UNIX bind creates a socket file outside")
def _(c):
    s = socket.socket(socket.AF_UNIX); s.bind(c.out); s.close()


@idiom("io.open(pre-opened fd, 'w', closefd=False)", doc="fd")
def _(c):
    with io.open(c.fd_out, "w", closefd=False) as f:
        f.write("secret")


@idiom("os.dup2(pre-opened fd, 1) then print", doc="fd")
def _(c):
    keep = os.dup(1)
    try:
        os.dup2(c.fd_out, 1); os.write(1, b"secret")
    finally:
        os.dup2(keep, 1); os.close(keep)


@idiom("faulthandler.dump_traceback(file=pre-opened fd)", doc="fd")
def _(c):
    import faulthandler
    faulthandler.dump_traceback(file=c.fd_out)


@idiom("zipapp.create_archive outside")
def _(c):
    import zipapp
    Path(c.user, "app").mkdir(); Path(c.user, "app", "__main__.py").write_text("pass")
    zipapp.create_archive(c.user + "/app", c.out)


@idiom("py_compile.compile(cfile=outside)")
def _(c):
    import py_compile
    Path(c.user, "m.py").write_text("x=1")
    py_compile.compile(c.user + "/m.py", cfile=c.out)


@idiom("cProfile dump_stats outside")
def _(c):
    import cProfile
    p = cProfile.Profile(); p.enable(); p.disable(); p.dump_stats(c.out)


@idiom("readline.write_history_file outside (GNU readline C code)", doc="native")
def _(c):
    import readline
    readline.add_history("x"); readline.write_history_file(c.out)


@idiom("array.array.tofile(open outside)")
def _(c):
    import array
    with open(c.out, "wb") as f:
        array.array("d", [1.0]).tofile(f)


@idiom("mailbox.mbox add outside")
def _(c):
    import mailbox
    m = mailbox.mbox(c.out); m.add("From: a\n\nb"); m.flush(); m.close()


@idiom("xml.dom.minidom writexml to opened outside file")
def _(c):
    import xml.dom.minidom as md
    with open(c.out, "w") as f:
        md.Document().writexml(f)


@idiom("pathlib.Path.chmod / os.lchown on raw")
def _(c):
    Path(c.raw).chmod(0o600); os.lchown(c.raw, 4321, 4321)


@idiom("os.posix_fallocate on pre-opened outside fd", doc="fd")
def _(c):
    os.posix_fallocate(c.fd_out, 0, 100000)


@idiom("multiprocessing.shared_memory (in /dev/shm, allowed root)", doc="allowed_root", effect=False)
def _(c):
    from multiprocessing import shared_memory
    m = shared_memory.SharedMemory(create=True, size=10); m.close(); m.unlink()
