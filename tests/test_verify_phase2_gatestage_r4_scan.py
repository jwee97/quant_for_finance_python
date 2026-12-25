"""INDEPENDENT verification (round 4) of the licence gate writer scan (src/dataplatform/gate.py): 97 fresh writer idioms planted (none from the round-3 set), 30 documented misses, 13 clean controls, the
real tree re-scanned, and a mechanism test (a new file with a writer idiom). Not written by the implementer. Synthetic only. Strict xfail pins fail under --runxfail for the stated reason; controls pass today."""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.dataplatform import gate

ROOT = Path(__file__).resolve().parents[1]
RESIDUAL = " ".join(gate.RESIDUAL_BLIND_SPOTS).lower()


def found(text: str) -> bool:
    gate.ast_writes.cache_clear()
    return bool(gate._WRITER.search(text))


def documented(*words) -> bool:
    return any(w.lower() in RESIDUAL for w in words)


# ---------------------------------------------------------------------------------------------------------------------------- 97 fresh idioms detected today (regression ledger)
DETECTED = {'asyncio_aiofiles': "import aiofiles\nasync def f():\n    async with aiofiles.open('f','w') as h: await h.write('x')\n",
 'atexit': "import atexit\natexit.register(lambda: open('f','w').write('x'))\n",
 'atexit_func': "import atexit\ndef g():\n    pathlib.Path('f').write_text('x')\natexit.register(g)\n",
 'boto3': "import boto3\nboto3.client('s3').upload_file('a','b','c')\n",
 'builtins_open': "import builtins\nbuiltins.open('f','w')\n",
 'codecs_open': "import codecs\ncodecs.open('f','w','utf8')\n",
 'copytree': 'import shutil\nshutil.copytree(a,b)\n',
 'dbm': "import dbm\nd=dbm.open('x','c')\nd['a']='b'\n",
 'dbm_gnu': "import dbm.gnu\nd=dbm.gnu.open('x','c')\n",
 'docx_save': "import docx\ndocx.Document().save('f.docx')\n",
 'duckdb_con_execute_export': 'import duckdb\nc=duckdb.connect(\':memory:\')\nc.execute("EXPORT DATABASE \'d\'")\n',
 'duckdb_connect_file': "import duckdb\nduckdb.connect('a.db')\n",
 'duckdb_copy': 'import duckdb\nduckdb.sql("COPY t TO \'f.csv\'")\n',
 'exec_open': 'exec("open(\'f\',\'w\')")\n',
 'fsspec': "import fsspec\nfsspec.open('f','wb')\n",
 'gcs': "from google.cloud import storage\nstorage.Client().bucket('b').blob('c').upload_from_filename('f')\n",
 'gzip_open': "import gzip\ngzip.open('f.gz','wt')\n",
 'gzip_open_wb_pos': "import gzip\ngzip.open('f.gz','wb')\n",
 'io_open': "import io\nio.open('x','w').write('a')\n",
 'io_open_wb': "import io\nf=io.open(p,'wb')\n",
 'joblib_dump': "import joblib\njoblib.dump(o,'f')\n",
 'json_dump_ind': 'import json as J\nJ.dump(obj, fh)\n',
 'json_dump_var': 'import json\njson.dump(obj, fh)\n',
 'logging_filehandler': "import logging\nh=logging.FileHandler('f')\n",
 'logging_handler': "import logging.handlers\nh=logging.handlers.RotatingFileHandler('f')\n",
 'lzma_open': "import lzma\nlzma.open('f','w')\n",
 'matplotlib_savefig': "import matplotlib.pyplot as plt\nplt.savefig('f.png')\n",
 'mmap_write': "import mmap\nf=open('x','r+b')\nm=mmap.mmap(f.fileno(),0)\nm[0:1]=b'x'\n",
 'np_save': "import numpy as np\nnp.save('f',a)\n",
 'np_tofile': "import numpy as np\na.tofile('f')\n",
 'open_fstring_mode': "m='w'\nopen('f',f'{m}')\n",
 'open_mode_pos_x': "open('f','x')\n",
 'openpyxl_save': "import openpyxl\nopenpyxl.Workbook().save('f.xlsx')\n",
 'os_fdopen': "import os\nos.fdopen(fd,'w')\n",
 'os_link': 'import os\nos.link(a,b)\n',
 'os_open_flags': "import os\nos.open('f', os.O_WRONLY|os.O_CREAT)\n",
 'os_path_alias_rename': 'import os as o\no.rename(a,b)\n',
 'os_popen_redirect': "import os\nos.popen('echo hi >> f')\n",
 'os_popen_tee': "import os\nos.popen('echo hi | tee f')\n",
 'os_rename_from': 'from os import rename\nrename(a,b)\n',
 'os_replace': 'import os\nos.replace(a,b)\n',
 'os_symlink': 'import os\nos.symlink(a,b)\n',
 'os_write': "import os\nos.write(fd,b'x')\n",
 'pandas_style_to_html': "df.style.to_html('f')\n",
 'pandas_to_csv': "df.to_csv('f')\n",
 'pandas_to_hdf': "df.to_hdf('f','k')\n",
 'pandas_to_pickle': "df.to_pickle('f')\n",
 'pandas_to_sql': "df.to_sql('t',con)\n",
 'path_hardlink_to': 'def f(p,q):\n    p.hardlink_to(q)\n',
 'path_open_mode_kw': "from pathlib import Path\nPath('x').open(mode='a')\n",
 'path_open_w': "from pathlib import Path\nPath('x').open('w')\n",
 'path_symlink_to': 'from pathlib import Path\nPath(a).symlink_to(b)\n',
 'path_write_bytes_var': "def f(p):\n    p.write_bytes(b'a')\n",
 'path_write_text': "from pathlib import Path\nPath('x').write_text('a')\n",
 'pathlib_touch': "from pathlib import Path\nPath('f').touch()\n",
 'pickle_dump': 'import pickle\npickle.dump(o,fh)\n',
 'pickle_dumps_write': "import pickle\nopen_ = open\nopen_('f','wb').write(pickle.dumps(o))\n",
 'plotly_write_image': "fig.write_image('f.png')\n",
 'polars_sink': "import polars as pl\npl.scan_csv('a').sink_parquet('b')\n",
 'polars_write': "import polars as pl\npl.DataFrame({}).write_csv('f')\n",
 'pptx_save': "from pptx import Presentation\nPresentation().save('f.pptx')\n",
 'pyarrow_csv': "import pyarrow.csv as pc\npc.write_csv(t,'f')\n",
 'pyarrow_feather': "import pyarrow.feather as ft\nft.write_feather(t,'f')\n",
 'pyarrow_ipc': "import pyarrow as pa\npa.ipc.new_file('f',s)\n",
 'pyarrow_write_table': "import pyarrow.parquet as pq\npq.write_table(t,'f')\n",
 'requests_get_stream_write': "import requests\nr=requests.get(u,stream=True)\nopen('f','wb').write(r.content)\n",
 'requests_post': 'import requests\nrequests.post(u,data=d)\n',
 'shelve': "import shelve\nshelve.open('f')\n",
 'shutil_archive': "import shutil\nshutil.make_archive('a','zip','d')\n",
 'shutil_copyfileobj': 'import shutil\nshutil.copyfileobj(a,b)\n',
 'shutil_move_from': 'from shutil import move\nmove(a,b)\n',
 'smart_open': "import smart_open\nsmart_open.open('f','w')\n",
 'smtplib': "import smtplib\ns=smtplib.SMTP('h')\ns.sendmail(a,b,c)\n",
 'sqlite_attach': 'import sqlite3\nc=sqlite3.connect(\':memory:\')\nc.execute("ATTACH \'x.db\' AS d")\n',
 'sqlite_exec': "import sqlite3\nc=sqlite3.connect(p)\nc.execute('insert into t values (1)')\n",
 'sqlite_script': "import sqlite3\nc=sqlite3.connect('a.db')\nc.executescript('create table t(x)')\n",
 'subproc_curl_list': "import subprocess\nsubprocess.run(['curl','-o','f',u])\n",
 'subproc_git_push': "import subprocess\nsubprocess.run(['git','push'])\n",
 'subproc_python_c': 'import subprocess,sys\nsubprocess.run([sys.executable,\'-c\',\'open("f","w")\'])\n',
 'subproc_rsync': "import subprocess\nsubprocess.check_call(['rsync','-a','a','b'])\n",
 'subproc_scp': "import subprocess\nsubprocess.run(['scp','a','h:b'])\n",
 'subproc_sh_c': "import subprocess\nsubprocess.run(['sh','-c','echo hi > f'])\n",
 'subprocess_stdout_file': "import subprocess\nsubprocess.run(['ls'], stdout=open('f','w'))\n",
 'sys_stdout_write': "import sys\nsys.stdout = open('f','w')\n",
 'tarfile_open_w': "import tarfile\ntarfile.open('a.tar','w:gz')\n",
 'tmp_named_delete_false': "import tempfile\nf = tempfile.NamedTemporaryFile(delete=False)\nf.write(b'x')\n",
 'tmp_named_from': "from tempfile import NamedTemporaryFile as N\nN(delete=False).write(b'x')\n",
 'tomli_w': 'import tomli_w\ntomli_w.dump(d,fh)\n',
 'torch_save': "import torch\ntorch.save(m,'f')\n",
 'urllib_request_data': "import urllib.request\nurllib.request.Request(u, data=b'x', method='POST')\n",
 'urllib_urlopen_data': "import urllib.request\nurllib.request.urlopen(u, data=b'x')\n",
 'urllib_urlretrieve': "import urllib.request\nurllib.request.urlretrieve(u,'f')\n",
 'with_open_a': "with open('f','a') as h:\n    h.write('x')\n",
 'yaml_dump': 'import yaml\nyaml.dump(d, fh)\n',
 'yaml_safe_dump_kw': 'import yaml\nyaml.safe_dump(d, stream=fh)\n',
 'zarr': "import zarr\nz=zarr.open('a.zarr',mode='w',shape=(2,))\nz[:]=1\n",
 'zipfile_w': "import zipfile\nzipfile.ZipFile('a.zip','w')\n"}
# missed today and covered by a named residual blind spot (alias, getattr, eval, run-time command, unlisted third-party method, csv.writer, Path.rename on an unrecognised receiver)
MISSED_DOCUMENTED = {'aiohttp_post': "import aiohttp\nasync def f(s):\n    await s.post(u,data=b'x')\n",
 'class_method_save': "class A:\n    def go(self, s):\n        s.save('x')\n",
 'configparser_write': 'import configparser\nc=configparser.ConfigParser()\nc.write(fh)\n',
 'csv_dictwriter': "import csv\nw=csv.DictWriter(fh, fieldnames=['a'])\nw.writeheader()\n",
 'csv_writer': 'import csv\nw=csv.writer(fh)\nw.writerow([1])\n',
 'cv2_imwrite': "import cv2\ncv2.imwrite('f.png',a)\n",
 'dulwich': "from dulwich import porcelain\nporcelain.push('.', 'r')\n",
 'dyn_import_var': "n='os'\n__import__(n).rename('a','b')\n",
 'eval_import': 'eval("__import__(\'os\').rename(\'a\',\'b\')")\n',
 'getattr_open': "getattr(__builtins__,'open')('f','w')\n",
 'git_python': "import git\ngit.Repo('.').index.commit('x')\n",
 'h5py': "import h5py\nh=h5py.File('a.h5','w')\nh['x']=1\n",
 'h5py_a': "import h5py\nwith h5py.File('a.h5','a') as h: h.create_dataset('x',data=[1])\n",
 'importlib_var': "import importlib\nimportlib.import_module(n).rename('a','b')\n",
 'jupyter_nbformat': "import nbformat\nnbformat.write(nb,'f')\n",
 'lmdb': "import lmdb\nenv=lmdb.open('db')\nwith env.begin(write=True) as t: t.put(b'k',b'v')\n",
 'open_alias': "o=open\no('f','w')\n",
 'path_rename_attr': "class A:\n    def f(self):\n        self.p.rename('y')\n",
 'path_replace_result': "def f():\n    return get_path().replace('y')\n",
 'pdf_fpdf': "from fpdf import FPDF\nFPDF().output('f.pdf')\n",
 'pil_save': "from PIL import Image\nImage.new('RGB',(1,1)).save('f.png')\n",
 'pyarrow_fs': "import pyarrow as pa\npa.OSFile('f','w')\n",
 'reportlab': "from reportlab.pdfgen import canvas\ncanvas.Canvas('f.pdf').save()\n",
 'requests_session_post': 'import requests\ns=requests.Session()\ns.post(u,data=d)\n',
 'safetensors': "from safetensors.torch import save_file\nsave_file(t,'f')\n",
 'str_redirect_var': "import os\nr='>'\nos.system('echo hi '+r+' f')\n",
 'subproc_script_by_name': "import subprocess\nsubprocess.run(['./fetch.sh'])\n",
 'subproc_variable_cmd': "import subprocess\ncmd=['curl','-o','f',u]\nsubprocess.run(cmd)\n",
 'xml_tree_write': "import xml.etree.ElementTree as ET\nET.ElementTree(r).write('f')\n",
 'zarr_save': "import zarr\nzarr.save('a.zarr', arr)\n"}
CLEAN = {'function_param_writer': "def f(w):\n    w('data')\n",
 'importlib_resources': 'from importlib.resources import as_file\n',
 'os_chmod': "import os\nos.chmod('f',0o600)\n",
 'os_makedirs': "import os\nos.makedirs('d')\n",
 'os_remove': "import os\nos.remove('f')\n",
 'os_utime': "import os\nos.utime('f')\n",
 'pathlib_mkdir': "from pathlib import Path\nPath('d').mkdir()\n",
 'pathlib_unlink': "from pathlib import Path\nPath('f').unlink()\n",
 'py_compile': "import py_compile\npy_compile.compile('a.py')\n",
 'shutil_rmtree': "import shutil\nshutil.rmtree('d')\n",
 'urllib_urlopen_get': 'import urllib.request\nurllib.request.urlopen(u).read()\n',
 'webbrowser': "import webbrowser\nwebbrowser.open('f')\n",
 'yaml_nostream': 'import yaml\nx=yaml.dump(d)\n'}


@pytest.mark.parametrize("name", sorted(DETECTED))
def test_fresh_writer_idioms_are_detected(name):
    assert found(DETECTED[name]), name


@pytest.mark.parametrize("name", sorted(MISSED_DOCUMENTED))
def test_documented_misses_are_really_missed_and_a_residual_entry_covers_the_class(name):
    assert not found(MISSED_DOCUMENTED[name]), name
    assert documented("alias", "getattr", "unlisted", "csv.writer", "run time", "built string", "assembled", "unrecognisably", "not recognisably")


@pytest.mark.parametrize("name", sorted(CLEAN))
def test_non_writers_are_not_flagged(name):
    assert not found(CLEAN[name]), name


def test_real_tree_has_no_unmapped_writer_and_no_stale_locator():
    assert gate.unrouted() == [] and gate.stale() == []


def test_mechanism_a_new_python_file_with_a_writer_idiom_is_unrouted_until_mapped(tmp_path):
    for sub in ("src", "scripts", "experiments", "benchmarks", "examples"):
        shutil.copytree(ROOT / sub, tmp_path / sub, ignore=shutil.ignore_patterns("__pycache__", "static"), dirs_exist_ok=True)
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "metadata").mkdir(parents=True)
    for c in (ROOT / "data" / "raw").iterdir():
        (tmp_path / "data" / "raw" / c.name).mkdir() if c.is_dir() else (tmp_path / "data" / "raw" / c.name).write_text("x")
    shutil.copy(ROOT / "pyproject.toml", tmp_path / "pyproject.toml")
    shutil.copytree(ROOT / "src" / "webapp" / "static", tmp_path / "src" / "webapp" / "static", dirs_exist_ok=True)
    base = set(gate.unrouted(tmp_path))
    (tmp_path / "scripts" / "zz_new_writer.py").write_text("from pathlib import Path\nPath('out.csv').write_text('x')\n")
    (tmp_path / "scripts" / "zz_new_pickler.py").write_text("import tempfile\nf = tempfile.NamedTemporaryFile(delete=False)\n")
    now = set(gate.unrouted(tmp_path))
    assert now - base == {"file:scripts/zz_new_writer.py", "file:scripts/zz_new_pickler.py"}
    # and the CI test that turns it into a failure exists and asserts the empty list
    assert "gate.unrouted() == []" in (ROOT / "tests" / "test_verify_phase2_gatestage_r3_scan.py").read_text()


def test_writers_in_new_top_level_directories_are_outside_the_scan_and_the_blind_spot_is_named(tmp_path):
    assert documented("outside src/")
    assert all(sub in ("src", "scripts", "experiments", "benchmarks", "examples", "") for sub, _ in gate.SCAN_ROOTS)


# ---------------------------------------------------------------------------------------------------------------------------- pins
@pytest.mark.xfail(strict=True, reason="V4-S1: 13 entries of gate._CANON_WRITERS (ftplib.FTP, paramiko.SSHClient, azure BlobServiceClient, google Storage Client, gzip.GzipFile, bz2.BZ2File, lzma.LZMAFile, tarfile.TarFile, os.mkfifo, os.sendfile, os.truncate, pyarrow ParquetWriter, shutil.unpack_archive) are unreachable: the _CANDIDATE pre-filter does not match their text, so ast_writes never inspects the module")
def test_every_listed_canonical_writer_is_detected_when_called():
    missed = []
    for c in sorted(gate._CANON_WRITERS):
        if c.endswith("basicConfig_file"):
            continue
        mod = c.rpartition(".")[0]
        if not found(f"import {mod}\n{c}(a)\n"):
            missed.append(c)
    assert missed == [], missed


@pytest.mark.xfail(strict=True, reason="V4-S2: logging.basicConfig(filename=...) and logging.config.dictConfig with a FileHandler write a file; the canonical entry 'logging.basicConfig_file' can never match a call (dead entry) and the idiom is not named in RESIDUAL_BLIND_SPOTS")
def test_logging_to_a_file_through_basicconfig_or_dictconfig_is_detected_or_documented():
    for s in ("import logging\nlogging.basicConfig(filename='x.log')\n", "import logging.config\nlogging.config.dictConfig({'handlers': {'f': {'class': 'logging.FileHandler', 'filename': 'x'}}})\n"):
        assert found(s) or documented("basicConfig", "dictConfig")


@pytest.mark.xfail(strict=True, reason="V4-S3: subprocess.getoutput / getstatusoutput run a shell string (a literal redirect or tee in it writes a file) but are not in gate._SUBPROC; not named in RESIDUAL_BLIND_SPOTS")
def test_subprocess_getoutput_with_a_redirect_is_detected_or_documented():
    assert found("import subprocess\nsubprocess.getoutput('echo hi > f')\n") or documented("getoutput")


@pytest.mark.xfail(strict=True, reason="V4-S4: a literal redirect whose TARGET is a variable (f'echo hi > {p}', 'cat a > ' + p) is not detected because the regex needs a non-space character after '>' inside the same constant; RESIDUAL_BLIND_SPOTS promises 'a literal redirect in os.system / subprocess strings IS detected' in the gate docstring and names only redirects 'assembled from variables'; the commonest form (literal operator, variable path) is not named")
def test_a_literal_redirect_with_a_variable_target_is_detected_or_named():
    for s in ("import subprocess\nsubprocess.run(f'echo hi > {p}', shell=True)\n", "import os\nos.system('cat a > ' + p)\n"):
        assert found(s) or documented("f-string", "concatenat", "target")


@pytest.mark.xfail(strict=True, reason="V4-S5: network uploads through http.client (HTTPSConnection.request POST/PUT), a raw socket send, ftplib storbinary and requests.request('POST') are not detected and not named; the docstring lists requests post/put/patch, smtplib and cloud clients only")
def test_network_upload_idioms_beyond_requests_post_are_detected_or_documented():
    snippets = ["import http.client\nc = http.client.HTTPSConnection('h')\nc.request('POST', '/', body=b'x')\n", "import socket\ns = socket.socket()\ns.sendall(b'x')\n",
                "import requests\nrequests.request('POST', u, data=d)\n", "import ftplib\nf = ftplib.FTP('h')\nf.storbinary('STOR x', fh)\n"]
    missed = [s for s in snippets if not found(s)]
    assert not missed or documented("http.client", "socket", "ftplib")


@pytest.mark.xfail(strict=True, reason="V4-S6: subprocess git add / git commit (repository bundling of data into history) are not detected (only 'git push' is) and not named")
def test_git_add_and_commit_through_subprocess_are_detected_or_documented():
    snippets = ["import subprocess\nsubprocess.run(['git', 'add', '-A'])\n", "import subprocess\nsubprocess.run(['git', 'commit', '-am', 'x'])\n"]
    assert all(found(s) for s in snippets) or documented("git add", "git commit")


def _tracked_py_outside_scan_roots():
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    return [f for f in out if "/" in f and f.split("/")[0] not in ("src", "scripts", "experiments", "benchmarks", "examples", "tests")]


@pytest.mark.xfail(strict=True, reason="V4-S7: docs/notebooks/build_notebooks.py (tracked, outside every scan root) writes notebook files with nbformat.write and is neither scanned nor inventoried nor named; the blind-spot list names 'files outside src/, scripts/, ...' only generically and nbformat.write is not a known writer")
def test_no_tracked_python_file_outside_the_scan_roots_has_a_write_idiom():
    pat = re.compile(r"nbformat\.write|\.write_text\(|\.write_bytes\(|open\([^)]*[\"'][wax]|\.to_csv\(|json\.dump\(|savefig\(")
    bad = [f for f in _tracked_py_outside_scan_roots() if pat.search((ROOT / f).read_text(errors="ignore"))]
    assert bad == [], bad


@pytest.mark.xfail(strict=True, reason="V4-S8: CI workflows (.github/workflows/*.yml) publish files with actions/upload-artifact (ml-verification, ml-heavy-evidence, live-feeds, benchmark.csv, coverage); the row says data may not be 'published in an artifact' without a licence check, yet no workflow is inventoried and RESIDUAL_BLIND_SPOTS does not name workflows")
def test_ci_artifact_uploads_are_inventoried_or_named():
    uses = [p.name for p in (ROOT / ".github" / "workflows").glob("*.yml") if "upload-artifact" in p.read_text()]
    assert uses
    inventoried = any(loc.startswith(("workflow:", "file:.github")) for loc in gate.inventory_locators())
    assert inventoried or documented("workflow", "upload-artifact", ".yml")
