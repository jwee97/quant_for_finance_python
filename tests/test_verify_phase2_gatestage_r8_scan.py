"""INDEPENDENT verification (gate stage round 8): FRESH writer / export idioms (none appears in rounds 2-7: text-identical ones were removed) planted in a scratch tree and sent through ``gate.unrouted``.
Detected vs missed is COUNTED and reported (docs/phase_ii/gate_stage4_report_r8.md). NOT written by the implementer. A miss is not pinned when the documented residual list (gate.RESIDUAL_BLIND_SPOTS) names its class
(alias by assignment, getattr/importlib with a computed or assigned name, csv writer onto an unseen file object, third-party client calls with an unlisted method name) or when it is a stream/fd that is opened elsewhere
(listed as UNPINNED_LIMITS: honest limit, not a defect claim). A miss of a standard-library or approved-dependency writer that no residual names and a simple rule could flag is a strict xfail pin. Synthetic text only; nothing is executed."""
from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from src.dataplatform import gate

I = {
    'os_open_write': 'import os\nfd = os.open(p, os.O_WRONLY | os.O_CREAT)\nos.write(fd, data)\n',
    'os_open_creat_only': 'import os\nos.open(p, os.O_CREAT)\n',
    'os_replace': 'import os\nos.replace(a, b)\n',
    'os_sendfile': 'import os\nos.sendfile(out_fd, in_fd, 0, 100)\n',
    'os_pwrite': 'import os\nos.pwrite(fd, data, 0)\n',
    'os_fdopen_w': "import os\nos.fdopen(fd, 'w').write(s)\n",
    'shutil_copyfile': 'import shutil\nshutil.copyfile(a, b)\n',
    'shutil_copymode': 'import shutil\nshutil.copymode(a, b)\n',
    'shutil_make_archive_alias': "from shutil import make_archive as mk\nmk('x', 'zip', d)\n",
    'shutil_alias_module': 'import shutil as su\nsu.copy(a, b)\n',
    'tarfile_open_w': "import tarfile\ntarfile.open(p, 'w:gz').add(d)\n",
    'tarfile_add_extract': "import tarfile\ntarfile.open(p).extract('m', b)\n",
    'zipfile_writestr': "import zipfile\nz = zipfile.ZipFile(p, 'w')\nz.writestr('a', s)\n",
    'zipfile_write': "from zipfile import ZipFile\nZipFile(p, mode='a').write(f)\n",
    'zipapp_create': 'import zipapp\nzipapp.create_archive(src, p)\n',
    'gzip_open_wt': "import gzip\ngzip.open(p, 'wt').write(s)\n",
    'bz2_open_wb': "import bz2\nbz2.open(p, 'wb')\n",
    'gzip_compress_write': 'import gzip, pathlib\npathlib.Path(p).write_bytes(gzip.compress(b))\n',
    'sqlite_executescript_attach': 'import sqlite3\nc = sqlite3.connect(a)\nc.execute("ATTACH \'x.db\' AS y")\n',
    'sqlite_iterdump': "import sqlite3\nopen(p, 'w').write('\\n'.join(sqlite3.connect(a).iterdump()))\n",
    'sqlite_vacuum_into': 'import sqlite3\nsqlite3.connect(a).execute("VACUUM INTO \'copy.db\'")\n',
    'duckdb_copy_to': 'import duckdb\nduckdb.sql("COPY t TO \'out.csv\'")\n',
    'duckdb_export_database': 'import duckdb\nduckdb.execute("EXPORT DATABASE \'dir\'")\n',
    'duckdb_df_to_parquet': "import duckdb as dd\ndd.query('select 1').write_parquet(p)\n",
    'duckdb_to_csv': "import duckdb\nduckdb.sql('select 1').write_csv(p)\n",
    'polars_alias_write': 'import polars as pl\ndf = pl.DataFrame(d)\ndf.write_csv(p)\n',
    'polars_write_ipc_stream': 'import polars as pl\npl.DataFrame().write_ipc_stream(p)\n',
    'pyarrow_feather_write': 'import pyarrow.feather as pf\npf.write_feather(t, p)\n',
    'pyarrow_json_alias': 'import pyarrow as pa\nfrom pyarrow import parquet as pqq\npqq.ParquetWriter(p, schema)\n',
    'pyarrow_output_stream': "import pyarrow as pa\npa.OSFile(p, 'wb')\n",
    'pandas_alias_to_stata': 'import pandas as P\nP.DataFrame(d).to_stata(p)\n',
    'pandas_to_latex': 'df.to_latex(p)\n',
    'pandas_to_markdown': 'df.to_markdown(p)\n',
    'pandas_to_xml': 'df.to_xml(p)\n',
    'pandas_to_string_write': "open(p, 'w').write(df.to_string())\n",
    'pandas_style_to_excel': 'df.style.to_excel(p)\n',
    'pandas_hdfstore': "import pandas as pd\npd.HDFStore(p, 'w')\n",
    'pandas_io_json_alias': 'from pandas import DataFrame as DF\nDF(d).to_pickle(p)\n',
    'numpy_tofile': 'a.tofile(p)\n',
    'numpy_memmap_w': "import numpy as np\nnp.memmap(p, mode='w+', shape=(3,))\n",
    'numpy_open_memmap': "import numpy as np\nnp.lib.format.open_memmap(p, mode='w+', dtype=float, shape=(3,))\n",
    'numpy_genfromtxt_save': 'import numpy as xp\nxp.save(p, a)\n',
    'numpy_ma_dump': 'import numpy as np\nnp.ma.dump(a, p)\n',
    'numpy_dump': 'a.dump(p)\n',
    'mmap_write': "import mmap\nm = mmap.mmap(fd, 100)\nm.write(b'x')\n",
    'mmap_slice_assign': "import mmap\nm = mmap.mmap(fd, 100)\nm[0:3] = b'abc'\n",
    'ctypes_fopen': "import ctypes\nlibc = ctypes.CDLL(None)\nlibc.fopen(b'x', b'w')\n",
    'ctypes_write': "import ctypes\nctypes.CDLL('libc.so.6').write(1, b'x', 1)\n",
    'ctypes_rename': 'import ctypes\nctypes.CDLL(None).rename(a, b)\n',
    'subprocess_stdout_file': "import subprocess\nsubprocess.run(['ls'], stdout=open(p, 'w'))\n",
    'subprocess_shell_tee': "import subprocess\nsubprocess.run('ls | tee out.txt', shell=True)\n",
    'subprocess_git_push': "import subprocess\nsubprocess.run(['git', 'push'])\n",
    'subprocess_sqlite_cli': "import subprocess\nsubprocess.run(['sqlite3', 'a.db', '.dump'], stdout=fh)\n",
    'subprocess_python_c': 'import subprocess, sys\nsubprocess.run([sys.executable, \'-c\', \'open("x","w").write("1")\'])\n',
    'subprocess_popen_stdout': 'import subprocess\nsubprocess.Popen(cmd, stdout=fh)\n',
    'os_execl': "import os\nos.execl('/bin/cp', 'cp', a, b)\n",
    'os_posix_spawn': "import os\nos.posix_spawn('/bin/cp', ['cp', a, b], {})\n",
    'asyncio_subprocess': "import asyncio\nasyncio.create_subprocess_exec('cp', a, b)\n",
    'asyncio_subprocess_shell': "import asyncio\nasyncio.create_subprocess_shell('cp a b')\n",
    'logging_basicconfig': 'import logging\nlogging.basicConfig(filename=p)\n',
    'logging_timedrotating': 'import logging.handlers\nlogging.handlers.TimedRotatingFileHandler(p)\n',
    'logging_dictconfig_literal': "import logging.config\nlogging.config.dictConfig({'handlers': {'f': {'class': 'logging.FileHandler', 'filename': 'x.log'}}})\n",
    'tempfile_mkstemp_move': 'import tempfile, shutil\nfd, t = tempfile.mkstemp()\nshutil.move(t, dst)\n',
    'tempfile_mkdtemp_copy': 'import tempfile, shutil\nd = tempfile.mkdtemp()\nshutil.copytree(d, out)\n',
    'tempfile_spooled': "import tempfile\ntempfile.SpooledTemporaryFile(mode='w+')\n",
    'path_write_text_alias': 'from pathlib import Path as P\nP(p).write_text(s)\n',
    'path_open_w': "from pathlib import Path\nPath(p).open('w')\n",
    'path_open_mode_kw': "from pathlib import Path\nPath(p).open(mode='wb')\n",
    'path_touch': 'from pathlib import Path\nPath(p).touch()\n',
    'pure_path_truediv_write': "from pathlib import Path\n(Path(d) / 'x.csv').write_text(s)\n",
    'path_walrus': 'from pathlib import Path\nif (q := Path(p)):\n    q.write_text(s)\n',
    'lambda_write': "w = lambda d: d.to_csv('x.csv')\n",
    'comprehension_write': "[d.to_csv(f'{i}.csv') for i, d in enumerate(ds)]\n",
    'decorator_write': "import functools\ndef deco(f):\n    @functools.wraps(f)\n    def g(*a):\n        open('log', 'w').write('x')\n        return f(*a)\n    return g\n",
    'class_body_write': "class A:\n    open('x.txt', 'w').write('1')\n",
    'init_subclass_write': "class A:\n    def __init_subclass__(cls, **kw):\n        cls.df.to_csv('x.csv')\n",
    'with_open_write': "with open(p, 'w') as fh:\n    fh.write(s)\n",
    'contextmanager_write': "import contextlib\n@contextlib.contextmanager\ndef cm():\n    with open('x', 'a') as f:\n        yield f\n",
    'async_write': "async def f():\n    df.to_parquet('x.parquet')\n",
    'generator_write': "def g():\n    yield open('x', 'w').write('1')\n",
    'nested_def_write': "def a():\n    def b():\n        Path('x').write_bytes(b'1')\n    return b\n",
    'default_arg_write': "def f(w=open('x', 'w')):\n    pass\n",
    'try_finally_write': "try:\n    pass\nfinally:\n    open('x', 'w').close()\n",
    'fstring_mode': "m = 'w'\nopen(p, f'{m}b')\n",
    'mode_kwarg_variable': 'open(p, mode=m)\n',
    'io_open': "import io\nio.open(p, 'w')\n",
    'codecs_open': "import codecs\ncodecs.open(p, 'w', 'utf-8')\n",
    'builtins_open': "import builtins\nbuiltins.open(p, 'w')\n",
    'fileinput_inplace': 'import fileinput\nfileinput.input(p, inplace=True)\n',
    'os_fdopen_alias': "import os as o\no.fdopen(3, 'wb')\n",
    'open_buffering_wb': "open(p, 'wb', buffering=0)\n",
    'open_opener': "open(p, 'w', opener=my_opener)\n",
    'open_positional_flags': "open(p, 'a+')\n",
    'open_rplus': "open(p, 'r+')\n",
    'open_wplus': "open(p, 'w+')\n",
    'getattr_literal_writer': "getattr(df, 'to_csv')(p)\n",
    'getattr_computed_writer': "name = 'to_' + 'csv'\ngetattr(df, name)(p)\n",
    'getattr_module_computed': "import shutil\ngetattr(shutil, 'co' + 'py')(a, b)\n",
    'getattr_os_computed': "import os\ngetattr(os, 'ren' + 'ame')(a, b)\n",
    'importlib_literal': "import importlib\nm = importlib.import_module('shutil')\nm.copy(a, b)\n",
    'importlib_computed': "import importlib\nm = importlib.import_module('shu' + 'til')\nm.copy(a, b)\n",
    'dunder_import': "m = __import__('shutil')\nm.copy(a, b)\n",
    'dunder_import_os': "__import__('os').rename(a, b)\n",
    'eval_open': 'eval("open(\'x\', \'w\')")\n',
    'exec_write': 'exec("open(\'x\',\'w\').write(\'1\')")\n',
    'globals_dispatch': "globals()['open'](p, 'w')\n",
    'vars_dispatch_table': "import shutil\nT = {'c': shutil.copy}\nT['c'](a, b)\n",
    'builtins_getattr_open': "import builtins\ngetattr(builtins, 'open')(p, 'w')\n",
    'assign_alias_open': "o = open\no(p, 'w')\n",
    'assign_alias_copy': 'import shutil\ncp = shutil.copy\ncp(a, b)\n',
    'from_import_star_writer': 'from shutil import *\ncopy(a, b)\n',
    'from_import_as_json': 'from json import dump as jd\njd(o, fh)\n',
    'pickle_alias': 'import pickle as pk\npk.dump(o, fh)\n',
    'csv_writer': 'import csv\ncsv.writer(fh).writerow(r)\n',
    'csv_dictwriter': 'import csv\ncsv.DictWriter(fh, f).writerows(rs)\n',
    'json_encoder_iterencode': 'import json\nfh.writelines(json.JSONEncoder().iterencode(o))\n',
    'print_file': "print('x', file=fh)\n",
    'sys_stdout_redirect': "import sys\nsys.stdout = open('x', 'w')\n",
    'contextlib_redirect': 'import contextlib\nwith contextlib.redirect_stdout(fh):\n    pass\n',
    'configparser_write': 'import configparser\nconfigparser.ConfigParser().write(fh)\n',
    'plistlib_dump_fp': 'import plistlib\nplistlib.dump(d, fp)\n',
    'imghdr_pil_save': "from PIL import Image\nImage.new('RGB', (1, 1)).save(p)\n",
    'matplotlib_fig_print': 'fig.canvas.print_figure(p)\n',
    'plotly_write_image': 'import plotly.io as pio\npio.write_image(fig, p)\n',
    'plotly_write_html': 'import plotly.io as pio\npio.write_html(fig, p)\n',
    'plotly_offline': 'import plotly.offline as po\npo.plot(fig, filename=p)\n',
    'joblib_dump': 'import joblib\njoblib.dump(o, p)\n',
    'yaml_dump': 'import yaml\nyaml.dump(o, fh)\n',
    'toml_dump': 'import tomli_w\ntomli_w.dump(o, fh)\n',
    'openpyxl_save': 'from openpyxl import Workbook\nWorkbook().save(p)\n',
    'h5py_file_w': "import h5py\nh5py.File(p, 'w')\n",
    'netcdf4_dataset': "import netCDF4\nnetCDF4.Dataset(p, 'w')\n",
    'zarr_open_w': "import zarr\nzarr.open(p, mode='w')\n",
    'pil_save_fp': 'img.save(fp)\n',
    'reportlab_canvas': 'from reportlab.pdfgen import canvas\ncanvas.Canvas(p)\n',
    'fpdf_output': 'pdf.output(p)\n',
    'urllib_retrieve': 'import urllib.request\nurllib.request.urlretrieve(u, p)\n',
    'requests_post_data': 'import requests\nrequests.post(u, data=d)\n',
    'requests_put_files': 'import requests\nrequests.put(u, files=f)\n',
    'httpx_post': 'import httpx\nhttpx.post(u, content=b)\n',
    'smtplib_send': "import smtplib\nsmtplib.SMTP('h').sendmail(a, b, m)\n",
    'paramiko_put': 'sftp.put(a, b)\n',
    'gcs_blob': "bucket.blob('x').upload_from_filename(a)\n",
    'git_via_gitpython': "import git\ngit.Repo('.').index.commit('x')\n",
    'pyperclip_copy': 'import pyperclip\npyperclip.copy(s)\n',
    'tkinter_filedialog': 'from tkinter import filedialog\nfiledialog.asksaveasfile()\n',
    'torch_save': 'import torch\ntorch.save(m, p)\n',
    'keras_save': 'model.save(p)\n',
    'sklearn_dump_joblib_alias': 'from joblib import dump as jdump\njdump(o, p)\n',
}

# misses the documented residual list names (alias by assignment, computed getattr / importlib, csv onto an unseen file, third-party client with an unlisted method)
RESIDUAL = {"getattr_computed_writer", "getattr_module_computed", "getattr_os_computed", "importlib_literal", "importlib_computed", "dunder_import", "globals_dispatch", "builtins_getattr_open", "assign_alias_open",
            "csv_writer", "csv_dictwriter", "matplotlib_fig_print", "plotly_offline", "openpyxl_save", "pil_save_fp", "imghdr_pil_save", "reportlab_canvas", "fpdf_output", "paramiko_put", "git_via_gitpython", "tkinter_filedialog", "keras_save"}
# misses that are a stream or file descriptor opened somewhere else (the open itself is flagged where it happens) or a subprocess handed a stream: not named in the residual list; honest limits, not pinned
UNPINNED_LIMITS = {"mmap_write", "mmap_slice_assign", "subprocess_sqlite_cli", "subprocess_popen_stdout", "json_encoder_iterencode", "contextlib_redirect", "configparser_write"}
PINNED = {"tarfile_add_extract", "zipapp_create", "polars_write_ipc_stream", "ctypes_fopen", "ctypes_write", "ctypes_rename", "asyncio_subprocess", "asyncio_subprocess_shell", "os_execl", "os_posix_spawn", "from_import_star_writer", "print_file"}

# note: sqlite3.connect(p) alone is flagged (it creates the file): a documented-conservative false positive, so it is not in this set
READ_ONLY = {
"open_read": "open(p).read()\n",
"open_rb": "open(p, 'rb').read()\n",
"read_text": "from pathlib import Path\nPath(p).read_text()\n",
"json_load": "import json\njson.load(fh)\n",
"pd_read_csv": "import pandas as pd\npd.read_csv(p)\n",
"np_load": "import numpy as np\nnp.load(p)\n",
"tar_list": "import tarfile\ntarfile.open(p).getnames()\n",
"os_listdir": "import os\nos.listdir(p)\n",
"requests_get": "import requests\nrequests.get(u)\n",
"print_plain": "print('x')\n",
"gzip_read": "import gzip\ngzip.open(p, 'rt').read()\n",
}


def _flagged(tmp_path: Path, text: str) -> bool:
    f = tmp_path / "src" / "zz_idiom.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    return "file:src/zz_idiom.py" in gate.unrouted(tmp_path)


def test_there_are_at_least_sixty_fresh_idioms_none_text_identical_to_rounds_two_to_seven():
    assert len(I) >= 60
    for m in ("r2_scan", "r3_scan", "r4_scan", "r5_scan", "r6_scan", "r7_scan"):
        mod = importlib.import_module("tests.test_verify_phase2_gatestage_" + m)
        for d in ("I", "IDIOMS", "CASES", "WRITERS"):
            old = getattr(mod, d, None)
            if isinstance(old, dict):
                assert not set(I.values()) & set(old.values()), (m, d)


def test_count_detected_and_missed_and_every_miss_is_named_pinned_or_a_listed_limit(tmp_path):
    missed = sorted(k for k in I if not _flagged(tmp_path, I[k]))
    print("R8_SCAN_COUNTS detected", len(I) - len(missed), "missed", len(missed), "of", len(I), "MISSED:", missed)
    unnamed = {k for k in missed if k not in RESIDUAL and k not in UNPINNED_LIMITS}
    assert unnamed == PINNED, sorted(unnamed ^ PINNED)


@pytest.mark.parametrize("name", [pytest.param(k, marks=pytest.mark.xfail(strict=True, reason="R8-S1: standard-library / approved-dependency writer not detected by the writer scan and not covered by a named residual")) if k in PINNED else k
                                  for k in sorted(set(I) - RESIDUAL - UNPINNED_LIMITS)])
def test_first_party_and_stdlib_idioms_are_flagged(tmp_path, name):
    assert _flagged(tmp_path, I[name]), name


@pytest.mark.parametrize("name", sorted(READ_ONLY))
def test_read_only_idioms_are_not_flagged(tmp_path, name):
    assert not _flagged(tmp_path, READ_ONLY[name]), name
