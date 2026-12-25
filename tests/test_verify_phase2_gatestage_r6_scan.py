"""INDEPENDENT verification (gate stage round 6): the writer / export scan against 113 NEW idioms (none from rounds 3-5 verbatim; 84 are detected, 29 are not), end to end through ``gate.unrouted`` on a scratch tree, plus the mechanism that a
new file is flagged. NOT written by the implementer. Strict ``xfail`` pins are well-known first-party library writers that are neither detected nor covered by a named residual (the generic residual covers a third-party client method or constructor with an
unlisted name; those are listed in ``NAMED_BY_GENERIC_RESIDUAL`` and are not pinned)."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.dataplatform import gate

I = {
"io_open_wb": "import io\nf = io.open(p, 'wb')\n",
"path_open_kw": "from pathlib import Path\nPath(p).open(mode='w')\n",
"codecs_open_w": "import codecs\ncodecs.open(p, 'w', 'utf8')\n",
"open_r_plus": "fh = open(p, mode='r+')\n",
"os_fdopen_w": "import os\nf = os.fdopen(fd, 'w')\n",
"builtins_open_alias": "from builtins import open as o\no(p, 'w')\n",
"functools_partial_open": "import functools\nw = functools.partial(open, mode='w')\n",
"io_fileio": "import io\nio.FileIO(p, 'w')\n",
"os_open_int_flags": "import os\nos.open(p, 65)\n",
"os_write": "import os\nos.write(fd, b'x')\n",
"print_to_file": "with open(p, 'a') as f:\n    print(1, file=f)\n",
"sys_stdout_swap": "import sys\nsys.stdout = open(p, 'w')\n",
"shutil_copytree": "import shutil\nshutil.copytree(a, b)\n",
"shutil_unpack": "import shutil\nshutil.unpack_archive(a, b)\n",
"shutil_make_archive": "import shutil\nshutil.make_archive(a, 'zip', b)\n",
"os_link": "import os\nos.link(a, b)\n",
"os_symlink": "import os\nos.symlink(a, b)\n",
"path_symlink_to": "from pathlib import Path\nPath(a).symlink_to(b)\n",
"path_touch": "from pathlib import Path\nPath(a).touch()\n",
"path_hardlink_to": "from pathlib import Path\nPath(a).hardlink_to(b)\n",
"path_alias_write_text": "from pathlib import Path as _P\n_P(p).write_text(t)\n",
"path_with_suffix_write": "from pathlib import Path\nPath(p).with_suffix('.csv').write_bytes(b)\n",
"zip_extractall": "import zipfile\nzipfile.ZipFile(p).extractall(d)\n",
"tar_extractall": "import tarfile\ntarfile.open(p).extractall(d)\n",
"tarfile_w": "import tarfile\ntarfile.open(p, 'w:gz')\n",
"gzip_wt": "import gzip\ngzip.open(p, 'wt')\n",
"bz2_file": "import bz2\nbz2.BZ2File(p, 'w')\n",
"lzma_open": "import lzma\nlzma.open(p, 'wb')\n",
"shelve_open": "import shelve\nshelve.open(p)\n",
"dbm_open": "import dbm\ndbm.open(p, 'c')\n",
"sqlite_vacuum_into": "import sqlite3\nsqlite3.connect(':memory:').execute(\"VACUUM INTO 'x.db'\")\n",
"duckdb_copy_to": "import duckdb\nduckdb.sql(\"COPY t TO 'x.csv'\")\n",
"duckdb_connect_file": "import duckdb\nduckdb.connect('x.duckdb')\n",
"polars_write_csv": "import polars as pl\npl.read_csv(a).write_csv(b)\n",
"polars_sink_parquet": "import polars as pl\npl.scan_csv(a).sink_parquet(b)\n",
"pandas_to_sql": "df.to_sql('t', con)\n",
"pandas_to_stata": "df.to_stata(p)\n",
"pandas_to_hdf": "df.to_hdf(p, 'k')\n",
"pandas_excelwriter": "import pandas as pd\npd.ExcelWriter(p)\n",
"pandas_hdfstore": "import pandas as pd\npd.HDFStore(p)\n",
"pandas_to_clipboard": "df.to_clipboard()\n",
"pyperclip_copy": "import pyperclip\npyperclip.copy(text)\n",
"xlsxwriter": "import xlsxwriter\nxlsxwriter.Workbook(p)\n",
"plt_savefig": "import matplotlib.pyplot as plt\nplt.savefig(p)\n",
"plt_imsave": "import matplotlib.pyplot as plt\nplt.imsave(p, a)\n",
"plotly_write_html": "fig.write_html(p)\n",
"plotly_write_image": "fig.write_image(p)\n",
"joblib_dump_alias": "from joblib import dump\ndump(m, p)\n",
"cloudpickle_dump": "import cloudpickle\ncloudpickle.dump(o, fh)\n",
"marshal_dump": "import marshal\nmarshal.dump(o, fh)\n",
"yaml_safe_dump": "import yaml\nyaml.safe_dump(o, fh)\n",
"toml_dump": "import toml\ntoml.dump(o, fh)\n",
"torch_jit_save": "import torch\ntorch.jit.save(m, p)\n",
"np_savez_compressed": "import numpy as np\nnp.savez_compressed(p, a=a)\n",
"np_memmap_w": "import numpy as np\nnp.memmap(p, mode='w+', shape=(1,))\n",
"np_open_memmap": "import numpy as np\nnp.lib.format.open_memmap(p, mode='w+', dtype=float, shape=(1,))\n",
"pyarrow_write_table": "import pyarrow.parquet as pq\npq.write_table(t, p)\n",
"pyarrow_csv_write": "import pyarrow.csv as pc\npc.write_csv(t, p)\n",
"pyarrow_feather": "import pyarrow.feather as f\nf.write_feather(t, p)\n",
"zarr_save": "import zarr\nzarr.save(p, a)\n",
"nbformat_write": "import nbformat\nnbformat.write(nb, p)\n",
"tensorboard_writer": "from torch.utils.tensorboard import SummaryWriter\nSummaryWriter(p)\n",
"soundfile_write": "import soundfile as sf\nsf.write(p, d, sr)\n",
"wave_open_wb": "import wave\nwave.open(p, 'wb')\n",
"cairosvg": "import cairosvg\ncairosvg.svg2pdf(url=a, write_to=p)\n",
"pdfkit": "import pdfkit\npdfkit.from_string(s, p)\n",
"weasyprint": "import weasyprint\nweasyprint.HTML(string=s).write_pdf(p)\n",
"pypandoc": "import pypandoc\npypandoc.convert_text(t, 'docx', format='md', outputfile=p)\n",
"tinydb": "from tinydb import TinyDB\nTinyDB(p)\n",
"diskcache": "import diskcache\ndiskcache.Cache(p)\n",
"joblib_memory": "import joblib\njoblib.Memory(location=p)\n",
"lmdb_open": "import lmdb\nlmdb.open(p)\n",
"sqlalchemy_engine_file": "from sqlalchemy import create_engine\ncreate_engine('sqlite:///x.db')\n",
"subprocess_cp": "import subprocess\nsubprocess.run(['cp', a, b])\n",
"os_system_curl": "import os\nos.system('curl -o x http://h/y')\n",
"popen_tar": "import subprocess\nsubprocess.Popen(['tar', 'czf', 'x.tgz', 'data'])\n",
"os_popen_rsync": "import os\nos.popen('rsync a b')\n",
"subprocess_git_push": "import subprocess\nsubprocess.run('git push origin main', shell=True)\n",
"subprocess_scp": "import subprocess\nsubprocess.run(['scp', 'a', 'h:b'])\n",
"smtp_sendmail": "import smtplib\nsmtplib.SMTP('h').sendmail(a, b, c)\n",
"requests_put": "import requests\nrequests.put(url, data=d)\n",
"requests_session_put": "import requests\ns = requests.Session()\ns.put(url, data=d)\n",
"urllib_request_obj_data": "import urllib.request as r\nr.urlopen(r.Request(u, data=b'x', method='PUT'))\n",
"urlretrieve": "from urllib.request import urlretrieve\nurlretrieve(u, p)\n",
"wget_download": "import wget\nwget.download(u)\n",
"gdown": "import gdown\ngdown.download(u)\n",
"hf_hub_download": "from huggingface_hub import hf_hub_download\nhf_hub_download('a/b', 'f')\n",
"ftp_stor": "import ftplib\nftplib.FTP('h').storbinary('STOR x', fh)\n",
"socket_sendall": "import socket\ns = socket.socket()\ns.sendall(b'x')\n",
"logging_basicconfig": "import logging\nlogging.basicConfig(filename='x.log')\n",
"logging_filehandler": "import logging\nlogging.FileHandler(p)\n",
"tempfile_mkstemp": "import tempfile\ntempfile.mkstemp()\n",
"boto3_upload": "import boto3\nboto3.client('s3').upload_file(a, 'b', 'k')\n",
"gcs_upload": "from google.cloud import storage\nstorage.Client().bucket('b').blob('k').upload_from_filename(a)\n",
"os_truncate": "import os\nos.truncate(p, 0)\n",
"os_sendfile": "import os\nos.sendfile(a, b, 0, 10)\n",
"os_rename": "import os\nos.rename(a, b)\n",
"shutil_move": "import shutil\nshutil.move(a, b)\n",
"json_dump_fh": "import json\njson.dump(o, fh)\n",
"pickle_dump_fh": "import pickle\npickle.dump(o, fh)\n",
"mlflow_log_artifact": "import mlflow\nmlflow.log_artifact(p)\n",
"hf_datasets_save": "ds.save_to_disk(p)\n",
"wandb_save": "import wandb\nwandb.save(p)\n",
"dfi_export": "import dataframe_image as dfi\ndfi.export(df, p)\n",
"pyexcel_save_as": "import pyexcel\npyexcel.save_as(array=a, dest_file_name=p)\n",
"getattr_call": "import os\ngetattr(os, 'rename')(a, b)\n",
"eval_open": "eval(\"open(p, 'w')\")\n",
"exec_write": "exec('import shutil; shutil.copy(a, b)')\n",
"importlib_literal": "import importlib\nimportlib.import_module('shutil').copy(a, b)\n",
"dunder_import_literal": "__import__('shutil').copy(a, b)\n",
"asyncio_writer": "import asyncio\nasync def f():\n    r, w = await asyncio.open_connection('h', 1)\n    w.write(b'x')\n",
"aiofiles_open": "import aiofiles\nasync def f():\n    async with aiofiles.open(p, 'w') as fh:\n        pass\n",
"anyio_path_write": "import anyio\nasync def f():\n    await anyio.Path(p).write_text(t)\n",
}


PINNED = {"tar_extractall": "V6-S1: tarfile.open(p).extractall(d) writes every member into the tree; zipfile.ZipFile(p).extractall is detected (ZipFile is a canonical writer), the tarfile symmetric form is not, and no residual names it.",
          "plt_imsave": "V6-S1: matplotlib.pyplot.imsave(path, array) writes an image; savefig of the same library is detected, imsave is not.",
          "pyperclip_copy": "V6-S1: pyperclip.copy(text) is a clipboard export channel; DataFrame.to_clipboard is detected, the library function is not.",
          "nbformat_write": "V6-S1: nbformat.write(nb, path) writes a notebook; 'nbformat' is in the scan's own candidate pre-filter list yet the idiom is not detected (internal inconsistency).",
          "zarr_save": "V6-S1: zarr.save(path, array) writes a store; zarr.open / open_group / open_array are handled, save is not.",
          "os_open_int_flags": "V6-S1: os.open(p, 65) (numeric flags) is not flagged although a mode taken from a variable IS flagged as possibly writing; the scan reads os.O_* names only."}
NAMED_BY_GENERIC_RESIDUAL = {"functools_partial_open", "xlsxwriter", "tensorboard_writer", "soundfile_write", "cairosvg", "pdfkit", "weasyprint", "pypandoc", "tinydb", "diskcache", "joblib_memory", "lmdb_open", "sqlalchemy_engine_file", "wget_download", "gdown", "hf_hub_download",
                             "mlflow_log_artifact", "hf_datasets_save", "wandb_save", "dfi_export", "pyexcel_save_as", "getattr_call", "asyncio_writer"}


def _flagged(tmp_path: Path, text: str) -> bool:
    f = tmp_path / "src" / "zz_idiom.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    return "file:src/zz_idiom.py" in gate.unrouted(tmp_path)


def test_there_are_at_least_sixty_new_idioms():
    assert len(I) >= 100


@pytest.mark.parametrize("name", sorted(k for k in I if k not in PINNED and k not in NAMED_BY_GENERIC_RESIDUAL))
def test_new_idioms_are_flagged_end_to_end(tmp_path, name):
    assert _flagged(tmp_path, I[name]), name


@pytest.mark.parametrize("name", sorted(PINNED))
@pytest.mark.xfail(strict=True, reason="pinned family; see PINNED")
def test_pinned_idioms_are_flagged_end_to_end(tmp_path, name):
    assert _flagged(tmp_path, I[name]), PINNED[name]


def test_the_generic_residual_exists_and_the_unpinned_misses_are_the_listed_ones(tmp_path):
    assert any("third-party client" in r for r in gate.RESIDUAL_BLIND_SPOTS)
    missed = {k for k in I if not _flagged(tmp_path, I[k])}
    assert missed == set(PINNED) | NAMED_BY_GENERIC_RESIDUAL, sorted(missed ^ (set(PINNED) | NAMED_BY_GENERIC_RESIDUAL))


def test_a_new_writer_in_each_scanned_tree_is_unrouted_until_inventoried(tmp_path):
    for rel in ("src/a/zz1.py", "scripts/zz2.py", "experiments/zz3.py", "benchmarks/zz4.py", "examples/zz5.py", "zz6.py"):
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("from pathlib import Path\nPath('x').write_text('t')\n")
    assert {"file:" + r for r in ("src/a/zz1.py", "scripts/zz2.py", "experiments/zz3.py", "benchmarks/zz4.py", "examples/zz5.py", "zz6.py")} <= set(gate.unrouted(tmp_path))
    g = tmp_path / "tests" / "zz7.py"
    g.parent.mkdir(parents=True)
    g.write_text("from pathlib import Path\nPath('x').write_text('t')\n")
    assert "file:tests/zz7.py" not in gate.unrouted(tmp_path)                                         # tests/ is deliberately not scanned (documented)
