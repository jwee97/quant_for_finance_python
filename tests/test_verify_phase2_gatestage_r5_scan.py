"""INDEPENDENT verification (gate stage round 5): the writer / export scan against 89 fresh idioms (none used in rounds 3 and 4), and the mechanism that a NEW writer, route or client download must be inventoried. NOT written by the implementer.
Strict ``xfail`` pins are writers that are neither detected by ``gate._WRITER`` nor named in ``gate.RESIDUAL_BLIND_SPOTS`` (a method named '.save()/.put()' on a third-party client IS named, so those are not pinned)."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.dataplatform import gate

I = {
"fileinput_inplace": "import fileinput\nfor l in fileinput.input(p, inplace=True):\n    print(l)\n",
"ndarray_dump": "import numpy as np\na = np.zeros(3)\na.dump(p)\n",
"xarray_to_netcdf": "import xarray as xr\nds = xr.Dataset()\nds.to_netcdf(p)\n",
"xarray_to_zarr": "import xarray as xr\nds = xr.Dataset()\nds.to_zarr(p)\n",
"h5py_file_w": "import h5py\nf = h5py.File(p, 'w')\n",
"h5py_file_a_kw": "import h5py\nf = h5py.File(p, mode='a')\n",
"netcdf4": "import netCDF4\nd = netCDF4.Dataset(p, 'w')\n",
"zarr_open_group": "import zarr\ng = zarr.open_group(p, mode='w')\n",
"tables_open_file": "import tables\nf = tables.open_file(p, 'w')\n",
"scipy_savemat": "import scipy.io\nscipy.io.savemat(p, {'a': 1})\n",
"scipy_save_npz": "import scipy.sparse as sp\nsp.save_npz(p, m)\n",
"wavfile": "from scipy.io import wavfile\nwavfile.write(p, 8000, x)\n",
"pil_save_var": "from PIL import Image\nimg = Image.new('RGB',(1,1))\nimg.save(p)\n",
"keras_save": "import tensorflow as tf\nm = tf.keras.Model()\nm.save(p)\n",
"booster_save_model": "import lightgbm as lgb\nb = lgb.Booster()\nb.save_model(p)\n",
"xgb_save": "import xgboost as xgb\nm = xgb.XGBRegressor()\nm.save_model(p)\n",
"onnx_save": "import onnx\nonnx.save(m, p)\n",
"openpyxl_var": "import openpyxl\nwb = openpyxl.Workbook()\nwb.save(p)\n",
"docx_var": "import docx\nd = docx.Document()\nd.save(p)\n",
"fpdf_output": "from fpdf import FPDF\npdf = FPDF()\npdf.output(p)\n",
"reportlab_save": "from reportlab.pdfgen import canvas\nc = canvas.Canvas(p)\nc.save()\n",
"pdfpages": "from matplotlib.backends.backend_pdf import PdfPages\nwith PdfPages(p) as pp:\n    pp.savefig(fig)\n",
"mpl_animation_save": "import matplotlib.animation as an\nan.FuncAnimation(fig, f).save(p)\n",
"et_write": "import xml.etree.ElementTree as ET\nET.ElementTree(root).write(p)\n",
"minidom_writexml": "from xml.dom import minidom\nd = minidom.Document()\nd.writexml(fh)\n",
"configparser_write": "import configparser\nc = configparser.ConfigParser()\nc.write(fh)\n",
"redirect_stdout": "import contextlib\nwith contextlib.redirect_stdout(fh):\n    print(1)\n",
"mmap_write": "import mmap\nm = mmap.mmap(fd, 10, access=mmap.ACCESS_WRITE)\n",
"distutils_copy": "from distutils.file_util import copy_file\ncopy_file(a, b)\n",
"urlopen_pos_data": "import urllib.request\nurllib.request.urlopen(url, b'x')\n",
"session_post": "import requests\ns = requests.Session()\ns.post(url, data=b'x')\n",
"httpx_client_post": "import httpx\nc = httpx.Client()\nc.post(url, content=b'x')\n",
"aiohttp_post": "import aiohttp\nasync def f(s: aiohttp.ClientSession):\n    await s.post(url, data=b'x')\n",
"requests_post_direct": "import requests\nrequests.post(url, data=b'x')\n",
"urllib3_request": "import urllib3\nurllib3.PoolManager().request('POST', url, body=b'x')\n",
"slack_files_upload": "from slack_sdk import WebClient\nWebClient(token=t).files_upload_v2(file=p)\n",
"gspread_update": "import gspread\ngspread.service_account().open('x').sheet1.update('A1', [[1]])\n",
"pyarrow_osfile": "import pyarrow as pa\nwith pa.OSFile(p, 'wb') as s:\n    pass\n",
"pyarrow_output_stream": "import pyarrow as pa\ns = pa.output_stream(p)\n",
"pyarrow_fs_open_output": "import pyarrow.fs as fs\nfs.LocalFileSystem().open_output_stream(p)\n",
"fsspec_open_wb": "import fsspec\nfsspec.open(p, 'wb')\n",
"smart_open": "from smart_open import open as so\nso(p, 'w')\n",
"zstd_open": "import zstandard\nzstandard.open(p, 'wb')\n",
"zstd_copy_stream": "import zstandard\nzstandard.ZstdCompressor().copy_stream(a, b)\n",
"py7zr": "import py7zr\npy7zr.SevenZipFile(p, 'w')\n",
"patool": "import patoolib\npatoolib.create_archive(p, [a])\n",
"pickler": "import pickle\npickle.Pickler(fh).dump(o)\n",
"ruamel": "from ruamel.yaml import YAML\nYAML().dump(d, fh)\n",
"os_dup2": "import os\nos.dup2(fd, 1)\n",
"os_write_fd": "import os\nos.write(fd, b'x')\n",
"os_pwrite": "import os\nos.pwrite(fd, b'x', 0)\n",
"os_ftruncate": "import os\nos.ftruncate(fd, 0)\n",
"os_copy_file_range": "import os\nos.copy_file_range(a, b, 10)\n",
"os_posix_fallocate": "import os\nos.posix_fallocate(fd, 0, 10)\n",
"pathlib_hardlink": "from pathlib import Path\nPath(a).hardlink_to(b)\n",
"pathlib_write_bytes_alias": "from pathlib import Path\nw = Path(a).write_bytes\nw(b'x')\n",
"pathlib_copy": "from pathlib import Path\nPath(a).copy(b)\n",
"shutil_copymode_ok": "import shutil\nshutil.copyfileobj(a, b)\n",
"shutil_rmtree_not_write": "import shutil\nshutil.rmtree(p)\n",
"io_bytesio_getvalue_upload": "import io, boto3\nboto3.client('s3').upload_fileobj(io.BytesIO(b'x'), 'b', 'k')\n",
"s3_put_method": "def f(bucket):\n    bucket.put_object(Key='k', Body=b'x')\n",
"gcs_blob_upload": "def f(blob):\n    blob.upload_from_string('x')\n",
"paramiko_sftp_put": "def f(sftp):\n    sftp.put(a, b)\n",
"ftplib_storbinary": "import ftplib\nftplib.FTP('h').storbinary('STOR x', fh)\n",
"webdav": "def f(c):\n    c.upload_sync(remote_path=a, local_path=b)\n",
"git_gitpython": "import git\ngit.Repo('.').index.add(['a'])\n",
"dulwich": "from dulwich import porcelain\nporcelain.add('.', ['a'])\n",
"sqlalchemy_to_sql_df": "def f(df, e):\n    df.to_sql('t', e)\n",
"sqlalchemy_insert": "def f(conn, t):\n    conn.execute(t.insert().values(a=1))\n",
"psycopg_copy": "def f(cur):\n    cur.copy_expert('COPY t TO STDOUT', fh)\n",
"pandas_to_markdown": "def f(df):\n    return df.to_markdown()\n",
"pandas_to_string_open": "def f(df, p):\n    return df.to_string(p)\n",
"pd_io_formats": "import pandas as pd\ndef f(df, p):\n    df.to_latex(p)\n",
"webbrowser": "import webbrowser\nwebbrowser.open(u)\n",
"logging_handler_var": "import logging\nh = logging.FileHandler(p)\n",
"os_startfile_print": "import os\nos.startfile(p, 'print')\n",
"multiprocessing_shared_memory": "from multiprocessing import shared_memory\nshared_memory.SharedMemory(name='x', create=True, size=10)\n",
"csv_writer_fd": "import csv\nw = csv.writer(fh)\nw.writerow([1])\n",
"dbm_open": "import dbm\ndbm.open(p, 'c')\n",
"anydbm_shelve": "import shelve\nshelve.open(p)\n",
"torch_jit_save": "import torch\ntorch.jit.save(m, p)\n",
"torch_onnx_export": "import torch\ntorch.onnx.export(m, x, p)\n",
"safetensors": "from safetensors.torch import save_file\nsave_file(t, p)\n",
"np_ndarray_tofile": "import numpy as np\nnp.zeros(1).tofile(p)\n",
"cv2_imwrite": "import cv2\ncv2.imwrite(p, img)\n",
"imageio": "import imageio\nimageio.imwrite(p, img)\n",
"skimage_io": "from skimage import io\nio.imsave(p, img)\n",
"polars_write_fn": "import polars as pl\ndf = pl.DataFrame()\ndf.write_parquet(p)\n",
"tempfile_td": "import tempfile\nwith tempfile.TemporaryDirectory() as d:\n    pass\n",
}

PINS = ['session_post', 'httpx_client_post', 'aiohttp_post', 'urlopen_pos_data', 'ndarray_dump', 'scipy_savemat', 'scipy_save_npz', 'h5py_file_w', 'h5py_file_a_kw', 'netcdf4', 'tables_open_file', 'zarr_open_group', 'pyarrow_osfile', 'pyarrow_output_stream', 'cv2_imwrite', 'imageio', 'skimage_io', 'torch_jit_save', 'torch_onnx_export', 'onnx_save', 'safetensors', 'os_pwrite', 'os_copy_file_range', 'fileinput_inplace', 'pickler', 'xarray_to_netcdf', 'xarray_to_zarr', 'wavfile', 'et_write']
NOT_PINNED = {"shutil_rmtree_not_write", "webbrowser", "os_startfile_print", "multiprocessing_shared_memory", "tempfile_td", "os_ftruncate", "os_dup2", "os_posix_fallocate", "pandas_to_string_open", "pandas_to_markdown", "csv_writer_fd", "redirect_stdout",
               "configparser_write", "minidom_writexml", "mmap_write", "distutils_copy", "pathlib_copy", "pathlib_write_bytes_alias", "zstd_copy_stream", "py7zr", "patool", "ruamel", "smart_open", "sqlalchemy_insert", "psycopg_copy", "paramiko_sftp_put",
               "webdav", "git_gitpython", "dulwich", "slack_files_upload", "keras_save", "booster_save_model", "xgb_save", "openpyxl_var", "docx_var", "fpdf_output", "reportlab_save", "mpl_animation_save", "pil_save_var", "pyarrow_fs_open_output"}


def _detected(text: str) -> bool:
    return bool(gate._WRITER.search(text))


def test_there_are_at_least_sixty_fresh_idioms():
    assert len(I) >= 60 and set(PINS) <= set(I)


@pytest.mark.parametrize("name", [k for k in I if k not in PINS and k not in NOT_PINNED])
def test_idioms_the_scan_detects_are_still_detected(name):
    assert _detected(I[name]), name


@pytest.mark.parametrize("name", [k for k in PINS])
@pytest.mark.xfail(strict=True, reason="V5-S3: a writer idiom that is neither detected by the scan nor named in RESIDUAL_BLIND_SPOTS (a module-level function, a constructor with a write mode or an object method with no listed name): a module whose only write is this idiom is not inventoried")
def test_pinned_idioms_are_detected_or_named(name):
    assert _detected(I[name])


# ---------------------------------------------------------------------------------------------------------------------- mechanism: a NEW file, route or client download is flagged until inventoried
def _mini(tmp: Path, rel: str, text: str):
    f = tmp / rel
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)


def test_a_new_python_writer_is_unrouted_until_inventoried(tmp_path):
    _mini(tmp_path, "src/zz_new_writer.py", "from pathlib import Path\ndef f(p, t):\n    Path(p).write_text(t)\n")
    assert "file:src/zz_new_writer.py" in gate.unrouted(tmp_path)


@pytest.mark.parametrize("rel,text,locator", [
    ("src/webapp/zz_route.py", "ROUTES = {'/api/zz/export': 1}\n", "route:/api/zz/export"),
    ("src/webapp/zz_route2.py", "ROUTES = {'/api/zz/Download-Data': 1}\n", "route:/api/zz/Download-Data"),
    ("scripts/zz_script.py", "import json\njson.dump({}, open('a.json', 'w'))\n", "file:scripts/zz_script.py"),
    ("experiments/zz_exp.py", "import shutil\nshutil.copy('a', 'b')\n", "file:experiments/zz_exp.py"),
    ("benchmarks/zz_b.py", "import sqlite3\nsqlite3.connect('x.db')\n", "file:benchmarks/zz_b.py"),
    ("src/webapp/static/zz.js", "function d(){ a.download='x'; }\n", "client:src/webapp/static/zz.js"),
])
def test_a_new_route_script_or_client_download_is_unrouted_until_inventoried(tmp_path, rel, text, locator):
    _mini(tmp_path, rel, text)
    assert locator in gate.unrouted(tmp_path)


def test_a_stale_inventory_locator_is_reported(tmp_path):
    assert gate.stale(tmp_path)                                                                       # an empty tree holds none of the inventoried files


def test_the_real_tree_is_fully_inventoried():
    assert gate.unrouted() == [] and gate.stale() == []
