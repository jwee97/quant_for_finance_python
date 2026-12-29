"""INDEPENDENT verification (gate stage round 7): 64 NEW writer / export idioms (none appears in rounds 2-6) planted in a scratch tree and sent through ``gate.unrouted``; detected vs missed is COUNTED and reported
(docs/phase_ii/gate_stage4_report_r7.md). NOT written by the implementer. A miss is not pinned when it is a third-party client call the documented generic residual names; a miss of a first-party library or standard-library
writer (open-by-another-name, copy, archive, dump, save) that is not covered by a named residual is a strict ``xfail`` pin. Synthetic text only; nothing is executed."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.dataplatform import gate

I = {
"shutil_copyfileobj": "import shutil\nshutil.copyfileobj(a, b)\n",
"shutil_copy2": "import shutil\nshutil.copy2(a, b)\n",
"path_rename": "from pathlib import Path\nPath(a).rename(b)\n",
"path_replace": "from pathlib import Path\nPath(a).replace(b)\n",
"os_renames": "import os\nos.renames(a, b)\n",
"os_mkfifo": "import os\nos.mkfifo(p)\n",
"tempfile_named": "import tempfile\ntempfile.NamedTemporaryFile(mode='w', delete=False)\n",
"np_savetxt": "import numpy as np\nnp.savetxt(p, a)\n",
"np_savez": "import numpy as np\nnp.savez(p, a=a)\n",
"np_format_write_array": "import numpy as np\nnp.lib.format.write_array(fh, a)\n",
"operator_methodcaller_to_csv": "import operator\noperator.methodcaller('to_csv', p)(df)\n",
"pandas_class_to_csv_pipe": "import pandas as pd\ndf.pipe(pd.DataFrame.to_csv, p)\n",
"map_df_to_csv": "list(map(df.to_csv, paths))\n",
"partial_to_csv": "import functools\nfunctools.partial(df.to_csv, p)()\n",
"runpy_run_path": "import runpy\nrunpy.run_path('scripts/gen.py')\n",
"sqlite_backup": "import sqlite3\nsqlite3.connect('a.db').backup(sqlite3.connect('b.db'))\n",
"plistlib_dump": "import plistlib\nplistlib.dump(d, fh)\n",
"pprint_stream": "import pprint\npprint.pprint(d, stream=fh)\n",
"traceback_file": "import traceback\ntraceback.print_exc(file=fh)\n",
"cprofile_dump_stats": "import cProfile\ncProfile.Profile().dump_stats(p)\n",
"cprofile_run_file": "import cProfile\ncProfile.run('f()', p)\n",
"py_compile": "import py_compile\npy_compile.compile(s, cfile=d)\n",
"svmlight": "from sklearn.datasets import dump_svmlight_file\ndump_svmlight_file(X, y, p)\n",
"results_save": "res = model.fit()\nres.save(p)\n",
"tf_write_file": "import tensorflow as tf\ntf.io.write_file(p, s)\n",
"torch_hub_download": "import torch\ntorch.hub.download_url_to_file(u, d)\n",
"save_pretrained": "model.save_pretrained(p)\n",
"polars_write_ndjson": "import polars as pl\npl.read_csv(a).write_ndjson(b)\n",
"pandas_to_orc": "df.to_orc(p)\n",
"bokeh_save": "from bokeh.io import save\nsave(plot, filename=p)\n",
"bokeh_output_file": "from bokeh.io import output_file\noutput_file(p)\n",
"altair_save": "chart.save(p)\n",
"folium_save": "import folium\nm = folium.Map()\nm.save(p)\n",
"nx_write_gexf": "import networkx as nx\nnx.write_gexf(G, p)\n",
"nx_write_graphml": "import networkx as nx\nnx.write_graphml(G, p)\n",
"nx_write_edgelist": "import networkx as nx\nnx.write_edgelist(G, p)\n",
"pptx_save": "from pptx import Presentation\nPresentation().save(p)\n",
"dir_util_copy_tree": "from distutils.dir_util import copy_tree\ncopy_tree(a, b)\n",
"os_system_git_commit": "import os\nos.system('git commit -am x')\n",
"http_client_put": "import http.client\nc = http.client.HTTPSConnection('h')\nc.request('PUT', '/x', body=data)\n",
"socket_send": "import socket\ns = socket.socket()\ns.send(data)\n",
"socket_sendto": "import socket\ns = socket.socket()\ns.sendto(data, a)\n",
"email_attachment": "from email.message import EmailMessage\nm = EmailMessage()\nm.add_attachment(b, maintype='a', subtype='b')\n",
"pymongo_insert": "import pymongo\npymongo.MongoClient().db.c.insert_many(rows)\n",
"redis_set": "import redis\nredis.Redis().set('k', data)\n",
"azure_upload_blob": "blob_client.upload_blob(data)\n",
"kafka_send": "producer.send('t', data)\n",
"msgpack_pack": "import msgpack\nmsgpack.pack(o, fh)\n",
"dill_dump": "import dill\ndill.dump(o, fh)\n",
"jsonpickle_encode_write": "import jsonpickle\nfh.write(jsonpickle.encode(o))\n",
"catboost_save": "model.save_model(p)\n",
"gzipfile_wb": "import gzip\ngzip.GzipFile(p, 'wb')\n",
"lzmafile_w": "import lzma\nlzma.LZMAFile(p, 'w')\n",
"zipfile_open_w": "import zipfile\nzipfile.ZipFile(p).open('x', 'w')\n",
"rotating_handler": "import logging.handlers\nlogging.handlers.RotatingFileHandler(p)\n",
"watched_handler": "import logging.handlers\nlogging.handlers.WatchedFileHandler(p)\n",
"os_popen_cat": "import os\nos.popen('cat a > b')\n",
"fortran_file_w": "from scipy.io import FortranFile\nFortranFile(p, 'w')\n",
"scipy_mmwrite": "from scipy.io import mmwrite\nmmwrite(p, a)\n",
"netcdf_file_w": "from scipy.io import netcdf_file\nnetcdf_file(p, 'w')\n",
"pyarrow_orc_write": "import pyarrow.orc as orc\norc.write_table(t, p)\n",
"pyarrow_write_dataset": "import pyarrow.dataset as ds\nds.write_dataset(t, p, format='parquet')\n",
"pyarrow_ipc_new_file": "import pyarrow as pa\npa.ipc.new_file(p, schema)\n",
"fastparquet_write": "import fastparquet\nfastparquet.write(p, df)\n",
"pyreadstat_write": "import pyreadstat\npyreadstat.write_sav(df, p)\n",
"open_mode_variable": "m = 'w'\nopen(p, m)\n",
"open_mode_concat": "open(p, 'w' + 'b')\n",
"open_exclusive_x": "open(p, 'x')\n",
}

# A miss in this set is a third-party client call or a service API the documented generic residual names (no pin).
RESIDUAL = {"pymongo_insert", "redis_set", "azure_upload_blob", "kafka_send", "http_client_put", "email_attachment", "socket_send", "socket_sendto", "catboost_save", "save_pretrained", "results_save", "altair_save", "folium_save", "pptx_save",
            "tf_write_file", "fastparquet_write", "pyreadstat_write", "bokeh_save", "bokeh_output_file", "nx_write_gexf", "nx_write_graphml", "nx_write_edgelist", "svmlight", "polars_write_ndjson", "pyarrow_orc_write", "pyarrow_write_dataset",
            "pyarrow_ipc_new_file", "msgpack_pack", "dill_dump", "jsonpickle_encode_write", "torch_hub_download", "scipy_mmwrite", "fortran_file_w", "netcdf_file_w", "pandas_to_orc"}


PINNED = {"cprofile_dump_stats", "cprofile_run_file", "dir_util_copy_tree", "map_df_to_csv", "np_format_write_array", "operator_methodcaller_to_csv", "pandas_class_to_csv_pipe", "partial_to_csv", "pprint_stream", "py_compile", "runpy_run_path",
          "traceback_file"}      # R7-S1: standard-library / numpy / pandas writers (or the DataFrame writer passed by reference to map, partial, methodcaller, pipe) that no named residual covers and the scan misses


def _flagged(tmp_path: Path, text: str) -> bool:
    f = tmp_path / "src" / "zz_idiom.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    return "file:src/zz_idiom.py" in gate.unrouted(tmp_path)


def test_there_are_at_least_sixty_new_idioms_none_from_earlier_rounds():
    assert len(I) >= 60
    import importlib
    old = importlib.import_module("tests.test_verify_phase2_gatestage_r6_scan").I
    assert not set(I) & set(old)


def test_count_detected_and_missed_and_every_miss_is_a_named_residual_or_pinned(tmp_path):
    missed = sorted(k for k in I if not _flagged(tmp_path, I[k]))
    print("R7_SCAN_COUNTS detected", len(I) - len(missed), "missed", len(missed), "of", len(I), "MISSED:", missed)
    # first-party writers and standard-library idioms the scan should flag: any miss outside the named residual is a defect (listed, then asserted)
    unnamed = [k for k in missed if k not in RESIDUAL]
    assert set(unnamed) == PINNED, sorted(set(unnamed) ^ PINNED)


@pytest.mark.parametrize("name", [pytest.param(k, marks=pytest.mark.xfail(strict=True, reason="R7-S1: first-party writer not detected by the writer scan and not covered by a named residual")) if k in PINNED else k for k in sorted(set(I) - RESIDUAL)])
def test_first_party_and_stdlib_idioms_are_flagged(tmp_path, name):
    assert _flagged(tmp_path, I[name]), name
