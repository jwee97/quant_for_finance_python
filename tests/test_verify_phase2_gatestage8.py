"""Gate stage round 8 (implementer's tests; the independent pins are in tests/test_verify_phase2_gatestage_r8_*.py): the writer scan is a tripwire with named residuals, the TOTAL-budget display and default-deny rules that fail
closed, per-route display limits, the digest over the thresholds, the verdict line of the verification report, the record size cap and the device / mount check, and the hostile futures margin body. Synthetic data and
temporary roots only; nothing is written to config/ of the repository."""
from __future__ import annotations

import json
import os
import subprocess

import pytest

from src.dataplatform import gate, gate_scripts, gate_stages as S, gate_testing, registry, route_classes
from tests.test_verify_phase2_gatestage_r5_enforce import make_activated_tree
from tests.test_verify_phase2_gatestage_r8_records import git, mode, rec_file
from tests.test_verify_phase2_gatestage_r8_routes import DISPLAY, CLASSLESS, served, tree  # noqa: F401
from tests.test_verify_phase2_gatestage_r8_scan import RESIDUAL, UNPINNED_LIMITS, I, READ_ONLY, _flagged


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()


# ------------------------------------------------------------------------------------------------------------ R8-S1
def test_every_idiom_of_the_round_eight_probe_is_detected_or_a_named_residual_or_a_listed_limit(tmp_path):
    missed = {k for k in I if not _flagged(tmp_path, I[k])}
    assert missed <= RESIDUAL | UNPINNED_LIMITS, sorted(missed - RESIDUAL - UNPINNED_LIMITS)
    assert len(I) - len(missed) >= 120 and not [k for k in READ_ONLY if _flagged(tmp_path, READ_ONLY[k])]


WRITERS = {
    "tarfile_extractall_alias": "import tarfile as tf\ntf.open(p).extract('m')\n",
    "zipfile_extract": "import zipfile\nzipfile.ZipFile(p).extract('m', d)\n",
    "ctypes_cdll": "from ctypes import CDLL\nCDLL('libc.so.6')\n",
    "os_execv_cp": "import os\nos.execvp('cp', ['cp', a, b])\n",
    "os_spawnvp": "import os\nos.spawnvp(os.P_WAIT, 'cp', ['cp', a, b])\n",
    "asyncio_shell_alias": "import asyncio as aio\naio.create_subprocess_shell('cp a b')\n",
    "star_os": "from os import *\nreplace(a, b)\n",
    "print_to_variable": "print(x, file=out)\n",
    "print_to_open": "print(x, file=open(p, 'a'))\n",
    "polars_ipc_stream": "df.write_ipc_stream(p)\n",
}


@pytest.mark.parametrize("name", sorted(WRITERS))
def test_more_round_eight_writer_idioms_are_flagged(tmp_path, name):
    assert _flagged(tmp_path, WRITERS[name]), name


@pytest.mark.parametrize("text", ["import sys\nprint('x', file=sys.stderr)\n", "import sys\nprint('x', file=sys.stdout)\n", "print('x', file=None)\n", "import re\ns.str.extract('a')\n", "import os\nos.getcwd()\n"])
def test_streams_and_other_extract_methods_are_not_flagged(tmp_path, text):
    assert not _flagged(tmp_path, text)


def test_the_residual_text_says_a_static_scan_is_detection_only():
    text = " ".join(gate.RESIDUAL_BLIND_SPOTS).lower()
    assert "tripwire" in text and "detection-only" in text and "not a proof" in text


def test_every_script_has_a_record_and_the_wave3s_verifier_scripts_are_synthetic_and_unverified():
    for f in ("ar1_coverage", "leakage_power", "mcs_size", "panel_coverage"):
        rec = gate_scripts.SCRIPTS[f"scripts/verify_wave3s_{f}.py"]
        assert rec["downloads"] is False and rec["synthetic"] is True
    assert gate.unrouted() == [] and gate.stale() == []


# ------------------------------------------------------------------------------------------------------------ R8-L1 / R8-D1
SHAPES = {
    "split_keys": {f"k{i}": [1.0] * 250 for i in range(5)},
    "date_dict": {"a": {f"d{i}": 1.0 for i in range(251)}},
    "matrix": {"m": [[1.0] * 250 for _ in range(5)]},
    "csv": {"c": "\n".join(f"a,{i}.5" for i in range(260))},
    "column_text": {"s": "\n".join(str(i) for i in range(260))},
    "space_text": {"s": " ".join(str(i) for i in range(260))},
    "tuple_of_pairs": {"p": tuple((1.0, 2.0) for _ in range(501))},
}


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_the_total_budget_counts_every_container_shape_and_refuses_251(tree, name):  # noqa: F811
    assert not served(DISPLAY, SHAPES[name]), name
    assert not served(CLASSLESS, SHAPES[name]), name


def test_plain_series_keep_the_250_ok_251_refuse_boundary_and_dates_are_not_numbers(tree):  # noqa: F811
    assert served(DISPLAY, {"close": [1.0] * 250}) and not served(DISPLAY, {"close": [1.0] * 251})
    assert served(DISPLAY, {f"s{i}": [1.0] * 250 for i in range(4)}) and not served(DISPLAY, {f"s{i}": [1.0] * 250 for i in range(5)})          # four aligned series of a chart page are the total budget
    assert served(DISPLAY, {"dates": [f"2024-01-{i % 28 + 1:02d}" for i in range(400)], "close": [1.0] * 250}) is True
    assert served(DISPLAY, {"n": 3, "ok": True, "msg": "a sentence with 3 words", "x": None, "flags": [True] * 600})
    assert gate.payload_stats({"a": "2024-01-02", "b": "1.5 2.5", "c": True})["numbers"] == 2
    assert gate.payload_stats({"rows": [[1.0] * 7] * 9})["numbers"] == 63 and gate.payload_stats({"rows": [[1.0] * 7] * 9})["run"] == 7


def test_a_payload_the_walk_cannot_finish_is_refused_not_served(tree):  # noqa: F811
    deep = cur = {}
    for _ in range(gate.WALK_MAX_DEPTH + 6):
        cur["n"] = {}
        cur = cur["n"]
    cur["close"] = [1.0] * 10
    wide = {"x": [None] * (gate.STAT_MAX_NODES + 10)}
    for payload in (deep, wide, {"t": "a" * (gate.STAT_MAX_TEXT + 1)}):
        assert gate.payload_stats(payload)["exhausted"] is True
        assert not served(DISPLAY, payload) and not served(CLASSLESS, payload)


def test_base64_wrapped_over_lines_and_bytes_are_blobs(tree):  # noqa: F811
    import base64
    wrapped = base64.encodebytes(b"PK" + bytes(range(256)) * 3).decode()
    assert gate.payload_stats({"b": wrapped})["blob"] and not served(CLASSLESS, {"b": wrapped}) and not served(DISPLAY, {"b": wrapped})
    assert not served(DISPLAY, b"abc") and not gate.payload_stats({"t": "word " * 400})["blob"]


def test_ordinary_small_payloads_are_served_on_both_classes(tree):  # noqa: F811
    for payload in ({"ok": True, "n": 5}, {"msg": "word " * 400}, {"hash": "a" * 64}, {"rows": [{"a": 1}], "title": "t"}):
        assert served(DISPLAY, payload) or gate.payload_stats(payload)["numbers"] > 250
    assert served(CLASSLESS, {"ok": True, "n": 5}) and served(CLASSLESS, {"hash": "a" * 64}) and served(CLASSLESS, {"text": "a long sentence. " * 100})


def test_per_route_display_limits_are_documented_and_apply(tree):  # noqa: F811
    assert route_classes.DISPLAY_LIMITS["/api/crypto/funding"][0] == 2000
    assert all(route_classes.ROUTE_TABLE[r][0] == "display" and why and "\n" not in why for r, (_n, _r, why) in route_classes.DISPLAY_LIMITS.items())
    assert served("/api/crypto/funding", {f"x{i}": [1.0] * 200 for i in range(7)}) and not served("/api/crypto/funding", {f"x{i}": [1.0] * 200 for i in range(11)})
    assert not served("/api/crypto/history", {f"x{i}": [1.0] * 200 for i in range(7)})
    assert gate.display_limit("/api/futures/series") == (1000, 250) and "/api/crypto/overview" not in route_classes.DISPLAY_LIMITS


# ------------------------------------------------------------------------------------------------------------ R8-G1
@pytest.mark.parametrize("const", ["DISPLAY_MAX_POINTS", "DISPLAY_TOTAL_POINTS", "COLUMN_MIN_LEN", "BLOB_MIN_CHARS", "HEX_MIN_CHARS", "WALK_MAX_DEPTH", "WALK_MAX_NODES", "STAT_MAX_NODES", "STAT_MAX_TEXT"])
def test_the_digest_changes_with_each_threshold(monkeypatch, const):
    base = S.mapping_digest()
    monkeypatch.setattr(gate, const, getattr(gate, const) + 1)
    assert S.mapping_digest() != base


def test_the_digest_changes_with_a_per_route_display_limit(monkeypatch):
    base = S.mapping_digest()
    monkeypatch.setitem(route_classes.DISPLAY_LIMITS, "/api/crypto/funding", (3000, 250, "x"))
    assert S.mapping_digest() != base


# ------------------------------------------------------------------------------------------------------------ R8-V1, C2, C3
def _report_tree(tmp_path, text):
    make_activated_tree(tmp_path)
    (tmp_path / "report.md").write_text(text)
    git(tmp_path, "add", "-A"); git(tmp_path, "commit", "-qm", "r")
    rec = json.loads(rec_file(tmp_path).read_text())
    rec["commit"] = git(tmp_path, "rev-parse", "HEAD")
    rec_file(tmp_path).write_text(json.dumps(rec))


@pytest.mark.parametrize("tail, ok", [("STAGE 4 PASS\n", True), ("## Result: STAGE 4 FAIL\n\nSTAGE 4 FAIL\n", False), ("", False), ("STAGE 4 FAIL\nSTAGE 4 PASS\n", False), ("STAGE 4 PASS\nmore text\n", False),
                                       ("stage 4 pass\n", False), ("STAGE 4 PASSED\n", False), ("STAGE 4 PASS and caveats\n", False), ("## Result: STAGE 4 FAIL\nSTAGE 4 PASS\n", False)])
def test_only_a_report_ending_in_the_exact_pass_verdict_validates(tmp_path, tail, ok):
    digest = S.mapping_digest()
    _report_tree(tmp_path, f"Verifier: r5-verifier\nmapping_digest {digest}\n\n{tail}")
    assert (mode(tmp_path) == "activation_record") is ok, tail


def test_a_record_over_the_size_cap_is_not_read_and_is_invalid(tmp_path):
    make_activated_tree(tmp_path)
    with open(rec_file(tmp_path), "ab") as fh:
        fh.write(b" " * (S.MAX_RECORD_BYTES + 1))
    assert mode(tmp_path) == "activation_record_invalid"
    assert S.MAX_RECORD_BYTES == 64 * 1024


def test_a_mount_point_config_directory_is_refused_by_the_device_check(tmp_path, monkeypatch):
    make_activated_tree(tmp_path)
    assert S._mounted_inside_repository(tmp_path, tmp_path / "config") is False
    monkeypatch.setattr(S, "_mounted_inside_repository", lambda base, d: True)
    assert mode(tmp_path) == "activation_record_invalid"


def test_the_mountinfo_check_sees_a_mount_point_below_the_root(tmp_path, monkeypatch):
    make_activated_tree(tmp_path)
    real_open = open
    target = str(os.path.realpath(tmp_path / "config"))

    def fake_open(path, *a, **k):
        if str(path) == "/proc/self/mountinfo":
            import io
            return io.StringIO(f"36 35 8:1 /ext {target} rw - ext4 /dev/sda1 rw\n")
        return real_open(path, *a, **k)
    monkeypatch.setattr("builtins.open", fake_open)
    assert S._mounted_inside_repository(tmp_path, tmp_path / "config") is True


# ------------------------------------------------------------------------------------------------------------ application bug found by the sweep
@pytest.mark.parametrize("body", [{"positions": [1]}, {"positions": [None]}, {"positions": ["x"]}, {"positions": [[]]}, {"positions": [{"root": "ES", "quantity": 1}, 5]}])
def test_the_futures_margin_route_answers_a_typed_400_to_a_non_object_position(body):
    from tests.test_data_health import app as _app  # noqa: F401
    import tests.app_roots as T
    from src.utils.config import load_config
    from src.webapp.api import App, ApiError
    from src.webapp.universe import UniverseBuilder, TickerStore
    from tests.test_webapp import _fetch, _default
    import tempfile, pathlib
    tmp = pathlib.Path(tempfile.mkdtemp()); cfg = load_config()
    a = App(cfg, builder=UniverseBuilder(cfg, TickerStore(tmp / "p", fetch=_fetch), default_loader=_default), root=T.isolated_root(tmp / "r", cfg))
    with pytest.raises(ApiError):
        a.extra_post["/api/futures/margin"](body)


def test_json_text_of_rows_is_counted_as_numbers_and_refused_while_the_other_honest_limits_remain(tree):  # noqa: F811
    import base64
    assert not served(CLASSLESS, {"s": json.dumps([[1, 2]] * 500)}) and not served(DISPLAY, {"s": json.dumps([[1, 2]] * 500)})
    assert served(CLASSLESS, {"c": [base64.b64encode(bytes(range(60))).decode()] * 50}) and served(CLASSLESS, {"h": ":".join(f"{b:02x}" for b in range(256))})
