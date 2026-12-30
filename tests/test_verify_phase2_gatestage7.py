"""Gate stage round 7 (implementer's tests; the independent pins are in tests/test_verify_phase2_gatestage_r7_*.py): the widened writer scan, the broadened runtime default-deny and the size-limited display class, the record
that must live inside the repository, the activation cache key, and the route sweep. Synthetic records in temporary git repositories only; nothing is written to config/."""
from __future__ import annotations

import base64
import json
import os
import shutil
from pathlib import Path

import pytest

from src.dataplatform import gate, gate_stages as S, gate_testing, registry, route_classes
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_gatestage_r5_enforce import Client, make_activated_tree

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _iso(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    monkeypatch.delenv(gate.AUDIT_ENV, raising=False)
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()
    yield
    gate._ACTIVATION_CACHE.clear(); gate._LAST_GOOD.clear(); gate.LOG.clear()


@pytest.fixture()
def tree(tmp_path):
    make_activated_tree(tmp_path)
    with gate_testing.use_root(tmp_path):
        yield tmp_path


def refused(st, body) -> bool:
    try:
        return st == 403 and json.loads(body).get("code") == "licence_refused"
    except ValueError:
        return False


# ------------------------------------------------------------------------------------------------------------ R7-S1: scan
def _flagged(tmp_path, text):
    f = tmp_path / "src" / "zz_idiom.py"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(text)
    return "file:src/zz_idiom.py" in gate.unrouted(tmp_path)


WRITERS = {
    "cprofile_dump_alias": "import cProfile as cp\ncp.Profile().dump_stats(p)\n",
    "cprofile_runctx": "import cProfile\ncProfile.runctx('f()', g, l, p)\n",
    "profile_run": "import profile\nprofile.run('f()', p)\n",
    "pstats_dump": "import pstats\npstats.Stats('a').dump_stats(p)\n",
    "distutils_file_util": "from distutils.file_util import copy_file\ncopy_file(a, b)\n",
    "np_write_array_alias": "from numpy.lib import format as fmt\nfmt.write_array(fh, a)\n",
    "pprint_pp_stream": "from pprint import pp\npp(d, stream=fh)\n",
    "pprint_positional": "import pprint\npprint.pprint(d, fh)\n",
    "py_compile_default": "import py_compile\npy_compile.compile(s)\n",
    "compileall": "import compileall\ncompileall.compile_dir(d)\n",
    "runpy_module": "import runpy\nrunpy.run_module('x')\n",
    "traceback_print_exception": "import traceback\ntraceback.print_exception(e, file=fh)\n",
    "faulthandler": "import faulthandler\nfaulthandler.enable(file=fh)\n",
    "map_path_write_text": "from pathlib import Path\nlist(map(Path.write_text, ps, ts))\n",
    "partial_to_parquet": "from functools import partial\nf = partial(df.to_parquet)\n",
    "dispatch_table": "w = {'csv': df.to_csv, 'json': df.to_json}\n",
    "pipe_class_to_pickle": "import pandas as pd\ndf.pipe(pd.DataFrame.to_pickle, p)\n",
    "methodcaller_save": "from operator import methodcaller\nmethodcaller('save', p)(m)\n",
    "getattr_to_excel": "getattr(df, 'to_excel')(p)\n",
    "np_save_reference": "import numpy as np\nf = np.save\n",
    "apply_savefig": "list(map(fig.savefig, ps))\n",
}
NOT_WRITERS = {
    "to_dict_reference": "f = df.to_dict\n",
    "getattr_other": "getattr(df, 'shape')\n",
    "methodcaller_other": "from operator import methodcaller\nmethodcaller('mean')(df)\n",
    "pprint_to_stdout": "import pprint\npprint.pprint(d)\n",
    "traceback_to_stderr": "import traceback\ntraceback.print_exc()\n",
    "cprofile_run_stdout": "import cProfile\ncProfile.run('f()')\n",
}


@pytest.mark.parametrize("name", sorted(WRITERS))
def test_more_stdlib_numpy_and_pandas_writers_and_references_are_flagged(tmp_path, name):
    assert _flagged(tmp_path, WRITERS[name]), name


@pytest.mark.parametrize("name", sorted(NOT_WRITERS))
def test_non_writers_are_not_flagged(tmp_path, name):
    assert not _flagged(tmp_path, NOT_WRITERS[name]), name


def test_the_round_seven_pinned_set_is_detected_and_the_misses_are_third_party_calls_only(tmp_path):
    from tests import test_verify_phase2_gatestage_r7_scan as r7
    missed = {k for k in r7.I if not r7._flagged(tmp_path, r7.I[k])}
    assert missed <= r7.RESIDUAL, sorted(missed - r7.RESIDUAL)
    assert len(r7.I) - len(missed) >= 40 and "third-party client" in " ".join(gate.RESIDUAL_BLIND_SPOTS)


def test_the_inventory_still_has_no_unrouted_writer_and_the_inference_report_route_is_inventoried():
    assert gate.unrouted() == [] and gate.stale() == []
    assert gate.route_path_id("/api/inference/report") == "route.inference_report" and S.GATE_CLASS["route.inference_report"] == "not_provider_data"
    assert gate.route_class("/api/inference/report") == "none" and S.mapping_verification()["complete"] is True


# ------------------------------------------------------------------------------------------------------------ R7-D1: default-deny shapes
def test_default_deny_recognises_blobs_columns_and_deep_rows_and_not_prose(tree):
    for payload in ({"zip_base64": base64.b64encode(b"PK" + b"x" * 400).decode()}, {"d": {"x": "ab" * 200}}, {"dates": list(range(30)), "close": [1.0] * 30},
                    {"a": {"b": {"c": {"d": {"e": {"f": {"rows": [[1, 2], [3, 4]]}}}}}}}, {"series": [1.0] * 40}, [[1, 2], [3, 4]], {"u": ["x"] * 25, "v": ["y"] * 25}):
        with pytest.raises(registry.LicenceError):
            gate.route_result_guard("/api/zz/late", payload)
    for payload in ({"msg": "word " * 400}, {"hash": "a" * 64}, {"short": base64.b64encode(b"x" * 20).decode()}, {"a": [1, 2, 3], "b": [1, 2, 3]}, {"ok": True, "n": 5}, {"text": "a long sentence. " * 100}, {"one": [1.0] * 30}):
        gate.route_result_guard("/api/zz/late", payload)


def test_the_walk_has_a_node_budget(tree):
    deep = cur = {}
    for _ in range(gate.WALK_MAX_DEPTH + 10):
        cur["n"] = {}
        cur = cur["n"]
    gate.looks_tabular(deep)
    gate.looks_tabular([{"k": i} for i in range(gate.WALK_MAX_NODES + 100)])


def test_display_routes_are_limited_to_a_chart_of_points_under_enforcement_and_free_in_shadow(tree):
    assert gate.route_class("/api/futures/series") == "display" and gate.route_class("/api/crypto/history") == "display"
    gate.route_result_guard("/api/futures/series", {"dates": ["d"] * gate.DISPLAY_MAX_POINTS, "close": [1.0] * gate.DISPLAY_MAX_POINTS})
    with pytest.raises(registry.LicenceError):
        gate.route_result_guard("/api/futures/series", {"dates": ["d"] * (gate.DISPLAY_MAX_POINTS + 1), "close": [1.0] * (gate.DISPLAY_MAX_POINTS + 1)})
    with pytest.raises(registry.LicenceError):
        gate.route_result_guard("/api/crypto/history", {"a": {"b": {"c": [1] * 1000}}})
    gate.route_result_guard("/api/health/snapshots", {"x": [1] * 1000})                                 # an internal route is not size-limited


def test_the_futures_series_route_refuses_the_whole_series_over_http_and_serves_a_chart(app, tree):  # noqa: F811
    import numpy as np
    import pandas as pd
    from src.assets.free_data.store import DownloadStore
    for n, ok in ((120, True), (400, False)):
        d = pd.bdate_range("2024-01-01", periods=n)
        DownloadStore(app.root).save_frame("futures", "YF_ES", pd.DataFrame({"date": d.strftime("%Y-%m-%d"), "close": 100 + np.arange(n) * 0.1}), {"item": "series", "source": "Yahoo Finance", "as_of": str(d[-1].date()), "first_date": str(d[0].date()), "bars": n})
        r = server.start(app, "127.0.0.1", 0)
        try:
            st, b = Client(r).call("GET", "/api/futures/series?name=YF_ES")
        finally:
            r.stop()
        assert (st == 200) is ok and refused(st, b) is (not ok), (n, st)


def test_the_shadow_default_never_limits_a_display_route():
    assert gate.current_mode()["source"] == "default"
    gate.route_result_guard("/api/futures/series", {"close": [1.0] * 5000})


# ------------------------------------------------------------------------------------------------------------ R7-C1 and the cache key
def test_a_config_directory_that_is_any_symlink_is_refused_even_inside_the_repository(tmp_path):
    make_activated_tree(tmp_path)
    real = tmp_path / "cfg_real"
    shutil.move(str(tmp_path / "config"), real)
    (tmp_path / "config").symlink_to(real)
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "activation_record_invalid"


def test_a_valid_record_in_a_real_config_directory_still_activates(tree):
    assert gate.current_mode()["source"] == "activation_record"


def test_an_in_place_corruption_with_the_same_size_and_mtime_is_seen_at_once(tmp_path):
    make_activated_tree(tmp_path)
    f = tmp_path / "config" / "gate_activation.json"
    good = f.read_bytes()
    st = os.stat(f)
    with gate_testing.use_root(tmp_path):
        assert gate.current_mode()["source"] == "activation_record"
        bad = good.replace(b'"mode": "enforce"', b'"mode": "Xnforce"') if b'"mode": "enforce"' in good else good[:-2] + b"Z}"
        assert len(bad) == len(good)
        f.write_bytes(bad)
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns))                                                   # size and mtime restored: only the change time differs
        assert gate.current_mode()["source"] == "activation_record_invalid"


# ------------------------------------------------------------------------------------------------------------ route sweep
def test_the_route_table_has_the_display_class_for_the_provider_data_prefixes_only():
    disp = {r for r, (c, _w) in route_classes.ROUTE_TABLE.items() if c == "display"}
    assert disp and all(r.startswith(("/api/data/", "/api/market/", "/api/universe/", "/api/crypto/", "/api/futures/", "/api/assets/")) for r in disp)
    assert {c for c, _w in route_classes.ROUTE_TABLE.values()} == {"export", "internal", "none", "display"}


# ------------------------------------------------------------------------------------------------------------ hostile route sweep under enforcement (round 7)
import http.client  # noqa: E402
import re  # noqa: E402

SLOW = {"/api/dataplatform/gate", "/api/distribution/ensemble", "/api/distribution/joint", "/api/distribution/multivariate", "/api/distribution/worlds", "/api/execsim/book", "/api/execsim/scenario", "/api/optionslab/modelrisk",
        "/api/optionslab/validation", "/api/regimes/bayes/hmm", "/api/regimes/bayes/illustration", "/api/tsresearch/var"}                    # answer after more than the sweep's 8 s per request
DESTRUCTIVE = {"/api/reload", "/api/trials/reset", "/api/data/delete", "/api/jobs/clear", "/api/storage/cache/clear"}
_LIST = [float(x) for x in range(1, 121)]


def _guess(key: str):
    k = key.lower()
    if k in ("seed", "n", "horizon", "steps", "n_paths", "window", "lags", "folds", "n_obs", "order"):
        return 5
    if k == "underlying" or k == "ticker" or k == "symbol":
        return "AAA"
    if k == "tickers":
        return ["AAA", "BBB", "CCC", "DDD"]
    if k == "company":
        return {"ticker": "AAA"}
    if k == "id" or k.endswith("_id"):
        return "abc123"
    if k in ("name", "dataset", "kind", "model", "method", "mode", "study", "programme", "builder", "format", "session", "run_id"):
        return "x"
    if k.endswith("s") or k in ("values", "returns", "series", "x", "y", "data", "prices", "weights", "close"):
        return _LIST
    if k in ("level", "alpha", "rate", "sigma", "mu"):
        return 0.05
    return 1


def _fields(message: str) -> set:
    keys = set(re.findall(r"\b([a-z_][a-z0-9_]*) (?:must|is required|is needed|should|is not a valid)", message)) | set(re.findall(r"(?:missing|requires?|needs?|say which|give) ['\"`]?([a-z_][a-z0-9_]*)", message))
    if "unknown underlying" in message:
        keys.add("underlying")
    if re.search(r"choose (?:at least \w+|one) ticker", message):
        keys.add("tickers" if "at least" in message else "ticker")
    if "company must be" in message:
        keys.add("company")
    return keys


def _call(host, port, token, method, path, body):
    c = http.client.HTTPConnection(host, port, timeout=8)
    h = {"X-Token": token}
    data = None
    if body is not None:
        data = json.dumps(body)
        h["Content-Type"] = "application/json"
    try:
        c.request(method, path, body=data, headers=h)
        r = c.getresponse()
        return r.status, r.read()
    except OSError:
        return -1, b"timeout"
    finally:
        c.close()


def sweep(app_, running) -> dict:
    host, port = running.httpd.server_address
    gets, posts = set(app_.extra_get), set(app_.extra_post) | set(server.BUILTIN_POST_ROUTES)
    out = {}
    for path in sorted(gets | posts):
        if path in SLOW or path in DESTRUCTIVE:
            out[path] = ("skipped", None)
            continue
        method = "POST" if path in posts else "GET"
        body = {} if method == "POST" else None
        last = (0, b"")
        for _ in range(5):
            last = _call(host, port, running.token, method, path, body)
            if last[0] != 400 or body is None:
                break
            try:
                keys = _fields(json.loads(last[1]).get("error", ""))
            except ValueError:
                break
            keys = {k for k in keys if k not in body}
            if not keys:
                break
            body = {**body, **{k: _guess(k) for k in keys}}
        out[path] = ("answered", last)
    return out


def test_hostile_sweep_every_route_under_enforcement_is_classified_gated_and_not_a_dataset_leak(app, tree):  # noqa: F811
    r = server.start(app, "127.0.0.1", 0)
    try:
        res = sweep(app, r)
    finally:
        r.stop()
    answered = {p: v[1] for p, v in res.items() if v[0] == "answered"}
    ok = {p for p, (st, _b) in answered.items() if st == 200}
    refused_ = {p for p, (st, b) in answered.items() if refused(st, b)}
    stopped = {p for p, (st, _b) in answered.items() if st == 400}
    print(f"R7_SWEEP routes={len(res)} answered_200={len(ok)} licence_refused={len(refused_)} stopped_at_400={len(stopped)} skipped={len(res) - len(answered)} other={len(answered) - len(ok) - len(refused_) - len(stopped)}")
    assert len(res) >= 540 and len(ok) + len(refused_) >= 235
    for p in refused_:
        assert gate.route_class(p) in ("export", "display"), p                                     # a licence refusal only where the class says it can happen
    for p in ok:
        st, b = answered[p]
        cls = gate.route_class(p)
        if cls == "export":
            assert p in ("/api/viz/export",), p                                                      # an export route answers 200 only with a registered resolver (the simulated figure export)
        payload = json.loads(b) if b[:1] in (b"{", b"[") else b
        if cls in ("none", "internal"):
            assert gate.longest_series(payload) <= 5000, p                                           # a class that is not display must not return a bulk series (a larger one is a misclassification to review)
    assert not [p for p, (st, _b) in answered.items() if st >= 500]


# ------------------------------------------------------------------------------------------------------------ replacements for the four round-6 cases retired in round 7
def test_the_table_has_no_stale_entries_and_every_reason_is_one_line_with_the_display_class(app):  # noqa: F811
    known = set(server_routes(app)) | {"/api/catalog", "/api/docs"}
    assert set(route_classes.ROUTE_TABLE) <= known, sorted(set(route_classes.ROUTE_TABLE) - known)
    for r, (cls, why) in {**route_classes.ROUTE_TABLE, **route_classes.PREFIX_TABLE}.items():
        assert cls in ("export", "internal", "none", "display"), r
        assert why and "\n" not in why and len(why) < 500, r


def server_routes(a):
    return [*a.extra_get, *a.extra_post, *server.BUILTIN_POST_ROUTES]


def test_forty_one_paths_twenty_five_refuse_and_the_coverage_counts():
    ids = {p.id for p in gate.PATHS}
    assert len(ids) == 41 and gate.unrouted() == [] and gate.stale() == []
    refused_ = {i for i in ids if S.staged_decision(i).would_refuse}
    assert len(refused_) == 25 and refused_ == {i for i in ids if S.GATE_CLASS[i] == "export"}
    cov = S.enforcement_coverage()
    assert len([p for p in refused_ if cov[p]["layer"] != "runtime"]) == 14
    assert {"route.storage_backup", "route.storage_backup_download"} <= refused_


def test_the_shadow_index_holds_the_exporting_routes_and_the_non_exporting_inventoried_routes_are_listed():
    inv = {loc[len("route:"):] for p in gate.PATHS for loc in p.locators if loc.startswith("route:") and not loc.startswith("route:dynamic:")}
    shadowed = {"/api/fund/pit/export", "/api/health/export", "/api/ml/delay-report", "/api/ml/report", "/api/ml/report-html", "/api/ml/report/build", "/api/ml/reports", "/api/options/snapshot", "/api/research/export",
                "/api/storage/backup", "/api/storage/backup-download", "/api/training/archive", "/api/viz/export"}
    assert set(gate._route_index()) == shadowed
    assert inv - shadowed == {"/api/storage/backups", "/api/health/verify-backup", "/api/health/report", "/api/health/snapshots", "/api/inference/report"}
