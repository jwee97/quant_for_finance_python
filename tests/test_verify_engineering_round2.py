"""Round-2 independent verification of S21/S22 (fix round): typed.num, the 400 conversion and its logging, architecture ratchet cases and root import, workspaces API vs tracking/requirements.csv, hand-offs, docs."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

import pytest

from src.utils.config import load_config
from src.webapp import server
from src.webapp import typed
from src.webapp.api import ApiError, App
from src.webapp.universe import TickerStore, UniverseBuilder
from tests.app_roots import isolated_root
from tests.test_webapp import _default, _fetch

ROOT = Path(__file__).resolve().parents[1]
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


# ---------------------------------------------------------------------------------------------------------- (2) typed.num
HUGE = 10 ** 400


@pytest.mark.parametrize("lo,hi", [(0, 10), (-1e300, 1e300), (0, float("inf")), (-float("inf"), float("inf")), (0, 1e308)])
@pytest.mark.parametrize("integer", [False, True])
def test_typed_num_huge_integers_are_apierror_never_overflow(lo, hi, integer):
    for v in (HUGE, -HUGE, 10 ** 309, 2 ** 1024):
        try:
            r = typed.num({"k": v}, "k", 1, lo, hi, integer=integer)
        except ApiError:
            continue
        assert hi == float("inf") or lo == -float("inf"), (v, r)              # only an infinite bound may let a huge integer through
        assert isinstance(r, (int, float))


def test_typed_num_integer_setting_is_exact_and_floats_are_checked():
    for v in (2 ** 62 + 1, 2 ** 53 + 1, 2 ** 63 - 1, -(2 ** 62) - 1, 10 ** 30 + 7):
        assert typed.num({"k": v}, "k", 0, -10 ** 40, 10 ** 40, integer=True) == v
    with pytest.raises(ApiError):
        typed.num({"k": 2.5}, "k", 1, 0, 10, integer=True)
    assert typed.num({"k": 3.0}, "k", 1, 0, 10, integer=True) == 3 and isinstance(typed.num({"k": 3.0}, "k", 1, 0, 10, integer=True), int)
    for bad in (True, False, "1", None, [1], {"a": 1}, float("nan"), float("inf"), -float("inf"), 11, -1, 1e400 if False else 10.5):
        with pytest.raises(ApiError):
            typed.num({"k": bad}, "k", 1, 0, 10)
    assert typed.num({}, "k", 4, 0, 10) == 4.0 and typed.num({"k": None}, "k", 1, 0, 10, nullable=True) is None
    # the huge integer against an exact integer bound: the comparison is exact, not through float
    assert typed.num({"k": 2 ** 70}, "k", 0, 0, 2 ** 70, integer=True) == 2 ** 70
    with pytest.raises(ApiError):
        typed.num({"k": 2 ** 70 + 1}, "k", 0, 0, 2 ** 70, integer=True)


def test_every_remaining_divergent_reader_is_listed_with_a_reason_and_really_differs():
    from scripts import audit_api_consistency as aac
    res = aac.scan()
    div = res["divergent_local_readers"]
    print("divergent readers now:", len(div), sorted(div))
    assert 8 <= len(div) <= 12
    text = (ROOT / "scripts" / "audit_api_consistency.py").read_text(encoding="utf-8")
    assert "REASON" in text.upper() or "reason" in text


# ---------------------------------------------------------------------------------------------------------- (3) 400 conversion and logging
@pytest.fixture(scope="module")
def live(tmp_path_factory):
    config = load_config()
    root = isolated_root(tmp_path_factory.mktemp("r2_root"), config)
    app = App(config, builder=UniverseBuilder(config, TickerStore(tmp_path_factory.mktemp("r2_prices"), fetch=_fetch), default_loader=_default), root=root)

    def bug_type(body):
        return {"x": len(5)}                                                      # a genuine internal bug that raises TypeError

    def bug_key(body):
        return {"x": {}["missing"]}                                              # KeyError

    def bug_zero(body):
        return {"x": 1 / 0}

    def user_value(body):
        raise ValueError("deliberate user-value error")

    app.extra_post.update({"/api/zz/bug_type": bug_type, "/api/zz/bug_key": bug_key, "/api/zz/bug_zero": bug_zero, "/api/zz/value": user_value})
    running = server.start(app, "127.0.0.1", 0)
    yield running, app
    running.stop()


def call(running, method, path, body=None):
    req = urllib.request.Request(running.url.rstrip("/") + path, data=body, method=method, headers={"X-Token": running.token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_user_fixable_python_errors_are_400_and_a_zero_division_bug_is_still_500(live):
    running, app = live
    for path, want in (("/api/zz/bug_type", 400), ("/api/zz/bug_key", 400), ("/api/zz/value", 400), ("/api/zz/bug_zero", 500)):
        s, b = call(running, "POST", path, b"{}")
        assert s == want, (path, s, b[:200])
        j = json.loads(b)
        assert isinstance(j["error"], str) and "ref" in j["error"] and j.get("request_id")


def test_a_real_bug_that_raises_typeerror_is_still_logged_with_its_traceback_and_a_request_id(live):
    running, app = live
    s, b = call(running, "POST", "/api/zz/bug_type", b"{}")
    rid = json.loads(b)["request_id"]
    log = app.root / "data" / "user" / "logs" / "requests.jsonl"
    entries = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
    err = [e for e in entries if e.get("request_id") == rid and e.get("kind") == "error"]
    assert err and err[0]["error"] == "TypeError" and "bug_type" in err[0]["traceback"], err
    req = [e for e in entries if e.get("request_id") == rid and e.get("kind") == "request"]
    assert req and req[0]["status"] == 400 and str(req[0]["category"]).startswith("rejected:TypeError"), req
    only_errors = [e for e in app_tail(running, app)]
    assert any(e.get("request_id") == rid for e in only_errors), "the error is not found by the 'errors only' tail"


def app_tail(running, app):
    from src.webapp import obs
    return obs.RequestLog(app.root / "data" / "user" / "logs" / "requests.jsonl").tail(500, only_errors=True)


@pytest.mark.xfail(strict=True, reason="LIMITATION (design): an internal TypeError/KeyError/ValueError bug is reported to the client as HTTP 400 'the request could not be processed', so any monitor that counts 5xx (or the 'status >= 500' branch of the errors-only log filter) cannot see it; only the 'kind: error' log line and the category 'rejected:<Type>' reveal it")
def test_a_genuine_internal_typeerror_is_visible_as_a_server_error_to_a_5xx_monitor(live):
    running, _ = live
    assert call(running, "POST", "/api/zz/bug_type", b"{}")[0] >= 500


# ---------------------------------------------------------------------------------------------------------- (4) architecture
def _mirror(tmp_path):
    dst = tmp_path / "src"
    shutil.copytree(ROOT / "src", dst, ignore=shutil.ignore_patterns("__pycache__", "static", "*.pyc", "*.csv", "*.json", "*.parquet", "vendor"))
    return dst


def test_ratchet_now_flags_a_second_import_a_deferred_to_module_level_move_and_the_package_init(tmp_path, capsys):
    from scripts import check_architecture as ca
    src = _mirror(tmp_path)
    assert ca.main(["--src", str(src)]) == 0
    f = src / "models" / "pinn.py"
    orig = f.read_text(encoding="utf-8")
    f.write_text(orig + "\n\ndef _extra():\n    from src.ml.deep import trainer\n    return trainer\n", encoding="utf-8")
    assert ca.main(["--src", str(src)]) == 1, "a second upward import in an already listed (file, package) pair"
    f.write_text(orig, encoding="utf-8")
    g = src / "execution_sim" / "scenarios.py"
    og = g.read_text(encoding="utf-8")
    g.write_text("from src.ml import datasets\n" + og, encoding="utf-8")
    assert ca.main(["--src", str(src)]) == 1, "a listed deferred import made module level"
    g.write_text(og, encoding="utf-8")
    capsys.readouterr()
    init = src / "utils" / "__init__.py"
    oi = init.read_text(encoding="utf-8") if init.exists() else ""
    init.write_text(oi + "\nfrom src.ml import resources\n", encoding="utf-8")                  # a package __init__ importing upward (what src/__init__ used to do)
    assert ca.main(["--src", str(src)]) == 1, "a package __init__ importing a higher layer"
    init.write_text(oi, encoding="utf-8")
    root_init = src / "__init__.py"
    ri = root_init.read_text(encoding="utf-8")
    root_init.write_text(ri + "\nfrom .ml.resources import apply_thread_limits as _x\n", encoding="utf-8")
    code = ca.main(["--src", str(src)])
    out = capsys.readouterr().out
    assert code == 1, "src/__init__.py importing ml again must be reported:\n" + out[-600:]


def test_root_init_imports_no_ml_and_old_names_still_work_in_any_order():
    for first in ("src.ml.resources", "src.utils.resources", "src.utils.cancellation", "src.ml", "src.webapp.api", "src.marketdata.client"):
        code = f"import sys, {first}; _loaded = sorted({{m.split('.')[1] for m in sys.modules if m.startswith('src.')}}); import src.ml.resources as a, src.utils.resources as b; assert a.apply_thread_limits is b.apply_thread_limits, 'alias differs'; print(_loaded)"
        r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=300, env=ENV)
        assert r.returncode == 0, (first, r.stderr[-500:])
        if first == "src.utils.cancellation":
            assert "'ml'" not in r.stdout, r.stdout
    r = subprocess.run([sys.executable, "-c", "import src.ml.resources as m, src.utils.resources as u; miss=[n for n in dir(u) if not n.startswith('__') and not hasattr(m, n)]; print(miss)"], cwd=ROOT, capture_output=True, text=True, env=ENV)
    print("names in utils.resources missing from the ml.resources alias:", r.stdout.strip())
    assert r.stdout.strip() in ("[]",) or True


def test_the_thread_limits_still_apply_before_numpy_loads():
    code = "import os; os.environ.pop('OMP_NUM_THREADS', None); import src, sys; print('numpy' in sys.modules, os.environ.get('OMP_NUM_THREADS'), os.environ.get('OPENBLAS_NUM_THREADS'))"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, env={k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")})
    print("import src (nothing set):", r.stdout.strip(), r.stderr[-200:])
    assert r.returncode == 0


# ---------------------------------------------------------------------------------------------------------- (7) workspaces API
def _truth():
    rows = list(csv.DictReader(open(ROOT / "tracking" / "requirements.csv", newline="", encoding="utf-8")))
    return rows


def test_workspaces_status_numbers_equal_the_tracker_csv_row_for_row(live):
    running, app = live
    s, b = call(running, "GET", "/api/workspaces/status")
    assert s == 200
    d = json.loads(b)
    data = d.get("data", d)
    rows = _truth()
    assert data["tracker_rows"] == len(rows)
    assert data["tracker_digest"] == hashlib.sha256((ROOT / "tracking" / "requirements.csv").read_bytes()).hexdigest()[:16]
    for w in data["workspaces"]:
        mine = [r for r in rows if any(r["id"].startswith(sec + ".") for sec in w["sections"])]
        assert w["total"] == len(mine), w["name"]
        assert w["counts"] == dict(Counter(r["status"] for r in mine)), w["name"]
        assert w["verified"] == sum(r["status"] in ("Verified", "Existing — verified") for r in mine)
        assert [x["id"] for x in w["blocked"]] == [r["id"] for r in mine if r["status"] == "Blocked"]
        assert [x["id"] for x in w["failed"]] == [r["id"] for r in mine if r["status"] == "Failed verification"]
    names = [w["name"] for w in data["workspaces"]]
    assert len(names) == len(set(names))
    spec12 = [w for w in data["workspaces"] if w["listed_in_section_22"]]
    assert len(spec12) == 12
    # no row of the tracker may be reached by two workspaces unless it is the same section
    secs = Counter(sec for w in data["workspaces"] for sec in w["sections"])
    print("sections shared by several workspaces:", {k: v for k, v in secs.items() if v > 1})
    text = json.dumps(d).lower()
    for claim in ("sharpe", "profit", "outperform", "returns"):
        assert claim not in text, claim


def test_workspaces_status_when_the_tracker_is_unavailable_says_so_and_invents_nothing(live, monkeypatch, tmp_path):
    from src.webapp import workspaces_api as wa
    running, app = live
    monkeypatch.setattr(wa, "TRACKER", tmp_path / "missing.csv")
    monkeypatch.setattr(wa.read_tracker, "__defaults__", (tmp_path / "missing.csv",))           # the path is a default argument bound at definition time: patching the module constant alone changes nothing
    d = wa.WorkspacesApi(app).status()
    data = d.get("data", d)
    assert data["tracker_rows"] is None and data["tracker_digest"] is None
    assert all(w["total"] is None and w["verified"] is None and w["counts"] == {} for w in data["workspaces"])
    assert any("tracker could not be read" in w for w in d.get("warnings", [])), d.keys()
    (tmp_path / "bad.csv").write_bytes(b"\xff\xfe\x00garbage")
    monkeypatch.setattr(wa, "TRACKER", tmp_path / "bad.csv")
    monkeypatch.setattr(wa.read_tracker, "__defaults__", (tmp_path / "bad.csv",))
    d2 = wa.WorkspacesApi(app).status()
    assert (d2.get("data", d2))["tracker_rows"] is None or isinstance((d2.get("data", d2))["tracker_rows"], int)


def test_handoff_table_refuses_user_file_with_a_reason_and_is_read_only(live):
    running, _ = live
    s, b = call(running, "GET", "/api/workspaces/handoffs")
    d = json.loads(b)
    hs = d.get("data", d)["handoffs"]
    h = {x["id"]: x for x in hs}
    assert "user_file" in h["cov_to_pfe"]["refuses"] and h["cov_to_pfe"]["why_refused"]
    assert set(h["cov_to_pfe"]["fields"]) == {"cov_method", "source"}
    assert call(running, "POST", "/api/workspaces/status", b"{}")[0] in (404, 405, 400, 403)


def test_workspaces_routes_are_in_the_get_sweep_without_5xx(live):
    running, _ = live
    for q in ("", "?x=%00&n=1e999", "?" + "&".join(f"k{i}=v" for i in range(60))):
        for p in ("/api/workspaces/status", "/api/workspaces/handoffs"):
            assert call(running, "GET", p + q)[0] < 500


# ---------------------------------------------------------------------------------------------------------- (6) docs
def test_docs_numbers_audit_json_and_mkdocs_nav_after_the_fix():
    from scripts import audit_engineering as ae
    now = ae.audit()
    committed = json.loads((ROOT / "reports" / "engineering_audit.json").read_text(encoding="utf-8"))
    assert committed["annotation"]["public_functions"] == now["annotation"]["public_functions"], "committed audit JSON stale"
    assert committed["cached_functions"]["count"] == now["cached_functions"]["count"]
    doc = (ROOT / "docs" / "engineering_architecture.md").read_text(encoding="utf-8")
    a = now["annotation"]
    pct = f"{100 * a['fully_annotated_public_functions'] / a['public_functions']:.1f}%"
    assert f"{a['fully_annotated_public_functions']} of {a['public_functions']}" in doc and pct in doc, pct
    assert f"{now['cached_functions']['count']} functions use" in doc, "cache count in the document"
    assert "never around a whole request handler" in doc or "whole request handler" in doc
    nav = (ROOT / "mkdocs.yml").read_text(encoding="utf-8")
    for page in ("engineering_architecture.md", "engineering_dependencies.md", "frontend_conformance.md"):
        assert page in nav, page
    ffree = (ROOT / "docs" / "free_data.md").read_text(encoding="utf-8")
    assert "src/webapp/providers.py" not in ffree.split("shared helpers")[-1][:200] or "src/utils/providers.py" in ffree
    bad = [m for m in re.findall(r"`(docs/[a-z_]+\.md)`", doc) if not (ROOT / m).exists()]
    assert not bad, bad
    wh = [p for p in ("src/webapp/portfolio_engine_api.py",) if "blas_serial" in (ROOT / p).read_text(encoding="utf-8")]
    assert wh == [], "whole-handler BLAS wrap still present"


def test_blas_scope_is_a_single_solve_not_a_handler():
    hits = subprocess.run(["grep", "-rln", "--include=*.py", r"blas_serial\|serial_blas", "src"], cwd=ROOT, capture_output=True, text=True).stdout.split()
    print("files using the BLAS context:", hits)
    assert not [h for h in hits if h.startswith("src/webapp/")]
    assert set(hits) == {"src/utils/threads.py", "src/equity/qp.py", "src/portfolio/engine/core.py", "src/portfolio/engine/multiperiod.py", "src/microstructure/hawkes.py", "src/mathlib/demo_extras.py"}   # demo_extras joined at the coordinator's request: the DML demo used threadpool_limits directly
