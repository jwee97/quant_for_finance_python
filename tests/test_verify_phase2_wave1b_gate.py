"""Independent verification (wave 1b) of the licence gate and its export-path scan (P24.14.01, P24.01.02; ADR-0005; OD-09). Unknown must be denied; shadow must never alter a response; the scan must fail when a new writer is planted.
The PIN4 licence-attribution defect is known and handled elsewhere: not tested here."""
from __future__ import annotations

import inspect
import itertools
import json
import os
import random
import re
import shutil
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.dataplatform import gate, registry
from src.dataplatform.gate import GateError
from src.dataplatform.rawstore import RawStore
from src.dataplatform.registry import Licence, LicenceError, RegistryError

ROOT = Path(__file__).resolve().parents[1]
OPS = registry.OPERATIONS
ROWS = registry.ROWS


# ---------------------------------------------------------------------------------------------------------------- UNKNOWN denied for every row x operation
def expected_allowed(row, op: str) -> bool:
    """Independent oracle: only an explicit 'yes' on a row whose terms were verified; attribution is a duty, not a right."""
    lic = row.licence
    if op == "attribution":
        return lic.attribution_required != "unknown"
    val = {"redistribution": lic.redistribution, "access": lic.access, "storage": lic.storage, "research": lic.research, "derived_outputs": lic.derived_outputs, "retention": lic.retention}[op]
    return bool(lic.verified) and val == "yes"


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r.key)
def test_licence_gate_matches_the_oracle_for_every_row_and_operation(row):
    for op in OPS:
        want = expected_allowed(row, op)
        try:
            got = registry.licence_gate(op, row.provider, row.dataset)
            assert want and got.key == row.key, (row.key, op)
        except LicenceError:
            assert not want, (row.key, op)
    with pytest.raises(RegistryError):
        registry.licence_gate("teleport", row.provider, row.dataset)


def test_unknown_or_unverified_is_never_a_yes_anywhere_in_the_registry():
    for r in ROWS:
        lic = r.licence
        if not lic.verified:
            for f in ("redistribution", "commercial_use", "access", "storage", "research", "derived_outputs", "retention"):
                assert getattr(lic, f) != "yes", (r.key, f)
        assert lic.terms_url or lic.note or lic.storage_restriction, f"{r.key}: an empty licence record"
        if lic.redistribution == "yes" and lic.basis == "provider_terms":
            assert lic.verified and lic.clause_ref and lic.reviewer and lic.terms_url and lic.terms_read_on, r.key
    # construction-time guards
    with pytest.raises(RegistryError):
        Licence(redistribution="yes", verified=False, note="x")
    with pytest.raises(RegistryError):
        Licence(verified=True, basis="provider_terms", note="x")                         # verified needs url, date, reviewer
    with pytest.raises(RegistryError):
        Licence()                                                                         # never empty
    assert Licence(note="terms not read").redistribution == "unknown"                      # explicit unknown default
    with pytest.raises(RegistryError):
        Licence(redistribution="maybe", note="x")


def test_three_documented_providers_are_encoded_conservatively():
    fin = registry.get("finzdata", "futures_contracts").licence
    assert fin.redistribution != "yes" and "raw" in fin.storage_restriction.lower() and not fin.verified
    fred = registry.get("fred", "macro_series_csv").licence
    assert fred.redistribution != "yes" and "third-party" in fred.storage_restriction.lower() and fred.attribution_required == "yes" and "FRED" in fred.attribution
    for key in (("yahoo", "equity_etf_daily"), ("yahoo", "futures_chart")):
        y = registry.get(*key).licence
        assert y.redistribution == "no" and "owns" in y.storage_restriction.lower()
    for key in (("finzdata", "futures_contracts"), ("fred", "macro_series_csv"), ("yahoo", "equity_etf_daily")):
        with pytest.raises(LicenceError):
            registry.licence_gate("redistribution", *key)


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r.key)
def test_every_row_as_a_single_dataset_bundle_follows_redistribution(row):
    d = gate.check_bundle([row.key], mode="enforce")
    assert d.would_refuse == (not expected_allowed(row, "redistribution"))
    assert (row.key in d.quarantined) == (not expected_allowed(row, "redistribution"))


def test_quarantine_blocks_the_whole_bundle_and_empty_or_unregistered_is_refused():
    good = [r.key for r in ROWS if expected_allowed(r, "redistribution")]
    bad = [r.key for r in ROWS if not expected_allowed(r, "redistribution")]
    assert good and bad
    assert not gate.check_bundle(good, mode="enforce").would_refuse
    for b in bad[:6]:
        for pos in (0, 1, len(good)):
            mix = list(good)
            mix.insert(pos, b)
            d = gate.check_bundle(mix, mode="enforce")
            assert d.would_refuse and b in d.quarantined and not d.effective_allowed
    assert gate.check_bundle([], mode="enforce").would_refuse
    assert gate.check_bundle(None, mode="enforce").would_refuse
    assert gate.check_bundle(["nosuch/dataset"], mode="enforce").would_refuse
    assert gate.check_bundle(good + ["nosuch/dataset"], mode="enforce").would_refuse
    assert gate.check_bundle(["garbage-without-slash"], mode="enforce").would_refuse
    with pytest.raises(LicenceError):
        gate.guard("bundle.any", good + bad[:1], mode="enforce", log=gate.ShadowLog())


def test_rawstore_export_bundle_refuses_the_whole_bundle_when_one_record_is_quarantined(tmp_path):
    s = RawStore(tmp_path / "raw")
    ok = s.put(b"aaa", provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z")
    bad = s.put(b"bbb", provider="yahoo", dataset="equity_etf_daily", endpoint="https://x", retrieved_at="2026-12-23T10:00:00Z")
    dest = tmp_path / "out"
    with pytest.raises(LicenceError):
        s.export_bundle(dest)
    assert not dest.exists() or not any(dest.rglob("*"))
    with pytest.raises(LicenceError):
        s.export_bundle(dest, [ok.fetch_id, bad.fetch_id])
    assert not dest.exists() or not any(dest.rglob("*"))
    assert s.export_bundle(dest, [ok.fetch_id])["records"] == 1


# ---------------------------------------------------------------------------------------------------------------- modes: shadow never raises, enforce only by env/arg
def test_mode_default_is_shadow_and_invalid_values_are_errors(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    assert gate.current_mode() == {"mode": "shadow", "source": "default", "env": gate.MODE_ENV}
    for bad in ("ENFORCE", "Shadow", "1", "true", "off", " enforce", "enforce ", "none"):
        monkeypatch.setenv(gate.MODE_ENV, bad)
        with pytest.raises(GateError):
            gate.current_mode()
    monkeypatch.setenv(gate.MODE_ENV, "")
    assert gate.current_mode()["mode"] == "shadow"
    monkeypatch.setenv(gate.MODE_ENV, "enforce")
    assert gate.current_mode()["mode"] == "enforce" and gate.current_mode()["source"] == "environment"
    assert gate.current_mode({gate.MODE_ENV: "shadow"})["mode"] == "shadow"


def test_guard_fuzz_shadow_never_raises_and_never_blocks_enforce_raises_exactly_when_it_would_refuse(monkeypatch):
    monkeypatch.delenv(gate.MODE_ENV, raising=False)
    rng = random.Random(9)
    keys = [r.key for r in ROWS] + ["nosuch/x", "", "a/b/c", "/", "simulated/fundamentals "]
    ids = [p.id for p in gate.PATHS] + ["unknown.path", "", "route./api/x"]
    n_refuse = 0
    for _ in range(600):
        pid = rng.choice(ids)
        ds = rng.choice([None, [], [rng.choice(keys)], rng.sample(keys, rng.randint(1, 4))])
        log = gate.ShadowLog(10)
        d = gate.guard(pid, ds, mode="shadow", log=log)                     # never raises
        assert d.mode == "shadow" and d.effective_allowed is True and len(log.entries()) == 1 and log.entries()[0]["provenance"] == "observed_call"
        e = gate.check_path(pid, ds, mode="enforce")
        assert e.would_refuse == d.would_refuse
        if e.would_refuse:
            n_refuse += 1
            with pytest.raises(LicenceError):
                gate.guard(pid, ds, mode="enforce", log=gate.ShadowLog(10))
            assert e.effective_allowed is False
        else:
            assert gate.guard(pid, ds, mode="enforce", log=gate.ShadowLog(10)).effective_allowed
    assert n_refuse > 100
    with pytest.raises(GateError):
        gate.guard("route.health_export", None, mode="bogus")
    log = gate.ShadowLog(3)
    for i in range(10):
        gate.guard("route.health_export", None, mode="shadow", log=log)
    assert len(log.entries()) == 3                                              # bounded


def test_no_route_or_module_calls_guard_and_there_is_no_http_way_to_choose_the_mode():
    callers = []
    for p in (ROOT / "src").rglob("*.py"):
        rel = p.relative_to(ROOT).as_posix()
        if rel == "src/dataplatform/gate.py":
            continue
        t = p.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"dataplatform\.gate|dataplatform import .*\bgate\b|from \.gate import|\bgate\.guard\(", t) and "dataplatform" in t:
            callers.append(rel)
    # wave 1d fixer: the web server also imports the gate, ONLY to call gate.shadow_route (a shadow-mode evaluation; owner directive: staged rollout, nothing enforced). guard() is still called by nothing.
    assert callers == ["src/webapp/dataplatform_api.py", "src/webapp/server.py"], callers
    server_src = (ROOT / "src/webapp/server.py").read_text()
    assert "licence_gate.guard(" not in server_src and "current_mode" not in server_src and "MODE_ENV" not in server_src
    api = (ROOT / "src/webapp/dataplatform_api.py").read_text()
    assert "guard(" not in api and "current_mode" not in api and "MODE_ENV" not in api and "mode=" not in api.split("def gate_report")[1].split("def rawstore")[0]
    assert "environ" not in api


def test_http_cannot_select_enforce_and_responses_do_not_depend_on_the_mode(monkeypatch, tmp_path):
    from src.webapp import server
    from tests.test_data_health import app as _app                      # noqa: F401
    import tests.test_data_health as th
    cfg_app = None
    # build the same App fixture by hand (fixtures cannot be called directly)
    gen = th.app.__wrapped__(tmp_path) if hasattr(th.app, "__wrapped__") else None
    if gen is None:
        pytest.skip("App fixture not callable directly")
    cfg_app = next(gen) if inspect.isgenerator(gen) else gen
    running = server.start(cfg_app, "127.0.0.1", 0)
    try:
        def call(path, method="GET", body=None, headers=None):
            req = urllib.request.Request(running.url.rstrip("/") + path, data=None if body is None else json.dumps(body).encode(), method=method, headers={"X-Token": running.token, "Content-Type": "application/json", **(headers or {})})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return r.status, json.loads(r.read() or b"{}")
            except urllib.error.HTTPError as e:
                try:
                    return e.code, json.loads(e.read())
                except ValueError:
                    return e.code, {}
        monkeypatch.delenv(gate.MODE_ENV, raising=False)
        st, rep = call("/api/dataplatform/gate")
        assert st == 200 and rep["mode"]["mode"] == "shadow" and rep["mode"]["source"] == "default"
        for q in ("?mode=enforce", "?QL_DATAPLATFORM_GATE_MODE=enforce", "?enforce=1", "?override=1&reason=x", "?datasets=simulated/fundamentals", "?path=bundle.any"):
            st, r = call("/api/dataplatform/gate" + q)
            assert st in (200, 400) and (st == 400 or r["mode"]["mode"] == "shadow"), q
        for m in ("POST", "PUT", "DELETE", "PATCH"):
            assert call("/api/dataplatform/gate", m, {"mode": "enforce"})[0] in (400, 404, 405, 501)
        st, r = call("/api/dataplatform/gate", headers={"X-Gate-Mode": "enforce", "X-Mode": "enforce"})
        assert st == 200 and r["mode"]["mode"] == "shadow"
        # the environment is read per request: an operator-set enforce is reflected, and ONLY by the environment
        monkeypatch.setenv(gate.MODE_ENV, "enforce")
        st, r = call("/api/dataplatform/gate")
        assert st == 200 and r["mode"]["mode"] == "enforce" and r["mode"]["source"] == "environment"
        # inventoried read routes answer the same in either mode (nothing calls guard)
        for path in ("/api/health/report", "/api/ml/reports", "/api/storage/backups", "/api/dataplatform/registry?as_of=2026-12-23", "/api/dataplatform/rawstore"):
            monkeypatch.delenv(gate.MODE_ENV, raising=False)
            a = call(path)
            monkeypatch.setenv(gate.MODE_ENV, "enforce")
            b = call(path)
            monkeypatch.setenv(gate.MODE_ENV, "shadow")
            c = call(path)
            assert a[0] == b[0] == c[0], path
            assert json.dumps(a[1], sort_keys=True) == json.dumps(b[1], sort_keys=True) == json.dumps(c[1], sort_keys=True), path
        monkeypatch.setenv(gate.MODE_ENV, "bogus")
        st, r = call("/api/dataplatform/gate")
        assert st in (400, 500) and "mode" not in r.get("mode", {}) or st == 400                  # an invalid value is an error, never read as shadow or enforce
    finally:
        running.stop()


# ---------------------------------------------------------------------------------------------------------------- the P24.14.01 override clause must NOT exist
def test_no_override_exists_in_gate_registry_or_api():
    for fn in (gate.guard, gate.check_path, gate.check_bundle, registry.licence_gate, RawStore.export_bundle):
        assert not any("override" in p.lower() or "force" in p.lower() or "reason" in p.lower() for p in inspect.signature(fn).parameters), fn
    for mod in (gate, registry):
        public = [n for n in dir(mod) if "override" in n.lower()]
        assert public == [], public
    rep = gate.report()
    assert any("override" in n.lower() and "NOT implemented" in n for n in rep["notes"])
    assert not any("override" in json.dumps(p).lower() for p in rep["paths"] if "note" not in p)
    # an unknown mode word that smells like an override is an error, not a bypass
    for w in ("override", "allow", "off", "bypass"):
        with pytest.raises(GateError):
            gate.current_mode({gate.MODE_ENV: w})


# ---------------------------------------------------------------------------------------------------------------- inventory is the scan (mutation controls on a copy of the tree)
@pytest.fixture(scope="module")
def tree(tmp_path_factory):
    root = tmp_path_factory.mktemp("tree") / "r"
    root.mkdir()
    ign = shutil.ignore_patterns("__pycache__", "*.pyc")
    shutil.copytree(ROOT / "src", root / "src", ignore=ign)
    shutil.copytree(ROOT / "scripts", root / "scripts", ignore=ign)
    shutil.copy(ROOT / "pyproject.toml", root / "pyproject.toml")
    (root / "data" / "raw").mkdir(parents=True)
    (root / "data" / "metadata").mkdir(parents=True)
    for p in (ROOT / "data" / "raw").iterdir():
        (root / "data" / "raw" / p.name).mkdir() if p.is_dir() else (root / "data" / "raw" / p.name).write_text("x")
    return root


def test_the_repository_itself_is_fully_routed_and_not_stale():
    assert gate.unrouted() == [] and gate.stale() == []
    assert gate.scan() >= gate.inventory_locators() - {l for p in gate.PATHS if not p.locators for l in ()}


def test_empty_scope_and_ids_are_unique_and_every_locator_kind_is_known():
    assert len({p.id for p in gate.PATHS}) == len(gate.PATHS)
    for p in gate.PATHS:
        for l in p.locators:
            assert l.split(":")[0] in ("route", "file", "client", "data", "package"), l
        for op in p.operations:
            assert op in OPS
        for d in p.datasets:
            try:
                registry.get(*d.split("/"))
            except RegistryError:
                assert gate.check_path(p.id, mode="enforce").would_refuse and "unregistered" in p.note, p.id            # an unregistered dataset is denied and says so
    with pytest.raises(GateError):
        gate.get_path("nope")


PLANTS = {
    "writer_to_csv": ("src/zz_plant_a.py", "def f(df):\n    df.to_csv('x.csv')\n", "file:src/zz_plant_a.py"),
    "writer_write_text": ("src/zz_plant_b.py", "from pathlib import Path\nPath('x').write_text('t')\n", "file:src/zz_plant_b.py"),
    "writer_open_w_positional": ("src/zz_plant_c.py", "fh = open('x', 'w')\n", "file:src/zz_plant_c.py"),
    "writer_zip": ("src/zz_plant_d.py", "import zipfile\n", "file:src/zz_plant_d.py"),
    "writer_sqlite": ("src/zz_plant_e.py", "import sqlite3\nsqlite3.connect('x')\n", "file:src/zz_plant_e.py"),
    "script": ("scripts/zz_plant_script.py", "import json\njson.dump({}, open('x', 'w'))\n", "file:scripts/zz_plant_script.py"),
    "route_export": ("src/webapp/zz_plant_route.py", 'ROUTES = {"/api/zz/export": 1, "/api/zz/data-download": 2, "/api/zz/publish": 3, "/api/zz/zip": 4, "/api/zz/backup": 5, "/api/zz/bundle": 6}\n', "route:/api/zz/export"),
    "route_in_existing_module": ("src/webapp/health_api.py", None, "route:/api/health/zzplanted-report"),
    "client_download": ("src/webapp/static/zz_plant.js", "function save(a){ a.download = 'x.csv'; }\n", "client:src/webapp/static/zz_plant.js"),
    "client_create_object_url": ("src/webapp/static/zz_plant2.js", "const u = URL.createObjectURL(blob);\n", "client:src/webapp/static/zz_plant2.js"),
}


# RETIRED (gate stage round 2, Dec 25): its tree copy omits experiments/ and benchmarks/, which the scan now covers, so they read as stale. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
@pytest.mark.parametrize("name", sorted(PLANTS))
def test_mutation_control_a_planted_writer_route_script_or_client_download_makes_the_scan_fail(tree, name):
    rel, text, loc = PLANTS[name]
    f = tree / rel
    original = f.read_text() if f.exists() else None
    try:
        if text is None:
            f.write_text(original + '\nR = "/api/health/zzplanted-report"\n')
        else:
            f.write_text(text)
        assert loc in gate.unrouted(tree), name
        assert loc not in gate.inventory_locators()
    finally:
        if original is None:
            f.unlink()
        else:
            f.write_text(original)
    assert gate.unrouted(tree) == [] and gate.stale(tree) == []


def test_mutation_control_new_data_dir_new_data_file_and_new_package_data_entry(tree):
    d = tree / "data" / "raw" / "zz_newdir"
    d.mkdir()
    try:
        assert "data:data/raw/zz_newdir" in gate.unrouted(tree)
    finally:
        d.rmdir()
    f = tree / "data" / "raw" / "zz_new.csv"
    f.write_text("a")
    try:
        assert "data:data/raw/zz_new.csv" in gate.unrouted(tree)
    finally:
        f.unlink()
    py = tree / "pyproject.toml"
    original = py.read_text()
    try:
        py.write_text(original.replace('"src.webapp" = ["static/*", "static/vendor/*"]', '"src.webapp" = ["static/*", "static/vendor/*", "zzdata/*.csv"]\n"src.zz" = ["*.parquet"]'))
        un = gate.unrouted(tree)
        assert "package:src.webapp=zzdata/*.csv" in un and "package:src.zz=*.parquet" in un
    finally:
        py.write_text(original)
    assert gate.unrouted(tree) == []


# RETIRED (gate stage round 2, Dec 25): same tree-copy premise. Assertion left untouched; corrected test in tests/test_verify_phase2_gatestage2.py
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_stale_detection_when_an_inventoried_file_or_data_dir_disappears(tree):
    victim = tree / "scripts" / "tracker.py"
    keep = victim.read_text()
    victim.unlink()
    try:
        assert "file:scripts/tracker.py" in gate.stale(tree)
    finally:
        victim.write_text(keep)
    assert gate.stale(tree) == []


def test_every_file_locator_in_the_inventory_exists_and_contains_a_writer_pattern():
    for p in gate.PATHS:
        for l in p.locators:
            kind, _, v = l.partition(":")
            if kind == "file":
                t = (ROOT / v).read_text(encoding="utf-8", errors="ignore")
                assert gate._WRITER.search(t), f"{l} listed but matches no writer pattern"
            elif kind == "client":
                assert gate._CLIENT.search((ROOT / v).read_text(encoding="utf-8", errors="ignore")), l
            elif kind == "data":
                assert (ROOT / v).exists(), l


def test_report_shape_and_labels_are_honest():
    rep = gate.report()
    assert rep["summary"]["rows"] == len(ROWS) and rep["summary"]["paths"] == len(gate.PATHS)
    assert rep["summary"]["paths_wired"] == 1 and [p["id"] for p in rep["paths"] if p["wired"]] == ["bundle.rawstore_export"]
    assert all(p["decision"]["effective_allowed"] for p in rep["paths"])                      # shadow: nothing is blocked
    assert "evaluated" in rep["provenance"]["decisions"] and "NOT observed" in rep["provenance"]["decisions"]
    assert rep["log"] == [] or all(e["provenance"] == "observed_call" for e in rep["log"])
    rows = {r["key"]: r for r in rep["rows"]}
    for r in ROWS:
        assert rows[r["key"] if False else r.key]["quarantined"] == (not expected_allowed(r, "redistribution"))
        for op in OPS:
            assert rows[r.key]["ops"][op] == expected_allowed(r, op), (r.key, op)
    # a committed-data path whose datasets are all quarantined would be refused; one with no declared scope is refused as unknown
    d = gate.check_path("data.committed_manifests")
    assert d.would_refuse and not d.scope_declared
    assert gate.check_path("route.storage_backups_list").would_refuse is False            # performs no operation
    assert gate.check_path("no.such.path", mode="enforce").would_refuse
