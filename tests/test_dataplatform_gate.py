"""The licence gate (P24.14.01, P24.01.02, OD-09): unknown is denied for every operation and row, a row whose terms were not read grants nothing, every writer and export path is in the inventory (the scan fails
on a new unrouted one), shadow mode changes no response, a quarantined dataset blocks a bundle, and mutation controls prove each test can fail. No network."""
from __future__ import annotations

import socket
from dataclasses import replace
from pathlib import Path

import pytest

from src.dataplatform import gate as G
from src.dataplatform import registry as R
from src.dataplatform.rawstore import RawStore
from src.webapp.api import ApiError
from tests.test_data_health import app  # noqa: F401  (the fixture builds an App over a temporary root)

ROOT = Path(__file__).resolve().parents[1]
OPS = tuple(o for o in R.OPERATIONS if o != "attribution")


@pytest.fixture(autouse=True)
def no_network_and_clean_log(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.delenv(G.MODE_ENV, raising=False)
    G.LOG.clear()
    yield
    G.LOG.clear()


def _granting(row: R.ProviderRow) -> R.ProviderRow:
    lic = R.Licence(terms_url="https://example.invalid/terms", terms_read_on="2026-12-23", verified=True, reviewer="test", reviewed_on="2026-12-23", clause_ref="test clause",
                    **{f: "yes" for f in R.RIGHT_FIELDS}, attribution_required="no")
    return replace(row, licence=lic)


# ------------------------------------------------------------------------------------------------------------- unknown is denied
def test_unknown_is_denied_for_every_operation_and_every_row():
    n = 0
    for row in R.ROWS:
        for op in OPS:
            value = getattr(row.licence, op)
            n += 1
            if value == "yes" and row.licence.verified:
                assert R.licence_gate(op, row.provider, row.dataset) is row
            else:
                with pytest.raises(R.LicenceError):
                    R.licence_gate(op, row.provider, row.dataset)          # unknown and no are both refused
    assert n == len(R.ROWS) * len(OPS) == 33 * 6


def test_a_row_whose_terms_were_not_read_grants_nothing():
    unread = [r for r in R.ROWS if not r.licence.verified and r.licence.basis == "provider_terms"]
    assert len(unread) >= 20
    for r in unread:
        assert not any(r.licence.permits(op) for op in R.OPERATIONS if op != "attribution"), r.key
        assert R.quarantined(r.provider, r.dataset)
        for op in OPS:
            d = G._evaluate("probe", (op,), (r.key,), "enforce", True)
            assert d.would_refuse and not d.effective_allowed, (r.key, op)


def test_unregistered_dataset_and_undeclared_scope_are_denied():
    d = G.check_path("route.health_export", ("nobody/nothing",))
    assert d.would_refuse and "not in the provider registry" in d.refusals[0]["reason"]
    d = G.check_path("route.health_export")                                      # no datasets declared: scope unknown
    assert d.would_refuse and not d.scope_declared and "scope unknown" in d.refusals[0]["reason"]
    d = G.check_path("route.nonexistent")
    assert d.would_refuse and not d.registered


def test_licence_record_rules_for_reviewer_and_clause_are_enforced_and_backward_compatible():
    old = R.Licence(note="terms not read")                                          # the earlier constructor call still works
    assert old.reviewer == old.clause_ref == old.quotation == "" and not old.permits("redistribution")
    base = dict(terms_url="https://example.invalid/t", terms_read_on="2026-12-23", verified=True)
    with pytest.raises(R.RegistryError, match="who reviewed"):
        R.Licence(**base)
    with pytest.raises(R.RegistryError, match="clause"):
        R.Licence(**base, reviewer="x", redistribution="yes")
    with pytest.raises(R.RegistryError, match="at most"):
        R.Licence(**base, reviewer="x", clause_ref="c", quotation="q" * (R.MAX_QUOTE + 1))
    ok = R.Licence(**base, reviewer="x", clause_ref="c", redistribution="yes", quotation="q" * R.MAX_QUOTE)
    assert ok.permits("redistribution") and ok.reviewed_on == ""
    with pytest.raises(R.RegistryError):
        R.Licence(note="n", redistribution="yes")                                    # unread cannot grant


def test_every_verified_row_names_reviewer_and_every_yes_names_a_clause():
    verified = [r for r in R.ROWS if r.licence.verified and r.licence.basis == "provider_terms"]
    assert len(verified) == 6
    for r in verified:
        assert r.licence.reviewer and r.licence.reviewed_on == r.licence.terms_read_on, r.key
        if any(getattr(r.licence, f) == "yes" for f in R.RIGHT_FIELDS):
            assert r.licence.clause_ref, r.key
    quotes = [r.licence.quotation for r in R.ROWS if r.licence.quotation]
    assert quotes and all(len(q) <= R.MAX_QUOTE for q in quotes)


# ------------------------------------------------------------------------------------------------------------- the scan
SECTION_9_4 = ("route:/api/health/export", "route:/api/research/export", "route:/api/fund/pit/export", "route:/api/storage/backup", "client:src/webapp/static/app.js", "file:src/framework/tearsheet.py",
               "file:src/framework/dashboard.py", "file:src/ml/model_report.py", "file:src/dataplatform/rawstore.py", "data:data/raw/macro", "data:data/raw/text", "data:data/raw/SPY.csv", "data:data/metadata",
               "package:src.assets.free_data=*.csv", "file:scripts/tracker.py")


def test_scan_lists_every_export_path_of_section_9_4_and_none_is_unrouted():
    found = G.scan()
    for loc in SECTION_9_4:
        assert loc in found, f"the scan no longer finds {loc}"
        assert loc in G.inventory_locators(), f"{loc} is not in the gate inventory"
    assert G.unrouted() == [], f"writer or export paths with no operation mapping: {G.unrouted()}"
    assert G.stale() == [], f"inventory entries the scan no longer finds: {G.stale()}"
    scripts = [f for f in found if f.startswith("file:scripts/")]
    assert len(scripts) >= 41 and len([f for f in found if f.startswith("file:src/")]) >= 80


def test_every_inventory_path_has_a_known_operation_and_known_datasets_or_none():
    for p in G.PATHS:
        assert all(op in R.OPERATIONS for op in p.operations), p.id
        for key in p.datasets:
            provider, _, dataset = key.partition("/")
            if p.id != "data.committed_fomc_text":
                R.get(provider, dataset)                                              # a declared dataset exists in the registry
        assert p.locators or p.id == "bundle.any", p.id
    assert [p.id for p in G.PATHS if p.wired] == ["bundle.rawstore_export"]


def _tree(tmp_path: Path) -> Path:
    for sub in ("src/webapp/static", "scripts", "data/raw", "data/metadata"):
        (tmp_path / sub).mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text("[tool.setuptools.package-data]\n", encoding="utf-8")
    return tmp_path


def test_mutation_a_new_unrouted_export_route_writer_script_client_or_data_dir_fails_the_scan(tmp_path):
    root = _tree(tmp_path)
    assert G.unrouted(root) == []
    (root / "src" / "webapp" / "new_api.py").write_text('ROUTES = {"/api/thing/export": 1}\n', encoding="utf-8")
    (root / "src" / "newwriter.py").write_text("def f(df):\n    df.to_csv('x.csv')\n", encoding="utf-8")
    (root / "scripts" / "dump.py").write_text("import json\njson.dump({}, open('x', 'w'))\n", encoding="utf-8")
    (root / "src" / "webapp" / "static" / "x.js").write_text("a.download = 'x.csv';\n", encoding="utf-8")
    (root / "data" / "raw" / "newvendor").mkdir()
    (root / "data" / "raw" / "newvendor" / "a.csv").write_text("a\n", encoding="utf-8")
    (root / "pyproject.toml").write_text('[tool.setuptools.package-data]\n"src.x" = ["data/*.csv"]\n', encoding="utf-8")
    assert G.unrouted(root) == ["client:src/webapp/static/x.js", "data:data/raw/newvendor", "file:scripts/dump.py", "file:src/newwriter.py", "package:src.x=data/*.csv", "route:/api/thing/export"]


def test_mutation_removing_an_inventory_entry_makes_the_real_scan_fail(monkeypatch):
    monkeypatch.setattr(G, "PATHS", tuple(p for p in G.PATHS if p.id != "route.health_export"))
    assert G.unrouted() == ["route:/api/health/export"]
    monkeypatch.setattr(G, "PATHS", G.PATHS + (G._P("ghost", "route", "x", ("route:/api/ghost/export",), ("derived_outputs",)),))
    assert G.stale() == ["route:/api/ghost/export"]


def test_the_scan_is_textual_and_says_so():
    assert "not reviewed line by line" in G.CLASSIFICATION
    assert all("classification" in p.as_dict() for p in G.PATHS)


# ------------------------------------------------------------------------------------------------------------- shadow and enforce
def test_default_mode_is_shadow_and_enforce_needs_explicit_configuration(monkeypatch):
    assert G.current_mode() == {"mode": "shadow", "source": "default", "env": G.MODE_ENV}
    monkeypatch.setenv(G.MODE_ENV, "enforce")
    assert G.current_mode()["mode"] == "enforce" and G.current_mode()["source"] == "environment"
    for bad in ("Enforce", "on", "off", "shadow2"):
        monkeypatch.setenv(G.MODE_ENV, bad)
        with pytest.raises(G.GateError):
            G.current_mode()


def test_shadow_mode_records_what_would_be_refused_and_never_changes_a_response():
    log = G.ShadowLog()
    d = G.guard("data.committed_etf_csv", mode="shadow", log=log)                      # yahoo: quarantined, would be refused
    assert d.would_refuse and d.effective_allowed and d.mode == "shadow"
    e = log.entries()
    assert len(e) == 1 and e[0]["provenance"] == "observed_call" and e[0]["would_refuse"] is True and e[0]["at"].endswith("Z")
    for pid in (p.id for p in G.PATHS):                                                # no path, however refused, raises in shadow
        assert G.guard(pid, mode="shadow", log=log).effective_allowed
    assert G.guard("not.a.path", mode="shadow", log=log).effective_allowed


def test_enforce_mode_raises_exactly_when_the_decision_is_a_refusal():
    with pytest.raises(R.LicenceError, match="refused by the licence gate"):
        G.guard("data.committed_etf_csv", mode="enforce", log=G.ShadowLog())
    with pytest.raises(R.LicenceError):
        G.guard("route.health_export", mode="enforce", log=G.ShadowLog())               # scope not declared: denied
    ok = G.guard("route.health_export", ("simulated/fundamentals",), mode="enforce", log=G.ShadowLog())
    assert not ok.would_refuse and ok.effective_allowed
    with pytest.raises(R.LicenceError):
        G.guard("route.health_export", ("simulated/fundamentals", "fred/macro_series_csv"), mode="enforce", log=G.ShadowLog())


# RETIRED (gate stage round 4, Dec 25): superseded premise, assertion left untouched. The server now calls route_precheck/route_guard (enforce only under a validated activation record) and gate.py itself reads the activation record; replacement in tests/test_verify_phase2_gatestage4.py.
@pytest.mark.skip(reason="RETIRED: superseded premise (see the comment above)")
def test_no_existing_route_or_module_calls_the_guard():
    callers = []
    for p in (ROOT / "src").rglob("*.py"):
        t = p.read_text(encoding="utf-8")
        if p.relative_to(ROOT).as_posix() != G.SELF and ("dataplatform.gate" in t or "dataplatform import gate" in t):
            callers.append(p.relative_to(ROOT).as_posix())
    # the read-only report, and (wave 1d fixer, owner directive: staged rollout, shadow first) the web server, which only calls shadow_route(): a SHADOW evaluation, never enforced, never raises
    assert callers == ["src/webapp/dataplatform_api.py", "src/webapp/server.py"]
    assert "guard(" not in (ROOT / "src" / "webapp" / "dataplatform_api.py").read_text(encoding="utf-8")
    server = (ROOT / "src" / "webapp" / "server.py").read_text(encoding="utf-8")
    assert "licence_gate.shadow_route(" in server and "gate.guard(" not in server


# ------------------------------------------------------------------------------------------------------------- quarantine and bundles
def test_a_quarantined_dataset_blocks_a_bundle_that_includes_it():
    assert not G.check_bundle(["simulated/fundamentals"]).would_refuse
    d = G.check_bundle(["simulated/fundamentals", "yahoo/equity_etf_daily", "sec_edgar/companyfacts"])
    assert d.would_refuse and set(d.quarantined) == {"yahoo/equity_etf_daily", "sec_edgar/companyfacts"}
    assert G.check_bundle([]).would_refuse                                              # an undeclared bundle is unknown, so denied
    with pytest.raises(R.LicenceError):
        G.guard("bundle.any", ("simulated/fundamentals", "yahoo/equity_etf_daily"), mode="enforce", log=G.ShadowLog())
    clean = R.get("treasury_fiscaldata", "average_interest_rates")                     # redistribution yes on verified terms: not quarantined
    assert not R.quarantined(clean.provider, clean.dataset) and not G.check_bundle([clean.key]).would_refuse


def test_rawstore_export_bundle_still_refuses_a_quarantined_record_and_writes_nothing(tmp_path):
    s = RawStore(tmp_path / "store")
    s.put(b"{}", provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z")
    s.put(b"{}", provider="sec_edgar", dataset="companyfacts", endpoint="https://data.sec.gov/x", retrieved_at="2026-12-23T10:00:00Z")
    with pytest.raises(R.LicenceError):
        s.export_bundle(tmp_path / "out")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").rglob("*"))


def test_committed_data_with_unconfirmed_redistribution_is_reported_and_unregistered_data_is_denied():
    etf = G.check_path("data.committed_etf_csv")
    assert etf.would_refuse and etf.quarantined == ("yahoo/equity_etf_daily",)
    fomc = G.check_path("data.committed_fomc_text")
    assert fomc.would_refuse and "not in the provider registry" in fomc.refusals[0]["reason"]
    p = G.get_path("data.committed_etf_csv")
    assert "NOT verified" in p.note and not p.wired


# ------------------------------------------------------------------------------------------------------------- mutation controls
def test_mutation_flipping_a_licence_flag_changes_the_decision(monkeypatch):
    before = G.check_path("data.committed_etf_csv", mode="enforce")
    assert before.would_refuse
    row = R.get("yahoo", "equity_etf_daily")
    monkeypatch.setitem(R._BY_KEY, row.key, _granting(row))                              # grant redistribution and derived outputs on verified terms
    after = G.check_path("data.committed_etf_csv", mode="enforce")
    assert not after.would_refuse and after.effective_allowed and after.quarantined == ()
    monkeypatch.setitem(R._BY_KEY, row.key, replace(_granting(row), licence=replace(_granting(row).licence, redistribution="no")))
    assert G.check_path("data.committed_etf_csv", mode="enforce").would_refuse
    monkeypatch.setitem(R._BY_KEY, row.key, replace(_granting(row), licence=replace(_granting(row).licence, redistribution="unknown")))
    assert G.check_path("data.committed_etf_csv", mode="enforce").would_refuse


def test_mutation_unread_terms_cannot_be_flipped_to_a_grant():
    row = R.get("yahoo", "equity_etf_daily")
    with pytest.raises(R.RegistryError):
        replace(row.licence, redistribution="yes")                                      # verified is False: refused at construction


def test_mutation_removing_a_registry_row_makes_its_datasets_denied(monkeypatch):
    assert not G.check_path("route.health_export", ("simulated/fundamentals",)).would_refuse
    monkeypatch.delitem(R._BY_KEY, "simulated/fundamentals")
    d = G.check_path("route.health_export", ("simulated/fundamentals",))
    assert d.would_refuse and "not in the provider registry" in d.refusals[0]["reason"]


# ------------------------------------------------------------------------------------------------------------- API
def test_gate_route_is_mounted_read_only_and_labels_provenance(app):  # noqa: F811
    assert "/api/dataplatform/gate" in app.extra_get and "/api/dataplatform/gate" not in app.extra_post
    r = app.extra_get["/api/dataplatform/gate"]({})
    assert r["mode"]["mode"] == "shadow" and r["scan"]["unrouted"] == [] and r["scan"]["stale"] == []
    assert r["summary"]["paths"] == len(G.PATHS) and r["summary"]["rows"] == len(R.ROWS) and r["summary"]["paths_wired"] == 1
    assert "evaluated" in r["provenance"]["decisions"] and "observed_call" in r["provenance"]["log"] and r["log"] == []
    assert any("override logged" in n and "NOT implemented" in n for n in r["notes"])
    sim = next(x for x in r["rows"] if x["key"] == "simulated/fundamentals")
    yahoo = next(x for x in r["rows"] if x["key"] == "yahoo/equity_etf_daily")
    assert sim["ops"]["redistribution"] and not sim["quarantined"] and yahoo["quarantined"] and not any(yahoo["ops"].values())
    G.guard("data.committed_etf_csv")
    assert app.extra_get["/api/dataplatform/gate"]({})["log"][0]["provenance"] == "observed_call"
    with pytest.raises(ApiError):
        app.extra_get["/api/dataplatform/gate"]({"mode": "enforce"})                       # the route takes no setting: the mode cannot be changed over HTTP


def test_gate_route_reports_a_bad_mode_configuration_as_an_error(app, monkeypatch):  # noqa: F811
    monkeypatch.setenv(G.MODE_ENV, "bogus")
    with pytest.raises(ApiError):
        app.extra_get["/api/dataplatform/gate"]({})
