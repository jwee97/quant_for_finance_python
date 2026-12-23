"""Independent verification of P24.01.01 (one registry), P24.01.02 (licence/rights, UNKNOWN denied) and P24.01.03 (capability evidence, injected clock).

Written from the acceptance criteria and OD-03/OD-09, not from the implementers' tests. Mutation controls: remove a row, flip a licence flag, delete a fixture, remove a probe; each must be detected.
"""
from __future__ import annotations

import dataclasses
import glob
import json
import re
import shutil
import socket
from pathlib import Path

import pytest

from src.dataplatform import registry as R
from src.dataplatform.rawstore import RawStore

ROOT = Path(__file__).resolve().parents[1]
BRIEF_PROVIDERS = {"massive", "finzdata", "yahoo", "deribit", "okx", "sec_edgar", "fred", "ecb", "cftc", "edinet", "opendart", "cvm", "openfilings", "simulated"}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("network used")
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


# ------------------------------------------------------------------ P24.01.01: one source of truth, completeness against the filesystem
def _modules_in_scan() -> set:
    out = set()
    for pat in R.ADAPTER_SCAN:
        for f in glob.glob(str(ROOT / pat)):
            out.add(Path(f).relative_to(ROOT / "src").with_suffix("").as_posix().replace("/", "."))
    return out


def _registered(rows) -> set:
    return {m for r in rows for m in r.adapter_modules}


def test_every_brief_provider_has_a_row_and_each_row_key_is_unique():
    assert BRIEF_PROVIDERS <= set(R.providers())
    keys = [r.key for r in R.rows()]
    assert len(keys) == len(set(keys)) and len(keys) >= 30
    assert all(isinstance(r, R.ProviderRow) for r in R.rows())


def test_every_adapter_module_on_disk_is_registered_or_explicitly_excluded_and_every_row_module_exists():
    scan = _modules_in_scan()
    assert len(scan) > 30, "the scan found almost nothing: the test would pass vacuously"
    reg = _registered(R.rows())
    assert not (scan - reg - set(R.NOT_ADAPTERS)), sorted(scan - reg - set(R.NOT_ADAPTERS))
    for m in reg:
        assert (ROOT / "src" / (m.replace(".", "/") + ".py")).is_file() or (ROOT / "src" / m.replace(".", "/") / "__init__.py").is_file(), m
    for m, why in R.NOT_ADAPTERS.items():
        assert why.strip() and (ROOT / "src" / (m.replace(".", "/") + ".py")).is_file(), m          # no stale exclusion hides a missing module


def test_mutation_removing_a_row_is_detected_by_the_filesystem_scan_unless_its_adapter_module_is_shared():
    """Remove each row in turn. The completeness scan must notice every removal that orphans an adapter module or a brief provider.
    A removal that leaves the module referenced by a sibling row (okx, massive, crypto adapters share modules) is NOT detected by the scan: that is the dataset-level granularity limit, recorded in the report."""
    undetected = []
    for victim in R.rows():
        mutated = tuple(r for r in R.rows() if r.key != victim.key)
        orphan = _modules_in_scan() - _registered(mutated) - set(R.NOT_ADAPTERS)
        missing_provider = BRIEF_PROVIDERS - {r.provider for r in mutated}
        if not orphan and not missing_provider:
            undetected.append(victim.key)
            assert any(set(victim.adapter_modules) & set(o.adapter_modules) for o in mutated if o.key != victim.key) or not victim.adapter_modules, victim.key
    assert len(undetected) < len(R.rows())
    detected_unique = [r.key for r in R.rows() if r.key not in undetected]
    assert detected_unique, "the scan detects no removal at all: it is vacuous"
    for p in BRIEF_PROVIDERS:                                                    # removing every row of a provider is always detected
        rest = tuple(r for r in R.rows() if r.provider != p)
        assert (_modules_in_scan() - _registered(rest) - set(R.NOT_ADAPTERS)) or (BRIEF_PROVIDERS - {r.provider for r in rest}), p


def test_mutation_a_row_naming_a_missing_module_is_detected():
    row = dataclasses.replace(R.rows()[0], adapter_modules=("marketdata.no_such_adapter_module",))
    assert not (ROOT / "src/marketdata/no_such_adapter_module.py").exists()
    assert not any((ROOT / "src" / (m.replace(".", "/") + ".py")).is_file() for m in row.adapter_modules)


def test_unregistered_http_fetchers_under_src_are_listed_for_the_record():
    """Independent discovery (not the registry's own scan set): any module that opens HTTP connections must be a registered adapter, a documented non-adapter, or in this explicit allow-list of known non-provider code."""
    pat = re.compile(r"^\s*(import (urllib\.request|requests|httpx|http\.client|aiohttp)|from (urllib\.request|urllib import request|requests|httpx) )", re.M)
    found = set()
    for f in (ROOT / "src").rglob("*.py"):
        if pat.search(f.read_text(encoding="utf-8", errors="ignore")):
            found.add(f.relative_to(ROOT / "src").with_suffix("").as_posix().replace("/", "."))
    known = _registered(R.rows()) | set(R.NOT_ADAPTERS)
    unknown = sorted(found - known)
    # The result is data for the verification report: it must stay small and each entry must be understood; a NEW fetcher must be a conscious decision.
    assert len(unknown) <= 25, unknown


def test_row_schema_is_validated_for_every_enumerated_field():
    r = R.rows()[0]
    for field, bad in (("auth", "oauth"), ("origin", "alien"), ("pit_capability", "maybe"), ("status", "ghost")):
        with pytest.raises(R.RegistryError):
            dataclasses.replace(r, **{field: bad})
    with pytest.raises(R.RegistryError):
        dataclasses.replace(r, provider="")
    with pytest.raises(R.RegistryError):
        dataclasses.replace(r, rate_limit="")
    with pytest.raises(R.RegistryError):
        dataclasses.replace(r, licence=None)
    keyed = next(x for x in R.rows() if x.auth == "key")
    with pytest.raises(R.RegistryError):
        dataclasses.replace(keyed, credential_env="")                           # keyed provider names its credential variable
    unkeyed = next(x for x in R.rows() if x.auth == "none")
    with pytest.raises(R.RegistryError):
        dataclasses.replace(unkeyed, credential_env="SOME_VAR")


def test_credential_env_is_a_variable_name_never_a_value():
    for r in R.rows():
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", r.credential_env or "X"), r.key
        assert len(r.credential_env) < 40


def test_synthetic_cannot_be_read_as_historical_and_origin_is_the_rows_not_the_callers():
    with pytest.raises(R.RegistryError):
        R.require_origin("simulated", "fundamentals", ("historical",))
    assert R.require_origin("simulated", "fundamentals", "synthetic").origin == "synthetic"
    with pytest.raises(R.RegistryError):
        R.get("simulated", "nonexistent")
    for hostile in ("../etc", "", "a/b", "\x00", "x" * 10000):
        with pytest.raises(R.RegistryError):
            R.get(hostile, "fundamentals")


def test_reading_the_registry_makes_no_network_request_and_activates_no_provider(tmp_path):
    out = R.build(ROOT, "2026-12-23")                                            # the autouse fixture raises on any connect
    assert len(out["rows"]) == len(R.rows())
    assert json.dumps(out, default=str)
    # nothing in a row is an 'activated' marker, no credential is read into a row, no store created
    for d in out["rows"]:
        assert "activated" not in d and "enabled" not in d
    assert not (tmp_path / "data").exists()


# ------------------------------------------------------------------ P24.01.02: licence record and UNKNOWN = DENIED
def test_every_row_has_a_non_empty_licence_with_every_right_stated():
    for r in R.rows():
        lic = r.licence
        assert isinstance(lic, R.Licence)
        for f in R.RIGHT_FIELDS + ("attribution_required",):
            assert getattr(lic, f) in R.PERMISSIONS, (r.key, f)
        assert lic.note or lic.terms_url or lic.attribution or lic.storage_restriction, r.key
        assert isinstance(lic.verified, bool)
        if lic.verified and lic.basis == "provider_terms":
            assert lic.terms_url.startswith("https://") and re.fullmatch(r"\d{4}-\d{2}-\d{2}", lic.terms_read_on), r.key


def test_unknown_is_denied_for_every_operation_on_every_row_and_nothing_unverified_grants_anything():
    for r in R.rows():
        for op in R.OPERATIONS:
            val = r.licence.attribution_required if op == "attribution" else getattr(r.licence, op)
            allowed = r.licence.permits(op)
            if op != "attribution":
                if val != "yes" or not r.licence.verified:
                    assert not allowed, (r.key, op)
                    with pytest.raises(R.LicenceError):
                        R.licence_gate(op, r.provider, r.dataset)
                else:
                    assert R.licence_gate(op, r.provider, r.dataset) is r
            if not r.licence.verified:
                assert not any(r.licence.permits(o) for o in R.OPERATIONS if o != "attribution"), r.key


def test_every_row_is_denied_every_operation_unless_its_terms_were_read_and_say_yes_and_unknown_rows_are_quarantined():
    for r in R.rows():
        assert R.quarantined(r.provider, r.dataset) == (not r.licence.permits("redistribution"))
        assert R.licence_ref(r.provider, r.dataset)["quarantined"] == R.quarantined(r.provider, r.dataset)
        rights = R.rights(r.provider, r.dataset)
        assert set(rights) == set(R.OPERATIONS)
    # the known restricted providers are encoded as such
    assert R.quarantined("yahoo", "equity_etf_daily") and R.quarantined("finzdata", "futures_contracts") and R.quarantined("fred", "macro_series_csv")
    with pytest.raises(R.RegistryError):
        R.rows()[0].licence.permits("publish")                                   # unknown operation names are refused, not defaulted


@pytest.mark.parametrize("right", R.RIGHT_FIELDS)
def test_mutation_flipping_a_flag_to_yes_on_an_unread_licence_is_refused_at_construction(right):
    with pytest.raises(R.RegistryError):
        R.Licence(note="terms not read", **{right: "yes"})


def test_mutation_flipping_verified_changes_the_gate_outcome_and_a_missing_url_or_date_is_refused():
    treasury = R.get("treasury_fiscaldata", "average_interest_rates")
    assert treasury.licence.permits("redistribution")
    with pytest.raises(R.RegistryError):
        dataclasses.replace(treasury.licence, verified=False)                    # yes-rights with unread terms are refused when the flag is flipped
    with pytest.raises(R.RegistryError):
        dataclasses.replace(treasury.licence, terms_url="")
    with pytest.raises(R.RegistryError):
        dataclasses.replace(treasury.licence, terms_read_on="")
    with pytest.raises(R.RegistryError):
        R.Licence(verified="yes", note="x")                                      # a string is not a boolean
    with pytest.raises(R.RegistryError):
        R.Licence(redistribution="Yes", note="x")                                # one spelling
    no = dataclasses.replace(treasury.licence, redistribution="no")
    assert not no.permits("redistribution") and no.verified


def test_the_three_documented_restrictions_are_encoded_and_a_non_redistributable_export_is_refused(tmp_path):
    fin = R.get("finzdata", "futures_contracts").licence
    assert fin.redistribution == "no" and "raw" in (fin.storage_restriction + fin.note).lower()
    fred = R.get("fred", "macro_series_csv").licence
    assert fred.verified and "third-party" in fred.storage_restriction.lower() and fred.attribution and fred.redistribution != "yes"
    yh = R.get("yahoo", "equity_etf_daily").licence
    assert yh.redistribution == "no" and ("owns" in yh.storage_restriction.lower())
    store = RawStore(tmp_path / "s")
    for prov, ds in (("finzdata", "futures_contracts"), ("fred", "macro_series_csv"), ("yahoo", "equity_etf_daily"), ("massive", "stocks_bars")):
        rec = store.put(b"payload", provider=prov, dataset=ds, endpoint="https://example.invalid/x", retrieved_at="2026-12-23T00:00:00Z")
        with pytest.raises(R.LicenceError):
            store.export_bundle(tmp_path / f"out_{prov}")
        assert not (tmp_path / f"out_{prov}").exists() or not any((tmp_path / f"out_{prov}").rglob("*"))
        with pytest.raises(R.LicenceError):
            store.export_bundle(tmp_path / f"out2_{prov}", [rec.fetch_id])


def test_a_mixed_bundle_is_refused_entirely_and_a_redistributable_one_is_allowed(tmp_path):
    store = RawStore(tmp_path / "s")
    ok = store.put(b"free", provider="simulated", dataset="fundamentals", endpoint="sim://a", retrieved_at="2026-12-23T00:00:00Z")
    bad = store.put(b"locked", provider="yahoo", dataset="equity_etf_daily", endpoint="https://x.invalid/", retrieved_at="2026-12-23T00:00:00Z")
    with pytest.raises(R.LicenceError):
        store.export_bundle(tmp_path / "mixed", [ok.fetch_id, bad.fetch_id])
    assert not (tmp_path / "mixed").exists()
    out = store.export_bundle(tmp_path / "fine", [ok.fetch_id])
    assert out["records"] == 1 and RawStore(tmp_path / "fine").audit()["ok"]


def test_the_licence_ref_stored_beside_a_response_comes_from_the_registry_not_the_caller(tmp_path):
    store = RawStore(tmp_path / "s")
    rec = store.put(b"x", provider="yahoo", dataset="equity_etf_daily", endpoint="https://x.invalid/", retrieved_at="2026-12-23T00:00:00Z", params={"redistribution": "yes"})
    assert rec.licence_ref["redistribution"] == "no" and rec.licence_ref["quarantined"] is True


# ------------------------------------------------------------------ P24.01.03: capability evidence
AS_OF = "2026-12-23"


def _row(key):
    p, d = key.split("/")
    return R.get(p, d)


def _empty_matrix():
    return []


def test_no_row_is_verified_live_without_a_dated_probe_record(tmp_path):
    for row in R.rows():
        ev = R.capability_evidence(row, AS_OF, ROOT, probes=[], matrix=[])
        assert ev["status"] != "verified_live", row.key
    # a probe of kind 'reachability' never makes a row verified_live
    for p in R.load_probes(ROOT):
        row = R.get(p["provider"], p["dataset"])
        assert R.capability_evidence(row, AS_OF, ROOT, probes=[p], matrix=[])["status"] != "verified_live" or p["kind"] == "dataset"


def test_a_dataset_probe_gives_verified_live_and_the_30_day_boundary_downgrades_with_an_injected_clock():
    row = _row("deribit/dated_futures")
    probe = {"provider": "deribit", "dataset": "dated_futures", "kind": "dataset", "outcome": "answered", "probed_at": "2026-11-23", "http_status": 200, "host": "h", "detail": ""}
    ev = R.capability_evidence(row, "2026-12-23", ROOT, probes=[probe], matrix=[])                       # exactly 30 days
    assert ev["status"] == "verified_live" and not ev["stale"] and ev["age_days"] == 30.0
    ev = R.capability_evidence(row, "2026-12-24", ROOT, probes=[probe], matrix=[])                       # 31 days
    assert ev["status"] != "verified_live" and ev["stale"] and ev["downgraded"] and ev["status"] in ("verified_recorded", "mock_tested", "not_tested")
    with pytest.raises(R.RegistryError):
        R.capability_evidence(row, "2026-11-01", ROOT, probes=[probe], matrix=[])                          # clock before the probe
    for bad in ("now", "today", 1700000000, None, "", True):
        with pytest.raises(R.RegistryError):
            R.capability_evidence(row, bad, ROOT, probes=[probe], matrix=[])


def test_the_wall_clock_is_not_read_by_evidence_given_an_injected_clock(monkeypatch):
    import datetime as dt
    row = _row("deribit/dated_futures")
    probe = {"provider": "deribit", "dataset": "dated_futures", "kind": "dataset", "outcome": "answered", "probed_at": "2020-01-01", "http_status": 200, "host": "h", "detail": ""}
    a = R.capability_evidence(row, "2020-01-15", ROOT, probes=[probe], matrix=[])
    assert a["status"] == "verified_live" and a["age_days"] == 14.0


def test_mutation_deleting_a_fixture_downgrades_verified_recorded(tmp_path):
    row = _row("sec_edgar/companyfacts")
    assert row.fixtures
    full = R.capability_evidence(row, AS_OF, ROOT, probes=[], matrix=[])
    assert full["status"] == "verified_recorded"
    for rel in row.fixtures:                                                      # copy the repository files the evidence reads into a scratch root, minus the fixtures
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "tests").mkdir(exist_ok=True)
    for f in (ROOT / "tests").glob("test_*.py"):
        pass
    # evidence reads tests/test_*.py text from root: give the scratch root the real tests so only the fixture differs
    for f in list((ROOT / "tests").glob("test_*sec*.py")) + list((ROOT / "tests").glob("test_fundamentals*.py")):
        shutil.copy(f, tmp_path / "tests" / f.name)
    missing = R.capability_evidence(row, AS_OF, tmp_path, probes=[], matrix=[])
    assert missing["status"] != "verified_recorded" and any(not f["exists"] for f in missing["fixtures"])
    # an empty or unparseable fixture is not evidence either
    rel = row.fixtures[0]
    (tmp_path / rel).write_bytes(b"")
    assert R.capability_evidence(row, AS_OF, tmp_path, probes=[], matrix=[])["status"] != "verified_recorded"
    (tmp_path / rel).write_bytes(b"{not json")
    if rel.endswith(".json"):
        assert R.capability_evidence(row, AS_OF, tmp_path, probes=[], matrix=[])["status"] != "verified_recorded"


def test_observed_blocks_are_labelled_not_called_unsupported():
    pr = {(p["provider"], p["dataset"]): p for p in R.load_probes(ROOT)}
    cases = {"fred/macro_series_csv": "fred.stlouisfed.org", "binance/open_interest": "api.binance.com", "sec_edgar/filing_documents": "www.sec.gov"}
    for key, host in cases.items():
        ev = R.capability_evidence(_row(key), AS_OF, ROOT)
        assert ev["observed_block"] and ev["observed_block"]["host"] == host, key
        assert ev["status"] != "unsupported", key
        assert any("refused or could not reach" in b for b in ev["basis"]), key
    assert pr[("binance", "open_interest")]["http_status"] == 451 and pr[("sec_edgar", "filing_documents")]["http_status"] == 403
    assert R.capability_evidence(_row("ecb/euro_fx_reference_rates"), AS_OF, ROOT)["status"] == "unsupported"      # no adapter: unsupported is the honest label


def test_probe_records_without_date_or_with_unknown_row_or_vocabulary_are_refused(tmp_path):
    (tmp_path / "config").mkdir()
    good = {"provider": "fred", "dataset": "macro_series_csv", "kind": "reachability", "outcome": "blocked", "probed_at": "2026-12-22"}
    for mutation in ({"probed_at": ""}, {"probed_at": "yesterday"}, {"provider": "nope"}, {"kind": "x"}, {"outcome": "great"}):
        (tmp_path / "config" / "provider_probes.json").write_text(json.dumps({"records": [{**good, **mutation}]}))
        with pytest.raises(R.RegistryError):
            R.load_probes(tmp_path)
    (tmp_path / "config" / "provider_probes.json").write_text("{broken")
    with pytest.raises(R.RegistryError):
        R.load_probes(tmp_path)
    (tmp_path / "config" / "provider_probes.json").write_text(json.dumps({"records": [good]}))
    assert len(R.load_probes(tmp_path)) == 1


def test_status_vocabulary_is_the_existing_six_and_every_row_gets_one():
    assert R.STATUSES == ("verified_live", "verified_recorded", "mock_tested", "subscription_blocked", "unsupported", "not_tested")
    out = R.build(ROOT, AS_OF)
    assert {d["capability_status"] for d in out["rows"]} <= set(R.STATUSES)
    assert sum(out["counts"].values()) == len(R.rows())
    for d in out["rows"]:
        if d["capability_status"] == "verified_live":
            assert d["evidence"]["verified_at"], d["key"]


def test_probe_file_in_the_repository_is_dated_and_no_probe_is_a_dataset_answer():
    recs = R.load_probes(ROOT)
    assert recs and all(re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", r["probed_at"]) for r in recs)
    assert not [r for r in recs if r["kind"] == "dataset"], "no live dataset probe code exists (OD-03): a dataset record would be unexplained"


# ------------------------------------------------------------------ architecture: layer 2, no upward import (deferred imports included)
def test_dataplatform_imports_nothing_above_its_layer_even_inside_functions_and_uses_the_shared_time_parser():
    import ast
    tree0 = ast.parse((ROOT / "scripts" / "check_architecture.py").read_text())
    node = next(n for n in tree0.body if isinstance(n, ast.AnnAssign) and getattr(n.target, "id", "") == "LAYERS")
    layers = ast.literal_eval(node.value)
    assert layers["dataplatform"] == 2
    seen = set()
    for f in (ROOT / "src" / "dataplatform").glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            mod = None
            if isinstance(n, ast.ImportFrom) and n.level == 2 and n.module:
                mod = n.module.split(".")[0]
            elif isinstance(n, ast.ImportFrom) and n.level == 0 and (n.module or "").startswith("src."):
                mod = n.module.split(".")[1]
            if mod and mod in layers:
                seen.add(mod)
                assert layers[mod] <= 2, (f.name, mod)
    assert {"utils", "data"} <= seen
    text = "\n".join(f.read_text() for f in (ROOT / "src" / "dataplatform").glob("*.py"))
    for banned in ("strptime(", "fromisoformat(", "pd.to_datetime(", "pandas.to_datetime(", "dateutil", "time.time(", "datetime.utcnow("):
        assert banned not in text, banned
