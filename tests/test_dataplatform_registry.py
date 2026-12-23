"""Provider registry (P24.01.01), licence and rights records (P24.01.02, OD-09) and capability evidence (P24.01.03). No test makes a network request (a socket guard fails any attempt)."""
from __future__ import annotations

import json
import shutil
import socket
from dataclasses import replace
from pathlib import Path

import pytest

from src.dataplatform import registry as R

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("a registry test tried to open a network connection")
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)


# ------------------------------------------------------------------------------------------------------------- P24.01.01
def _scan() -> set:
    out = set()
    for pattern in R.ADAPTER_SCAN:
        for p in ROOT.glob(pattern):
            out.add(".".join(p.relative_to(ROOT / "src").with_suffix("").parts))
    return out


def test_every_adapter_module_in_src_has_a_row_or_a_stated_reason_not_to():
    rows = {m for r in R.ROWS for m in r.adapter_modules}
    missing = sorted(_scan() - rows - set(R.NOT_ADAPTERS))
    assert not missing, f"adapter modules with no registry row (add a row, or list in NOT_ADAPTERS with a reason): {missing}"


def test_a_row_never_names_a_missing_module_and_stale_exclusions_fail():
    for r in R.ROWS:
        for m in r.adapter_modules:
            assert (ROOT / "src" / (m.replace(".", "/") + ".py")).is_file(), f"{r.key} names the missing module {m}"
    for m in R.NOT_ADAPTERS:
        assert (ROOT / "src" / (m.replace(".", "/") + ".py")).is_file(), f"NOT_ADAPTERS lists the missing module {m}"


def test_the_named_providers_each_have_a_row_and_keys_are_unique():
    have = set(R.providers())
    for p in ("massive", "finzdata", "yahoo", "deribit", "okx", "sec_edgar", "fred", "ecb", "cftc", "edinet", "opendart", "cvm", "openfilings", "simulated"):
        assert p in have, p
    keys = [r.key for r in R.ROWS]
    assert len(keys) == len(set(keys))


def test_row_schema_is_validated():
    base = R.get("fred", "macro_series_csv")
    for bad in (dict(auth="oauth"), dict(origin="real"), dict(pit_capability="yes"), dict(status="ok"), dict(auth="key", credential_env=""), dict(adapter_modules=(), status="implemented"),
                dict(adapter_modules=("x.y",), status="no_adapter"), dict(rate_limit=""), dict(provider="")):
        with pytest.raises(R.RegistryError):
            replace(base, **bad)
    with pytest.raises(R.RegistryError):
        R.get("nope", "nothing")


def test_keyed_rows_name_the_variable_never_a_value():
    for r in R.ROWS:
        if r.credential_env:
            assert r.credential_env.isupper() and "_" in r.credential_env
    assert json.dumps(R.build(as_of="2026-12-23"), default=str).count("sk-") == 0


def test_reading_the_registry_makes_no_network_request_and_is_json():
    json.dumps(R.build(as_of="2026-12-23"), default=str)                  # the autouse guard fails any socket use


# ------------------------------------------------------------------------------------------------------------- P24.01.02 + OD-09
def test_every_row_has_a_non_empty_licence_record_and_unknown_is_never_permission():
    for r in R.ROWS:
        L = r.licence
        assert L.note or L.terms_url or L.attribution or L.storage_restriction
        if not L.verified:
            for f in R.RIGHT_FIELDS:
                assert getattr(L, f) != "yes", (r.key, f)
        assert L.permits("redistribution") == (L.verified and L.redistribution == "yes")


def test_a_licence_cannot_grant_what_was_not_read():
    with pytest.raises(R.RegistryError):
        R.Licence(redistribution="yes", note="x")
    with pytest.raises(R.RegistryError):
        R.Licence(research="yes", note="x")
    with pytest.raises(R.RegistryError):
        R.Licence(verified=True, note="x")                          # verified provider terms need a URL and a date
    with pytest.raises(R.RegistryError):
        R.Licence()                                                   # never empty
    with pytest.raises(R.RegistryError):
        R.Licence(redistribution="maybe", note="x")
    with pytest.raises(R.RegistryError):
        R.Licence(terms_read_on=20261223, note="x")                  # a number is not a date


def test_the_three_documented_providers_are_encoded():
    fz = R.get("finzdata", "futures_contracts").licence
    assert fz.redistribution == "no" and not fz.verified and "raw" in fz.storage_restriction
    fred = R.get("fred", "macro_series_csv").licence
    assert fred.verified and fred.redistribution != "yes" and "third-party" in fred.storage_restriction and "not endorsed or certified by the Federal Reserve Bank of St. Louis" in fred.attribution
    assert fred.terms_url.startswith("https://fred.stlouisfed.org/") and fred.terms_read_on == "2026-12-22"
    yh = R.get("yahoo", "equity_etf_daily").licence
    assert yh.redistribution == "no" and not yh.verified and "owns all output" in yh.storage_restriction


def test_not_verified_providers_are_denied_every_operation_and_quarantined():
    for key in ("massive/stocks_bars", "deribit/dated_futures", "cboe/delayed_option_chain", "okx/funding_history"):
        p, d = key.split("/")
        assert R.quarantined(p, d)
        for op in R.OPERATIONS:
            if op != "attribution":
                with pytest.raises(R.LicenceError):
                    R.licence_gate(op, p, d)


def test_the_gate_allows_only_an_explicit_verified_yes_and_public_access_is_not_permission():
    assert R.licence_gate("redistribution", "treasury_fiscaldata", "average_interest_rates").provider == "treasury_fiscaldata"
    assert not R.quarantined("treasury_fiscaldata", "average_interest_rates")
    with pytest.raises(R.LicenceError):
        R.licence_gate("redistribution", "sec_edgar", "companyfacts")           # free to access, redistribution not stated
    with pytest.raises(R.LicenceError):
        R.licence_gate("redistribution", "fred", "macro_series_csv")
    assert R.licence_gate("access", "sec_edgar", "companyfacts")                 # access is a separate, verified right
    with pytest.raises(R.LicenceError):
        R.licence_gate("derived_outputs", "sec_edgar", "companyfacts")
    with pytest.raises(R.RegistryError):
        R.licence_gate("sell", "ecb", "euro_fx_reference_rates")
    assert R.licence_gate("attribution", "ecb", "euro_fx_reference_rates")
    with pytest.raises(R.LicenceError):
        R.licence_gate("attribution", "massive", "stocks_bars")                  # the obligation is unknown, so publication is not allowed
    assert R.require_redistribution("simulated", "fundamentals")


def test_rights_registry_entry_lists_every_operation():
    r = R.rights("ecb", "euro_fx_reference_rates")
    assert set(r) == set(R.OPERATIONS) and r["redistribution"]["allowed"] and not r["storage"]["allowed"] and r["storage"]["value"] == "unknown"


# ------------------------------------------------------------------------------------------------------------- origin class
def test_origin_classes_cover_all_four_and_synthetic_is_never_historical():
    assert {r.origin for r in R.ROWS} == set(R.ORIGINS)
    with pytest.raises(R.RegistryError):
        R.require_origin("simulated", "fundamentals", ("historical",))
    assert R.require_origin("simulated", "fundamentals", "synthetic")
    with pytest.raises(R.RegistryError):
        replace(R.get("simulated", "fundamentals"), origin="historical")        # a generated licence cannot sit on a historical row
    with pytest.raises(R.RegistryError):
        R.require_origin("sec_edgar", "companyfacts", ("synthetic", "user_provided"))


# ------------------------------------------------------------------------------------------------------------- P24.01.03
def _row(key):
    return R.get(*key.split("/"))


def test_no_row_is_verified_live_without_a_dated_dataset_probe():
    b = R.build(as_of="2026-12-23")
    for d in b["rows"]:
        if d["capability_status"] == "verified_live":
            assert d["evidence"]["verified_at"], d["key"]
    # reachability records (an HTTP 200) never make a row verified_live
    probes = [{"provider": "ecb", "dataset": "euro_fx_reference_rates", "kind": "reachability", "outcome": "answered", "probed_at": "2026-12-22"}]
    ev = R.capability_evidence(_row("ecb/euro_fx_reference_rates"), "2026-12-23", probes=probes, matrix=[])
    assert ev["status"] == "unsupported"
    ev = R.capability_evidence(_row("cftc/commitments_of_traders"), "2026-12-23", probes=[dict(probes[0], provider="cftc", dataset="commitments_of_traders")], matrix=[])
    assert ev["status"] != "verified_live"


def test_an_undated_or_unknown_probe_record_is_refused(tmp_path):
    (tmp_path / "config").mkdir()
    for rec in ({"provider": "ecb", "dataset": "euro_fx_reference_rates", "kind": "dataset", "outcome": "answered"},
                {"provider": "ghost", "dataset": "x", "kind": "dataset", "outcome": "answered", "probed_at": "2026-12-22"},
                {"provider": "ecb", "dataset": "euro_fx_reference_rates", "kind": "dataset", "outcome": "great", "probed_at": "2026-12-22"},
                {"provider": "ecb", "dataset": "euro_fx_reference_rates", "kind": "dataset", "outcome": "answered", "probed_at": 20261222}):
        (tmp_path / R.PROBE_FILE).write_text(json.dumps({"records": [rec]}))
        with pytest.raises(R.RegistryError):
            R.load_probes(tmp_path)


def test_staleness_downgrades_with_an_injected_clock():
    row = _row("sec_edgar/companyfacts")                                         # has a recorded fixture and tests
    probe = [{"provider": "sec_edgar", "dataset": "companyfacts", "kind": "dataset", "outcome": "answered", "probed_at": "2026-12-01"}]
    fresh = R.capability_evidence(row, "2026-12-31", probes=probe, matrix=[])       # 30 days: still live
    assert fresh["status"] == "verified_live" and not fresh["stale"]
    old = R.capability_evidence(row, "2027-01-01", probes=probe, matrix=[])         # 31 days
    assert old["status"] == "verified_recorded" and old["stale"] and "downgraded" in old["downgraded"]
    assert R.capability_evidence(_row("fred/macro_series_csv"), "2027-03-01", probes=[dict(probe[0], provider="fred", dataset="macro_series_csv")], matrix=[])["status"] in ("mock_tested", "not_tested")
    with pytest.raises(R.RegistryError):
        R.capability_evidence(row, "2026-11-01", probes=probe, matrix=[])           # a probe dated after the clock
    for bad in (20261231, True, "now", "today"):
        with pytest.raises(ValueError):
            R.capability_evidence(row, bad, probes=[], matrix=[])


def test_a_deleted_or_corrupt_fixture_removes_verified_recorded(tmp_path):
    shutil.copytree(ROOT / "tests" / "fixtures" / "sec", tmp_path / "tests" / "fixtures" / "sec")
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests" / "test_x.py").write_text("# fixtures/sec\n")
    row = _row("sec_edgar/companyfacts")
    ok = R.capability_evidence(row, "2026-12-23", root=tmp_path, probes=[], matrix=[])
    assert ok["status"] == "verified_recorded" and ok["fixtures"][0]["sha256"]
    (tmp_path / row.fixtures[0]).write_bytes(b"not gzip")
    bad = R.capability_evidence(row, "2026-12-23", root=tmp_path, probes=[], matrix=[])
    assert bad["status"] == "mock_tested" and "missing or unreadable" in " ".join(bad["basis"])
    (tmp_path / row.fixtures[0]).unlink()
    assert R.capability_evidence(row, "2026-12-23", root=tmp_path, probes=[], matrix=[])["fixtures"][0]["exists"] is False


def test_sandbox_blocked_providers_carry_the_observed_block_not_unsupported():
    b = {d["key"]: d for d in R.build(as_of="2026-12-23")["rows"]}
    for key, code in (("binance/open_interest", 451), ("sec_edgar/filing_documents", 403), ("yahoo/equity_etf_daily", 429)):
        ev = b[key]["evidence"]
        assert ev["observed_block"]["http_status"] == code and ev["observed_block"]["probed_at"] == "2026-12-22"
        assert b[key]["capability_status"] != "unsupported"
    fred = b["fred/macro_series_csv"]["evidence"]
    assert fred["observed_block"]["outcome"] == "unreachable" and b["fred/macro_series_csv"]["capability_status"] != "unsupported"
    assert b["ecb/euro_fx_reference_rates"]["capability_status"] == "unsupported"      # no adapter: the one honest use of 'unsupported'


def test_the_existing_status_vocabulary_is_reused():
    from src.marketdata import capability_registry as cr
    assert R.STATUSES == cr.STATUSES and R.STALE_AFTER_DAYS == cr.STALE_AFTER_DAYS


def test_record_probe_appends_a_dated_record_and_validates(tmp_path):
    (tmp_path / "config").mkdir()
    rec = R.record_probe("ecb", "euro_fx_reference_rates", "reachability", "answered", "2026-12-23", 200, "data-api.ecb.europa.eu", "x", root=tmp_path)
    assert R.load_probes(tmp_path)[0]["probed_at"].startswith("2026-12-23") and rec["http_status"] == 200
    with pytest.raises(R.RegistryError):
        R.record_probe("ecb", "euro_fx_reference_rates", "dataset", "answered", "now", root=tmp_path)
    with pytest.raises(R.RegistryError):
        R.record_probe("ghost", "x", "dataset", "answered", "2026-12-23", root=tmp_path)
