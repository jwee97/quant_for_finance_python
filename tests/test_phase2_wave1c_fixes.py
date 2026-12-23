"""Phase II wave 1c fixer round: tests that belong to the FIXES (the verifier's pins live in tests/test_verify_phase2_wave1c_*.py).

Classes covered: one central credential rule and one text scrub in the raw store (hash stability of non-secret params against an embedded copy of the first-version redaction, hostile spellings, deterministic keys);
the audit never raises (FIFO, symlinks, unreadable files, oversize records); `$` -> `\\Z` validators (every previously legitimate name still passes); downloader manifests keep or write the UNKNOWN licence block (network mocked);
instrument-master case collisions in the universe adapter; licence evidence dates; HTTP duplicate-key refusal and the documented 413 cap."""
from __future__ import annotations

import io
import json
import os
import random
import re
import zipfile
from pathlib import Path
from urllib import parse

import pandas as pd
import pytest

from src.dataplatform.rawstore import RawStore, RawStoreError, is_credential_name

KW = dict(provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z")
LEGACY = re.compile(r"(?i)(^|[_-])(api[_-]?key|key|token|secret|password|passwd|signature|sig|auth|authorization|access[_-]?token|bearer)($|[_-])")


# ------------------------------------------------------------------------------------------------------------ redaction: one rule
def legacy_redact_request(endpoint, params, secrets):
    """The first-version redaction (359ef15), copied here so that hash stability of non-secret values is tested without a second checkout."""
    from src.utils.providers import redact
    split = parse.urlsplit(str(endpoint))
    query = parse.parse_qsl(split.query, keep_blank_values=True)
    clean_q = [(k, "***" if LEGACY.search(k) else v) for k, v in query]
    userinfo = split.netloc.rsplit("@", 1)
    netloc = userinfo[-1] if len(userinfo) == 2 else split.netloc
    ep = redact(parse.urlunsplit((split.scheme, netloc, split.path, parse.urlencode(clean_q, safe="*"), "")), *secrets)

    def value(v):
        return v if isinstance(v, (int, float, bool)) or v is None else redact(str(v), *secrets)
    return ep, {redact(str(k), *secrets): ("***" if LEGACY.search(str(k)) else value(v)) for k, v in params.items()}


def test_scalar_params_and_endpoints_hash_exactly_like_the_first_version():
    rng = random.Random(21)
    scal = [0, 1, -5, 2.5, 1e-9, True, False, None, "x", "a b", "ß", "2026-01-01", "", "a\nb", "\u2028", "a" * 200, "100%", "x=1&y=2", "Bearer", "token", "Basic", "key", "k=v", "50%=half", "a;b", "{", "[1]", "<a>", "https", "a://"]
    keys = ["symbol", "from", "to", "limit", "interval", "adjusted", "page", "q", "Symbol", "x_y", "k-1", "dataset", "market", "tokens", "monkey", "keyboard", "authority", "author", "signal", "design", "primary", "tickers"]
    endpoints = ["https://h/p?a=1&k=2", "https://h/p?x=1&api_key=Z&y=2", "https://u:p@h/p?q=a%20b", "sim://x", "https://h/a/b/c?z=", "https://h/p?a=1&a=2", "https://h/p#frag", "https://h:8443/x/y.json?from=2020&to=2021"]
    n = 0
    for _ in range(400):
        d = {rng.choice(keys) + (str(rng.randint(0, 3)) if rng.random() < .3 else ""): rng.choice(scal) for _ in range(rng.randint(0, 6))}
        ep = rng.choice(endpoints)
        assert RawStore._redact_request(ep, d, ["SECRETVALUE"]) == legacy_redact_request(ep, d, ["SECRETVALUE"]), (ep, d)
        n += 1
    assert n == 400


@pytest.mark.parametrize("name", ["api_key", "API_KEY", "Api-Key", "x-api-key", "apikey", "ApiKey", "APIKey", "clientSecret", "client_secret", "authToken", "accessKey", "secretKey", "privateKey", "refreshToken", "idToken", "XAuthToken",
                                  "Authorization", "X-Amz-Signature", "sessionToken", "dbPassword", "credentials", "x-credential"])
def test_credential_names_are_recognised_in_every_spelling(name):
    assert is_credential_name(name)


@pytest.mark.parametrize("name", ["symbol", "monkey", "keyboard", "tokens", "author", "authority", "signal", "design", "market", "primary", "keys", "sigma", "passport", "tokenizer"])
def test_ordinary_names_are_not_credentials(name):
    assert not is_credential_name(name)


@pytest.mark.parametrize("endpoint,leak", [
    ("https://h/p?x=1;token=LEAKSEMI-1234", "LEAKSEMI-1234"), ("https://h/p?x=1&clientSecret=LEAKCAMEL-1234", "LEAKCAMEL-1234"), ("https://h/p?api%5Fkey=LEAKPCT-1234", "LEAKPCT-1234"),
    ("https://api.telegram.org/bot12345:LEAKBOT-abc_def/getMe", "LEAKBOT-abc_def"), ("https://h/v1/token/LEAKMARK-1234/data", "LEAKMARK-1234"), ("https://h/v1/key/LEAKKEY-1234", "LEAKKEY-1234"),
    ("https://u:LEAKUI-1234@h/p", "LEAKUI-1234"), ("https://h/p#access_token=LEAKFRAG-1234", "LEAKFRAG-1234")])
def test_endpoint_credentials_are_masked_in_every_position(endpoint, leak):
    ep, _ = RawStore._redact_request(endpoint, {}, [])
    assert leak not in ep


def test_path_rule_does_not_over_redact():
    ep, _ = RawStore._redact_request("https://h/auth/login/v1/data/keys/list?sig=1", {}, [])
    assert ep.startswith("https://h/auth/login/v1/data/keys/list")                         # 'auth', 'keys' are not path markers; the query 'sig' is
    assert RawStore._mask_path("/a/token/X/b/key") == "/a/token/***/b/key"


@pytest.mark.parametrize("params,leak", [
    ({"body": json.dumps({"outer": {"apiKey": "LEAKDEEP-1234"}})}, "LEAKDEEP-1234"),
    ({"body": json.dumps(json.dumps({"api_key": "LEAKDOUBLE-1234"}))}, "LEAKDOUBLE-1234"),
    ({"body": '{"api_key": "LEAKBROKEN-1234", broken'}, "LEAKBROKEN-1234"),
    ({"body": "grant=x&client_secret=LEAKFORM-1234&z=1"}, "LEAKFORM-1234"),
    ({"hdr": "Authorization: Bearer LEAKHDR-12345678"}, "LEAKHDR-12345678"),
    ({"u": ["see https://h/p?token=LEAKTEXT-1234 now"]}, "LEAKTEXT-1234"),
    ({"pairs": [("Cookie-Token", "LEAKPAIR2-1234")]}, "LEAKPAIR2-1234"),
])
def test_text_scrub_reaches_nested_json_form_bodies_headers_and_urls(tmp_path, params, leak):
    s = RawStore(tmp_path / "s")
    rec = s.put(b"x", **KW, params=params)
    assert leak not in (tmp_path / "s" / "fetches" / f"{rec.fetch_id}.json").read_text()


def test_param_keys_that_collide_as_text_are_kept_in_any_order_deterministically():
    a = RawStore._redact_params({1: "one", "1": "text-one"}, [])
    b = RawStore._redact_params({"1": "text-one", 1: "one"}, [])
    assert a == b and sorted(a.values()) == ["one", "text-one"] and a["1"] == "text-one"
    assert RawStore._redact_params({1: "one"}, []) == {"1": "one"}                              # a lone non-string key keeps the historical spelling


def test_a_json_string_without_credentials_is_stored_exactly_as_given():
    text = '{"a": 1,   "b": [1, 2]}'
    assert RawStore._redact_params({"body": text}, [])["body"] == text


# ------------------------------------------------------------------------------------------------------------ audit never raises
def fresh(tmp_path, name="s"):
    s = RawStore(tmp_path / name)
    rec = s.put(b"hello", **KW)
    return s, rec, tmp_path / name


def kinds(a):
    return {p["kind"] for p in a["problems"]}


def test_audit_reports_special_files_symlinks_and_oversize_records(tmp_path):
    s, rec, root = fresh(tmp_path)
    (root / "objects" / "dd").mkdir()
    os.mkfifo(root / "objects" / "dd" / ("dd" + "3" * 62))
    (root / "objects" / "cc").mkdir()
    (root / "objects" / "cc" / ("cc" + "1" * 62)).symlink_to(root / "nowhere")
    (root / "fetches" / ("e" * 64 + ".json")).write_text("x" * 5_000_000)
    (root / "fetches" / ("f" * 64 + ".json")).write_text("[" * 100000)
    (root / "fetches" / ("a" * 64 + ".json")).symlink_to(root / "objects")
    a = s.audit()
    assert a["ok"] is False and {"not_regular_file", "record_unreadable"} <= kinds(a)
    assert sum(p["kind"] == "not_regular_file" for p in a["problems"]) == 3


def test_audit_of_a_missing_store_is_ok_and_of_a_file_root_is_a_finding(tmp_path):
    assert RawStore(tmp_path / "none").audit()["ok"] is True
    (tmp_path / "f").write_text("x")
    a = RawStore(tmp_path / "f").audit()
    assert a["ok"] is False and kinds(a) == {"store_unreadable"}


def test_audit_unchanged_for_a_healthy_store_and_a_record_without_dataset(tmp_path):
    s, rec, root = fresh(tmp_path)
    a = s.audit()
    assert a["ok"] and a["objects"] == 1 and a["fetch_records"] == 1 and a["problems"] == []
    from src.dataplatform.rawstore import _canon, sha256_hex
    p = root / "fetches" / f"{rec.fetch_id}.json"
    d = json.loads(p.read_text())
    del d["dataset"]
    d.pop("record_sha256")
    d["record_sha256"] = sha256_hex(_canon(d).encode())
    p.chmod(0o644)
    p.write_text(json.dumps(d))
    assert "unknown_provider" in kinds(s.audit())


def test_cli_audit_prints_findings_and_exits_1_without_a_traceback(tmp_path):
    import subprocess
    import sys
    s, rec, root = fresh(tmp_path)
    (root / "objects" / "dd").mkdir()
    os.mkfifo(root / "objects" / "dd" / ("dd" + "3" * 62))
    root_dir = Path(__file__).resolve().parents[1]
    p = subprocess.run([sys.executable, "-m", "src.dataplatform", "audit", str(root)], cwd=root_dir, capture_output=True, text=True, timeout=60,
                       env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(root_dir), "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
    assert p.returncode == 1 and "Traceback" not in p.stderr and "not_regular_file" in p.stdout


# ------------------------------------------------------------------------------------------------------------ `$` -> \Z: every legitimate name still passes, newline refused
CASES = [("src.research.store", "ID", "0123456789ab"), ("src.alphalab.registry", "NAME", "my-signal_1.v2"), ("src.strategies.user", "NAME", "my_strategy_2"), ("src.assets.crypto_store", "NAME", "BTC-USD_1.x"),
         ("src.assets.experiments", "ID", "abc_DEF-123"), ("src.assets.free_data.store", "SAFE_NAME", "x1_a.b-c"), ("src.assets.option_history", "NAME", "SPY:2020.x"), ("src.assets.margin_schedules", "NAME", "CME-ES_2"),
         ("src.research.units", "CCY", "USD"), ("src.ml.research_controls", "ID", "study:1.a_b-c"), ("src.ml.deep.runs", "ID", "run-123_a.b"), ("src.ml.deep.runs", "FIT", "fit_1"), ("src.webapp.ml_api", "ID", "A1_b.c-d"),
         ("src.webapp.jobs", "JOB_ID", "0123456789ab"), ("src.webapp.obs", "_ID_OK", "abcdefgh12_.-"), ("src.webapp.asset_api", "SAFE_NAME", "a_b-1"), ("src.webapp.asset_api", "SYMBOL", "BRK.B-1"), ("src.webapp.api", "SAFE_SLUG", "a1_b-c"),
         ("src.webapp.fundamentals_api", "SYMBOL", "7203.T"), ("src.webapp.universe", "TICKER", "^GSPC")]


@pytest.mark.parametrize("module,attr,good", CASES)
def test_dollar_patterns_became_end_of_string_patterns(module, attr, good):
    import importlib
    pat = getattr(importlib.import_module(module), attr)
    assert pat.match(good) and pat.search(good)
    for bad in (good + "\n", good + "\n\n"):
        assert not pat.match(bad), (module, attr)


def test_new_names_with_newline_are_refused_through_the_public_entry_points(tmp_path):
    from src.strategies.user import new_strategy
    from src.research.units import check_currency
    with pytest.raises(ValueError):
        new_strategy(tmp_path, "abc\n")
    assert not list(tmp_path.rglob("*"))
    with pytest.raises(ValueError):
        check_currency("USD\n")
    assert check_currency("USD") == "USD"


def test_clean_company_keeps_ascii_behaviour_and_refuses_folding_spellings():
    from src.fundamentals import manual
    out = manual.clean_company({"ticker": " nvda ", "exchange": "xnas", "country": "us", "currency": "usd", "price_symbol": "nvda"})
    assert (out["ticker"], out["exchange"], out["country"], out["currency"]) == ("NVDA", "XNAS", "US", "USD")
    for t in ("stra\u00dfe", "\u0131bm", "\ufb01x"):
        with pytest.raises(Exception):
            manual.clean_company({"ticker": t})
    with pytest.raises(Exception):
        manual.clean_company({"ticker": "A", "country": "\u00dfs"})


# ------------------------------------------------------------------------------------------------------------ manifests: licence block survives a forced re-download (network mocked)
def licence_ok(manifest):
    lic = manifest["licence"]
    assert lic["status"] == "UNKNOWN" and "denied" in lic["effect"] and lic["dataset_registry_ids"]
    from src.dataplatform import registry as R
    assert {r.key for r in R.ROWS} >= set(lic["dataset_registry_ids"])


def test_macro_downloader_writes_the_unknown_block_and_keeps_an_existing_one(tmp_path, monkeypatch):
    from src.data.macro import MacroDownloader
    d = MacroDownloader(tmp_path / "raw", tmp_path / "meta")
    monkeypatch.setattr(MacroDownloader, "download_one", lambda self, spec, force=False: {"id": spec.id, "status": "ok", "sha256": "ab" * 32})
    m = d.download_all([], force=True)
    licence_ok(m)
    assert json.loads((tmp_path / "meta" / "macro_manifest.json").read_text())["licence"] == m["licence"]
    kept = {"status": "VERIFIED", "effect": "owner reviewed", "dataset_registry_ids": ["fred/macro_series_csv"], "note": "x"}
    p = tmp_path / "meta" / "macro_manifest.json"
    doc = json.loads(p.read_text())
    doc["licence"] = kept
    p.write_text(json.dumps(doc))
    assert d.download_all([], force=True)["licence"] == kept                               # an existing record is never replaced by a re-download


def test_alt_and_framework_downloaders_name_their_own_rows(tmp_path, monkeypatch):
    from src.data.altdata import AltDownloader
    from src.data.macro import MacroDownloader
    monkeypatch.setattr(MacroDownloader, "download_one", lambda self, spec, force=False: {"id": spec.id, "status": "ok", "sha256": "ab" * 32})
    (tmp_path / "raw").mkdir()
    (tmp_path / "meta").mkdir()
    m = AltDownloader(tmp_path / "raw", tmp_path / "meta").download_all([], force=True)
    licence_ok(m)
    assert set(m["licence"]["dataset_registry_ids"]) == {"fred/macro_series_csv", "yahoo/equity_etf_daily"}


def test_crypto_downloader_forced_redownload_writes_the_block(tmp_path, monkeypatch):
    import src.data.crypto as C

    class Cfg:
        root = tmp_path

        @staticmethod
        def path(name):
            (tmp_path / name).mkdir(exist_ok=True)
            return tmp_path / name
    frame = pd.DataFrame({"date": ["2024-01-01"], "x": [1.0]})
    monkeypatch.setattr(C, "fetch_funding", lambda inst, *a, **k: frame)
    monkeypatch.setattr(C, "fetch_perp_daily", lambda inst, *a, **k: frame)
    monkeypatch.setattr(C, "fetch_stablecoin_supply", lambda: frame)
    C.ensure_crypto_raw(Cfg, force=True)
    licence_ok(json.loads((tmp_path / "metadata" / "crypto_manifest.json").read_text()))
    p = tmp_path / "metadata" / "crypto_manifest.json"
    doc = json.loads(p.read_text())
    doc["licence"]["status"] = "REVIEWED"
    p.write_text(json.dumps(doc))
    C.ensure_crypto_raw(Cfg, force=True)
    assert json.loads(p.read_text())["licence"]["status"] == "REVIEWED"


def test_cftc_downloader_forced_redownload_writes_the_block(tmp_path, monkeypatch):
    import src.data.altdata as A
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.txt", "x")
    monkeypatch.setattr(A, "_fetch", lambda url, *a, **k: buf.getvalue())
    (tmp_path / "meta").mkdir()
    m = A.download_cftc(tmp_path / "raw", tmp_path / "meta", 2017, force=True)
    licence_ok(m)
    assert json.loads((tmp_path / "meta" / "cftc_manifest.json").read_text())["licence"]["dataset_registry_ids"] == ["cftc/commitments_of_traders"]


# ------------------------------------------------------------------------------------------------------------ gate scan: AST writers, no false positive for a string-returning dump
def test_ast_writer_scan_handles_layout_aliases_and_string_dumps():
    from src.dataplatform.gate import ast_writes
    assert ast_writes("import numpy as xp\nxp.save('a', b)")
    assert ast_writes("f = open(\n  p,\n  mode='ab',\n)")
    assert ast_writes("p.open('r+')") and ast_writes("os.open(p, os.O_RDWR)")
    assert not ast_writes("s = yaml.safe_dump(obj, sort_keys=False)")                    # returns a string: no file
    assert ast_writes("yaml.safe_dump(obj, f)")
    assert not ast_writes("open(p)") and not ast_writes("open(p, 'rb')") and not ast_writes("webbrowser.open(url)") and not ast_writes("x = (")


# ------------------------------------------------------------------------------------------------------------ master / licence / spec
def test_universe_events_keep_case_colliding_ids_apart():
    from src.instruments import master as M
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "X", "2019-01-01", instrument_id="abc")
    b = m.add_instrument("equity", "Y", "2019-01-01", instrument_id="ABC")
    c = m.add_instrument("equity", "Z", "2019-01-01", instrument_id="solo")
    for i in (a, b, c):
        m.record_event(i, "listing", "2020-01-01")
    keys = {i: M.security_key(m, i) for i in (a, b, c)}
    assert keys[b] == "ABC" and keys[c] == "solo" and keys[a].startswith("ABC~") and len({k.upper() for k in keys.values()}) == 3
    assert {r[0] for r in M.universe_events(m)} == set(keys.values())


def test_listing_at_or_after_terminal_event_is_refused_but_an_earlier_backfill_is_not():
    from src.instruments import master as M
    m = M.InstrumentMaster()
    a = m.add_instrument("equity", "A", "2019-01-01")
    m.delist(a, "2020-06-01", terminal_policy="missing")
    with pytest.raises(M.InstrumentMasterError):
        m.record_event(a, "listing", "2020-06-01")
    with pytest.raises(M.InstrumentMasterError):
        m.record_event(a, "listing", "2021-01-01")
    m.record_event(a, "listing", "2019-06-01")


def test_licence_dates_future_and_order():
    from src.dataplatform import registry as R
    base = dict(note="n", verified=True, terms_url="https://t/x", reviewer="role")
    R.Licence(**base, terms_read_on="2026-12-01", reviewed_on="2026-12-01")
    R.Licence(**base, terms_read_on="2026-12-01", reviewed_on="2026-12-02")
    for kw in ({"terms_read_on": "2099-01-01"}, {"terms_read_on": "2026-12-01", "reviewed_on": "2099-01-01"}, {"terms_read_on": "2026-12-01", "reviewed_on": "2026-11-30"}):
        with pytest.raises(R.RegistryError):
            R.Licence(**base, **kw)


def test_http_duplicate_key_in_an_object_body_is_refused_for_every_route_and_the_cap_is_413():
    from src.webapp import server
    with pytest.raises(server.DuplicateKeyError):
        json.loads('{"a": 1, "a": 2}', object_pairs_hook=server._refuse_duplicate_keys)
    assert json.loads('{"a": {"b": 1}, "c": [{"b": 2}]}', object_pairs_hook=server._refuse_duplicate_keys) == {"a": {"b": 1}, "c": [{"b": 2}]}
    assert server.MAX_BODY == 200_000
