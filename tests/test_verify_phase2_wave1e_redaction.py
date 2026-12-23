"""Wave 1e (P24.02.01): independent round-5 attack on the NEW shared redaction normaliser (NFKC + Cyrillic/Greek fold + camelCase + separator rule), the quoted-value mask, the header-line scrub and the URL rewrite.
(1) over-redaction measured on parameter names drawn (seed 20261224) from the repo's own provider/adapter/API code, with what a replay loses; (2) under-redaction batteries (controls that must be masked, strict pins for
defects, documented limitations that assert today's behaviour); (3) differential against the pre-fix module (git 359ef15) on 500 scalar parameter dicts; (4) 500 URL fuzz: a URL with no secret is byte-identical.
Synthetic secrets only, no network."""
from __future__ import annotations

import ast
import json
import random
import re
import subprocess
import sys
import types
import urllib.parse as up
from pathlib import Path

import pytest

from src.dataplatform.rawstore import RawStore, is_credential_name, normalise_name

ROOT = Path(__file__).resolve().parents[1]
SECRET = "SECRETVAL123"
KW = dict(provider="simulated", dataset="fundamentals", retrieved_at="2026-12-23T10:00:00Z")
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)


def red(params, endpoint="sim://x"):
    return RawStore._redact_request(endpoint, params, ())


def text_of(params, endpoint="sim://x"):
    e, p = red(params, endpoint)
    return e + "|" + json.dumps(p, default=str)


# ------------------------------------------------------------------------------------------------------------- controls: must be masked
MUST_MASK = {
    "dotted": {"db.password": SECRET}, "padded": {" Api_Key ": SECRET}, "fullwidth": {"\uff41\uff50\uff49_\uff4b\uff45\uff59": SECRET}, "cyrillic_a": {"\u0430pi_key": SECRET}, "greek_alpha": {"\u03b1pi_key": SECRET},
    "cyrillic_e": {"s\u0435cret": SECRET}, "camel": {"awsSecretKey": SECRET}, "amz_sig_name": {"X-Amz-Signature": SECRET}, "amz_cred_name": {"X-Amz-Credential": SECRET}, "amz_token_name": {"X-Amz-Security-Token": SECRET},
    "proxy_auth_name": {"Proxy-Authorization": SECRET}, "refresh": {"refreshToken": SECRET}, "xapikey": {"x_api_key": SECRET}, "oauth_sig": {"oauth_signature": SECRET},
    "set_cookie_line": {"v": "HTTP/1.1 200\nSet-Cookie: sid=" + SECRET + "; Path=/"}, "proxy_auth_line": {"v": "Proxy-Authorization: Basic " + SECRET}, "proxy_auth_line_bare": {"v": "Proxy-Authorization: " + SECRET},
    "cookie_line": {"v": "Cookie: a=1; sid=" + SECRET}, "auth_digest": {"v": 'Authorization: Digest username="a", response="' + SECRET + '"'}, "yaml_flat": {"v": "api_key: " + SECRET}, "yaml_nested": {"v": "db:\n  password: " + SECRET + "\n"},
    "env_export": {"v": "export API_KEY=" + SECRET}, "curl_bearer": {"v": 'curl --header "Authorization: Bearer ' + SECRET + '" https://h'}, "bytes_repr": {"v": ("password=" + SECRET).encode()},
    "amz_url": {"u": "https://b.s3.amazonaws.com/o?X-Amz-Signature=" + SECRET + "&X-Amz-Credential=AKIA%2F2020"}, "amz_url_lower": {"u": "https://b.s3.amazonaws.com/o?x-amz-signature=" + SECRET},
    "gcs_url": {"u": "https://storage.googleapis.com/b/o?X-Goog-Signature=" + SECRET}, "azure_sas": {"u": "https://a.blob.core.windows.net/c/b?sv=2020&sig=" + SECRET + "&se=2030"},
    "json_in_url_plain": {"u": 'https://h/p?cfg={"password":"' + SECRET + '"}'}, "nested_json_text": {"v": '{"a":"{\\"password\\":\\"' + SECRET + '\\"}"}'}, "userinfo": {"u": "https://user:" + SECRET + "@h/p"},
    "ftp_userinfo": {"u": "ftp://user:" + SECRET + "@h/p"}, "semicolon_pair": {"u": "https://h/p?a=1;api_key=" + SECRET}, "fragment": {"u": "https://h/p#access_token=" + SECRET}, "zw_key_pair": {"v": "api\u200b_key=" + SECRET},
    "header_pair_list": {"h": [["Authorization", SECRET], ["X", "y"]]}, "greek_mixed_name": {"\u03c1assword": SECRET},
}


@pytest.mark.parametrize("name", sorted(MUST_MASK))
def test_control_credential_is_masked(name):
    assert SECRET not in text_of(MUST_MASK[name]), name


# ------------------------------------------------------------------------------------------------------------- strict pins: defects found in round 5
@pytest.mark.parametrize("params", [{"Cookie": "session=" + SECRET}, {"cookie": SECRET}, {"Set-Cookie": "sid=" + SECRET + "; Path=/; HttpOnly"}], ids=["Cookie", "cookie_bare", "Set-Cookie"])
@strict("W1E-R5: a parameter or header-dict key NAMED Cookie / Set-Cookie is not a credential name, so its value is stored in clear; the same text as a header LINE ('Cookie: ...') is masked. A headers dict is the usual way a provider passes it")
def test_pin_cookie_named_parameter_is_masked(params):
    assert SECRET not in text_of(params)


@pytest.mark.parametrize("params", [{"v": "pwd=" + SECRET}, {"pwd": SECRET}, {"v": "Driver={SQL};Server=h;Uid=u;Pwd=" + SECRET + ";"}], ids=["pair", "name", "odbc_connection_string"])
@strict("W1E-R6: 'pwd' (the ODBC/ADO connection-string key and a very common abbreviation of password) is not recognised, as a name or inside text")
def test_pin_pwd_abbreviation_is_masked(params):
    assert SECRET not in text_of(params)


@pytest.mark.parametrize("value", ["password = " + SECRET, "api_key = " + SECRET, "[db]\nsecret = " + SECRET], ids=["spaced_password", "spaced_api_key", "ini_section"])
@strict("W1E-R7: INI / properties text with spaces around '=' ('password = X') is stored in clear: the pair rule needs 'name=value' with no space")
def test_pin_spaced_equals_pairs_are_masked(value):
    assert SECRET not in text_of({"v": value})


@strict("W1E-R8: a header written INSIDE a command line ( curl -H 'X-API-Key: X' ) is stored in clear: the header-line rule anchors at the start of a line; only the Authorization: Bearer form is caught by the scheme rule")
def test_pin_curl_dash_h_header_is_masked():
    assert SECRET not in text_of({"v": "curl -H 'X-API-Key: " + SECRET + "' https://h"})


@pytest.mark.parametrize("where", ["param", "endpoint"])
@strict("W1E-R9: a percent-ENCODED JSON object in a query value ( ?cfg=%7B%22password%22%3A%22X%22%7D ) is stored in clear in the parameter and in the endpoint; the same object un-encoded is masked")
def test_pin_percent_encoded_json_in_a_query_value_is_masked(where):
    enc = "https://h/p?cfg=" + up.quote(json.dumps({"password": SECRET}), safe="")
    out = text_of({"u": enc}) if where == "param" else text_of({}, enc)
    assert SECRET not in out


@pytest.mark.parametrize("name", ["pass\u200bword", "tok\u200ben", "pa\u00adssword", "sec\u2060ret"])
@strict("W1E-R10: an invisible character (zero-width space, soft hyphen, word joiner: category Cf) INSIDE a credential word splits it into two words (the separator rule turns it into '_'), so 'pass<ZWSP>word' is not a credential. NFKC does not remove them. Trailing/leading ones are harmless; infix ones are a bypass")
def test_pin_invisible_character_inside_a_credential_name_is_masked(name):
    assert SECRET not in text_of({name: SECRET})


@pytest.mark.parametrize("name", ["password2", "token2", "secret1", "apikey1", "key1"])
@strict("W1E-R11: a DIGIT directly after the credential word ('password2', 'token2', 'apikey1') is not a word boundary, so the value is stored in clear, while 'api_key_2' (separator) is masked: two spellings of one name, two verdicts")
def test_pin_digit_suffix_credential_names_are_masked(name):
    assert SECRET not in text_of({name: SECRET})


# ------------------------------------------------------------------------------------------------------------- documented limitations (assert TODAY's behaviour; a change must be reviewed, not silent)
@pytest.mark.parametrize("name", ["tkn", "pass", "sess", "sid", "session_id", "secr3t", "p4ssw0rd", "t0ken", "clientsecret", "apisecret", "secretaccesskey", "appsecret", "passphrase", "otp", "creds", "hmac", "jwt"])
def test_limitation_abbreviations_leetspeak_and_concatenated_names_are_not_credentials(name):
    assert not is_credential_name(name)
    assert SECRET in text_of({name: SECRET})


@pytest.mark.parametrize("name", ["\u0570assword", "passw\u1d0frd", "p\u0430ssw\u043erd"])
def test_limitation_other_script_homoglyphs_are_not_folded(name):
    """Armenian small ho and a small-capital letter are not in the Cyrillic/Greek fold table; the Cyrillic 'a' + 'o' case IS folded (control)."""
    expect_masked = name == "p\u0430ssw\u043erd"
    assert (SECRET not in text_of({name: SECRET})) == expect_masked


@pytest.mark.parametrize("params", [
    {"v": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.abcdefSECRETVAL123"},
    {"data": "U0VDUkVUVkFMMTIz"},                                   # base64 of SECRETVAL123 under an innocuous name
    {"v": "curl -u user:" + SECRET + " https://h"},
    {"v": "{password: " + SECRET + "}"},                              # unquoted keys (YAML flow / JS object literal)
    {"h": [("api_key", SECRET, "x")]},                                 # a 3-item header tuple is not a [name, value] pair
])
def test_limitation_not_covered_values(params):
    """JWT-looking values, base64 values, 'curl -u user:pass', unquoted flow keys and 3-tuples are NOT masked when the NAME is innocuous (the fixer lists the innocuous-name case; the others are new here)."""
    out = text_of(params)
    assert SECRET in out or "U0VDUkVU" in out


def test_limitation_hex_encoded_secret_is_stored_in_hex_and_not_detected():
    hexed = SECRET.encode().hex()
    assert hexed in text_of({"data": hexed})


# ------------------------------------------------------------------------------------------------------------- over-redaction
def repo_request_names() -> list[str]:
    """Names of request parameters / headers / payload keys used by the repo's provider, adapter and web API code: dict keys of params=/data=/headers= arguments, '?x=' query keys in string constants, and string keys read from payloads."""
    ident = re.compile(r"^[A-Za-z][A-Za-z0-9_.\-]{1,40}$")
    names = set()
    for d in ("src/marketdata", "src/data", "src/fundamentals", "src/webapp"):
        for p in sorted((ROOT / d).rglob("*.py")):
            tree = ast.parse(p.read_text())
            for n in ast.walk(tree):
                if isinstance(n, ast.Call):
                    for kw in n.keywords:
                        if kw.arg in ("params", "data", "headers") and isinstance(kw.value, ast.Dict):
                            names |= {k.value for k in kw.value.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
                    if isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                        names.add(n.args[0].value)
                if isinstance(n, ast.Constant) and isinstance(n.value, str):
                    names |= {m.group(1) for m in re.finditer(r"[?&]([A-Za-z_][A-Za-z0-9_.\-]*)=", n.value)}
                if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
                    names.add(n.slice.value)
    return sorted(x for x in names if ident.match(x))


def test_over_redaction_rate_on_300_names_from_the_repo_is_small_and_the_false_positives_are_listed():
    names = repo_request_names()
    assert len(names) > 1500, len(names)
    sample = random.Random(20261224).sample(names, 300)
    masked = [n for n in sample if is_credential_name(n)]
    fp_sample = [n for n in masked if not re.search(r"(?i)api[_-]?key|authorization|^token$|^auth$|credential$|^X-Token$|Subscription-Key", n)]
    test_over_redaction_rate_on_300_names_from_the_repo_is_small_and_the_false_positives_are_listed.stats = (len(names), len(masked), fp_sample)
    assert len(masked) <= 6, masked                                                       # measured: 2 of 300 (0.7 %); the whole population: about 0.9 %
    population = [n for n in names if is_credential_name(n)]
    assert len(population) / len(names) < 0.02


KNOWN_OVER_REDACTED = ["EntityCentralIndexKey", "dataset_key", "idempotency_key", "key_id", "obs_key", "signal_key", "commit_key", "key_notes", "key_sha256", "active_key_id", "origin_verified_by_token", "panel_token", "key"]


@pytest.mark.parametrize("name", KNOWN_OVER_REDACTED)
def test_known_over_redacted_non_secret_names_are_masked_and_a_replay_loses_them(name):
    """DOCUMENTED over-redaction: the word-boundary rule masks any NAME containing the word key/token (a CIK called EntityCentralIndexKey, a dataset key, an idempotency key). Conservative (no secret leaks) but the stored
    parameters no longer tell two such requests apart."""
    assert is_credential_name(name)


def test_replay_loses_the_values_of_over_redacted_names(tmp_path):
    s = RawStore(tmp_path / "s")
    a = s.put(b"x", endpoint="sim://x", params={"EntityCentralIndexKey": "0000320193", "form": "10-K"}, **KW)
    b = s.put(b"x", endpoint="sim://x", params={"EntityCentralIndexKey": "0000789019", "form": "10-K"}, **KW)
    assert a.params == b.params == {"EntityCentralIndexKey": "***", "form": "10-K"}      # two different companies, identical stored parameters


@pytest.mark.parametrize("name", ["monkey", "author", "tokens", "keyboard", "passenger", "bypass", "compass", "tokenizer", "secretary", "signal", "design", "assign", "authority", "authenticated", "keyword", "hockey", "turkey", "pin", "sigma", "signals"])
def test_look_alike_words_are_not_masked(name):
    assert not is_credential_name(name)


@pytest.mark.parametrize("text", ["Reset your password at: https://h/reset", "invalid token: expired", "the token of appreciationC:\\path\\file", "bearer of newshttp://h/p?"])
def test_limitation_a_credential_word_before_any_colon_masks_the_rest_of_the_line_including_urls_and_paths(text):
    """The header rule treats 'any words containing key/token/password/auth ... : rest' as a header, so an error message or a sentence loses everything after the colon (a URL, a Windows path, a reason). Found by the 500-dict differential:
    the scalar texts that DIFFER from the pre-fix module are exactly the ones that put a credential word before a colon. Conservative, lossy."""
    out = RawStore._redact_request("sim://x", {"v": text}, ())[1]["v"]
    assert out.endswith("***") and out != text


@pytest.mark.parametrize("line", ["Key takeaways: sharpe 1.2", "Password policy: 12 characters", "Token usage: 5", "Auth method: oauth", "Authorization policy: strict"])
def test_limitation_prose_lines_that_start_with_a_credential_word_are_masked_by_the_header_rule(line):
    """Over-redaction of free text: 'Name: value' lines whose NAME merely contains key/password/token/auth lose their value (a note or a log line, not a header)."""
    assert RawStore._redact_request("sim://x", {"v": line}, ())[1]["v"].endswith("***")


# ------------------------------------------------------------------------------------------------------------- hash stability against 359ef15
def old_store():
    src = subprocess.run(["git", "show", "359ef15:src/dataplatform/rawstore.py"], capture_output=True, text=True, cwd=ROOT)
    if src.returncode != 0:
        pytest.skip("git object 359ef15 not available")
    mod = types.ModuleType("src.dataplatform._rawstore_359_w1e")
    mod.__package__ = "src.dataplatform"
    sys.modules[mod.__name__] = mod
    exec(compile(src.stdout, "rawstore_359", "exec"), mod.__dict__)
    return mod.RawStore


NAMES = ["symbol", "ticker", "series_id", "start", "end", "interval", "limit", "page", "cursor", "sort", "order", "fields", "format", "freq", "country", "currency", "observation_start", "units", "adjusted", "region", "dataset",
         "form", "filing_type", "user-agent", "User-Agent", "Accept", "range", "period", "window", "seed", "n", "horizon", "lag", "tz", "exchange", "isin", "figi", "expiry", "strike", "right", "q", "query", "lang", "offset", "sortBy",
         "maxResults", "startDate", "endDate"]
TEXTS = ["AAPL", "2024-01-02", "https://h/p?a=1&b=2", "https://h/page#section", "HTTPS://H/Path", "http://h/p?", "a=1&b=2", "x: y", '{"a": 1, "b": [1,2]}', "[1, 2, 3]", "hello world", "1,2,3", "Mozilla/5.0 (X11; Linux) x@y.com",
         "line1\nline2: value\nline3", "  padded  ", "\u00df", "\u00e9", "", "name=val;x=y", "sim://x?x=1", "basic things here", "ftp://h/f.csv", "C:\\path\\file",
         "tokens=5", "monkey=banana", "author: me", "Set: 1"]


def scalar_dict(seed: int) -> tuple[dict, str]:
    rng = random.Random(seed)
    def val():
        k = rng.random()
        return rng.choice(TEXTS) if k < .45 else rng.randint(-10 ** 6, 10 ** 6) if k < .65 else rng.random() * 100 if k < .8 else rng.choice([True, False, None]) if k < .9 else rng.choice(TEXTS) + rng.choice(TEXTS)
    params = {rng.choice(NAMES) + (str(i) if rng.random() < .2 else ""): val() for i in range(rng.randint(0, 6))}
    return params, rng.choice(["https://h/p?a=1", "sim://x", "https://api.x.com/v1/data?symbol=AAPL&start=2020-01-01", "https://h/p?q=a+b&x=%20y"])


def test_scalar_parameter_dicts_redact_identically_to_the_pre_fix_module_on_500_dicts():
    old = old_store()
    diffs = []
    for seed in range(500):
        params, endpoint = scalar_dict(seed)
        a, b = old._redact_request(endpoint, params, ()), RawStore._redact_request(endpoint, params, ())
        if json.dumps(a, sort_keys=True, default=str) != json.dumps(b, sort_keys=True, default=str):
            diffs.append(seed)
    assert not diffs, diffs[:5]


@pytest.mark.parametrize("text,expected", [("a:b@c.d", "***@c.d"), ("https://u@h/p", "https://h/p")])
def test_the_only_intended_differences_from_the_pre_fix_module_are_userinfo(text, expected):
    """Scalar text that looks like userinfo ('user:pass@host', 'https://user@host') is rewritten now (the pre-fix module kept it). Anything else in the 500-dict differential is byte-identical."""
    assert RawStore._redact_request("sim://x", {"v": text}, ())[1]["v"] == expected
    assert old_store()._redact_request("sim://x", {"v": text}, ())[1]["v"] == text


def test_params_hash_of_a_non_secret_request_is_unchanged_in_the_stored_record(tmp_path):
    """The stored fetch record's params, and so the hash of the record, are what the pre-fix module would store for scalar non-secret parameters (end to end through put())."""
    old = old_store()
    for seed in range(40):
        params, endpoint = scalar_dict(seed)
        ep_old, p_old = old._redact_request(endpoint, params, ())
        rec = RawStore(tmp_path / f"s{seed}").put(b"b", endpoint=endpoint, params=params, **KW)
        assert (rec.endpoint, rec.params) == (ep_old, p_old) or json.dumps([rec.endpoint, rec.params], sort_keys=True) == json.dumps([ep_old, p_old], sort_keys=True), seed


# ------------------------------------------------------------------------------------------------------------- URL fuzz
SCHEMES = ["http", "https", "HTTP", "Https", "ftp", "sim", "wss", "s3", "file"]
HOSTS = ["h", "api.example.com", "EXAMPLE.org", "127.0.0.1:8080", "[::1]:80", "a-b.c.d", "localhost"]
PATHS = ["", "/", "/p", "/a/b/c.csv", "/%7Euser/x", "/a b", "/v1/data/AAPL", "//double", "/tok/en", "/keyboard", "/monkey/x", "/author/me", "/tokens/list", "/signal/x", "/bearers/x"]
QNAMES = ["a", "symbol", "q", "start", "limit", "page", "sort", "fmt", "x-y", "author", "monkey", "tokens", "signals", "design", "keyword", "passenger", "bypass", "compass", "assign", "pin", "code", "id"]
QVALS = ["1", "AAPL", "a+b", "%20", "%E2%82%AC", "", "x=y", "2020-01-01", "a,b,c", "{}", "[1,2]", "a;b", "\u00e9"]


def fuzz_url(rng: random.Random) -> str:
    u = rng.choice(SCHEMES) + "://" + rng.choice(HOSTS) + rng.choice(PATHS)
    if rng.random() < .7:
        u += "?" + "&".join(f"{rng.choice(QNAMES)}={rng.choice(QVALS)}" for _ in range(rng.randint(0, 3)))
    if rng.random() < .3:
        u += "#" + rng.choice(["frag", "a=1", "top"])
    if rng.random() < .1:
        u += "?"
    return u


def test_a_url_without_a_secret_inside_text_is_byte_identical_500_urls():
    rng = random.Random(20261224)
    changed = []
    for _ in range(500):
        u = fuzz_url(rng)
        text = rng.choice(["{u}", "see {u} now", "{u}, then {u}", "<{u}>", "({u})"]).format(u=u)
        out = RawStore._redact_request("sim://x", {"v": text}, ())[1]["v"]
        if out != text:
            changed.append((text, out))
    assert not changed, changed[:5]


def test_a_url_with_a_secret_loses_only_the_secret_500_urls():
    rng = random.Random(20261225)
    leaked, damaged = [], []
    for _ in range(500):
        u = fuzz_url(rng).rstrip("?")                                               # a second '?' would put the credential INSIDE the previous value (it is data in a standard query parse)
        name = rng.choice(["api_key", "token", "password", "X-Amz-Signature", "access_token", "clientSecret", "sig"])
        sep = "&" if "?" in u.split("#")[0] and not u.split("#")[0].endswith("?") else "?"
        base, _, frag = u.partition("#")
        u2 = base + sep + f"{name}={SECRET}" + ("#" + frag if frag else "")
        out = RawStore._redact_request("sim://x", {"v": "see " + u2 + " now"}, ())[1]["v"]
        if SECRET in out:
            leaked.append((u2, out))
        elif not out.startswith("see ") or not out.endswith(" now"):
            damaged.append((u2, out))
    assert not leaked and not damaged, (leaked[:3], damaged[:3])


def test_normalise_name_is_idempotent_and_stable():
    for n in ["clientSecret", "client.secret", " API_KEY ", "\uff21pi", "a-b_c d", "", "___", "X-Amz-Signature", "p\u0430ssword"]:
        once = normalise_name(n)
        assert normalise_name(once) == once
