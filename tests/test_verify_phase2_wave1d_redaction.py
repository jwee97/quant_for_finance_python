"""Wave 1d (P24.02.01): the ONE redaction rule and the text scrub attacked with a second adversarial corpus (separators, nesting, objects, exception text, URL encodings, bodies, log lines), over-redaction of look-alike
names, and a differential of 400 random parameter dicts against the pre-fix redaction (359ef15, embedded). Synthetic secrets only."""
from __future__ import annotations

import dataclasses
import json
import random
from urllib import parse

import pytest

from src.dataplatform.rawstore import SECRET_PARAMS, RawStore, is_credential_name
from src.utils.providers import redact

SECRET = "SECRETVAL123"
KW = dict(provider="simulated", dataset="fundamentals", retrieved_at="2026-12-23T10:00:00Z")
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)


@dataclasses.dataclass
class Cfg:
    client_secret: str = SECRET


class Obj:
    def __repr__(self):
        return "Obj(api_key='SECRETVAL123')"


def stored(tmp_path, params=None, endpoint="sim://x"):
    rec = RawStore(tmp_path / "s").put(b"b", endpoint=endpoint, params=params or {}, **KW)
    return json.dumps([rec.endpoint, rec.params])


def deep(n, leaf):
    d = leaf
    for _ in range(n):
        d = {"k": d}
    return d


MUST_NOT_LEAK = {
    "camel": {"clientSecret": SECRET}, "pascal": {"ClientSecret": SECRET}, "upper_snake": {"CLIENT_SECRET": SECRET}, "kebab": {"client-secret": SECRET}, "header": {"X-Auth-Token": SECRET}, "xapikey": {"X-API-Key": SECRET},
    "nested5": deep(5, {"api_key": SECRET}), "nested19": deep(19, {"api_key": SECRET}), "list_of_list": {"a": [[["token", SECRET]]]}, "list_of_list_dict": {"a": [[{"password": SECRET}]]}, "tuple": {"a": ({"secret": SECRET},)},
    "dataclass_dict": {"cfg": dataclasses.asdict(Cfg())}, "exc_eq": {"err": str(ValueError("bad api_key=SECRETVAL123 here"))}, "exc_json": {"err": 'x "token": "SECRETVAL123"'},
    "url_pct_name": {"u": "https://h/p?api%5Fkey=SECRETVAL123"}, "url_pct_value": {"u": "https://h/p?token=SECRET%56AL123"}, "url_frag": {"u": "https://h/p#access_token=SECRETVAL123"},
    "url_userinfo": {"u": "https://user:SECRETVAL123@h/p"}, "url_in_text": {"u": "see https://user:SECRETVAL123@h/p?x=1 now"}, "bearer_log": {"line": "2026-01-01 INFO Authorization: Bearer SECRETVAL123 ok"},
    "json_text": {"body": json.dumps({"auth": {"client_secret": SECRET}})}, "json_text_double": {"body": json.dumps(json.dumps({"password": SECRET}))}, "form_body": {"body": "grant_type=x&client_secret=SECRETVAL123&b=1"},
    "semicolon": {"q": "a=1;token=SECRETVAL123"}, "path_token": {"u": "https://api.telegram.org/bot123456:SECRETVAL123/getMe"}, "path_marker": {"u": "https://h/token/SECRETVAL123/x"},
    "header_pairs": {"h": [["Authorization", "Bearer SECRETVAL123"], ["x-api-key", SECRET]]}, "int_key": {1: "a", "1": "b"}, "mixed_case_key": {"ApIkEy": SECRET},
}


@pytest.mark.parametrize("name", sorted(MUST_NOT_LEAK))
def test_credential_never_reaches_the_record(tmp_path, name):
    out = stored(tmp_path, MUST_NOT_LEAK[name])
    assert SECRET not in out and "SECRET%56AL123" not in out, out[:300]


@pytest.mark.parametrize("endpoint", ["https://h/p?api_key=SECRETVAL123&x=1#t", "https://u:SECRETVAL123@h/", "https://h/%74oken/SECRETVAL123", "https://h/p?Api%2DKey=SECRETVAL123", "https://h/p?a=1&&token=SECRETVAL123", "https://h/p?token=SECRETVAL123=x",
                                      "https://h/p?x=1;token=SECRETVAL123", "https://h/p#token=SECRETVAL123", "https://h/key/SECRETVAL123", "HTTPS://H/P?API_KEY=SECRETVAL123"])
def test_credential_in_the_endpoint_never_reaches_the_record(tmp_path, endpoint):
    assert SECRET not in stored(tmp_path, {}, endpoint)


@pytest.mark.parametrize("name", ["client.secret", "client secret", "client:secret", "oauth.client.secret", "spring.api.key", "auth.token", "db.password", " api_key ", "token\t"])
@strict("W1D-R1: the credential-name rule treats only '_' and '-' (and camelCase) as word separators. Names written with '.', ' ', ':' or '/' (Java-properties / dotted configuration keys: client.secret, oauth.client.secret, db.password, auth.token) are not recognised and the value is stored in clear, in parameter names and in endpoint query strings")
def test_pin_dot_space_and_colon_separated_credential_names_are_masked(tmp_path, name):
    assert SECRET not in stored(tmp_path, {name: SECRET})


@strict("W1D-R1 (endpoint): https://h/p?client.secret=<x> is stored with the secret")
def test_pin_dotted_credential_name_in_the_endpoint_query_is_masked(tmp_path):
    assert SECRET not in stored(tmp_path, {}, "https://h/p?client.secret=SECRETVAL123")


@pytest.mark.parametrize("value", ["Cfg(client_secret='SECRETVAL123')", "failed: client_secret='SECRETVAL123' retry", "Obj(api_key='SECRETVAL123')", "{'a': 1, 'ok': Cfg(password=\"SECRETVAL123\")}"])
@strict("W1D-R2: a Python repr / exception text with a QUOTED value (name='value', the form dataclasses, objects and most exception messages use) is half-masked: the pair regex stops at the quote, so the stored text reads client_secret=***'SECRETVAL123' and the secret survives right after the mask")
def test_pin_quoted_value_after_equals_is_masked(tmp_path, value):
    assert SECRET not in stored(tmp_path, {"v": value})


def test_object_values_are_stored_through_their_text_and_scrubbed_like_text(tmp_path):
    out = stored(tmp_path, {"cfg": Cfg(), "o": Obj()})
    assert out.count("***") >= 2                                                                  # the mask is applied; the pins above show the quoted form that still leaks


@pytest.mark.parametrize("line", ["Authorization: SECRETVAL123", "x-api-key: SECRETVAL123", "password: SECRETVAL123", "Cookie: session=SECRETVAL123; Path=/", "X-Auth-Token: SECRETVAL123"])
@strict("W1D-R3: a raw header line 'Name: value' (a request dump pasted into a parameter) is stored in clear unless the value starts with Bearer/Basic: the scrub knows 'name=value' pairs and JSON pairs but not the 'Name: value' form")
def test_pin_header_lines_with_credential_names_are_masked(tmp_path, line):
    assert SECRET not in stored(tmp_path, {"dump": line})


def test_residual_limits_that_are_stated_and_not_pinned(tmp_path):
    """Recorded, not asserted as defects: a double-percent-encoded name, a multipart body whose field name sits on its own line, a user:password@host text without a scheme, a fullwidth/homoglyph name. Each is a credential only to a
    reader that decodes it twice / is a look-alike name no provider reads; the leak status is measured so the report can state it."""
    leaks = {}
    for k, v in {"double_encoded": {"u": "https://h/p?api%255Fkey=SECRETVAL123"}, "multipart": {"b": '--b\r\nContent-Disposition: form-data; name="api_key"\r\n\r\nSECRETVAL123\r\n--b--'},
                 "userinfo_no_scheme": {"u": "user:SECRETVAL123@h/p"}, "fullwidth_name": {"\uff21\uff30\uff29_\uff2b\uff25\uff39": SECRET}, "homoglyph_secret": {"s\u0435cret": SECRET}}.items():
        leaks[k] = SECRET in stored(tmp_path, v)
    test_residual_limits_that_are_stated_and_not_pinned.leaks = leaks
    assert isinstance(leaks, dict)


# ------------------------------------------------------------------------------------------------------------- over-redaction
@pytest.mark.parametrize("name", ["monkey", "tokenizer", "keyboard", "author", "passport", "authoritative", "authority", "tokens", "max_tokens", "keys", "sigma", "signal", "design", "assign", "pass", "secretary", "secrets", "donkey", "turkey", "hotkey", "keystore", "keyword", "passwordless", "author_id"])
def test_look_alike_names_are_not_credentials(name, tmp_path):
    assert is_credential_name(name) is False
    assert "VALUE-" + name in stored(tmp_path, {name: "VALUE-" + name})


@pytest.mark.parametrize("name", ["sort_key", "page_token", "next_token", "cache_key", "primary_key", "partition_key", "idempotency_key", "auth_method", "signature_type", "sig_digits", "secret_santa", "monKey", "tokenId", "password_hint"])
def test_known_false_positives_are_masked_by_design_and_this_is_recorded(name):
    """Conservative direction: a word-bounded 'key'/'token'/'auth'/'sig' is a credential even when it is a sort key or a pagination cursor. Cost: the record loses the VALUE of such a parameter (the request cannot be replayed
    from provenance); the fetch id of two requests that differ only in it is the same. Reported as a limitation, not a defect (leaking is the worse error)."""
    assert is_credential_name(name) is True


# ------------------------------------------------------------------------------------------------------------- differential vs the pre-fix redaction
def old_redact_request(endpoint, params, secrets=()):
    split = parse.urlsplit(str(endpoint))
    query = parse.parse_qsl(split.query, keep_blank_values=True)
    clean_q = [(k, "***" if SECRET_PARAMS.search(k) else v) for k, v in query]
    ui = split.netloc.rsplit("@", 1)
    netloc = ui[-1] if len(ui) == 2 else split.netloc
    ep = redact(parse.urlunsplit((split.scheme, netloc, split.path, parse.urlencode(clean_q, safe="*"), "")), *secrets)
    out = {}
    for k, v in params.items():
        out[redact(str(k), *secrets)] = "***" if SECRET_PARAMS.search(str(k)) else (v if isinstance(v, (int, float, bool)) or v is None else redact(str(v), *secrets))
    return ep, out


WORDS = ["alpha", "price", "AAPL", "2026-01-01", "x y", "a-b", "path/to/x", "1.5", "tokenizer", "keyboard", "e\u00e9", "\u65e5\u672c", "ok", "", "a b c", "k:v", "100%", "x?y", "(1)", "[a]"]
KEYS = ["symbol", "interval", "fmt", "start", "end", "from", "limit", "Q", "q_1", "x-y", "adjusted", "monkey", "author", "tokenizer", "api_key", "token", "Authorization", "client_secret", "password", "sig"]


def scalar_dict(rng):
    d = {}
    for _ in range(rng.randint(0, 6)):
        k = rng.choice(KEYS)
        v = rng.choice([rng.randint(-5, 5), rng.random(), None, True, False, rng.choice(WORDS), " ".join(rng.choice(WORDS) for _ in range(3))])
        d[k] = v
    return d


def container_dict(rng):
    d = scalar_dict(rng)
    d[rng.choice(["syms", "opts", "range"])] = rng.choice([[1, 2], ["a", "b"], {"x": 1}, {"nested": {"a": [1, 2]}}, (1, 2), []])
    return d


def test_400_random_dicts_scalar_only_are_identical_to_the_pre_fix_redaction_and_containers_differ_only_by_design():
    rng = random.Random(404)
    same = differ_container = 0
    for i in range(400):
        endpoint = rng.choice(["sim://x", "https://h/p?a=1&b=2", "https://h/p", "http://h/p?x=%41&y=", "https://u@h/p?z=1", "https://h/p?q=a b", "https://h/p?api_key=K&x=1"])
        if i % 2 == 0:
            params = scalar_dict(rng)
            assert RawStore._redact_request(endpoint, params, ()) == old_redact_request(endpoint, params), (endpoint, params)
            same += 1
        else:
            params = container_dict(rng)
            new = RawStore._redact_request(endpoint, params, ())
            old = old_redact_request(endpoint, params)
            assert new[0] == old[0]
            keys = [k for k in params if not isinstance(params[k], (int, float, bool, str, type(None)))]
            for k, v in new[1].items():
                if k not in keys:
                    assert v == old[1][k], (k, v, old[1][k])
            differ_container += any(new[1][k] != old[1][k] for k in keys if not is_credential_name(k))
    assert same == 200
    assert differ_container >= 150                                                                 # the container values changed encoding (structure kept instead of str()): by design, stated in KNOWN_LIMITATIONS


def test_realistic_non_secret_text_values_are_not_rewritten_except_by_the_documented_url_and_basic_rules():
    rng = random.Random(9)
    changed = []
    for _ in range(3000):
        v = " ".join(rng.choice(WORDS + ["http://h/p?q=1", "https://h/a?b=c&d=e", "2024-01-02T03:04:05Z", "a=1", "x=2&y=3", "{\"a\": 1}", "[1, 2]", "O'Reilly", "t=1;u=2"]) for _ in range(rng.randint(1, 4)))
        new = RawStore._redact_request("sim://x", {"v": v}, ())[1]["v"]
        if new != v:
            changed.append((v, new))
    assert not changed, changed[:5]


@pytest.mark.parametrize("value", ["https://h/page#section", "HTTPS://H/Path", "http://h/p?"])
@strict("W1D-R4: a NON-secret URL held in a parameter value is rewritten by the scrub (fragment dropped, scheme lower-cased, a bare '?' dropped); the first version stored it verbatim. The change alters provenance of a non-secret value (the endpoint is normalised on purpose; parameter values were not)")
def test_pin_non_secret_url_values_are_stored_verbatim(value):
    assert RawStore._redact_request("sim://x", {"v": value}, ())[1]["v"] == value


@pytest.mark.parametrize("secret", ["abcdef", "a" * 40, "p@ss w/rd?&=", "\u00e9\u00e8\u00ea\u00eb\u00ec\u00ed"])
def test_configured_secrets_in_any_position_are_refused_not_stored(tmp_path, secret):
    store = RawStore(tmp_path / "s")
    for kw in ({"params": {"a": f"x {secret} y"}}, {"params": {secret: 1}}, {"endpoint": f"https://h/{parse.quote(secret, safe='')}"}, {"params": {"n": {"m": [secret]}}}):
        kw.setdefault("endpoint", "sim://x")
        rec = store.put(b"b", secrets=(secret,), **KW, **kw) if False else None
        try:
            r = store.put(b"b", secrets=(secret,), **KW, **kw)
        except Exception:
            continue
        assert secret not in json.dumps([r.endpoint, r.params]) and parse.quote(secret, safe="") not in json.dumps([r.endpoint, r.params])


def test_hash_of_a_non_secret_request_is_stable_between_two_stores(tmp_path):
    a = RawStore(tmp_path / "a").put(b"b", endpoint="https://h/p?x=1", params={"symbol": "AAPL", "n": 3, "w": ["a", "b"]}, **KW)
    b = RawStore(tmp_path / "b").put(b"b", endpoint="https://h/p?x=1", params={"w": ["a", "b"], "n": 3, "symbol": "AAPL"}, **KW)
    assert a.fetch_id == b.fetch_id and a.record_sha256 == b.record_sha256
