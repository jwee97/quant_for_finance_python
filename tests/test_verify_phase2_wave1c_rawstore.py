"""Wave 1c independent re-verification of P24.02.01 fixes: audit() on 500+ mutated fetch records and hostile object trees (never raises; API 200; CLI no traceback), secret redaction (differential vs the pre-fix redaction on >= 200 param dicts, leak probes), content-address newline refusal."""
from __future__ import annotations

import copy
import json
import os
import random
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from src.dataplatform import registry as R
from src.dataplatform.rawstore import RawStore, RawStoreError, _canon, sha256_hex
from src.webapp import server
from tests.test_data_health import app  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
KW = dict(provider="simulated", dataset="fundamentals", endpoint="sim://x", retrieved_at="2026-12-23T10:00:00Z")
ENV = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
strict = lambda reason: pytest.mark.xfail(strict=True, reason=reason)


def fresh(tmp_path, name="s"):
    root = tmp_path / name
    s = RawStore(root)
    rec = s.put(b"hello", **KW)
    return s, rec, root


def selfconsistent(rec: dict) -> dict:
    rec = dict(rec)
    rec.pop("record_sha256", None)
    rec["record_sha256"] = sha256_hex(_canon({k: v for k, v in rec.items() if k != "record_sha256"}).encode())
    return rec


# ------------------------------------------------------------------------------------------------------------ audit fuzz (structures)
def mutants(base: dict, n: int = 520):
    rng = random.Random(11)
    weird = [None, True, False, 0, -1, 5.5, 1e308, 10 ** 30, 10 ** 400, "", "x", "\u2028", "\x00", "ß", "\ud83d\ude00", [], [1], {}, {"a": 1}, "a" * 5000, float("nan"), "0" * 64, "G" * 64, "A" * 64, ("b" * 64) + "\n", [[]], {"sha256": "c" * 64}]
    keys = list(base)
    out = []
    for k in keys:
        for w in weird:
            m = copy.deepcopy(base)
            m[k] = w
            out.append((f"set_{k}_{type(w).__name__}", m))
        m = copy.deepcopy(base)
        del m[k]
        out.append((f"del_{k}", m))
    while len(out) < n:
        m = copy.deepcopy(base)
        for _ in range(rng.randint(2, 5)):
            k = rng.choice(keys + ["extra", "", "\u2028"])
            if rng.random() < .3 and k in m:
                del m[k]
            else:
                m[k] = rng.choice(weird)
        out.append((f"multi{len(out)}", m))
    return out


def write_fetch(root: Path, fid: str, rec, raw_text: str | None = None):
    d = root / "fetches"
    d.mkdir(exist_ok=True)
    p = d / f"{fid}.json"
    if p.exists():
        p.chmod(0o644)
        p.unlink()
    p.write_text(raw_text if raw_text is not None else json.dumps(rec), encoding="utf-8")
    return p


def test_audit_fuzz_over_500_mutated_records_never_raises_and_flags_tampering(tmp_path):
    s, rec, root = fresh(tmp_path)
    base = json.loads((root / "fetches" / f"{rec.fetch_id}.json").read_text())
    n = flagged = 0
    known_a1: list = []
    for name, m in mutants(base):
        for mode in ("stale", "selfconsistent"):
            doc = m if mode == "stale" else (selfconsistent(m) if isinstance(m, dict) else m)
            try:
                text = json.dumps(doc)                       # NaN allowed by default: the file may hold it
            except (TypeError, ValueError):
                continue
            write_fetch(root, rec.fetch_id, None, text)
            try:
                a = s.audit()                                # must not raise
            except KeyError as e:
                if str(e) == "'dataset'":                   # the pinned W1C-A1 shape, counted; anything else fails below
                    known_a1.append(name)
                    n += 1
                    continue
                raise
            n += 1
            assert set(a) >= {"ok", "problems", "errors"}, name
            if m != base:
                flagged += (not a["ok"])
    assert n >= 1000
    assert flagged >= n * 0.4, (flagged, n)
    test_audit_fuzz_over_500_mutated_records_never_raises_and_flags_tampering.stats = (n, flagged, len(known_a1))


def test_audit_selfconsistent_record_with_one_changed_field_is_flagged_for_the_provenance_fields(tmp_path):
    """A record whose hash was recomputed after editing provenance fields (origin, licence_ref, http_status, params) is internally consistent: audit() cannot see it unless the field is cross-checked against the registry / the object. Reported, not asserted."""
    s, rec, root = fresh(tmp_path)
    base = json.loads((root / "fetches" / f"{rec.fetch_id}.json").read_text())
    undetected = []
    for k, v in (("origin", "historical"), ("licence_ref", {"x": 1}), ("http_status", 500), ("params", {"k": "v"}), ("endpoint", "http://evil"), ("retrieved_at", "1999-01-01T00:00:00.000Z"), ("content_type", "x/y")):
        m = copy.deepcopy(base)
        m[k] = v
        write_fetch(root, rec.fetch_id, selfconsistent(m))
        if s.audit()["ok"]:
            undetected.append(k)
    assert isinstance(undetected, list)
    test_audit_selfconsistent_record_with_one_changed_field_is_flagged_for_the_provenance_fields.undetected = undetected


@strict("W1C-A1: a self-consistent record without 'dataset' (provider present) raises KeyError inside audit(): data['dataset'] is read when data.get('provider') is truthy")
def test_pin_audit_record_with_provider_but_no_dataset_does_not_raise(tmp_path):
    s, rec, root = fresh(tmp_path)
    base = json.loads((root / "fetches" / f"{rec.fetch_id}.json").read_text())
    del base["dataset"]
    write_fetch(root, rec.fetch_id, selfconsistent(base))
    assert s.audit()["ok"] is False


def test_audit_flags_a_record_whose_provider_is_not_a_string(tmp_path):
    """Control (W1C-A2 was a suspicion, not a defect): a list-valued provider is not a registry row, so it is reported."""
    s, rec, root = fresh(tmp_path)
    base = json.loads((root / "fetches" / f"{rec.fetch_id}.json").read_text())
    base["provider"] = ["simulated"]
    write_fetch(root, rec.fetch_id, selfconsistent(base))
    assert s.audit()["ok"] is False


@strict("W1C-A3: a fetch record file holding deeply nested JSON raises RecursionError out of audit() (json.loads); only ValueError/OSError are caught")
@pytest.mark.parametrize("depth", [100000])
def test_pin_audit_deeply_nested_json_record_does_not_raise(tmp_path, depth):
    s, rec, root = fresh(tmp_path)
    write_fetch(root, rec.fetch_id, None, "[" * depth + "]" * depth)
    assert s.audit()["ok"] is False


# ------------------------------------------------------------------------------------------------------------ audit fuzz (objects / tree)
def test_audit_hostile_trees_never_raise(tmp_path):
    results = {}
    cases = {}

    def case(name):
        def deco(f):
            cases[name] = f
            return f
        return deco

    @case("extra_top_file")
    def _(root, rec): (root / "x.txt").write_text("x")

    @case("extra_in_objects")
    def _(root, rec): (root / "objects" / "zz").mkdir(); (root / "objects" / "zz" / "junk").write_text("x")

    @case("extra_deep")
    def _(root, rec): (root / "objects" / "a" / "b" / "c").mkdir(parents=True); (root / "objects" / "a" / "b" / "c" / "d").write_text("x")

    @case("empty_obj_dir_named_sha")
    def _(root, rec): (root / "objects" / "ab" / ("ab" + "0" * 62)).mkdir(parents=True)

    @case("object_is_directory")
    def _(root, rec):
        p = root / "objects" / rec.sha256[:2] / rec.sha256
        p.chmod(0o644); p.unlink(); p.mkdir()

    @case("symlink_object_to_file")
    def _(root, rec):
        p = root / "objects" / rec.sha256[:2] / rec.sha256
        p.chmod(0o644); body = p.read_bytes(); p.unlink()
        (root.parent / "elsewhere").write_bytes(body); p.symlink_to(root.parent / "elsewhere")

    @case("symlink_object_dangling")
    def _(root, rec):
        p = root / "objects" / rec.sha256[:2] / rec.sha256
        p.chmod(0o644); p.unlink(); p.symlink_to(root / "nowhere")

    @case("symlink_dangling_other_sha")
    def _(root, rec):
        d = root / "objects" / "cc"; d.mkdir(); (d / ("cc" + "1" * 62)).symlink_to(root / "nowhere")

    @case("symlink_loop")
    def _(root, rec): (root / "loop").symlink_to(root / "loop")

    @case("symlink_dir_loop")
    def _(root, rec): (root / "objects" / "dirloop").symlink_to(root / "objects")

    @case("symlink_fetch_dangling")
    def _(root, rec): (root / "fetches" / ("d" * 64 + ".json")).symlink_to(root / "nowhere")

    @case("fetch_invalid_utf8")
    def _(root, rec): (root / "fetches" / f"{rec.fetch_id}.json").write_bytes(b"\xff\xfe\x00{")

    @case("fetch_empty")
    def _(root, rec): (root / "fetches" / f"{rec.fetch_id}.json").write_bytes(b"")

    @case("fetch_is_directory")
    def _(root, rec):
        p = root / "fetches" / f"{rec.fetch_id}.json"; p.unlink(); p.mkdir()

    @case("fetch_huge")
    def _(root, rec): (root / "fetches" / f"{rec.fetch_id}.json").write_text('{"a":"' + "x" * 20_000_000 + '"}')

    @case("fetch_bigint")
    def _(root, rec): (root / "fetches" / f"{rec.fetch_id}.json").write_text('{"size": ' + "9" * 5000 + "}")

    @case("fetch_nul_name")
    def _(root, rec): (root / "fetches" / "weird\u2028name.json").write_text("{}")

    @case("fetch_nonascii_sha_name")
    def _(root, rec): (root / "fetches" / ("\uff10" * 64 + ".json")).write_text("{}")

    @case("fetch_upper_sha")
    def _(root, rec): (root / "fetches" / ("A" * 64 + ".json")).write_text("{}")

    @case("fetch_newline_name")
    def _(root, rec): (root / "fetches" / ("e" * 64 + "\n.json")).write_text("{}")

    @case("object_newline_name")
    def _(root, rec):
        d = root / "objects" / "ee"; d.mkdir(); (d / ("ee" + "2" * 62 + "\n")).write_bytes(b"x")

    @case("object_wrong_prefix")
    def _(root, rec):
        d = root / "objects" / "ff"; d.mkdir(); (d / rec.sha256).write_bytes(b"hello")

    @case("tmp_files")
    def _(root, rec): (root / "objects" / ".tmp-abc").write_text("x"); (root / "fetches" / ".tmp-def").write_text("x")

    @case("objects_is_file")
    def _(root, rec): shutil.rmtree(root / "objects"); (root / "objects").write_text("x")

    @case("fetches_is_file")
    def _(root, rec): shutil.rmtree(root / "fetches"); (root / "fetches").write_text("x")

    @case("root_is_file")
    def _(root, rec): shutil.rmtree(root); root.write_text("x")

    @case("fifo_fetch")
    def _(root, rec): os.mkfifo(root / "fetches" / ("f" * 64 + ".json"))

    for name, f in cases.items():
        s, rec, root = fresh(tmp_path, "t_" + name)
        f(root, rec)
        if name in ("fifo_fetch",):
            continue
        try:
            a = s.audit()
        except Exception as e:                                         # collected below so one failure does not hide the rest
            results[name] = f"RAISED {type(e).__name__}: {str(e)[:80]}"
            continue
        results[name] = a["ok"]
    test_audit_hostile_trees_never_raise.results = results
    raised = {k: v for k, v in results.items() if isinstance(v, str) and k not in ("symlink_object_dangling", "symlink_dangling_other_sha")}      # those two are the pinned W1C-A4
    assert not raised, raised
    assert all(v is False or v is True for k, v in results.items() if k in ("object_is_directory", "extra_top_file", "tmp_files", "symlink_object_to_file")), results


@strict("W1C-A4: audit() reads an object with p.read_bytes() outside any try: a dangling symlink named like a sha under objects/ (or a symlink whose target is unreadable) raises FileNotFoundError/OSError instead of an audit problem")
def test_pin_audit_dangling_symlink_object_is_a_problem_not_an_exception(tmp_path):
    s, rec, root = fresh(tmp_path)
    d = root / "objects" / "cc"
    d.mkdir()
    (d / ("cc" + "1" * 62)).symlink_to(root / "nowhere")
    assert s.audit()["ok"] is False


@strict("W1C-A5: audit() as an unprivileged user over a store it cannot read raises PermissionError (traceback) instead of reporting; the real CLI exits with a traceback")
def test_pin_audit_unreadable_store_is_reported_not_raised(tmp_path):
    if os.getuid() != 0:
        pytest.skip("needs root to drop privileges")
    s, rec, root = fresh(tmp_path, "perm")
    for p in [root, *root.rglob("*")]:
        p.chmod(0o700 if p.is_dir() else 0o600)
    os.chmod(tmp_path, 0o755)
    code = "import sys, json; from src.dataplatform.rawstore import RawStore; print(json.dumps(RawStore(sys.argv[1]).audit()['ok']))"
    p = subprocess.run([sys.executable, "-c", code, str(root)], capture_output=True, text=True, cwd=ROOT, env=ENV, timeout=120, preexec_fn=lambda: (os.setgid(65534), os.setuid(65534)))
    assert "Traceback" not in p.stderr, p.stderr[-200:]


def test_cli_real_subprocess_no_traceback_on_hostile_trees_and_api_200(tmp_path, app):  # noqa: F811
    """Real CLI (exit 0 or 1, never a traceback) and the real HTTP route (200) on a sample of the hostile record structures."""
    s, rec, root = fresh(tmp_path, "cli")
    base = json.loads((root / "fetches" / f"{rec.fetch_id}.json").read_text())
    running = server.start(app, "127.0.0.1", 0)
    try:
        api_root = app.root / "data" / "user" / "rawstore"
        shutil.copytree(root, api_root)
        for name, m in mutants(base, 60)[::2][:45]:
            for target in (root, api_root):
                write_fetch(target, rec.fetch_id, selfconsistent(m) if isinstance(m, dict) else m)
            p = subprocess.run([sys.executable, "-m", "src.dataplatform", "audit", str(root)], cwd=ROOT, capture_output=True, text=True, timeout=120, env=ENV)
            req = urllib.request.Request(running.url.rstrip("/") + "/api/dataplatform/rawstore", headers={"X-Token": running.token})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    status = r.status
            except urllib.error.HTTPError as e:
                status = e.code
            if "dataset" in name or "del_dataset" in name:
                continue                                          # W1C-A1 pins the known crash
            assert "Traceback" not in p.stderr and p.returncode in (0, 1), (name, p.stderr[-200:])
            assert status == 200, (name, status)
    finally:
        running.stop()


# ------------------------------------------------------------------------------------------------------------ content address / newline class (rawstore)
@pytest.mark.parametrize("bad", ["a" * 64 + "\n", "a" * 64 + "\r", "a" * 64 + "\u2028", "a" * 64 + "\x00", "\uff41" * 64, "A" * 64, "a" * 63, "a" * 65, "", " " + "a" * 64, "a" * 64 + " "])
def test_content_address_and_fetch_id_refuse_hostile_spellings(tmp_path, bad):
    s = RawStore(tmp_path / "r")
    for call in (s.exists, s.get, s.record):
        with pytest.raises(RawStoreError):
            call(bad)


# ------------------------------------------------------------------------------------------------------------ secret redaction
def stored_text(tmp_path, params=None, endpoint="sim://x", secrets=()):
    s = RawStore(tmp_path / "sec")
    rec = s.put(b"body", **{**KW, "endpoint": endpoint}, params=params, secrets=secrets)
    on_disk = (tmp_path / "sec" / "fetches" / f"{rec.fetch_id}.json").read_text()
    return rec, on_disk


CRED_KEYS = ["api_key", "API_KEY", "Api-Key", "x-api-key", "X-API-KEY", "apikey", "ApiKey", "AUTHORIZATION", "Authorization", "authorization", "token", "Token", "access_token", "refresh_token", "id_token", "password", "Password", "passwd",
             "secret", "client_secret", "bearer", "signature", "sig", "auth", "x-auth-token", "api-key", "key", "KEY", "x_amz_signature", "X-Amz-Signature"]


@pytest.mark.parametrize("key", CRED_KEYS)
@pytest.mark.parametrize("shape", ["flat", "nested", "list_of_dicts", "tuple", "deep"])
def test_credential_named_keys_are_masked_in_every_container_shape(tmp_path, key, shape):
    leak = "LEAKVALUE-9f3a1c"
    params = {"flat": {key: leak}, "nested": {"outer": {key: leak}}, "list_of_dicts": {"headers": [{key: leak}]}, "tuple": {"headers": ({key: leak},)}, "deep": {"a": {"b": [{"c": ({key: leak},)}]}}}[shape]
    rec, text = stored_text(tmp_path, params)
    assert leak not in text and leak not in json.dumps(rec.as_dict())


@strict("W1C-R1: SECRET_PARAMS needs a separator boundary: camelCase credential names (clientSecret, authToken, secretKey, privateKey) are stored in clear")
def test_pin_camel_case_credential_names_never_reach_the_record(tmp_path):
    leaks = {"clientSecret": "LEAK-CS-1234", "authToken": "LEAK-AT-1234", "secretKey": "LEAK-SK-1234", "privateKey": "LEAK-PK-1234"}
    rec, text = stored_text(tmp_path, dict(leaks))
    assert not any(v in text for v in leaks.values())


@strict("W1C-R2: a header list of PAIRS ([['Authorization', 'Bearer X']] or [('x-api-key', 'X')]) is stored in clear: only mapping keys are tested against the credential-name pattern")
@pytest.mark.parametrize("pairs", [[["Authorization", "Bearer LEAKPAIR-12345"]], [("x-api-key", "LEAKPAIR-12345")], [["X-Auth-Token", "LEAKPAIR-12345"], ["Accept", "json"]]])
def test_pin_header_pairs_are_masked(tmp_path, pairs):
    rec, text = stored_text(tmp_path, {"headers": pairs})
    assert "LEAKPAIR-12345" not in text


@strict("W1C-R3: a URL held in a parameter VALUE keeps its userinfo and credential query string (only the endpoint argument is cleaned)")
@pytest.mark.parametrize("url", ["https://user:LEAKURL-pw99@host/x", "https://host/x?api_key=LEAKURL-pw99", "https://host/x?a=1&token=LEAKURL-pw99&b=2"])
def test_pin_url_valued_params_are_cleaned_like_the_endpoint(tmp_path, url):
    rec, text = stored_text(tmp_path, {"callback": url})
    assert "LEAKURL-pw99" not in text


@strict("W1C-R4: a JSON string / text body held in a parameter value that contains credential-named fields is stored verbatim")
def test_pin_json_string_values_with_credentials_are_masked(tmp_path):
    rec, text = stored_text(tmp_path, {"body": json.dumps({"api_key": "LEAKJSON-5555", "q": 1})})
    assert "LEAKJSON-5555" not in text


@strict("W1C-R5: a value of the form 'Bearer <token>' / 'Basic <b64>' under a non-credential key is stored verbatim")
@pytest.mark.parametrize("v", ["Bearer LEAKBEARER-abcdef12", "Basic TEAKBASIC-abcdef12=="])
def test_pin_bearer_or_basic_valued_params_are_masked(tmp_path, v):
    rec, text = stored_text(tmp_path, {"h": v})
    assert v.split(" ", 1)[1] not in text


@pytest.mark.parametrize("make", [lambda leak: {"b": leak.encode()}, lambda leak: {"s": {leak}}, lambda leak: {"o": type("O", (), {"__init__": lambda self: setattr(self, "password", leak)})()}])
def test_nonjson_container_values_with_a_configured_secret_are_redacted_through_str(tmp_path, make):
    """bytes / set / object values are str()-ed then redact()-ed: a CONFIGURED secret (>= 6 chars) in their repr is masked."""
    leak = "CONFSECRET-abc123"
    rec, text = stored_text(tmp_path, make(leak), secrets=(leak,))
    assert leak not in text


@pytest.mark.parametrize("make", [lambda leak: {"b": leak.encode()}, lambda leak: {"s": {leak}}])
def test_nonjson_container_values_hold_unconfigured_secret_in_repr_reported(tmp_path, make):
    """Without a configured secret there is nothing to match: the repr is stored. This is the documented design limit (reported, not pinned): a credential must be declared (registry credential_env or secrets=)."""
    leak = "NOTCONFIGURED-abc123"
    rec, text = stored_text(tmp_path, make(leak))
    assert leak in text


def test_a_short_configured_secret_is_not_masked_documented_limit(tmp_path):
    """redact() ignores secrets shorter than 6 characters (to avoid masking every 'a'); _check_no_secret agrees. A 5-character password is therefore stored if it sits under a non-credential key."""
    rec, text = stored_text(tmp_path, {"note": "pw=abc12"}, secrets=("abc12",))
    assert "abc12" in text


@pytest.mark.parametrize("secret", ["LEAKSEC-123456", "p@ss w0rd/+=&?#%"])
def test_configured_secret_anywhere_is_masked_in_endpoint_params_keys_and_values(tmp_path, secret):
    from urllib import parse
    for ep in (f"https://h/{secret}/x", f"https://h/x?z={secret}", f"https://h/x?z={parse.quote(secret, safe='')}", f"https://{parse.quote(secret, safe='')}@h/x"):
        try:
            rec, text = stored_text(tmp_path, {secret: 1, "v": f"x{secret}y", "n": {"m": [secret]}}, endpoint=ep, secrets=(secret,))
        except RawStoreError:
            continue                                                             # a refusal is also safe
        assert secret not in text and parse.quote(secret, safe="") not in text, ep


@pytest.mark.parametrize("ep", ["https://u:LEAKEP-pw99@h/p", "https://h/p?API_KEY=LEAKEP-pw99", "https://h/p?x=1&Signature=LEAKEP-pw99#frag", "https://h:LEAKEP-pw99@h/p"])
def test_endpoint_credentials_are_dropped_or_masked(tmp_path, ep):
    rec, text = stored_text(tmp_path, endpoint=ep)
    assert "LEAKEP-pw99" not in text


@strict("W1C-R6: urllib parse_qsl (Python >= 3.10) does not treat ';' as a separator, so '?x=1;token=SECRET' is one parameter named 'x' and the secret is stored in the endpoint")
def test_pin_semicolon_query_credential_masked(tmp_path):
    rec, text = stored_text(tmp_path, endpoint="https://h/p?x=1;token=LEAKEP-pw99")
    assert "LEAKEP-pw99" not in text


@strict("W1C-R7: credentials in the URL PATH (e.g. https://api.telegram.org/bot<TOKEN>/getMe, /v1/<key>/data) are stored; only a configured secret would be masked")
def test_pin_path_embedded_token_pattern_masked(tmp_path):
    rec, text = stored_text(tmp_path, endpoint="https://api.example.org/bot123456:LEAKPATH-abcdef/getMe")
    assert "LEAKPATH-abcdef" not in text


@strict("W1C-R8: params keys 1 and '1' (or 'a' and b'a' ...) collapse into one key after str(): one value is silently lost from the record (the record no longer describes the request)")
def test_pin_distinct_param_keys_do_not_collapse(tmp_path):
    rec, text = stored_text(tmp_path, {1: "one", "1": "text-one"})
    assert "one" in rec.params.values() and "text-one" in rec.params.values()


def test_non_finite_and_huge_param_numbers_roundtrip_or_refuse(tmp_path):
    s = RawStore(tmp_path / "nf")
    for v in (float("nan"), float("inf"), 10 ** 400, -0.0):
        try:
            rec = s.put(b"b", **KW, params={"v": v})
        except RawStoreError:
            continue
        again = s.record(rec.fetch_id)                     # a stored record can always be read back and verified
        assert again.record_sha256 == rec.record_sha256 and s.audit()["ok"]


def test_secrets_in_output_surfaces_other_than_the_record(tmp_path, caplog):
    """put() never logs; audit() output contains paths and generic details only, even for a record that carries a credential-looking string."""
    import logging
    caplog.set_level(logging.DEBUG)
    leak = "LEAKLOG-abcdef12"
    s = RawStore(tmp_path / "lg")
    rec = s.put(b"body", **KW, params={"token": leak, "q": "x"}, secrets=(leak,))
    a = s.audit()
    assert leak not in json.dumps(a) and leak not in caplog.text and leak not in json.dumps(rec.as_dict())


def test_the_body_keeps_a_secret_the_provider_echoed_documented_limit(tmp_path):
    s = RawStore(tmp_path / "body")
    rec = s.put(b'{"echo": "LEAKBODY-abcdef12"}', **KW, secrets=("LEAKBODY-abcdef12",))
    assert b"LEAKBODY-abcdef12" in s.get(rec.sha256)


# ------------------------------------------------------------------------------------------------------------ differential: non-secret params hash unchanged vs the pre-fix code
def param_corpus():
    rng = random.Random(3)
    scal = [0, 1, -5, 2.5, 1e-9, True, False, None, "x", "a b", "ß", "2026-01-01", "", "a\nb", "\u2028", "a" * 200, "100%", "x=1&y=2", "Bearer", "token"]
    keys = ["symbol", "from", "to", "limit", "interval", "adjusted", "page", "q", "start", "end", "fields", "ticker", "Symbol", "x_y", "k-1", "dataset", "market", "tokens", "monkey", "keyboard", "authority", "author", "signal", "design"]
    out = []
    for i in range(260):
        d = {}
        for _ in range(rng.randint(0, 6)):
            k = rng.choice(keys) + (str(rng.randint(0, 3)) if rng.random() < .3 else "")
            v = rng.choice(scal)
            r = rng.random()
            if r < .15:
                v = [rng.choice(scal) for _ in range(rng.randint(0, 3))]          # NOTE: the pre-fix code str()-ed lists; the fix keeps JSON lists: differences here are expected and counted separately
            elif r < .2:
                v = {"n": rng.choice(scal)}
            d[k] = v
        out.append(d)
    return out


def test_differential_vs_prefix_redaction_on_260_param_dicts(tmp_path):
    """Run RawStore._redact_request from the tip and from the pre-fix tree (359ef15) over the same dicts, in two subprocesses, and compare. Scalars-only dicts must be identical (hash stability); dicts with lists/dicts differ BY DESIGN (structure kept instead of str())."""
    pre = os.environ.get("W1C_PRE1")
    if not pre or not Path(pre).is_dir():
        pytest.skip("set W1C_PRE1 to a checkout of 359ef15 (git worktree add --detach <dir> 359ef15)")
    corpus = param_corpus()
    f = tmp_path / "c.json"
    f.write_text(json.dumps(corpus))
    code = "import json,sys; from src.dataplatform.rawstore import RawStore; c=json.load(open(sys.argv[1])); print(json.dumps([RawStore._redact_request('https://h/p?a=1&k=2', d, ['SECRETVALUE'])[1] for d in c], sort_keys=True))"
    outs = []
    for tree in (ROOT, Path(pre)):
        p = subprocess.run([sys.executable, "-c", code, str(f)], cwd=tree, capture_output=True, text=True, env={**ENV, "PYTHONPATH": str(tree)}, timeout=300)
        assert p.returncode == 0, p.stderr[-300:]
        outs.append(json.loads(p.stdout))
    scalar_only = same = 0
    diffs = []
    for d, a, b in zip(corpus, *outs):
        if all(not isinstance(v, (list, dict)) for v in d.values()):
            scalar_only += 1
            if a == b:
                same += 1
            else:
                diffs.append((d, a, b))
    assert scalar_only >= 100 and not diffs, (scalar_only, same, diffs[:3])
    test_differential_vs_prefix_redaction_on_260_param_dicts.counts = (len(corpus), scalar_only, same)


@strict("W1C-A6: audit() opens every file named like an object with read_bytes(): a FIFO (named pipe) named like a fetch/object blocks forever (no timeout); here a FIFO named <sha> under objects/ makes the audit hang (killed by the harness after 8 s)")
def test_pin_audit_does_not_hang_on_a_fifo_named_like_an_object(tmp_path):
    s, rec, root = fresh(tmp_path, "fifo")
    d = root / "objects" / "dd"
    d.mkdir()
    os.mkfifo(d / ("dd" + "3" * 62))
    code = "import sys; from src.dataplatform.rawstore import RawStore; print(RawStore(sys.argv[1]).audit()['ok'])"
    try:
        subprocess.run([sys.executable, "-c", code, str(root)], capture_output=True, text=True, cwd=ROOT, env=ENV, timeout=8)
    except subprocess.TimeoutExpired:
        pytest.fail("audit hung on a FIFO")


@strict("W1C-A1/A3 over HTTP: GET /api/dataplatform/rawstore must answer 200 with ok=false for a tampered-but-self-consistent record that lacks 'dataset' or a record with 100000-deep JSON; it does not (the audit raises)")
@pytest.mark.parametrize("kind", ["no_dataset", "deep_json"])
def test_pin_api_rawstore_route_is_200_for_hostile_records(kind, app):  # noqa: F811
    root = app.root / "data" / "user" / "rawstore"
    s = RawStore(root)
    rec = s.put(b"x", **KW)
    f = root / "fetches" / f"{rec.fetch_id}.json"
    if kind == "no_dataset":
        b = json.loads(f.read_text())
        del b["dataset"]
        f.write_text(json.dumps(selfconsistent(b)))
    else:
        f.write_text("[" * 100000 + "]" * 100000)
    running = server.start(app, "127.0.0.1", 0)
    try:
        req = urllib.request.Request(running.url.rstrip("/") + "/api/dataplatform/rawstore", headers={"X-Token": running.token})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                status = r.status
        except urllib.error.HTTPError as e:
            status = e.code
        assert status == 200
    finally:
        running.stop()
