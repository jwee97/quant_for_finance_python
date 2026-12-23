"""Wave 1c independent re-verification: loads_strict / validate_spec on hostile spec TEXT (>= 300 specs): library, in-process CLI, real CLI subprocess (sample) and real HTTP API (text and object forms) must reach the same verdict and never raise / 500 / traceback."""
from __future__ import annotations

import io
import json
import random
import subprocess
import sys
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

import pytest

from src.experiment import __main__ as cli
from src.experiment import validate_spec
from src.experiment.config import canonical_json
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_experiment_dag import platform_chain

ROOT = Path(__file__).resolve().parents[1]


def corpus():
    base = json.dumps(platform_chain())
    out = {}
    for n in (4299, 4300, 4301, 5000, 20000):
        big = "9" * n
        out[f"seed{n}"] = '{"spec_version": 1, "root_seed": ' + big + ', "nodes": []}'
        out[f"negseed{n}"] = '{"spec_version": 1, "root_seed": -' + big + ', "nodes": []}'
        out[f"cfgint{n}"] = base.replace('"run_id": "r1"', '"run_id": ' + big, 1) if '"run_id": "r1"' in base else base[:-1] + ', "x": ' + big + "}"
        out[f"nested{n}"] = '{"spec_version": 1, "nodes": [{"id": "a", "config": {"k": [' + big + "]}}]}"
        out[f"float{n}"] = '{"spec_version": 1, "root_seed": 0, "notes": "", "nodes": [], "x": ' + big + ".5}"
        out[f"exp{n}"] = '{"spec_version": 1, "nodes": [], "x": 1e' + big + "}"
    for d in (50, 100, 150, 400, 900, 1100, 5000, 100000):
        out[f"arr{d}"] = "[" * d + "]" * d
        out[f"objdeep{d}"] = '{"spec_version": 1, "nodes": [], "x": ' + '{"a": ' * d + "1" + "}" * d + "}"
        out[f"cfgdeep{d}"] = '{"spec_version": 1, "nodes": [{"id": "a", "config": ' + '{"a": ' * d + "1" + "}" * d + "}]}"
        out[f"unclosed{d}"] = "[" * d
    for lit in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999", "1E400", "1e-999", "-0", "-0.0", "0e0", "1.7976931348623157e309"):
        for pos, tmpl in (("top", '{"spec_version": 1, "nodes": [], "x": %s}'), ("seed", '{"spec_version": 1, "root_seed": %s, "nodes": []}'), ("cfg", '{"spec_version": 1, "nodes": [{"id": "a", "config": {"k": %s}}]}'), ("list", '{"spec_version": 1, "nodes": [], "x": [%s]}')):
            out[f"lit_{lit}_{pos}"] = tmpl % lit
    for pos, t in (("top", '{"spec_version": 1, "spec_version": 1, "nodes": []}'), ("topdiff", '{"spec_version": 1, "spec_version": 2, "nodes": []}'), ("node", '{"spec_version": 1, "nodes": [{"id": "a", "id": "b"}]}'),
                   ("cfg", '{"spec_version": 1, "nodes": [{"id": "a", "config": {"k": 1, "k": 2}}]}'), ("nestdup", '{"spec_version": 1, "nodes": [], "x": {"a": {"b": 1, "b": 1}}}'),
                   ("unicodekeys", '{"spec_version": 1, "nodes": [], "a": 1, "\\u0061": 2}'), ("escdup", '{"spec_version": 1, "nodes": [], "\\u0073pec": 1, "spec": 2}')):
        out["dup_" + pos] = t
    ok = base
    out["bom_text"] = "\ufeff" + ok
    out["bom_only"] = "\ufeff"
    out["bom_mid"] = ok[:1] + "\ufeff" + ok[1:]
    for name, t in (("empty", ""), ("ws", " \n\t "), ("brace", "{"), ("obj", "{}"), ("arr", "[]"), ("null", "null"), ("num", "5"), ("str", '"x"'), ("true", "true"), ("trail", ok + " x"), ("trailcomma", ok[:-1] + ",}"),
                    ("single", "{'spec_version': 1}"), ("comment", "/*x*/" + ok), ("nul", ok + "\x00"), ("nulmid", ok.replace("{", "{\x00", 1)), ("ctl", '{"spec_version": 1, "name": "a\nb", "nodes": []}'),
                    ("surrogate", '{"spec_version": 1, "name": "\\ud800", "nodes": []}'), ("surrogate2", '{"spec_version": 1, "notes": "\\udc00\\ud800", "nodes": []}'), ("ls", '{"spec_version": 1, "name": "a\u2028b", "nodes": []}'),
                    ("rtl", '{"spec_version": 1, "name": "\u202eabc", "nodes": []}'), ("fullwidth", '{"spec_version": 1, "nodes": [{"id": "\uff41", "kind": "data"}]}'), ("nbsp", ok.replace(":", ":\u00a0", 1)),
                    ("lonekey", '{"\\ud800": 1}'), ("emptykey", '{"": 1, "spec_version": 1, "nodes": []}'), ("bigkey", '{"' + "k" * 100000 + '": 1}'), ("longstr", '{"spec_version": 1, "name": "' + "a" * 300000 + '", "nodes": []}'),
                    ("crlf", ok.replace(", ", ",\r\n")), ("cronly", ok.replace(", ", ",\r")), ("tab", ok.replace(", ", ",\t")), ("ff", ok.replace(", ", ",\x0c")), ("vt", ok.replace(", ", ",\x0b")), ("nel", ok.replace(", ", ",\x85")),
                    ("hexnum", '{"spec_version": 0x1}'), ("plus", '{"spec_version": +1}'), ("lead0", '{"spec_version": 01}'), ("dot", '{"spec_version": 1.}'), ("e", '{"spec_version": 1e}'), ("fl1", '{"spec_version": 1.0, "nodes": []}'), ("fl2", '{"spec_version": 1e0, "nodes": []}'),
                    ("seedfl", '{"spec_version": 1, "root_seed": 1.0, "nodes": []}'), ("seed63", '{"spec_version": 1, "root_seed": 9223372036854775808, "nodes": []}'), ("seed63m", '{"spec_version": 1, "root_seed": 9223372036854775807, "nodes": []}')):
        out["misc_" + name] = t
    rng = random.Random(7)
    chars = list('{}[]":,0123456789.-eE tnulfsaric\\')
    for i in range(200):
        s = list(ok)
        for _ in range(rng.randint(1, 6)):
            j = rng.randrange(len(s))
            op = rng.random()
            if op < .4:
                s[j] = rng.choice(chars)
            elif op < .7:
                del s[j]
            else:
                s.insert(j, rng.choice(chars + ["\x00", "\u2028", "\ufeff", "9" * rng.randint(1, 5000)]))
        out[f"mut{i}"] = "".join(s)
    return out


CORPUS = corpus()


def sig(v: dict) -> tuple:
    return (v["ok"], v["spec_hash"], tuple(sorted({(i["code"], i["node"], i["key"]) for i in v["issues"]}, key=repr)))


def cli_run(text, tmp_path):
    f = tmp_path / "s.json"
    f.write_bytes(text.encode("utf-8", "surrogatepass"))
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(["validate", str(f)])
    return rc, json.loads(buf.getvalue())["verdict"] if False else json.loads(buf.getvalue())


def test_corpus_size():
    assert len(CORPUS) >= 300, len(CORPUS)


@pytest.mark.parametrize("name", [n for n in sorted(CORPUS) if n != "misc_bigkey"])           # misc_bigkey: the CLI defect is pinned below (W1C-S1)
def test_library_never_raises_and_cli_inprocess_agrees(name, tmp_path):
    text = CORPUS[name]
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        pytest.skip("lone surrogate cannot be written to a file as UTF-8")
    v = validate_spec(text).as_dict()
    if len(text) > 1_000_000:
        assert not v["ok"]
    rc, cv = cli_run(text, tmp_path)
    assert (rc == 0) == v["ok"] and sig(cv) == sig(v), name


@pytest.fixture()
def live(app):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def post(running, body_bytes):
    req = urllib.request.Request(running.url.rstrip("/") + "/api/experiment/validate", data=body_bytes, method="POST", headers={"X-Token": running.token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, {"raw": raw[:100]}


def test_api_text_form_matches_library_on_every_hostile_text(live):
    mism, statuses = [], {}
    for name, text in sorted(CORPUS.items()):
        try:
            body = json.dumps({"spec": text}).encode()
        except Exception:
            continue
        if len(body) > server.MAX_BODY:
            continue
        v = validate_spec(text).as_dict()
        st, r = post(live, body)
        statuses[st] = statuses.get(st, 0) + 1
        if st != 200 or sig(r["verdict"]) != sig(v):
            mism.append((name, st, str(r)[:120]))
    assert statuses.get(500, 0) == 0, statuses
    assert not mism, mism[:10]


def test_api_object_form_matches_library_when_the_text_is_plain_json(live):
    """The same spec posted as an OBJECT (the server parses the body with json.loads). Duplicate keys are resolved by the server's parser (last wins) before validate_spec sees them: reported, not asserted equal."""
    mism, dups = [], []
    for name, text in sorted(CORPUS.items()):
        try:
            obj = json.loads(text)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        body = ('{"spec": ' + text + "}").encode("utf-8", "surrogatepass")
        if len(body) > server.MAX_BODY:
            continue
        v = validate_spec(text).as_dict()
        st, r = post(live, body)
        assert st != 500, name
        if st == 200 and sig(r["verdict"])[:2] != sig(v)[:2]:
            (dups if name.startswith("dup_") else mism).append((name, v["ok"], r["verdict"]["ok"]))
        elif st != 200 and not name.startswith("dup_"):
            mism.append((name, st, str(r)[:100]))
    assert not mism, mism[:10]
    test_api_object_form_matches_library_when_the_text_is_plain_json.dups = dups


def test_real_cli_subprocess_has_no_traceback_on_a_sample(tmp_path):
    sample = ["seed4301", "seed20000", "arr100000", "objdeep5000", "lit_NaN_top", "dup_top", "bom_text", "misc_nul", "misc_empty", "cfgint5000", "exp5000", "float4301", "misc_lonekey", "mut3", "mut17"]
    for name in sample:
        text = CORPUS[name]
        f = tmp_path / f"{name}.json"
        f.write_bytes(text.encode("utf-8", "surrogatepass"))
        p = subprocess.run([sys.executable, "-m", "src.experiment", "validate", str(f)], cwd=ROOT, capture_output=True, text=True, timeout=120, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
        assert "Traceback" not in p.stderr, (name, p.stderr[-300:])
        assert p.returncode in (0, 1), (name, p.returncode)
        assert p.returncode == 1 or json.loads(p.stdout)["ok"], name


# ------------------------------------------------------------------------------------------------ W1C-S1: CLI traceback on over-long text
import copy  # noqa: E402

LONG = {
    "topkey": lambda s: s.__setitem__("k" * 5000, 1), "nodekey": lambda s: s["nodes"][0].__setitem__("k" * 5000, 1), "cfgkey": lambda s: s["nodes"][0]["config"].__setitem__("k" * 5000, 1),
    "kind": lambda s: s["nodes"][0].__setitem__("kind", "c" * 3999), "edge": lambda s: s["edges"][0].__setitem__("from", "c" * 3999), "comp3990": lambda s: s["nodes"][0].__setitem__("component", "k" * 3990),
}


def _long_spec(tag):
    s = copy.deepcopy(platform_chain())
    LONG[tag](s)
    return s


@pytest.mark.parametrize("tag", sorted(LONG))
def test_api_survives_overlong_text_in_a_spec(tag, live):
    """Control: the library and the API answer a verdict (200) for these specs; only the CLI printer is affected (see the strict pins)."""
    s = _long_spec(tag)
    assert validate_spec(s).ok is False
    st, r = post(live, json.dumps({"spec": s}).encode())
    assert st == 200 and r["verdict"]["ok"] is False


@pytest.mark.xfail(strict=True, reason="W1C-S1: the CLI prints the verdict with canonical_json(), whose strict walker refuses any string over 4000 characters; a verdict whose issue key/message echoes an over-long key, kind, component or edge reference raises ConfigError (traceback, exit 1 by accident) instead of printing the verdict (library and API answer normally)")
@pytest.mark.parametrize("tag", sorted(LONG))
def test_pin_cli_prints_a_verdict_for_overlong_text(tag, tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps(_long_spec(tag)))
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(["validate", str(f)])
    assert rc == 1 and json.loads(buf.getvalue())["ok"] is False


@pytest.mark.xfail(strict=True, reason="W1C-S1 (real subprocess): traceback on stderr")
def test_pin_real_cli_subprocess_no_traceback_for_overlong_key(tmp_path):
    f = tmp_path / "s.json"
    f.write_text(json.dumps(_long_spec("topkey")))
    p = subprocess.run([sys.executable, "-m", "src.experiment", "validate", str(f)], cwd=ROOT, capture_output=True, text=True, timeout=120, env={"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"})
    assert "Traceback" not in p.stderr


@pytest.mark.xfail(strict=True, reason="W1C-S2: POSTing the spec as an OBJECT lets the server's json.loads resolve duplicate keys silently (last wins) before validate_spec runs; the same bytes as text through the library/CLI/API-text form are refused ('duplicate key'). Same spec, different verdict by transport (the row's criterion: API and CLI produce the same verdict)")
def test_pin_api_object_form_refuses_duplicate_keys_like_the_text_form(live):
    text = '{"name": "a", "name": "b", ' + json.dumps(platform_chain())[1:]            # a VALID spec except for one duplicated key
    lib = validate_spec(text).as_dict()
    assert lib["ok"] is False and any("duplicate" in i["message"] for i in lib["issues"])
    st, r = post(live, ('{"spec": ' + text + "}").encode())
    assert st == 400 or (st == 200 and r["verdict"]["ok"] is False)


def test_api_text_form_cannot_exceed_the_body_cap_while_the_library_and_cli_accept_a_larger_spec(live, tmp_path):
    """Reported limit (not a pin): the HTTP body cap is 200 000 bytes, the validator's own cap 1 000 000 characters. A 300 KB spec is judged by the library and the CLI and answered 413 by the API."""
    big = '{"spec_version": 1, "nodes": [], "notes": "' + "a" * 300_000 + '"}'
    assert validate_spec(big).ok is False
    st, r = post(live, json.dumps({"spec": big}).encode())
    assert st == 413


# ------------------------------------------------------------------------------------------------------------ P25.01.01 own checks on the fixes (node id / edge reference spellings, hash invariance)
HOSTILE_IDS = ["a\n", "a\r", "a\u2028", "a\x00", "\uff41", "a\u0301", "A", "1a", "_a", "a-b", "a b", " a", "a ", "a.b", "", "a" * 41, "\u0430", "a\u200b", "a\ud800", "\n", "a\n\n", "ä", "ß"]


def _chain_with_first_id(new_id):
    s = copy.deepcopy(platform_chain())
    old = s["nodes"][0]["id"]
    s["nodes"][0]["id"] = new_id
    for e in s["edges"]:
        for k in ("from", "to"):
            if e[k].split(".")[0] == old:
                e[k] = new_id + "." + e[k].split(".", 1)[1]
    return s


@pytest.mark.parametrize("bad", HOSTILE_IDS)
def test_hostile_node_ids_are_refused_in_both_node_and_edge_spellings(bad):
    assert validate_spec(_chain_with_first_id(bad)).ok is False
    if not bad:
        return                                                      # an empty suffix/prefix changes nothing
    s = copy.deepcopy(platform_chain())
    s["edges"][0]["from"] = s["edges"][0]["from"] + bad
    assert validate_spec(s).ok is False
    s = copy.deepcopy(platform_chain())
    s["edges"][0]["to"] = bad + s["edges"][0]["to"]
    assert validate_spec(s).ok is False


def test_canonical_hash_is_invariant_under_key_and_list_order_and_name_notes_but_not_under_a_config_change():
    import random
    base = platform_chain()
    h = validate_spec(base)
    assert h.ok and h.spec_hash
    rng = random.Random(1)

    def shuffled(o):
        if isinstance(o, dict):
            items = list(o.items())
            rng.shuffle(items)
            return {k: shuffled(v) for k, v in items}
        if isinstance(o, list):
            return [shuffled(x) for x in o]
        return o
    for _ in range(30):
        s = shuffled(base)
        s["nodes"] = rng.sample(s["nodes"], len(s["nodes"]))
        s["edges"] = rng.sample(s["edges"], len(s["edges"]))
        s["name"], s["notes"] = "other", "changed"
        v = validate_spec(json.dumps(s))
        assert v.ok and v.spec_hash == h.spec_hash
    changed = copy.deepcopy(base)
    changed["root_seed"] = 12345
    assert validate_spec(changed).spec_hash != h.spec_hash
    again = validate_spec(json.dumps(h.spec))                          # the canonical spec round-trips to the same hash
    assert again.ok and again.spec_hash == h.spec_hash


def _codes(v):
    return {(i.code, i.node) for i in v.issues}


def test_each_structural_refusal_names_the_offending_node():
    s = copy.deepcopy(platform_chain())
    s["nodes"].append(copy.deepcopy(s["nodes"][2]))                                    # duplicate id 'fc'
    assert ("duplicate_id", "fc") in _codes(validate_spec(s))
    s = copy.deepcopy(platform_chain())
    s["edges"].append({"from": "ex.report", "to": "snap.snapshot"}) if False else s["edges"].append({"from": "pf.decision", "to": "feat.snapshot"})
    c = _codes(validate_spec(s))
    assert any(code in ("multiple_producers", "cycle", "type_mismatch", "port_mismatch") for code, _ in c)
    s = copy.deepcopy(platform_chain())
    s["edges"].append({"from": "nosuch.out", "to": "pf.forecast"})
    assert any(code == "dangling_edge" for code, _ in _codes(validate_spec(s)))
    s = copy.deepcopy(platform_chain())
    del s["edges"][1]                                                                  # fc.features no longer fed
    assert ("dangling_input", "fc") in _codes(validate_spec(s))
    s = copy.deepcopy(platform_chain())
    s["nodes"][1]["component"] = "features.nosuch"
    assert ("unknown_component", "feat") in _codes(validate_spec(s))


def test_a_cycle_is_refused_and_named():
    s = copy.deepcopy(platform_chain())
    # feed the snapshot node from a later node's output with a compatible type: use two nodes of the same component
    s["nodes"].append(copy.deepcopy(s["nodes"][1]))
    s["nodes"][-1]["id"] = "feat2"
    s["edges"] += [{"from": "feat.features", "to": "feat2.snapshot"}, {"from": "feat2.features", "to": "feat.snapshot"}]
    v = validate_spec(s)
    assert not v.ok and any(i.code in ("cycle", "type_mismatch", "multiple_producers") for i in v.issues)


def test_spec_with_executable_content_is_refused():
    for bad in ("__import__('os').system('x')", lambda: 1, object(), b"bytes", {1, 2}):
        s = copy.deepcopy(platform_chain())
        s["nodes"][0]["config"]["dataset"] = bad
        v = validate_spec(s)
        assert v.ok is False
    s = copy.deepcopy(platform_chain())
    s["nodes"][0]["code"] = "print(1)"
    assert not validate_spec(s).ok
