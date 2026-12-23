"""Wave 1d (P25.02.01): 500 hostile experiment specs (mutations of a valid platform chain: structure, numbers, text, duplicates, size) go through the library, the CLI (in-process for all, real subprocess for a sample) and the
HTTP API (text form): ONE verdict. A 300 KB spec text: library and CLI judge it, the API answers 413 (documented, not aligned). Synthetic specs only."""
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
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_experiment_dag import platform_chain

ROOT = Path(__file__).resolve().parents[1]
ENV = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "OMP_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}


def dumps(obj) -> str:
    try:
        return json.dumps(obj)
    except ValueError:                                                                        # an integer of 4300+ digits cannot be written by json.dumps: write it by hand
        return '{"spec_version": 1, "root_seed": ' + "9" * 5000 + ', "nodes": []}'


def mutate(rng: random.Random, base: dict) -> str:
    spec = json.loads(json.dumps(base))
    text = None
    weird = [None, True, 0, -1, 2 ** 63, 10 ** 30, 1.5, float("1e308"), "", "x", "a" * 300, "\u2028", "\ufeff", "ß", "\x00", [], {}, [[]], {"k": {"k": []}}, "../../etc/passwd", "A" * 5000]
    for _ in range(rng.randint(1, 4)):
        kind = rng.choice(["top_set", "top_del", "node_set", "node_del", "node_cfg", "edge", "dupkey", "rawtext", "bigint", "deep", "nodes_many"])
        nodes = spec.get("nodes") if isinstance(spec.get("nodes"), list) else []
        if kind == "top_set":
            spec[rng.choice(["spec_version", "name", "notes", "root_seed", "nodes", "edges", "extra", ""])] = rng.choice(weird)
        elif kind == "top_del" and spec:
            spec.pop(rng.choice(list(spec)), None)
        elif kind in ("node_set", "node_del", "node_cfg") and nodes and isinstance(nodes[0], dict):
            n = rng.choice([x for x in nodes if isinstance(x, dict)] or [nodes[0]])
            if kind == "node_set":
                n[rng.choice(["id", "kind", "tier", "config", "label", "x"])] = rng.choice(weird)
            elif kind == "node_del" and n:
                n.pop(rng.choice(list(n)), None)
            else:
                cfg = n.setdefault("config", {})
                if isinstance(cfg, dict):
                    cfg[rng.choice(["a", "seed", "k", "window", "alpha", "", "x" * 40])] = rng.choice(weird)
        elif kind == "edge":
            spec.setdefault("edges", [])
            if isinstance(spec["edges"], list):
                spec["edges"].append(rng.choice([{"from": "a.b", "to": "c.d"}, ["a", "b"], "x", {"from": 1, "to": None}, {}, {"from": "x" * 5000, "to": "y"}]))
        elif kind == "dupkey":
            text = dumps(spec)
            text = text.replace('"spec_version"', '"spec_version": 1, "spec_version"', 1) if rng.random() < .5 else text[:-1] + ', "name": "x", "name": "y"}'
        elif kind == "rawtext":
            text = dumps(spec)
            text = rng.choice(["\ufeff" + text, text + "\x00", text.replace(",", ",\x85", 1), text.replace(":", ": NaN", 1), "[" * rng.randint(1, 3000) + text, text[: len(text) // 2], text + " trailing", text.replace('"', "'", 3)])
        elif kind == "bigint":
            spec["root_seed"] = 10 ** rng.choice([19, 400, 4300])
            try:
                text = dumps(spec)
            except ValueError:
                text = '{"spec_version": 1, "root_seed": ' + "9" * 5000 + ', "nodes": []}'
        elif kind == "deep":
            d = rng.choice([50, 200, 1200])
            spec["x"] = json.loads('{"a": ' * 50 + "1" + "}" * 50) if d == 50 else None
            text = dumps(spec)[:-1] + ', "deep": ' + '{"a": ' * d + "1" + "}" * d + "}"
        elif kind == "nodes_many":
            spec["nodes"] = [dict(nodes[0]) if nodes and isinstance(nodes[0], dict) else {} for _ in range(rng.choice([2, 70, 300]))]
    try:
        return text if text is not None else dumps(spec)
    except (ValueError, TypeError):
        return "{}"


def corpus(n=500):
    rng = random.Random(20261223)
    base = platform_chain()
    out = [mutate(rng, base) for _ in range(n - 4)]
    out += [json.dumps(base), "{}", "", "[" * 100000]
    return out


def lib_verdict(text: str) -> dict:
    return json.loads(json.dumps(validate_spec(text).as_dict(), sort_keys=True, allow_nan=False))


def cli_verdict(path: Path):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(["validate", str(path)])
    return rc, buf.getvalue()


def klass(v: dict):
    return (v["ok"], sorted({i["code"] for i in v["issues"]}))


@pytest.fixture(scope="module")
def specs():
    return corpus(500)


def test_library_and_in_process_cli_return_the_same_verdict_for_500_hostile_specs(specs, tmp_path):
    f = tmp_path / "s.json"
    diffs, classes = [], set()
    for i, t in enumerate(specs):
        v = lib_verdict(t)
        try:
            f.write_text(t, encoding="utf-8")
        except UnicodeEncodeError:
            continue
        rc, out = cli_verdict(f)
        assert rc in (0, 1), (i, rc)
        assert rc == (0 if v["ok"] else 1), i
        got = json.loads(out)
        if got != v:
            diffs.append(i)
        classes.add(klass(v)[0])
    assert not diffs, diffs[:10]
    assert classes == {True, False} or classes == {False}                                      # nearly all are refusals; the unmutated base is ok


def test_real_cli_subprocess_agrees_for_a_sample_without_a_traceback(specs, tmp_path):
    sample = specs[::25]
    for i, t in enumerate(sample):
        f = tmp_path / f"s{i}.json"
        try:
            f.write_text(t, encoding="utf-8")
        except UnicodeEncodeError:
            continue
        p = subprocess.run([sys.executable, "-m", "src.experiment", "validate", str(f)], capture_output=True, text=True, env=ENV, cwd=ROOT, timeout=120)
        assert "Traceback" not in p.stderr, (i, p.stderr[-300:])
        assert json.loads(p.stdout) == lib_verdict(t), i


def test_http_api_text_form_agrees_with_the_library_for_500_specs(specs, app):  # noqa: F811
    r = server.start(app, "127.0.0.1", 0)
    wrong, statuses = [], {}
    try:
        for i, t in enumerate(specs):
            raw = json.dumps({"spec": t}).encode()
            if len(raw) > server.MAX_BODY:
                continue
            req = urllib.request.Request(r.url.rstrip("/") + "/api/experiment/validate", data=raw, method="POST", headers={"X-Token": r.token, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    status, text = resp.status, resp.read().decode()
            except urllib.error.HTTPError as e:
                status, text = e.code, e.read().decode()
            statuses[status] = statuses.get(status, 0) + 1
            assert status == 200, (i, status, text[:120])
            got = json.loads(text)["verdict"]
            v = lib_verdict(t)
            if got != v and klass(got) != klass(v):
                wrong.append((i, klass(got), klass(v)))
    finally:
        r.stop()
    assert not wrong, wrong[:5]
    assert sum(statuses.values()) >= 450


def test_300_kb_spec_text_library_and_cli_judge_it_and_the_api_refuses_with_413(app, tmp_path):  # noqa: F811
    t = '{"spec_version": 1, "name": "' + "a" * 300_000 + '", "nodes": []}'
    v = lib_verdict(t)
    assert v["ok"] is False
    f = tmp_path / "big.json"
    f.write_text(t)
    rc, out = cli_verdict(f)
    assert rc == 1 and json.loads(out) == v
    r = server.start(app, "127.0.0.1", 0)
    try:
        req = urllib.request.Request(r.url.rstrip("/") + "/api/experiment/validate", data=json.dumps({"spec": t}).encode(), method="POST", headers={"X-Token": r.token, "Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=60)
        assert e.value.code == 413
    finally:
        r.stop()


def test_object_form_and_text_form_differ_only_where_json_text_can_say_more(app):  # noqa: F811
    """The object form is already parsed by the server (duplicate keys refused server-wide), so a duplicate in an object body is a 400; the text form reaches the library, which refuses it with a verdict."""
    r = server.start(app, "127.0.0.1", 0)
    try:
        def post(raw):
            req = urllib.request.Request(r.url.rstrip("/") + "/api/experiment/validate", data=raw, method="POST", headers={"X-Token": r.token, "Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return resp.status, json.loads(resp.read())
            except urllib.error.HTTPError as e:
                return e.code, json.loads(e.read())
        s_obj, _ = post(b'{"spec": {"spec_version": 1, "spec_version": 1, "nodes": []}}')
        s_txt, body = post(json.dumps({"spec": '{"spec_version": 1, "spec_version": 1, "nodes": []}'}).encode())
        assert s_obj == 400 and s_txt == 200 and body["verdict"]["ok"] is False
        assert any("duplicate" in i["message"] for i in body["verdict"]["issues"])
    finally:
        r.stop()


@pytest.mark.xfail(strict=True, reason="W1D-S1: a VALID spec padded with whitespace to 301 KB is ok=true in the library and the CLI (exit 0) and a 413 over HTTP: the row's criterion 'API and CLI produce the same verdict for the same spec' fails for any spec between MAX_BODY (200 000 bytes) and MAX_SPEC_CHARS (1 000 000 characters). The fixer documented the gap instead of aligning the two caps")
def test_pin_a_valid_padded_spec_gets_the_same_verdict_over_http_as_in_the_library(app, tmp_path):  # noqa: F811
    t = json.dumps(platform_chain()) + " " * 300_000
    v = lib_verdict(t)
    assert v["ok"] is True
    f = tmp_path / "pad.json"
    f.write_text(t)
    rc, out = cli_verdict(f)
    assert rc == 0 and json.loads(out) == v
    r = server.start(app, "127.0.0.1", 0)
    try:
        req = urllib.request.Request(r.url.rstrip("/") + "/api/experiment/validate", data=json.dumps({"spec": t}).encode(), method="POST", headers={"X-Token": r.token, "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            assert json.loads(resp.read())["verdict"]["ok"] is True
    finally:
        r.stop()
