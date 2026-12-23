"""Independent verification of P25.02.01: strict configuration validation, canonical returns, library / API(HTTP) / CLI equivalence, hostile-input fuzz over real HTTP (>= 500 payloads, never a 500)."""
from __future__ import annotations

import copy
import io
import json
import math
import random
import subprocess
import sys
import urllib.error
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.experiment import REGISTRY, validate_spec
from src.experiment import __main__ as cli
from src.experiment.config import canonical_json
from src.webapp import server
from tests.test_data_health import app  # noqa: F401
from tests.test_verify_phase2_experiment_dag import SNAP_CFG, codes, platform_chain

ROOT = Path(__file__).resolve().parents[1]


def snap_cfg(**kw):
    return {**copy.deepcopy(SNAP_CFG), **kw}


def check(comp, cfg):
    out, errs = REGISTRY.get(comp).check_config(cfg)
    return out, [(e.code, e.key) for e in errs]


# ------------------------------------------------------------------ each class of refusal names the key
@pytest.mark.parametrize("patch,code,key", [
    ({"surprise": 1}, "unknown_key", "config.surprise"),
    ({"dataset": 5}, "type", "config.dataset"), ({"dataset": True}, "type", "config.dataset"), ({"dataset": None}, "type", "config.dataset"), ({"dataset": ""}, "type", "config.dataset"),
    ({"dataset": [1]}, "type", "config.dataset"), ({"dataset": {"a": 1}}, "type", "config.dataset"), ({"dataset": " pad"}, "type", "config.dataset"), ({"dataset": "a b"}, "type", "config.dataset"),
    ({"dataset": "x\x00"}, "range", "config.dataset"), ({"dataset": "a" * 81}, "type", "config.dataset"), ({"dataset": "ds\n"}, "type", "config.dataset"), ({"dataset": "d;rm -rf /"}, "type", "config.dataset"),
    ({"assets": []}, "type", "config.assets"), ({"assets": "SPY"}, "type", "config.assets"), ({"assets": ["spy"]}, "type", "config.assets[0]"), ({"assets": ["SPY", "SPY"]}, "type", "config.assets[1]"),
    ({"assets": [1]}, "type", "config.assets[0]"), ({"assets": [None]}, "type", "config.assets[0]"), ({"assets": ["A" * 13]}, "type", "config.assets[0]"), ({"assets": ["SP Y"]}, "type", "config.assets[0]"),
    ({"assets": ["$X"]}, "type", "config.assets[0]"), ({"assets": ["../x"]}, "type", "config.assets[0]"),
    ({"start": "2020-02-30"}, "date", "config.start"), ({"start": "2020-13-01"}, "date", "config.start"), ({"start": "2020-1-1"}, "date", "config.start"), ({"start": "20200101"}, "date", "config.start"),
    ({"start": 20200101}, "date", "config.start"), ({"start": "today"}, "date", "config.start"), ({"start": "now"}, "date", "config.start"), ({"start": ""}, "date", "config.start"),
    ({"start": "2020-01-01T00:00:00"}, "date", "config.start"), ({"start": " 2020-01-01"}, "date", "config.start"), ({"start": "2020-01-01\n"}, "date", "config.start"), ({"start": None}, "type", "config.start"),
    ({"start": "1899-12-31"}, "range", "config.start"), ({"as_of": "2101-01-01"}, "range", "config.as_of"), ({"start": "0000-00-00"}, "date", "config.start"), ({"start": 1.5}, "date", "config.start"),
    ({"start": True}, "date", "config.start"),
])
def test_dataset_snapshot_config_refusals_name_the_key_and_code(patch, code, key):
    out, errs = check("data.snapshot", snap_cfg(**patch))
    assert (code, key) in errs, errs


def test_missing_required_keys_are_named_and_all_problems_come_back_together():
    out, errs = check("data.snapshot", {"dataset": 5, "assets": []})
    keys = {k for _, k in errs}
    assert {"config.dataset", "config.assets", "config.start", "config.end", "config.as_of"} <= keys
    assert ("missing_key", "config.start") in errs
    out, errs = check("data.snapshot", "not an object")
    assert errs == [("type", "config")]
    assert check("data.snapshot", [1])[1] == [("type", "config")] and check("data.snapshot", None)[1] == [("type", "config")]


def test_date_order_relation_is_enforced_and_names_the_config():
    out, errs = check("data.snapshot", snap_cfg(start="2021-06-01", end="2021-01-01"))
    assert errs and errs[0][1] == "config" and "as_of" in REGISTRY.get("data.snapshot").check_config(snap_cfg(start="2021-06-01"))[1][0].args[0]
    out, errs = check("data.snapshot", snap_cfg(end="2021-02-01", as_of="2021-01-01"))
    assert errs
    assert not check("data.snapshot", snap_cfg())[1]


@pytest.mark.parametrize("value,code", [(True, "type"), (False, "type"), ("5", "type"), (5.5, "type"), (None, "type"), ([5], "type"), ({"a": 5}, "type"), (0, "range"), (-1, "range"), (5001, "range"), (10 ** 30, "range"), (-10 ** 30, "range"),
                                        (float("nan"), "non_finite"), (float("inf"), "non_finite"), (-float("inf"), "non_finite"), (1e308, "range"), (2 ** 63, "range")])
def test_integer_field_rejects_booleans_strings_floats_non_finite_and_out_of_range(value, code):
    out, errs = check("features.build", {"feature_set": "price", "lookback": value})
    assert (code, "config.lookback") in errs, (value, errs)


def test_integer_valued_float_is_canonicalised_to_the_integer_and_hashes_identically():
    a, e1 = check("features.build", {"feature_set": "price", "lookback": 252.0})
    b, e2 = check("features.build", {"feature_set": "price", "lookback": 252})
    assert not e1 and not e2 and a == b and json.dumps(a) == json.dumps(b) and isinstance(a["lookback"], int)


@pytest.mark.parametrize("value,code", [(True, "type"), ("5", "type"), (None, "type"), (-1, "range"), (1001, "range"), (float("nan"), "non_finite"), (float("inf"), "non_finite"), (10 ** 400, "range"), ([1], "type")])
def test_float_field_refusals(value, code):
    out, errs = check("portfolio.construct", {"objective": "risk_parity", "cost_bps": value})
    assert (code, "config.cost_bps") in errs, (value, errs)


def test_float_zero_spellings_are_one_value_and_boundaries_are_inclusive():
    outs = [check("portfolio.construct", {"objective": "risk_parity", "cost_bps": v})[0] for v in (0, 0.0, -0.0)]
    assert len({json.dumps(o, sort_keys=True) for o in outs}) == 1
    assert not check("portfolio.construct", {"objective": "risk_parity", "cost_bps": 1000.0})[1]
    assert check("portfolio.construct", {"objective": "risk_parity", "cost_bps": 1000.0000001})[1]
    conf = [check("risk.historical", {"confidence": v}) for v in (0.5, 1.0, 0.99, 0.5000001, 0.9999999)]
    assert [bool(e) for _, e in conf] == [True, True, False, False, False]                          # confidence is open at both ends


@pytest.mark.parametrize("bad", ["Risk_Parity", "risk parity", "", None, 5, True, ["risk_parity"], "nosuch"])
def test_choice_fields_refuse_everything_but_the_exact_menu_entry(bad):
    assert check("portfolio.construct", {"objective": bad, "cost_bps": 1})[1]
    assert check("execution.simulate", {"fill_convention": bad})[1]


def test_ml_params_unknown_setting_and_wrong_types_are_refused_by_name_and_defaults_recorded():
    comp = REGISTRY.get("forecast.ml_neural")
    model = comp.fields[0].choices[0]
    out, errs = check("forecast.ml_neural", {"model": model, "params": {"nonexistent_setting": 1}})
    assert any(c == "unknown_key" and "nonexistent_setting" in k + str(e) for (c, k), e in zip(errs, [""] * len(errs))) or ("unknown_key", "config.params") in errs
    out, errs = check("forecast.ml_neural", {"model": model, "params": {}})
    assert not errs and out["params"] and out["horizon"] == 21 and out["research_mode"] == "formal"
    out2, errs = check("forecast.ml_neural", {"model": model, "params": {}, "horizon": 21, "research_mode": "formal"})
    assert out == out2
    for bad in (None, [], "x", 5, {"a": None}, {"epochs": True}, {"epochs": float("nan")}, {"epochs": "5"}):
        o, errs = check("forecast.ml_neural", {"model": model, "params": bad})
        assert errs, bad
    assert check("forecast.ml_neural", {"model": "not_a_model", "params": {}})[1]
    assert check("forecast.ml_neural", {"params": {}})[1]                                          # the model is required
    assert check("forecast.ml_neural", {"model": model, "horizon": 0})[1] and check("forecast.ml_neural", {"model": model, "horizon": 253})[1]


def test_canonical_config_is_returned_with_every_field_present_and_is_stable():
    out, errs = check("data.snapshot", snap_cfg())
    assert not errs and set(out) == {"dataset", "assets", "start", "end", "as_of"} and out["assets"] == ["SPY", "QQQ"]
    assert check("data.snapshot", snap_cfg())[0] == out
    v = validate_spec(platform_chain())
    assert v.spec["nodes"][0]["config"] or True
    for n in v.spec["nodes"]:
        c = REGISTRY.get(n["component"])
        assert set(n["config"]) == {f.name for f in c.fields}, n["id"]                              # all defaults filled and recorded


def test_huge_and_hostile_integers_in_spec_text_are_refused_never_raised():
    s = json.dumps(platform_chain())
    for digits in (30, 400, 4000, 4300):                                                             # 4301+ digits raise in json.loads: pinned in test_verify_phase2_pins
        t = s.replace('"lookback": 252', f'"lookback": {"9" * digits}')
        v = validate_spec(t)
        assert not v.ok
    for tok in ("1e999", "-1e999", "NaN", "Infinity", "-Infinity", "1E400"):
        t = s.replace('"lookback": 252', f'"lookback": {tok}')
        v = validate_spec(t)
        assert not v.ok and "lookback" in json.dumps([i.as_dict() for i in v.issues]) or any(i.code in ("non_finite", "type", "range") for i in v.issues)


@settings(max_examples=250, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.recursive(st.none() | st.booleans() | st.integers(min_value=-10 ** 25, max_value=10 ** 25) | st.floats(allow_nan=True, allow_infinity=True) | st.text(max_size=30),
                    lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=8), c, max_size=4), max_leaves=12))
def test_property_arbitrary_json_values_never_raise_and_an_accepted_spec_is_a_fixed_point(value):
    for spec in (value, {"spec_version": 1, "nodes": value}, {"spec_version": 1, "nodes": [value], "edges": value}, {"spec_version": 1, "nodes": [{"id": "x", "component": "data.snapshot", "kind": "data", "gate": value, "config": value}]}):
        try:
            v = validate_spec(spec)
        except ValueError as e:                                                                    # the known defect (non-finite floats cannot raise here; see the pin file for huge integers in TEXT)
            raise AssertionError(f"validate_spec raised for {spec!r}") from e
        assert v.ok is False or validate_spec(v.spec).spec_hash == v.spec_hash


def test_every_issue_in_a_fuzz_of_valid_spec_mutations_names_a_node_or_a_key():
    rng = random.Random(11)
    base = platform_chain()
    for _ in range(300):
        s = copy.deepcopy(base)
        node = rng.choice(s["nodes"])
        k = rng.choice(["id", "kind", "component", "config", "gate", "inputs", "outputs", "zzz"])
        node[k] = rng.choice([None, 1, -1, 2 ** 70, 1.5, "", "x" * 100, [], {}, [None], {"a": 1}, True, "data.snapshot", "A", "snap.snapshot"])
        v = validate_spec(s)
        for i in v.issues:
            assert i.message and (i.node or i.key), i


# ------------------------------------------------------------------ one validator, three entry points
def cli_verdict(tmp_path, spec_text):
    p = tmp_path / "spec.json"
    p.write_text(spec_text, encoding="utf-8")
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli.main(["validate", str(p)])
    return rc, json.loads(buf.getvalue())


@pytest.fixture()
def live(app):  # noqa: F811
    running = server.start(app, "127.0.0.1", 0)
    yield running
    running.stop()


def call(running, method, path, body=None, raw=None):
    data = raw if raw is not None else (None if body is None else json.dumps(body, allow_nan=True).encode())
    req = urllib.request.Request(running.url.rstrip("/") + path, data=data, method=method, headers={"X-Token": running.token, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        t = e.read()
        try:
            return e.code, json.loads(t)
        except ValueError:
            return e.code, {"raw": t[:200].decode("utf-8", "replace")}


def variants():
    good = platform_chain()
    bad_cfg = platform_chain()
    bad_cfg["nodes"][0]["config"]["start"] = "2020-02-30"
    cyc = platform_chain()
    cyc["nodes"][1]["config"]["lookback"] = 0
    gate = platform_chain()
    gate["nodes"][2]["gate"] = {"library_reason": "pretend this is a library node"}
    unk = platform_chain()
    unk["nodes"][1]["component"] = "ghost.component"
    exp = platform_chain("exploratory")
    edge = platform_chain()
    edge["edges"].append({"from": "snap.snapshot", "to": "fc.features"})
    return [good, bad_cfg, cyc, gate, unk, exp, edge, {}, {"spec_version": 1}, {"spec_version": 1, "nodes": [{}]}]


def test_library_http_and_cli_return_the_same_verdict_for_every_variant_and_for_text_and_object(live, tmp_path):
    for spec in variants():
        lib = validate_spec(spec).as_dict()
        st_, api = call(live, "POST", "/api/experiment/validate", {"spec": spec})
        assert st_ == 200
        assert api["verdict"] == json.loads(canonical_json(lib)) or api["verdict"] == lib
        rc, out = cli_verdict(tmp_path, json.dumps(spec))
        assert out == json.loads(canonical_json(lib)) and rc == (0 if lib["ok"] else 1)
        st_, api_text = call(live, "POST", "/api/experiment/validate", {"spec": json.dumps(spec)})                    # text form of the same spec
        assert api_text["verdict"] == api["verdict"]
    st_, api = call(live, "POST", "/api/experiment/validate", {"spec": platform_chain()})
    assert api["verdict"]["ok"] and api["verdict"]["spec_hash"].startswith("dag-v1:") and api["warnings"] == []


def test_cli_exit_codes_unreadable_files_and_the_module_entry_point(tmp_path):
    assert cli.main(["components"]) == 0
    assert cli.main(["validate", str(tmp_path / "missing.json")]) == 2
    (tmp_path / "bin.json").write_bytes(b"\xff\xfe\x00")
    assert cli.main(["validate", str(tmp_path / "bin.json")]) == 2
    rc, out = cli_verdict(tmp_path, "{broken")
    assert rc == 1 and out["ok"] is False
    good = tmp_path / "g.json"
    good.write_text(json.dumps(platform_chain()))
    r = subprocess.run([sys.executable, "-m", "src.experiment", "validate", str(good)], cwd=ROOT, capture_output=True, text=True, env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1"})
    assert r.returncode == 0 and json.loads(r.stdout)["spec_hash"].startswith("dag-v1:")


def test_components_route_lists_the_node_type_table_with_gates_read_only(live):
    st_, r = call(live, "GET", "/api/experiment/components")
    assert st_ == 200 and len(r["components"]) == len(REGISTRY)
    for c in r["components"]:
        assert ("policy_id" in c["gate"]) != ("library_reason" in c["gate"]) and c["runnable"] is False
    assert call(live, "GET", "/api/experiment/components?x=1")[0] == 400
    assert call(live, "POST", "/api/experiment/components", {})[0] in (404, 405)
    assert call(live, "GET", "/api/experiment/validate")[0] in (404, 405)
    for m in ("PUT", "DELETE"):
        assert call(live, m, "/api/experiment/validate", {})[0] in (400, 404, 405, 501)


@pytest.mark.parametrize("body", [{}, {"spec": None}, {"spec": 5}, {"spec": []}, {"spec": True}, {"spec": {"a": 1}, "extra": 1}, {"spec": "x" * 1_000_001}, {"spec": "{"}, {"spec": "[" * 20000}, {"spec": {"spec_version": 1, "nodes": 5}}])
def test_validate_route_strict_body_schema(live, body):
    st_, r = call(live, "POST", "/api/experiment/validate", body)
    assert st_ in (200, 400, 413), (st_, r)
    if st_ == 200:
        assert r["verdict"]["ok"] is False
    else:
        assert "error" in r


def _mut(rng, obj):
    hostile = [None, True, False, 0, -1, 2 ** 64, -2 ** 64, 1.5, 1e308, "", " ", "x" * 5000, "\u0000", "\n", "../..", "NaN", [], {}, [None], {"a": {"b": []}}, "2024-02-30", "now", "\u202e", "٣", "snap.snapshot\n", "a\n"]
    if isinstance(obj, dict) and obj and rng.random() < 0.85:
        k = rng.choice(sorted(obj))
        out = dict(obj)
        out[k] = _mut(rng, obj[k]) if rng.random() < 0.6 else rng.choice(hostile)
        if rng.random() < 0.15:
            out[rng.choice(["__proto__", "x", "\u0000", "gate "])] = rng.choice(hostile)
        return out
    if isinstance(obj, list) and obj and rng.random() < 0.85:
        out = list(obj)
        i = rng.randrange(len(out))
        out[i] = _mut(rng, out[i]) if rng.random() < 0.6 else rng.choice(hostile)
        if rng.random() < 0.15:
            out.append(copy.deepcopy(rng.choice(out)))
        return out
    return rng.choice(hostile)


def test_fuzz_800_hostile_specs_over_http_never_produce_a_500_and_the_server_survives(live):
    rng = random.Random(20261223)
    base = platform_chain()
    bad, statuses, ok_count = [], {}, 0
    for i in range(800):
        spec = _mut(rng, copy.deepcopy(base))
        for _ in range(rng.randrange(0, 3)):
            spec = _mut(rng, spec)
        mode = rng.random()
        if mode < 0.6:
            payload = {"spec": spec}
        elif mode < 0.9:
            payload = {"spec": json.dumps(spec, allow_nan=True)}
        else:
            payload = {"spec": rng.choice(["{", "[1,", "\u0000", "9" * 4000, '{"spec_version": ' + "9" * 4000 + "}", "NaN", "\ufeff{}", "{\"a\":1,\"a\":2}", "x" * 100])}
        st_, r = call(live, "POST", "/api/experiment/validate", payload)
        statuses[st_] = statuses.get(st_, 0) + 1
        if st_ >= 500:
            bad.append((i, st_, str(r)[:140]))
        if st_ == 200 and r["verdict"]["ok"]:
            ok_count += 1
    assert not bad, bad[:5]
    assert set(statuses) <= {200, 400, 413}, statuses
    assert statuses.get(200, 0) > 400 and ok_count >= 1
    assert call(live, "GET", "/api/experiment/components")[0] == 200


def test_fuzz_malformed_http_bodies_never_produce_a_500(live):
    rng = random.Random(5)
    for raw in (b"", b"null", b"[]", b"\"s\"", b"{\"spec\":", b"\xff\xfe", b"{" * 5000, b"[" * 200000, b'{"spec": {"spec_version": ' + b"1" * 4000 + b"}}", b"{\"spec\": NaN}", b"{\"spec\": Infinity}") + tuple(bytes(rng.randrange(256) for _ in range(rng.randrange(1, 80))) for _ in range(60)):
        st_, _ = call(live, "POST", "/api/experiment/validate", raw=raw)
        assert st_ in (200, 400, 413), (raw[:30], st_)
