"""Strict configuration validation (P25.02.01): unknown key, wrong type, out-of-range number, malformed date and non-finite value are each refused naming the key; the accepted config is canonical;
the one validator gives the same verdict to the library, the API and the CLI; the existing validators it consolidates keep their behaviour."""
from __future__ import annotations

import copy
import io
import json

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from src.experiment import REGISTRY, validate_spec
from src.experiment import __main__ as cli
from src.experiment.config import (BOOL, CHOICE, DATE, FLOAT, INT, REQUIRED, TEXT, TICKERS, ConfigError, Field, canonical_hash, canonical_json, loads_strict, plain,
                                   validate_fields)
from src.ml import param_schema as ps
from src.webapp.api import ApiError
from src.webapp.experiment_api import ExperimentApi
from tests.test_experiment_dag import SNAP, chain, codes

FIELDS = (Field("n", INT, 5, 1, 10), Field("x", FLOAT, 0.5, 0, 1, low_open=True), Field("flag", BOOL, False), Field("mode", CHOICE, "a", choices=("a", "b")), Field("label", TEXT, "ok"),
          Field("day", DATE, "2020-01-02"), Field("syms", TICKERS, ["SPY"]), Field("must", INT))


def run(raw):
    return validate_fields(FIELDS, raw, "cfg")


def keys(errs):
    return sorted(e.key for e in errs)


def test_defaults_are_filled_and_the_required_key_is_enforced():
    out, errs = run({})
    assert keys(errs) == ["cfg.must"] and errs[0].code == "missing_key"
    out, errs = run({"must": 3})
    assert not errs and out == {"n": 5, "x": 0.5, "flag": False, "mode": "a", "label": "ok", "day": "2020-01-02", "syms": ["SPY"], "must": 3}


@pytest.mark.parametrize("raw,key,code", [
    ({"must": 1, "bogus": 1}, "cfg.bogus", "unknown_key"),
    ({"must": "1"}, "cfg.must", "type"), ({"must": True}, "cfg.must", "type"), ({"must": 1.5}, "cfg.must", "type"), ({"must": None}, "cfg.must", "type"), ({"must": [1]}, "cfg.must", "type"),
    ({"must": 1, "n": 11}, "cfg.n", "range"), ({"must": 1, "n": 0}, "cfg.n", "range"), ({"must": 1, "x": 0}, "cfg.x", "range"), ({"must": 1, "x": 1.01}, "cfg.x", "range"),
    ({"must": 1, "x": float("nan")}, "cfg.x", "non_finite"), ({"must": 1, "x": float("inf")}, "cfg.x", "non_finite"), ({"must": 1, "x": -float("inf")}, "cfg.x", "non_finite"),
    ({"must": 1, "flag": 1}, "cfg.flag", "type"), ({"must": 1, "flag": "true"}, "cfg.flag", "type"), ({"must": 1, "flag": None}, "cfg.flag", "type"),
    ({"must": 1, "mode": "c"}, "cfg.mode", "choice"), ({"must": 1, "mode": 1}, "cfg.mode", "type"), ({"must": 1, "mode": ["a"]}, "cfg.mode", "type"),
    ({"must": 1, "label": " pad"}, "cfg.label", "type"), ({"must": 1, "label": ""}, "cfg.label", "type"), ({"must": 1, "label": "a b"}, "cfg.label", "type"), ({"must": 1, "label": "x\u0000"}, "cfg.label", "range"),
    ({"must": 1, "day": "2020-02-30"}, "cfg.day", "date"), ({"must": 1, "day": 20200101}, "cfg.day", "date"), ({"must": 1, "day": "today"}, "cfg.day", "date"), ({"must": 1, "day": "01/02/2020"}, "cfg.day", "date"),
    ({"must": 1, "syms": []}, "cfg.syms", "type"), ({"must": 1, "syms": "SPY"}, "cfg.syms", "type"), ({"must": 1, "syms": ["spy"]}, "cfg.syms[0]", "type"), ({"must": 1, "syms": ["A", "A"]}, "cfg.syms[1]", "type"),
    ({"must": 1, "syms": [1]}, "cfg.syms[0]", "type"),
])
def test_each_bad_value_is_refused_naming_the_key(raw, key, code):
    _, errs = run(raw)
    assert [(e.key, e.code) for e in errs if e.key == key] == [(key, code)], [(e.key, e.code, str(e)) for e in errs]
    assert key in str(errs[0]) or key.split(".")[-1].split("[")[0] in str(errs[0])


def test_all_problems_are_returned_not_only_the_first():
    _, errs = run({"n": 99, "x": 5, "day": "no", "bogus": 1})
    assert len(errs) >= 5


def test_accepted_config_is_canonical():
    a, e1 = run({"must": 3.0, "n": 2.0, "x": 1.0})
    b, e2 = run({"x": 1, "n": 2, "must": 3})
    assert not e1 and not e2 and a == b and canonical_json(a) == canonical_json(b) and type(a["must"]) is int


@settings(max_examples=150, deadline=None, print_blob=True, suppress_health_check=[HealthCheck.too_slow])
@given(st.recursive(st.none() | st.booleans() | st.integers() | st.floats(allow_nan=True, allow_infinity=True) | st.text(max_size=12),
                    lambda c: st.lists(c, max_size=4) | st.dictionaries(st.text(max_size=8), c, max_size=4), max_leaves=12))
def test_fuzz_node_config_never_raises_and_never_accepts_garbage(junk):
    s = chain()
    s["nodes"][1]["config"] = junk
    v = validate_spec(s)                                                            # never raises
    if v.ok:                                                                        # accepted only if it really is a valid features.build config
        assert isinstance(junk, dict) and set(junk) <= {"feature_set", "lookback"} and isinstance(junk.get("feature_set"), str)
    again = validate_spec(copy.deepcopy(s))
    assert again.ok == v.ok and again.spec_hash == v.spec_hash


@settings(max_examples=100, deadline=None, print_blob=True)
@given(st.dictionaries(st.sampled_from(["spec_version", "name", "root_seed", "nodes", "edges", "x"]), st.one_of(st.none(), st.integers(), st.text(max_size=5), st.lists(st.integers(), max_size=3)), max_size=6))
def test_fuzz_top_level_never_raises(raw):
    v = validate_spec(raw)
    assert not v.ok or raw.get("spec_version") == 1


def test_canonical_spec_revalidates_to_itself_for_every_model_default():
    for model in next(f for f in REGISTRY.get("forecast.ml_neural").fields if f.name == "model").choices:
        s = chain(model=model, params={})
        v = validate_spec(s)
        assert v.ok, (model, [i.as_dict() for i in v.issues])
        again = validate_spec(json.dumps(v.spec))
        assert again.ok and again.spec_hash == v.spec_hash, model


# ------------------------------------------------------------------------------------------------------------------ consolidation: the existing validators are reused and keep their behaviour
def test_model_params_use_the_shared_ml_schema_and_agree_with_it():
    cfg, errs = REGISTRY.get("forecast.ml_neural").check_config({"model": "gru", "params": {"epochs": 7.0, "dropout": 0.2}})
    assert not errs and cfg["params"] == ps.effective_params("gru", {"epochs": 7.0, "dropout": 0.2})
    _, errs = REGISTRY.get("forecast.ml_neural").check_config({"model": "gru", "params": {"epochs": 0}})
    assert errs and "epochs" in str(errs[0])
    _, errs = REGISTRY.get("forecast.ml_neural").check_config({"model": "gru", "params": {"nonsense": 1}})
    assert errs and errs[0].code == "unknown_key" and "nonsense" in str(errs[0])
    with pytest.raises(ps.ParamError):                                               # the existing validator is unchanged
        ps.validate_params("gru", {"nonsense": 1})
    assert ps.validate_params("gru", {"epochs": None, "hidden": ""}) == {}            # form leniency kept for its callers
    _, errs = REGISTRY.get("forecast.ml_neural").check_config({"model": "gru", "params": {"epochs": None}})
    assert errs and "epochs" in str(errs[0])                                          # a spec states values: null refused


def test_existing_validators_keep_working():
    from src.framework.pipeline import PipelineSpec
    from src.research.context import ContextError, validate_context
    with pytest.raises(ValueError):
        PipelineSpec.from_dict({"bogus": 1})
    with pytest.raises(ContextError):
        validate_context({"bogus": 1})
    assert validate_context({"assets": ["spy"]})["assets"] == ["SPY"]


def test_tickers_and_dates_reuse_the_shared_primitives():
    from src.research.context import MAX_ASSETS, TICKER
    s = chain()
    s["nodes"][0]["config"] = {**SNAP, "assets": [f"A{i}" for i in range(MAX_ASSETS + 1)]}
    assert not validate_spec(s).ok
    assert TICKER.match("BRK.B") and validate_spec({**chain(), "nodes": [{**chain()["nodes"][0], "config": {**SNAP, "assets": ["BRK.B"]}}, *chain()["nodes"][1:]]}).ok


def test_canonical_json_and_strict_loader():
    assert canonical_json({"b": 1, "a": [1, 2.5]}) == '{"a":[1,2.5],"b":1}'
    assert canonical_hash({"a": 1}, "d1") != canonical_hash({"a": 1}, "d2") and canonical_hash({"a": 1}, "d1") == canonical_hash({"a": 1}, "d1")
    for bad in ({"a": float("nan")}, {1: 2}, {"a": object()}, {"a": {"b": {"c": {"d": {"e": {"f": {"g": {"h": {"i": 1}}}}}}}}}):
        with pytest.raises(ConfigError):
            canonical_json(bad)
    assert plain({"a": (1, 2)}) == {"a": [1, 2]}
    with pytest.raises(ConfigError):
        loads_strict('{"a":1,"a":2}')
    with pytest.raises(ConfigError):
        loads_strict("NaN")


# ------------------------------------------------------------------------------------------------------------------ one verdict for the library, the API and the CLI
CASES = [lambda: chain(), lambda: {**chain(), "surprise": 1}, lambda: {**chain(), "root_seed": -1},
         lambda: {**chain(), "edges": chain()["edges"] + [{"from": "fc.forecast", "to": "pf.risk"}]}, lambda: {"spec_version": 1, "nodes": []},
         lambda: chain(mode="exploratory"), lambda: json.dumps(chain()), lambda: '{"spec_version": 1, "spec_version": 1}', lambda: "not json", lambda: [1],
         lambda: {**chain(), "nodes": [{**chain()["nodes"][0], "config": {**SNAP, "start": "2020-13-01"}}, *chain()["nodes"][1:]]}]


def via_cli(spec, tmp_path, capsys):
    f = tmp_path / "spec.json"
    f.write_text(spec if isinstance(spec, str) else json.dumps(spec))
    code = cli.main(["validate", str(f)])
    out = capsys.readouterr().out
    return code, json.loads(out)


def test_api_cli_and_library_return_the_same_verdict(tmp_path, capsys):
    api = ExperimentApi()
    for make in CASES:
        spec = make()
        lib = validate_spec(spec).as_dict()
        res = api.validate({"spec": spec}) if isinstance(spec, (dict, str)) else None
        if res is None:
            with pytest.raises(ApiError):
                api.validate({"spec": spec})
            continue
        code, cli_v = via_cli(spec, tmp_path, capsys)
        assert res["verdict"] == lib == cli_v, make
        assert code == (0 if lib["ok"] else 1)
        assert res["kind"] == "experiment_validation" and res["source"] == "user_file"
        json.dumps(res, allow_nan=False)


def test_cli_exit_codes_and_components_listing(tmp_path, capsys, monkeypatch):
    assert cli.main(["validate", str(tmp_path / "missing.json")]) == 2
    capsys.readouterr()
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(chain())))
    assert cli.main(["validate", "-"]) == 0
    capsys.readouterr()
    assert cli.main(["components"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {c["id"] for c in listed} == set(REGISTRY.ids())
    assert all(("policy_id" in c["gate"]) != ("library_reason" in c["gate"]) for c in listed)


def test_api_refuses_malformed_requests_and_lists_components():
    api = ExperimentApi()
    for body in ({}, {"spec": 5}, {"spec": None}, {"spec": [1]}, {"spec": {}, "extra": 1}, [], {"spec": "x" * 1_100_000}):
        with pytest.raises(ApiError):
            api.validate(body)
    ok = api.validate({"spec": {}})                                                  # an empty object is a well-formed request that gets a negative verdict
    assert ok["verdict"]["ok"] is False and ok["warnings"]
    comps = api.components({})
    assert comps["source"] == "platform" and len(comps["components"]) == len(REGISTRY) and "DataSnapshot" in comps["port_types"]
    with pytest.raises(ApiError):
        api.components({"x": "1"})
    assert api.get_routes().keys() == {"/api/experiment/components"} and api.post_routes().keys() == {"/api/experiment/validate"}


def test_the_route_is_registered_on_the_app_and_read_only():
    from src.webapp.api import App
    import inspect
    src = inspect.getsource(App)
    assert "ExperimentApi" in src and "slot:experiment" in src
    text = inspect.getsource(ExperimentApi)
    for banned in ("submit_task", "open(", "write_text", "record(", "requests", "urlopen"):
        assert banned not in text


def test_the_experiment_package_does_not_import_broker_or_network_clients():
    import pathlib
    for f in pathlib.Path("src/experiment").glob("*.py"):
        text = f.read_text()
        for banned in ("import requests", "urllib.request", "import socket", "alpaca", "ib_insync", "ccxt", "subprocess"):
            assert banned not in text, (f.name, banned)
