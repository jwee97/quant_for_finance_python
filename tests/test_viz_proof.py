"""P31.1.03 layer 1 and P31.1.06 (server side): every registered viz builder is run through the API and compared, number by number, with an INDEPENDENT recomputation; mutation controls prove the
comparison fails when one number, one builder or one transform is perturbed. Also the strict parameter schema and the routes."""

from __future__ import annotations

import ast
import copy
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from src.webapp.viz import builders, proof, recompute, registry
from tests.viz_helpers import post, start_app

KEYS = sorted(registry.REGISTRY)


@pytest.fixture(scope="module")
def live(tmp_path_factory):
    running = start_app(tmp_path_factory)
    yield running
    running.stop()


def _get(running, path):
    req = urllib.request.Request(running.url.rstrip("/") + path, headers={"X-Token": running.token})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def _status(running, path, body):
    try:
        return 200, post(running, path, body)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


# ------------------------------------------------------------------------------------------------------------------------------------ the independence guard
def test_the_recomputation_does_not_import_the_builders_or_the_libraries_they_call():
    tree = ast.parse(Path(recompute.__file__).read_text(encoding="utf-8"))
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add(("." * n.level) + (n.module or ""))
    assert mods <= {"__future__", "math", "numpy"}, mods                                  # no builders, no src.probability, no src.validation, no scipy


def test_the_recomputation_covers_every_registered_builder():
    assert set(recompute.RECOMPUTE) == set(registry.REGISTRY)


# ------------------------------------------------------------------------------------------------------------------------------------ layer 1 through the API
@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("params", [{}, {"seed": 123}, {"seed": 0}])
def test_each_builder_matches_its_independent_recomputation_through_the_api(live, key, params):
    reply = post(live, "/api/viz/render", {"builder": key, "params": params})
    spec = reply["spec"]
    norm = registry.normalise(key, params)
    report = proof.compare(spec, registry.REGISTRY[key]["recompute"](norm))
    assert report["ok"], report["problems"][:3]
    assert report["numbers_compared"] > 100
    assert post(live, "/api/viz/prove", {"builder": key, "params": params})["ok"] is True


EXTREME = {"ou_paths": [{"theta": 10.0, "sigma": 5.0, "steps": 400, "n_paths": 30, "n_display": 3}, {"theta": 0.05, "horizon": 0.1, "steps": 5, "n_paths": 10, "n_display": 1, "x0": -10.0}],
           "normal_density": [{"sigma": 0.05, "n": 50, "bins": 100}, {"mu": 10.0, "sigma": 10.0, "n": 20000, "bins": 5}],
           "normal_cdf": [{"sigma": 10.0, "n": 50, "bins": 200}, {"mu": -10.0, "sigma": 0.05, "n": 20000, "bins": 5}],
           "sequential_eprocess": [{"n": 20, "true_mean": 0.3, "sd": 0.001, "bound": 0.05}, {"n": 2000, "true_mean": -0.3, "sd": 0.5, "bound": 1.0, "alpha": 0.001}, {"n": 2000, "true_mean": 0.0, "sd": 0.1}]}


@pytest.mark.parametrize("key,params", [(k, p) for k in KEYS for p in EXTREME[k]])
def test_the_proof_holds_at_the_edges_of_every_parameter_range(key, params):
    assert proof.prove(key, params)["ok"]


def test_a_null_statistic_is_recomputed_too():
    r = registry.render("sequential_eprocess", {"true_mean": -0.3, "n": 100})
    stat = {s["key"]: s["value"] for s in r["statistics"]}
    assert stat["first_crossing"] is None and proof.prove("sequential_eprocess", {"true_mean": -0.3, "n": 100}, r)["ok"]


# ------------------------------------------------------------------------------------------------------------------------------------ mutation controls: the proof must FAIL
def _first_series_with(spec, role):
    return next(s for s in spec["series"] if s["role"] == role)


@pytest.mark.parametrize("key", KEYS)
def test_perturbing_one_payload_number_fails_the_proof(key):
    spec = registry.render(key, {})
    for target in ("y", "lo", "x"):
        for s in spec["series"]:
            if s.get(target) is None:
                continue
            bad = copy.deepcopy(spec)
            b = next(t for t in bad["series"] if t["id"] == s["id"])
            b[target][len(b[target]) // 2] *= 1 + 1e-6                                    # one number, one part in a million
            if b[target][len(b[target]) // 2] == s[target][len(s[target]) // 2]:
                b[target][len(b[target]) // 2] += 1e-6
            rep = proof.prove(key, {}, bad)
            assert not rep["ok"] and len(rep["problems"]) == 1, (key, s["id"], target, rep["problems"])
            break
    bad = copy.deepcopy(spec)
    bad["statistics"][0]["value"] += 1e-7
    assert not proof.prove(key, {}, bad)["ok"]
    bad = copy.deepcopy(spec)
    bad["annotations"] = bad["annotations"] + [{"kind": "hline", "value": 0.5, "label": "planted"}]
    assert not proof.prove(key, {}, bad)["ok"]                                            # a number the recomputation does not know is a failure, not a pass


def test_a_perturbation_just_above_the_tolerance_is_caught_and_one_below_is_not():
    spec = registry.render("normal_cdf", {})
    y = spec["series"][1]["y"][30]
    for factor, expect in ((1 + 5e-9, False), (1 + 1e-12, True)):
        bad = copy.deepcopy(spec)
        bad["series"][1]["y"][30] = y * factor
        assert proof.prove("normal_cdf", {}, bad)["ok"] is expect


def test_a_missing_dropped_or_extra_series_fails():
    spec = registry.render("ou_paths", {"n_display": 4})
    bad = copy.deepcopy(spec)
    bad["series"].pop(0)
    assert not proof.prove("ou_paths", {"n_display": 4}, bad)["ok"]
    bad = copy.deepcopy(spec)
    bad["series"][0]["lo"], bad["series"][0]["hi"] = bad["series"][0]["y"], bad["series"][0]["y"]
    assert not proof.prove("ou_paths", {"n_display": 4}, bad)["ok"]


def test_swapping_two_series_or_changing_the_declared_level_fails():
    spec = registry.render("normal_cdf", {})
    bad = copy.deepcopy(spec)
    bad["series"][0]["y"], bad["series"][1]["y"] = bad["series"][1]["y"], bad["series"][0]["y"]
    assert not proof.prove("normal_cdf", {}, bad)["ok"]
    bad = copy.deepcopy(spec)
    bad["uncertainty"][0]["level"] = 0.99
    assert not proof.prove("normal_cdf", {}, bad)["ok"]


def _mutant_builder(monkeypatch, key, name, fn):
    monkeypatch.setitem(registry.REGISTRY, key, {**registry.REGISTRY[key], "fn": fn})
    monkeypatch.setattr(builders, name, fn)


def test_a_mutated_builder_fails_the_proof(monkeypatch):
    original = builders.ou_paths.__wrapped__ if hasattr(builders.ou_paths, "__wrapped__") else builders.ou_paths

    def wrong_diffusion(**kw):                                                            # a "transform" bug: sigma silently scaled
        return original(**{**kw, "sigma": kw["sigma"] * 1.0001})
    _mutant_builder(monkeypatch, "ou_paths", "ou_paths", wrong_diffusion)
    assert not proof.prove("ou_paths", {})["ok"]


def test_a_builder_that_changes_the_units_of_a_series_fails(monkeypatch):
    original = registry.REGISTRY["sequential_eprocess"]["fn"]

    def natural_log(**kw):                                                                # ln instead of log10: a transform error
        b = original(**kw)
        for s in b["series"]:
            s["y"] = [v * np.log(10.0) for v in s["y"]]
        return b
    _mutant_builder(monkeypatch, "sequential_eprocess", "sequential_eprocess", natural_log)
    assert not proof.prove("sequential_eprocess", {})["ok"]


def test_a_mutated_library_call_fails_the_proof(monkeypatch):
    real = builders.simulate_ou
    monkeypatch.setattr(builders, "simulate_ou", lambda *a, **k: real(*a, **k) + 1e-6)
    assert not proof.prove("ou_paths", {})["ok"]


def test_a_mutated_recomputation_also_fails(monkeypatch):
    real = recompute.normal_density
    monkeypatch.setitem(registry.REGISTRY["normal_density"], "recompute", lambda p: {**real(p), "statistics": {**real(p)["statistics"], "sample_mean": real(p)["statistics"]["sample_mean"] + 1e-6}})
    assert not proof.prove("normal_density", {})["ok"]


def test_the_known_answer_the_recomputation_is_checked_against_is_itself_analytic():
    """The recomputation is not circular: for the OU process it must also agree with theory. Terminal mean/sd of the simulated paths are within Monte Carlo error of the closed forms."""
    p = registry.normalise("ou_paths", {"n_paths": 2000, "n_display": 1})
    stats = recompute.ou_paths(p)["statistics"]
    se = stats["terminal_sd_analytical"] / np.sqrt(2000)
    assert abs(stats["terminal_mean_empirical"] - stats["terminal_mean_analytical"]) < 4 * se
    assert abs(stats["terminal_sd_empirical"] / stats["terminal_sd_analytical"] - 1) < 0.08
    assert abs(stats["band_coverage_empirical"] - stats["band_coverage_nominal"]) < 0.04


# ------------------------------------------------------------------------------------------------------------------------------------ P31.1.06 server-driven parameters
def test_the_catalog_publishes_a_schema_for_every_parameter(live):
    cat = _get(live, "/api/viz/catalog")
    assert sorted(b["key"] for b in cat["builders"]) == KEYS
    for b in cat["builders"]:
        keys = [p["key"] for p in b["params"]]
        assert "seed" in keys and len(keys) == len(set(keys))
        for p in b["params"]:
            assert p["type"] in ("int", "float") and p["min"] <= p["default"] <= p["max"] and set(p) >= {"key", "label", "min", "max", "default", "step"}


@pytest.mark.parametrize("key", KEYS)
def test_out_of_range_mistyped_or_unknown_parameters_are_refused_by_the_server(live, key):
    first = registry.REGISTRY[key]["params"][0]
    bad_bodies = [{"builder": key, "params": {first["key"]: first["max"] * 2 + 1}}, {"builder": key, "params": {first["key"]: first["min"] - 1}}, {"builder": key, "params": {first["key"]: "1"}},
                  {"builder": key, "params": {first["key"]: True}}, {"builder": key, "params": {"nonsense": 1}}, {"builder": key, "params": {"seed": 1.5}}, {"builder": key, "params": {"seed": -1}},
                  {"builder": key, "params": {"seed": 2 ** 40}}, {"builder": key, "params": {first["key"]: None}}, {"builder": key, "params": [1]}, {"builder": key, "stray": 1}]
    for body in bad_bodies:
        code, out = _status(live, "/api/viz/render", body)
        assert code == 400 and "error" in out, body
    assert _status(live, "/api/viz/render", {"builder": "nope"})[0] == 400
    assert _status(live, "/api/viz/render", {"params": {}})[0] == 400


def test_a_range_boundary_is_accepted_and_the_values_equal_a_direct_call(live):
    p = {"steps": 400, "n_paths": 2000, "n_display": 12}
    reply = post(live, "/api/viz/render", {"builder": "ou_paths", "params": p})
    direct = registry.render("ou_paths", p)
    assert reply["spec"] == json.loads(json.dumps(direct)) and reply["spec_hash"] == __import__("src.webapp.viz.spec", fromlist=["digest"]).digest(direct)


def test_the_same_seed_gives_the_same_figure_and_another_seed_a_different_one(live):
    a = post(live, "/api/viz/render", {"builder": "normal_density", "params": {"seed": 5}})
    b = post(live, "/api/viz/render", {"builder": "normal_density", "params": {"seed": 5}})
    c = post(live, "/api/viz/render", {"builder": "normal_density", "params": {"seed": 6}})
    assert a["spec_hash"] == b["spec_hash"] != c["spec_hash"]


def test_the_reply_carries_the_provenance_envelope_and_a_partial_view_warning(live):
    r = post(live, "/api/viz/render", {"builder": "ou_paths", "params": {"n_paths": 100, "n_display": 5}})
    assert r["kind"] == "viz_spec" and r["source"] == "simulated" and r["notes"] and any("Partial view: 5 of 100" in w for w in r["warnings"])
    assert post(live, "/api/viz/render", {"builder": "ou_paths", "params": {"n_paths": 10, "n_display": 10}})["warnings"] == []


def test_validate_and_export_routes(live):
    spec = post(live, "/api/viz/render", {"builder": "normal_cdf", "params": {}})["spec"]
    assert post(live, "/api/viz/validate", {"spec": spec})["valid"] is True
    bad = dict(spec)
    bad.pop("origin")
    out = post(live, "/api/viz/validate", {"spec": bad})
    assert out["valid"] is False and "origin" in out["reason"]
    csv = post(live, "/api/viz/export", {"builder": "normal_cdf", "params": {}, "format": "csv"})
    assert csv["content"].startswith("# title: ") and "# origin: synthetic_simulation" in csv["content"] and csv["filename"].endswith(".csv")
    assert json.loads(post(live, "/api/viz/export", {"builder": "normal_cdf", "params": {}, "format": "json"})["content"])["spec"]["origin"]["class"] == "synthetic_simulation"
    assert _status(live, "/api/viz/export", {"builder": "normal_cdf", "params": {}, "format": "pdf"})[0] == 400
