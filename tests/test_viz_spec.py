"""P31.1.01, P31.1.02, P31.1.04 (server side): the canonical visualisation specification, origin enforcement and export provenance. Negative tests first: a figure that is not fully labelled never
renders or exports."""

from __future__ import annotations

import copy
import csv
import io
import json

import pytest

from src.webapp.viz import export, registry
from src.webapp.viz.spec import ORIGINS, DATA_SOURCES, VizError, canonical, digest, export_header, spec_hash, validate


@pytest.fixture(scope="module")
def spec():
    return registry.render("ou_paths", {"n_paths": 50, "steps": 20})


def mutated(spec, fn):
    s = copy.deepcopy(spec)
    fn(s)
    return s


# ------------------------------------------------------------------------------------------------------------------------------------ P31.1.01 schema
def test_every_registered_builder_yields_a_valid_deterministic_spec():
    for key in registry.REGISTRY:
        a, b = registry.render(key, {}), registry.render(key, {})
        assert validate(a) is a
        assert canonical(a) == canonical(b) and spec_hash(a) == spec_hash(b)             # deterministic canonical JSON and hash
        assert len(spec_hash(a)) == 64 and canonical(a) == json.dumps(json.loads(canonical(a)), sort_keys=True, separators=(",", ":"), allow_nan=False)


def test_a_different_seed_or_parameter_changes_the_request_hash_and_the_spec_hash():
    a, b, c = registry.render("normal_cdf", {"seed": 1}), registry.render("normal_cdf", {"seed": 2}), registry.render("normal_cdf", {"seed": 1, "n": 501})
    assert len({a["provenance"]["request_hash"], b["provenance"]["request_hash"], c["provenance"]["request_hash"]}) == 3
    assert len({spec_hash(a), spec_hash(b), spec_hash(c)}) == 3


def test_the_code_identity_is_a_digest_of_the_builder_source(spec):
    ci = spec["provenance"]["code_identity"]
    assert ci["builder"] == "ou_paths" and ci["version"] == 1 and len(ci["source_sha256"]) == 64


def test_unknown_fields_are_refused_at_every_level(spec):
    paths = [lambda s: s.update(extra=1), lambda s: s["origin"].update(extra=1), lambda s: s["provenance"].update(extra=1), lambda s: s["axes"]["x"].update(extra=1),
             lambda s: s["series"][0].update(extra=1), lambda s: s["transforms"][0].update(extra=1), lambda s: s["uncertainty"][0].update(extra=1), lambda s: s["statistics"][0].update(extra=1),
             lambda s: s["provenance"]["code_identity"].update(extra=1)]
    for p in paths:
        with pytest.raises(VizError, match="unknown field"):
            validate(mutated(spec, p))


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), True, "1.0", None])
def test_non_finite_or_mistyped_numbers_are_refused(spec, bad):
    with pytest.raises(VizError):
        validate(mutated(spec, lambda s: s["series"][0]["y"].__setitem__(3, bad)))
    with pytest.raises(VizError):
        validate(mutated(spec, lambda s: s["statistics"][0].__setitem__("value", bad if bad is not None else "x")))


def test_structural_rules_are_enforced(spec):
    cases = {
        "length": lambda s: s["series"][0]["y"].pop(),
        "duplicate id": lambda s: s["series"][1].__setitem__("id", s["series"][0]["id"]),
        "band without uncertainty": lambda s: s.__setitem__("uncertainty", []),
        "derived series without transform": lambda s: s.__setitem__("transforms", []),
        "band lo above hi": lambda s: s["series"][-1]["lo"].__setitem__(5, 1e9),
        "no assumptions": lambda s: s.__setitem__("assumptions", []),
        "different x grid": lambda s: s["series"][1]["x"].__setitem__(2, s["series"][1]["x"][2] + 1e-3),
        "bad scale": lambda s: s["axes"]["y"].__setitem__("scale", "sqrt"),
        "bad uncertainty level": lambda s: s["uncertainty"][0].__setitem__("level", 1.5),
        "bad transform target": lambda s: s["transforms"][0].__setitem__("target", "nope"),
    }
    for name, fn in cases.items():
        with pytest.raises(VizError):
            validate(mutated(spec, fn))
        assert name


def test_a_log_axis_refuses_non_positive_values(spec):
    with pytest.raises(VizError, match="log axis"):
        validate(mutated(spec, lambda s: s["axes"]["y"].__setitem__("scale", "log")))


def test_the_dataset_date_is_parsed_strictly(spec):
    s = mutated(spec, lambda s: (s["provenance"].__setitem__("dataset_id", "x"), s["provenance"].__setitem__("data_as_of", "2030-02-30")))
    with pytest.raises(VizError):
        validate(s)


# ------------------------------------------------------------------------------------------------------------------------------------ P31.1.02 origin enforcement
def test_a_spec_without_origin_cannot_be_validated_exported_or_hashed(spec):
    s = mutated(spec, lambda s: s.pop("origin"))
    for f in (validate, spec_hash, export.to_csv, export.to_json, export_header):
        with pytest.raises(VizError, match="without a declared origin"):
            f(s)


def test_the_eight_origin_classes_are_exactly_the_documented_ones():
    assert ORIGINS == ("analytical", "numerical", "synthetic_simulation", "simulation_recovery", "historical_descriptive", "retrospective_oos", "user_supplied", "live")
    assert sorted(c for v in DATA_SOURCES.values() for c in v) == sorted(ORIGINS)           # every class belongs to exactly one data source


def test_a_synthetic_result_can_never_be_labelled_empirical(spec):
    for cls in ("historical_descriptive", "retrospective_oos", "user_supplied", "live"):
        s = mutated(spec, lambda s: s["origin"].__setitem__("class", cls))
        with pytest.raises(VizError, match="contradicts|synthetic result"):
            validate(s)
    # relabelling the data source as a dataset is also refused: the series carry their own class
    s = mutated(spec, lambda s: (s["origin"].update({"class": "historical_descriptive", "data_source": "dataset"}), s["provenance"].__setitem__("dataset_id", "SPY")))
    with pytest.raises(VizError, match="series"):
        validate(s)
    s2 = mutated(s, lambda s: [e.__setitem__("origin", "historical_descriptive") for e in s["series"] if e["origin"] != "analytical"])
    validate(s2)                                                                         # a figure whose series really are labelled historical, with a dataset id, is accepted (control)


def test_a_simulation_needs_a_seed_and_an_empirical_class_needs_a_dataset(spec):
    with pytest.raises(VizError, match="seed"):
        validate(mutated(spec, lambda s: s["provenance"].__setitem__("seed", None)))
    s = mutated(spec, lambda s: (s["origin"].update({"class": "retrospective_oos", "data_source": "dataset"}), [e.__setitem__("origin", "retrospective_oos") for e in s["series"] if e["origin"] != "analytical"]))
    with pytest.raises(VizError, match="dataset"):
        validate(s)


def test_a_closed_form_figure_cannot_name_a_dataset():
    s = registry.render("normal_cdf", {})
    a = mutated(s, lambda s: (s["origin"].update({"class": "analytical", "data_source": "closed_form"}), [e.__setitem__("origin", "analytical") for e in s["series"]], s["provenance"].__setitem__("dataset_id", "x")))
    with pytest.raises(VizError, match="cannot name a dataset"):
        validate(a)


def test_a_figure_cannot_mix_two_non_analytical_classes(spec):
    s = mutated(spec, lambda s: s["series"][1].__setitem__("origin", "user_supplied"))
    with pytest.raises(VizError, match="mix origin classes"):
        validate(s)


def test_the_origin_class_of_the_figure_must_match_its_series(spec):
    with pytest.raises(VizError):
        validate(mutated(spec, lambda s: s["origin"].update({"class": "analytical", "data_source": "closed_form"})))
    with pytest.raises(VizError):
        validate(mutated(spec, lambda s: s["origin"].update({"class": "simulation_recovery"})))


# ------------------------------------------------------------------------------------------------------------------------------------ P31.1.04 export provenance (server side)
def test_the_export_header_carries_origin_request_seed_code_and_uncertainty(spec):
    h = dict((k, v) for k, v in export_header(spec) if k != "uncertainty")
    assert h["origin"] == "synthetic_simulation" and h["seed"] == str(spec["provenance"]["seed"]) and h["request_hash"] == spec["provenance"]["request_hash"]
    assert h["code_identity"].startswith("ou_paths v1 sha256:") and h["spec_hash"] == digest(spec)
    assert any(k == "uncertainty" and "analytical_band" in v for k, v in export_header(spec))
    assert json.loads(h["parameters"])["seed"] == spec["provenance"]["seed"]


def test_the_csv_export_has_comment_lines_and_a_parseable_table_equal_to_the_payload(spec):
    text = export.to_csv(spec)
    lines = text.splitlines()
    head = [ln for ln in lines if ln.startswith("# ")]
    assert any(ln.startswith("# origin: synthetic_simulation") for ln in head) and any(ln.startswith("# request_hash: ") for ln in head) and any(ln.startswith("# uncertainty: ") for ln in head)
    rows = list(csv.reader(io.StringIO("\n".join(ln for ln in lines if not ln.startswith("#")))))
    names, body = rows[0], rows[1:]
    cols = {n: [float(r[i]) for r in body] for i, n in enumerate(names)}
    for s in spec["series"]:
        assert cols[s["id"]] == s["y"]                                                   # repr round trip: the exported numbers ARE the payload numbers
        if s["lo"]:
            assert cols[s["id"] + "_lo"] == s["lo"] and cols[s["id"] + "_hi"] == s["hi"]
    assert cols[spec["axes"]["x"]["label"]] == spec["series"][0]["x"]


def test_the_json_export_round_trips_and_is_hash_stable(spec):
    doc = json.loads(export.to_json(spec))
    assert doc["spec"] == json.loads(canonical(spec)) and doc["spec_hash"] == digest(spec) and doc["export_header"] == export_header(spec)
