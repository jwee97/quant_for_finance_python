"""Multiple-testing front door (P28.3.08) and the assumption registry (P28.8.01): equivalence with the delegates, stated assumptions, completeness, no duplicated procedures."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.stats import inference as si
from src.validation import assumption_registry as reg
from src.validation import sequential as sq
from src.validation import testing_frontdoor as tf
from src.validation.dm_tests import InferenceError

P = np.random.default_rng(2).uniform(size=40) ** 2
E = np.random.default_rng(3).exponential(size=40) * np.r_[np.full(8, 30.0), np.ones(32)]


@pytest.mark.parametrize("m", ["bonferroni", "holm", "hochberg", "bh", "by"])
def test_p_adjust_family_is_identical_to_the_old_entry_point(m):
    r = tf.multiple_testing(m, p=P, alpha=0.1)
    old = si.p_adjust(P, m)
    assert np.array_equal(np.asarray(r.adjusted_p), old) and r.rejected == list(old <= 0.1)


def test_storey_romano_wolf_and_e_procedures_are_identical_to_their_delegates():
    q = si.storey_qvalues(P)
    r = tf.multiple_testing("storey", p=P, alpha=0.2)
    assert np.array_equal(np.asarray(r.adjusted_p), q["qvalues"]) and r.extras["pi0"] == q["pi0"]
    R = np.random.default_rng(4).standard_normal((120, 5)) + np.array([0.3, 0, 0, 0, 0])
    rw = tf.multiple_testing("romano_wolf", returns=R, alpha=0.1, n_boot=200, seed=2)
    ref = si.romano_wolf(pd.DataFrame(R), n_boot=200, seed=2)
    assert np.array_equal(np.asarray(rw.adjusted_p), ref["p_romano_wolf"].to_numpy())
    for m, fn in (("e_bh", sq.e_bh), ("e_bonferroni", sq.e_bonferroni), ("e_lond", sq.e_lond), ("online_e_bh", sq.online_e_bh)):
        assert tf.multiple_testing(m, e=E, alpha=0.05).rejected == [bool(x) for x in fn(E, 0.05)["rejected"]]
    for m, fn in (("lord_plus_plus", sq.lord_plus_plus), ("saffron", sq.saffron)):
        assert tf.multiple_testing(m, p=P, alpha=0.05).rejected == [bool(x) for x in fn(P, 0.05)["rejected"]]


def test_every_method_states_its_dependence_assumption_and_the_documented_ones():
    for m in tf.METHODS:
        s = tf.SPECS[m]
        assert all(len(s[k]) >= 3 for k in ("dependence", "error_rate", "valid", "invalid", "delegate"))
    assert "PRDS" in tf.SPECS["bh"]["dependence"] and tf.SPECS["by"]["dependence"] == "arbitrary" and tf.SPECS["e_bh"]["dependence"] == "arbitrary"
    r = tf.multiple_testing("bh", p=P)
    assert "PRDS" in r.as_dict()["dependence_assumption"] and "delegated_to" in r.as_dict()
    json.dumps(r.as_dict())


def test_the_front_door_contains_no_statistical_procedure_of_its_own():
    """No-duplication check: the module defines no function that computes a cumulative min/max or sorts p-values (the building blocks of p_adjust / BH / e-BH)."""
    src = Path(tf.__file__).read_text()
    tree = ast.parse(src)
    banned = {"argsort", "cumsum", "accumulate"}
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    assert not (banned & names)


def test_refusals():
    cases = [("bh", dict(p=[0.1, 1.5])), ("bh", dict(p=[0.1, float("nan")])), ("bh", dict(p=[True, False])), ("bh", dict(p=[])), ("bh", dict(e=[1.0])), ("bh", dict(p=[0.1], e=[2.0])), ("nonsense", dict(p=[0.1])),
             ("e_bh", dict(e=[-1.0, 2.0])), ("bh", dict(p=[0.1], alpha=0.0)), ("bh", dict(p=[0.1], alpha=True)), ("bh", dict(p=[0.1], lam=0.5)), ("romano_wolf", dict(returns=np.zeros((5, 2)))),
             ("knockoff_selection", dict(selection=[1, 0]))]
    for m, kw in cases:
        with pytest.raises(InferenceError):
            tf.multiple_testing(m, **kw)


def test_knockoff_selection_is_a_labelled_pass_through():
    r = tf.multiple_testing("knockoff_selection", selection=[True, False, True], q=0.1, design="fixed_x_n_ge_2p")
    assert r.n_rejected == 2 and "no knockoff implementation" in r.delegated_to and any("cannot verify" in n for n in r.notes)


# ---------------------------------------------------------------------------------------------------------- registry
def test_registry_entries_have_every_field_and_valid_labels():
    for k, e in reg.REGISTRY.items():
        assert set(reg.FIELDS) <= set(e) and e["method_id"] == k
        assert e["evidence_class"] in reg.EVIDENCE_CLASSES
        for f in ("theorem_guarantee", "conditions", "failure_modes", "valid_regimes", "invalid_regimes", "empirical_observation"):
            assert e[f], (k, f)
        for r in e["references"]:
            assert r["verification_level"] in reg.LADDER and (r["label"] == "UNVERIFIED REFERENCE") == (r["verification_level"] == "unverified")


def test_every_registered_method_of_the_phase_ii_inference_modules_has_an_entry():
    """Completeness: a method added to the front door or the test modules without an assumption entry fails here."""
    for m in tf.METHODS:
        reg.entry(f"mt_{m}")
    for m in ("diebold_mariano", "harvey_leybourne_newbold", "clark_west", "giacomini_white", "model_confidence_set", "dependent_bootstrap", "politis_white_block_length", "selection_leakage_test", "simulation_harness"):
        reg.entry(m)
    with pytest.raises(KeyError):
        reg.entry("a_method_nobody_registered")


def test_references_are_not_invented_they_match_the_requirements_table():
    rows = (Path(__file__).resolve().parents[1] / "tracking" / "phase_ii_requirements.csv").read_text(encoding="utf-8")
    for e in reg.REGISTRY.values():
        for r in e["references"]:
            if r["source"] == "requirements_table":                      # the table cites by 'authors (year)' or 'authors year', not by the full string: match those two tokens and the flag beside them
                authors, year = r["citation"].split(" (")[0], r["citation"].split(" (")[1][:4]
                windows = [re.split(r"[;\n]", rows[i.start():i.start() + len(authors) + 80])[0] for i in re.finditer(re.escape(authors), rows)]
                windows = [w for w in windows if year in w]
                assert windows, r["citation"]
                assert any("UNVERIFIED REFERENCE" in w for w in windows) == (r["verification_level"] == "unverified"), r["citation"]
            elif r["source"] == "unlisted_unverified":                   # not in the table and not found on Crossref: must say so
                assert r["verification_level"] == "unverified" and r["label"] == "UNVERIFIED REFERENCE" and r["note"], r["citation"]
            else:                                                        # looked up on Crossref by DOI: needs the DOI, is bibliographic at most, is never 'unverified'
                assert r["source"] == "crossref" and r["doi"] and r["doi"].startswith("10."), r["citation"]
                assert r["verification_level"] == "bibliographic", r["citation"]


def test_catalogue_merges_live_numbers_from_the_report_and_the_sequential_entries(tmp_path, monkeypatch):
    rep = tmp_path / "r.json"
    rep.write_text(json.dumps({"studies": {"dm_size_horizon": {"summary": {"cell": {"x": "0.05"}}}}}))
    monkeypatch.setattr(reg, "REPORT", rep)
    c = reg.catalogue()
    dmentry = next(m for m in c["methods"] if m["method_id"] == "diebold_mariano")
    assert dmentry["observed"]["dm_size_horizon"] == {"cell": {"x": "0.05"}} and "e_bh" in c["sequential"]
