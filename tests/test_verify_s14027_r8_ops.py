"""INDEPENDENT re-verification (round 8) of S14.0.27 vs amended A-001: the ops model registry's promotion classifier (`src/ops/store.py::_names_neural`) attacked with unicode spellings, separators, nesting and alias names.
Controls pass today; pins are strict xfail: each fails under --runxfail for the stated reason and must flip by decorator removal only; characterisations record the documented limit. Synthetic data only; isolated roots."""
from __future__ import annotations

import pytest

from src.ops.store import ModelRegistry, _names_neural


def _promotable(tmp_path, params, metrics=None) -> bool:
    r = ModelRegistry(tmp_path / "ops")
    v = r.register("m", params=params, metrics=metrics or {})
    return r.promotion_check("m", v)[0]


# ------------------------------------------------------------------------------------------------------------------ controls
@pytest.mark.parametrize("spec", [{"steps": [[[{"kind": "lstm"}]]]}, {"a": {"b": {"c": [{"net": "GRU "}]}}}, {"kind": "ridge", "extra": ["ok", ["TCN"]]}, {"members": "ridge, lstm"}, {"Kind ": "  LSTM\t"},
                                  {"x": "ensemble(ridge;lstm)"}, {"model": "Recurrent-PPO"}, {"lstm": {"epochs": 1}}, {"spec": '{"kind": "lstm"}'}, {"model": "chronos-t5-small"}, {"model": "transformer"}, {"model": "ｌｓｔｍ"}, {"estimator": "ls\u200btm"}])
def test_control_these_spellings_are_neural(spec):
    assert _names_neural(spec), spec


@pytest.mark.parametrize("spec", [{"kind": "ridge"}, {"model": "ridge"}, {"x": 1, "y": [1, 2, "equal_weight"]}, {"kind": b"lstm"}, {"kind": "ridge", "extra": ["ok", ["gbm"]]}])
def test_control_these_are_not_neural(spec):
    assert not _names_neural(spec), spec


def test_control_an_unregistered_recurrent_name_under_a_model_key_fails_closed_and_blocks_promotion(tmp_path):
    assert _promotable(tmp_path, {"model": "recurrent"}) is False                # unknown value under a model-naming key = neural


# ------------------------------------------------------------------------------------------------------------------ pins
@pytest.mark.parametrize("value", ["ｌｓｔｍ", "ＬＳＴＭ", "ls\u200btm", "l\u200ds\u2060tm", "\ufefflstm"])
def test_pin_a_fullwidth_or_zero_width_spelling_of_a_neural_kind_under_the_kind_key_is_still_neural(tmp_path, value):
    """The walk claims to be 'case- and padding-insensitive'; it lower-cases and strips whitespace but does no Unicode normalisation (NFKC) and does not drop zero-width characters, so `{"kind": "ｌｓｔｍ"}` is promotable
    without a benchmark record (the same value under a MODEL_KEYS key such as `model` is caught only because unknown values there fail closed)."""
    assert _promotable(tmp_path, {"model": {"kind": value}}) is False


@pytest.mark.parametrize("value", ["neural sde", "Neural  SDE", "deep hedging", "Deep   Hedging"])
def test_pin_a_space_separated_spelling_of_a_neural_inventory_name_under_the_kind_key_is_still_neural(tmp_path, value):
    """`neural-sde` meets `neural_sde` (hyphen and dot are folded to underscore) but a space is only a separator, so the two-word names of the inventory (`neural_sde`, `deep_hedging`) never meet their spaced spelling."""
    assert _promotable(tmp_path, {"model": {"kind": value}}) is False


# ------------------------------------------------------------------------------------------------------------------ characterisations (documented limits, passing)
@pytest.mark.parametrize("value,why", [("ѕtm", "Cyrillic homoglyph: not normalisable; only an unknown-value-fails-closed rule would catch it, and 'kind' is not a MODEL_KEYS key (real platform kinds such as hist_gb / catboost / ngboost are not in KNOWN_NON_NEURAL and would be over-blocked)"),
                                       ("ιstm", "Greek homoglyph, same reason"), ("gnn", "alias outside the inventory (the platform's own kinds are gcn / gat)"), ("pinn", "alias outside the inventory"),
                                       ("lstm2", "versioned name"), ("bilstm", "compound name"), ("torch.nn.LSTM", "dotted class path")])
# RETIRED (round 8 fixer): the listed aliases, versioned, compound and dotted names are now classified neural (fixed); the one remaining case (a lookalike that is not an lstm spelling) and the new cases are in tests/test_s14027_ops_spellings_round8.py
@pytest.mark.skip(reason="RETIRED: premise changed by the R8-8/R8-9 fix; see tests/test_s14027_ops_spellings_round8.py")
def test_characterise_names_outside_the_inventory_under_the_kind_key_are_not_classified(tmp_path, value, why):
    assert _promotable(tmp_path, {"kind": value}) is True, why


def test_characterise_the_experiment_database_path_and_run_id_are_caller_supplied(tmp_path):
    """Round 7 recorded this; unchanged: `register(metrics=...)` takes `validation_experiment_db` from the caller. Software alone cannot fix it (needs a record store the caller cannot write)."""
    import json
    import sqlite3

    db = tmp_path / "forged.sqlite"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE runs (run_id TEXT PRIMARY KEY, validation_label TEXT, validation_json TEXT)")
        c.execute("INSERT INTO runs VALUES ('r1', 'benchmark_passed', ?)", (json.dumps({"promotion_eligible": True}),))
    assert _promotable(tmp_path, {"model": {"kind": "lstm"}}, {"validation_status": "benchmark_passed", "validation_experiment_db": str(db), "run_id": "r1"}) is True


def test_characterise_a_comma_list_of_non_neural_kinds_under_a_model_key_is_over_blocked(tmp_path):
    """OBSERVATION (fail closed, a false positive, not a laundering path): the whole string `naive, ridge` is itself one token and is not in KNOWN_NON_NEURAL, so a legitimate list of two non-neural members is classified neural."""
    assert _names_neural({"model": "naive, ridge"}) is True
