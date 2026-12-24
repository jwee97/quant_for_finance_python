"""Round-2 fixes (D11-D15) and the two round-2 verifier tests whose premise changed on the lead's instruction (duplicate rows are now listed in CANNOT_DETECT)."""
from __future__ import annotations

import numpy as np
import pytest

from src.validation import assumption_registry as reg
from src.validation import dm_tests as dm
from src.validation import model_confidence_set as mc
from src.validation import selection_leakage as sl
from src.validation import testing_frontdoor as tf


@pytest.mark.parametrize("stat", ["T_R", "T_max"])
def test_constant_margin_eliminates_and_ties_are_kept(stat):
    e = np.random.default_rng(0).standard_normal(100) ** 2
    assert mc.model_confidence_set(np.column_stack([e, e, e + 3.0]), 0.1, stat, 199, seed=1)["members"] == ["model_0", "model_1"]
    assert len(mc.model_confidence_set(np.column_stack([e, e, e]), 0.1, stat, 199, seed=1)["members"]) == 3
    assert len(mc.model_confidence_set(np.column_stack([e, e, e + 1e-15]), 0.1, stat, 199, seed=1)["members"]) == 3   # below the tie tolerance


def test_front_door_seed_and_lambda_guards():
    R = np.random.default_rng(3).standard_normal((60, 3))
    for bad in (None, True, 1.5, "3", -1):
        with pytest.raises(dm.InferenceError):
            tf.multiple_testing("romano_wolf", returns=R, n_boot=50, seed=bad)
    for bad in ([0.5], np.array([0.5]), (0.5,), {"a": 1}):
        with pytest.raises(dm.InferenceError):
            tf.multiple_testing("storey", p=[0.1, 0.9], lam=bad)


def test_registry_requirements_table_sources_are_real_and_romano_wolf_vovk_wang_carry_a_doi():
    for k in ("mt_romano_wolf", "mt_e_bonferroni"):
        assert all(r["source"] == "crossref" and r["doi"] for r in reg.REGISTRY[k]["references"])


def test_transform_that_aggregates_or_mixes_rows_is_audited_as_a_fit_and_row_wise_ones_are_not():
    X = np.random.default_rng(1).standard_normal((100, 3))
    y = np.random.default_rng(2).standard_normal(100)

    def agg(l, n):
        l.standardize(np.arange(n))
        return l.transform("scaler", lambda A: (A.mean(0), A.std(0)), np.arange(l.n))

    def mix(l, n):
        l.standardize(np.arange(n))
        return l.transform("centre_all", lambda A: A - A.mean(0), np.arange(l.n))
    for p in (agg, mix):
        r = sl.structural_leakage_audit(p, X, y, 60)
        assert r["status"] == "leak_detected" and r["violations"][0]["name"] in ("scaler", "centre_all")

    def ok(l, n):
        s = l.standardize(np.arange(n))
        return l.transform("apply", lambda A: (A - s["mu"]) / s["sd"], np.arange(n, l.n))
    assert sl.structural_leakage_audit(ok, X, y, 60)["status"] == "passed"


def test_duplicate_rows_and_ledger_bypass_are_listed_blind_spots_and_the_old_premise_is_retired():
    """Replaces the informational round-2 verifier check that asserted the blind-spot list did NOT name duplicates (the lead asked for them to be listed)."""
    assert any("duplicate" in s.lower() for s in sl.CANNOT_DETECT) and len(sl.CANNOT_DETECT) == 6
    X = np.random.default_rng(1).standard_normal((100, 3))
    r = sl.structural_leakage_audit(lambda l, n: l.standardize(np.arange(n)), X, X[:, 0], 60)
    assert any("duplicate" in s for s in r["cannot_detect"]) and any("ledger._X" in s for s in r["cannot_detect"])
    X2 = np.random.default_rng(5).standard_normal((240, 8))
    y2 = 0.4 * X2[:, 0] + np.random.default_rng(6).standard_normal(240)
    X2[160:200], y2[160:200] = X2[:40], y2[:40]
    res = sl.selection_leakage_test(sl.clean_screen, X2, y2, 160)
    assert res["status"] == "passed" and len(res["cannot_detect"]) == 6        # still invisible, and now said so
