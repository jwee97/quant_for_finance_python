"""Independent tests of the P28.8.04 selection-leakage detector: planted leaks, clean controls, evasions (verifier-written pipelines in tests/verify_wave3_reference.py)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.validation import selection_leakage as sl
from src.validation.sequential_sim import wilson
from tests import verify_wave3_reference as ref


def _status(f, R, n_scrambles=3):
    st = {"passed": 0, "leak_detected": 0, "inconclusive": 0}
    for r in range(R):
        rng = np.random.default_rng(9000 + r)
        X = rng.standard_normal((240, 8))
        y = 0.4 * X[:, 0] + rng.standard_normal(240)
        st[sl.selection_leakage_test(f, X, y, 160, n_scrambles, r)["status"]] += 1
    return st


@pytest.mark.parametrize("name", ["global_scaler"])
def test_global_scaler_leak_is_always_detected(name):
    assert _status(ref.LEAKS[name], 40)["leak_detected"] == 40


@pytest.mark.parametrize("name", ["clean_scaler", "clean_ridge_path", "clean_length"])
def test_clean_pipelines_are_never_flagged_as_leaking(name):
    """False-alarm rate: 0 of 60 (Wilson upper bound ~0.06); inconclusive is allowed (not a pass, not a leak)."""
    st = _status(ref.CLEAN[name], 60)
    assert st["leak_detected"] == 0
    assert wilson(0, 60)[2] < 0.07


def test_clean_scaler_passes_in_all_runs():
    assert _status(ref.c_clean_scaler, 40)["passed"] == 40


def test_future_scramble_changes_only_rows_after_n_train():
    X = np.random.default_rng(0).standard_normal((50, 3))
    y = np.random.default_rng(1).standard_normal(50)
    X2, y2 = sl.scramble_rows(X, y, 30, 1)
    assert (X2[:30] == X[:30]).all() and (y2[:30] == y[:30]).all() and not np.allclose(X2[30:], X[30:])


def test_leaky_pipelines_never_mistaken_as_clean_ones_are_inconclusive_not_passed_when_output_is_scramble_invariant():
    st = _status(ref.v_sign_leak, 30)
    assert st["passed"] == 0                                              # no training-sensitive component: the sensitivity control makes it inconclusive


def test_overlapping_labels_and_in_train_lookahead_cv_are_out_of_scope_and_documented():
    """These are NOT detectable by a rows-after-n_train scramble; the module docstring says so. Control only: the detector does not flag them."""
    assert "does not detect a label that was built from future prices" in sl.__doc__
    assert _status(ref.v_overlap_labels, 30)["leak_detected"] == 0 and _status(ref.v_lookahead_cv, 30)["leak_detected"] == 0


@pytest.mark.xfail(strict=True, reason="D7: a planted whole-sample feature selection is declared 'passed' in roughly 1 run in 5 (22% at the default 3 scrambles, 13% at 20): the docstring says a leaking pipeline fails the test and no power is disclosed")
def test_pin_whole_sample_selection_is_never_declared_clean():
    assert _status(ref.v_full_selection, 60)["passed"] == 0


@pytest.mark.xfail(strict=True, reason="D7: a planted ridge penalty tuned on the evaluation window is declared 'passed' in about 12% of runs")
def test_pin_tuning_on_the_evaluation_window_is_never_declared_clean():
    assert _status(ref.v_tune_on_test, 60)["passed"] == 0


@pytest.mark.xfail(strict=True, reason="D8 (evasion): a leak through statistics invariant to the scramble (positive row scaling + row permutation: whole-sample sign agreement) plus any training-only setting is declared 'passed' in 100% of runs")
def test_pin_scramble_invariant_leak_cannot_pass():
    assert _status(ref.v_sign_leak_sens, 30, n_scrambles=20)["passed"] == 0


@pytest.mark.xfail(strict=True, reason="D8 (evasion 2): row-normalised features times sign(y) over the whole sample are invariant to the per-row positive scaling; with a training-sensitive setting added it passes")
def test_pin_row_normalised_leak_cannot_pass():
    def pipe(X, y, n):
        r = ref.v_rownorm_leak(X, y, n)
        r["settings"] = {"mu": X[:n].mean(0)}
        return r

    assert _status(pipe, 30, 20)["passed"] == 0


def test_detector_refuses_clearly_nondeterministic_pipelines_as_inconclusive():
    def noisy(X, y, n):
        return {"selected": [float(np.random.default_rng().random())], "settings": {}}

    r = sl.selection_leakage_test(noisy, np.random.default_rng(0).standard_normal((60, 3)), np.random.default_rng(1).standard_normal(60), 30)
    assert r["status"] == "inconclusive" and r["passed"] is False


@pytest.mark.xfail(strict=True, reason="D9: determinism is checked with only two calls, so an unseeded pipeline with few possible outputs (here 1 of 3 columns) gets two equal outputs in 1 of 3 runs and is then reported as leak_detected/passed instead of inconclusive")
def test_pin_unseeded_pipeline_with_discrete_output_is_always_inconclusive():
    def noisy(X, y, n):
        return {"selected": [int(np.random.default_rng().integers(0, 3))], "settings": {}}

    X, y = np.random.default_rng(0).standard_normal((60, 3)), np.random.default_rng(1).standard_normal(60)
    assert all(sl.selection_leakage_test(noisy, X, y, 30)["status"] == "inconclusive" for _ in range(30))
