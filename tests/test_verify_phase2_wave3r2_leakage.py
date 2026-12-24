"""Round-2 attack on the redesigned selection-leakage detector (P28.8.04): 9 planted leak classes (plus evasions), 6 clean pipelines, the structural FitLedger audit, and the repo's own selector.
Pipelines live in tests/verify_wave3r2_pipelines.py (new designs). Rates: R = 60 replications here (the 200-replication, three-size table is in tracking/updates/verify_phase2_wave3r2.json)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.validation import assumption_registry as reg
from src.validation import selection_leakage as sl
from tests import verify_wave3r2_pipelines as P

R, N, NT = 60, 240, 160


def _rates(f, n=N, nt=NT, reps=R, beta=0.4, future_label=False, scr=3):
    c = {"passed": 0, "leak_detected": 0, "inconclusive": 0}
    for r in range(reps):
        X, y = P.make_data(np.random.default_rng(1000 + r), n, beta=beta, future_label=future_label)
        c[sl.selection_leakage_test(f, X, y, nt, n_scrambles=scr, seed=r)["status"]] += 1
    return c


@pytest.mark.parametrize("name", list(P.LEAKS))
def test_planted_leak_is_detected_with_wilson_lower_bound_above_0_85(name):
    c = _rates(P.LEAKS[name])
    lo, _ = P.wilson(c["leak_detected"], R)
    assert lo > 0.85 and c["passed"] <= 4, (name, c)


@pytest.mark.parametrize("name", list(P.CLEAN))
def test_clean_pipeline_is_never_flagged_and_passes(name):
    c = _rates(P.CLEAN[name])
    assert c["leak_detected"] == 0 and c["passed"] == R, (name, c)


def test_wilson_upper_bound_of_false_alarms_over_all_clean_pipelines_and_sizes():
    flags = reps = 0
    for name, f in P.CLEAN.items():
        for n, nt in ((N, NT), (120, 80)):
            c = _rates(f, n, nt, reps=30)
            flags += c["leak_detected"]
            reps += 30
    assert flags == 0 and P.wilson(0, reps)[1] < 0.03


# ---- documented blind spots: each must really be undetected AND listed
def test_future_label_leak_is_not_detected_and_is_listed_as_a_blind_spot():
    c = _rates(P.leak_future_label_only, future_label=True)
    assert c["passed"] == R                                                       # not detected, as documented
    assert any("label that was constructed from future prices" in s for s in sl.CANNOT_DETECT)
    r = sl.selection_leakage_test(P.leak_future_label_only, *P.make_data(np.random.default_rng(1), N, future_label=True), NT, 3, 0)
    assert r["passed"] is True and any("future prices" in s for s in r["cannot_detect"])           # the 'passed' result still carries the blind-spot list


@pytest.mark.parametrize("name", ["L8a_coarse_sign_fraction", "L8b_order_insens_kurtosis"])
def test_invariant_statistic_leaks_evade_the_battery_and_the_evasion_class_is_listed(name):
    """A discrete setting driven by a coarse, scale-, sign- and order-free statistic of the LATER labels (fraction positive, kurtosis) is invariant to (almost) all eight transformations."""
    c = _rates(P.EVASIONS[name])
    assert c["passed"] >= R - 4, (name, c)                                          # evaded (detection <= 7%)
    assert any("invariant to every transformation" in s for s in sl.CANNOT_DETECT)
    assert any("invariant to every transformation" in f for f in reg.REGISTRY["selection_leakage_test"]["failure_modes"])


def test_pipeline_that_uses_only_the_later_rows_is_inconclusive_not_passed():
    def later_only(X, y, n):
        return {"selected": [], "settings": {"lam": 1.0 if (y[n:] > 0).mean() > 0.3 else 10.0}}
    r = sl.selection_leakage_test(later_only, *P.make_data(np.random.default_rng(2), N), NT, 3, 0)
    assert r["status"] == "inconclusive" and r["passed"] is False


def test_unseeded_and_input_mutating_pipelines_are_inconclusive():
    X, y = P.make_data(np.random.default_rng(3), N)
    assert sl.selection_leakage_test(lambda X, y, n: {"selected": [int(np.random.default_rng().integers(0, 3))], "settings": {}}, X, y, NT, 3, 0)["status"] == "inconclusive"
    def mut(X, y, n):
        X[0, 0] += 1.0
        return {"selected": [0], "settings": {}}
    assert sl.selection_leakage_test(mut, X, y, NT, 3, 0)["status"] == "inconclusive"


def test_fewer_than_three_rounds_never_passes():
    X, y = P.make_data(np.random.default_rng(4), N)
    for k in (1, 2):
        assert sl.selection_leakage_test(P.clean_train_only_fit, X, y, NT, k, 0)["status"] == "inconclusive"


def test_duplicate_rows_across_train_and_test_are_invisible_and_not_in_the_blind_spot_list():
    """Duplicated rows (X[n+i] = X[i]) leak into the EVALUATION, not into selection, so a train-only selector passes. The blind-spot list does not name duplicates: informational (recorded in the verdict)."""
    X, y = P.make_data(np.random.default_rng(5), N)
    X[NT:NT + 40], y[NT:NT + 40] = X[:40], y[:40]
    assert sl.selection_leakage_test(P.clean_train_only_fit, X, y, NT, 3, 0)["status"] == "passed"
    assert not any("duplicate" in s.lower() for s in sl.CANNOT_DETECT)


def test_overlapping_labels_without_purge_are_invisible_and_listed():
    rng = np.random.default_rng(6)
    r = rng.standard_normal(N + 10)
    X = rng.standard_normal((N, 8))
    y = np.array([r[t:t + 10].sum() for t in range(N)])               # 10-step overlapping labels
    def cv_unpurged(X, y, n):                                          # k-fold with adjacent folds and no purge inside the training window
        folds = np.array_split(np.arange(n), 5)
        def err(l):
            e = []
            for i in range(5):
                tr = np.concatenate([f for j, f in enumerate(folds) if j != i])
                b = np.linalg.solve(X[tr].T @ X[tr] + l * np.eye(8), X[tr].T @ y[tr])
                e.append(np.mean((y[folds[i]] - X[folds[i]] @ b) ** 2))
            return float(np.mean(e))
        return {"settings": {"lam": min(P.GRID, key=err), **P._marker(X, n)}}
    assert sl.selection_leakage_test(cv_unpurged, X, y, NT, 3, 0)["status"] == "passed"
    assert any("overlapping labels" in s for s in sl.CANNOT_DETECT)


def test_the_repos_own_stability_selector_clean_passes_and_whole_sample_variant_is_detected():
    from src.ml.featsel import stability_selection

    def mk(end):
        def pipe(X, y, n):
            e = n if end == "train" else len(X)
            r = stability_selection(pd.DataFrame(X[:e], columns=[f"f{i}" for i in range(X.shape[1])]), pd.Series(y[:e]), np.arange(e), selector="lasso", top_k=3, block_days=5, subsamples=20, seed=3)
            return {"selected": r["chosen"], "settings": {"freq": r["frequencies"], "mu": X[:n].mean(0)}}
        return pipe
    for kind, want in (("train", "passed"), ("whole", "leak_detected")):
        got = {sl.selection_leakage_test(mk(kind), *P.make_data(np.random.default_rng(r), N), NT, 3, r)["status"] for r in range(8)}
        assert got == {want}, (kind, got)


# ---- structural FitLedger audit
def _audit(p, seed=0):
    X, y = P.make_data(np.random.default_rng(seed), N)
    return sl.structural_leakage_audit(p, X, y, NT), X, y


def test_structural_controls_clean_passes_and_leaky_is_detected():
    assert _audit(sl.structural_clean)[0]["status"] == "passed"
    r = _audit(sl.structural_leaky)[0]
    assert r["status"] == "leak_detected" and len(r["violations"]) == 2


def test_pipeline_that_never_records_a_fit_is_inconclusive_not_passed():
    X, y = P.make_data(np.random.default_rng(0), N)
    assert sl.structural_leakage_audit(lambda l, n: {"mu": X.mean(0)}, X, y, NT)["status"] == "inconclusive"
    assert sl.structural_leakage_audit(lambda l, n: {"x": 1}, X, y, NT)["status"] == "inconclusive"


def test_wrapper_that_widens_the_rows_is_seen_and_boolean_masks_and_bad_indices_are_handled():
    assert _audit(lambda l, n: l.fit("a", lambda A, b: A.mean(0), np.arange(l.n)))[0]["status"] == "leak_detected"
    assert _audit(lambda l, n: l.fit("a", lambda A, b: A.mean(0), np.ones(l.n, bool)))[0]["status"] == "leak_detected"
    assert _audit(lambda l, n: l.fit("a", lambda A, b: A.mean(0), np.arange(n)[::-1]))[0]["status"] == "passed"
    for bad in ([0.0, 1.0], [], [-1], [10 ** 6]):
        with pytest.raises(sl.InferenceError):
            _audit(lambda l, n, b=bad: l.fit("a", lambda A, y: 1, b))


def test_partial_bypass_of_the_ledger_reads_passed_documented_limit():
    """One honest ledger fit plus a whole-sample fit made outside the ledger (closure over X, ledger._X, or a fit function closing over X): status 'passed'. The docs list 'data read by any route other than the ledger'."""
    X, y = P.make_data(np.random.default_rng(0), N)
    outside = [lambda l, n: (l.standardize(np.arange(n)), X.mean(0)), lambda l, n: (l.standardize(np.arange(n)), l._X.mean(0)),
               lambda l, n: l.fit("f", lambda A, b: X.std(0), np.arange(n))]
    for p in outside:
        assert sl.structural_leakage_audit(p, X, y, NT)["status"] == "passed"
    r = sl.structural_leakage_audit(outside[0], X, y, NT)
    assert any("route other than the ledger" in s for s in r["cannot_detect"])


@pytest.mark.xfail(strict=True, reason="D15 (round 2): ledger.transform is exempt from the audit ('a transform does not learn') but hands the caller's function ANY rows, so a whole-sample FIT declared as a transform (mean/sd over all n rows) is not recorded as a fit and the audit says 'passed' (docs: 'A whole-sample fit ... is detected with certainty')")
def test_pin_whole_sample_fit_smuggled_through_transform_is_detected():
    def smuggle(l, n):
        l.standardize(np.arange(n))
        return l.transform("scaler", lambda A: (A.mean(0), A.std(0)), np.arange(l.n))
    assert _audit(smuggle)[0]["status"] != "passed"


# ---- registry / card honesty
def test_registry_and_result_carry_every_documented_blind_spot():
    e = reg.REGISTRY["selection_leakage_test"]
    text = " ".join(e["failure_modes"] + [e["invalid_regimes"]])
    for key in ("invariant to every transformation", "look-ahead inside the training window", "overlapping labels", "future prices", "route other than the ledger"):
        assert key in text, key
    r = sl.selection_leakage_test(P.clean_train_only_fit, *P.make_data(np.random.default_rng(1), N), NT, 3, 0)
    assert r["passed"] and len(r["cannot_detect"]) == len(sl.CANNOT_DETECT) == 5
    assert "not proof" in r["reason"]
