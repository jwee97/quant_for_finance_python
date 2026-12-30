"""Independent verification (Wave 3t) of P28.3.08 (multiple-testing front door) and P28.8.01 (assumption-and-guarantee registry), judged against the LITERAL acceptance criteria. Synthetic data, own seeds, no network.

P28.3.08 criteria: (a) the same inputs through the old and the new entry points give identical adjusted p-values / rejections; (b) every output states its dependence assumption (BH: independence/PRDS, BY: arbitrary,
e-BH: arbitrary); (c) no new statistical code duplicates existing procedures. P28.8.01 criteria: every S28 method has an entry with theorem_guarantee, conditions, empirical_observation, failure_modes; a test fails if a
registered method lacks an entry; the UI shows theorem / simulation / empirical badges.
"""
from __future__ import annotations

import ast
import csv
import pathlib

import numpy as np
import pytest
from statsmodels.stats.multitest import multipletests

from src.stats import inference as si
from src.validation import assumption_registry as reg
from src.validation import sequential as sq
from src.validation import testing_frontdoor as tf
from src.validation.dm_tests import InferenceError

ROOT = pathlib.Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------------------------------- P28.3.08 (a) old vs new, against an INDEPENDENT oracle (statsmodels + hand-coded step-up)
def _stepup(p, alpha, scale=1.0):
    """Hand-coded Benjamini-Hochberg style step-up: reject the k smallest p-values for the largest k with p_(k) <= k alpha / (m scale)."""
    m = len(p)
    o = np.argsort(p, kind="stable")
    ok = p[o] <= (np.arange(1, m + 1) * alpha) / (m * scale)
    k = int(np.nonzero(ok)[0].max()) + 1 if ok.any() else 0
    rej = np.zeros(m, bool)
    rej[o[:k]] = True
    return rej


def _stepdown_holm(p, alpha):
    m = len(p)
    o = np.argsort(p, kind="stable")
    rej = np.zeros(m, bool)
    for i, j in enumerate(o):
        if p[j] <= alpha / (m - i):
            rej[j] = True
        else:
            break
    return rej


SM = {"bonferroni": "bonferroni", "holm": "holm", "hochberg": "simes-hochberg", "bh": "fdr_bh", "by": "fdr_by"}


@pytest.mark.parametrize("method", list(SM))
def test_front_door_equals_old_entry_point_and_statsmodels_over_400_random_inputs_including_ties_and_edges(method):
    rng = np.random.default_rng(81_000_001)
    for i in range(400):
        m = int(rng.integers(1, 60))
        p = rng.uniform(size=m) ** rng.choice([1, 2, 4])
        if i % 5 == 0:
            p = np.round(p, 2)                                         # many ties
        if i % 17 == 0 and m > 2:
            p[:2] = [0.0, 1.0]                                         # boundary values
        alpha = float(rng.choice([0.01, 0.05, 0.1]))
        new = tf.multiple_testing(method, p=p.tolist(), alpha=alpha)
        old = si.p_adjust(p, method)
        assert np.array_equal(np.asarray(new.adjusted_p), old)         # identical, not approximately equal
        assert np.array_equal(np.asarray(new.rejected), old <= alpha)
        ref_rej, ref_adj, _, _ = multipletests(p, alpha=alpha, method=SM[method])
        np.testing.assert_allclose(new.adjusted_p, ref_adj, rtol=1e-12, atol=1e-15)
        assert list(new.rejected) == list(ref_rej)


def test_rejection_sets_equal_hand_coded_step_procedures():
    rng = np.random.default_rng(81_000_002)
    for _ in range(300):
        m = int(rng.integers(2, 40))
        p = rng.uniform(size=m) ** 3
        a = 0.05
        assert np.array_equal(tf.multiple_testing("bh", p=p.tolist(), alpha=a).rejected, _stepup(p, a))
        assert np.array_equal(tf.multiple_testing("by", p=p.tolist(), alpha=a).rejected, _stepup(p, a, float((1.0 / np.arange(1, m + 1)).sum())))
        assert np.array_equal(tf.multiple_testing("holm", p=p.tolist(), alpha=a).rejected, _stepdown_holm(p, a))


def test_storey_equals_old_entry_and_a_hand_coded_q_value_with_the_documented_pi0_rule():
    rng = np.random.default_rng(81_000_003)
    for lam in (None, 0.5):
        p = np.concatenate([rng.uniform(size=300), rng.beta(0.3, 6, size=60)])
        new = tf.multiple_testing("storey", p=p.tolist(), alpha=0.1, **({} if lam is None else {"lam": lam}))
        old = si.storey_qvalues(p, lam)
        assert np.array_equal(new.adjusted_p, old["qvalues"]) and new.extras["pi0"] == old["pi0"]
        m = len(p)
        grid = np.arange(0.05, 0.96, 0.05)
        pi0 = float(np.clip(np.median([(p > g).mean() / (1 - g) for g in grid][-6:]) if lam is None else (p > lam).mean() / (1 - lam), 1.0 / m, 1.0))   # the rule stated in the docstring
        o = np.argsort(p)
        q = pi0 * m * p[o] / np.arange(1, m + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        ref = np.empty(m)
        ref[o] = np.minimum(q, 1.0)
        np.testing.assert_allclose(new.adjusted_p, ref, rtol=1e-12)


def test_e_value_procedures_equal_their_delegates_and_hand_coded_rules():
    rng = np.random.default_rng(81_000_004)
    for _ in range(200):
        m = int(rng.integers(2, 50))
        e = np.exp(rng.normal(0.0, 2.0, m) + rng.choice([0.0, 2.0], m))
        a = 0.1
        r = tf.multiple_testing("e_bh", e=e.tolist(), alpha=a)
        assert np.array_equal(r.rejected, sq.e_bh(e, a)["rejected"])
        o = np.argsort(-e)
        ks = [k for k in range(1, m + 1) if e[o][k - 1] >= m / (a * k)]
        kstar = max(ks) if ks else 0
        assert r.n_rejected == kstar and set(np.nonzero(r.rejected)[0]) == set(o[:kstar].tolist())
        assert np.array_equal(tf.multiple_testing("e_bonferroni", e=e.tolist(), alpha=a).rejected, e >= m / a)
        assert np.array_equal(tf.multiple_testing("e_lond", e=e.tolist(), alpha=a).rejected, sq.e_lond(e, a)["rejected"])
        assert np.array_equal(tf.multiple_testing("online_e_bh", e=e.tolist(), alpha=a).rejected, sq.online_e_bh(e, a)["rejected"])


def test_p_value_online_procedures_and_romano_wolf_equal_their_delegates():
    rng = np.random.default_rng(81_000_005)
    p = np.concatenate([rng.beta(0.2, 8, 30), rng.uniform(size=120)])
    rng.shuffle(p)
    assert np.array_equal(tf.multiple_testing("lord_plus_plus", p=p.tolist(), alpha=0.1).rejected, sq.lord_plus_plus(p, 0.1)["rejected"])
    assert np.array_equal(tf.multiple_testing("saffron", p=p.tolist(), alpha=0.1).rejected, sq.saffron(p, 0.1)["rejected"])
    R = rng.standard_normal((200, 6)) * 0.01
    R[:, 0] += 0.004
    new = tf.multiple_testing("romano_wolf", returns=R.tolist(), alpha=0.1, n_boot=200, seed=5)
    old = si.romano_wolf(R, n_boot=200, seed=5)
    assert np.array_equal(new.adjusted_p, old["p_romano_wolf"].to_numpy())


# ------------------------------------------------------------------------------------------- P28.3.08 (b) dependence assumption stated, and the three the criterion names
def test_every_output_states_a_dependence_assumption_and_the_three_named_ones_are_right():
    p = [0.001, 0.02, 0.3, 0.8]
    e = [30.0, 2.0, 0.5, 1.0]
    for m in tf.METHODS:
        if m in ("bonferroni", "holm", "hochberg", "bh", "by", "storey", "lord_plus_plus", "saffron"):
            r = tf.multiple_testing(m, p=p)
        elif m in ("e_bh", "e_bonferroni", "e_lond", "online_e_bh"):
            r = tf.multiple_testing(m, e=e)
        elif m == "romano_wolf":
            r = tf.multiple_testing(m, returns=(np.random.default_rng(1).standard_normal((40, 3))).tolist(), n_boot=100, seed=1)
        else:
            r = tf.multiple_testing(m, selection=[True, False, False, False], design="other")
        d = r.as_dict()
        assert isinstance(d["dependence_assumption"], str) and len(d["dependence_assumption"]) > 8 and d["error_rate"] and d["delegated_to"] and d["valid_regimes"] and d["invalid_regimes"], m
    bh = tf.multiple_testing("bh", p=p).dependence_assumption.lower()
    assert "independence" in bh and "prds" in bh
    assert "arbitrary" in tf.multiple_testing("by", p=p).dependence_assumption.lower()
    assert "arbitrary" in tf.multiple_testing("e_bh", e=e).dependence_assumption.lower()


def test_the_dependence_labels_are_true_by_simulation_by_controls_fdr_under_arbitrary_and_negative_dependence_bh_is_not_claimed_there():
    """BY: FDR <= alpha m0/m under ARBITRARY dependence (checked at equicorrelation +0.6 and at the most negative equicorrelation -1/(m-1)); e-BH with a valid calibrator likewise; BH is claimed only for PRDS."""
    rng = np.random.default_rng(81_000_006)
    m, m0, R, a = 20, 14, 1500, 0.1
    from scipy.stats import norm
    fdp = {"by": {}, "e_bh": {}, "bh": {}}
    for rho in (0.6, -1.0 / (m - 1)):
        C = np.full((m, m), rho) + (1 - rho) * np.eye(m)
        Lc = np.linalg.cholesky(C + 1e-12 * np.eye(m))
        acc = {k: 0.0 for k in fdp}
        for _ in range(R):
            z = Lc @ rng.standard_normal(m) + np.r_[np.zeros(m0), np.full(m - m0, 3.0)]
            p = norm.sf(z)
            e = 0.5 * np.maximum(p, 1e-300) ** (-0.5)                            # a valid p-to-e calibrator (kappa = 1/2): E[e] <= 1 under a uniform null
            for k, rej in (("by", tf.multiple_testing("by", p=p.tolist(), alpha=a).rejected), ("bh", tf.multiple_testing("bh", p=p.tolist(), alpha=a).rejected), ("e_bh", tf.multiple_testing("e_bh", e=e.tolist(), alpha=a).rejected)):
                rej = np.asarray(rej)
                acc[k] += (rej[:m0].sum() / max(rej.sum(), 1))
        for k in fdp:
            fdp[k][rho] = acc[k] / R
    for rho in fdp["by"]:
        se = 0.01
        assert fdp["by"][rho] <= a * m0 / m + 2 * se and fdp["e_bh"][rho] <= a * m0 / m + 2 * se, (rho, fdp)
    assert fdp["bh"][0.6] <= a * m0 / m + 0.02                                    # BH under PRDS (positive equicorrelation): controlled


# ------------------------------------------------------------------------------------------- P28.3.08 (c) no duplicated statistical code
def test_the_front_door_has_no_loops_sorting_or_accumulation_of_its_own():
    src = (ROOT / "src" / "validation" / "testing_frontdoor.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    bad_calls = {"argsort", "sort", "cumsum", "accumulate", "cumprod", "minimum.accumulate", "maximum.accumulate", "searchsorted", "quantile", "percentile", "median"}
    seen = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in bad_calls:
                seen.add(name)
        if isinstance(node, (ast.For, ast.While)):
            seen.add("loop")
    assert not seen, f"statistical code found in the front door: {sorted(seen)}"
    for delegate in ("si.p_adjust", "si.storey_qvalues", "si.romano_wolf", "sq.e_bh", "sq.lord_plus_plus"):
        assert delegate in src or delegate.split(".")[1] in src


def test_knockoff_selection_is_a_pass_through_and_the_row_text_wants_knockoff_selections_unified():
    """FACT recorded for the verdict: the row text unifies 'knockoff selections ... delegating to existing implementations'; no knockoff implementation exists (P28.3.03 Not started), so the front door only labels a selection
    computed elsewhere. It cannot check that the selection was built by a valid knockoff filter."""
    r = tf.multiple_testing("knockoff_selection", selection=[True, False, True], q=0.1, design="fixed_x_n_ge_2p")
    assert r.delegated_to.startswith("caller-supplied") and any("cannot verify" in n for n in r.notes)
    rows = {x["id"]: x for x in csv.DictReader(open(ROOT / "tracking" / "phase_ii_requirements.csv", encoding="utf-8"))}
    assert rows["P28.3.03"]["status"] == "Not started" and rows["P28.3.04"]["status"] == "Not started"


def test_front_door_refusals_are_typed_for_hostile_inputs():
    for kw in ({"method": "bh", "p": [0.1, float("nan")]}, {"method": "bh", "p": [0.1, 1.5]}, {"method": "bh", "p": []}, {"method": "bh", "p": [True, False]}, {"method": "bh", "p": ["0.1"]}, {"method": "bh", "p": [[0.1]]},
               {"method": "bh", "p": [0.1], "e": [1.0]}, {"method": "bh", "p": [0.1], "alpha": 1.0}, {"method": "bh", "p": [0.1], "alpha": True}, {"method": "bh", "p": [0.1], "alpha": 0.0}, {"method": "bh", "p": [0.1], "foo": 1},
               {"method": "e_bh", "e": [-1.0]}, {"method": "e_bh", "e": [float("inf")]}, {"method": "storey", "p": [0.1, 0.2], "lam": 1.0}, {"method": "storey", "p": [0.1, 0.2], "lam": float("nan")},
               {"method": "romano_wolf", "returns": [[1.0, 2.0]] * 5, "seed": 1}, {"method": "romano_wolf", "returns": [[1.0, 2.0]] * 40, "seed": True}, {"method": "knockoff_selection", "selection": [1, 0]}, {"method": "nope", "p": [0.1]}):
        with pytest.raises(InferenceError):
            tf.multiple_testing(**kw)
    r = tf.multiple_testing("bh", p=np.array([np.float32(0.01), 0.5]).tolist())
    assert r.n_tests == 2
    assert tf.multiple_testing("bh", p=[0.04]).adjusted_p == [0.04]                # one test: adjusted = raw


# ------------------------------------------------------------------------------------------- P28.8.01 registry
S28_IMPLEMENTED = ("Implemented — unverified", "Verified", "Existing — verified", "Existing — unverified")


def test_every_entry_has_the_four_required_fields_nonempty_and_a_valid_evidence_class():
    for mid, e in reg.REGISTRY.items():
        for f in ("theorem_guarantee", "conditions", "empirical_observation", "failure_modes"):
            assert e.get(f), (mid, f)
        assert isinstance(e["conditions"], list) and isinstance(e["failure_modes"], list) and all(isinstance(s, str) and s for s in e["conditions"] + e["failure_modes"]), mid
        assert e["evidence_class"] in reg.EVIDENCE_CLASSES, mid
    assert set(reg.EVIDENCE_CLASSES) == {"theorem", "simulation", "empirical"}


def test_registered_methods_cover_every_method_the_s28_implementation_files_export():
    """Independent discovery of the S28 methods: the public statistical entry points of the Phase II inference modules. Each must map to an entry (a name list kept HERE, not read from the registry)."""
    expected = {"diebold_mariano", "harvey_leybourne_newbold", "clark_west", "giacomini_white", "model_confidence_set", "dependent_bootstrap", "politis_white_block_length", "panel_interval", "inference_report",
                "selection_leakage_test", "simulation_harness", "ljung_box_guard"} | {f"mt_{m}" for m in tf.METHODS}
    assert expected <= set(reg.REGISTRY), sorted(expected - set(reg.REGISTRY))


def test_a_method_without_an_entry_raises_and_an_implemented_s28_row_without_coverage_would_fail_the_guard():
    with pytest.raises(KeyError):
        reg.entry("nonexistent_method")
    rows = {x["id"]: x for x in csv.DictReader(open(ROOT / "tracking" / "phase_ii_requirements.csv", encoding="utf-8"))}
    impl = {k for k, r in rows.items() if k.startswith(("P28.", "P26.00.04")) and r["status"] in S28_IMPLEMENTED}
    assert impl <= set(reg.ROW_COVERAGE), sorted(impl - set(reg.ROW_COVERAGE))
    # the guard in tests/test_inference_wave3d.py is data-driven: simulate a row that becomes implemented and is not covered
    fake = dict(rows)
    fake["P28.9.99"] = {"status": "Implemented — unverified"}
    assert {k for k, r in fake.items() if k.startswith("P28.") and r["status"] in S28_IMPLEMENTED} - set(reg.ROW_COVERAGE) == {"P28.9.99"}


@pytest.mark.xfail(strict=True, reason="LITERAL CRITERION GAP (P28.8.01): 'every S28 method has an entry'. 24 of the 36 S28 rows are Not started (knockoffs, debiased lasso, PAC-Bayes, bandits, robust regression, Shapley, ...): their methods do not exist, so the "
                                       "registry is complete only for the IMPLEMENTED methods; the guard test enforces 'an implemented row has an entry' going forward, not 'every S28 method has an entry' today. Flips when every S28 row is implemented and covered.")
def test_literal_every_s28_row_is_covered_by_the_registry():
    rows = {x["id"]: x for x in csv.DictReader(open(ROOT / "tracking" / "phase_ii_requirements.csv", encoding="utf-8"))}
    s28 = {k for k, r in rows.items() if k.startswith("P28.") and not r["status"].startswith("Excluded")}
    assert s28 <= set(reg.ROW_COVERAGE)


@pytest.mark.xfail(strict=True, reason="DEFECT (P28.8.01, documentation accuracy, found Wave 3t): the registry entry panel_interval still says 'the two-way variance can be negative in small panels (truncated at zero)'. Since Wave 3e a negative two-way "
                                       "estimate falls back to the larger one-way variance and is flagged (variance_adjustment); the registry text describes behaviour that no longer exists and omits the fallback.")
def test_registry_failure_modes_describe_the_current_two_way_behaviour():
    fm = " ".join(reg.REGISTRY["panel_interval"]["failure_modes"]).lower()
    assert "truncated at zero" not in fm and "fallback" in fm


@pytest.mark.xfail(strict=True, reason="DEFECT (P28.8.01, documentation accuracy, found Wave 3t): the inference_report entry says the builder 'checks presence and completeness, not that the stated lag was the one used' and that an i.i.d. interval 'needs "
                                       "a stated reason'. Since Wave 3e it validates every field strictly and an i.i.d. stamp needs a Ljung-Box p-value; the entry understates what is enforced and omits its remaining limitation (the p-value is an attestation).")
def test_registry_inference_report_entry_matches_the_current_validation():
    t = " ".join(reg.REGISTRY["inference_report"]["conditions"] + reg.REGISTRY["inference_report"]["failure_modes"]).lower()
    assert "ljung" in t or "autocorrelation" in t


def test_the_ui_source_renders_the_three_badge_classes_and_the_registry_route_carries_them():
    js = (ROOT / "src" / "webapp" / "static" / "inference_foundations.js").read_text(encoding="utf-8")
    assert 'theorem: "theorem"' in js and 'simulation: "simulation"' in js and 'empirical: "empirical"' in js and 'dataset.role="inference-badge"' in js.replace(" ", "")
    classes = {e["evidence_class"] for e in reg.catalogue()["methods"]}
    assert classes <= set(reg.EVIDENCE_CLASSES) and {"theorem", "simulation"} <= classes
    assert "empirical" not in classes           # FACT: no entry is empirical (no real-data evidence exists): the third badge class is renderable but unused
