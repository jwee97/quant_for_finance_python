"""Independent verification (Wave 3u) of P28.3.08 (front door) and P28.8.01 (registry): fresh equivalence checks with the verifier's own seeds (statsmodels as an ORACLE only), badge honesty, and the literal gaps.
Synthetic data only; no network. Seeds 92_100_000+."""
from __future__ import annotations

import numpy as np
import pytest

from src.stats import inference as si
from src.validation import assumption_registry as reg
from src.validation import sequential as sq
from src.validation import testing_frontdoor as tf
from src.validation.dm_tests import InferenceError


def _p(seed, n=60):
    rng = np.random.default_rng(seed)
    p = rng.uniform(size=n)
    p[: n // 4] = rng.beta(0.2, 8, n // 4)
    p[5] = p[6] = p[7]                                                # ties
    return np.round(p, 6)


@pytest.mark.parametrize("method,sm", [("bonferroni", "bonferroni"), ("holm", "holm"), ("hochberg", "simes-hochberg"), ("bh", "fdr_bh"), ("by", "fdr_by")])
def test_front_door_equals_old_entry_and_statsmodels_oracle_on_fresh_inputs(method, sm):
    from statsmodels.stats.multitest import multipletests
    for i in range(60):
        p = _p(92_100_000 + i, n=int(np.random.default_rng(i).integers(10, 120)))
        r = tf.multiple_testing(method, p=p, alpha=0.05)
        old = np.asarray(si.p_adjust(p, method))
        assert np.array_equal(np.asarray(r.adjusted_p), old) and list(r.rejected) == list(old <= 0.05)           # identical to the old entry point
        rej, adj, *_ = multipletests(p, alpha=0.05, method=sm)                                                      # oracle, never the production path
        assert np.allclose(np.asarray(r.adjusted_p), adj, atol=1e-12) and list(r.rejected) == list(adj <= 0.05)


def test_e_value_procedures_equal_their_old_entry_points_on_fresh_inputs():
    for i in range(40):
        e = np.random.default_rng(92_100_100 + i).exponential(1.0, 40) * np.where(np.arange(40) < 8, 12.0, 1.0)
        for m, fn in (("e_bh", sq.e_bh), ("e_bonferroni", sq.e_bonferroni), ("e_lond", sq.e_lond), ("online_e_bh", sq.online_e_bh)):
            r = tf.multiple_testing(m, e=e, alpha=0.1)
            old = fn(e, 0.1)
            assert list(r.rejected) == [bool(x) for x in old["rejected"]] and r.n_rejected == int(old["n_rejected"])


def test_every_output_of_every_method_states_a_nonempty_dependence_assumption_and_a_named_delegate():
    p, e = _p(92_100_200), np.random.default_rng(92_100_201).exponential(1.0, 30)
    R = np.random.default_rng(92_100_202).standard_normal((120, 4))
    for m in tf.METHODS:
        spec = tf.SPECS[m]
        kw = {"p": p} if spec["input"] == "p" else {"e": e} if spec["input"] == "e" else {"returns": R, "n_boot": 100, "seed": 1} if spec["input"] == "returns" else {"selection": [True, False, True]}
        out = tf.multiple_testing(m, alpha=0.1, **kw).as_dict()
        assert out["dependence_assumption"].strip() and out["delegated_to"].strip() and out["error_rate"].strip() and out["invalid_regimes"].strip(), m
    assert tf.SPECS["bh"]["dependence"].lower().startswith("independence") and "PRDS" in tf.SPECS["bh"]["dependence"]
    assert tf.SPECS["by"]["dependence"] == "arbitrary" and tf.SPECS["e_bh"]["dependence"] == "arbitrary"


@pytest.mark.xfail(strict=True, reason="LITERAL CRITERION GAP (P28.3.08, Wave 3u): the row unifies 'knockoff selections' and says no new code duplicates procedures, delegating to EXISTING implementations. No knockoff implementation exists "
                                       "(P28.3.03 to P28.3.05 Not started): knockoff_selection delegates to nothing and accepts any caller-supplied boolean vector as a 'selection' with an FDR claim; with design omitted it even records design='unstated'.")
def test_knockoff_selection_delegates_to_an_existing_implementation():
    spec = tf.SPECS["knockoff_selection"]
    assert not spec["delegate"].startswith("caller-supplied")


@pytest.mark.xfail(strict=True, reason="BADGE DISHONESTY (P28.8.01, Wave 3u): the registry labels the pass-through mt_knockoff_selection 'theorem' (and says 'FDR control') although nothing in the repository builds knockoffs: the theorem applies "
                                       "to a filter that is not implemented, and there is no empirical observation ('None: pass-through only').")
def test_a_pass_through_with_no_implementation_is_not_badged_theorem():
    e = {m["method_id"]: m for m in reg.catalogue()["methods"]}["mt_knockoff_selection"]
    assert e["evidence_class"] != "theorem"


@pytest.mark.xfail(strict=True, reason="INCONSISTENT BADGE (P28.8.01, Wave 3u): the registry entry of model_confidence_set has evidence_class 'theorem', while the /api/inference/mcs route and the card say 'asymptotic only; finite-sample size is "
                                       "below nominal'. A registry consumer (API catalogue) is told 'theorem' for a procedure measured below its nominal size in a Monte Carlo grid (T_max m=2 n=100: 0.8875, Wilson 0.877-0.897, 4000 reps).")
def test_the_registry_badge_of_the_mcs_agrees_with_the_route_badge():
    e = {m["method_id"]: m for m in reg.catalogue()["methods"]}["model_confidence_set"]
    assert e["evidence_class"] != "theorem"


def test_every_entry_has_the_four_fields_a_valid_badge_and_the_registered_set_matches_the_implemented_s28_methods():
    ms = reg.catalogue()["methods"]
    assert len(ms) >= 24
    for m in ms:
        for f in ("theorem_guarantee", "conditions", "empirical_observation", "failure_modes"):
            assert m.get(f), (m["method_id"], f)
        assert m["evidence_class"] in ("theorem", "simulation", "empirical")
    ids = {m["method_id"] for m in ms}
    for need in ("diebold_mariano", "clark_west", "giacomini_white", "model_confidence_set", "dependent_bootstrap", "selection_leakage_test", "simulation_harness", "inference_report"):
        assert need in ids


def test_literal_gap_most_s28_rows_have_no_method_so_every_s28_method_cannot_be_registered_FACT():
    import csv
    import pathlib
    rows = [r for r in csv.DictReader(open(pathlib.Path(__file__).resolve().parents[1] / "tracking" / "phase_ii_requirements.csv")) if r["id"].startswith("P28.")]
    not_started = [r["id"] for r in rows if r["status"] == "Not started"]
    assert len(rows) == 34 and len(not_started) == 24                         # the criterion 'every S28 method has an entry' cannot be met while these methods do not exist


def test_front_door_refuses_hostile_inputs_with_a_typed_error():
    for kw in ({"method": "bh", "p": [0.1, float("nan")]}, {"method": "bh", "p": [1.5]}, {"method": "bh", "p": [True, False]}, {"method": "bh", "p": []}, {"method": "bh", "p": [0.1], "alpha": 1.0},
               {"method": "bh", "p": [0.1], "e": [2.0]}, {"method": "e_bh", "e": [-1.0]}, {"method": "nope", "p": [0.1]}, {"method": "bh", "p": ["0.1"]}, {"method": "bh", "p": [[0.1]]}, {"method": "bh", "p": [10**400]},
               {"method": "storey", "p": [0.1] * 30, "lam": 1.0}, {"method": "knockoff_selection", "selection": [1, 0]}):
        with pytest.raises(InferenceError):
            tf.multiple_testing(**kw)
