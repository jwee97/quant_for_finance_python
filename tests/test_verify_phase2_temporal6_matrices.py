"""INDEPENDENT VERIFICATION round 6 (P25.06.01): re-pins of the retired round-4/5 matrices under the NEW premise (a policy-gated node with no tier takes the explicit exploratory status).
The retired tests (tests/retired_temporal5.txt) asserted that a gated trainer with no tier is 'run_unclaimed'; everything else they asserted is still required, so it is asserted here against an oracle written
independently of the code. Synthetic data; real stored benchmark records on temp roots; no network."""
from __future__ import annotations

import pytest

from src.experiment import inheritance as inh
from src.experiment import run_manifest as mf
from src.experiment.verdict import EnvironmentRestrictions, judge, judge_benchmarked, verify_verdict_seal
from src.ml.deep import integrity
from tests.phase2_v3_helpers import ENF, FLAG, PERM, real_record

VARIED = "3fa81c07d2e94b6e5a10c9f2b87d4e63a1f05c92e7b84d3016fa29cb58e07d41"
RAWENV = {"unset": None, "enforce": "enforce", "flag": "flag", "ENFORCE": "ENFORCE", "empty": "", "off": "off", "space": " enforce"}
FIELDS = {"intrinsic_eligibility", "requested_tier", "effective_runtime_policy", "environment_restrictions", "final_verdict"}


def h(c):
    return "artifact-v1:" + c * 64


def env_of(raw):
    return EnvironmentRestrictions.from_environ({} if raw is None else {"QUANT_BENCHMARK_GATE": raw})


def facts(raw):
    """Documented rule, written independently: unset -> default enforce (both tiers); exactly 'enforce' -> floor (formal only); exactly 'flag' -> exploratory only; anything else -> invalid (nothing)."""
    if raw is None:
        return "enforce", True, True
    if raw == "enforce":
        return "enforce", False, True
    if raw == "flag":
        return "flag", True, False
    return "invalid", False, False


def oracle_gated(raw, lineage, requested):
    mode, exp_ok, formal_ok = facts(raw)
    if mode == "invalid":
        return "refused"
    req = requested or "exploratory"
    if req == "formal" and (lineage == "exploratory" or not formal_ok):
        return "refused"
    weakest = min([t for t in (req, lineage) if t], key=lambda t: {"exploratory": 1, "formal": 2}[t])
    if weakest == "exploratory":
        return "run_exploratory" if exp_ok else "refused"
    return "run_formal" if formal_ok else "refused"


def oracle_claim_ungated(raw, lineage, requested):
    mode, exp_ok, formal_ok = facts(raw)
    if mode == "invalid":
        return "refused"
    if requested is None and lineage is None:
        return "run_unclaimed"
    if requested == "formal" and (lineage == "exploratory" or not formal_ok):
        return "refused"
    if requested == "exploratory" and not exp_ok:
        return "refused"
    weakest = min([t for t in (requested, lineage) if t], key=lambda t: {"exploratory": 1, "formal": 2}[t])
    if weakest == "exploratory":
        return "run_exploratory" if exp_ok else "refused"
    return "run_formal" if formal_ok else "refused"


def oracle_neutral(raw, lineage):
    mode, exp_ok, formal_ok = facts(raw)
    if lineage is None:
        return "run_unclaimed"
    if mode == "invalid":
        return "refused"
    if lineage == "exploratory":
        return "run_exploratory" if exp_ok else "refused"
    return "run_formal" if formal_ok else "refused"


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("QUANT_LAB_INTEGRITY_KEY", VARIED)
    integrity._cache.clear()


@pytest.fixture(scope="module")
def REC():
    root, ident, _ = real_record()
    return root, ident


def lineages(REC):
    root, ident = REC
    _, raw = judge("snap", "data.snapshot", [], h("0"), None, env=PERM)
    _, fe = judge_benchmarked("fe", "forecast.ml_neural", [raw], h("1"), "exploratory", env=PERM)
    _, ff = judge_benchmarked("ff", "forecast.ml_neural", [raw], h("2"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=PERM)
    assert fe.label.tier == "exploratory" and ff.label.tier == "formal"
    return {None: [raw], "exploratory": [fe], "formal": [ff]}


@pytest.mark.parametrize("envname", sorted(RAWENV))
@pytest.mark.parametrize("lineage", [None, "exploratory", "formal"])
@pytest.mark.parametrize("requested", [None, "exploratory", "formal"])
def test_gated_node_matrix_matches_an_independent_oracle_with_no_tier_meaning_exploratory(REC, envname, lineage, requested):
    root, ident = REC
    raw = RAWENV[envname]
    env = env_of(raw)
    assert (env.effective_mode, env.exploratory_available, env.formal_available) == facts(raw)
    v, a = judge_benchmarked("n", "forecast.ml_neural", lineages(REC)[lineage], h("c"), requested, benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=env)
    assert v.final_verdict == oracle_gated(raw, lineage, requested), (envname, lineage, requested, v.reasons)
    assert (a is None) == v.refused
    if a is not None:
        assert a.label.tier == {"run_formal": "formal", "run_exploratory": "exploratory"}[v.final_verdict]
        if v.final_verdict == "run_exploratory":
            assert "n" in a.label.taint and v.seal is None
        else:
            assert verify_verdict_seal(v)
    assert v.seal is None or v.final_verdict == "run_formal"


@pytest.mark.parametrize("envname", sorted(RAWENV))
@pytest.mark.parametrize("lineage", [None, "exploratory", "formal"])
@pytest.mark.parametrize("requested", [None, "exploratory", "formal"])
def test_ungated_claim_bearing_node_matrix_matches_an_independent_oracle(REC, envname, lineage, requested):
    raw = RAWENV[envname]
    env = env_of(raw)
    v, a = judge("n", "portfolio.construct", lineages(REC)[lineage], h("c"), requested, env=env)
    assert v.final_verdict == oracle_claim_ungated(raw, lineage, requested), (envname, lineage, requested, v.reasons)
    assert (a is None) == v.refused
    if a is not None:
        assert a.label.tier == {"run_formal": "formal", "run_exploratory": "exploratory", "run_unclaimed": "unclaimed"}[v.final_verdict]
        assert (inh.UNTIERED_FLAG in a.label.data_flags) == (v.final_verdict == "run_unclaimed")


@pytest.mark.parametrize("envname", sorted(RAWENV))
@pytest.mark.parametrize("lineage", [None, "exploratory", "formal"])
def test_neutral_and_raw_node_matrix_matches_an_independent_oracle(REC, envname, lineage):
    raw = RAWENV[envname]
    env = env_of(raw)
    for comp in ("features.build", "adapter.artifact_from_report", "risk.historical"):
        v, a = judge("n", comp, lineages(REC)[lineage], h("n"), None, env=env)
        assert v.final_verdict == oracle_neutral(raw, lineage), (envname, lineage, comp, v.reasons)
        assert (a is None) == v.refused
    v, a = judge("s", "data.snapshot", [], h("s"), None, env=env)
    assert v.final_verdict == "run_unclaimed" and a.label.tier == "unclaimed"


@pytest.mark.parametrize("env,mode,final", [(PERM, "formal", "run_formal"), (PERM, "exploratory", "run_exploratory"), (ENF, "formal", "run_formal"), (ENF, "exploratory", "refused"),
                                            (FLAG, "formal", "refused"), (FLAG, "exploratory", "run_exploratory"), (env_of("bogus"), "formal", "refused"), (env_of("bogus"), "exploratory", "refused"),
                                            (PERM, None, "run_exploratory"), (ENF, None, "refused"), (FLAG, None, "run_exploratory"), (env_of("bogus"), None, "refused")])
def test_fields_are_separate_and_the_environment_matrix_is_as_documented_for_a_gated_node(REC, env, mode, final):
    root, ident = REC
    v, art = judge_benchmarked("fc", "forecast.ml_neural", [], h("c"), mode, benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=env)
    d = v.as_dict()
    assert FIELDS <= set(d) and d["final_verdict"] == final, (env.raw, mode, d["reasons"])
    assert (art is None) == (final == "refused")
    assert d["requested_tier"] == (mode or "exploratory") and d["environment_restrictions"]["effective_mode"] == env.effective_mode
    if env.effective_mode != "invalid":
        assert d["intrinsic_eligibility"] == "formal_eligible"                                    # the environment does not change what the artifact is intrinsically
        assert d["effective_runtime_policy"]["operator_floor"] == env.operator_floor
        assert d["effective_runtime_policy"]["allowed_tiers"] == [t for t, ok in (("formal", env.formal_available), ("exploratory", env.exploratory_available)) if ok]
    if mode is None:
        assert any("explicit exploratory status" in r for r in d["reasons"])


def test_the_lowered_gate_refuses_requested_and_inherited_formal_and_the_floor_needs_the_nodes_own_record(REC):
    root, ident = REC
    f = lineages(REC)["formal"][0]
    for env in (FLAG, env_of("off")):
        for comp, req in (("forecast.ml_neural", None), ("forecast.ml_neural", "formal"), ("features.build", None), ("portfolio.construct", None)):
            v, a = judge(("n"), comp, [f], h("n"), req, env=env)
            assert (v.refused and a is None) or (comp == "forecast.ml_neural" and req is None and v.final_verdict == "run_exploratory" and env is FLAG), (comp, req, env.effective_mode, v.final_verdict)
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [f], h("n"), None, env=ENF)
    assert v.refused                                                                              # inherited formal lineage is not a record of the node's own; no tier means exploratory, refused by the floor
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [f], h("n"), "formal", benchmark_root=root, benchmark_identity=ident, config={"model": "lstm"}, env=ENF)
    assert v.final_verdict == "run_formal"
    v, _ = judge_benchmarked("n", "forecast.ml_neural", [f], h("n"), "exploratory", env=FLAG)
    assert v.final_verdict == "run_exploratory"


def test_manifest_actual_tiers_label_an_implicitly_exploratory_trainer_unvalidated():
    v, a = judge_benchmarked("fc", "forecast.ml_neural", [], h("c"), None, env=PERM)
    at = mf.actual_tiers({"fc": v})["fc"]
    assert at["tier"] == "exploratory" and at["validation_status"] == "unvalidated" and at["taint"] == ["fc"] and at["requested_tier"] == "exploratory"
