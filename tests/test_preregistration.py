"""Pre-registration tools (src/research/prereg.py, scripts/preregistration_{freeze,verify,power}.py).

Synthetic fixtures only: a throw-away git repository holds a copy of the real plan with its code paths replaced by two tiny files. Nothing here reads a price or opens a holdout, and the REAL plan is
checked only for its draft state (never frozen by a test: a test asserts that no freeze record exists)."""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from src.research import prereg as pr  # noqa: E402

PREREG = ROOT / "docs" / "preregistration"
REAL_PLAN = PREREG / "semis_prospective_holdout_v1.plan.json"
FREEZE_AT = "2027-03-05 18:00:00"
APPROVE_AT = "2027-03-04 12:00:00"


def _git(root, *a):
    subprocess.run(["git", *a], cwd=root, check=True, capture_output=True)


@pytest.fixture()
def world(tmp_path):
    """A repo with a plan (copied from the real one, code paths replaced), its text, and two code files, all committed."""
    root = tmp_path / "repo"
    (root / "docs").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "src" / "model.py").write_text("def fit():\n    return 1\n")
    (root / "src" / "data.py").write_text("COLUMNS = ['close']\n")
    text = root / "docs" / "synth.md"
    text.write_text("# synthetic plan text\n")
    plan = json.loads(REAL_PLAN.read_text())
    plan["plan_id"] = "synthetic_v1"
    plan["code_paths"] = ["src/model.py", "src/data.py"]
    pjson = root / "docs" / "synth.plan.json"
    pjson.write_text(json.dumps(plan, indent=1))
    _git(root, "init", "-q")
    _git(root, "config", "user.email", "t@example.org")
    _git(root, "config", "user.name", "t")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "plan")
    return {"root": root, "plan": pjson, "text": text, "freeze": root / "docs" / "synth.freeze.json"}


def _approval(w, at=APPROVE_AT, text_sha=None):
    return {"approved_by": "owner", "approved_at": at, "approved_plan_text_sha256": text_sha or pr.sha256_hex(w["text"].read_bytes())}


def _freeze(w, at=FREEZE_AT, **kw):
    rec = pr.freeze_plan(w["plan"], at, kw.pop("approval", _approval(w)), w["text"], root=w["root"], model_artifact_sha256="a" * 64, universe_at_freeze=["AAA", "BBB"], **kw)
    w["freeze"].write_text(json.dumps(rec))
    return rec


def _set_status(w, status):
    p = json.loads(w["plan"].read_text())
    p["status"] = status
    w["plan"].write_text(json.dumps(p, indent=1))


def _verify(w, **kw):
    return pr.verify_plan(w["plan"], w["freeze"] if w["freeze"].exists() else None, w["text"], root=w["root"], **kw)


def _failed(rep):
    return sorted(c["check"] for c in rep["checks"] if not c["ok"])


# ---------------------------------------------------------------------------------------------------------------------------------------------------------- the real plan stays a draft
def test_the_real_plan_is_a_draft_awaiting_approval_and_was_never_frozen():
    rep = pr.verify_plan(REAL_PLAN, None)
    assert rep["ok"], _failed(rep)
    assert rep["frozen"] is False and rep["status"] == "awaiting_owner_approval"
    assert not list(PREREG.glob("*.freeze.json")), "the freeze tool must not have been run"
    plan = pr.load_plan(REAL_PLAN)
    assert plan["approval"]["approved_by"] is None
    assert not any(k in plan["holdout"] for k in ("start_date", "end_date", "dates"))
    assert plan["evidence_kind"] == "prospective" and plan["holdout"]["reuses_consumed"] is False


def test_the_real_plan_has_every_required_field_and_names_the_nvda_mu_subgroup_but_not_as_the_universe():
    plan = pr.load_plan(REAL_PLAN)
    assert not [k for k in pr.REQUIRED_FIELDS if k not in plan]
    assert plan["subgroup"]["assets"] == ["NVDA", "MU"] and plan["subgroup"]["decision_weight"] == "none"
    assert "NVDA" not in json.dumps(plan["universe"]["rule"]) and plan["universe"]["bundled_data_supports_this"] is False
    assert plan["universe"]["minimum_names_to_freeze"] >= 20


def test_the_real_plan_hash_ignores_status_and_approval_but_not_content():
    plan = pr.load_plan(REAL_PLAN)
    base = pr.sha256_canonical(pr.plan_content(plan))
    other = copy.deepcopy(plan)
    other["status"] = "frozen"
    other["approval"] = {"approved_by": "x"}
    assert pr.sha256_canonical(pr.plan_content(other)) == base
    other["power"]["required_power"] = 0.5
    assert pr.sha256_canonical(pr.plan_content(other)) != base


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ hashing
def test_canonical_bytes_do_not_depend_on_key_order_and_refuse_nan():
    assert pr.canonical_bytes({"b": 1, "a": [1, 2]}) == pr.canonical_bytes({"a": [1, 2], "b": 1})
    assert pr.sha256_hex(b"abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    with pytest.raises(ValueError):
        pr.canonical_bytes({"x": float("nan")})


def test_code_digest_refuses_a_missing_file_and_a_path_outside_the_repository(world):
    with pytest.raises(pr.PreregError, match="does not exist"):
        pr.code_digest(["src/nope.py"], world["root"])
    with pytest.raises(pr.PreregError, match="outside"):
        pr.code_digest(["../escape.py"], world["root"])


# -------------------------------------------------------------------------------------------------------------------------------------------------------------------- freeze then verify
def test_a_correct_freeze_verifies_and_records_every_digest(world):
    rec = _freeze(world)
    h = rec["hashes"]
    for k in ("plan_text_sha256", "plan_content_sha256", "dataset_spec_sha256", "configuration_sha256", "model_spec_sha256", "code_files_sha256", "model_artifact_sha256"):
        assert pr.HEX64.fullmatch(h[k]), k
    assert pr.HEX40.fullmatch(h["code_commit"]) and rec["record_sha256"] == pr.record_digest(rec)
    assert rec["holdout_start"] == "2027-03-15" and rec["frozen_at"] == "2027-03-05T18:00:00Z"
    _set_status(world, "frozen")
    rep = _verify(world)
    assert rep["ok"], _failed(rep)
    assert rep["frozen"] is True


@pytest.mark.parametrize("mutate,expected", [
    ("text", "plan_text_sha256 matches"),
    ("config", "configuration_sha256 matches"),
    ("model", "model_spec_sha256 matches"),
    ("dataset", "dataset_spec_sha256 matches"),
    ("content", "plan_content_sha256 matches"),
    ("code", "code_files_sha256 matches"),
])
def test_every_digest_catches_its_own_tampering(world, mutate, expected):
    _freeze(world)
    _set_status(world, "frozen")
    assert _verify(world)["ok"]
    if mutate == "text":
        world["text"].write_text("# edited after the freeze\n")
    elif mutate == "code":
        (world["root"] / "src" / "model.py").write_text("def fit():\n    return 2\n")
    else:
        p = json.loads(world["plan"].read_text())
        if mutate == "config":
            p["configuration"]["alpha"] = 0.10
        elif mutate == "model":
            p["model_spec"]["family"] = "gradient boosting"
        elif mutate == "dataset":
            p["dataset_spec"]["vendor"] = "other"
        else:
            p["power"]["required_power"] = 0.5
        world["plan"].write_text(json.dumps(p, indent=1))
    rep = _verify(world)
    assert not rep["ok"] and expected in _failed(rep)


def test_a_forged_record_is_refused(world):
    rec = _freeze(world)
    _set_status(world, "frozen")
    rec["hashes"]["configuration_sha256"] = "0" * 64
    world["freeze"].write_text(json.dumps(rec))
    rep = _verify(world)
    assert not rep["ok"] and "freeze record self-digest" in _failed(rep)
    rec["record_sha256"] = pr.record_digest(rec)                                      # re-sealed forgery: the digest itself is now consistent but no longer equals the configuration
    world["freeze"].write_text(json.dumps(rec))
    assert "configuration_sha256 matches" in _failed(_verify(world))


def test_a_holdout_start_on_or_before_the_freeze_is_refused(world):
    rec = _freeze(world)
    _set_status(world, "frozen")
    for start in ("2027-03-05", "2027-03-01", "2020-01-02"):
        forged = dict(rec, holdout_start=start)
        forged["record_sha256"] = pr.record_digest(forged)
        world["freeze"].write_text(json.dumps(forged))
        failed = _failed(_verify(world))
        assert "holdout starts strictly after the freeze" in failed and "holdout start equals the rule applied to the freeze time" in failed


def test_a_start_that_is_not_the_rule_of_the_freeze_time_is_refused_even_if_after_the_freeze(world):
    rec = _freeze(world)
    _set_status(world, "frozen")
    forged = dict(rec, holdout_start="2027-04-01")
    forged["record_sha256"] = pr.record_digest(forged)
    world["freeze"].write_text(json.dumps(forged))
    assert _failed(_verify(world)) == ["holdout start equals the rule applied to the freeze time"]


def test_a_freeze_in_the_future_is_refused_when_a_clock_is_given(world):
    _freeze(world)
    _set_status(world, "frozen")
    assert "freeze time is not in the future" in _failed(_verify(world, as_of="2027-03-05 17:00:00"))
    assert _verify(world, as_of="2027-03-06")["ok"]


def test_a_plan_with_a_literal_start_date_or_a_non_prospective_kind_is_refused(world):
    p = json.loads(world["plan"].read_text())
    p["holdout"]["start_date"] = "2027-03-01"
    world["plan"].write_text(json.dumps(p))
    assert "no hand-picked holdout date in the plan" in _failed(_verify(world))
    p["holdout"].pop("start_date")
    p["evidence_kind"] = "historical"
    world["plan"].write_text(json.dumps(p))
    assert "evidence kind is prospective" in _failed(_verify(world))


def test_a_plan_that_reuses_the_consumed_holdout_is_refused(world):
    p = json.loads(world["plan"].read_text())
    p["holdout"]["reuses_consumed"] = True
    world["plan"].write_text(json.dumps(p))
    assert "plan does not reuse the consumed holdout" in _failed(_verify(world))
    p["holdout"]["reuses_consumed"] = False
    p["consumed_holdout_ref"]["holdout_id"] = "not_a_known_holdout"
    world["plan"].write_text(json.dumps(p))
    assert "consumed holdout is the one referenced" in _failed(_verify(world))


def test_a_freeze_whose_holdout_would_overlap_the_consumed_window_is_refused(world):
    rec = _freeze(world, at="2026-12-01 12:00:00", approval=_approval(world, at="2026-11-30"))
    _set_status(world, "frozen")
    assert rec["holdout_start"] <= "2026-12-22"
    assert "holdout does not overlap a consumed holdout" in _failed(_verify(world))


def test_a_missing_freeze_record_for_a_frozen_plan_is_refused(world):
    _set_status(world, "frozen")
    rep = _verify(world)
    assert not rep["ok"] and "a frozen plan has a freeze record" in _failed(rep)


def test_a_missing_or_wrong_approval_refuses_the_freeze(world):
    with pytest.raises(pr.PreregError, match="approval record"):
        pr.freeze_plan(world["plan"], FREEZE_AT, {}, world["text"], root=world["root"], model_artifact_sha256="a" * 64)
    with pytest.raises(pr.PreregError, match="different plan text digest"):
        pr.freeze_plan(world["plan"], FREEZE_AT, _approval(world, text_sha="b" * 64), world["text"], root=world["root"], model_artifact_sha256="a" * 64)
    with pytest.raises(pr.PreregError, match="approval is later than the freeze"):
        pr.freeze_plan(world["plan"], FREEZE_AT, _approval(world, at="2027-03-06"), world["text"], root=world["root"], model_artifact_sha256="a" * 64)
    assert not world["freeze"].exists()


def test_the_freeze_requires_the_model_artifact_digest_and_a_clean_awaiting_plan(world):
    with pytest.raises(pr.PreregError, match="model_artifact_sha256"):
        pr.freeze_plan(world["plan"], FREEZE_AT, _approval(world), world["text"], root=world["root"])
    _set_status(world, "draft")
    _git(world["root"], "commit", "-qam", "draft")
    with pytest.raises(pr.PreregError, match="awaiting_owner_approval"):
        pr.freeze_plan(world["plan"], FREEZE_AT, _approval(world), world["text"], root=world["root"], model_artifact_sha256="a" * 64)


def test_uncommitted_code_changes_refuse_the_freeze(world):
    (world["root"] / "src" / "model.py").write_text("def fit():\n    return 99\n")
    with pytest.raises(pr.PreregError, match="uncommitted"):
        pr.freeze_plan(world["plan"], FREEZE_AT, _approval(world), world["text"], root=world["root"], model_artifact_sha256="a" * 64)


def test_the_freeze_time_is_parsed_through_the_platform_parser(world):
    for bad in (20270305, 20270305.0, True, "now", "today"):
        with pytest.raises(ValueError):
            pr.freeze_plan(world["plan"], bad, _approval(world), world["text"], root=world["root"], model_artifact_sha256="a" * 64)
        with pytest.raises(ValueError):
            pr.holdout_start_from_freeze(bad, 5)


def test_holdout_start_is_a_function_of_the_freeze_time_only():
    assert str(pr.holdout_start_from_freeze("2027-03-05", 5).date()) == "2027-03-15"            # Friday + 5 sessions after the next session
    assert str(pr.holdout_start_from_freeze("2027-03-05 23:59:59", 5).date()) == "2027-03-15"
    assert str(pr.holdout_start_from_freeze("2027-01-08", 5).date()) == "2027-01-19"            # Martin Luther King day skipped
    assert str(pr.holdout_start_from_freeze("2027-03-05", 0).date()) == "2027-03-08"
    assert pr.holdout_start_from_freeze("2027-03-05", 5) > __import__("pandas").Timestamp("2027-03-05")
    for bad in (-1, 61, True, 2.5):
        with pytest.raises(pr.PreregError):
            pr.holdout_start_from_freeze("2027-03-05", bad)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------ consumed-holdout classification
def test_the_consumed_nvda_mu_holdout_is_machine_classified_as_unavailable_for_confirmatory_use():
    reg = pr.load_consumed()
    h = reg["holdouts"][0]
    assert h["holdout_id"] == "nvda_mu_allocation_study_v1" and h["status"] == "consumed" and h["confirmatory_use"] == "forbidden"
    assert set(h["assets"]) == {"NVDA", "MU"} and set(h["permitted_use"]) == {"retrospective", "exploratory"}


@pytest.mark.parametrize("assets", [["NVDA"], ["MU"], ["nvda", "AAPL"]])
@pytest.mark.parametrize("purpose", ["confirmatory", "prospective_confirmatory"])
def test_confirmatory_use_of_the_consumed_holdout_is_refused(assets, purpose):
    for start, end in (("2008-01-02", "2026-12-22"), ("2015-01-01", "2016-01-01"), ("2026-06-01", "2026-12-01")):
        with pytest.raises(pr.ConsumedHoldoutError, match="consumed"):
            pr.classify_use(assets, start, end, purpose)


@pytest.mark.parametrize("purpose", ["retrospective", "exploratory"])
def test_labelled_retrospective_and_exploratory_use_is_allowed_and_carries_the_label(purpose):
    r = pr.classify_use(["NVDA", "MU"], "2010-01-01", "2020-01-01", purpose)
    assert r["allowed"] and r["consumed_overlap"] == ["nvda_mu_allocation_study_v1"] and "not confirmatory evidence" in r["required_label"]


def test_other_assets_and_later_periods_are_not_blocked_and_unknown_purposes_are_errors():
    assert pr.classify_use(["AMD", "AVGO"], "2010-01-01", "2020-01-01", "confirmatory")["consumed_overlap"] == []
    assert pr.classify_use(["NVDA"], "2027-03-15", "2030-03-15", "confirmatory")["consumed_overlap"] == []
    for bad in ("final", "", "CONFIRMATORY"):
        with pytest.raises(pr.PreregError):
            pr.classify_use(["NVDA"], "2010-01-01", "2011-01-01", bad)
    with pytest.raises(pr.PreregError):
        pr.classify_use("NVDA", "2010-01-01", "2011-01-01", "exploratory")
    with pytest.raises(pr.PreregError):
        pr.classify_use([], "2010-01-01", "2011-01-01", "exploratory")
    with pytest.raises(ValueError):
        pr.classify_use(["NVDA"], 20100101, "2011-01-01", "exploratory")
    with pytest.raises(pr.PreregError):
        pr.classify_use(["NVDA"], "2011-01-01", "2010-01-01", "exploratory")


def test_a_missing_or_malformed_classification_fails_closed(tmp_path):
    with pytest.raises(pr.PreregError, match="refusing every confirmatory use"):
        pr.load_consumed(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "x", "holdouts": []}))
    with pytest.raises(pr.PreregError, match="malformed"):
        pr.load_consumed(bad)


def test_a_relaxed_classification_is_flagged_by_the_verifier(world, tmp_path):
    reg = json.loads((PREREG / "consumed_holdouts.json").read_text())
    reg["holdouts"][0]["confirmatory_use"] = "allowed"
    path = tmp_path / "c.json"
    path.write_text(json.dumps(reg))
    rep = pr.verify_plan(world["plan"], None, world["text"], root=world["root"], consumed_path=path)
    assert "every consumed holdout is classified as consumed and unavailable" in _failed(rep)


# --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- CLI
def test_the_verify_script_exits_nonzero_for_a_tampered_plan_and_zero_for_the_draft(world, capsys):
    import preregistration_verify as v

    assert v.main([str(REAL_PLAN)]) == 0
    _freeze(world)
    _set_status(world, "frozen")
    world["text"].write_text("tampered")
    assert v.main([str(world["plan"]), "--freeze", str(world["freeze"]), "--text", str(world["text"])]) == 1
    capsys.readouterr()


def test_the_freeze_script_refuses_to_overwrite_and_refuses_an_unapproved_text(world, capsys):
    import preregistration_freeze as f

    common = [str(world["plan"]), "--text", str(world["text"]), "--approved-by", "o", "--approved-at", APPROVE_AT, "--frozen-at", FREEZE_AT, "--model-artifact-sha256", "a" * 64]
    assert f.main(common + ["--approved-text-sha256", "c" * 64]) == 1
    assert not world["freeze"].exists()
    world["freeze"].write_text("{}")
    assert f.main(common + ["--approved-text-sha256", pr.sha256_hex(world["text"].read_bytes())]) == 1                 # an existing record is never overwritten
    assert world["freeze"].read_text() == "{}"
    capsys.readouterr()


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- power
def test_the_power_arithmetic_matches_the_closed_form_and_the_simulation_is_seeded():
    import preregistration_power as pw

    assert pw.analytic_weeks(30, 0.05) == pytest.approx(((1.6448536 + 0.8416212) / (0.05 * np.sqrt(29))) ** 2, rel=1e-6)
    assert pw.analytic_weeks(30, 0.05, rho=0.3) == pytest.approx(pw.analytic_weeks(30, 0.05) * 1.3 / 0.7)
    a, b = pw.simulate(30, 0.05, 104, 300), pw.simulate(30, 0.05, 104, 300)
    assert a == b
    assert abs(a["fixed_hac"]["power"] - 0.85) < 4 * a["fixed_hac"]["mc_se"] + 0.03


def test_the_declared_length_is_the_smallest_grid_length_with_power_in_the_committed_simulation():
    res = json.loads((PREREG / "semis_prospective_holdout_v1.power.json").read_text())
    plan = pr.load_plan(REAL_PLAN)
    central = plan["power"]["central_scenario"]
    h1 = [c for c in res["power_h1"] if (c["n_assets"], c["delta"], c["rho"], c["k"]) == (central["n_assets"], central["h1_delta"], central["rho"], central["k"])][0]
    h2 = [c for c in res["power_h2_difference_vs_baseline"] if (c["delta_diff"], c["ic_correlation_model_vs_baseline"]) == (central["h2_delta"], central["ic_correlation_model_vs_baseline"])][0]
    ok = [T for T in res["grid_T_weekly_decisions"] if h1["by_T"][str(T)]["fixed_hac"]["power"] >= 0.80 and h2["by_T"][str(T)]["fixed_hac"]["power"] >= 0.80]
    assert min(ok) == plan["holdout"]["length_decisions"] == 156
    assert all(s["fixed_hac"]["power"] < 0.09 for s in res["size_under_null"])                # the declared test keeps near its level (the size is reported in the plan)


def test_the_committed_plan_text_says_draft_and_not_frozen():
    text = (PREREG / "semis_prospective_holdout_v1.md").read_bytes()
    assert b"DRAFT" in text and b"Not frozen" in text and b"has **not** been run" in text
