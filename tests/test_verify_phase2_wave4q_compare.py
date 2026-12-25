"""Wave 4c re-verification (independent): retrospective chain and numbers, erratum, policy honesty, the re-measured size loops (loss-matrix null n=200 R=2000 and end-to-end null R=1000 are run by
scripts outside the suite and recorded in the update file; this file keeps a smaller in-suite size check and the structural checks). SYNTHETIC data plus the committed retrospective JSON."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.research.ts_forecast import comparison_report

ROOT = Path(__file__).resolve().parents[1]


def _git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def test_protocol_file_is_byte_identical_to_its_first_commit_and_precedes_script_and_results():
    try:
        first = _git("log", "--format=%H", "--diff-filter=A", "--", "docs/phase_ii/ts_retrospective_protocol.md").splitlines()[-1]
        edits = _git("log", "--format=%H", "--", "docs/phase_ii/ts_retrospective_protocol.md").splitlines()
        script = _git("log", "--format=%H", "--diff-filter=A", "--", "scripts/run_ts_retrospective.py").splitlines()[-1]
        res = _git("log", "--format=%H", "--diff-filter=A", "--", "docs/phase_ii/ts_retrospective_results.md").splitlines()[-1]
        blob = subprocess.run(["git", "show", f"{first}:docs/phase_ii/ts_retrospective_protocol.md"], cwd=ROOT, capture_output=True, check=True).stdout
    except (subprocess.CalledProcessError, IndexError):
        pytest.skip("git history unavailable")
    assert edits == [first]                                                                    # never edited after creation
    assert (ROOT / "docs/phase_ii/ts_retrospective_protocol.md").read_bytes() == blob
    for later in (script, res):
        assert subprocess.run(["git", "merge-base", "--is-ancestor", first, later], cwd=ROOT).returncode == 0 and first != later
    assert _git("log", "-1", "--format=%ct", first) <= _git("log", "-1", "--format=%ct", script)


def test_committed_retrospective_json_matches_the_results_note_and_the_56_hypothesis_search():
    b = json.loads((ROOT / "reports/ts_retrospective.json").read_text())
    assert b["search_size"] == 56 == len(b["runs"]) * b["hypotheses_per_run"] and len(b["runs"]) == 8
    flagged = [(r["asset"], r["metric"], c) for r in b["runs"] for c in r["report"]["comparisons"] if c["beats_benchmark_holm_5pct"]]
    assert len(flagged) == 1 and flagged[0][:2] == ("SPY", "crps") and flagged[0][2]["model"] == "garch"
    c = flagged[0][2]
    assert c["skill"] == pytest.approx(0.0402, abs=5e-5) and c["dm_p_one_sided"] == pytest.approx(0.0046, abs=5e-5) and c["dm_p_holm"] == pytest.approx(0.0319, abs=5e-5)
    assert min(1.0, c["dm_p_one_sided"] * 56) == pytest.approx(0.255, abs=1e-3) and c["beats_benchmark_search_adjusted_5pct"] is False
    assert not any(cc["beats_benchmark_search_adjusted_5pct"] for r in b["runs"] for cc in r["report"]["comparisons"])
    doc = (ROOT / "docs/phase_ii/ts_retrospective_results.md").read_text()
    assert "0.255" in doc and "56" in doc and "+4.0%" in doc and "0.0046" in doc
    assert all(r["report"]["search_size"] >= r["report"]["hypotheses_tested"] == 7 for r in b["runs"])


def test_erratum_exists_states_the_three_corrections_and_does_not_edit_the_protocol():
    t = (ROOT / "docs/phase_ii/ts_retrospective_protocol_erratum_1.md").read_text()
    assert "byte-for-byte" in t and "56" in t and "ridge_ar" in t and "QLIKE" in t and "common schedule" in t and "no longer shifted" in t
    assert "design fields were not touched" in t


def test_policy_proposal_does_not_claim_a_registered_policy_and_keeps_promotion_ineligible():
    t = (ROOT / "docs/phase_ii/ts_forecast_policy_proposal.md").read_text()
    assert "src/benchmarks/policy.py" in t or "benchmarks.policy" in t
    from src.benchmarks import policy
    ids = [k for k in dir(policy) if "ts" in k.lower() and "forecast" in k.lower()]
    blob = json.dumps({k: str(getattr(policy, k))[:4000] for k in dir(policy) if not k.startswith("_") and isinstance(getattr(policy, k), (dict, list, tuple))}, default=str)
    assert "ts.forecast" not in blob and "time_series_forecast" not in blob, ids          # no time-series task family is registered (P29.1.02 stays In progress)


def test_in_suite_null_size_loss_matrix_three_candidates_n200_r400_is_not_far_above_nominal():
    """Smaller than the measured 2000-rep run (recorded in the update file), kept as a regression guard: Wilson upper bound for R=400 at nominal 5% is ~0.075."""
    rej = 0
    R = 400
    for s in range(R):
        r = np.random.default_rng(s)
        L = np.column_stack([np.abs(r.standard_normal(200)) + 1 for _ in range(4)])
        fair = {"models": ["random_walk", "c0", "c1", "c2"], "candidates": ["c0", "c1", "c2"], "loss": L, "horizon": 1, "step": 1, "identity": {"hash": "x"}, "status": {}, "evidence_class": "s"}
        rej += any(c["dm_p_holm"] < 0.05 for c in comparison_report(fair, n_boot=19)["comparisons"])
    assert rej / R < 0.085


def test_holm_is_never_below_the_raw_p_and_family_includes_baselines():
    r = np.random.default_rng(3)
    L = np.column_stack([np.abs(r.standard_normal(150)) + 1 for _ in range(5)])
    fair = {"models": ["random_walk", "drift", "ar_bic", "c0", "c1"], "candidates": ["c0", "c1"], "loss": L, "horizon": 1, "step": 1, "identity": {"hash": "x"}, "status": {}, "evidence_class": "s"}
    rep = comparison_report(fair, n_boot=19)
    assert rep["hypotheses_tested"] == 4 and len(rep["comparisons"]) == 4 and all(c["dm_p_holm"] >= c["dm_p_one_sided"] - 1e-12 for c in rep["comparisons"])
