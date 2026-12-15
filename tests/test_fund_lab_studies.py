"""The numbers in docs/fundamentals_lab.md come from scripts/run_fundamentals_studies.py: the seeded studies are deterministic and the committed report agrees with a fresh run."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _script():
    spec = importlib.util.spec_from_file_location("run_fundamentals_studies", ROOT / "scripts" / "run_fundamentals_studies.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_fundamentals_studies"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_deterministic_studies_repeat_exactly_and_match_the_committed_report():
    s = _script()
    report = json.loads((ROOT / "reports" / "fundamentals_studies.json").read_text())
    for name, fn in (("identities_real_sec", s.identities_real), ("valuation", s.valuation_study), ("text_fomc", s.text_study), ("confidence", s.confidence_study)):
        a, b = fn(), fn()
        assert a == b, name
        committed = {k: v for k, v in report[name].items() if k != "seconds"}
        assert json.loads(json.dumps(a, default=float)) == committed, name


def test_the_seeded_nowcast_study_matches_the_committed_report_in_quick_mode_bounds():
    s = _script()
    r = s.nowcast_study(quick=False)
    c = json.loads((ROOT / "reports" / "fundamentals_studies.json").read_text())["nowcast"]
    assert json.loads(json.dumps(r, default=float)) == {k: v for k, v in c.items() if k != "seconds"}


def test_the_docs_quote_the_committed_numbers():
    doc = (ROOT / "docs" / "fundamentals_lab.md").read_text()
    c = json.loads((ROOT / "reports" / "fundamentals_studies.json").read_text())
    ident = c["identities_real_sec"]["summary"]
    assert f"of {ident['n']} checks, {ident['pass']} pass" in doc and f"{ident['not_testable']} are not testable" in doc and f"{ident['fail']} fail" in doc
    assert f"{c['confidence']['held_out']['ece_heuristic']:.3f}" in doc and f"{c['confidence']['held_out']['ece_after_isotonic_recalibration']:.3f}" in doc
    assert c["factors"]["null_world_family_wise_false_positive"]["rejections"] == 2 and "2/40" in doc
    for key in ("gamma_over_sigma_1/rho_0.5", "gamma_over_sigma_1/rho_0.7", "gamma_over_sigma_1/rho_0.85"):
        d = c["factors"]["event_time_decay"][key]
        assert f"{d['estimated_mean']:.2f}" in doc and f"{d['untransformed_mean']:.2f}" in doc and f"{d['untransformed_relative_bias'] * 100:.0f}%" in doc, key
    for key, share in (("gamma_over_sigma_0.2/rho_0.5", 0.0), ("gamma_over_sigma_0.2/rho_0.7", 0.17), ("gamma_over_sigma_0.2/rho_0.85", 0.17)):
        d = c["factors"]["event_time_decay"][key]
        assert f"+{d['relative_bias'] * 100:.0f}%" in doc and abs(d["share_reliable"] - share) < 0.01, key
