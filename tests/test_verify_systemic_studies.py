"""Reproducibility of docs/systemic_risk.md: the studies script is rerun here and its printed table must equal the documented block line by line (seeded, deterministic); the key numbers are then re-derived by the
independent routes used elsewhere in the verification (closed forms, quadrature), and the Glasserman-Young 'star' example is checked against its stated thresholds."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _block(text: str) -> list[str]:
    m = re.search(r"<!-- numbers:begin -->(.*?)<!-- numbers:end -->", text, re.S)
    assert m, "numbers block not found"
    return [ln.strip() for ln in m.group(1).strip().splitlines() if ln.strip().startswith("|")]


def test_rerunning_the_studies_script_reproduces_the_documented_numbers_exactly():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_systemic_studies.py")], capture_output=True, text=True, cwd=ROOT, env={**__import__("os").environ, "OMP_NUM_THREADS": "1"}, timeout=900)
    assert out.returncode == 0, out.stderr[-500:]
    printed = [ln.strip() for ln in out.stdout.splitlines() if ln.strip().startswith("|")]
    documented = _block((ROOT / "docs" / "systemic_risk.md").read_text())
    assert printed and len(printed) >= len(documented) - 1
    missing = [ln for ln in documented[2:] if ln not in printed]
    assert not missing, missing


def test_documented_headline_numbers_agree_with_independent_recomputation():
    import numpy as np
    from scipy import stats

    from src.systemic import clearing as cl
    from src.systemic import measures as ms
    from src.systemic import stress as st

    assert ms.covar_normal(0, 0.01, 0, 0.02, 0.6, 0.05)["delta_covar"] == pytest.approx(0.6 * 0.02 * stats.norm.ppf(0.05), rel=1e-12) and round(-0.01974, 5) == round(0.6 * 0.02 * stats.norm.ppf(0.05), 5)
    assert round(ms.lrmes_exact_normal(0.015, 0.02, 0.7, 126, 0.4), 4) == 0.3978 and round(ms.lrmes_static_normal(0.015, 0.02, 0.7, 126, 0.4), 4) == 0.5209
    assert ms.srisk(100, 900, 0.5, 0.08)["srisk"] == pytest.approx(26.0)
    assert round(st.truncated_correlation_normal(0.6, 0.05)["conditional"], 4) == 0.2685
    # the documented tail-dependence ratios
    rows = st.copula_joint_tail(0.5, 4.0)["rows"]
    assert [round(r["ratio"], 2) for r in rows] == [1.39, 2.22, 4.86] and round(st.copula_joint_tail(0.5, 4.0)["student_lower_tail_dependence"], 3) == 0.253
    # the GY star example (centre owes 10 to each of 4 peripherals, 100 outside; peripherals owe 60 outside, hold 55 outside assets): derived by hand
    L = np.zeros((5, 5))
    L[0, 1:] = 10.0
    b, c = np.array([100.0, 60, 60, 60, 60]), np.array([150.0, 55, 55, 55, 55])
    ci = cl.contagion_index(L, b, c)
    assert ci["net_worth"].tolist() == pytest.approx([10.0, 5.0, 5.0, 5.0, 5.0]) and ci["contagion_index"][0] == pytest.approx((40 / 140) * (150 - 10))      # = 40
    # centre shortfall (x - 10); each peripheral loses 10 (x - 10)/140 *... = (x-10)/14; defaults when that exceeds its net worth 5, i.e. when x > 80
    for x, expected in ((79.0, 0), (80.5, 4), (81.0, 4)):
        assert len(cl.gy_bound_check(L, b, c, 0, x)["contagion_defaults"]) == expected
