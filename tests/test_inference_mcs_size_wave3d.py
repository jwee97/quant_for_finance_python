"""P28.4.01 size after the round-3 block-rule change (the default moved from the max to the median over models)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.validation import model_confidence_set as mc

R, N, M = 600, 250, 5


def _hits(rule, B, off=777000):
    out = []
    for r in range(R):
        rng = np.random.default_rng(off + r)
        L = rng.standard_normal((N, M)) ** 2
        out.append(len(mc.model_confidence_set(L, 0.10, "T_R", B, seed=int(rng.integers(0, 2 ** 31 - 1)), block_rule=rule)["members"]) == M)
    return np.array(out)


@pytest.fixture(scope="module")
def sizes():
    return _hits("max", 299), _hits("median", 299)


def test_old_max_rule_is_available_and_median_rule_is_not_worse(sizes):
    mx, md = sizes
    assert mx.mean() < 0.90 and md.mean() >= mx.mean() - 0.005 and md.mean() > 0.86


def test_saved_report_t_r_size_with_wilson_interval_is_recorded_honestly():
    rep = json.loads((Path(__file__).resolve().parents[1] / "reports" / "phase2_inference_simulations.json").read_text())["studies"]["mcs_size_power"]["cells"]
    c = rep['{"m": 5, "n": 250, "rho": 0.0, "shift": 0.0, "statistic": "T_R"}']
    a = c["results"]["all_best_inside"]
    assert c["n_reps"] == 3000 and 0.88 < a["rate"] < 0.91 and a["wilson95"][0] < 0.90 < a["wilson95"][1]
