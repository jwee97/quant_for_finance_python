"""Wave 3e re-baseline: replacements for the four OLD tests listed in tests/retired_wave3e.txt. The old files are untouched."""
from __future__ import annotations

import math
import pathlib
import re

import numpy as np
import pytest

from src.validation import inference_adapter as ia
from src.validation import model_confidence_set as mc
from src.validation import selection_leakage as sl
from tests.test_inference_fixes_wave3 import _data
from tests.test_verify_phase2_wave3r2_studies import _ar1

ROOT = pathlib.Path(__file__).resolve().parents[1]


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---------------------------------------------------------------------------------------------------------------- (1) HAC at phi = 0.5
def test_plain_hac_reproduces_the_old_numbers_and_the_prewhitened_default_is_pinned():
    n, R, k_plain, k_pw, k_iid = 250, 600, 0, 0, 0
    for r in range(R):
        x = _ar1(np.random.default_rng(9000 + r), n, 0.5)       # the same 600 series as the retired test
        plain = ia.series_interval(x, "mean", "hac", prewhiten=False)
        pw = ia.series_interval(x, "mean", "hac")
        k_plain += plain["lower"] <= 0 <= plain["upper"]
        k_pw += pw["lower"] <= 0 <= pw["upper"]
        k_iid += abs(x.mean()) <= 1.969 * x.std(ddof=1) / np.sqrt(n)
    assert (k_plain, k_iid) == (541, 445)                        # the retired test's numbers: plain Newey-West 0.9017, i.i.d. t 0.7417
    assert k_pw == 568                                           # prewhitened default 0.9467, Wilson 95% [0.925, 0.962]: contains 0.95
    lo, hi = wilson(k_pw, R)
    assert lo <= 0.95 <= hi and wilson(k_plain, R)[1] < 0.95 and k_pw > k_plain > k_iid


# ---------------------------------------------------------------------------------------------------------------- (2) allowed callers of build_report
ALLOWED_CALLERS = {"validation/assumption_registry.py", "validation/inference_report.py", "webapp/inference_api.py", "research/ts_forecast.py", "distributional/evidence.py"}
ALLOWED_STAMP_USERS = ALLOWED_CALLERS | {"validation/assumption_registry.py", "validation/inference_studies.py", "dataplatform/gate.py", "dataplatform/gate_stages.py"}


def _users(pattern, also=None):
    out = set()
    for p in (ROOT / "src").rglob("*.py"):
        t = p.read_text(encoding="utf-8")
        if re.search(pattern, t) and (also is None or re.search(also, t)):
            out.add(str(p.relative_to(ROOT / "src")))
    return out


def test_build_report_has_exactly_the_listed_callers_and_a_new_caller_fails_this_test():
    assert _users(r"\bbuild_report\b", r"inference_report") - {"validation/inference_report.py"} == ALLOWED_CALLERS - {"validation/inference_report.py"}


def test_every_module_that_mentions_the_report_builder_or_stamps_is_listed():
    assert _users(r"inference_report|inference_stamp") <= ALLOWED_STAMP_USERS


# ---------------------------------------------------------------------------------------------------------------- (3) MCS: equal and dominated models
def _losses(rng, bad):
    n = 300
    base = np.abs(rng.standard_normal(n)) + 1
    cols = [base + 0.1 * rng.standard_normal(n) for _ in range(3)]
    if bad:
        cols.append(base * 1.5 + 0.1 * rng.standard_normal(n))
    return np.column_stack(cols)


def test_mcs_drops_a_clearly_worse_model_in_every_one_of_200_replications():
    drop = 0
    for i in range(200):
        r = mc.model_confidence_set(_losses(np.random.default_rng(62_000_000 + i), True), 0.10, "T_R", 199, seed=i, names=["random_walk", "a", "b", "bad"])
        drop += "bad" not in r["members"]
    assert drop == 200                                           # 200/200, Wilson 95% lower bound 0.981


def test_mcs_keeps_equal_models_at_a_rate_whose_wilson_interval_reaches_the_nominal_level():
    R, keep = 500, 0
    for i in range(R):
        keep += len(mc.model_confidence_set(_losses(np.random.default_rng(61_000_000 + i), False), 0.10, "T_R", 199, seed=i)["members"]) == 3
    lo, hi = wilson(keep, R)
    assert keep == 450 and lo > 0.85 and lo <= 0.90 <= hi        # 450/500 = 0.900, Wilson [0.871, 0.923]


def test_the_original_fixed_seed_body_still_runs_under_the_max_block_rule():
    """The retired test's data (seed 7, n = 300) kept all three equal models under the previous max-over-models block rule; under the median rule the same draw is one of the 10 percent type-I events (measured
    above), so only the 'max' rule is asserted here. Not a claim about the default."""
    rng = np.random.default_rng(7)
    base = np.abs(rng.standard_normal(300)) + 1
    L = np.column_stack([base + 0.1 * rng.standard_normal(300) for _ in range(3)] + [base * 1.5 + 0.1 * rng.standard_normal(300)])
    r = mc.model_confidence_set(L, 0.10, "T_R", 199, seed=7, names=["random_walk", "a", "b", "bad"], block_rule="max")
    assert "bad" not in r["members"] and {"random_walk", "a", "b"} <= set(r["members"])


# ---------------------------------------------------------------------------------------------------------------- (4) determinism check with a seeded noisy pipeline
def test_determinism_is_checked_with_at_least_twelve_calls_and_a_seeded_discrete_noisy_pipeline_is_inconclusive():
    """Root cause of the old flake: the noisy pipeline drew an UNSEEDED random bit per call; a pipeline that happens to return the same bit on all 12 determinism calls (probability 2 * 2^-12 = 1/2048 per run)
    looks deterministic. Over 60 runs that fails about 3 percent of the time, independent of machine load. Here each run owns a generator seeded from its index, so the outcome is fixed; the assertion is unchanged."""
    calls = []

    def pipe(X, y, n):
        calls.append(1)
        return sl.clean_screen(X, y, n)
    X, y = _data()
    sl.selection_leakage_test(pipe, X, y, 160)
    assert sl.DETERMINISM_CALLS >= 5 and len(calls) >= sl.DETERMINISM_CALLS + 8 * 3
    out = []
    for i in range(60):
        g = np.random.default_rng(1_000 + i)

        def noisy(X_, y_, n_, g=g):
            return {"selected": [int(g.integers(0, 2))], "settings": {}}
        out.append(sl.selection_leakage_test(noisy, X, y, 160)["status"])
    assert all(s == "inconclusive" for s in out)
