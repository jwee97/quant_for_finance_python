"""Independent verification (Wave 3t) of P26.00.04 enforcement coverage: which producers of comparisons or intervals route through the report builder (AST-resolved, not regex), and whether the stamps they write state what
was actually computed. FACT tests record the inventory; they fail when it changes so a new producer is noticed."""
from __future__ import annotations

import ast
import pathlib

import numpy as np

from src.distributional import evidence as dev
from src.validation import inference_report as ir

ROOT = pathlib.Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _calls_build_report(tree: ast.AST) -> bool:
    """True when the module REFERENCES (a call, or the function handed to a guard; not a mention in a string or docstring) build_report from inference_report."""
    imports_ir = any(isinstance(n, (ast.Import, ast.ImportFrom)) and "inference_report" in ast.dump(n) for n in ast.walk(tree))
    if not imports_ir:
        return False
    for n in ast.walk(tree):
        if isinstance(n, ast.Attribute) and n.attr == "build_report":      # ir.build_report(...) or ir.build_report passed to a guard
            return True
        if isinstance(n, ast.Name) and n.id == "build_report":
            return True
    return False


def _callers():
    out = set()
    for p in SRC.rglob("*.py"):
        if p.name == "inference_report.py":
            continue
        t = ast.parse(p.read_text(encoding="utf-8"))
        if _calls_build_report(t):
            out.add(str(p.relative_to(SRC)))
    return out


def _stamp_users():
    out = set()
    for p in SRC.rglob("*.py"):
        if p.name == "inference_report.py":
            continue
        t = ast.parse(p.read_text(encoding="utf-8"))
        for n in ast.walk(t):
            if isinstance(n, ast.Call):
                f = n.func
                if (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")) in ("inference_stamp", "validate_stamp", "panel_interval"):
                    out.add(str(p.relative_to(SRC)))
    return out


def test_exactly_three_modules_call_build_report_and_assumption_registry_is_not_one_of_them():
    """The retired 'exact callers' test listed assumption_registry.py among the CALLERS; that file only names build_report inside a string (a registry entry's implementation path). The calling set is three modules."""
    assert _callers() == {"research/ts_forecast.py", "distributional/evidence.py", "webapp/inference_api.py"}
    assert "build_report" in (SRC / "validation" / "assumption_registry.py").read_text(encoding="utf-8")


def test_stamp_producing_calls_inventory():
    assert _stamp_users() >= {"research/ts_forecast.py", "distributional/evidence.py", "validation/inference_studies.py"}
    assert not (_stamp_users() & {"alphalab/signal_eval.py", "fundamentals/evaluate.py", "ml/inference.py", "portfolio/engine/evaluate.py", "validation/evidence_engine.py", "network/compare.py", "universelab/study.py"})


def test_inventory_of_producers_that_compute_their_own_dependence_aware_inference_and_do_not_route_through_the_report_builder():
    """FACT (the verdict on 'integration'): these modules produce comparisons or intervals with their OWN HAC/bootstrap code and do not call build_report. Listed by name; a module appearing here is not a defect by
    itself (the row says programme results, and no Section 26 programme producer exists yet) but the enforcement claim must not be wider than the callers above."""
    own = ["alphalab/signal_eval.py", "alphalab/economics.py", "fundamentals/evaluate.py", "fundamentals/walkforward.py", "ml/inference.py", "network/compare.py", "portfolio/engine/evaluate.py", "validation/evidence_engine.py",
           "universelab/study.py", "models/probabilistic.py", "mllab/ablate.py", "ml/robustness.py", "finml/pipeline.py"]
    callers = _callers()
    for m in own:
        assert (SRC / m).exists(), m
        assert m not in callers, m


def test_comparison_stamps_state_the_lag_that_was_actually_used():
    rng = np.random.default_rng(83_000_001)
    a, b = rng.standard_normal(200) ** 2, rng.standard_normal(200) ** 2 * 1.2
    for lag in (0, 2, 7):
        for stride in (1, 3):
            r = dev.compare_scores(a, b, bound=5.0, lag=lag, stride=stride)
            assert r["inference"]["diebold_mariano"]["lag"] == r["diebold_mariano"]["lag"] == lag


def test_forecast_lab_comparison_report_stamps_every_row_and_the_mcs_block_is_the_block_used():
    from tests.test_verify_phase2_wave4p_compare import fair_from
    from src.research.ts_forecast import comparison_report
    rng = np.random.default_rng(83_000_002)
    L = np.abs(rng.standard_normal((150, 3))) + 1
    rep = comparison_report(fair_from(L, ["random_walk", "a", "b"]), step=1, n_boot=99)
    for c in rep["comparisons"]:
        assert c["inference"]["method"] == "diebold_mariano" and isinstance(c["inference"]["lag"], int) and c["inference"]["lag"] >= 0
    st = rep["model_confidence_set"]["inference"]
    assert st["method"] == "stationary_bootstrap" and st["block"] >= 1.0
    assert rep["inference_report"]["n_results"] == len(rep["comparisons"]) + 1


def test_the_mcs_entry_of_the_report_uses_alpha_as_its_estimate():
    """FACT (limitation): comparison_report passes estimate=alpha for the model_confidence_set result, so the builder validates a stamp attached to a number that is not an estimate of anything. The check is a label check."""
    import inspect
    from src.research import ts_forecast
    assert '"name": "model_confidence_set", "estimate": float(alpha)' in inspect.getsource(ts_forecast.comparison_report)
