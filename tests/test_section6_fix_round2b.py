"""Fixes for S06.0.09 / .14 / .19: alpha validated before use, enum parameters on every path, quoted numbers pinned to the committed simulation report."""
from __future__ import annotations

import inspect
import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from src.validation import sequential as sq

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
REP = json.loads((ROOT / "reports" / "sequential_simulations.json").read_text())
BAD = [0.0, 1.0, 1.5, 1.9, 2.0, -0.1, float("nan"), float("inf"), True, "0.05", None, "bogus"]
R = np.random.default_rng(0)
DATA = R.uniform(-0.1, 0.1, 40)
P = R.uniform(0, 1, 40)

# public function -> (callable building a call given the alpha-like keyword value)
CALLS = {
    "betting_e_process": lambda k, v: sq.betting_e_process(DATA, 0.0, -0.1, 0.1, **{k: v}),
    "mixture_e_process": lambda k, v: sq.mixture_e_process(DATA, 0.0, -0.1, 0.1, **{k: v}),
    "confidence_sequence_betting": lambda k, v: sq.confidence_sequence_betting(DATA, -0.1, 0.1, grid=11, **{k: v}),
    "confidence_sequence_subgaussian": lambda k, v: sq.confidence_sequence_subgaussian(DATA, 0.1, **{k: v}),
    "sprt_gaussian": lambda k, v: sq.sprt_gaussian(DATA, 0.0, 0.05, 0.1, **{k: v}),
    "e_bh": lambda k, v: sq.e_bh(P, **{k: v}),
    "e_bonferroni": lambda k, v: sq.e_bonferroni(P, **{k: v}),
    "lord_plus_plus": lambda k, v: sq.lord_plus_plus(P, **{k: v}),
    "saffron": lambda k, v: sq.saffron(P, **{k: v}),
    "e_lond": lambda k, v: sq.e_lond(P, **{k: v}),
    "online_e_bh": lambda k, v: sq.online_e_bh(P, **{k: v}),
    "sequential_mean_test": lambda k, v: sq.sequential_mean_test(DATA, 0.0, -0.1, 0.1, grid=11, **{k: v}),
    "sequential_sharpe_bounds": lambda k, v: sq.sequential_sharpe_bounds(DATA, -0.1, 0.1, grid=11, **{k: v}),
    "compare_forecasters": lambda k, v: sq.compare_forecasters(DATA, DATA[::-1], 0.2, grid=11, **{k: v}),
    "var_e_process": lambda k, v: sq.var_e_process(np.abs(DATA), np.full(40, 0.05), **{"level": 0.9, k: v}),
    "es_e_process": lambda k, v: sq.es_e_process(np.abs(DATA), np.full(40, 0.05), np.full(40, 0.08), **{k: v}),
    "joint_var_es_e_process": lambda k, v: sq.joint_var_es_e_process(np.abs(DATA), np.full(40, 0.05), np.full(40, 0.08), **{k: v}),
    "e_detector": lambda k, v: sq.e_detector(DATA + 0.5, 0.5, 0.0, 1.0, 0.1, **{k: v}),
}


def _level_params():
    out = []
    for name, f in inspect.getmembers(sq, inspect.isfunction):
        if name.startswith("_") or f.__module__ != sq.__name__:
            continue
        for pn in inspect.signature(f).parameters:
            if pn in ("alpha", "level", "beta"):
                out.append((name, pn))
    return out


def test_every_public_function_with_a_level_parameter_is_covered_by_the_table():
    missing = {n for n, _ in _level_params()} - set(CALLS)
    assert not missing, f"public functions with alpha/level/beta not in the table: {missing}"


@pytest.mark.parametrize("name,param", _level_params())
@pytest.mark.parametrize("bad", BAD, ids=repr)
def test_every_public_level_parameter_refuses_invalid_values_with_valueerror(name, param, bad):
    with pytest.raises(ValueError):
        CALLS[name](param, bad)


@pytest.mark.parametrize("alpha", [1.0, 1.5, 1.9, True, "x", None])
def test_sharpe_and_mean_test_validate_alpha_before_halving(alpha):
    with pytest.raises(ValueError):
        sq.sequential_sharpe_bounds(DATA, -0.1, 0.1, alpha=alpha, grid=11)
    with pytest.raises(ValueError):
        sq.sequential_mean_test(DATA, 0.0, -0.1, 0.1, alpha=alpha, grid=11)


@pytest.mark.parametrize("by_prev", [False, True])
@pytest.mark.parametrize("side", ["bogus", "", None, "GREATER", 1])
def test_var_e_process_side_validated_on_every_path(side, by_prev):
    with pytest.raises(ValueError):
        sq.var_e_process(np.array([1, 0, 0, 1, 0, 0, 0, 0.0]), np.full(8, 0.5), 0.9, side=side, by_previous_breach=by_prev)


def test_enum_parameters_are_refused_everywhere():
    with pytest.raises(ValueError):
        sq.betting_e_process(DATA, 0.0, -0.1, 0.1, bet="bogus")
    with pytest.raises(ValueError):
        sq.betting_e_process(DATA, 0.0, -0.1, 0.1, side="bogus")
    with pytest.raises(ValueError):
        sq.mixture_e_process(DATA, 0.0, -0.1, 0.1, side="bogus")
    with pytest.raises(ValueError):
        sq.sequential_mean_test(DATA, 0.0, -0.1, 0.1, side="bogus", grid=11)
    with pytest.raises(ValueError):
        sq.merge_e_values(P, how="bogus")
    with pytest.raises(ValueError):
        sq.confidence_sequence_betting(DATA, -0.1, 0.1, spacing="bogus", grid=11)
    with pytest.raises(ValueError):
        sq.e_detector(DATA, 0.0, -1.0, 1.0, 0.1, direction="bogus")


def test_dependence_warning_figures_are_generated_from_the_committed_report_and_diverge_detection(monkeypatch):
    d = REP["online_fdr_dependence"]
    w = sq.dependence_diagnostic(np.full(30, 0.3))["warning"]
    assert f"FDR {d['rho_0.9']['procedures']['saffron']['fdr']:.2f}" in w and f"{d['copied_nulls']['procedures']['saffron']['fdr']:.2f} when" in w
    assert "0.15" not in w and "0.375" not in w
    # the figures follow the report: a changed report changes the warning (they are not typed into the source)
    src = (ROOT / "src" / "validation" / "sequential.py").read_text()
    assert not re.search(r"FDR 0\.\d", src), "a simulation figure is hand-typed in the library source"
    orig = Path.read_text
    changed = json.loads(json.dumps(REP)); changed["online_fdr_dependence"]["rho_0.9"]["procedures"]["saffron"]["fdr"] = 0.5
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: json.dumps(changed) if self.name == "sequential_simulations.json" else orig(self, *a, **k))
    assert "FDR 0.50" in sq.dependence_diagnostic(np.full(30, 0.3))["warning"]


def test_docs_historical_saffron_figures_are_labelled_historical():
    t = (ROOT / "docs" / "sequential_evidence.md").read_text()
    i = t.index("10.7%")
    assert "HISTORICAL" in t[max(0, i - 400):i]


def test_hand_typed_doc_figures_equal_the_committed_report():
    t = (ROOT / "docs" / "sequential_evidence.md").read_text()
    pk, av, ind, cor = REP["peeking_type1"], REP["assumption_violations"], REP["online_fdr_independent"]["procedures"], REP["online_fdr_correlated"]["procedures"]
    checks = [(f"**{100 * pk['t_test_with_peeking']['rate']:.1f}%**"), f"rejected 2.6%" if round(100 * pk["betting_e_process"]["rate"], 1) == 2.6 else "MISMATCH betting",
              f"**{100 * av['ar1_positive']['rate']:.1f}%**", f"kept the rate at {100 * av['volatility_clustering']['rate']:.1f}%", f"clipped to the bounds {100 * av['heavy_tails_clipped']['rate']:.1f}%",
              f"i.i.d. bounded {100 * av['iid_bounded']['rate']:.1f}%", f"**{100 * av['negative_skew_clipped']['rate']:.0f}%**",
              f"FDR {ind['lord_pp']['fdr']:.3f}", f"FDR was {cor['lord_pp']['fdr']:.3f}", f"{cor['saffron']['fdr']:.3f} (s.e."]
    for c in checks:
        assert c in " ".join(t.split()) or c in t, c
