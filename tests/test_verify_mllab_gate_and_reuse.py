"""What the ML Lab actually wires, checked against what docs/alpha_ml_lab.md says it reuses and what MASTER_SPEC 14 requires: the benchmark gate must be REQUIRED before complex neural architectures."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAB_FILES = [*(ROOT / "src" / "mllab").glob("*.py"), ROOT / "src/webapp/ml_kinds_a.py", ROOT / "src/webapp/ml_kinds_b.py", ROOT / "src/webapp/ml_kinds_data.py", ROOT / "src/webapp/ml_lab_api.py"]


def _imports():
    mods = set()
    for f in LAB_FILES:
        for m in re.finditer(r"^\s*from \.\.?(ml|ops|alphalab|validation)(?:\.|\s)?(\w+)?\s*import\s*(.+)$", f.read_text(), re.M):
            pkg, sub, names = m.groups()
            if sub:
                mods.add(f"{pkg}.{sub}")
            else:
                mods.update(f"{pkg}.{n.strip().split(' as ')[0]}" for n in names.split(","))
    return mods


def test_the_existing_modules_the_lab_really_imports():
    used = _imports()
    assert {"ml.transfer", "ml.drift", "ml.prospective", "ops.hpo", "ml.splitters"} <= used, used
    # documented as 'reused' in docs/alpha_ml_lab.md (rows 14.18, 14.20, 14.21, 14.22) but never imported by the lab: those rows are carried by lab-level code only
    assert not ({"ml.sensitivity", "ml.nested", "ml.registry", "ml.champion"} & used), used


@pytest.mark.xfail(strict=True, reason="DEFECT (S14.0.27): MASTER_SPEC asks to REQUIRE meaningful benchmarks before complex neural architectures. The ladder is only an analysis page: no training path "
                                       "(src/ml/deep, the training/tune/ml_strategy APIs) consults benchmark_ladder or earns_complexity, so a neural network can be trained, registered and promoted without ever passing it. "
                                       "docs/alpha_ml_lab.md says the ladder 'is the gate such a model must pass'; it is advisory.")
def test_neural_training_paths_consult_the_benchmark_gate():
    hits = []
    for f in list((ROOT / "src/ml/deep").rglob("*.py")) + [ROOT / "src/webapp/training_api.py", ROOT / "src/webapp/ml_strategy_api.py", ROOT / "src/webapp/tune_api.py"]:
        if f.exists() and re.search(r"benchmark_ladder|earns_complexity|mllab", f.read_text()):
            hits.append(f.name)
    assert hits
