#!/usr/bin/env python
"""Full-scale Monte Carlo evidence for the sequential methods (``src/validation/sequential_sim.py``): writes reports/sequential_simulations.json.

    python scripts/run_sequential_simulations.py [--seed 2026] [--scale 1.0]

Synthetic data only. The same seed gives the same file (apart from the elapsed-time field).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from src.validation import sequential_sim as sim

ROOT = Path(__file__).resolve().parents[1]


def _plain(o):
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    t0 = time.time()
    out = sim.run_all(seed=a.seed, scale=a.scale)
    out["elapsed_seconds"] = round(time.time() - t0, 1)
    path = ROOT / "reports" / "sequential_simulations.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(_plain(out), indent=1, allow_nan=False))
    print(f"wrote {path.relative_to(ROOT)} in {out['elapsed_seconds']} s")
