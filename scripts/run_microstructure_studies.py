"""Larger synthetic studies behind the Market microstructure card: writes ``reports/microstructure_hawkes_studies.json`` (all simulated; seeds fixed; rerunning gives the same numbers).

    python scripts/run_microstructure_studies.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.microstructure import hawkes as hk  # noqa: E402
from src.microstructure import hawkes_apps as ha  # noqa: E402
from src.microstructure import hawkes_diag as hd  # noqa: E402
from src.webapp.payload import clean  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer replications (smoke run)")
    a = ap.parse_args()
    q = a.quick
    t0 = time.time()
    studies = {}
    studies["spurious_no_excitation"] = hd.spurious_excitation_study(D=2, T=600.0, n_rep=4 if q else 20, seed=2026, true_cross=0.0)
    studies["spurious_with_true_edge"] = hd.spurious_excitation_study(D=2, T=600.0, n_rep=3 if q else 12, seed=2027, true_cross=0.3, include_poisson_control=False)
    studies["spurious_three_components"] = hd.spurious_excitation_study(D=3, T=600.0, n_rep=3 if q else 10, seed=2028, true_cross=0.0, include_poisson_control=False)
    studies["parameter_recovery"] = hd.parameter_recovery(hk.HawkesParams.simple([0.5], [[0.4]], 5.0), [100.0, 400.0] if q else [100.0, 400.0, 1600.0], n_rep=6 if q else 30, seed=2026)
    studies["market_making"] = ha.market_making_study(n_paths=40 if q else 300, T=40.0, seed=2026)
    studies["market_making"].pop("wealth_samples", None)
    studies["execution_timing"] = ha.execution_timing_study(n_paths=100 if q else 1000, seed=2026)
    out = {"command": "python scripts/run_microstructure_studies.py" + (" --quick" if q else ""), "seed": 2026, "seconds": round(time.time() - t0, 1), "studies": studies,
           "notes": ["every study here is SYNTHETIC: simulated events with known parameters; none is calibrated to a market", "the spurious-excitation studies treat the true factor as observed (oracle) and also report a causal proxy"]}
    path = ROOT / "reports" / "microstructure_hawkes_studies.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(clean(out), indent=1, allow_nan=False))
    print("wrote", path, f"in {out['seconds']} s")


if __name__ == "__main__":
    main()
