"""Reproduces the synthetic-truth numbers quoted in docs/bayesian_regimes.md (all simulated; seeds are explicit).

``python scripts/run_regime_studies.py`` -> ``reports/regime_studies.json`` and a printed summary. Each study is run with seed 0 and with 2026 (the API default); the smoothing-bias study is run
for seeds 0..9 and summarised by its mean and range over seeds, because a single seed is a noisy statement.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models import regime_sim as rs  # noqa: E402


def main() -> None:
    out: dict = {"note": "synthetic data; seeds explicit; see docs/bayesian_regimes.md"}
    for seed in (0, 2026):
        d = rs.detection_study(20, 400, 100.0, seed=seed)
        out[f"detection_seed{seed}"] = {k: d[k] for k in ("delay", "precision", "recall", "f1", "false_alarms_per_1000_under_change", "false_alarms_per_1000_null", "n_true_changes", "detected_changes")}
        c = rs.calibration_study(10, 800, seed)
        out[f"calibration_seed{seed}"] = {k: {m: c[k][m] for m in ("ece", "brier", "accuracy_at_0_5")} for k in ("filtered_true_parameters", "filtered_fitted_out_of_sample", "smoothed_true_parameters")}
        h = rs.hazard_recovery_study(8, 800, 60.0, seed)
        out[f"hazard_seed{seed}"] = {"selected": h["selected"], "share_within_factor_2": h["share_within_factor_2"]}
        r = rs.hmm_recovery_study(4, 1500, seed, hsmm=True)
        out[f"hmm_recovery_seed{seed}"] = {k: r[k] for k in ("stay_abs_error", "sigma_abs_error", "hsmm_mean_duration_relative_error")}
    rows = []
    for seed in range(10):
        b = rs.smoothing_bias_demo(40, 500, seed)
        rows.append({"seed": seed, **{k: b["annualised_sharpe"][k]["mean"] for k in ("filtered", "smoothed", "oracle", "buy_and_hold")}, "smoothed_minus_filtered": b["smoothed_minus_filtered"]["mean"], "share_smoothed_better": b["share_of_sims_smoothed_better"]})
    out["smoothing_bias_by_seed"] = rows
    keys = ("filtered", "smoothed", "oracle", "buy_and_hold", "smoothed_minus_filtered", "share_smoothed_better")
    out["smoothing_bias_summary"] = {k: {"mean": float(np.mean([r[k] for r in rows])), "min": float(np.min([r[k] for r in rows])), "max": float(np.max([r[k] for r in rows]))} for k in keys}
    from src.models import regime_breaks as rbk

    out["supf_asymptotic_p1_trim015"] = {str(l): rbk.asymptotic_supf_critical_value(1, 0.15, l, reps=40000, grid=2000, seed=s) for l in (0.10, 0.05, 0.01) for s in (1,)}
    out["supf_asymptotic_p1_trim015_other_seeds_5pct"] = [rbk.asymptotic_supf_critical_value(1, 0.15, 0.05, reps=40000, grid=2000, seed=s) for s in (2, 3, 4)]
    Path("reports").mkdir(exist_ok=True)
    Path("reports/regime_studies.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out["smoothing_bias_summary"], indent=1))
    print(json.dumps({k: v for k, v in out.items() if k.startswith(("detection", "calibration", "hazard", "supf"))}, indent=1, default=float))


if __name__ == "__main__":
    main()
