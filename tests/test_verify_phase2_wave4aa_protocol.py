"""Wave 4aa INDEPENDENT verification, P29.1.02 (fair benchmark protocol). Fresh synthetic history (seeds 88900xxx). The literal row requires the protocol to be 'registered as a task-family entry in the benchmark
policy registry' (OWNER DECISION on new policy family). The registry is src/benchmarks/policy.py, which the implementer may not edit without the owner; the strict xfail pin documents that this clause is unmet."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.benchmarks import policy as bpolicy
from src.forecast import evaluate as ev
from src.forecast.base import History
from src.forecast.registry import METHODS
from src.forecast.ts_baselines import ARBic

KW = dict(horizon=5, n_origins=12, n_paths=60, refit_days=63, step=7)


def hist(seed=88900001, n=1400):
    rng = np.random.default_rng(seed)
    return History(100 * np.exp(np.cumsum(rng.standard_normal(n) * 0.01)), pd.bdate_range("2014-01-01", periods=n))


def test_formal_tier_without_baselines_fails_closed_and_with_a_missing_rung_too():
    with pytest.raises(ev.ProtocolError, match="fail closed"):
        ev.evaluate_fair(hist(), {"rm": METHODS["riskmetrics"]}, **KW)
    b = ev.default_baselines()
    b.pop("drift")
    with pytest.raises(ev.ProtocolError, match="missing \\['drift'\\]"):
        ev.evaluate_fair(hist(), {"rm": METHODS["riskmetrics"]}, baselines=b, **KW)
    b = ev.default_baselines()
    b["random_walk"] = ARBic()
    with pytest.raises(ev.ProtocolError, match="not another model under its name"):
        ev.evaluate_fair(hist(), {"rm": METHODS["riskmetrics"]}, baselines=b, **KW)


def test_exploratory_run_is_stamped_unvalidated_and_never_promotion_eligible_and_formal_run_has_no_policy_verdict():
    e = ev.evaluate_fair(hist(), {"rm": METHODS["riskmetrics"]}, tier="exploratory", **KW)
    assert e["status"]["validation_status"] == "unvalidated" and e["status"]["promotion_eligible"] is False and e["status"]["label"].startswith("UNVALIDATED")
    f = ev.evaluate_fair(hist(), {"rm": METHODS["riskmetrics"]}, baselines=ev.default_baselines(), **KW)
    assert f["status"]["policy_registered"] is False and f["status"]["promotion_eligible"] is False


def test_identical_origins_refit_schedule_and_information_set_for_every_model_and_negative_results_retained():
    f = ev.evaluate_fair(hist(), {"rm": METHODS["riskmetrics"]}, baselines=ev.default_baselines(), **KW)
    assert len(set(f["fit_calls"].values())) == 1                      # one common refit schedule
    L = np.asarray(f["loss"], dtype=float) if not isinstance(f["loss"], dict) else None
    assert f["n_complete_origins"] == KW["n_origins"] and set(f["mean_loss"]) == set(f["models"])
    assert "retained" in f["negative_results"]
    # the losses do not depend on which other models are in the run (no shared mutable state): drop the extra rung
    g = ev.evaluate_fair(hist(), {"rm": METHODS["riskmetrics"]}, baselines={k: v for k, v in ev.default_baselines().items() if k != "ridge_ar"}, **KW)
    for k in g["models"]:
        assert g["mean_loss"][k] == pytest.approx(f["mean_loss"][k], rel=1e-12)


def test_policy_registry_source_is_untouched_by_wave_4aa():
    import subprocess
    out = subprocess.run(["git", "diff", "--stat", "bc1a90e^", "HEAD", "--", "src/benchmarks/policy.py"], capture_output=True, text=True).stdout
    assert out.strip() == ""


@pytest.mark.xfail(strict=True, reason="PIN P29.1.02 policy: the literal row requires a task-family entry for time-series forecasting in the benchmark policy registry (eligible baselines random walk, drift, AR(p) by BIC, HAR; "
                                        "metrics CRPS/pinball/QLIKE; DM/MCS). None is registered (src/benchmarks/policy.py not edited: OWNER DECISION). Fails under --runxfail.")
def test_pin_a_time_series_forecast_task_family_is_registered_in_the_benchmark_policy_registry():
    ids = set(bpolicy.POLICIES)
    assert any(i.startswith("ts.") for i in ids), sorted(ids)
