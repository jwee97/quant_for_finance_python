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

import numpy as np  # noqa: E402

from src.microstructure import hawkes as hk  # noqa: E402
from src.microstructure import hawkes_sim as hs  # noqa: E402
from src.microstructure import hawkes_apps as ha  # noqa: E402
from src.microstructure import hawkes_diag as hd  # noqa: E402
from src.webapp.payload import clean  # noqa: E402


def _multi_seed_cancellation(seeds, T):
    rows = [ha.cancellation_study(T=T, seed=s, theta_cancel=0.1, std_errors=False) for s in seeds]
    kb, ka = [r["estimated"]["kappa_bid"] for r in rows], [r["estimated"]["kappa_ask"] for r in rows]

    def summ(x):
        x = np.array(x)
        return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "min": float(x.min()), "max": float(x.max())}

    return {"seeds": list(seeds), "T": T, "theta_cancel_true": 0.1, "kappa_true": 1.0, "kappa_bid": summ(kb), "kappa_ask": summ(ka), "per_seed": [{"seed": s, "kappa_bid": a, "kappa_ask": b, "lr_p_value": r["lr_queue_dependence"]["p_value"]} for s, a, b, r in zip(seeds, kb, ka, rows)],
            "lr_queue_dependence_rejected_at_5pct": int(sum(r["lr_queue_dependence"]["p_value"] < 0.05 for r in rows)), "n_seeds": len(seeds)}


def _multi_seed_network(seeds, T):
    rows = [ha.order_book_network_study(T=T, seed=s) for s in seeds]
    pr, rc = np.array([r["edge_recovery"]["precision"] for r in rows]), np.array([r["edge_recovery"]["recall"] for r in rows])
    return {"seeds": list(seeds), "T": T, "precision": {"mean": float(pr.mean()), "min": float(pr.min()), "max": float(pr.max())}, "recall": {"mean": float(rc.mean()), "min": float(rc.min()), "max": float(rc.max())},
            "per_seed": [{"seed": s, **r["edge_recovery"]} for s, r in zip(seeds, rows)], "threshold": 0.05, "n_seeds": len(seeds)}


def _lr_size(n_rep, T, D=2, seed=7000):
    """Rejection rate of the likelihood-ratio test of 'no cross-excitation' when the data are homogeneous Poisson (the null is true), at 5% and 10%, with Wilson intervals."""
    from src.validation.sequential_sim import wilson

    p = []
    for r in range(n_rep):
        rng = np.random.default_rng(seed + r)
        ev = hk.EventData([np.sort(rng.uniform(0, T, rng.poisson(0.9 * T))) for _ in range(D)], T)
        p.append(hd.cross_excitation_lr(ev, None, "shared", 2)["p_value"])
    p = np.array(p)
    out = {"n_rep": n_rep, "T": T, "D": D, "seed": seed}
    for a in (0.05, 0.10):
        k = int((p < a).sum())
        w = wilson(k, n_rep)
        out[f"rejection_at_{int(a * 100)}pct"] = {"count": k, "rate": w[0], "wilson95": [w[1], w[2]]}
    return out


def _gof_size_and_power(n_rep, T, seed=9000):
    """Time-rescaling tests with parameters ESTIMATED from the same events: rejection rates when the model is true (KS and Ljung-Box, 5%) and when a homogeneous-Poisson model is fitted to clustered data."""
    from src.validation.sequential_sim import wilson

    p = hk.HawkesParams.simple([0.5], [[0.5]], 5.0)
    ks_t = lb_t = ks_f = lb_f = 0
    for r in range(n_rep):
        ev = hs.simulate_cluster(p, T, seed=seed + r)
        tr = hd.time_rescaling(ev, hk.fit_mle(ev, max_branching=None, n_starts=2).params)["components"][0]
        ks_t += tr["ks_p_value"] < 0.05
        lb_t += tr["ljung_box"]["p_value"] < 0.05
        pois = hd.time_rescaling(ev, hk.HawkesParams.simple([ev.n / T], [[0.0]], 1.0))["components"][0]
        ks_f += pois["ks_p_value"] < 0.05
        lb_f += pois["ljung_box"]["p_value"] < 0.05

    def w(k):
        r = wilson(int(k), n_rep)
        return {"count": int(k), "rate": r[0], "wilson95": [r[1], r[2]]}

    return {"n_rep": n_rep, "T": T, "seed": seed, "true_model_fitted": {"ks_rejects": w(ks_t), "ljung_box_rejects": w(lb_t)}, "poisson_fitted_to_clustered_data": {"ks_rejects": w(ks_f), "ljung_box_rejects": w(lb_f)},
            "reading": "KS with estimated parameters is conservative (rejects less often than 5% when the model is true); Ljung-Box on rescaled times has low power against a Poisson misfit of clustered data"}


SECTIONS = ("spurious", "recovery", "strategies", "cancellation", "network", "sizes")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer replications (smoke run)")
    ap.add_argument("--only", nargs="*", choices=SECTIONS, help="recompute only these sections and merge them into the existing report")
    a = ap.parse_args()
    q = a.quick
    want = set(a.only or SECTIONS)
    path = ROOT / "reports" / "microstructure_hawkes_studies.json"
    old = json.loads(path.read_text()) if path.exists() and a.only else {}
    studies = dict(old.get("studies", {}))
    t0 = time.time()
    if "spurious" in want:
        studies["spurious_no_excitation"] = hd.spurious_excitation_study(D=2, T=600.0, n_rep=4 if q else 20, seed=2026, true_cross=0.0)
        studies["spurious_with_true_edge"] = hd.spurious_excitation_study(D=2, T=600.0, n_rep=3 if q else 12, seed=2027, true_cross=0.3, include_poisson_control=False)
        studies["spurious_three_components"] = hd.spurious_excitation_study(D=3, T=600.0, n_rep=3 if q else 10, seed=2028, true_cross=0.0, include_poisson_control=False)
    if "recovery" in want:
        studies["parameter_recovery"] = hd.parameter_recovery(hk.HawkesParams.simple([0.5], [[0.4]], 5.0), [100.0, 400.0] if q else [100.0, 400.0, 1600.0], n_rep=6 if q else 150, seed=2026)
    if "strategies" in want:
        studies["market_making"] = ha.market_making_study(n_paths=40 if q else 300, T=40.0, seed=2026)
        studies["market_making"].pop("wealth_samples", None)
        studies["execution_timing"] = ha.execution_timing_study(n_paths=100 if q else 1000, seed=2026)
    if "cancellation" in want:
        studies["cancellation_multi_seed"] = _multi_seed_cancellation(range(3 if q else 8), 250.0)
    if "network" in want:
        studies["order_book_network_multi_seed"] = _multi_seed_network(range(3 if q else 8), 250.0)
    if "sizes" in want:
        studies["lr_test_size_under_poisson"] = _lr_size(40 if q else 300, 300.0)
        studies["time_rescaling_size_and_power"] = _gof_size_and_power(30 if q else 200, 300.0)
    out = {"command": "python scripts/run_microstructure_studies.py" + (" --quick" if q else "") + (" --only " + " ".join(a.only) if a.only else ""), "seed": 2026,
           "seconds": round(time.time() - t0 + (old.get("seconds", 0) if a.only else 0), 1), "studies": studies,
           "notes": ["every study here is SYNTHETIC: simulated events with known parameters; none is calibrated to a market", "the spurious-excitation studies treat the true factor as observed (oracle) and also report a causal proxy",
                     "multi-seed studies use seeds 0..7 (cancellation and order-book network) so the numbers in the docs can be reproduced"]}
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(clean(out), indent=1, allow_nan=False))
    print("wrote", path, f"in {out['seconds']} s")


if __name__ == "__main__":
    main()
