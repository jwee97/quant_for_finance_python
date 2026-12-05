"""Offline illustration of the network harness on the platform's bundled ETF prices (HISTORICAL data, 15 ETFs) and on simulated worlds with a planted truth (SYNTHETIC).

``python scripts/run_network_illustration.py`` writes ``reports/network_illustration.json``. The configuration is the harness default (decided before looking at any result); nothing is tuned. The
protected test and forward segments of ML experiments and the NVDA/MU holdout are not read: only the bundled daily price files are used. A result here is a historical backtest of a configuration
that was fixed in advance on a small universe, judged by the evidence block over all candidates; it is not a claim of alpha.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.framework.data import load_default_bundle  # noqa: E402
from src.network import compare as cp  # noqa: E402
from src.network import sim  # noqa: E402
from src.utils.config import load_config  # noqa: E402


def jsonable(v):
    """Plain JSON: numpy arrays become lists, numpy scalars numbers, NaN / infinity null; anything else unknown is an error (nothing is silently turned into a string)."""
    if isinstance(v, dict):
        return {str(k): jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return jsonable(v.tolist())
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        return float(v) if np.isfinite(v) else None
    if v is None or isinstance(v, str):
        return v
    if isinstance(v, (pd.Timestamp,)):
        return str(v.date())
    raise TypeError(f"cannot serialise {type(v).__name__}")


def summarise(out: dict) -> dict:
    rows = {}
    for k, r in out["rows"].items():
        ia = r.get("incremental_alpha_vs_benchmarks") or {}
        rows[k] = {"family": r["family"], "net_sharpe": r["net_sharpe"], "gross_sharpe": r["gross_sharpe"], "net_sharpe_lag0": r["net_sharpe_lag0"], "annual_turnover": r["annual_turnover"], "cost_drag_ann": r["cost_drag_ann"],
                   "rank_ic": r["rank_ic_next_day"].get("mean"), "rank_ic_t": r["rank_ic_next_day"].get("t"), "alpha_vs_benchmarks_ann": ia.get("alpha_annualised"), "alpha_t": ia.get("t"),
                   "mean_abs_book_beta": r["factor_neutrality"].get("mean_abs_book_beta"), "capacity": r["capacity"].get("capacity"), "cost_sensitivity": r["cost_sensitivity"]}
    ev = out["evidence"] or {}
    return {"rows": rows, "e_bh_rejected": ev.get("sequential", {}).get("e_bh", {}).get("n_rejected"), "white_rc_p": (ev.get("fixed_sample", {}).get("white_reality_check") or {}).get("p_value"),
            "spa_p": (ev.get("fixed_sample", {}).get("hansen_spa") or {}).get("p_value"), "dsr_best": (ev.get("fixed_sample", {}).get("deflated_sharpe_best") or {}), "pbo": (ev.get("fixed_sample", {}).get("pbo_cscv") or {}),
            "n_aligned_obs": ev.get("n_aligned_obs"), "best_by_mean": ev.get("best_by_mean"), "notes": out["notes"]}


def main() -> None:
    cfg = cp.HarnessConfig()
    result: dict = {"config": __import__("dataclasses").asdict(cfg), "note": "harness defaults; no tuning"}
    bundle = load_default_bundle(load_config(), with_macro=False)
    ret = bundle.prices.pct_change().iloc[1:].dropna(how="any")
    adv = (bundle.volume * bundle.prices).rolling(60, min_periods=20).mean().shift(1).reindex(ret.index)[ret.columns] if bundle.volume is not None else None
    out = cp.run_harness(ret, None, None, cfg, adv)
    result["platform_etfs"] = {"label": "HISTORICAL: 15 bundled ETFs, daily adjusted closes", "first": str(ret.index[0].date()), "last": str(ret.index[-1].date()), "n_rows": int(len(ret)), "assets": list(ret.columns), **summarise(out)}
    worlds = {"null_world": dict(kappa=0.0), "spillover_world": dict(kappa=0.3, dynamics="spillover"), "reversion_world": dict(kappa=0.08, dynamics="reversion")}
    result["simulated"] = {}
    for name, kw in worlds.items():
        s = sim.simulate_network_panel(n_obs=1800, n_assets=16, density=0.2, strength=0.6, seed=1, **kw)
        for resid in ("pca", "ts"):
            c = cp.HarnessConfig(network_residuals=resid)
            o = cp.run_harness(s["returns"], s["factors"] if resid == "ts" else None, None, c)
            result["simulated"][f"{name}/{resid}"] = {"label": s["label"] + f"; network residuals: {resid}" + ("; true factors given (oracle)" if resid == "ts" else ""), **summarise(o)}
    out_path = ROOT / "reports" / "network_illustration.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(jsonable(result), indent=1))
    print("wrote", out_path)


if __name__ == "__main__":
    main()
