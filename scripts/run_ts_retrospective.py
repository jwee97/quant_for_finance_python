"""Execute the pre-registered retrospective study in docs/phase_ii/ts_retrospective_protocol.md (design fixed there before this was run). Writes reports/ts_retrospective.json. Evidence class: retrospective, descriptive."""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.forecast import evaluate as ev                      # noqa: E402
from src.forecast.base import History                        # noqa: E402
from src.forecast.registry import METHODS                    # noqa: E402
from src.research.ts_forecast import comparison_report, evaluate_fair   # noqa: E402

ASSETS = ("SPY", "TLT", "GLD", "EEM")
CANDS = ("har", "garch", "riskmetrics", "historical")
METRICS = ("crps", "qlike")
# Wave 4c (D7 erratum): every non-benchmark model of a run is DM-tested and Holm-adjusted, baselines included: 4 candidates + (4 baselines - the random-walk benchmark) = 7 hypotheses per run
HYPOTHESES_PER_RUN = len(CANDS) + len(ev.default_baselines()) - 1
SEARCH = len(ASSETS) * len(METRICS) * HYPOTHESES_PER_RUN


def main() -> None:
    out = {"protocol": "docs/phase_ii/ts_retrospective_protocol.md", "evidence_class": "retrospective, descriptive, development sample (not prospective, not a holdout, no alpha claim)", "search_size": SEARCH, "hypotheses_per_run": HYPOTHESES_PER_RUN, "code_version": "Wave 4c (sign-correct skill, full-search size, common refit schedule, full evidence identity)", "runs": []}
    for a in ASSETS:
        df = pd.read_csv(ROOT / "data" / "raw" / f"{a}.csv", parse_dates=["date"]).dropna(subset=["adj_close"])
        h = History(df["adj_close"].to_numpy(float), pd.DatetimeIndex(df["date"]))
        for m in METRICS:
            fair = evaluate_fair(h, {c: METHODS[c] for c in CANDS}, horizon=5, n_origins=120, step=10, refit_days=63, n_paths=400, seed=0, tier="formal", baselines=ev.default_baselines(), primary_metric=m)
            rep = comparison_report(fair, alpha=0.05, n_boot=199, seed=7, search_size=SEARCH)
            out["runs"].append({"asset": a, "metric": m, "first_origin": fair["origin_dates"][0], "last_origin": fair["origin_dates"][-1], "mean_loss": fair["mean_loss"], "failures": fair["failures"], "identity": fair["identity"]["hash"], "report": rep})
            print(a, m, {k: round(v, 5) for k, v in fair["mean_loss"].items()}, flush=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "ts_retrospective.json").write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)), encoding="utf-8")


if __name__ == "__main__":
    main()
