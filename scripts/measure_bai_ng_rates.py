"""Selection rates of the three Bai-Ng criteria on planted factor panels (documents the IC3 finding of P29.4.01). Synthetic data. Writes reports/ts_bai_ng_rates.json."""
import sys, json
import numpy as np, pandas as pd
sys.path.insert(0, ".")
from tests.test_verify_phase2_wave4r_bvar_dfm import factor_panel
from src.econometrics.factor import bai_ng_criteria
out = {}
for N, T, r in ((100, 200, 3), (200, 200, 3), (300, 300, 3), (50, 100, 3), (100, 200, 5)):
    R = 200; ok = {"ic1": 0, "ic2": 0, "ic3": 0}
    for s in range(R):
        _, _, X = factor_panel(N, T, r, 9000 + s)
        tab = bai_ng_criteria(pd.DataFrame(X), 8 if r < 5 else 10)
        for c in ok:
            ok[c] += int(tab[c].idxmin()) == r
    out[f"N={N},T={T},r={r}"] = {c: v / R for c, v in ok.items()}
    print(N, T, r, out[f"N={N},T={T},r={r}"], flush=True)
json.dump(out, open("reports/ts_bai_ng_rates.json", "w"), indent=2)
