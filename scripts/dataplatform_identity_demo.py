"""Regenerates the observations of PHASE_II_WAVE1_READINESS section 2.3 with the new ``dataplatform.identity.dataset_hash`` next to the current ExperimentManager data key and the prototype
``ml.provenance.input_manifest``. Read-only, deterministic, no database, no network: ``python scripts/dataplatform_identity_demo.py [--json]``."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.dataplatform import identity as ident  # noqa: E402
from src.framework.data import MarketBundle  # noqa: E402
from src.ml import provenance as pv  # noqa: E402


def observations() -> list[dict]:
    idx = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(0)
    px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.01, (400, 3)), axis=0)), index=idx, columns=list("ABC"))

    def make(**over) -> MarketBundle:
        base = dict(prices=px, returns=px.pct_change().fillna(0.0), investable=pd.DataFrame(True, index=idx, columns=px.columns), volume=pd.DataFrame(1e6, index=idx, columns=px.columns),
                    macro=pd.DataFrame({"vix": np.linspace(10, 30, 400)}, index=idx), macro_meta={"vix": {"release_lag_days": 1}}, asset_class={c: "equity" for c in px.columns}, name="demo")
        base.update(over)
        return MarketBundle(**base)

    key = lambda b: f"{b.name}|{b.prices.shape}|{b.index[0].date()}|{b.index[-1].date()}|{b.as_market().data_version}"
    ref = make()
    px_old = px.copy()
    px_old.iloc[10, 0] *= 1.5
    macro2 = ref.macro.copy()
    macro2.iloc[5, 0] += 1.0
    inv2 = ref.investable.copy()
    inv2.iloc[3, 1] = False
    cases = [("one price changed in row 10 of 400 (outside the last 250 rows)", make(prices=px_old), True),
             ("every volume value changed", make(volume=ref.volume + 5.0), True),
             ("one macro value changed (restated)", make(macro=macro2), True),
             ("macro release lag changed 1 -> 5 days", make(macro_meta={"vix": {"release_lag_days": 5}}), True),
             ("one investable flag changed", make(investable=inv2), True),
             ("asset class label changed", make(asset_class={c: "etf" for c in px.columns}), True),
             ("bundle renamed only (contents identical)", make(name="renamed"), False)]
    out = []
    for label, b, should_change in cases:
        legacy_same = key(b) == key(ref)
        proto_same = pv.input_manifest(b)["sha256"] == pv.input_manifest(ref)["sha256"]
        new_same = ident.bundle_dataset_hash(b) == ident.bundle_dataset_hash(ref)
        out.append({"edit": label, "legacy_key_unchanged": legacy_same, "prototype_hash_unchanged": proto_same, "dataset_hash_unchanged": new_same, "dataset_hash_correct": new_same != should_change})
    return out


def main() -> int:
    rows = observations()
    if "--json" in sys.argv:
        print(json.dumps(rows, indent=1))
    else:
        yn = lambda b: "yes" if b else "no"
        print("| Edit of a 400 x 3 synthetic bundle | Legacy data key unchanged | Prototype hash unchanged | dataset_hash unchanged | dataset_hash behaves correctly |\n|---|---|---|---|---|")
        for r in rows:
            print(f"| {r['edit']} | {yn(r['legacy_key_unchanged'])} | {yn(r['prototype_hash_unchanged'])} | {yn(r['dataset_hash_unchanged'])} | {yn(r['dataset_hash_correct'])} |")
    return 0 if all(r["dataset_hash_correct"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
