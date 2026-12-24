"""Differential battery of round 13: the valid baseline call of every callable that gained a ``checked_counts`` guard in round 13 (101 with a deterministic, non-failing baseline), hashed on the tree before
the round (ff9a184) and stored in ``time_round13_tip_battery.json``. ``run()`` replays them on the current tree: a guard that refused a legitimate value, or changed a result, shows as a difference. The
baseline arguments are the reviewed autoprobe ones (``time_autoprobe_fixtures``), so this also checks that the fixtures still call every guarded function validly."""
from __future__ import annotations

import hashlib
import warnings

import numpy as np
import pandas as pd


def _h(x):
    try:
        if isinstance(x, (pd.DataFrame, pd.Series)):
            return hashlib.md5(pd.util.hash_pandas_object(x, index=True).to_numpy().tobytes()).hexdigest()
        if isinstance(x, np.ndarray):
            return hashlib.md5(np.ascontiguousarray(x).tobytes()).hexdigest()
        if isinstance(x, dict):
            return {str(k): _h(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_h(v) for v in x]
        if isinstance(x, float):
            return round(x, 9)
    except Exception:                                                                          # noqa: BLE001
        pass
    return str(x)[:200]


def run(keys) -> dict:
    from tests import time_autoprobe as ap

    warnings.filterwarnings("ignore")
    wanted = {"src." + k for k in keys}
    targets, _ = ap.discover()
    out = {}
    for t in targets:
        if t.key not in wanted:
            continue
        try:
            out[t.key.replace("src.", "", 1)] = _h(ap._call(t, ap._build_args(t, None)))         # noqa: SLF001
        except BaseException as exc:                                                           # noqa: BLE001
            out[t.key.replace("src.", "", 1)] = "ERR:" + type(exc).__name__
    return out
