"""Data contexts and helpers for the ML Lab expansion kinds: a seeded synthetic panel with a known truth, or the platform's bundled prices (train and validation segments only; the protected test and forward
segments are never read), plus the run manifest (request hash, data hash, seed, library versions) that makes a result reproducible and checkable."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from ..mllab import core as cm
from .alpha_ml_common import Fld, Result, platform_prices, split_names
from .api import ApiError

TRUTHS = ["linear", "nonlinear", "mixed", "null"]
CAPS = {"rows": cm.MAX_ROWS, "assets": 100, "days": 1500, "features": 12, "horizon": 21}
SOURCE = Fld("source", "Data", "select", "simulated", options=["simulated", "platform"], help="simulated: a seeded panel with a known truth; platform: the bundled daily prices (train and validation segments only)")
DATA = [
    SOURCE,
    Fld("truth", "Simulated truth", "select", "linear", options=TRUTHS, help="linear: weighted sum of informative features; nonlinear: interaction and even threshold (invisible to linear models); mixed; null: nothing to find", show=("source", ["simulated"])),
    Fld("strength", "Simulated signal-to-noise s (population corr = s / sqrt(1 + s^2))", "number", 0.3, 0.0, 1.5, show=("source", ["simulated"])),
    Fld("n_assets", "Simulated assets", "int", 30, 10, CAPS["assets"], show=("source", ["simulated"])),
    Fld("n_days", "Simulated dates", "int", 500, 250, CAPS["days"], show=("source", ["simulated"])),
    Fld("n_features", "Simulated features", "int", 6, 3, CAPS["features"], show=("source", ["simulated"])),
    Fld("horizon", "Label horizon (periods)", "int", 1, 1, CAPS["horizon"]),
    Fld("seed", "Seed", "int", 0, 0, 10 ** 6),
]
MODEL_OPTIONS = list(cm.MODEL_NAMES)


def model_field(key: str = "model", default: str = "ridge", label: str = "Model") -> Fld:
    return Fld(key, label, "select", default, options=MODEL_OPTIONS)


def models_field(default: str = "ridge, forest, gbm", key: str = "models", label: str = "Models (comma separated)") -> Fld:
    return Fld(key, label, "text", default, hi=120, help="from: " + ", ".join(MODEL_OPTIONS))


def parse_models(text: str, lo: int = 1, hi: int = 6) -> list[str]:
    names = split_names(text, hi)
    bad = [n for n in names if n not in cm.MODEL_NAMES]
    if bad or not lo <= len(names) <= hi:
        raise ApiError(f"give {lo} to {hi} model names from {list(cm.MODEL_NAMES)}")
    return names


def panel_cost(p: dict) -> float:
    """Relative size of the panel a request builds (1 = the cap of 60,000 rows)."""
    return (p["n_assets"] * p["n_days"] / cm.MAX_ROWS) if p.get("source", "simulated") == "simulated" else 0.3


def make_panel(app, p: dict, **over) -> cm.Panel:
    src = p.get("source", "simulated")
    h = int(p.get("horizon", 1))
    if src == "simulated":
        n, T = int(p.get("n_assets", 30)), int(p.get("n_days", 500))
        if n * T > cm.MAX_ROWS:
            raise ApiError(f"n_assets x n_days = {n * T} exceeds {cm.MAX_ROWS} rows (the ML lab trains models inside walk-forward loops)")
        kw = dict(n_assets=n, n_days=T, n_features=int(p.get("n_features", 6)), n_true=min(3, int(p.get("n_features", 6))), truth=p.get("truth", "linear"), strength=float(p.get("strength", 0.3)), horizon=h, seed=int(p.get("seed", 0)))
        kw.update(over)
        panel = cm.simulate_panel(**kw)
        panel.features_info = {"description": f"SIMULATED panel: {n} assets, {T} dates, {kw['n_features']} features, truth '{kw['truth']}', signal-to-noise {kw['strength']}, horizon {h}, seed {kw['seed']}. {panel.truth['note']}"}
        return panel
    px, info = platform_prices(app, min_assets=5, min_days=500)
    px = px.iloc[:, :cm.MAX_ROWS // max(len(px), 1)] if px.shape[1] * len(px) > cm.MAX_ROWS else px
    target = str(p.get("target", "excess_ret"))
    groups = None
    if target == "sector_ret":                                                # the platform's group map: static (asset classes of the bundle), NOT point in time: the panel records that
        try:
            full = dict(app.builder.default_bundle().group or {})
        except Exception:                                                     # noqa: BLE001
            full = {}
        groups = {a: full[a] for a in px.columns if full.get(a)}
        if not groups:
            raise ApiError("sector_ret needs a group map and the platform bundle has none for these assets: refused (fail closed)")
    try:
        panel = cm.platform_panel(px, h, target=target, groups=groups)
    except ValueError as exc:
        raise ApiError(str(exc)) from None
    try:                                                                      # the raw bundle prices over the window the panel read: what a benchmark ladder fingerprints, and what a training request fingerprints the same way
        raw = app.builder.default_bundle().prices.astype(float)
        panel.prices = raw.loc[px.index[0]:px.index[-1], list(px.columns)]
    except Exception:                                                         # noqa: BLE001
        panel.prices = px
    if panel.n_rows > cm.MAX_ROWS:
        raise ApiError(f"the platform panel has {panel.n_rows} rows, above the {cm.MAX_ROWS} cap")
    panel.features_info = {"description": f"HISTORICAL panel: {px.shape[1]} assets, {info['first']} to {info['last']} (train and validation segments of the default plan; the protected test segment starts {info['protected_segments_start']} and is not read), "
                                         f"8 price features rank-normalised within each date, label = demeaned {h}-day forward return.", "first": info["first"], "last": info["last"]}
    return panel


def manifest(kind: str, params: dict, panel: cm.Panel | None) -> dict:
    """Reproducibility record: a hash of the request, a hash of the data actually used, the seed and the library versions. The same request on the same data yields the same hashes; a changed byte shows."""
    import scipy
    import sklearn

    req = hashlib.sha256(json.dumps({"kind": kind, "params": params}, sort_keys=True, default=str).encode()).hexdigest()[:16]
    dh = None
    if panel is not None:
        dh = cm.panel_fingerprint(panel)
    return {"request_hash": req, "data_hash": dh, "seed": params.get("seed"), "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
            "reading": "identical request and data hashes mean the numbers can be reproduced exactly; a different data hash with the same request means the data changed"}


def result(blocks: list, panel: cm.Panel | None, kind: str, p: dict, reading: str = "", warnings=None, notes=None, source: str | None = None) -> Result:
    src = source or (panel.source if panel is not None else "simulated")
    desc = panel.features_info.get("description", "") if panel is not None else ""
    return Result(blocks, src, desc, reading, warnings or [], notes or [], {"manifest": manifest(kind, p, panel)})


def wf_cost(model: str) -> float:
    """Seconds per 10,000 rows of one purged walk-forward of a model (measured on this code at 30,000 and 150,000 rows, single thread, upper of the two; the estimates built on it carry a margin)."""
    return {"naive": 0.02, "ridge": 0.07, "lasso": 0.5, "enet": 0.6, "tree": 0.5, "forest": 8.0, "gbm": 0.7, "mlp": 4.0, "rff": 0.5}.get(model, 8.0)


def r10k(p: dict) -> float:
    """Rows of the panel a request builds, in units of 10,000 (the platform's panel is about 8,000 rows on the bundled prices)."""
    return p["n_assets"] * p["n_days"] / 1e4 if p.get("source", "simulated") == "simulated" else 0.8


def names_of(text: str) -> list:
    return [t for t in text.replace(";", ",").split(",") if t.strip()]


def parse_groups(text: str, panel: cm.Panel) -> dict:
    """``name: f0 | f1 ; other: f3 | f4`` -> {name: [f0, f1], ...}. ``auto``: simulated, the informative features and the rest; platform, returns / volatility / trend families."""
    cols = list(panel.X.columns)
    if text.strip() in ("", "auto"):
        if panel.source == "simulated":
            inf = [c for c in panel.truth.get("informative", []) if c in cols]
            rest = [c for c in cols if c not in inf]
            g = {"informative": inf, "noise": rest} if inf and rest else {"all_but_first": cols[1:], "first": cols[:1]}
            return {k: v for k, v in g.items() if v}
        return {"returns": ["ret_1", "ret_5", "ret_21", "ret_63"], "volatility": ["vol_21", "vol_63"], "trend": ["mom_252_21", "dist_high_126"]}
    out = {}
    for part in text.split(";"):
        if ":" not in part:
            raise ApiError("groups look like  name: f0 | f1 ; other: f3")
        name, fs = part.split(":", 1)
        feats = [f.strip() for f in fs.split("|") if f.strip()]
        bad = [f for f in feats if f not in cols]
        if not name.strip() or not feats or bad:
            raise ApiError(f"unknown or empty group; features are {cols}")
        out[name.strip()] = feats
    if not 1 <= len(out) <= 8:
        raise ApiError("1 to 8 groups")
    return out
