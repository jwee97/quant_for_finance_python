"""Data contexts for the Alpha Lab expansion kinds: a seeded synthetic alpha world or the platform's bundled prices (train and validation segments only)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..alphalab import ic as icm
from ..alphalab.discover import signal_library
from ..alphalab.world import simulate_alpha_world
from .alpha_ml_common import Fld, compound_forward, platform_prices, split_names
from .api import ApiError
from .integration_inputs import PANEL_ORIGINS, align_signal_panel, parse_signal_panel
from src.utils.timeparse import as_datetime_index

LIB = ["mom_63", "mom_126", "mom_252", "rev_5", "rev_10", "rev_21", "lowvol_21", "lowvol_63", "lowvol_126", "trend_50", "trend_100", "trend_200", "high_126", "high_252"]
SIM_SIGNALS = ["signal_0", "signal_1", "signal_2", "signal_3"]
SIGNAL_OPTIONS = ["auto", "auto2"] + LIB + SIM_SIGNALS
CAPS = {"assets": 200, "days": 3000, "signals": 14, "boot": 400, "reps": 80, "assets_x_days": 600_000}

SOURCE = Fld("source", "Data", "select", "simulated", options=["simulated", "platform"], help="simulated: a seeded world with a known truth; platform: the bundled daily prices (train and validation segments only)")
WORLD = [
    Fld("n_assets", "Assets in the simulated world", "int", 60, 20, CAPS["assets"], show=("source", ["simulated"])),
    Fld("n_days", "Days in the simulated world", "int", 1000, 300, CAPS["days"], show=("source", ["simulated"])),
    Fld("strength", "Loading b of signal_0 on the next return (signal_1 gets 3/4 of it, signal_2 none; signal_3 is a noisy copy of signal_0 with no loading of its own)", "number", 0.05, 0.0, 0.3, show=("source", ["simulated"]), help="population IC of signal_0 is b / sqrt(1 + 1.5625 b^2)"),
    Fld("phi", "Persistence of signal_0 (AR(1) coefficient)", "number", 0.9, 0.0, 0.99, show=("source", ["simulated"])),
    Fld("seed", "Seed", "int", 0, 0, 10 ** 6),
]
HORIZON = Fld("horizon", "Forward horizon (periods)", "int", 1, 1, 63)


def wc(p: dict) -> float:
    """Relative cost of building the data context: 1 at the largest simulated world (200 assets x 3000 days); a small constant on the platform's bundled prices."""
    return p["n_assets"] * p["n_days"] / 6e5 if p.get("source") == "simulated" else 0.2


def signal_field(label: str = "Signal", key: str = "signal", default: str = "auto") -> Fld:
    return Fld(key, label, "select", default, options=SIGNAL_OPTIONS, help="auto: signal_0 in a simulated world, mom_126 on the platform's prices; auto2: signal_1, lowvol_63")


def signals_field(key: str = "signals", default: str = "auto", label: str = "Signals (names, comma separated)") -> Fld:
    return Fld(key, label, "text", default, hi=200, help="auto: all three simulated signals, or six library signals on the platform's prices. Library: " + ", ".join(LIB))


@dataclass
class Ctx:
    source: str
    prices: pd.DataFrame
    returns: pd.DataFrame
    signals: dict
    forward: pd.DataFrame
    horizon: int
    description: str
    truth: dict | None = None
    world: dict | None = None
    info: dict | None = None
    seed: int = 0

    @property
    def sim(self) -> bool:
        return self.source == "simulated"

    def pick(self, name: str) -> tuple[str, pd.DataFrame]:
        if name == "auto":
            name = "signal_0" if self.sim else "mom_126"
        elif name == "auto2":
            name = "signal_1" if self.sim else "lowvol_63"
        if name not in self.signals:
            raise ApiError(f"signal '{name}' is not available on this data source ({'signal_0 to signal_3' if self.sim else 'the library names'})")
        return name, self.signals[name]

    def pick_many(self, text: str, lo: int = 2, hi: int = 8) -> dict:
        names = split_names(text, hi) if text.strip() and text.strip() != "auto" else (SIM_SIGNALS if self.sim else ["mom_63", "mom_252", "rev_21", "lowvol_63", "trend_100", "high_252"])[:hi]
        if not lo <= len(names) <= hi:
            raise ApiError(f"give {lo} to {hi} signal names")
        out = {}
        for n in names:
            if n not in self.signals:
                raise ApiError(f"signal '{n}' is not available on this data source")
            out[n] = self.signals[n]
        return out


EXTERNAL_FIELDS = [
    Fld("ext_signal_text", "External signal panel 'YYYY-MM-DD|SPY:1.2,TLT:-0.4;...' (used when the signal is 'external'; platform data only)", "text", "", hi=120000, show=("signal", ["external"]),
        help="handed over from another workspace (the Fundamentals Lab): one row per date, one value per asset of the platform book. Refused when dated after the last day of the book or when it names an asset the book does not hold."),
    Fld("ext_signal_origin", "What the external signal is (a label; 'historical' is accepted only with a valid panel token)", "select", "typed", options=list(PANEL_ORIGINS), show=("signal", ["external"]), help="historical: computed from platform data; simulated: from a seeded world; typed: numbers you wrote. Labelled in the result; none of them is evidence of alpha."),
    Fld("ext_signal_ref", "Reference of the study that produced the signal (optional label)", "text", "", hi=60, show=("signal", ["external"])),
    Fld("ext_signal_token", "Panel token issued by the Fundamentals Lab (proves a 'historical' origin)", "text", "", hi=2000, show=("signal", ["external"]),
        help="an HMAC over the exact panel text, its origin and the statement book it came from, verified here. Without a valid token a panel can be scored only as typed or simulated and is never passed on as historical; a declared origin never overrides the token."),
]
EXTERNAL_KINDS = ("cross_section", "time_series", "conditional", "decay", "turnover", "breakeven")          # analyses that take one named signal and never write to the prospective ledger


def resolve_panel_origin(p: dict) -> tuple[str, bool, str]:
    """``(origin, verified, note)`` of the external panel of the request, decided HERE from a token the Fundamentals Lab signed, never from the declared ``ext_signal_origin`` alone.

    * a token that is present must verify for exactly this panel text (else the request is refused with the reason: forged, edited, other key, expired, or issued for another panel); its signed origin is the origin;
    * no token: ``historical`` is refused (only the Fundamentals Lab can prove it); ``typed`` and ``simulated`` are accepted as labels, unverified."""
    from ..fundamentals.lab import panelseal as PS

    declared = str(p.get("ext_signal_origin", "typed"))
    token = str(p.get("ext_signal_token", "") or "").strip()
    if token:
        try:
            payload = PS.verify_panel_token(token, str(p["ext_signal_text"]))
        except PS.PanelTokenError as error:
            raise ApiError(f"ext_signal_token refused: {error}") from None
        note = f" The declared origin '{declared}' was ignored: the signed origin is '{payload['origin']}'." if declared != payload["origin"] else ""
        return payload["origin"], True, note
    if declared == "historical":
        raise ApiError("ext_signal_origin 'historical' needs ext_signal_token, the panel token the Fundamentals Lab signs for the exact panel (a declared origin is a label the sender writes and proves nothing); "
                       "score the panel as 'typed' or 'simulated' without a token")
    return declared, False, ""


def attach_external(ctx: "Ctx", p: dict) -> "Ctx":
    """Add the external signal panel of the request to ``ctx.signals['external']`` for a sealed platform book, point in time (see :func:`integration_inputs.align_signal_panel`). Simulated worlds are refused: their
    assets are not the panel's. The panel never reaches the prospective ledger: the ledger kinds do not offer 'external' and take no panel."""
    if ctx.source != "platform":
        raise ApiError("an external signal is accepted only on the platform's sealed book (source platform): a simulated world has its own assets and a typed table has no calendar to check the signal dates against")
    if not str(p.get("ext_signal_text", "")).strip():
        raise ApiError("signal 'external' needs ext_signal_text: the panel 'YYYY-MM-DD|asset:value,...;...'")
    origin, verified, origin_note = resolve_panel_origin(p)
    panel = parse_signal_panel(p["ext_signal_text"])
    aligned, rec = align_signal_panel(panel, as_datetime_index(ctx.prices.index), list(ctx.prices.columns), int(p.get("horizon", 1)))
    rec = {**rec, "origin": origin, "origin_verified_by_token": verified}
    ctx.signals = {**ctx.signals, "external": aligned}
    ref = str(p.get("ext_signal_ref", "")).strip()
    moved = f"; {rec['n_moved']} non-trading date(s) moved to the NEXT trading day" if rec["n_moved"] else ""
    ctx.description += (f" EXTERNAL SIGNAL ({origin}{', ' + ref if ref else ''}; origin {'VERIFIED by the Fundamentals Lab panel token' if verified else 'NOT verified: a label only, never passed on as historical'}): {rec['dates']} date(s) {rec['first']} to {rec['last']} on {rec['assets']} assets, dated no later than the book's last day{moved}. "
                        "ICs are computed only on the dates the panel supplies; the HAC lags assume consecutive dates, so a sparse panel's statistics are approximate. This signal is never committed to the prospective ledger." + origin_note)
    ctx.info = {**(ctx.info or {}), "external_signal": rec}
    return ctx


def make_ctx(app, p: dict, extra_world: dict | None = None, min_assets: int = 5) -> Ctx:
    ctx = _make_ctx(app, p, extra_world, min_assets)
    return attach_external(ctx, p) if p.get("signal") == "external" else ctx


def _make_ctx(app, p: dict, extra_world: dict | None = None, min_assets: int = 5) -> Ctx:
    src = p.get("source", "simulated")
    h = int(p.get("horizon", 1))
    seed = int(p.get("seed", 0))
    if src == "simulated":
        n, T = int(p.get("n_assets", 60)), int(p.get("n_days", 1000))
        if n * T > CAPS["assets_x_days"]:
            raise ApiError(f"n_assets x n_days = {n * T} exceeds {CAPS['assets_x_days']}")
        b = float(p.get("strength", 0.05))
        kw = dict(n_assets=n, n_days=T, betas=(b, 0.75 * b, 0.0, 0.0), phi=(float(p.get("phi", 0.9)), 0.5, 0.5, 0.5), redundant_of={3: 0}, redundancy_noise=0.35, seed=seed)
        kw.update(extra_world or {})
        w = simulate_alpha_world(**kw)
        ret = w["returns"]
        desc = f"SIMULATED alpha world: {n} assets, {T} days, loadings {kw['betas']}, seed {seed}. Truth: population one-period IC of signal_0 = {w['truth']['population_ic_one_period'][0]:.4f}."
        return Ctx("simulated", w["prices"], ret, w["signals"], compound_forward(ret, h), h, desc, w["truth"], w, None, seed)
    px, info = platform_prices(app, min_assets=min_assets)
    if px.shape[1] > CAPS["assets"]:
        px = px.iloc[:, :CAPS["assets"]]
    ret = px.pct_change()
    lib = signal_library(px)
    desc = f"HISTORICAL: {px.shape[1]} assets, {info['first']} to {info['last']} (train and validation segments of the default plan; the protected test segment starts {info['protected_segments_start']} and is not read)."
    return Ctx("platform", px, ret, lib, compound_forward(ret, h), h, desc, None, None, info, seed)


def ic_series(ctx: Ctx, signal: pd.DataFrame, method: str = "spearman", min_assets: int = 5) -> pd.Series:
    return icm.ic_series(signal, ctx.forward, method, min_assets).dropna()
