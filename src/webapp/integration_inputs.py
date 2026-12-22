"""Typed, point-in-time parsers for the objects one research workspace hands to another (MASTER_SPEC S10.0.18, S13, S15.2.28, S18): a filtered regime-probability path, an external signal panel and
systemic-risk exposure caps. Each parser REFUSES (``ApiError`` with the reason the page shows) instead of repairing: a path or panel that is smoothed, dated after the window, off the book's calendar, not on the
book's assets, or whose rows do not sum to one is not accepted and nothing is silently filled.

Text formats (the platform's request fields are restricted-charset text, see ``alpha_ml_common.TEXT_RE``):

* regime path   ``YYYY-MM-DD:p1|p2;YYYY-MM-DD:p1|p2;...``  one row per date, one probability per state, FILTERED probabilities (information up to that date only).
* signal panel  ``YYYY-MM-DD|A:1.2,B:-0.3;YYYY-MM-DD|A:0.1,...``  one row per date, ``asset:value`` pairs.
* systemic caps ``SPY:0.10,TLT:0.25``  a maximum weight per asset.
"""

from __future__ import annotations

import datetime
import math
import re

import numpy as np
import pandas as pd

from .api import ApiError
from src.utils.timeparse import as_datetime_index, as_timestamp

MAX_PATH_ROWS = 600
MAX_PANEL_ROWS = 260
MAX_PANEL_ASSETS = 200
NAME_RE = re.compile(r"[A-Za-z0-9_.\-]{1,16}\Z")
PATH_KINDS = ["filtered_realtime", "filtered_insample", "smoothed"]
PATH_KIND_REASON = {
    "filtered_insample": "its parameters were fitted on the whole series (parameter look-ahead): the probabilities are causal in the filter but not tradable; refit with a fit fraction below 1 and hand over the rows after the fitting window",
    "smoothed": "smoothed probabilities use the whole sample including later days: they are retrospective and cannot drive a decision",
}
PANEL_ORIGINS = ["historical", "simulated", "typed"]


def _date(text_: str, what: str) -> pd.Timestamp:
    try:
        return as_timestamp(datetime.date.fromisoformat(text_.strip()))
    except ValueError:
        raise ApiError(f"{what}: {text_.strip()!r} is not a date written YYYY-MM-DD") from None


def _number(text_: str, what: str) -> float:
    try:
        v = float(text_)
    except ValueError:
        raise ApiError(f"{what}: {text_.strip()!r} is not a number") from None
    if not math.isfinite(v):
        raise ApiError(f"{what}: values must be finite")
    return v


# ------------------------------------------------------------------------------------------------------------------------------------------ regime path
def parse_regime_path(path_text: str, path_kind: str, n_states: int | None = None) -> pd.DataFrame:
    """The filtered regime-probability path as a date x state frame. Refuses: a kind that is not ``filtered_realtime`` (with the reason), fewer than 60 or more than 600 rows, dates that do not strictly increase, a
    row that is not a probability vector (entries in [0, 1], sum 1 within 1e-6), a different number of states per row or from ``n_states``."""
    if path_kind != "filtered_realtime":
        raise ApiError(f"the regime path is refused: it is '{path_kind}': " + PATH_KIND_REASON.get(path_kind, "only a real-time filtered path is accepted"))
    rows = [r for r in str(path_text).split(";") if r.strip()]
    if not 60 <= len(rows) <= MAX_PATH_ROWS:
        raise ApiError(f"regime_path_text needs 60 to {MAX_PATH_ROWS} rows 'date:p1|p2' separated by ';' (got {len(rows)})")
    dates, probs = [], []
    for r in rows:
        if ":" not in r:
            raise ApiError(f"regime_path_text: write date:p1|p2 (got {r.strip()!r})")
        d, ps = r.split(":", 1)
        dates.append(_date(d, "regime_path_text"))
        probs.append([_number(x, "regime_path_text") for x in ps.split("|")])
    k = {len(p) for p in probs}
    if len(k) != 1 or not 2 <= next(iter(k)) <= 3:
        raise ApiError("regime_path_text: every row needs the same number of state probabilities, 2 or 3")
    P = np.array(probs, dtype=float)
    if n_states is not None and P.shape[1] != n_states:
        raise ApiError(f"the regime path has {P.shape[1]} states but n_states is {n_states}: the path decides the number of states, set n_states to match")
    if (P < -1e-12).any() or (P > 1 + 1e-12).any() or (np.abs(P.sum(axis=1) - 1.0) > 1e-6).any():
        raise ApiError("regime_path_text: every row must be a probability vector (entries in [0, 1] summing to 1)")
    idx = as_datetime_index(dates)
    if not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ApiError("regime_path_text: dates must strictly increase")
    return pd.DataFrame(np.clip(P, 0.0, 1.0), index=idx, columns=[f"regime_{i}" for i in range(P.shape[1])])


def regime_path_to_text(probs: pd.DataFrame) -> str:
    return ";".join(f"{d.date()}:" + "|".join(f"{v:.6f}" for v in row) for d, row in zip(probs.index, probs.to_numpy()))


def align_regime_path(path: pd.DataFrame, window_index: pd.Index, horizon_days: int = 21) -> tuple[pd.DataFrame, list[str]]:
    """The path restricted to the book's window, point in time. Refuses a path dated AFTER the last day of the window (information from the future), a path none of whose dates is a day of the window, a path ending
    more than 10 window days before the window's end (stale), and fewer than 60 usable rows. Rows before the window start are dropped and said so."""
    notes = []
    if not isinstance(window_index, pd.DatetimeIndex):
        raise ApiError("an external regime path needs dated returns; a table you typed (user_file) has no dates, so the path could not be checked against the window")
    last = window_index[-1]
    if path.index[-1] > last:
        raise ApiError(f"the regime path runs to {path.index[-1].date()}, after the last day of the data window ({last.date()}): that would be information from the future")
    before = path.index < window_index[0]
    if before.any():
        notes.append(f"{int(before.sum())} path row(s) before the window start {window_index[0].date()} were not used")
        path = path.loc[~before]
    off = path.index.difference(window_index)
    if len(off):
        raise ApiError(f"{len(off)} date(s) of the regime path are not days of the data window (first: {off[0].date()}): the path must come from the same calendar as the book's returns")
    if len(path) < 60:
        raise ApiError(f"only {len(path)} path rows fall in the window; at least 60 are needed")
    gap = int(window_index.get_loc(last) - window_index.get_loc(path.index[-1]))
    if gap > 10:
        raise ApiError(f"the regime path ends {gap} days before the end of the window ({path.index[-1].date()} against {last.date()}): the regime would be stale at the decision date")
    if gap:
        notes.append(f"the path ends {gap} day(s) before the window end: the last filtered probabilities are carried forward by the transition matrix estimated from the path")
    return path, notes


# ------------------------------------------------------------------------------------------------------------------------------------------ signal panel
def parse_signal_panel(panel_text: str) -> pd.DataFrame:
    """A date x asset panel from ``date|A:v,B:v;...``: refuses rows that do not parse, repeated dates or assets, non-finite values, more than 260 rows or 200 assets."""
    rows = [r for r in str(panel_text).split(";") if r.strip()]
    if not 1 <= len(rows) <= MAX_PANEL_ROWS:
        raise ApiError(f"ext_signal_text needs 1 to {MAX_PANEL_ROWS} rows 'date|asset:value,asset:value' separated by ';' (got {len(rows)})")
    data: dict = {}
    for r in rows:
        if "|" not in r:
            raise ApiError(f"ext_signal_text: write date|asset:value,... (got {r.strip()[:40]!r})")
        d, body = r.split("|", 1)
        ts = _date(d, "ext_signal_text")
        if ts in data:
            raise ApiError(f"ext_signal_text: the date {ts.date()} appears twice")
        row = {}
        for pair in [x for x in body.split(",") if x.strip()]:
            if ":" not in pair:
                raise ApiError(f"ext_signal_text: write asset:value (got {pair.strip()!r})")
            name, val = pair.rsplit(":", 1)
            name = name.strip()
            if not NAME_RE.match(name) or name in row:
                raise ApiError(f"ext_signal_text: {name!r} is not a valid or is a repeated asset name")
            row[name] = _number(val, f"ext_signal_text {name}")
        if len(row) < 5:
            raise ApiError(f"ext_signal_text: the row of {ts.date()} has {len(row)} assets; a cross-section needs at least 5")
        data[ts] = row
    panel = pd.DataFrame.from_dict(data, orient="index").sort_index()
    if panel.shape[1] > MAX_PANEL_ASSETS:
        raise ApiError(f"ext_signal_text names {panel.shape[1]} assets (limit {MAX_PANEL_ASSETS})")
    return panel


def panel_to_text(panel: pd.DataFrame) -> str:
    out = []
    for d, row in panel.iterrows():
        out.append(f"{as_timestamp(d).date()}|" + ",".join(f"{c}:{float(v):.6f}" for c, v in row.items() if v == v and math.isfinite(float(v))))
    return ";".join(out)


def align_signal_panel(panel: pd.DataFrame, trading_index: pd.DatetimeIndex, assets: list, horizon: int) -> tuple[pd.DataFrame, dict]:
    """The panel on the sealed book's calendar and assets, point in time:

    * a date after the book's last day is refused (information from the future);
    * a date that is not a trading day is moved to the NEXT trading day, never to an earlier one (a month-end signal is usable from the next session, not from the session before it was known);
    * an asset the book does not hold is refused by name (no silent drop, no zero fill): the panel must come from the same platform book;
    * the last ``horizon`` book dates have no completed forward return and are not scored by the receivers (their own rule).
    Returns the aligned panel (book dates x book assets, NaN where the panel has no value) and a record of what was done."""
    if panel.index[-1] > trading_index[-1]:
        raise ApiError(f"the signal panel runs to {panel.index[-1].date()}, after the last day of the platform book ({trading_index[-1].date()}): that would be information from the future")
    unknown = [c for c in panel.columns if c not in assets]
    if unknown:
        raise ApiError(f"the signal panel names assets the platform book does not hold: {unknown[:8]}{'...' if len(unknown) > 8 else ''}; an external signal is accepted only for the sealed platform book (simulated or typed asset names are refused)")
    pos = trading_index.searchsorted(panel.index, side="left")
    mapped = trading_index[pos]
    moved = [(str(a.date()), str(b.date())) for a, b in zip(panel.index, mapped) if a != b]
    aligned = panel.copy()
    aligned.index = mapped
    if aligned.index.has_duplicates:
        raise ApiError("two dates of the signal panel fall on the same trading day after moving non-trading days forward; give one row per trading day")
    out = aligned.reindex(index=trading_index, columns=assets)
    return out, {"dates": int(len(panel)), "assets": int(panel.shape[1]), "moved_to_next_trading_day": moved[:10], "n_moved": len(moved), "first": str(panel.index[0].date()), "last": str(panel.index[-1].date())}


# ------------------------------------------------------------------------------------------------------------------------------------------ systemic caps
def parse_asset_caps(text_: str, assets: list, what: str = "systemic_caps_text") -> dict:
    """``SPY:0.10, TLT:0.25`` -> maximum weight per asset. Each cap is finite within [0, 1] and names an asset of the book; a repeated or unknown asset is refused."""
    out: dict = {}
    for part in [x for x in re.split(r"[;,]", str(text_)) if x.strip()]:
        if ":" not in part:
            raise ApiError(f"{what}: write NAME:cap pairs (got {part.strip()!r})")
        name, val = part.rsplit(":", 1)
        name = name.strip()
        if name not in assets:
            raise ApiError(f"{what} names {name!r}, which is not in the book {assets}")
        if name in out:
            raise ApiError(f"{what} names {name!r} twice")
        v = _number(val, what)
        if not 0.0 <= v <= 1.0:
            raise ApiError(f"{what}: the cap of {name!r} must be within 0 to 1")
        out[name] = v
    if not out:
        raise ApiError(f"{what} is empty: give at least one NAME:cap pair or switch the systemic caps off")
    return out
