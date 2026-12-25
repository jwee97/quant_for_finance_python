"""The data bundle every model receives, and how to build one from the platform's data or from your own.

A model sees a ``MarketBundle``: prices, returns, investability and, if available, high/low/volume and a panel of
macro levels already shifted by their publication lags. Nothing in a bundle is allowed to be known before its date:
that is checked for every registered model by ``validate.check_causality``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from ..data.acquisition import working_dir
from ..data.macro import MacroSeriesSpec
from src.utils.timeparse import as_datetime, as_datetime_index, as_timestamp, read_csv_times


@dataclass
class MarketBundle:
    prices: pd.DataFrame
    returns: pd.DataFrame
    investable: pd.DataFrame
    high: pd.DataFrame | None = None
    low: pd.DataFrame | None = None
    volume: pd.DataFrame | None = None
    macro: pd.DataFrame = field(default_factory=pd.DataFrame)
    asset_class: dict = field(default_factory=dict)
    group: dict = field(default_factory=dict)
    name: str = "bundle"
    market: object | None = None             # the underlying MarketData when there is one (the Generation 1-4 builders want it)
    marks: pd.DataFrame | None = None        # True where a value is a MARK carried over a closed market (an exchange holiday), not a price anything traded at; None: the bundle carries nothing over
    macro_meta: dict = field(default_factory=dict)   # per macro series: how its availability is known (release_lag_days, source, frequency, and quality when the loader knows better); empty: nothing is recorded
    data_origin: str | None = None           # what made the prices, recorded by whoever CREATED the bundle: "generated" (a simulator), "stored_history" (prices of real past dates), "user_supplied"; None: the creator did not say, so the origin is unknown (never read from the name)

    @property
    def index(self) -> pd.DatetimeIndex:
        return as_datetime_index(self.prices.index)

    @property
    def assets(self) -> list[str]:
        return list(self.prices.columns)

    def as_market(self):
        """The ``MarketData``-like view the Generation 1-4 portfolio builders expect (``prices``, ``returns()``, ``investable``)."""
        if self.market is not None:
            return self.market
        from types import SimpleNamespace

        digest = pd.util.hash_pandas_object(self.prices.tail(250).fillna(0.0), index=True).sum()
        return SimpleNamespace(prices=self.prices, returns=lambda: self.returns, investable=self.investable, high=self.high, low=self.low,
                               volume=self.volume, close=self.prices, asset_class=self.asset_class, group=self.group,
                               data_version=f"{self.name}-{self.prices.shape}-{digest}")

    def macro_series(self, name: str) -> pd.Series:
        if name not in self.macro.columns:
            raise KeyError(f"macro series '{name}' is not in this bundle; available: {list(self.macro.columns)}")
        return self.macro[name]

    def assets_in(self, *classes: str) -> list[str]:
        return [a for a in self.assets if self.asset_class.get(a) in classes or self.group.get(a) in classes]

    def perturbed_after(self, cutoff, scale: float = 2.5, seed: int = 0) -> "MarketBundle":
        """A copy whose data AFTER ``cutoff`` is replaced by noise: the input to the causality test."""
        rng = np.random.default_rng(seed)
        after = self.index > as_timestamp(cutoff, naive=True)
        returns = self.returns.copy()
        noise = rng.normal(0.0, 0.02, size=(int(after.sum()), returns.shape[1]))
        returns.loc[after] = noise * scale
        base = self.prices.loc[self.index <= as_timestamp(cutoff, naive=True)].iloc[-1]
        prices = self.prices.copy()
        prices.loc[after] = base.to_numpy() * (1.0 + returns.loc[after]).cumprod().to_numpy()
        high = self.high.copy() if self.high is not None else None
        low = self.low.copy() if self.low is not None else None
        volume = self.volume.copy() if self.volume is not None else None
        if high is not None:
            high.loc[after] = prices.loc[after] * 1.01
        if low is not None:
            low.loc[after] = prices.loc[after] * 0.99
        if volume is not None:
            volume.loc[after] = volume.loc[after] * rng.uniform(0.2, 5.0, size=(int(after.sum()), volume.shape[1]))
        macro = self.macro.copy()
        if not macro.empty:
            macro.loc[macro.index > as_timestamp(cutoff, naive=True)] = rng.normal(size=(int((macro.index > as_timestamp(cutoff, naive=True)).sum()), macro.shape[1])) * 10.0
        return MarketBundle(prices, returns, self.investable, high, low, volume, macro, self.asset_class, self.group, self.name + "+noise", None, self.marks, self.macro_meta, "generated")


def bundle_from_market(market, macro: pd.DataFrame | None = None, name: str = "platform", data_origin: str | None = None) -> MarketBundle:
    """From the platform's cleaned ``MarketData`` (plus an optional macro-levels panel)."""
    returns = market.returns()
    prices = market.prices
    macro = macro if macro is not None else pd.DataFrame(index=prices.index)
    return MarketBundle(prices=prices, returns=returns, investable=market.investable, high=getattr(market, "high", None), low=getattr(market, "low", None),
                        volume=getattr(market, "volume", None), macro=macro.reindex(prices.index), asset_class=dict(market.asset_class or {}),
                        group=dict(market.group or {}), name=name, market=market, macro_meta=dict(getattr(macro, "attrs", {}).get("macro_meta", {})), data_origin=data_origin)


def bundle_from_prices(prices: pd.DataFrame, volume: pd.DataFrame | None = None, high: pd.DataFrame | None = None, low: pd.DataFrame | None = None,
                       asset_class: dict | None = None, macro: pd.DataFrame | None = None, name: str = "custom", min_history: int = 60, data_origin: str | None = None) -> MarketBundle:
    """From YOUR prices: a wide frame (date index, one column per asset) of adjusted closes.

    An asset is investable from ``min_history`` observations after its first price and while it has a price. The data
    are not altered: missing prices stay missing (never filled), and returns are simple returns.
    """
    prices = prices.sort_index().astype(float)
    prices.index = as_datetime_index(prices.index)
    if prices.index.has_duplicates:
        raise ValueError("duplicate dates in the price frame")
    returns = prices.pct_change()
    seen = prices.notna().cumsum()
    investable = prices.notna() & (seen >= min_history)
    asset_class = asset_class or {c: "unknown" for c in prices.columns}
    return MarketBundle(prices, returns, investable, high, low, volume, macro if macro is not None else pd.DataFrame(index=prices.index),
                        asset_class, dict(asset_class), name, None, data_origin=data_origin)


def load_prices_csv(path: str | Path, date_column: str = "date") -> pd.DataFrame:
    """A wide CSV of prices: one date column and one column per asset.

    The date column is named ``date`` when present. A file written by
    ``DataFrame.to_csv`` on a frame with an unnamed date index instead
    has a blank first header, so that first column is used as the date
    index.
    """
    frame = pd.read_csv(path)
    if not len(frame.columns):
        raise ValueError(f"no columns found in {path}")
    if date_column in frame.columns:
        frame = frame.set_index(date_column)
    else:
        # No named date column: the dates are the first (unnamed) column,
        # as written by DataFrame.to_csv on a frame with an unnamed index.
        frame = frame.set_index(frame.columns[0])
    frame.index = as_datetime(frame.index)
    return frame.sort_index().apply(pd.to_numeric, errors="coerce")


def load_default_bundle(config, with_macro: bool = True, download: bool = False) -> MarketBundle:
    """The 15-ETF platform bundle with point-in-time macro levels (and the framework's extra FRED series)."""
    from ..data.loader import MarketData

    processed = config.path("processed")
    if (processed / "prices_adjusted.csv").exists():
        market = MarketData.from_processed(processed, config.path("metadata"), config.asset_class_map, config.group_map)
    else:
        market, _, cleaned = MarketData.build(working_dir(config.root, (), [f"{t.upper()}.csv" for t in config.tickers]), config.tickers, config.data, config.path("metadata"), config.asset_class_map, config.group_map)
        cleaned.write(processed)
    macro = load_macro_levels(config, market.prices.index, download=download) if with_macro else None
    return bundle_from_market(market, macro, data_origin="stored_history")


# Series for the factor-timing models. They are declared here and not in config/framework.yaml because that file is part of the pinned identity of the Generation 5 results, and adding data must not rename
# a result. M1 and GDP are seasonally adjusted and revised after publication, and FRED serves the latest vintage, so the lags put the first look at the data a little after the first publication, which
# reduces that look-ahead without removing it (GDPC1 is stamped on the first day of its quarter; the first estimate comes about 118 days later and the second about 148).
TIMING_SERIES = (
    MacroSeriesSpec(id="M1SL", source="fred", frequency="monthly", release_lag_days=45, feature="M1 money stock, seasonally adjusted (billions of dollars); revised"),
    MacroSeriesSpec(id="GDPC1", source="fred", frequency="quarterly", release_lag_days=150, feature="real GDP, seasonally adjusted annual rate, stamped on the first day of the quarter; revised"),
    MacroSeriesSpec(id="PPIACO", source="fred", frequency="monthly", release_lag_days=45, feature="producer price index, all commodities, not seasonally adjusted (1982 = 100)"),
)


def load_macro_levels(config, index: pd.DatetimeIndex, download: bool = False) -> pd.DataFrame:
    """Macro and extra FRED series as published-by-date levels on the trading calendar."""
    from ..data.macro import MacroDownloader, asof_series, ensure_macro_raw, load_macro_raw
    from ..features.macro import macro_feature_panel

    specs, raw = ensure_macro_raw(config)
    levels = macro_feature_panel(raw, specs, index, config)["levels"]
    meta = {s.id: {"release_lag_days": s.release_lag_days, "source": s.source, "frequency": s.frequency} for s in specs}
    extra = [MacroSeriesSpec.from_config(s) for s in (config.get("framework.extra_series", []) or [])] + list(TIMING_SERIES)
    meta.update({s.id: {"release_lag_days": s.release_lag_days, "source": s.source, "frequency": s.frequency} for s in extra})
    if extra:
        raw_dir = working_dir(config.root, "framework", [f"{s.id}.csv" for s in extra])                 # missing series are downloaded into the ignored data/acquired, never into the tracked data/raw
        missing = [s for s in extra if not (raw_dir / f"{s.id}.csv").exists()]
        if missing:
            class _Downloader(MacroDownloader):
                manifest_name = "framework_manifest.json"
            _Downloader(raw_dir, config.path("metadata")).download_all(extra, force=False)
        series = load_macro_raw(raw_dir, extra)
        calendar = as_datetime_index(index)
        for spec in extra:
            levels[spec.id] = asof_series(series[spec.id], spec, calendar).reindex(index)
    try:                                                     # the Generation 3 non-price series: credit spread and implied-volatility indices
        from ..data.altdata import ensure_alt_raw

        alt_specs, alt_raw, _ = ensure_alt_raw(config)
        for spec in alt_specs:
            if spec.id in ("BAA10Y", "VIX3M", "VXN", "GVZ", "OVX", "ICSA"):
                levels[spec.id] = asof_series(alt_raw[spec.id], spec, as_datetime_index(index)).reindex(index)
                meta[spec.id] = {"release_lag_days": spec.release_lag_days, "source": spec.source, "frequency": spec.frequency}
    except Exception:                                        # optional: a bundle without them still works; models that need them say so
        pass
    levels = _with_positioning(config, levels, index, meta)
    levels.attrs["macro_meta"] = meta                                                  # how each series' availability is known, for the dataset report (``ml/pit.py``)
    return levels


def _with_positioning(config, levels: pd.DataFrame, index: pd.DatetimeIndex, meta: dict | None = None) -> pd.DataFrame:
    """CFTC speculative positioning (``cftc_es``, ``cftc_nq``, ``cftc_ust10``, ``cftc_gold``, ``cftc_silver``, ``cftc_crude``) known only after the release lag.

    Read from the Generation 3 table if it has been downloaded; nothing is fetched here, and a missing table just leaves the columns out.
    """
    from ..data.altdata import cftc_series
    from ..data.macro import asof_series

    path = working_dir(config.root, "altdata", ["cftc_positioning.csv"]) / "cftc_positioning.csv"
    if not path.exists():
        return levels
    table = read_csv_times(path, time_columns=["date"])
    series, specs = cftc_series(table, int(config.get("altdata.cftc.release_lag_days", 4)))
    levels = levels.copy()
    for spec in specs:
        levels[spec.id] = asof_series(series[spec.id], spec, as_datetime_index(index)).reindex(index)
        if meta is not None:
            meta[spec.id] = {"release_lag_days": spec.release_lag_days, "source": spec.source, "frequency": spec.frequency}
    return levels
