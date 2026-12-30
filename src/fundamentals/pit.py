"""The point-in-time engine: what was known on a given day, enforced in one place.

A figure is *available* on the day it became public, never on the last day of the period it describes. For every stored period that day is

    available = (the earliest filing, acceptance or publication date a provider gave) + ``info_lag_days``       (a restatement: the day we first saw it, not the original filing date)
    available = period end + a conservative lag for that kind of period, flagged ``pit_estimated``              (when no date is known: never silently the period end)

and a research date ``t`` may use a period only if ``available <= t``. Every panel the factor engine reads is built here, so no strategy has to remember the rule.

Two views of a company's statements are built:

``fy``   the annual statements, one row per financial year;
``ttm``  trailing twelve months at each quarter end: the flows of the last four quarters (or two half-years) added, the balance-sheet items as at the latest quarter. A year-end row from the annual
         statements stands in where no quarterly history exists. Quarterly data that do not add up to the annual figures (year-to-date numbers mistaken for quarters) are not used.

Where two providers report the same period the first in ``provider_priority`` leads and the other fills only the gaps, and only with values that were public no later than the leading row.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts

from src.utils.numeric import finite_limit

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import canonical
from .quality import DEFAULT_EXCLUDE
from .store import FundamentalsStore
from src.utils.timeparse import as_datetime64, as_datetime_index, as_timestamp, refuse_naive_clock_times

QUARTERS = ("Q1", "Q2", "Q3", "Q4")
HALVES = ("H1", "H2")


@dataclass(frozen=True)
class PitSettings:
    info_lag_days: int = 1                      # a filing is usable from the next day: it may have come after the close
    estimated_lag_days: tuple = (("FY", 120), ("H1", 90), ("H2", 90), ("Q1", 60), ("Q2", 60), ("Q3", 60), ("Q4", 60))
    use_estimated: bool = True                  # False: periods without a real filing date are left out altogether
    exclude_flags: tuple = DEFAULT_EXCLUDE      # observations carrying these quality flags are treated as missing
    max_age_days: tuple = (("fy", 640), ("ttm", 540))        # a year, the slowest usual filing lag, and a margin: later than that the company has stopped reporting
    provider_priority: tuple = ("manual", "sec_edgar", "openfilings", "simulated")      # figures a person confirmed (imports and typed reports) are not overwritten by a provider's update
    naive_availability: bool = False            # a diagnostic only: treat every figure as known on its period end, to measure how much look-ahead would flatter a result

    def __post_init__(self):
        finite_limit(self.info_lag_days, "info_lag_days", allow_zero=True)                    # a negative lag would make a filing usable BEFORE it was public
        for name in ("estimated_lag_days", "max_age_days"):
            for key, days in getattr(self, name):
                finite_limit(days, f"{name}[{key!r}]", allow_zero=True)

    def lag_for(self, fiscal_period: str) -> int:
        return dict(self.estimated_lag_days).get(fiscal_period, 120)

    def age_for(self, basis: str) -> int:
        return dict(self.max_age_days)[basis]

    def rank(self, provider: str) -> int:
        order = list(self.provider_priority)
        return order.index(provider) if provider in order else len(order)

    def describe(self) -> dict:
        return {"info_lag_days": self.info_lag_days, "estimated_lag_days": dict(self.estimated_lag_days), "use_estimated": self.use_estimated, "exclude_flags": list(self.exclude_flags),
                "max_age_days": dict(self.max_age_days), "provider_priority": list(self.provider_priority), "naive_availability": self.naive_availability}


def availability(periods: pd.DataFrame, settings: PitSettings) -> tuple[pd.Series, pd.Series]:
    """``(available_date, estimated)`` for each row of a periods frame (see the module docstring for the rule)."""
    if settings.naive_availability:
        return periods["period_end"] + pd.Timedelta(days=settings.info_lag_days), pd.Series(False, index=periods.index)
    dates = periods[["filing_date", "accepted_date", "publication_date"]]
    dates = dates.where(dates.ge(periods["period_end"], axis=0))
    known = dates.min(axis=1)           # a date before the period ended is a provider error, not an early filing: it is treated as unknown (the availability is then estimated)
    restated = periods["pit_quality"].eq("restated")
    first = known.where(~restated, dates["publication_date"])
    estimated = first.isna()
    lag = pd.to_timedelta(periods["fiscal_period"].map(settings.lag_for).astype(float), unit="D")
    available = first.fillna(periods["period_end"] + lag) + pd.Timedelta(days=settings.info_lag_days)
    return available, estimated


def step_panel(events: pd.DataFrame, dates: pd.DatetimeIndex, columns: list[int], value: str = "value", max_age_days: int | None = None, naive_clock: str = "refuse") -> pd.DataFrame:
    """Dates by securities: the ``value`` of the latest period that was public on each date.

    ``events`` has ``security_id``, ``available_date``, ``period_end`` and ``value``. On a date, the value is that of the event with the latest period end among those already public (so a late
    restatement of an old year never replaces a newer year); it is kept until the next event and dropped when that period is older than ``max_age_days``. An event whose value is missing **stays
    missing**: the figure of an earlier period is never carried over it, so two figures read on the same date always describe the same period and a ratio of them is a ratio of one set of accounts.
    """
    if naive_clock not in ("refuse", "utc"):
        raise ValueError("naive_clock must be 'refuse' or 'utc'")
    if naive_clock == "refuse":
        refuse_naive_clock_times(dates, "dates", ValueError)                                      # the decision dates: a zone-less clock time grid is not a set of instants (midnight dates pass)
    dates = as_datetime_index(dates)
    out = pd.DataFrame(np.nan, index=dates, columns=columns)
    ev = events.sort_values(["security_id", "available_date", "period_end"])
    if ev.empty:
        return out
    ev = ev[ev["period_end"] >= ev.groupby("security_id")["period_end"].cummax()]
    col_of = {c: j for j, c in enumerate(columns)}
    ev = ev[ev["security_id"].isin(col_of)]
    day_ns = 86_400 * 1_000_000_000
    grid_days = as_datetime64(dates).astype("int64") / day_ns            # days since the epoch, whatever resolution the index carries
    pos = np.searchsorted(grid_days, as_datetime64(ev["available_date"]).astype("int64") / day_ns, side="left")
    keep = pos < len(dates)
    ev, pos = ev[keep], pos[keep]
    if ev.empty:
        return out
    cols = ev["security_id"].map(col_of).to_numpy()
    latest = np.full((len(dates), len(columns)), -1, dtype=np.int64)
    latest[pos, cols] = np.arange(len(ev))                                         # later events overwrite earlier ones on the same date: they are sorted
    latest = np.maximum.accumulate(latest, axis=0)                                   # the latest event so far, carried forward (a missing value is an event too)
    seen = latest >= 0
    pick = np.where(seen, latest, 0)
    values = np.where(seen, ev[value].to_numpy(float)[pick], np.nan)
    max_age_days = finite_limit(max_age_days, "max_age_days", allow_zero=True, allow_none=True)
    if max_age_days is not None:
        ends = as_datetime64(ev["period_end"]).astype("int64") / day_ns
        age = grid_days[:, None] - ends[pick]
        values = np.where(age <= max_age_days, values, np.nan)
    return pd.DataFrame(values, index=dates, columns=columns)


@dataclass(eq=False, repr=False)
class PeriodTables:
    """The annual and trailing-twelve-month tables of a set of companies, built once from the database."""

    store: FundamentalsStore
    security_ids: list[int] | None = None
    settings: PitSettings = field(default_factory=PitSettings)
    fy: pd.DataFrame = field(init=False)
    ttm: pd.DataFrame = field(init=False)
    notes: list[str] = field(init=False, default_factory=list)

    def __post_init__(self):
        self._prior_cache: dict[tuple, np.ndarray] = {}
        rows = self._rows()
        self.notes = []
        self.fy = self._finish(rows[rows["fiscal_period"] == "FY"], "FY")
        self.ttm = self._build_ttm(rows)

    # ------------------------------------------------------------------------------------------------------------ assembling the rows
    def _rows(self) -> pd.DataFrame:
        s = self.settings
        periods = self.store.periods(self.security_ids)
        periods = periods[periods["vintage"] == 0]                                  # figures as first filed; a restatement changes the raw panels only
        periods["available_date"], periods["pit_estimated"] = availability(periods, s)
        if not s.use_estimated:
            periods = periods[~periods["pit_estimated"]]
        obs = self.store.observations(self.security_ids)
        obs = obs[obs["period_id"].isin(periods["period_id"]) & ~obs["quality_flag"].isin(s.exclude_flags)]
        wide = obs.pivot_table(index="period_id", columns="metric_code", values="value", aggfunc="last")
        for code in canonical.METRICS:
            if code not in wide.columns:
                wide[code] = np.nan
        rows = periods.merge(wide, left_on="period_id", right_index=True, how="inner")
        rows["rank"] = rows["provider"].map(s.rank)
        merged = self._merge_providers(rows)
        return self._apply_preferences(rows, merged)

    def _apply_preferences(self, rows: pd.DataFrame, merged: pd.DataFrame) -> pd.DataFrame:
        """A person's choice of source for a figure (``source_preferences``) replaces the priority order for that figure. The availability date of the row becomes the later of the two, so a preference can never
        make a figure visible before the day its chosen source made it public."""
        try:
            prefs = self.store.source_preferences(self.security_ids)
        except Exception:                                                              # a store without the table (an old database) has no preferences
            return merged
        for pf in prefs:
            sel = rows[(rows["security_id"] == pf["security_id"]) & (rows["period_end"] == as_timestamp(pf["period_end"])) & (rows["provider"] == pf["provider"])]
            if sel.empty or pf["metric_code"] not in sel.columns or sel[pf["metric_code"]].isna().all():
                continue
            at = (merged["security_id"] == pf["security_id"]) & (merged["period_end"] == as_timestamp(pf["period_end"]))
            if not at.any():
                continue
            merged.loc[at, pf["metric_code"]] = float(sel[pf["metric_code"]].dropna().iloc[0])
            merged.loc[at, "available_date"] = merged.loc[at, "available_date"].combine(sel["available_date"].iloc[0], max)
        return merged

    @staticmethod
    def _merge_providers(rows: pd.DataFrame) -> pd.DataFrame:
        """One row per ``(security, fiscal period, period end)``: the leading provider's, gaps filled from the others only with values public no later than the leading row."""
        if rows.groupby(["security_id", "fiscal_period", "period_end"]).ngroups == len(rows):
            return rows.sort_values(["security_id", "period_end"]).reset_index(drop=True)
        rows = rows.sort_values(["security_id", "fiscal_period", "period_end", "rank"]).copy()
        key = ["security_id", "fiscal_period", "period_end"]
        lead_available = rows.groupby(key)["available_date"].transform("first")
        late = rows["available_date"] > lead_available
        lead_currency = rows.groupby(key)["reporting_currency"].transform("first")
        other_currency = rows["reporting_currency"].notna() & lead_currency.notna() & (rows["reporting_currency"] != lead_currency)     # figures in another currency never fill a gap: the ratios would mix currencies
        metric_cols = list(canonical.METRICS)
        rows.loc[late | other_currency, metric_cols] = np.nan
        merged = rows.groupby(key, sort=False).first().reset_index()                 # first() takes the first non-missing value of each column, in provider order
        return merged.sort_values(["security_id", "period_end"]).reset_index(drop=True)

    def _finish(self, rows: pd.DataFrame, basis: str) -> pd.DataFrame:
        out = rows.copy()
        out["basis"] = basis
        return out.sort_values(["security_id", "period_end"]).reset_index(drop=True)

    # ------------------------------------------------------------------------------------------------------------ trailing twelve months
    def _build_ttm(self, rows: pd.DataFrame) -> pd.DataFrame:
        flows = [c for c in canonical.flows()]
        stocks = [c for c in canonical.stocks()]
        parts = []
        q = rows[rows["fiscal_period"].isin(QUARTERS + HALVES)].sort_values(["security_id", "period_end"]).copy()
        if not q.empty:
            q["step"] = np.where(q["fiscal_period"].isin(QUARTERS), 91, 182)
            gap = q.groupby("security_id")["period_end"].diff().dt.days
            consecutive = gap.sub(q["step"]).abs().le(30)
            q["run"] = (~consecutive).groupby(q["security_id"]).cumsum()
            for window, mask in ((4, q["fiscal_period"].isin(QUARTERS)), (2, q["fiscal_period"].isin(HALVES))):
                sub = q[mask]
                if sub.empty:
                    continue
                keys = [sub["security_id"], sub["run"]]
                pos = sub.groupby(keys).cumcount()
                values = sub[flows]
                bad = values.isna().astype(int).groupby(keys).cumsum()
                csum = values.fillna(0.0).groupby(keys).cumsum()
                total = csum - csum.groupby(keys).shift(window).fillna(0.0)
                missing = (bad - bad.groupby(keys).shift(window).fillna(0)) > 0
                ttm = total.where(~missing)
                out = sub.copy()
                out[flows] = ttm
                out = out[pos >= window - 1]
                out["fiscal_period"] = "TTM"
                parts.append(out.drop(columns=["step", "run"]))
        quarter_based = self._drop_inconsistent(pd.concat(parts, ignore_index=True), rows) if parts else None
        fy = rows[rows["fiscal_period"] == "FY"].copy()
        fy["fiscal_period"] = "TTM"
        if quarter_based is not None and len(quarter_based):
            have = set(zip(quarter_based["security_id"], quarter_based["period_end"]))
            fy = fy[[(s, e) not in have for s, e in zip(fy["security_id"], fy["period_end"])]]
            both = pd.concat([quarter_based, fy], ignore_index=True) if len(fy) else quarter_based.reset_index(drop=True)      # (an empty frame would turn the dates into plain objects)
        else:
            both = fy.reset_index(drop=True)                                      # annual statements only: each year stands in for the trailing twelve months at its end
        for c in stocks:
            if c not in both.columns:
                both[c] = np.nan
        return self._finish(both, "TTM") if len(both) else both

    def _drop_inconsistent(self, ttm: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
        """Trailing sums at a fiscal year end must equal the annual figure. Where revenue differs by more than ten per cent the 'quarters' were probably year-to-date totals: that company's
        quarterly history is not used."""
        if ttm.empty:
            return ttm
        fy = rows[rows["fiscal_period"] == "FY"][["security_id", "period_end", "revenue"]].rename(columns={"revenue": "fy_revenue"})
        joined = ttm.merge(fy, on=["security_id", "period_end"], how="inner")
        joined = joined[joined["revenue"].notna() & joined["fy_revenue"].notna() & (joined["fy_revenue"] != 0)]
        if joined.empty:
            return ttm
        miss = ((joined["revenue"] / joined["fy_revenue"]) - 1.0).abs().groupby(joined["security_id"]).median()
        bad = miss.index[miss > 0.10]
        if len(bad):
            self.notes.append(f"{len(bad)} companies' quarterly figures do not add up to their annual ones and were not used")
        return ttm[~ttm["security_id"].isin(bad)]

    # ------------------------------------------------------------------------------------------------------------ the year before
    def table(self, basis: str) -> pd.DataFrame:
        return self.fy if basis == "fy" else self.ttm

    @checked_counts(positive=('years',), whole=('years',))
    def prior_positions(self, basis: str, years: int = 1) -> np.ndarray:
        """For each row of the table, the position of the same company's row ``years`` years earlier (period ends about a year apart), or -1 where there is none."""
        key = (basis, years)
        if key not in self._prior_cache:
            table = self.table(basis)
            if table.empty:
                self._prior_cache[key] = np.zeros(0, dtype=int)
            else:
                left = table[["security_id"]].assign(target=table["period_end"] - pd.DateOffset(years=years), row=np.arange(len(table))).sort_values("target")
                right = table[["security_id", "period_end"]].assign(pos=np.arange(len(table))).rename(columns={"period_end": "prior_end"}).sort_values("prior_end")
                match = pd.merge_asof(left, right, left_on="target", right_on="prior_end", by="security_id", tolerance=pd.Timedelta(days=45), direction="nearest").sort_values("row")
                self._prior_cache[key] = match["pos"].fillna(-1).to_numpy(int)
        return self._prior_cache[key]

    @checked_counts(positive=('years',), whole=('years',))
    def prior_of(self, basis: str, series: pd.Series, years: int = 1) -> pd.Series:
        """``series`` (index-aligned with the table) as it was ``years`` years earlier for each row; NaN where the company has no row about a year back."""
        pos = self.prior_positions(basis, years)
        values = np.asarray(series, dtype=float)
        out = np.full(len(values), np.nan)
        ok = pos >= 0
        out[ok] = values[pos[ok]]
        return pd.Series(out, index=series.index)

    def prior_col(self, basis: str, name: str, years: int = 1) -> pd.Series:
        """The column ``name`` as it was ``years`` years earlier for each row (NaN when there is no such period), index-aligned with the table."""
        return self.prior_of(basis, self.table(basis)[name], years).rename(f"{name}_{years}y_ago")

    def prior(self, basis: str, years: int = 1) -> pd.DataFrame:
        """Every canonical figure of the row ``years`` years earlier, index-aligned with the table."""
        table = self.table(basis)
        cols = [c for c in canonical.METRICS if c in table.columns]
        return pd.DataFrame({c: self.prior_col(basis, c, years) for c in cols}, index=table.index)

    def add_columns(self, basis: str, columns: dict[str, pd.Series]) -> None:
        """Attach derived columns (index-aligned) to a table; the next call to :meth:`prior_col` can look them up a year back too."""
        table = self.table(basis)
        for name, series in columns.items():
            table[name] = series.reindex(table.index).to_numpy(float)

    def columns(self, basis: str) -> list[str]:
        table = self.table(basis)
        return [c for c in table.columns if c not in ("period_id", "security_id", "fiscal_year", "fiscal_period", "period_start", "period_end", "filing_date", "accepted_date", "publication_date",
                                                      "reporting_currency", "provider", "vintage", "pit_quality", "available_date", "pit_estimated", "rank", "basis")]

    # ------------------------------------------------------------------------------------------------------------ panels
    def panel(self, name: str, dates: pd.DatetimeIndex, basis: str = "ttm", security_ids: list[int] | None = None, lag_years: int = 0, naive_clock: str = "refuse") -> pd.DataFrame:
        """Dates by securities: ``name`` as known on each date. ``lag_years=1`` gives the figure for the period a year before the latest one (period-aligned, as known now)."""
        table = self.table(basis)
        if name not in table.columns:
            raise KeyError(f"no figure called {name!r} in the {basis} table")
        cols = list(security_ids if security_ids is not None else (self.security_ids or sorted(table["security_id"].unique())))
        frame = table[["security_id", "available_date", "period_end"]].copy()
        frame["value"] = table[name] if lag_years == 0 else self.prior_col(basis, name, lag_years)
        return step_panel(frame, dates, cols, "value", self.settings.age_for(basis), naive_clock)

    def estimated_share(self) -> float:
        """The share of annual periods whose availability date had to be assumed."""
        return float(self.fy["pit_estimated"].mean()) if len(self.fy) else float("nan")
