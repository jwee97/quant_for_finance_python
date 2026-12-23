"""Data quality on NAMED DIMENSIONS, with counts and examples per check and no composite score (PHASE_II P24.06.01).

Six dimensions (an engineering classification of checks in the spirit of the data-quality-dimension literature, e.g. Wang and Strong 1996, J. Management Information Systems 12(4); that reference is listed
UNVERIFIED in the Phase II registry and this module is not a replication of it):

``completeness``   the expected periods and cells that are there (missing periods against the calendar, missing values).
``validity``       values that are possible at all (an unparseable or zone-shifted index, a non-numeric or non-finite value, a non-positive price, a high below the low, a negative volume).
``uniqueness``     one observation per timestamp, in order (duplicate timestamps, duplicate rows, an unsorted index).
``timeliness``     fresh enough and not from the future (a series older than allowed, an observation after ``as_of``, a frozen price, availability stamped before observation).
``consistency``    the fields and the calendar agree (close or open outside the high-low range, a row on a closed market, a row outside the panel calendar, zero volume on a price move, a row after expiry).
``plausibility``   possible but suspicious (an extreme one-period move, a robust-z outlier). A flag is evidence to look at, never a verdict: nothing here deletes or repairs a value (the only repair path is
                   :class:`src.data.health.CorrectionLog`).

Every check returns ``n_checked``, ``n_flagged``, up to :data:`MAX_EXAMPLES` examples and a severity (``ok`` when nothing is flagged). A check that cannot run (no volume column, no ``as_of``) is reported as
NOT APPLICABLE with the reason, never as passed. The report is a dimension x check matrix; there is no composite score. The only scalar score on the platform, ``research.datalayer.quality_score``, is an
UNCALIBRATED HEURISTIC and carries that label on every surface (:data:`UNCALIBRATED_LABEL`).

Reuse: calendars and gap runs are :func:`src.data.health.missing_runs` / :func:`src.data.health.calendar_for`, holiday calendars are :mod:`src.instruments.calendars`, time handling is
:mod:`src.utils.timeparse`, the input fingerprint is :func:`src.data.health.fingerprint`. Thresholds are those of :func:`src.data.health.check_series` (jump 40 %, stale run 5);
``tests/test_dataplatform_quality.py`` checks that the two agree on every planted defect. Deterministic: no clock is read (``as_of`` is an argument), no randomness.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..data import health as dh
from ..utils.timeparse import TimeInputError, parse_time, time_index

DIMENSIONS = ("completeness", "validity", "uniqueness", "timeliness", "consistency", "plausibility")
MAX_EXAMPLES = 5
UNCALIBRATED_LABEL = "uncalibrated heuristic"
NO_SCORE_NOTE = ("No composite score is computed: a single number would hide which dimension failed and has not been calibrated against any outcome. The legacy research.datalayer.quality_score is an "
                 f"{UNCALIBRATED_LABEL} and is labelled so wherever it is shown.")
PRICE_COLUMNS = ("open", "high", "low", "close")
SEVERITY_ORDER = ["ok", "info", "warning", "error"]
CHECKS = {            # check -> (dimension, severity when flagged)
    "missing_periods": ("completeness", "warning"), "missing_values": ("completeness", "warning"), "rows_without_price": ("completeness", "warning"),
    "index_parseable": ("validity", "error"), "timezone_date_shift": ("validity", "warning"), "non_numeric_values": ("validity", "error"), "non_finite_values": ("validity", "error"),
    "non_positive_price": ("validity", "error"), "high_below_low": ("validity", "error"), "negative_volume": ("validity", "error"),
    "duplicate_timestamps": ("uniqueness", "error"), "duplicate_rows": ("uniqueness", "warning"), "unsorted_index": ("uniqueness", "error"),
    "stale_series": ("timeliness", "warning"), "future_dated": ("timeliness", "error"), "stale_price_runs": ("timeliness", "warning"), "available_before_observed": ("timeliness", "error"),
    "close_outside_range": ("consistency", "warning"), "open_outside_range": ("consistency", "warning"), "closed_market_rows": ("consistency", "warning"), "outside_panel_calendar": ("consistency", "warning"),
    "zero_volume_on_price_move": ("consistency", "info"), "rows_after_expiry": ("consistency", "error"),
    "extreme_move": ("plausibility", "warning"), "robust_outlier": ("plausibility", "info"),
}


class QualityError(ValueError):
    """An argument the quality framework refuses."""


@dataclass
class CheckResult:
    dimension: str
    check: str
    series: str
    applicable: bool
    n_checked: int = 0
    n_flagged: int = 0
    severity: str = "ok"                                   # ok | info | warning | error | not_applicable
    examples: list = field(default_factory=list)
    detail: str = ""

    def as_dict(self) -> dict:
        return {"dimension": self.dimension, "check": self.check, "series": self.series, "applicable": self.applicable, "n_checked": int(self.n_checked), "n_flagged": int(self.n_flagged), "severity": self.severity,
                "share": None if not self.applicable or not self.n_checked else float(self.n_flagged / self.n_checked), "examples": list(self.examples), "detail": self.detail}


@dataclass
class QualityReport:
    series: str
    rows: int
    first: str | None
    last: str | None
    fingerprint: str
    asset_class: str
    checks: list
    parameters: dict

    def matrix(self) -> dict:
        """``{dimension: {check: {n_checked, n_flagged, severity, applicable}}}``: the dimension x check matrix."""
        out: dict = {d: {} for d in DIMENSIONS}
        for c in self.checks:
            out[c.dimension][c.check] = {"n_checked": int(c.n_checked), "n_flagged": int(c.n_flagged), "severity": c.severity, "applicable": c.applicable}
        return out

    def dimension_summary(self) -> dict:
        """Per dimension: checks defined, applicable, flagged, worst severity. Flagged-observation counts are NOT summed across checks (one row can fail several)."""
        out = {}
        for d in DIMENSIONS:
            cs = [c for c in self.checks if c.dimension == d]
            run = [c for c in cs if c.applicable]
            worst = max((c.severity for c in run), key=SEVERITY_ORDER.index, default="ok")
            out[d] = {"checks": len(cs), "applicable": len(run), "flagged": sum(1 for c in run if c.n_flagged), "worst_severity": worst}
        return out

    def flagged(self) -> set:
        return {c.check for c in self.checks if c.applicable and c.n_flagged}

    def as_dict(self) -> dict:
        return {"series": self.series, "rows": self.rows, "first": self.first, "last": self.last, "fingerprint": self.fingerprint, "asset_class": self.asset_class, "parameters": self.parameters,
                "dimensions": list(DIMENSIONS), "matrix": self.matrix(), "dimension_summary": self.dimension_summary(), "checks": [c.as_dict() for c in self.checks],
                "composite_score": None, "score_note": NO_SCORE_NOTE, "legacy_quality_score_label": UNCALIBRATED_LABEL,
                "repairs": "none: nothing is deleted, filled or corrected here; a correction is a logged entry in data.health.CorrectionLog"}


def _d(t) -> str:
    return str(parse_time(t, "date", QualityError).date())


def _na(check: str, name: str, why: str) -> CheckResult:
    return CheckResult(CHECKS[check][0], check, name, False, severity="not_applicable", detail=why)


def _res(check: str, name: str, n_checked: int, flagged_mask=None, examples=None, detail: str = "", n_flagged: int | None = None) -> CheckResult:
    n = int(np.asarray(flagged_mask).sum()) if flagged_mask is not None else int(n_flagged or 0)
    dim, sev = CHECKS[check]
    return CheckResult(dim, check, name, True, int(n_checked), n, sev if n else "ok", list(examples or [])[:MAX_EXAMPLES], detail if n else "")


def _examples(index, mask, extra=None) -> list:
    pos = np.flatnonzero(np.asarray(mask))[:MAX_EXAMPLES]
    out = []
    for p in pos:
        out.append({"date": _d(index[p]), **({} if extra is None else {k: (None if pd.isna(v[p]) else float(v[p])) for k, v in extra.items()})})
    return out


def _cells(mask, idx, cols) -> list:
    return [{"date": _d(idx[i]), "column": str(cols[j])} for i, j in list(zip(*np.nonzero(mask)))[:MAX_EXAMPLES]]


def _holidays(calendar: str | None, index: pd.DatetimeIndex) -> np.ndarray:
    if not calendar:
        return np.zeros(len(index), dtype=bool)
    from ..instruments.calendars import get_calendar

    try:
        cal = get_calendar(calendar)
    except KeyError as error:
        raise QualityError(str(error)) from None
    return np.array([bool(d.dayofweek < 5 and not cal.is_business_day(d)) for d in index.normalize()])


def _numpy_backed(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric extension columns (nullable ``Int64`` / ``Float64``, pyarrow-backed floats and integers) are read as float64 with ``NaN`` for a missing value, so every check sees what a numpy-backed column would give
    (a numpy-backed frame is returned unchanged: identical results). A boolean column is refused: ``True``/``False`` are not prices or volumes and would be read as 1.0/0.0 only by accident (W1C-Q1/Q3/Q4)."""
    for i in range(df.shape[1]):
        dt = df.dtypes.iloc[i]
        if pd.api.types.is_bool_dtype(dt):
            raise QualityError(f"column {str(df.columns[i])[:40]!r} holds booleans: a series to assess is numeric (booleans are not read as 0/1)")
        if ((isinstance(dt, pd.StringDtype) and dt.na_value is pd.NA) or isinstance(dt, pd.ArrowDtype)) and not pd.api.types.is_numeric_dtype(dt):   # 'string' (NA-valued) / arrow timestamp, date, string columns are not series of prices (W1D-Q1); the default NaN-valued 'str' dtype keeps its old path
            raise QualityError(f"column {str(df.columns[i])[:40]!r} has the non-numeric dtype {str(dt)[:40]}: a series to assess is numeric")
        if pd.api.types.is_extension_array_dtype(dt) and pd.api.types.is_numeric_dtype(dt) and not pd.api.types.is_complex_dtype(dt):
            try:
                df.isetitem(i, df.iloc[:, i].astype("float64"))
            except (TypeError, ValueError, OverflowError) as error:
                raise QualityError(f"column {str(df.columns[i])[:40]!r} ({dt}) cannot be read as float64: {error}") from None
    return df


def assess(frame: pd.DataFrame, name: str = "series", *, asset_class: str = "equity", as_of: object = None, max_age_days: float | None = None, jump: float = 0.4, stale_run: int = 5, expected_index: object = None,
           calendar: str | None = None, expiry: object = None, outlier_z: float = 10.0, availability_column: str | None = "available_at") -> QualityReport:
    """The dimension x check report of one dated series. ``frame`` has a time index and columns (``close``, or the first column, is the price). Nothing is modified (a copy is read).

    ``as_of`` (a date or timestamp; a number or a wall-clock word is refused) enables the timeliness checks; ``max_age_days`` enables ``stale_series``; ``expected_index`` is the calendar of a panel the series belongs
    to; ``calendar`` names a holiday calendar of :mod:`src.instruments.calendars` (weekends are always checked for non-crypto classes); ``expiry`` flags rows after a contract's last day; ``available_at`` names
    a column of availability timestamps (checked against the index when the column exists)."""
    if not isinstance(frame, pd.DataFrame):
        raise QualityError("frame must be a pandas DataFrame with a time index")
    if isinstance(jump, bool) or not isinstance(jump, (int, float)) or not np.isfinite(jump) or jump <= 0:
        raise QualityError("jump must be a positive number (a fraction, 0.4 = 40 %)")
    if isinstance(stale_run, bool) or not isinstance(stale_run, int) or stale_run < 2:
        raise QualityError("stale_run must be an integer of at least 2")
    if isinstance(outlier_z, bool) or not isinstance(outlier_z, (int, float)) or not np.isfinite(outlier_z) or outlier_z <= 0:
        raise QualityError("outlier_z must be a positive number")
    if max_age_days is not None and (isinstance(max_age_days, bool) or not isinstance(max_age_days, (int, float)) or not np.isfinite(max_age_days) or max_age_days < 0):
        raise QualityError("max_age_days must be a non-negative number")
    if df_cols_dup := [c for c in pd.Index(frame.columns)[pd.Index(frame.columns).duplicated()].unique()]:
        raise QualityError(f"duplicate column names {[str(c) for c in df_cols_dup][:5]}: each column must be named once")
    if len(frame) and frame.shape[1] == 0:
        raise QualityError("the frame has a time index but no columns (a price column is required)")
    now = None if as_of is None else parse_time(as_of, "as_of", QualityError)
    exp = None if expiry is None else parse_time(expiry, "expiry", QualityError)
    panel = None if expected_index is None else time_index(expected_index, "expected_index", QualityError).normalize().unique()
    df = _numpy_backed(frame.copy())
    n = len(df)
    results: list[CheckResult] = []
    params = {"as_of": None if now is None else str(now), "max_age_days": max_age_days, "jump": jump, "stale_run": stale_run, "calendar": calendar, "outlier_z": outlier_z, "expiry": None if exp is None else str(exp)}
    fingerprint = dh.fingerprint({name: df}) if n else "empty"

    def finish(first: str | None = None, last: str | None = None) -> QualityReport:
        order = list(CHECKS)
        results.sort(key=lambda c: order.index(c.check))
        return QualityReport(name, n, first, last, fingerprint, asset_class, results, params)

    if n == 0:
        for chk in CHECKS:
            results.append(_res("missing_periods", name, 1, n_flagged=1, examples=[{"detail": "empty"}], detail="the series has no observations") if chk == "missing_periods" else _na(chk, name, "the series has no observations"))
        return finish()
    try:
        idx = time_index(df.index, f"{name}: index", QualityError)
        if idx.isna().any():
            raise QualityError("the index holds NaT (a missing time): an observation without a date cannot be placed")
    except (TimeInputError, QualityError) as error:
        results.append(_res("index_parseable", name, n, n_flagged=n, examples=[{"detail": str(error)[:160]}], detail="the index is not a valid time index"))
        for chk in CHECKS:
            if chk != "index_parseable":
                results.append(_na(chk, name, "needs a valid time index"))
        return finish()
    results.append(_res("index_parseable", name, n))
    tz = getattr(df.index, "tz", None)
    if tz is not None:
        local = np.asarray(df.index.tz_localize(None).normalize())
        shift = local != np.asarray(idx.normalize())
        results.append(_res("timezone_date_shift", name, n, shift, _examples(idx, shift), f"the index carries zone {tz}; checks use UTC dates and these stamps fall on another calendar date in UTC"))
    else:
        r = _res("timezone_date_shift", name, n)
        r.detail = "the index is naive: read as UTC by convention (a naive stamp cannot be checked for a zone error)"
        results.append(r)
    first, last = _d(idx.min()), _d(idx.max())
    cols = list(df.columns)
    raw = df.reset_index(drop=True)
    num = raw.apply(pd.to_numeric, errors="coerce")
    non_num = (raw.notna() & num.isna()).to_numpy()
    price_cols = [c for c in PRICE_COLUMNS if c in cols] or cols[:1]
    close_name = "close" if "close" in cols else cols[0]
    pr = num[price_cols]
    values = num.to_numpy(dtype=float)
    # ---- completeness
    freq = dh.calendar_for(asset_class)
    uniq = idx.normalize().unique().sort_values()
    if len(uniq) >= 2 or panel is not None:
        runs = dh.missing_runs(uniq, freq, 1, expected=panel)
        if panel is not None:
            expected = int(((panel >= uniq[0]) & (panel <= uniq[-1])).sum())
        else:
            expected = len(pd.date_range(uniq[0], uniq[-1], freq=freq))
        periods = int(sum(r["periods"] for r in runs))
        results.append(_res("missing_periods", name, max(expected, 1), n_flagged=periods, examples=[{"from": r["start"], "to": r["end"], "periods": r["periods"]} for r in runs], detail=f"{periods} expected periods have no observation in {len(runs)} runs"))
    else:
        results.append(_na("missing_periods", name, "needs at least two distinct dates"))
    nan_cells = np.isnan(values) & ~non_num
    results.append(_res("missing_values", name, values.size, n_flagged=int(nan_cells.sum()), examples=_cells(nan_cells, idx, cols), detail="cells with no value"))
    no_px = pr.isna().all(axis=1).to_numpy()
    results.append(_res("rows_without_price", name, n, no_px, _examples(idx, no_px), "observations with no price in any price column"))
    # ---- validity
    results.append(_res("non_numeric_values", name, values.size, n_flagged=int(non_num.sum()), examples=_cells(non_num, idx, cols), detail="cells that are not numbers"))
    inf = np.isinf(values)
    results.append(_res("non_finite_values", name, values.size, n_flagged=int(inf.sum()), examples=_cells(inf, idx, cols), detail="infinite values"))
    bad_px = pr.le(0).any(axis=1).to_numpy()
    results.append(_res("non_positive_price", name, n, bad_px, _examples(idx, bad_px, {close_name: num[close_name].to_numpy()}), "prices at or below zero"))
    if {"high", "low"} <= set(cols):
        hl = (num["high"] < num["low"]).to_numpy()
        results.append(_res("high_below_low", name, n, hl, _examples(idx, hl, {"high": num["high"].to_numpy(), "low": num["low"].to_numpy()}), "bars whose high is below the low"))
    else:
        results.append(_na("high_below_low", name, "no high and low columns"))
    if "volume" in cols:
        nv = (num["volume"] < 0).to_numpy()
        results.append(_res("negative_volume", name, n, nv, _examples(idx, nv, {"volume": num["volume"].to_numpy()}), "negative volumes"))
    else:
        results.append(_na("negative_volume", name, "no volume column"))
    # ---- uniqueness
    dup_stamp = np.asarray(idx.duplicated(keep="first"))
    results.append(_res("duplicate_timestamps", name, n, dup_stamp, _examples(idx, dup_stamp), "repeated timestamps (the second and later occurrences)"))
    dup_row = raw.assign(_t=np.asarray(idx)).duplicated(keep="first").to_numpy()
    results.append(_res("duplicate_rows", name, n, dup_row, _examples(idx, dup_row), "rows identical to an earlier row, timestamp included"))
    steps = np.asarray(idx[1:] < idx[:-1])
    results.append(_res("unsorted_index", name, max(n - 1, 1), steps, _examples(idx[1:], steps), "steps where the timestamp is earlier than the one before"))
    # ---- the clean close of the sequential checks (deduplicated, sorted: the view health.check_series takes)
    close = num[close_name].copy()
    close.index = idx
    close = close[~close.index.duplicated(keep="first")].sort_index()
    pos = close.where(close > 0)
    # ---- timeliness
    if now is None:
        results.append(_na("stale_series", name, "no as_of given"))
        results.append(_na("future_dated", name, "no as_of given"))
    else:
        if max_age_days is None:
            results.append(_na("stale_series", name, "no max_age_days given"))
        else:
            age = int((now.normalize() - close.index[-1].normalize()).days)
            results.append(_res("stale_series", name, 1, n_flagged=int(age > max_age_days), examples=[{"last_observation": _d(close.index[-1]), "age_days": age, "allowed": max_age_days}], detail=f"the last observation is {age} days old (allowed {max_age_days:g})"))
        fut = np.asarray(idx > now)
        results.append(_res("future_dated", name, n, fut, _examples(idx, fut), "observations stamped after as_of"))
    if len(close) >= stale_run:
        same = (close.diff() == 0).astype(int)
        grp = (same == 0).cumsum()
        lengths = same.groupby(grp).cumsum().groupby(grp).max() + 1
        long_runs = lengths[lengths >= stale_run]
        ends = [close.index[(grp == g).to_numpy()][-1] for g in long_runs.index]
        results.append(_res("stale_price_runs", name, len(close), n_flagged=int(long_runs.sum()), examples=[{"ends": _d(e), "length": int(k)} for e, k in zip(ends, long_runs.to_numpy())],
                            detail=f"{len(long_runs)} runs of {stale_run}+ identical closes"))
    else:
        results.append(_na("stale_price_runs", name, f"fewer than {stale_run} observations"))
    if availability_column and availability_column in cols:
        try:
            av = time_index(df[availability_column], f"{name}: {availability_column}", QualityError)
            early = np.asarray(av < idx)
            results.append(_res("available_before_observed", name, n, early, _examples(idx, early), f"rows whose {availability_column} is before the observation time (look-ahead stamping)"))
        except (TimeInputError, QualityError) as error:
            results.append(_res("available_before_observed", name, n, n_flagged=n, examples=[{"detail": str(error)[:160]}], detail=f"{availability_column} is not a valid time column"))
    else:
        results.append(_na("available_before_observed", name, "no availability column"))
    # ---- consistency
    if {"high", "low", "close"} <= set(cols):
        c, h, l = num["close"], num["high"], num["low"]
        oc = ((c > h * (1 + 1e-9)) | (c < l * (1 - 1e-9))).to_numpy()
        results.append(_res("close_outside_range", name, n, oc, _examples(idx, oc, {"close": c.to_numpy(), "high": h.to_numpy(), "low": l.to_numpy()}), "closes outside the high-low range"))
    else:
        results.append(_na("close_outside_range", name, "needs high, low and close"))
    if {"high", "low", "open"} <= set(cols):
        o, h, l = num["open"], num["high"], num["low"]
        oo = ((o > h * (1 + 1e-9)) | (o < l * (1 - 1e-9))).to_numpy()
        results.append(_res("open_outside_range", name, n, oo, _examples(idx, oo, {"open": o.to_numpy()}), "opens outside the high-low range"))
    else:
        results.append(_na("open_outside_range", name, "needs high, low and open"))
    closed = _holidays(calendar, idx)
    if freq == "B":
        closed = closed | np.asarray(idx.dayofweek >= 5)
    if freq == "D" and not calendar:
        results.append(_na("closed_market_rows", name, "a 24x7 market has no closed days (give a calendar to check holidays)"))
    else:
        results.append(_res("closed_market_rows", name, n, closed, _examples(idx, closed), "rows dated on a weekend or a holiday of the calendar"))
    if panel is None:
        results.append(_na("outside_panel_calendar", name, "no panel calendar given"))
    else:
        out = ~np.asarray(idx.normalize().isin(panel))
        results.append(_res("outside_panel_calendar", name, n, out, _examples(idx, out), "rows on dates the panel's calendar does not contain"))
    if "volume" in cols:
        vz = ((num["volume"] == 0) & (num[close_name].pct_change().abs().fillna(0) > 0)).to_numpy()
        results.append(_res("zero_volume_on_price_move", name, n, vz, _examples(idx, vz), "zero volume on a day the close moved"))
    else:
        results.append(_na("zero_volume_on_price_move", name, "no volume column"))
    if exp is None:
        results.append(_na("rows_after_expiry", name, "no expiry given"))
    else:
        aft = np.asarray(idx > exp)
        results.append(_res("rows_after_expiry", name, n, aft, _examples(idx, aft), f"rows after the contract's expiry on {_d(exp)}"))
    # ---- plausibility
    if len(pos) > 1:
        lr_all = np.log(pos).diff().abs()
        big = (lr_all > np.log1p(jump)).fillna(False).to_numpy()
        results.append(_res("extreme_move", name, int(lr_all.notna().sum()), big, _examples(lr_all.index, big, {"abs_log_return": lr_all.to_numpy()}), f"one-period moves above {jump:.0%}: a split, a bad print or a real move"))
        lr = np.log(pos).diff().dropna()
        mad = float((lr - lr.median()).abs().median()) * 1.4826 if len(lr) else 0.0
        if len(lr) >= 30 and mad > 0:
            z = (lr - lr.median()).abs() / mad
            flag = (z > outlier_z).to_numpy()
            results.append(_res("robust_outlier", name, len(lr), flag, _examples(lr.index, flag, {"robust_z": z.to_numpy()}), f"returns more than {outlier_z:g} robust standard deviations (MAD) from the median"))
        else:
            results.append(_na("robust_outlier", name, "fewer than 30 returns, or a zero median absolute deviation"))
    else:
        results.append(_na("extreme_move", name, "fewer than two positive prices"))
        results.append(_na("robust_outlier", name, "fewer than two positive prices"))
    return finish(first, last)


def assess_panel(frames: dict, *, asset_class: str | dict = "equity", expected_index: object = None, **kw: object) -> dict:
    """:func:`assess` on every series of a dict plus the panel matrix: per dimension x check, in how many series it flagged something and how many observations were flagged in all. Series in name order."""
    if not isinstance(frames, dict) or not frames:
        raise QualityError("frames is a non-empty dict of name -> DataFrame")
    reports = {}
    for k in sorted(frames):
        ac = asset_class.get(k, "equity") if isinstance(asset_class, dict) else asset_class
        reports[k] = assess(frames[k], str(k), asset_class=ac, expected_index=expected_index, **kw)
    matrix: dict = {d: {} for d in DIMENSIONS}
    for chk, (dim, _) in CHECKS.items():
        run = [c for rep in reports.values() for c in rep.checks if c.check == chk and c.applicable]
        matrix[dim][chk] = {"series_applicable": len(run), "series_flagged": sum(1 for c in run if c.n_flagged), "n_flagged": sum(c.n_flagged for c in run), "n_checked": sum(c.n_checked for c in run),
                            "worst_severity": max((c.severity for c in run), key=SEVERITY_ORDER.index, default="not_applicable")}
    return {"series": {k: v.as_dict() for k, v in reports.items()}, "matrix": matrix, "dimensions": list(DIMENSIONS), "n_series": len(reports), "composite_score": None, "score_note": NO_SCORE_NOTE,
            "legacy_quality_score_label": UNCALIBRATED_LABEL}
