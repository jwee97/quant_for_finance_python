"""Research-integrity checks (MASTER_SPEC S5): detectors for the ways a research dataset silently uses information it should not have, each with a planted-defect control that it MUST catch and a clean
control that it MUST pass (``controls()``, run by the tests and by ``scripts/run_research_architecture_studies.py``).

Every check returns ``{"check", "passed", "findings": [...], "n_findings", "scope"}``. ``passed`` is False when a defect of the kind the check looks for is present. A check certifies only what it tests
(``scope`` says so): a clean result does not prove the dataset is free of other leaks, and where real historical data are unavailable the mechanism is verified on constructed fixtures only.

Checks (and what they reuse):

* ``truncation_invariance``  look-ahead / future information in features: features computed on data cut at ``t`` must equal the features computed on the full data at every date ``<= t``. Exact, assumption-free
  for a deterministic builder; detects ``shift(-k)``, centred windows, full-sample normalisation, any use of later rows.
* ``survivorship``           names recorded as having left the universe during the sample (``research.universe_pit``) that are absent from the price panel, and a panel in which no name ever ends.
* ``vintage_use``            values used in a decision that differ from the value public at the decision date (a revised value used before its revision was released).
* ``corporate_actions``      recorded splits not reflected in the unadjusted series / unexplained discontinuities (``data.health.check_corporate_actions``).
* ``delisting``              for a delisting date YOU supply: prices printed after that date, and a delisting with no recorded terminal-return policy. It does NOT detect a series that merely stops: a series that ends inside the panel with no delisting date given passes (it cannot tell a delisting from a data gap or the end of the sample; use ``survivorship`` against a recorded membership history for that).
* ``stale_prices``           runs of unchanged prices (``data.health.check_series``).
* ``closed_market``          observations dated on days the exchange calendar is closed, and missing sessions (``instruments.calendars``).
* ``alignment``              cross-market joins that use a value not yet available at the decision time, or not the latest available (``datalayer.align_asof`` as the reference).
* ``missing_data``           missing share and longest gap per column.
* ``overlapping_labels``     training rows whose label interval reaches into the test window (``ml.intervals``), purge/embargo violated.
* ``dataset_mutation``       a frame whose hash differs from the recorded one (``ml.provenance.frame_hash``).
* ``provenance_match``       a contract's declared provenance against the data it claims to describe (hash, observed/available times, universe, fields).
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from ..ml.provenance import frame_hash


def _legacy_hashes(frame) -> tuple:
    """The version-3 (round-20 algorithm), version-2 and version-1 content hashes of a frame (legacy, labelled); a frame the legacy forms cannot represent (a datetime outside the nanosecond range) has none."""
    out = []
    for v in (3, 2, 1):
        try:
            out.append(frame_hash(frame, v)["sha256"])
        except (OverflowError, ValueError, pd.errors.OutOfBoundsDatetime):
            pass
    return tuple(out)
from .contracts import ts as _ts            # strict: a number is not a timestamp
from .contracts import time_index as _time_index, ContractError as _ContractError


def _with_time_index(series, name: str):
    """``series`` with its index read as times, a numeric (yyyymmdd) index refused."""
    out = series.copy()
    out.index = _time_index(series.index, f"{name} index")
    return out


def _d(x, name: str = "date") -> str:
    """``YYYY-MM-DD`` of a time, through the strict parser."""
    return str(_ts(x, name).date())


def _res(check: str, findings: list[dict], scope: str) -> dict:
    return {"check": check, "passed": len(findings) == 0, "findings": findings[:50], "n_findings": len(findings), "scope": scope}


# ------------------------------------------------------------------------------------------------------------------------------ look-ahead
@checked_counts(non_negative=('tol',))
def truncation_invariance(builder, data: pd.DataFrame, cuts, tol: float = 1e-10) -> dict:
    """``builder(data) -> DataFrame`` indexed like ``data``. For each cut ``t`` the builder is run on ``data.loc[:t]``; its rows must equal the full-data builder's rows ``<= t``.

    A difference means a row of the features depends on data after its own date (the rows of the truncated run are all that the researcher of day ``t`` could have computed)."""
    if not isinstance(data, (pd.DataFrame, pd.Series)):
        raise _ContractError("data must be a DataFrame indexed by date")
    data = data.copy()
    data.index = _time_index(data.index, "data index")               # a numeric (yyyymmdd) index would make every cut a 1970 slice; a string index is read as dates
    full = builder(data)
    findings = []
    for c in cuts:
        t = _ts(c, "cut")
        cut = builder(data.loc[:t])
        ref = full.loc[:t]
        if not cut.index.equals(ref.index):
            findings.append({"cut": str(t.date()), "problem": "the truncated run has different dates than the full run up to the cut"})
            continue
        a, b = cut.to_numpy(dtype=float), ref.to_numpy(dtype=float)
        same = (np.isnan(a) & np.isnan(b)) | (np.abs(np.nan_to_num(a) - np.nan_to_num(b)) <= tol * (1 + np.abs(np.nan_to_num(b))))
        if not same.all():
            r, col = np.argwhere(~same)[0]
            findings.append({"cut": str(t.date()), "first_difference_date": str(ref.index[r].date()), "feature": str(ref.columns[col]), "rows_differing": int((~same.all(axis=1)).sum()),
                             "problem": "the feature at this date changes when later data are removed: it uses information from after its own date"})
    return _res("truncation_invariance", findings, "exact for the given deterministic builder at the given cuts; says nothing about leaks that do not change the feature values (e.g. a label used as a feature is caught by overlapping_labels/availability checks instead)")


# ------------------------------------------------------------------------------------------------------------------------------ survivorship
@checked_counts(non_negative=('end_tolerance_days',), whole=('end_tolerance_days',))
def survivorship(prices: pd.DataFrame, universe=None, start=None, end=None, known_at=None, end_tolerance_days: int = 5) -> dict:
    """The price panel against the recorded membership history. ``universe`` is a ``research.universe_pit.PitUniverse``. Findings: securities recorded as removed/delisted inside ``[start, end]`` that are NOT in
    the panel (their history was dropped: survivors only), and (without a universe) a panel in which every name has data to the end of the sample (nothing ever ended)."""
    prices = prices.copy()
    prices.index = _time_index(prices.index, "prices index")         # numbers are refused (the index arithmetic below would be on 1970 instants); strings are read as dates
    px = prices.dropna(how="all")
    if not len(px):
        raise _ContractError("prices hold no observation")
    lo = _ts(start, "start") if start is not None else px.index[0]
    hi = _ts(end, "end") if end is not None else px.index[-1]
    findings = []
    if universe is not None:
        ev = universe._events(known_at if known_at is not None else "2262-01-01")
        gone = ev[(ev["entity"] != "__coverage__") & (ev["kind"].isin(["remove", "delist"])) & (ev["valid_time"] >= lo) & (ev["valid_time"] <= hi)]
        for r in gone.itertuples():
            if r.entity not in prices.columns:
                findings.append({"security": r.entity, "event": r.kind, "effective": str(r.valid_time.date()), "problem": "left the universe during the sample but has no price history in the panel: survivors only"})
    last = prices.apply(lambda s: s.last_valid_index())
    ended = [c for c, d in last.items() if d is not None and (hi - d).days > end_tolerance_days]
    if universe is None and not ended and prices.shape[1] >= 5:
        findings.append({"problem": f"all {prices.shape[1]} names have prices up to the end of the sample: no name ever ended, which is what a list of present-day constituents looks like (survivorship bias)"})
    return _res("survivorship", findings, "compares the panel with the recorded history; with no recorded history it can only flag the signature of a survivor-only panel")


# ------------------------------------------------------------------------------------------------------------------------------ vintages
@checked_counts(non_negative=('tol',))
def vintage_use(used: pd.DataFrame, records: pd.DataFrame, tol: float = 1e-12) -> dict:
    """``used`` has ``reference_date``, ``decision_date`` and ``value`` (what the pipeline fed the model for that reference period at that decision); ``records`` the vintage log (``reference_date, value, available_at``,
    optional ``vintage``). Finding: the used value differs from the value public at the decision date."""
    from ..ml.pit import PITError, known_value

    used, records = used.copy(), records.copy()                      # a number in a time column is refused (pandas reads 20300228 as nanoseconds since 1970: every value would look public)
    for frame, cols, label in ((used, ("reference_date", "decision_date"), "used"), (records, ("reference_date", "available_at"), "records")):
        for col in cols:
            if col not in frame.columns:
                raise _ContractError(f"{label} needs a {col!r} column")
            frame[col] = _time_index(frame[col], f"{label}.{col}")
    findings = []
    for r in used.itertuples():
        try:
            truth = known_value(records, r.reference_date, r.decision_date)
        except (PITError, ValueError, KeyError) as error:
            findings.append({"reference_date": _d(r.reference_date, "reference_date"), "decision_date": _d(r.decision_date, "decision_date"), "problem": f"no value was public: {error}"})
            continue
        if not np.isfinite(truth):
            findings.append({"reference_date": _d(r.reference_date, "reference_date"), "decision_date": _d(r.decision_date, "decision_date"), "used": float(r.value), "problem": "no value was public at the decision date, yet one was used"})
        elif abs(float(r.value) - float(truth)) > tol * (1 + abs(truth)):
            findings.append({"reference_date": _d(r.reference_date, "reference_date"), "decision_date": _d(r.decision_date, "decision_date"), "used": float(r.value), "public_then": float(truth),
                             "problem": "the value used differs from the one public at the decision date (a later revision, or a value not yet released)"})
    return _res("vintage_use", findings, "compares each used value with the record's own vintage log; assumes the log's availability times are correct")


# ------------------------------------------------------------------------------------------------------------------------------ corporate actions, delisting, stale, closed markets
def corporate_actions(close: pd.Series, splits: pd.DataFrame | None = None, adjusted: pd.Series | None = None) -> dict:
    """A recorded split missing from the series or an unexplained discontinuity of a split-like size, via ``data.health.check_corporate_actions``."""
    from ..data.health import check_corporate_actions

    close = _with_time_index(close, "close")
    adjusted = None if adjusted is None else _with_time_index(adjusted, "adjusted")
    if splits is not None and len(splits):
        splits = splits.copy()
        splits["date"] = _time_index(splits["date"], "splits.date")
        if not {"date", "ratio"} <= set(splits.columns):
            raise _ContractError("splits needs 'date' and 'ratio' columns")
        # the ratio is validated strictly (a number that is finite, > 0 and <= 1e6; a string such as '2', a flag or a missing value is refused) by data.health.check_corporate_actions
    f = [x.as_dict() for x in check_corporate_actions(close, adjusted, splits) if x.severity in ("warning", "error")]
    return _res("corporate_actions", f, "split-sized discontinuities (2:1..20:1) only; dividends, spin-offs and mergers are not detected")


@checked_counts(non_negative=('last_valid_tolerance_days',), whole=('last_valid_tolerance_days',))
def delisting(close: pd.Series, delist_date=None, terminal_return_recorded: bool = False, last_valid_tolerance_days: int = 5) -> dict:
    """For a delisting date supplied by the caller: prices after it, and no terminal-return policy. A series that stops with no ``delist_date`` is NOT flagged (documented limitation)."""
    s = _with_time_index(close, "close").dropna()
    findings = []
    if delist_date is not None:
        d = _ts(delist_date, "delist_date")
        after = s[s.index > d + pd.Timedelta(days=1)]
        if len(after):
            findings.append({"problem": f"{len(after)} price observations after the delisting date {d.date()} (first {after.index[0].date()})"})
        if not terminal_return_recorded:
            findings.append({"problem": f"delisted on {d.date()} with no terminal-return policy recorded (see datalayer.apply_delisting): the position's last return is unknown, not zero"})
    return _res("delisting", findings, "uses the delisting date and policy flag you supply; it cannot discover a delisting from prices")


@checked_counts(positive=('min_run',), whole=('min_run',))
def stale_prices(close: pd.Series, min_run: int = 5) -> dict:
    from ..data.health import check_series

    close = _with_time_index(close, "close")
    f = [x.as_dict() for x in check_series(close.to_frame("close"), "close", stale_run=min_run) if x.check in ("stale_prices", "stale_series")]
    return _res("stale_prices", f, f"runs of at least {min_run} identical consecutive prices")


def closed_market(index, calendar: str = "US", observed_close: pd.Series | None = None) -> dict:
    """Observations on days the exchange calendar is closed (a price stamped on a holiday is a carried-forward or mis-dated value) and sessions with no observation."""
    from ..instruments.calendars import get_calendar

    cal = get_calendar(calendar)
    idx = _time_index(index, "index").normalize().unique().sort_values()
    findings = []
    closed = [d for d in idx if not cal.is_business_day(d)]
    if closed:
        findings.append({"problem": f"{len(closed)} observations fall on days {calendar} is closed (first {closed[0].date()})", "dates": [str(d.date()) for d in closed[:10]]})
    exp = cal.business_days(idx[0], idx[-1])
    missing = exp.difference(idx)
    if len(missing):
        findings.append({"problem": f"{len(missing)} {calendar} sessions have no observation (first {missing[0].date()})", "dates": [str(d.date()) for d in missing[:10]], "kind": "missing_sessions"})
    return _res("closed_market", findings, f"the built-in {calendar} calendar (no early closes or ad-hoc closures)")


# ------------------------------------------------------------------------------------------------------------------------------ alignment, missing data, labels
@checked_counts(non_negative=('tol',))
def alignment(series: dict[str, pd.DataFrame], decision_times, claimed: pd.DataFrame, tol: float = 1e-12) -> dict:
    """``claimed`` has one row per decision time and one column per series: the values the pipeline joined. Each must equal the latest value with ``available_at <= decision`` (``datalayer.align_asof``)."""
    from .datalayer import align_asof

    ref = align_asof(series, decision_times)
    findings = []
    cl = claimed.copy()
    cl.index = _time_index(cl.index, "claimed index")
    cl = cl.tz_localize("UTC") if cl.index.tz is None else cl.tz_convert("UTC")
    for name in series:
        for t in ref.index:
            truth, got = ref.loc[t, name], cl.loc[t, name] if t in cl.index else np.nan
            if (np.isnan(truth) and np.isnan(got)) or (np.isfinite(truth) and np.isfinite(got) and abs(truth - got) <= tol * (1 + abs(truth))):
                continue
            findings.append({"series": name, "decision": str(t), "joined": None if np.isnan(got) else float(got), "latest_available": None if np.isnan(truth) else float(truth),
                             "problem": "the joined value is not the latest one available at the decision time (a value from the future, or an older one than necessary)"})
    return _res("alignment", findings, "reference is the latest value with available_at <= decision; assumes the availability times you give are right")


@checked_counts(non_negative=('max_share', 'max_gap'), whole=('max_gap',))
def missing_data(frame: pd.DataFrame, max_share: float = 0.05, max_gap: int = 5) -> dict:
    findings = []
    for c in frame.columns:
        s = frame[c]
        share = float(s.isna().mean())
        run = int((s.isna().astype(int).groupby((~s.isna()).cumsum()).cumsum()).max()) if s.isna().any() else 0
        if share > max_share or run > max_gap:
            findings.append({"column": str(c), "missing_share": share, "longest_gap": run, "problem": f"missing share {share:.3f} (limit {max_share}) or gap {run} (limit {max_gap})"})
    return _res("missing_data", findings, "counts NaN only; a value that is present but wrong is not detected")


@checked_counts(non_negative=('embargo', 'lag'), positive=('horizon',), whole=('embargo', 'horizon', 'lag'))
def overlapping_labels(n_dates: int, lag: int, horizon: int, train_positions, test_positions, embargo: int = 0) -> dict:
    """Training rows whose label (days ``p + lag`` to ``p + lag + horizon``) is not available by the first test decision less the embargo: the label reaches into the test window (``ml.intervals``)."""
    from ..ml.intervals import eligible_for_fit

    tr = np.asarray(sorted(train_positions), dtype=np.int64)
    te = np.asarray(sorted(test_positions), dtype=np.int64)
    if len(te) == 0 or len(tr) == 0:
        raise ValueError("train and test positions must not be empty")
    ok = eligible_for_fit(tr, lag, horizon, int(te[0]), embargo)
    bad = tr[~ok]
    findings = [] if len(bad) == 0 else [{"n_rows": int(len(bad)), "first_position": int(bad[0]), "problem": f"{len(bad)} training rows have labels ending after the first test decision (position {int(te[0])}) less the embargo {embargo}: their labels overlap the test period"}]
    return _res("overlapping_labels", findings, "interval arithmetic on the dataset's own date axis; independent of the data values")


# ------------------------------------------------------------------------------------------------------------------------------ mutation and provenance
def dataset_mutation(frame: pd.DataFrame, recorded_sha256: str) -> dict:
    h = frame_hash(frame)["sha256"]
    legacy = _legacy_hashes(frame)                                                    # a hash recorded before hash version 2 (datetime unit in the dtype text) still matches, labelled legacy
    f = [] if recorded_sha256 == h or recorded_sha256 in legacy else [{"recorded": recorded_sha256, "actual": h, "problem": "the data no longer hash to the recorded value: they were changed after the version was recorded"}]
    return _res("dataset_mutation", f, "full-content hash of index, columns, dtypes and values")


def provenance_match(snapshot, frame: pd.DataFrame | None = None, date_col: str | None = None, recomputed_hash: str | None = None) -> dict:
    """A ``DataSnapshot`` against the data it claims to describe: content hash (given or recomputed), that the data's last date is not after ``available_through``, and that the declared fields exist."""
    p = snapshot.provenance
    f = []
    if frame is not None:
        h = recomputed_hash or frame_hash(frame)["sha256"]
        if p.content_hash and p.content_hash != h and (recomputed_hash or p.content_hash not in _legacy_hashes(frame)):
            f.append({"problem": "the declared content hash does not match the data", "declared": p.content_hash, "actual": h})
        miss = [c for c in snapshot.fields if c not in frame.columns]
        if miss:
            f.append({"problem": f"declared fields not in the data: {miss[:5]}"})
        if date_col is not None:
            if date_col not in frame.columns:
                raise _ContractError(f"date_col {date_col!r} is not a column of the data")
            idx = _time_index(frame[date_col], f"date column {date_col!r}")
        elif isinstance(frame.index, pd.DatetimeIndex):
            idx = frame.index
        elif frame.index.equals(pd.RangeIndex(len(frame))):
            idx = None                                                   # a default positional index carries no dates: nothing to examine (give date_col to examine a column)
        else:
            idx = _time_index(frame.index, "frame index")               # a numeric index is refused, a string index is read as dates (never skipped silently)
        if idx is not None and len(idx) and p.available_through is not None and idx.max() > _ts(p.available_through, "available_through"):
            f.append({"problem": f"the data contain dates up to {idx.max().date()}, after the declared available_through {_d(p.available_through, 'available_through')}"})
    return _res("provenance_match", f, "hash, field names and the last date; lineage strings are not verified")


# ------------------------------------------------------------------------------------------------------------------------------ controls
def _builders():
    def momentum_clean(d):
        return pd.DataFrame({"mom5": d["close"].pct_change(5), "vol10": d["close"].pct_change().rolling(10).std()})

    def momentum_leaky(d):                                                                 # planted: a forward return and a full-sample z-score
        out = momentum_clean(d)
        out["lead1"] = d["close"].pct_change().shift(-1)
        return out

    def zscore_fullsample(d):                                                              # planted: normalisation over the whole sample uses the future mean and sd
        r = d["close"].pct_change()
        return pd.DataFrame({"z": (r - r.mean()) / r.std()})

    def zscore_expanding(d):                                                               # clean: expanding statistics use only the past
        r = d["close"].pct_change()
        return pd.DataFrame({"z": (r - r.expanding(20).mean()) / r.expanding(20).std()})

    return momentum_clean, momentum_leaky, zscore_fullsample, zscore_expanding


def controls(seed: int = 7) -> list[dict]:
    """Deterministic planted-defect fixtures (each MUST be caught: ``expect_pass=False``) and clean controls (each MUST pass). Returns one row per control with the check result."""
    from .universe_pit import PitUniverse

    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2020-01-01", periods=300)
    px = pd.Series(100 * np.cumprod(1 + 0.01 * rng.standard_normal(300)), index=idx)
    data = px.to_frame("close")
    clean, leaky, zfull, zexp = _builders()
    cuts = [idx[120], idx[200], idx[260]]
    rows = []

    def add(name, expect_pass, res):
        rows.append({"control": name, "expect_pass": expect_pass, "passed": res["passed"], "caught_as_designed": res["passed"] == expect_pass, "n_findings": res["n_findings"], "check": res["check"]})

    add("lookahead: forward return as a feature (planted)", False, truncation_invariance(leaky, data, cuts))
    add("lookahead: full-sample z-score (planted)", False, truncation_invariance(zfull, data, cuts))
    add("lookahead: trailing features (clean)", True, truncation_invariance(clean, data, cuts))
    add("lookahead: expanding z-score (clean)", True, truncation_invariance(zexp, data, cuts))
    # survivorship
    u = PitUniverse("c")
    u.declare_coverage("2019-01-01", "complete")
    for s in ("A", "B", "C", "D", "E", "F"):
        u.record(s, "add", "2019-01-01")
    u.record("F", "delist", "2020-06-01")
    panel = pd.DataFrame({s: px * (1 + 0.1 * i) for i, s in enumerate("ABCDEF")})
    add("survivorship: delisted name dropped from the panel (planted)", False, survivorship(panel.drop(columns="F"), u))
    withF = panel.copy()
    withF.loc[withF.index > "2020-06-01", "F"] = np.nan
    add("survivorship: delisted name kept until its delisting (clean)", True, survivorship(withF, u))
    add("survivorship: nobody ever ends (planted signature)", False, survivorship(panel))
    # vintages
    rec = pd.DataFrame({"reference_date": ["2020-03-31", "2020-03-31"], "value": [2.0, 2.6], "available_at": ["2020-04-30", "2020-06-25"], "vintage": [0, 1]})
    add("vintage: revised value used before its release (planted)", False, vintage_use(pd.DataFrame({"reference_date": ["2020-03-31"], "decision_date": ["2020-05-15"], "value": [2.6]}), rec))
    add("vintage: first release used at the time (clean)", True, vintage_use(pd.DataFrame({"reference_date": ["2020-03-31"], "decision_date": ["2020-05-15"], "value": [2.0]}), rec))
    # corporate actions
    split_px = px.copy()
    split_px.loc[split_px.index >= idx[150]] = split_px.loc[split_px.index >= idx[150]] / 2.0
    sp = pd.DataFrame({"date": [idx[150]], "ratio": [2.0]})
    add("corporate action: 2:1 split in an unadjusted series (clean, recorded)", True, corporate_actions(split_px, sp))
    add("corporate action: split-size drop with no record (planted)", False, corporate_actions(split_px, None))
    # delisting
    add("delisting: prices continue after the delisting date (planted)", False, delisting(px, idx[100], True))
    add("delisting: no terminal return policy (planted)", False, delisting(px.loc[:idx[100]], idx[100], False))
    add("delisting: ends at delisting with a policy (clean)", True, delisting(px.loc[:idx[100]], idx[100], True))
    # stale
    stale = px.copy()
    stale.iloc[50:60] = stale.iloc[50]
    add("stale prices: 10 identical closes (planted)", False, stale_prices(stale))
    add("stale prices: random walk (clean)", True, stale_prices(px))
    # closed market
    hol = idx.append(pd.DatetimeIndex(["2020-07-04"])).sort_values()                  # 4 July 2020 is a Saturday: closed
    add("closed market: observation on a weekend (planted)", False, closed_market(hol, "US"))
    add("closed market: June 2020, weekdays only, no holiday (clean)", True, closed_market(pd.bdate_range("2020-06-01", "2020-06-30"), "US"))
    add("closed market: Thanksgiving 2020 observed (planted)", False, closed_market(pd.bdate_range("2020-11-16", "2020-11-30"), "US"))
    # alignment
    sa = {"jp": pd.DataFrame({"available_at": ["2020-01-03T06:00:00Z", "2020-01-06T06:00:00Z"], "value": [10.0, 20.0]})}
    dt_ = ["2020-01-03T08:00:00Z", "2020-01-03T22:00:00Z"]
    add("alignment: value published later than the decision used (planted)", False, alignment(sa, dt_, pd.DataFrame({"jp": [10.0, 20.0]}, index=dt_)))
    add("alignment: latest available value (clean)", True, alignment(sa, dt_, pd.DataFrame({"jp": [10.0, 10.0]}, index=dt_)))
    # missing
    gap = pd.DataFrame({"x": np.where(np.arange(100) % 7 == 0, np.nan, 1.0), "y": np.where((np.arange(100) > 30) & (np.arange(100) < 50), np.nan, 1.0)})
    add("missing data: 20-row gap (planted)", False, missing_data(gap, 0.5, 5))
    add("missing data: complete (clean)", True, missing_data(pd.DataFrame({"x": np.ones(50)})))
    # overlapping labels
    add("overlapping labels: no purge, horizon 10 (planted)", False, overlapping_labels(400, 1, 10, range(0, 200), range(200, 260), 0))
    add("overlapping labels: purged by lag+horizon (clean)", True, overlapping_labels(400, 1, 10, range(0, 189), range(200, 260), 0))
    # mutation / provenance
    base = pd.DataFrame({"a": np.arange(10.0)})
    h = frame_hash(base)["sha256"]
    mutated = base.copy()
    mutated.iloc[3, 0] += 1e-9
    add("dataset mutation: one value changed by 1e-9 (planted)", False, dataset_mutation(mutated, h))
    add("dataset mutation: unchanged (clean)", True, dataset_mutation(base.copy(), h))
    from . import contracts as C

    snap = C.DataSnapshot(snapshot_id="s", as_of="2020-12-31", universe=("a",), fields=("a",), provenance=C.Provenance(source="platform", content_hash=h, observed_through="2020-12-30", available_through="2020-12-30"))
    add("provenance: declared hash for different data (planted)", False, provenance_match(snap, mutated))
    add("provenance: matching data (clean)", True, provenance_match(snap, base))
    return rows
