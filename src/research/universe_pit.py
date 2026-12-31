"""Historical universe membership (MASTER_SPEC S5.1.07): who could be held on a date, as it was KNOWN at a later instant, stored bitemporally.

Why this exists. A backtest that picks its names from today's constituents has used the future: the companies that failed, were acquired or dropped out are missing, so what is left are survivors
(survivorship bias), and a name that joined an index because it had already risen is a future constituent leaking into the past. ``universelab.membership`` and ``ml.realism.Membership`` already hold *valid-time*
membership from a table the person supplies; they do not say when each fact became known, and they cannot say for which periods the history is incomplete. This module adds both, on the platform's
existing append-only :class:`research.datalayer.BitemporalStore`, and bridges to those classes so that the existing study workflows consume it (``universelab.membership.eligibility`` accepts a
:class:`PitUniverse`; ``to_membership`` returns the ``ml.realism.Membership`` the ML simulation uses).

Model. Events per security (the stored value codes): ``add`` (becomes a member on its *effective* date), ``remove`` (leaves the universe but may still trade), ``delist`` (stops trading: the terminal event, a
delisting return policy is then required, see ``datalayer.apply_delisting``). Each event has an *effective* date (valid time) and a *known* date (knowledge time: when the fact was recorded or became public).
A correction is a new row for the same effective date with a later known date; nothing is updated. The state of a security on date ``d``, for research that knows what was known at ``k`` is that of the latest
event with ``effective <= d`` and ``known <= k``. Two reading modes:

* ``as_known="final"`` (default): all knowledge up to ``known_at`` (default: everything recorded). What a researcher who has the complete, corrected history would say the membership was on ``d``. Right for
  evaluating a past period *if* the history is declared complete for it.
* ``as_known="decision"``: each date ``d`` uses only the events known on ``d`` itself (``k = d``): what the researcher of that day could have known, retroactive corrections apply only from the day they
  were recorded. Superseded revisions are kept for this reading (``BitemporalStore.all_revisions``), so a correction recorded for the same effective date later does not erase what was believed before;
  an explicit ``known_at`` after ``d`` only caps what may be read (events recorded after ``known_at`` are never used), it does not make later revisions visible on ``d``. Right for a walk-forward that must not use later knowledge of membership.

The store refuses ``known < effective`` (a value cannot be known before the instant it describes), so an index change announced before it takes effect is recorded with ``known = effective``: this is the
conservative direction (the announcement is not used early) and it is stated here, not hidden.

Completeness is a first-class, bitemporal fact. ``declare_coverage(from, status, known)`` says that from ``from`` onward the history is ``complete`` (every addition, removal and delisting is recorded),
``incomplete`` (some are missing: a survivor-only table, say) or ``unavailable`` (nothing is known). A date with no declaration is ``unavailable``. Research that asks for ``strict=True`` is REFUSED
(:class:`UniverseHistoryError`) for any date not covered by a ``complete`` declaration; otherwise the result carries the per-date status and ``hindsight_risk=True`` so that the dependence is flagged beside
every result. Present-day constituents are never turned into history by this module: there is deliberately no constructor from "today's list", and an empty universe reports ``unavailable``.
"""

from __future__ import annotations

import pandas as pd

from ..utils.timeparse import parse_time, time_list

from .datalayer import BitemporalStore, DataLayerError, refuse_zoneless_known

EVENTS = {"add": 1.0, "remove": 0.0, "delist": -1.0}
_KIND = {v: k for k, v in EVENTS.items()}
COVERAGE = {"unavailable": 0.0, "incomplete": 1.0, "complete": 2.0}
_COV = {v: k for k, v in COVERAGE.items()}
COVERAGE_KEY = "__coverage__"
MAX_EVENTS = 20000
FOREVER = "2262-01-01"                                                                          # later than any knowledge time that can be stored


class UniverseHistoryError(ValueError):
    """Research that needs a membership history that is not recorded as complete for the dates asked."""


def _t(x) -> pd.Timestamp:
    return parse_time(x, "timestamp", UniverseHistoryError)


def _te(x, policy: str = "refuse") -> pd.Timestamp:
    """An effective time: the strict gate (a zone-less clock time is refused, an explicit zone is converted to UTC), returned as an AWARE UTC instant so the store's own gate sees the zone."""
    try:
        refuse_zoneless_known(x, "effective", policy)
    except DataLayerError as error:
        raise UniverseHistoryError(str(error)) from None
    return _t(x).tz_localize("UTC")


def _tk(x, policy: str = "refuse") -> pd.Timestamp:
    """A knowledge time: like :func:`_t`, and a zone-less clock TEXT is refused (see ``datalayer.refuse_zoneless_known``)."""
    try:
        refuse_zoneless_known(x, "known", policy)
    except DataLayerError as error:
        raise UniverseHistoryError(str(error)) from None
    k = _t(x)
    if k > _t(FOREVER):
        raise UniverseHistoryError(f"known {k} is later than the end-of-time sentinel {FOREVER}: a record known that late would be invisible to the final view")
    return k.tz_localize("UTC")          # an AWARE instant: the store's own gate then sees a zone


def _index(dates) -> pd.DatetimeIndex:
    """A DatetimeIndex whose every element passes :func:`_t` (numbers are refused, not read as epoch nanoseconds)."""
    if isinstance(dates, pd.DatetimeIndex):
        return dates
    return time_list(dates if not isinstance(dates, (str, bytes)) else [dates], "dates", UniverseHistoryError)


class PitUniverse:
    """An effective-dated, knowledge-dated universe. ``store`` may be shared with other series (the series name is ``universe:<name>``)."""

    def __init__(self, name: str = "universe", store: BitemporalStore | None = None):
        if not str(name).strip():
            raise UniverseHistoryError("a universe has a name")
        self.name = str(name)
        self.series = f"universe:{self.name}"
        self.store = store if store is not None else BitemporalStore()

    # ------------------------------------------------------------------------------------------------------------------------------ writing
    def record(self, security: str, kind: str, effective, known=None, note: str = "") -> int:
        """One event. ``known`` defaults to ``effective`` (no earlier knowledge is assumed). ``known < effective`` is refused by the store."""
        if kind not in EVENTS:
            raise UniverseHistoryError(f"kind must be one of {list(EVENTS)}")
        sec = str(security).strip().upper()
        if not sec or sec.lower() == COVERAGE_KEY:
            raise UniverseHistoryError("a security identifier is required")
        pol = getattr(self.store, "naive_clock", "refuse")
        eff = _te(effective, pol)
        if known is None and eff.tz_convert(None) > _t(FOREVER):
            raise UniverseHistoryError(f"effective {eff} (also its default known time) is later than the end-of-time sentinel {FOREVER}: the record would be invisible to the final view")
        try:
            return self.store.append(self.series, sec, eff, eff if known is None else _tk(known, pol), EVENTS[kind], source="universe_event", note=note)
        except DataLayerError as error:
            raise UniverseHistoryError(str(error)) from None

    def declare_coverage(self, effective, status: str, known=None, note: str = "") -> int:
        """From ``effective`` the history is ``status`` (complete | incomplete | unavailable), as known from ``known``."""
        if status not in COVERAGE:
            raise UniverseHistoryError(f"status must be one of {list(COVERAGE)}")
        pol = getattr(self.store, "naive_clock", "refuse")
        eff = _te(effective, pol)
        if known is None and eff.tz_convert(None) > _t(FOREVER):
            raise UniverseHistoryError(f"effective {eff} (also its default known time) is later than the end-of-time sentinel {FOREVER}")
        try:
            return self.store.append(self.series, COVERAGE_KEY, eff, eff if known is None else _tk(known, pol), COVERAGE[status], source="universe_coverage", note=note)
        except DataLayerError as error:
            raise UniverseHistoryError(str(error)) from None

    def record_snapshot(self, members, effective, known=None) -> dict:
        """A COMPLETE list of the members on ``effective`` (a dated index-constituent file). Securities not yet members are added; securities that were members (as known at ``known``) and are absent from
        the list are removed. The caller asserts the list is complete, which is the only way a list can imply removals."""
        pol = getattr(self.store, "naive_clock", "refuse")
        eff = _te(effective, pol)
        k = eff if known is None else _tk(known, pol)
        want = {str(m).strip().upper() for m in members}
        if not want:
            raise UniverseHistoryError("a snapshot lists at least one member")
        have = {s for s, v in self._state_at(eff.tz_convert(None), k).items() if v == "add"}
        added, removed = sorted(want - have), sorted(have - want)
        for s in added:
            self.record(s, "add", eff, k, note="snapshot")
        for s in removed:
            self.record(s, "remove", eff, k, note="absent from complete snapshot")
        return {"added": added, "removed": removed}

    # ------------------------------------------------------------------------------------------------------------------------------ reading
    def _events(self, known_at, revisions: bool = False) -> pd.DataFrame:
        """Events known at ``known_at``. ``revisions=False``: the latest revision per (security, effective date) (the final, corrected view). ``revisions=True``: every revision
        including superseded ones, which the decision-time reading needs (a correction recorded later must not erase what was believed earlier)."""
        df = self.store.all_revisions(self.series, None, known_at) if revisions else self.store.as_of(self.series, None, known_at)
        if df.empty:
            return df.assign(kind=pd.Series(dtype=object))
        df = df.copy()
        df["valid_time"] = df["valid_time"].dt.tz_convert(None)
        df["known_time"] = df["known_time"].dt.tz_convert(None)
        df["kind"] = [("coverage" if e == COVERAGE_KEY else _KIND[float(v)]) for e, v in zip(df["entity"], df["value"])]
        if revisions:
            return df.sort_values(["entity", "valid_time", "known_time", "id"], kind="stable").reset_index(drop=True)
        return df.sort_values(["entity", "valid_time", "known_time"], kind="stable").reset_index(drop=True)

    def _state_at(self, day, known) -> dict:
        ev = self._events(known)
        ev = ev[(ev["entity"] != COVERAGE_KEY) & (ev["valid_time"] <= _t(day))]
        out = {}
        for sec, g in ev.groupby("entity"):
            out[sec] = g.iloc[-1]["kind"]
        return out

    def securities(self) -> list[str]:
        ev = self._events(FOREVER)
        return sorted(set(ev["entity"]) - {COVERAGE_KEY})

    def n_events(self) -> int:
        return self.store.count()

    def coverage_on(self, dates, known_at=None, as_known: str = "final") -> pd.Series:
        """The declared completeness of the history on each date (``unavailable`` where nothing was declared by then). In ``decision`` mode a declaration counts from its known date."""
        self._gate_dates(dates, as_known)
        return self._coverage(_index(dates), known_at, as_known)

    def _gate_dates(self, dates, as_known: str) -> None:
        """In BOTH reading modes each date is judged as an instant (round 21: the final mode used to read a zone-less clock text as naive UTC, so membership flipped with the hour): a zone-less clock time (text or naive intraday index) is refused like every other read (``naive_clock='utc'`` on the store is the explicit legacy policy)."""
        if getattr(self.store, "naive_clock", "refuse") == "refuse":
            from ..utils.timeparse import refuse_naive_clock_times
            refuse_naive_clock_times(dates, "dates", UniverseHistoryError)

    def _coverage(self, idx, known_at, as_known: str) -> pd.Series:
        ev = self._events(known_at if known_at is not None else FOREVER, revisions=as_known == "decision")
        c = ev[ev["entity"] == COVERAGE_KEY]
        out = []
        for d in idx:
            lim = d.to_datetime64()
            sel = c[(c["valid_time"].to_numpy() <= lim) & ((c["known_time"].to_numpy() <= lim) if as_known == "decision" else True)]
            out.append("unavailable" if sel.empty else _COV[float(sel.iloc[-1]["value"])])
        return pd.Series(out, index=idx, name="coverage")

    def eligible(self, dates, securities, known_at=None, as_known: str = "final", strict: bool = False) -> tuple[pd.DataFrame, dict]:
        """``(frame, report)``: a date x security boolean frame (member on that date) and the report. With ``strict`` a date outside a ``complete`` coverage declaration raises
        :class:`UniverseHistoryError` naming the first such date and its status. A security the universe never recorded is not a member (and is listed in ``unrecorded``)."""
        if as_known not in ("final", "decision"):
            raise UniverseHistoryError("as_known must be 'final' or 'decision'")
        self._gate_dates(dates, as_known)
        idx = _index(dates)
        secs = [str(s).strip().upper() for s in securities]
        if len(idx) == 0 or not secs:
            raise UniverseHistoryError("dates and securities must not be empty")
        cov = self._coverage(idx, known_at, as_known)
        bad = cov[cov != "complete"]
        if strict and len(bad):
            raise UniverseHistoryError(f"the universe history is {bad.iloc[0]!r} on {bad.index[0].date()} ({len(bad)} of {len(idx)} dates are not covered by a complete history): research that depends on membership is refused; "
                                       "declare a complete history for the period or use strict=False and read the flag")
        final_at = known_at if known_at is not None else FOREVER
        base = self._events(final_at, revisions=as_known == "decision")
        ev = base[base["entity"] != COVERAGE_KEY]
        by = {s: g for s, g in ev.groupby("entity")}
        out = pd.DataFrame(False, index=idx, columns=secs)
        for s in secs:
            g = by.get(s)
            if g is None:
                continue
            eff = g["valid_time"].to_numpy()
            kn = g["known_time"].to_numpy()
            kinds = g["kind"].to_numpy()
            for i, d in enumerate(idx):
                lim = d.to_datetime64()
                sel = (eff <= lim) & ((kn <= lim) if as_known == "decision" else True)
                out.iat[i, out.columns.get_loc(s)] = bool(sel.any() and kinds[sel][-1] == "add") if sel.any() else False
        unrecorded = sorted(set(secs) - set(by))
        report = {"universe": self.name, "known_at": None if known_at is None else str(_t(known_at)), "as_known": as_known, "strict": bool(strict),
                  "coverage": {k: int(v) for k, v in cov.value_counts().items()}, "complete_for_all_dates": bool(len(bad) == 0), "hindsight_risk": bool(len(bad) > 0),
                  "first_uncovered_date": None if bad.empty else str(bad.index[0].date()), "unrecorded": unrecorded,
                  "limitation": None if len(bad) == 0 else "membership is not recorded as complete for some dates: results may be conditional on survivors (survivorship bias) and are not corrected here; nothing is inferred from present-day constituents"}
        return out, report

    def delisted_on(self, security: str, known_at=None):
        """The effective date of the security's delisting as known at ``known_at`` (or None)."""
        ev = self._events(known_at if known_at is not None else FOREVER)
        d = ev[(ev["entity"] == str(security).upper()) & (ev["kind"] == "delist")]
        return None if d.empty else d.iloc[-1]["valid_time"]

    def history(self, security: str, known_at=None) -> pd.DataFrame:
        ev = self._events(known_at if known_at is not None else FOREVER)
        return ev[ev["entity"] == str(security).upper()][["valid_time", "known_time", "kind"]].rename(columns={"valid_time": "effective", "known_time": "known"}).reset_index(drop=True)

    def to_membership(self, known_at=None, coverage: str | None = None):
        """The ``ml.realism.Membership`` (listings with start/end/status) for the existing ML simulation and universe study. ``coverage`` defaults to ``complete`` only if EVERY coverage declaration says complete, ``partial`` if any
        says otherwise, ``none`` with no declaration."""
        from ..ml.realism import Listing, Membership

        ev = self._events(known_at if known_at is not None else FOREVER)
        ev = ev[ev["entity"] != COVERAGE_KEY]
        listings, cur = [], None
        for sec, g in ev.groupby("entity"):
            cur = None
            for r in g.itertuples():
                if r.kind == "add" and cur is None:
                    cur = r.valid_time
                elif r.kind in ("remove", "delist") and cur is not None:
                    if r.valid_time > cur:
                        listings.append(Listing(sec, sec, cur, r.valid_time, "delisted" if r.kind == "delist" else "suspended", note=r.kind))
                    cur = None
            if cur is not None:
                listings.append(Listing(sec, sec, cur, None, "active"))
        if coverage is None:
            cov = self._events(known_at if known_at is not None else FOREVER)
            cov = cov[cov["entity"] == COVERAGE_KEY]
            coverage = "none" if cov.empty else ("complete" if all(float(v) == COVERAGE["complete"] for v in cov["value"]) else "partial")
        if not listings:
            raise UniverseHistoryError("the universe has no recorded membership")
        return Membership(listings, coverage=coverage)
