"""The research data-contract endpoints (MASTER_SPEC section 5: contracts, historical universe membership, currency and unit normalisation, calendars, provenance and the integrity checks).

``GET  /api/datacontracts/catalog``     the 13 contracts with their fields and rules, the integrity checks, unit scales, stale-FX policies, universe event kinds and calendars
``GET  /api/datacontracts/controls``    the planted-defect and clean controls of the integrity checks, run now (each planted defect must be caught, each clean control must pass)
``POST /api/datacontracts/validate``    ``{contract, record}``: build one contract from a JSON record; the backend refuses a record that breaks its rules (400 with the rule)
``POST /api/datacontracts/adapt``       ``{source: pit_frame|vintages|signal|experiment, ...}``: contracts built from point-in-time rows, a macro vintage log, a prediction panel or a registered experiment
``POST /api/datacontracts/universe``    bitemporal universe events + coverage declarations and a membership query (``known_at``, ``as_known``, ``strict``)
``POST /api/datacontracts/fx``          point-in-time exchange rates, an explicit stale policy, a multi-currency valuation and its reconciliation, one conversion with its round trip
``POST /api/datacontracts/units``       return-unit conversion (decimal / percent / bps)
``POST /api/datacontracts/calendar``    exchange-calendar facts: sessions, holidays, next/previous business day, adjustment conventions
``POST /api/datacontracts/provenance``  full-content hashes of posted columns and their comparison (what changed, where)
``POST /api/datacontracts/integrity``   one integrity check on posted data (look-ahead builders, stale prices, closed-market days, alignment, vintages, split discontinuities, mutation, labels ...)

Every body is strictly typed: booleans are not numbers, a string is not a number, NaN/inf are refused, an explicit ``null`` is refused except where a field is documented as nullable, an unknown key is refused by name,
sizes are capped before anything is allocated, and nothing is stored or fetched: the calculators work on what is posted (source ``user_file``) or on registered ML experiments (source ``platform``).
"""

from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from ..utils.timeparse import parse_time, refuse_naive_clock_time, time_list
from ..assets import common
from ..ml.provenance import frame_hash
from ..research import adapters as ad
from ..research import contracts as C
from ..research import integrity as it
from ..research import units as un
from ..research import universe_pit as up
from .api import ApiError
from .payload import clean
from .typed import boolean, choice, items, num, only, text

MAX_CELLS = 40000
MAX_STR = 500
MAX_INT = 10 ** 300                                                                                       # float(10**400) raises OverflowError: refuse such integers before they reach a float
LEVEL_MAPS = {"RiskForecast": ("var", "es")}
NULLABLE = {"observed_through", "available_through", "uncertainty_sd", "quantiles", "assumed_cost_bps", "notional"}
BOOLEAN_FIELDS = {"leakage_checked"}
TUPLE_FIELDS = {"universe", "fields", "assumptions", "lineage", "orders", "forecast_ids", "levels", "values", "samples", "warnings", "limitations", "simulated_assumptions"}
NOTE = "Calculators over the data you post; nothing is stored or fetched. A passing check certifies only what its scope says; none of this is evidence of alpha."


def _env(name: str, data: dict, notes: list[str], source: str = "user_file") -> dict:
    return clean(common.envelope(name, data, {"datacontracts": source}, [], None, notes + [NOTE]))


MIN_YEAR, MAX_YEAR = 1700, 2250          # pandas nanosecond timestamps cover 1677-09-22 to 2262-04-11; date arithmetic outside them raises NotImplementedError (a 500), so the API refuses earlier


def _date(v, key: str) -> pd.Timestamp:
    if isinstance(v, bool) or not isinstance(v, str) or not v or len(v) > 40:
        raise ApiError(f"{key} must be a date string")
    t = parse_time(v, key, ApiError)                                    # 'now'/'today' (wall clock) and unparseable text are refused with a 400
    if not MIN_YEAR <= t.year <= MAX_YEAR:
        raise ApiError(f"{key} must be a date between {MIN_YEAR} and {MAX_YEAR} (the range every calendar and timestamp operation here supports), got {v[:40]!r}")
    return t


def _instant(v, key: str) -> pd.Timestamp:
    """A knowledge / availability time of a WRITE or alignment: the same strict gate as the stores (a zone-less clock time is a 400), returned as an AWARE UTC instant so the library gate sees the zone."""
    if isinstance(v, str):
        refuse_naive_clock_time(v, key, ApiError)
    t = _date(v, key)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _dates(v, key: str, lo: int = 1, hi: int = 5000) -> pd.DatetimeIndex:
    if not isinstance(v, list) or not lo <= len(v) <= hi:
        raise ApiError(f"{key} must be a list of {lo} to {hi} dates")
    return time_list([_date(x, f"{key}[]") for x in v], key, ApiError)


def _floats(v, key: str, lo: int = 1, hi: int = 5000, allow_null: bool = False) -> list[float]:
    if not isinstance(v, list) or not lo <= len(v) <= hi:
        raise ApiError(f"{key} must be a list of {lo} to {hi} numbers")
    out = []
    for x in v:
        if x is None and allow_null:
            out.append(float("nan"))
            continue
        if isinstance(x, bool) or not isinstance(x, (int, float)) or (isinstance(x, int) and abs(x) > MAX_INT) or not math.isfinite(float(x)):
            raise ApiError(f"{key} must hold finite numbers" + (" or null for a missing value" if allow_null else ""))
        out.append(float(x))
    return out


def _rows(body: dict, key: str, cap: int, need: set, optional: set = frozenset(), minimum: int = 1) -> list[dict]:
    rows = items(body, key, cap, minimum=minimum)
    for r in rows:
        if not isinstance(r, dict) or not need <= set(r) or set(r) - need - set(optional):
            raise ApiError(f"each entry of {key} needs {sorted(need)}" + (f" and may have {sorted(optional)}" if optional else ""))
    return rows


def _scan(node, path: str, state: dict, depth: int = 0) -> None:
    """Strict JSON typing of a contract record before anything is built: caps, no NaN/inf, no stray booleans, no explicit null outside the documented nullable fields."""
    state["n"] += 1
    if state["n"] > 6000 or depth > 6:
        raise ApiError("the record is too large or too deeply nested")
    leaf = path.split(".")[-1].split("[")[0]
    if node is None:
        if leaf not in NULLABLE:
            raise ApiError(f"{path} must not be null (an explicit null is not a value; omit the field)")
    elif isinstance(node, bool):
        if leaf not in BOOLEAN_FIELDS and ".constraints." not in path:                  # constraint flags (long_only, fully_invested) are the one place booleans mean booleans
            raise ApiError(f"{path} must not be a boolean")
    elif isinstance(node, float):
        if not math.isfinite(node):
            raise ApiError(f"{path} must be finite")
    elif isinstance(node, str):
        if len(node) > MAX_STR:
            raise ApiError(f"{path} is longer than {MAX_STR} characters")
    elif isinstance(node, dict):
        if len(node) > 2000:
            raise ApiError(f"{path} has more than 2000 keys")
        for k, v in node.items():
            _scan(v, f"{path}.{k}", state, depth + 1)
    elif isinstance(node, list):
        if len(node) > 2000:
            raise ApiError(f"{path} has more than 2000 entries")
        for i, v in enumerate(node):
            _scan(v, f"{path}[{i}]", state, depth + 1)
    elif isinstance(node, int):
        if abs(node) > MAX_INT:
            raise ApiError(f"{path} is an integer too large to be a value (more than {MAX_INT:.0e} in magnitude)")
    else:
        raise ApiError(f"{path} has an unsupported type")


def _level_keys(mapping, key: str) -> dict:
    """JSON object keys are always strings, so a level map ``{"0.95": 0.02}`` is the only form the API can receive. Each key is parsed strictly (plain decimal, no sign, exponent, space, inf or nan; two
    keys that denote the same number are refused) and the contract receives numeric levels."""
    if not isinstance(mapping, dict):
        raise ApiError(f"{key} must be an object mapping a level to a number")
    out: dict = {}
    for k, v in mapping.items():
        if not isinstance(k, str) or not re.fullmatch(r"(?:0|[1-9][0-9]*)(?:\.[0-9]{1,15})?", k):
            raise ApiError(f"{key} level {k!r} is not a plain decimal number such as '0.95'")
        lvl = float(k)
        if lvl in out:
            raise ApiError(f"{key} has the level {lvl} twice")
        out[lvl] = v
    return out


def build_contract(name: str, record) -> object:
    """A contract from a JSON record, with the strict typing above; the contract's own ``__post_init__`` then enforces its rules (``ContractError`` -> HTTP 400)."""
    cls = C.CONTRACTS.get(name)
    if cls is None or not isinstance(name, str):
        raise ApiError(f"contract must be one of {sorted(C.CONTRACTS)}")
    if not isinstance(record, dict):
        raise ApiError("record must be a JSON object")
    _scan(record, "record", {"n": 0})
    allowed = {f.name for f in C.fields(cls)}
    extra = set(record) - allowed
    if extra:
        raise ApiError(f"{name} has no field {sorted(extra)[0]!r}; it has {sorted(allowed)}")
    kw = {}
    for k, v in record.items():
        if k == "provenance":
            if not isinstance(v, dict):
                raise ApiError("provenance must be an object")
            pa = {f.name for f in C.fields(C.Provenance)}
            if set(v) - pa:
                raise ApiError(f"provenance has no field {sorted(set(v) - pa)[0]!r}; it has {sorted(pa)}")
            try:
                kw[k] = C.Provenance(**{a: (tuple(b) if a == "lineage" and isinstance(b, list) else b) for a, b in v.items()})
            except C.ContractError as error:
                raise ApiError(str(error)) from None
        elif k in LEVEL_MAPS.get(name, ()):
            kw[k] = _level_keys(v, k)
        elif k in TUPLE_FIELDS:
            if not isinstance(v, list):
                raise ApiError(f"{k} must be a list")
            kw[k] = tuple(v)
        else:
            kw[k] = v
    try:
        return cls(**kw)
    except C.ContractError as error:
        raise ApiError(str(error)) from None
    except TypeError as error:
        raise ApiError(f"{name}: {error}") from None


class DataContractsApi:
    def __init__(self, app=None, ml=None):
        self.app, self.ml = app, ml

    def get_routes(self) -> dict:
        return {"/api/datacontracts/catalog": self.catalog, "/api/datacontracts/controls": self.controls}

    def post_routes(self) -> dict:
        def guard(fn, path):
            def run(body):
                if not isinstance(body, dict):
                    raise ApiError(f"{path} takes a JSON object")
                try:
                    return fn(body)
                except OverflowError:                                                                    # a number too large for a float that no typed check caught: a clean 400, never a 500
                    raise ApiError(f"{path}: a number in the request is too large to be a value") from None
            return run
        return {f"/api/datacontracts/{k}": guard(getattr(self, k), f"/api/datacontracts/{k}") for k in ("validate", "adapt", "universe", "fx", "units", "calendar", "provenance", "integrity")}

    # ------------------------------------------------------------------------------------------------------------------------------ catalogue and controls
    def catalog(self, q: dict) -> dict:
        if q:
            raise ApiError("/api/datacontracts/catalog takes no settings")
        from ..instruments.calendars import HOLIDAY_RULES

        return clean({"contracts": C.catalog(), "integrity_checks": ["truncation_invariance", "stale_prices", "closed_market", "missing_data", "overlapping_labels", "alignment", "vintage_use", "corporate_actions", "delisting", "dataset_mutation"],
                      "scales": list(un.SCALES), "stale_modes": list(un.STALE_MODES), "universe_events": list(up.EVENTS), "coverage_statuses": list(up.COVERAGE), "calendars": sorted(HOLIDAY_RULES) + ["US+TARGET (joint)"],
                      "adapt_sources": ["pit_frame", "vintages", "signal", "experiment"], "notes": [NOTE]})

    def controls(self, q: dict) -> dict:
        if q:
            raise ApiError("/api/datacontracts/controls takes no settings")
        rows = it.controls()
        return _env("datacontracts_controls", {"rows": rows, "n": len(rows), "all_caught_as_designed": all(r["caught_as_designed"] for r in rows),
                                               "planted_caught": sum(1 for r in rows if not r["expect_pass"] and not r["passed"]), "planted": sum(1 for r in rows if not r["expect_pass"]),
                                               "clean_passed": sum(1 for r in rows if r["expect_pass"] and r["passed"]), "clean": sum(1 for r in rows if r["expect_pass"])},
                    ["Deterministic fixtures (seeded): every planted defect must be flagged and every clean control must pass. They show the mechanism works; they say nothing about the defects in your data."], source="simulated")

    # ------------------------------------------------------------------------------------------------------------------------------ validate / adapt
    def validate(self, body: dict) -> dict:
        only(body, {"contract", "record"}, "/api/datacontracts/validate")
        name = body.get("contract")
        if isinstance(name, bool) or not isinstance(name, str):
            raise ApiError(f"contract must be one of {sorted(C.CONTRACTS)}")
        obj = build_contract(name, body.get("record"))
        notes = [f"{name} satisfies its rules: " + "; ".join(C.RULES.get(name, ["field types"]))]
        return _env("datacontracts_validate", {"valid": True, "contract": name, "record": C.to_dict(obj), "rules": C.RULES.get(name, []), "assumptions_stated": bool(obj.assumptions) if hasattr(obj, "assumptions") else None}, notes)

    def adapt(self, body: dict) -> dict:
        src = choice(body, "source", ("pit_frame", "vintages", "signal", "experiment"), None)
        if src == "experiment":
            only(body, {"source", "id"}, "/api/datacontracts/adapt")
            eid = text(body, "id", None, 120)
            if eid is None or self.ml is None:
                raise ApiError("id is required, and the ML registry must be available")
            try:
                rep = self.ml.registry.report(eid)
            except Exception as error:                                                       # RegistryError and friends: an unknown id
                raise ApiError(str(error)) from None
            try:
                man = C.manifest_from_report(rep)
                art = None
                try:
                    art = ad.artifact_from_report(rep)
                except ad.AdapterError as error:
                    note = str(error)
                else:
                    note = "ModelArtifact built from the last fold's recorded fit_cutoff"
            except (C.ContractError, KeyError) as error:
                raise ApiError(str(error)) from None
            return _env("datacontracts_adapt", {"manifest": C.to_dict(man), "artifact": None if art is None else C.to_dict(art), "artifact_note": note}, ["Contracts are views of the registered experiment; nothing was changed."], source="platform")
        only(body, {"source", "rows", "as_of", "name", "horizon_days", "unit", "scale", "model_version", "assumptions"} if src == "signal" else {"source", "rows", "as_of", "name"}, "/api/datacontracts/adapt")
        a = _date(body.get("as_of"), "as_of")
        name = text(body, "name", "series", 80)
        try:
            if src == "pit_frame":
                rows = _rows(body, "rows", 5000, {"entity", "available_at", "value"}, {"period_end"})
                df = pd.DataFrame([{"entity": str(r["entity"]), "available_at": _date(r["available_at"], "available_at"), "value": _floats([r["value"]], "value")[0],
                                    **({"period_end": _date(r["period_end"], "period_end")} if "period_end" in r else {})} for r in rows])
                snap, rep = ad.pit_frame_snapshot(df, a, name, entity_col="entity", observed_col="period_end" if "period_end" in df else None, value_cols=("value",), source="user_file")
                return _env("datacontracts_adapt", {"snapshot": C.to_dict(snap), "report": rep}, ["Rows that became public after as_of were dropped and counted; they never enter the hash."])
            if src == "vintages":
                rows = _rows(body, "rows", 5000, {"reference_date", "value", "available_at"}, {"vintage"})
                df = pd.DataFrame([{"reference_date": _date(r["reference_date"], "reference_date"), "value": _floats([r["value"]], "value")[0], "available_at": _date(r["available_at"], "available_at"),
                                    "vintage": int(num(r, "vintage", 0, 0, 1000, integer=True))} for r in rows])
                snap, used = ad.vintage_snapshot(df, a, name, source="user_file")
                return _env("datacontracts_adapt", {"snapshot": C.to_dict(snap), "values_as_known": [{"reference_date": str(r.reference_date.date()), "value": float(r.value), "vintage": int(r.vintage)} for r in used.itertuples()]},
                            ["For each reference period the latest vintage public by as_of; a later revision is invisible."])
            rows = _rows(body, "rows", 5000, {"date", "asset", "value"})
            panel = pd.DataFrame([{"date": _date(r["date"], "date"), "asset": str(r["asset"])[:40], "value": _floats([r["value"]], "value")[0]} for r in rows]).pivot_table(index="date", columns="asset", values="value", aggfunc="last")
            if panel.shape[1] > 200:
                raise ApiError("at most 200 assets")
            h = num(body, "horizon_days", 5.0, 1e-6, 3650.0)
            unit = choice(body, "unit", ("simple_return", "log_return", "excess_return", "rank_score", "probability_up"), "rank_score")
            scale = choice(body, "scale", C.SCALES, "decimal")
            mv = text(body, "model_version", "user-signal-v0", 80)
            notes = items(body, "assumptions", 20, minimum=1)
            if not all(isinstance(x, str) and x.strip() and len(x) <= 300 for x in notes):
                raise ApiError("assumptions must be a list of 1 to 20 non-blank strings of at most 300 characters stating what the signal assumes (what the score means, the model class, the data treatment)")
            fc = ad.forecasts_from_panel(panel, a, h, mv, C.Provenance(source="user_file", content_hash=frame_hash(panel)["sha256"], observed_through=panel.index[panel.index <= a][-1] if (panel.index <= a).any() else None,
                                                                         available_through=panel.index[panel.index <= a][-1] if (panel.index <= a).any() else None), unit=unit, scale=scale, assumptions=tuple(notes))
            return _env("datacontracts_adapt", {"forecasts": [C.to_dict(f) for f in fc[:200]], "n": len(fc), "target_time": str(fc[0].target_time)}, ["Each forecast carries horizon, as_of, uncertainty status, model version, provenance and assumptions."])
        except (ad.AdapterError, C.ContractError, un.UnitError) as error:
            raise ApiError(str(error)) from None

    # ------------------------------------------------------------------------------------------------------------------------------ universe
    def universe(self, body: dict) -> dict:
        only(body, {"name", "events", "coverage", "query"}, "/api/datacontracts/universe")
        events = _rows(body, "events", 2000, {"security", "kind", "effective"}, {"known"})
        cov = _rows(body, "coverage", 200, {"effective", "status"}, {"known"}, minimum=0) if "coverage" in body else []
        q = body.get("query")
        if not isinstance(q, dict):
            raise ApiError("query must be an object")
        only(q, {"dates", "securities", "known_at", "as_known", "strict"}, "query")
        dates = _dates(q.get("dates"), "query.dates", 1, 400)
        secs = items(q, "securities", 60)
        if any(isinstance(s, bool) or not isinstance(s, str) or not s.strip() or len(s) > 20 for s in secs):
            raise ApiError("securities must be non-empty strings of at most 20 characters")
        as_known = choice(q, "as_known", ("final", "decision"), "final")
        strict = boolean(q, "strict", False)
        ka = _instant(q["known_at"], "known_at") if "known_at" in q else None            # a time of day needs a zone (Z / +HH:MM); aware instants are accepted
        u = up.PitUniverse(text(body, "name", "universe", 60))
        try:
            for e in events:
                if isinstance(e["security"], bool) or not isinstance(e["security"], str) or isinstance(e["kind"], bool) or not isinstance(e["kind"], str):
                    raise ApiError("security and kind must be strings")
                u.record(e["security"], e["kind"], _instant(e["effective"], "effective"), _instant(e["known"], "known") if "known" in e else None)
            for c in cov:
                if isinstance(c["status"], bool) or not isinstance(c["status"], str):
                    raise ApiError("status must be a string")
                u.declare_coverage(_instant(c["effective"], "effective"), c["status"], _instant(c["known"], "known") if "known" in c else None)
            el, rep = u.eligible(dates, secs, known_at=ka, as_known=as_known, strict=strict)
            covs = u.coverage_on(dates, ka, as_known)
        except (up.UniverseHistoryError, ValueError) as error:
            if isinstance(error, ApiError):
                raise
            raise ApiError(str(error)) from None
        rows = [{"date": str(d.date()), "coverage": covs.loc[d], "members": int(el.loc[d].sum()), **{c: bool(el.loc[d, c]) for c in el.columns[:30]}} for d in el.index[:200]]
        return _env("datacontracts_universe", {"rows": rows, "report": rep}, [
            "Membership on a date is the latest event with effective <= date and known <= the knowledge limit; a removal known only later is invisible to earlier research. A date outside a 'complete' coverage declaration is flagged (or refused with strict=true). "
            "No history is inferred from present-day constituents."])

    # ------------------------------------------------------------------------------------------------------------------------------ fx and units
    def fx(self, body: dict) -> dict:
        only(body, {"base", "rates", "policy", "at", "positions", "cash", "convert"}, "/api/datacontracts/fx")
        base = text(body, "base", "USD", 10)
        pol = body.get("policy")
        if not isinstance(pol, dict):
            raise ApiError("policy must be an object {mode, fresh_within_hours, max_age_hours}: there is no default stale policy")
        only(pol, {"mode", "fresh_within_hours", "max_age_hours"}, "policy")
        try:
            policy = un.StalePolicy(choice(pol, "mode", un.STALE_MODES, None), pd.Timedelta(hours=num(pol, "fresh_within_hours", 24.0, 0.0, 1e5)), pd.Timedelta(hours=num(pol, "max_age_hours", 120.0, 0.0, 1e5)))
            book = un.FxRateBook(base)
            for r in _rows(body, "rates", 2000, {"currency", "valid_time", "base_per_unit"}, {"available_at"}):
                if isinstance(r["currency"], bool) or not isinstance(r["currency"], str):
                    raise ApiError("currency must be a string")
                book.add(r["currency"], _instant(r["valid_time"], "valid_time"), r["base_per_unit"], _instant(r["available_at"], "available_at") if "available_at" in r else None)
            at = _instant(body.get("at"), "at")                                              # aware UTC: a zone-less clock time is a 400, as for the rates
            pos = []
            for r in (_rows(body, "positions", 200, {"symbol", "quantity", "price", "currency"}, {"multiplier", "allow_negative_price"}, minimum=0) if "positions" in body else []):
                if isinstance(r["symbol"], bool) or not isinstance(r["symbol"], str) or isinstance(r["currency"], bool) or not isinstance(r["currency"], str):
                    raise ApiError("symbol and currency must be strings")
                pos.append(un.Position(r["symbol"], r["quantity"], r["price"], r["currency"], r.get("multiplier", 1.0), r.get("allow_negative_price", False)))
            cash = []
            for r in (_rows(body, "cash", 50, {"amount", "currency"}, minimum=0) if "cash" in body else []):
                if isinstance(r["currency"], bool) or not isinstance(r["currency"], str):
                    raise ApiError("currency must be a string")
                cash.append(un.Money(r["amount"], r["currency"]))
            out: dict = {}
            if pos or cash:
                out["valuation"] = un.value_portfolio(pos, book, at, policy, cash)
            cv = body.get("convert")
            if cv is not None:
                if not isinstance(cv, dict):
                    raise ApiError("convert must be an object {amount, from, to}")
                only(cv, {"amount", "from", "to"}, "convert")
                if any(isinstance(cv.get(k), bool) or not isinstance(cv.get(k), str) for k in ("from", "to")):
                    raise ApiError("convert.from and convert.to must be currency strings")
                m = un.Money(cv.get("amount"), cv["from"])
                c1 = book.convert(m, cv["to"], at, policy)
                out["conversion"] = c1.as_dict()
                out["roundtrip_relative_error"] = un.roundtrip_error(book, m, cv["to"], at, policy)
            if not out:
                raise ApiError("give positions/cash to value, or convert")
        except (un.UnitError, ValueError, TypeError) as error:
            raise ApiError(str(error)) from None
        return _env("datacontracts_fx", out, ["A rate is usable at an instant only if it was available by then; a stale rate is refused or carried forward and flagged as the stated policy says; a value already in the base currency is not converted again. Rates are the ones you posted."])

    def units(self, body: dict) -> dict:
        only(body, {"value", "from", "to"}, "/api/datacontracts/units")
        v = num(body, "value", None, -1e12, 1e12) if "value" in body else None
        if v is None:
            raise ApiError("value is required")
        src, dst = choice(body, "from", un.SCALES, None), choice(body, "to", un.SCALES, None)
        d = un.to_decimal(v, src)
        return _env("datacontracts_units", {"value": v, "from": src, "to": dst, "decimal": d, "converted": un.convert_scale(v, src, dst)}, ["decimal 0.01 = percent 1.0 = bps 100 = one percent."])

    # ------------------------------------------------------------------------------------------------------------------------------ calendar and provenance
    def calendar(self, body: dict) -> dict:
        from ..instruments.calendars import CONVENTIONS, get_calendar

        only(body, {"calendar", "start", "end", "check_dates", "convention"}, "/api/datacontracts/calendar")
        name = text(body, "calendar", "US", 40)
        try:
            cal = get_calendar(name)
        except KeyError as error:
            raise ApiError(str(error.args[0])) from None
        s, e = _date(body.get("start"), "start"), _date(body.get("end"), "end")
        if e < s or (e - s).days > 3660:
            raise ApiError("start..end must be at most 3660 days and in order")
        conv = choice(body, "convention", tuple(CONVENTIONS), "modified_following")
        days = cal.business_days(s, e)
        hol = [str(d.date()) for d in pd.date_range(s, e, freq="D") if d.weekday() < 5 and not cal.is_business_day(d)]
        sessions = []
        for d in days[:10]:
            o, c = cal.session_bounds(d)
            sessions.append({"date": str(d.date()), "open_utc": str(o), "close_utc": str(c)})
        checks = []
        for d in (_dates(body["check_dates"], "check_dates", 1, 200) if "check_dates" in body else []):
            checks.append({"date": str(d.date()), "is_business_day": bool(cal.is_business_day(d)), "next": str(cal.next_business_day(d).date()), "previous": str(cal.previous_business_day(d).date()), "adjusted": str(cal.adjust(d, conv).date())})
        return _env("datacontracts_calendar", {"calendar": name, "n_business_days": int(len(days)), "weekday_holidays": hol[:100], "sessions_first_10": sessions, "checks": checks, "convention": conv},
                    ["Built-in rule calendars (US, TARGET, GBLO, 24x7, WEEKDAY and unions). Early closes, ad-hoc closures and other exchanges are NOT modelled; session bounds use the IANA time zone so daylight-saving shifts are respected."], source="platform")

    def provenance(self, body: dict) -> dict:
        only(body, {"a", "b"}, "/api/datacontracts/provenance")

        def frame(x, key):
            if not isinstance(x, dict):
                raise ApiError(f"{key} must be {{index: [dates], columns: {{name: [numbers|null]}}}}")
            only(x, {"index", "columns"}, key)
            idx = _dates(x.get("index"), f"{key}.index", 1, 5000)
            cols = x.get("columns")
            if not isinstance(cols, dict) or not 1 <= len(cols) <= 40 or len(cols) * len(idx) > MAX_CELLS:
                raise ApiError(f"{key}.columns must hold 1 to 40 columns and at most {MAX_CELLS} cells")
            return pd.DataFrame({str(k): _floats(v, f"{key}.columns.{k}", len(idx), len(idx), allow_null=True) for k, v in cols.items()}, index=idx)
        a = frame(body.get("a"), "a")
        out = {"a": frame_hash(a)}
        if "b" in body:
            b = frame(body["b"], "b")
            out["b"] = frame_hash(b)
            out["identical"] = out["a"]["sha256"] == out["b"]["sha256"]
            diffs = []
            if not out["identical"]:
                if list(a.columns) != list(b.columns) or not a.index.equals(b.index):
                    diffs.append({"problem": "columns or index differ"})
                else:
                    ne = ~((a.to_numpy() == b.to_numpy()) | (np.isnan(a.to_numpy()) & np.isnan(b.to_numpy())))
                    for r, c in np.argwhere(ne)[:20]:
                        diffs.append({"date": str(a.index[r].date()), "column": str(a.columns[c]), "a": None if np.isnan(a.iat[r, c]) else float(a.iat[r, c]), "b": None if np.isnan(b.iat[r, c]) else float(b.iat[r, c])})
            out["differences"] = diffs
        return _env("datacontracts_provenance", out, ["The hash covers the index, column names, dtypes and every value (one bit pattern for NaN): any change, however small, changes it."])

    # ------------------------------------------------------------------------------------------------------------------------------ integrity
    def integrity(self, body: dict) -> dict:
        check = choice(body, "check", ("truncation_invariance", "stale_prices", "closed_market", "missing_data", "overlapping_labels", "alignment", "vintage_use", "corporate_actions", "delisting", "dataset_mutation"), None)
        try:
            if check == "truncation_invariance":
                only(body, {"check", "dates", "close", "builder"}, "/api/datacontracts/integrity")
                d = pd.DataFrame({"close": _floats(body.get("close"), "close", 60, 5000)}, index=_dates(body.get("dates"), "dates", 60, 5000))
                if len(d) != len(body["close"]) or d.index.has_duplicates or not d.index.is_monotonic_increasing:
                    raise ApiError("dates must be increasing, unique and as many as close")
                if (d["close"] <= 0).any():
                    raise ApiError("close must be positive")
                clean_b, leaky, zfull, zexp = it._builders()
                bmap = {"trailing_features": clean_b, "forward_return_planted": leaky, "fullsample_zscore_planted": zfull, "expanding_zscore": zexp}
                b = choice(body, "builder", tuple(bmap), None)
                n = len(d)
                res = it.truncation_invariance(bmap[b], d, [d.index[int(n * f)] for f in (0.4, 0.6, 0.8)])
            elif check == "stale_prices":
                only(body, {"check", "dates", "close", "min_run"}, "/api/datacontracts/integrity")
                s = pd.Series(_floats(body.get("close"), "close", 2, 5000), index=_dates(body.get("dates"), "dates", 2, 5000))
                if len(s) != len(body["close"]):
                    raise ApiError("dates and close must have the same length")
                res = it.stale_prices(s, int(num(body, "min_run", 5, 2, 500, integer=True)))
            elif check == "closed_market":
                only(body, {"check", "dates", "calendar"}, "/api/datacontracts/integrity")
                from ..instruments.calendars import get_calendar

                cname = text(body, "calendar", "US", 40)
                try:
                    get_calendar(cname)
                except KeyError as error:
                    raise ApiError(str(error.args[0])) from None
                res = it.closed_market(_dates(body.get("dates"), "dates", 2, 5000), cname)
            elif check == "missing_data":
                only(body, {"check", "columns", "max_share", "max_gap"}, "/api/datacontracts/integrity")
                cols = body.get("columns")
                if not isinstance(cols, dict) or not 1 <= len(cols) <= 40:
                    raise ApiError("columns must hold 1 to 40 named lists")
                f = pd.DataFrame({str(k): _floats(v, f"columns.{k}", 1, 5000, allow_null=True) for k, v in cols.items()})
                res = it.missing_data(f, num(body, "max_share", 0.05, 0.0, 1.0), int(num(body, "max_gap", 5, 0, 5000, integer=True)))
            elif check == "overlapping_labels":
                only(body, {"check", "lag", "horizon", "train_start", "train_end", "test_start", "test_end", "embargo"}, "/api/datacontracts/integrity")
                def g(k, lo=0, hi=1000000):
                    if k not in body:
                        raise ApiError(f"{k} is required")
                    return int(num(body, k, None, lo, hi, integer=True))
                ts_, te_, ss_, se_ = g("train_start"), g("train_end"), g("test_start"), g("test_end")
                if not (ts_ <= te_ and ss_ <= se_):
                    raise ApiError("ranges must be in order")
                res = it.overlapping_labels(se_ + 1, g("lag", 0, 1000), g("horizon", 1, 1000), range(ts_, te_ + 1), range(ss_, se_ + 1), int(num(body, "embargo", 0, 0, 1000, integer=True)))
            elif check == "alignment":
                only(body, {"check", "series", "decision_times", "claimed"}, "/api/datacontracts/integrity")
                s = body.get("series")
                if not isinstance(s, dict) or not 1 <= len(s) <= 10:
                    raise ApiError("series must hold 1 to 10 named lists of {available_at, value}")
                frames = {}
                for k, rows in s.items():
                    if not isinstance(rows, list) or not 1 <= len(rows) <= 2000 or not all(isinstance(r, dict) and set(r) == {"available_at", "value"} for r in rows):
                        raise ApiError(f"series {k!r} must be a list of {{available_at, value}}")
                    frames[str(k)] = pd.DataFrame({"available_at": [_instant(r["available_at"], "available_at") for r in rows], "value": _floats([r["value"] for r in rows], f"series {k!r} value", 1, 2000)})
                dtv = body.get("decision_times")
                if not isinstance(dtv, list) or not 1 <= len(dtv) <= 500:
                    raise ApiError("decision_times must be a list of 1 to 500 dates")
                dt = time_list([_instant(x, "decision_times[]") for x in dtv], "decision_times", ApiError).tz_localize("UTC")          # aware UTC instants: the library gate sees the zone
                cl = body.get("claimed")
                if not isinstance(cl, dict) or set(cl) != set(frames):
                    raise ApiError("claimed must hold one list of joined values per series")
                claimed = pd.DataFrame({k: _floats(v, f"claimed.{k}", len(dt), len(dt), allow_null=True) for k, v in cl.items()}, index=dt)
                res = it.alignment(frames, list(dt), claimed)
            elif check == "vintage_use":
                only(body, {"check", "records", "used"}, "/api/datacontracts/integrity")
                rec = _rows(body, "records", 3000, {"reference_date", "value", "available_at"}, {"vintage"})
                rf = pd.DataFrame([{"reference_date": _date(r["reference_date"], "reference_date"), "value": _floats([r["value"]], "value")[0], "available_at": _date(r["available_at"], "available_at"),
                                    "vintage": int(num(r, "vintage", 0, 0, 1000, integer=True))} for r in rec])
                us = _rows(body, "used", 3000, {"reference_date", "decision_date", "value"})
                uf = pd.DataFrame([{"reference_date": _date(r["reference_date"], "reference_date"), "decision_date": _date(r["decision_date"], "decision_date"), "value": _floats([r["value"]], "value")[0]} for r in us])
                res = it.vintage_use(uf, rf)
            elif check == "corporate_actions":
                only(body, {"check", "dates", "close", "splits"}, "/api/datacontracts/integrity")
                s = pd.Series(_floats(body.get("close"), "close", 5, 5000), index=_dates(body.get("dates"), "dates", 5, 5000))
                if len(s) != len(body["close"]):
                    raise ApiError("dates and close must have the same length")
                sp = None
                if body.get("splits"):
                    sr = _rows(body, "splits", 200, {"date", "ratio"})
                    ratios = _floats([r["ratio"] for r in sr], "ratio", 1, 200)
                    if any(x <= 0 or x > 1e6 for x in ratios):
                        raise ApiError("every split ratio must be a finite number > 0 and at most 1e6 (a zero or negative ratio is not a split)")
                    sp = pd.DataFrame({"date": [_date(r["date"], "date") for r in sr], "ratio": ratios})
                res = it.corporate_actions(s, sp)
            elif check == "delisting":
                only(body, {"check", "dates", "close", "delist_date", "terminal_return_recorded"}, "/api/datacontracts/integrity")
                s = pd.Series(_floats(body.get("close"), "close", 2, 5000), index=_dates(body.get("dates"), "dates", 2, 5000))
                if len(s) != len(body["close"]):
                    raise ApiError("dates and close must have the same length")
                res = it.delisting(s, _date(body.get("delist_date"), "delist_date"), boolean(body, "terminal_return_recorded", False))
            else:
                only(body, {"check", "index", "columns", "recorded_sha256"}, "/api/datacontracts/integrity")
                fr = self.provenance({"a": {"index": body.get("index"), "columns": body.get("columns")}})                    # same typing and caps as the provenance route
                idx = _dates(body["index"], "index", 1, 5000)
                f = pd.DataFrame({str(k): _floats(v, k, len(idx), len(idx), allow_null=True) for k, v in body["columns"].items()}, index=idx)
                rs = text(body, "recorded_sha256", None, 64)
                if rs is None or len(rs) != 64:
                    raise ApiError("recorded_sha256 must be a 64-character hash")
                res = it.dataset_mutation(f, rs)
                del fr
        except (ValueError, TypeError, KeyError) as error:
            if isinstance(error, ApiError):
                raise
            raise ApiError(str(error)) from None
        return _env("datacontracts_integrity", res, ["passed=false means a defect of this kind was found; passed=true certifies only the scope stated."])
