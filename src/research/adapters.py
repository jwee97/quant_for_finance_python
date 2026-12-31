"""Adapters from the platform's real objects to the research contracts (``research.contracts``) with the integrity checks that decide whether a contract may be built (MASTER_SPEC S5.2).

The contracts are views, not stores: each adapter takes an object the platform already produces (an ML ``Dataset``, a point-in-time fundamentals/macro frame, a prediction panel or signal series, a
portfolio-engine ``Solution``, an ``ExecutionResult``, an experiment ``report``) and returns validated, immutable contract objects. Every adapter enforces point-in-time itself: it uses only rows with
``date <= as_of`` (or ``available_at <= as_of``), so a snapshot hash is bit-identical however the future is rewritten (tested by mutating everything after ``as_of``).

``dataset_contracts`` is the one that needs care. A dataset's labels look forward (``label_available_at`` = the close of the label's end day) so a snapshot as of ``t`` keeps a label only if it was already
available at ``t``; features and prices are cut at ``t``; the hash covers exactly that. The feature set's ``known_at`` is the last date <= ``t`` each feature has a value. ``leakage_checked`` is set True only
when the caller's ``builder`` passes the truncation-invariance check (the features at ``t`` do not change when the data after ``t`` is removed: ``integrity.truncation_invariance``), never by assertion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..ml.provenance import digest, frame_hash
from ..utils.timeparse import as_timestamp, time_index
from . import contracts as C


class AdapterError(ValueError):
    """An object that cannot honestly be expressed as the requested contract."""


def _ts(x, name="as_of") -> pd.Timestamp:
    return C.ts(x, name)


def _time_column(col: pd.Series, name: str) -> pd.Series:
    """A time column as datetimes. A NUMERIC column is refused (``pd.to_datetime`` would read 20200131 as nanoseconds since 1970, a silent look-ahead hole); strings, datetimes and Timestamps are read normally."""
    if pd.api.types.is_datetime64_any_dtype(col):
        return col
    return pd.Series(time_index(col, f"column {name!r}", AdapterError), index=col.index)       # numbers and 'now'-like words are refused


# ------------------------------------------------------------------------------------------------------------------------------ ML dataset -> snapshot + feature set
def dataset_contracts(ds, as_of=None, leakage_checked: bool = False, source: str = "platform") -> tuple[C.DataSnapshot, C.FeatureSet]:
    """``(DataSnapshot, FeatureSet)`` for an ``ml.datasets.Dataset`` as known at ``as_of`` (default: its last date). Nothing after ``as_of`` enters the hash; labels not yet available at ``as_of`` are excluded."""
    dates = ds.dates
    if len(dates) == 0:
        raise AdapterError("the dataset has no dates")
    a = _ts(as_of if as_of is not None else dates[-1])
    if a < dates[0]:
        raise AdapterError(f"as_of {a.date()} is before the dataset's first date {dates[0].date()}")
    last = dates[dates <= a][-1]
    lvl = ds.X.index.get_level_values(0)
    X, prices, rets = ds.X[lvl <= last], ds.prices.loc[:last], ds.returns.loc[:last]
    li = ds.label_intervals()
    avail = li["label_available_at"]
    ok_dates = li.index[(avail.notna()) & (avail <= last)]
    Y = ds.Y[ds.Y.index.get_level_values(0).isin(ok_dates)]
    parts = {"X": frame_hash(X), "Y": frame_hash(Y), "prices": frame_hash(prices), "returns": frame_hash(rets)}
    policies = {"lag": int(ds.lag), "horizon": int(ds.horizon), "target": ds.target, "label_convention": (ds.meta or {}).get("label_convention"), "assets": list(ds.assets), "features": list(ds.features)}
    h = digest({"parts": {k: v["sha256"] for k, v in parts.items()}, "policies": policies, "as_of": str(last)}, 64)
    miss = float(X.isna().to_numpy().mean()) if len(X) else float("nan")
    prov = C.Provenance(source=source, dataset_key=str((ds.meta or {}).get("dataset_key") or ds.name), content_hash=h, observed_through=last, available_through=last,
                        lineage=tuple(f"{k}:{v['sha256'][:16]}" for k, v in parts.items()), label=ds.name)
    snap = C.DataSnapshot(snapshot_id=f"{ds.name}@{last.date()}", as_of=a, universe=tuple(ds.assets), fields=tuple(ds.features), provenance=prov,
                          quality={"missing_share": miss, "n_rows": int(len(X)), "n_labels_available": int(len(Y)), "labels_excluded_as_not_yet_available": int(len(ds.Y[ds.Y.index.get_level_values(0) <= last]) - len(Y[Y.index.get_level_values(0) <= last]))},
                          assumptions=("features at a date use data up to that date's close", f"label = close(t+{ds.lag}) to close(t+{ds.lag}+{ds.horizon}); a label is kept only once its end day has closed"))
    known = {}
    for f in ds.features:
        col = X[f].dropna()
        known[f] = col.index.get_level_values(0).max() if len(col) else last
    fs = C.FeatureSet(feature_set_id=f"{ds.name}:features@{last.date()}", snapshot_id=snap.snapshot_id, as_of=a, known_at=known, feature_hash=parts["X"]["sha256"], leakage_checked=bool(leakage_checked),
                      assumptions=("a feature's known_at is the last date on or before as_of with a value",))
    return snap, fs


# ------------------------------------------------------------------------------------------------------------------------------ point-in-time frames (fundamentals PitStore.as_of, macro vintages)
def pit_frame_snapshot(frame: pd.DataFrame, as_of, name: str, available_col: str = "available_at", observed_col: str | None = None, entity_col: str | None = None,
                       value_cols: tuple | None = None, source: str = "platform") -> tuple[C.DataSnapshot, dict]:
    """A ``DataSnapshot`` of the rows of ``frame`` public by ``as_of`` (``available_at <= as_of``): the output of ``fundamentals.pitstore.PitStore.as_of`` or any frame with an availability column. Rows that
    become public later are DROPPED from the snapshot and counted in the returned report (``dropped_future_rows``); they never enter the hash."""
    a = _ts(as_of)
    if available_col not in frame.columns:
        raise AdapterError(f"the frame has no {available_col!r} column: without when each row became public it cannot be a point-in-time snapshot")
    av = _time_column(frame[available_col], available_col)
    if getattr(av.dt, "tz", None) is not None:
        av = av.dt.tz_convert(None)
    if av.isna().any():
        raise AdapterError("every row needs an availability time; a row with none is refused (it would be used as if it were known from the start)")
    keep = frame[av <= a].copy()
    if keep.empty:
        raise AdapterError(f"no row of {name!r} was public by {a}")
    keep = keep.assign(**{available_col: av[av <= a]})
    lead = [c for c in ([entity_col] if entity_col else []) + [available_col]]
    keep = keep.sort_values(lead + [c for c in keep.columns if c not in lead], kind="stable", na_position="last").reset_index(drop=True)      # a total order over every column: rows tied on entity and time hash the same in any input order
    obs = _time_column(keep[observed_col], observed_col).max() if observed_col and observed_col in keep.columns else keep[available_col].max()
    fields = tuple(value_cols) if value_cols else tuple(c for c in keep.columns if c not in (available_col, entity_col))
    ents = tuple(sorted(set(keep[entity_col].astype(str)))) if entity_col else (name,)
    h = frame_hash(keep)
    avail_through = keep[available_col].max()
    prov = C.Provenance(source=source, dataset_key=name, content_hash=h["sha256"], observed_through=min(obs, avail_through), available_through=avail_through, lineage=(f"rows:{h['rows']}",), label=name)
    snap = C.DataSnapshot(snapshot_id=f"{name}@{a.date()}", as_of=a, universe=ents, fields=fields, provenance=prov, quality={"n_rows": int(len(keep)), "dropped_future_rows": int((av > a).sum())},
                          assumptions=("only rows with available_at <= as_of are included; later restatements are not visible",))
    return snap, {"dropped_future_rows": int((av > a).sum()), "rows": int(len(keep)), "sha256": h["sha256"]}


def vintage_snapshot(records: pd.DataFrame, as_of, name: str, source: str = "platform") -> tuple[C.DataSnapshot, pd.DataFrame]:
    """A snapshot of a macro series with revisions as known at ``as_of``: for each ``reference_date`` the latest ``vintage`` public by ``as_of`` (``records`` has ``reference_date, value, available_at`` and
    optionally ``vintage``). Returns the snapshot and the frame it hashes; a later revision of an old value is invisible."""
    need = {"reference_date", "value", "available_at"} - set(records.columns)
    if need:
        raise AdapterError(f"the records lack {sorted(need)}")
    a = _ts(as_of)
    r = records.copy()
    r["available_at"] = _time_column(r["available_at"], "available_at")
    r = r[r["available_at"] <= a]
    if r.empty:
        raise AdapterError(f"no value of {name!r} was public by {a}")
    if "vintage" not in r.columns:
        r["vintage"] = 0
    r = r.sort_values(["reference_date", "vintage", "available_at"]).groupby("reference_date", as_index=False).tail(1).reset_index(drop=True)
    snap, _ = pit_frame_snapshot(r, a, name, observed_col="reference_date", entity_col=None, value_cols=("value",), source=source)
    return snap, r


# ------------------------------------------------------------------------------------------------------------------------------ signals and forecasts
def forecasts_from_panel(panel: pd.DataFrame, as_of, horizon_days: float, model_version: str, provenance: C.Provenance, unit: str = "rank_score", scale: str = "decimal",
                         std: pd.DataFrame | None = None, assumptions: tuple = ()) -> list[C.AlphaForecast]:
    """:class:`AlphaForecast` objects from a date x asset prediction/signal panel (an ML experiment's predictions, an Alpha Lab signal): the row at the last date ``<= as_of``. A panel with no row by
    ``as_of`` is refused; a row older than the horizon is flagged in the assumptions (stale signal). ``assumptions`` is REQUIRED (MASTER_SPEC 5.2: every forecast carries them): the caller says what the score assumes."""
    a = _ts(as_of)
    a_out = a.tz_localize("UTC") if getattr(as_timestamp(as_of), "tzinfo", None) is not None and a != a.normalize() else a          # an AWARE clock time stays an instant (UTC); the naive-UTC form used for the comparisons below is not a valid contract time
    if isinstance(assumptions, str) or not len(tuple(assumptions)) or not all(isinstance(x, str) and x.strip() for x in assumptions):
        raise AdapterError("state the forecast's assumptions: a non-empty list of non-blank strings (model class, what the score means, data treatment); the adapter does not invent them")
    idx = time_index(panel.index, "panel index", AdapterError)               # a number is refused; date strings are read as dates
    panel = panel.set_axis(idx) if not isinstance(panel.index, pd.DatetimeIndex) else panel
    if std is not None and not isinstance(std.index, pd.DatetimeIndex):
        std = std.set_axis(time_index(std.index, "std index", AdapterError))
    ok = idx[idx <= a]
    if len(ok) == 0:
        raise AdapterError("the panel has no row on or before as_of")
    d = ok[-1]
    if not idx.is_unique:
        raise AdapterError(f"the panel index has duplicated dates (for example {idx[idx.duplicated()][0].date()}): which row is the signal is ambiguous")
    row = panel.loc[d]
    srow = None if std is None else std.loc[:d].iloc[-1]
    notes = tuple(assumptions) + (f"signal date {d.date()}",)
    if (a - d) > pd.Timedelta(days=float(horizon_days)):
        notes += (f"STALE: the signal is {(a - d).days} days older than as_of, longer than its horizon",)
    out = []
    for asset, v in row.items():
        if v is None or not np.isfinite(float(v)):
            continue                                                                       # no forecast for an asset with no score: absent, not zero
        kw = dict(asset=str(asset), as_of=a_out, horizon_days=float(horizon_days), value=float(v), unit=unit, model_version=model_version, provenance=provenance, assumptions=notes, scale=scale)
        if srow is not None and np.isfinite(float(srow.get(asset, np.nan))):
            kw.update(uncertainty_status="estimated", uncertainty_sd=float(srow[asset]))
        else:
            kw.update(uncertainty_status="not_estimated")
        out.append(C.AlphaForecast(**kw))
    if not out:
        raise AdapterError("the signal row has no finite value")
    return out


# ------------------------------------------------------------------------------------------------------------------------------ portfolio and execution
def decision_from_solution(solution, as_of, objective: str, constraints: dict | None = None, forecast_ids=(), assumed_cost_bps: float | None = None, currency: str = "", notional: float | None = None,
                           decision_id: str | None = None) -> C.PortfolioDecision:
    """A ``portfolio.engine.core.Solution`` as a :class:`PortfolioDecision`. An infeasible or failed solve has no weights and is refused (an empty decision would read as 'hold cash')."""
    if solution.weights is None or solution.status not in ("optimal", "feasible"):
        raise AdapterError(f"the solver ended with status {solution.status!r}: there is no decision to record ({solution.reason})")
    w = {str(k): float(v) for k, v in solution.weights.items()}
    did = decision_id or "dec-" + digest({"w": w, "as_of": str(_ts(as_of)), "o": objective}, 16)
    return C.PortfolioDecision(decision_id=did, as_of=as_of, weights=w, objective=objective, solver_status=solution.status, constraints=constraints or {}, forecast_ids=tuple(forecast_ids),
                               assumed_cost_bps=assumed_cost_bps, assumptions=(f"solver: {solution.solver.get('name', 'engine')}; KKT recorded by the engine",), currency=currency, notional=notional)


def plan_from_execution(result, decision_id: str, decision_time, currency: str = "", plan_id: str | None = None) -> C.ExecutionPlan:
    """An ``ml.execution.ExecutionResult`` as an :class:`ExecutionPlan`. The fill convention comes from the run's own spec; the first fill time is the first actual fill (a run with no fills is refused: there is
    no execution evidence). A same-close convention is listed as the optimistic assumption it is."""
    spec = result.spec or {}
    conv = str(spec.get("convention") or "next_close")
    if conv not in C.FILL_CONVENTIONS:
        raise AdapterError(f"the run's convention {conv!r} is not one of {C.FILL_CONVENTIONS}")
    if result.fills is None or not len(result.fills):
        raise AdapterError("the execution result has no fills: there is nothing to record as a plan's execution")
    first = time_index(result.fills["ts"], "fills ts", AdapterError).min()
    o = result.orders
    acol = "security_id" if "security_id" in o.columns else ("asset" if "asset" in o.columns else None)
    orders = tuple({"asset": str(r[acol]), "quantity": float(r["quantity"]), "filled": float(r.get("filled", float("nan"))) if r.get("filled") == r.get("filled") else None, "state": str(r["state"])}
                   for r in o.to_dict("records")) if len(o) and acol else ()
    costs = {k: float(spec[k]) for k in ("commission_bps", "half_spread_bps", "slippage_bps") if k in spec}
    sim = ("same close: the fill is assumed at the close that generated the signal",) if conv == "same_close_assumed" else ("simulated fills: participation limits, impact and costs are model assumptions",)
    return C.ExecutionPlan(plan_id=plan_id or f"plan-{decision_id}", decision_id=decision_id, decision_time=decision_time, first_fill_time=first, fill_convention=conv, orders=orders, assumed_costs=costs,
                           simulated_assumptions=sim, currency=currency)


# ------------------------------------------------------------------------------------------------------------------------------ model identity and experiment
def artifact_from_report(report: dict) -> C.ModelArtifact:
    """A :class:`ModelArtifact` from an experiment ``report``: kind and version from the configuration hash, ``fit_cutoff`` from the LAST fold's recorded fitting day (a report without fold lineage is refused:
    a model with no known information cutoff cannot be checked against a forecast date)."""
    last = (report.get("folds") or {}).get("last") or {}
    if not last.get("fit_cutoff"):
        raise AdapterError("the report records no fit_cutoff for the last fold: the information cutoff of the model is unknown")
    cfg = report.get("config") or {}
    kind = str((cfg.get("model") or {}).get("kind") or "unknown")
    h = str(report["config_hash"])
    return C.ModelArtifact(artifact_id=str(report["id"]), kind=kind, version=f"{kind}-{h[:12]}", fit_cutoff=last["fit_cutoff"], config_hash=h, artifact_hash=str(last.get("train_rows_hash") or ""),
                           metrics={k: float(v) for k, v in ((report.get("metrics") or {}).get("oos") or {}).items() if isinstance(v, (int, float)) and np.isfinite(v)})


def manifest_from_experiment(report: dict) -> C.ExperimentManifest:
    return C.manifest_from_report(report)
