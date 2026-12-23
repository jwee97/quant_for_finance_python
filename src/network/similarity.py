"""Sector / industry, fundamental-similarity and supply-chain networks (MASTER_SPEC 7: supply-chain networks, fundamental similarity networks, sector and industry networks).

What the platform actually holds (checked in this work): the ETF universe in ``config/universe.yaml`` carries an ``asset_class`` and a ``group`` per asset; the point-in-time fundamentals store
(``fundamentals.pitstore``) carries a ``sector`` per security and, when a user has imported statements, figures with an ``available_at`` date; NO customer-supplier relationship data of any kind.

* ``label_graph``: an edge between assets that share a label at any level of a hierarchy (e.g. industry, sector, asset class); the weight is the weighted share of levels shared. Classifications are the CURRENT
  ones unless the caller supplies dated labels: a label is not point in time by itself (a company changes industry); ``labels_as_of`` filters dated labels by their effective date.
* ``fundamental_similarity_graph``: cross-sectionally standardised (winsorised) fundamental metrics of one date; pairwise cosine similarity over the metrics both assets have (or a Gaussian kernel on
  the Euclidean distance over common metrics); symmetric k-nearest-neighbour edges, weight ``max(similarity, 0)``. ``snapshot_from_long`` builds the metrics table as of a day from the long
  point-in-time table of ``fundamentals.pitstore`` (``available_at <= day``, latest period per metric): the figure known on that day, never a later restatement. No fundamentals are bundled with the
  platform: this runs on a table you supply, on the PIT store you have built, or on simulated data.
* ``supply_chain_series``: relations (``source``, ``target``, optional ``weight``, ``disclosed_at``, optional ``ended_at``) turned into a graph per date using only relations disclosed on or before the date. It
  needs RELATIONSHIP DATA THE PLATFORM DOES NOT HAVE (customer-supplier links with the date each became public, ideally with a revenue share, e.g. from filings' customer-concentration disclosures or a
  commercial supply-chain dataset); it raises ``DataRequired`` saying exactly that when none is supplied. Nothing is inferred or fabricated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .graphs import Graph, GraphError, GraphSeries
from src.utils.timeparse import as_datetime, as_datetime_index, as_timestamp


class DataRequired(GraphError):
    """The data this network needs is not held by the platform."""


SUPPLY_CHAIN_REQUIREMENT = ("Supply-chain networks need customer-supplier relationship data that this platform does not hold: for each relation the supplier, the customer, the date the relation became PUBLIC "
                            "(a filing or announcement date, not the date it started), optionally its end date and its size (share of the supplier's revenue or the customer's cost of goods). "
                            "Sources would be customer-concentration disclosures in annual filings, or a commercial supply-chain dataset. Supply a table with columns source, target, disclosed_at "
                            "(and optionally weight, ended_at) to use this module.")


def _graph(W: np.ndarray, S: np.ndarray, names: list, method: str, info: dict | None = None) -> Graph:
    W = np.maximum(W, W.T)
    np.fill_diagonal(W, 0.0)
    E = W > 0
    return Graph(E, W, np.where(E, np.maximum(S, S.T) if S is not None else W, 0.0), list(names), method, float("nan"), None, None, info or {})


# ------------------------------------------------------------------------------------------------------------------------------------ sector / industry
def labels_as_of(dated: pd.DataFrame, day, name: str = "label") -> pd.Series:
    """The label in force on ``day`` from rows ``(asset, effective_from, <name>)``: the latest ``effective_from <= day`` per asset (assets with none are absent)."""
    d = dated[dated["effective_from"] <= as_timestamp(day, name="day", naive=True, required=True)].sort_values("effective_from")
    return d.groupby("asset")[name].last()


def label_graph(levels: dict, names: list | None = None, level_weights: list | None = None) -> Graph:
    """``levels``: ``{level_name: {asset: label}}`` from the finest level to the coarsest (e.g. industry, sector, asset class). Missing labels never match."""
    if not levels:
        raise GraphError("at least one level of labels is needed")
    frames = {k: pd.Series(v, dtype=object) for k, v in levels.items()}
    names = list(names) if names is not None else sorted(set().union(*[set(s.index) for s in frames.values()]))
    n = len(names)
    lw = np.asarray(level_weights, float) if level_weights is not None else np.ones(len(frames))
    if len(lw) != len(frames) or np.any(lw < 0) or lw.sum() <= 0:
        raise GraphError("one non-negative weight per level, not all zero")
    W = np.zeros((n, n))
    for w, (k, s) in zip(lw, frames.items()):
        lab = s.reindex(names).to_numpy(dtype=object)
        ok = np.array([x is not None and not (isinstance(x, float) and np.isnan(x)) for x in lab])
        same = (lab[:, None] == lab[None, :]) & ok[:, None] & ok[None, :]
        W += w * same
    W /= lw.sum()
    np.fill_diagonal(W, 0.0)
    return _graph(W, W, names, "label_hierarchy", {"levels": list(frames), "level_weights": lw.tolist(), "point_in_time": "only if the labels you pass are the ones in force at the date; static classifications are not"})


def etf_group_levels(config=None) -> dict:
    """The asset-class and group labels of the ETF universe in ``config/universe.yaml`` (finest level first: ``group`` then ``asset_class``). CURRENT classification, fixed by the platform's configuration."""
    from ..utils.config import load_config

    cfg = config or load_config()
    assets = cfg.universe.get("assets", [])
    if not assets:
        raise GraphError("the configuration has no assets")
    return {"group": {a["ticker"]: a.get("group") for a in assets}, "asset_class": {a["ticker"]: a.get("asset_class") for a in assets}}


# ------------------------------------------------------------------------------------------------------------------------------------ fundamentals
def snapshot_from_long(long: pd.DataFrame, day, metrics: list | None = None, id_col: str = "security_id", min_available: int = 0) -> pd.DataFrame:
    """Assets x metrics as known on ``day`` from a long table with columns ``security_id, metric_code, value, period_end, available_at`` (``fundamentals.pitstore.frame`` / ``PitStore.as_of`` output): only rows
    with ``available_at <= day``; per asset and metric the row of the latest ``period_end`` (ties: the latest ``available_at``) **including a missing value**: if the newest figure is missing the cell is NaN,
    never the older period's figure presented as current. ``min_available`` drops assets with fewer observed metrics (default 0: keep every asset that has any row)."""
    need = {id_col, "metric_code", "value", "period_end", "available_at"}
    if not need <= set(long.columns):
        raise GraphError(f"the long table needs the columns {sorted(need)}")
    d = long[long["available_at"] <= as_timestamp(day)]
    if metrics:
        d = d[d["metric_code"].isin(metrics)]
    d = d.sort_values(["period_end", "available_at"]).groupby([id_col, "metric_code"], as_index=False).tail(1)            # the newest ROW, whatever its value
    wide = d.pivot(index=id_col, columns="metric_code", values="value")
    return wide[wide.notna().sum(axis=1) >= min_available] if min_available > 0 else wide


def standardise_snapshot(snapshot: pd.DataFrame, winsor: float = 3.0, min_metrics: int = 3) -> pd.DataFrame:
    """Cross-sectional z-scores (mean / sd of the date's own cross-section), clipped at ``winsor``; assets with fewer than ``min_metrics`` observed metrics are dropped; metrics with no dispersion are dropped."""
    s = snapshot.astype(float)
    sd = s.std(axis=0, ddof=1)
    s = s.loc[:, sd > 0]
    z = ((s - s.mean(axis=0)) / s.std(axis=0, ddof=1)).clip(-winsor, winsor)
    return z[z.notna().sum(axis=1) >= min_metrics]


def pairwise_similarity(z: pd.DataFrame, kernel: str = "cosine", bandwidth: float | None = None) -> np.ndarray:
    """Similarity over the metrics BOTH assets have. ``cosine``: ``sum z_i z_j / sqrt(sum z_i^2 sum z_j^2)`` over common metrics; ``gaussian``: ``exp(-mean sq. diff / (2 h^2))`` (``h`` default 1)."""
    if kernel not in ("cosine", "gaussian"):
        raise GraphError("kernel must be cosine or gaussian")
    v = z.to_numpy(float)
    M = np.isfinite(v).astype(float)
    Z = np.where(np.isfinite(v), v, 0.0)
    common = M @ M.T
    if kernel == "cosine":
        dot = Z @ Z.T
        n2 = (Z ** 2) @ M.T                                                      # n2[i, j] = sum over common metrics of z_i^2
        den = np.sqrt(n2 * n2.T)
        S = np.where((common > 0) & (den > 0), dot / np.where(den > 0, den, 1.0), 0.0)
    else:
        h = 1.0 if bandwidth is None else float(bandwidth)
        sq = (Z ** 2) @ M.T + M @ (Z ** 2).T - 2 * Z @ Z.T
        S = np.where(common > 0, np.exp(-(sq / np.where(common > 0, common, 1.0)) / (2 * h * h)), 0.0)
    np.fill_diagonal(S, 1.0)
    return S


def fundamental_similarity_graph(snapshot: pd.DataFrame, k: int = 5, kernel: str = "cosine", winsor: float = 3.0, min_metrics: int = 3, names: list | None = None) -> Graph:
    z = standardise_snapshot(snapshot, winsor, min_metrics)
    if len(z) < 3:
        raise GraphError("fewer than three assets have enough fundamental metrics on this date")
    S = pairwise_similarity(z, kernel)
    n = len(z)
    k = int(max(1, min(k, n - 1)))
    A = np.zeros((n, n))
    off = S.copy()
    np.fill_diagonal(off, -np.inf)
    for i in range(n):
        for j in np.argsort(off[i])[::-1][:k]:
            if off[i, j] > 0:
                A[i, j] = off[i, j]
    ids = list(z.index)
    full = list(names) if names is not None else ids
    where = {name: i for i, name in enumerate(full)}
    sel = [(a, where[i]) for a, i in enumerate(ids) if i in where]
    W = np.zeros((len(full), len(full)))
    SS = np.zeros_like(W)
    for a, ia in sel:
        for b, ib in sel:
            W[ia, ib], SS[ia, ib] = A[a, b], S[a, b]
    return _graph(W, SS, full, f"fundamental_{kernel}_knn{k}", {"n_assets_used": n, "metrics": list(z.columns), "k": k, "kernel": kernel})


def fundamental_similarity_series(snapshot_fn, dates, names: list, **kw) -> GraphSeries:
    """One graph per date from ``snapshot_fn(date) -> assets x metrics`` (it MUST return what was public on that date, e.g. ``lambda d: snapshot_from_long(long, d)``)."""
    graphs, pos = [], []
    for i, d in enumerate(as_datetime_index(dates)):
        try:
            graphs.append(fundamental_similarity_graph(snapshot_fn(d), names=names, **kw))
            pos.append(i)
        except GraphError:
            continue
    if not graphs:
        raise GraphError("no date produced a similarity graph")
    return GraphSeries(as_datetime_index(dates)[pos], pos, graphs, list(names), graphs[0].method, {"convention": "snapshot_fn(date) must return only figures public on that date"})


# ------------------------------------------------------------------------------------------------------------------------------------ supply chain
def supply_chain_series(relations: pd.DataFrame | None, names: list, dates) -> GraphSeries:
    """Graph per date from the relations disclosed by then (see the module docstring); raises ``DataRequired`` when there are none."""
    if relations is None or len(relations) == 0:
        raise DataRequired(SUPPLY_CHAIN_REQUIREMENT)
    need = {"source", "target", "disclosed_at"}
    if not need <= set(relations.columns):
        raise DataRequired(f"the relations table needs the columns {sorted(need)}. " + SUPPLY_CHAIN_REQUIREMENT)
    rel = relations.copy()
    try:
        rel["disclosed_at"] = as_datetime(rel["disclosed_at"])
    except (ValueError, TypeError):
        raise GraphError("disclosed_at must be a date") from None
    try:
        rel["weight"] = rel["weight"].astype(float).fillna(1.0) if "weight" in rel else 1.0               # a relation without a stated size counts 1
    except (TypeError, ValueError):
        raise GraphError("weight must be a number") from None
    if not np.isfinite(rel["weight"]).all() or (rel["weight"] < 0).any():
        raise GraphError("weights must be finite and non-negative")
    if rel["disclosed_at"].isna().any():
        raise GraphError("every relation needs a valid disclosed_at date")
    ended = as_datetime(rel["ended_at"]) if "ended_at" in rel else pd.Series(pd.NaT, index=rel.index)
    pos = {n: i for i, n in enumerate(names)}
    graphs, kept = [], []
    dates = as_datetime_index(dates)
    for i, d in enumerate(dates):
        live = rel[(rel["disclosed_at"] <= d) & (ended.isna() | (ended > d))]
        W = np.zeros((len(names), len(names)))
        for s, t, w in zip(live["source"], live["target"], live["weight"]):
            if s in pos and t in pos and s != t:
                W[pos[s], pos[t]] += w
        graphs.append(_graph(W, W, names, "supply_chain", {"n_relations": int(len(live)), "directed_weights": W.copy()}))
        kept.append(i)
    return GraphSeries(dates, kept, graphs, list(names), "supply_chain", {"convention": "relations disclosed on or before the date"})
