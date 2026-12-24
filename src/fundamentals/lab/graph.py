"""Fundamental knowledge graphs and supplier / customer relationships (S15.2.24, S15.2.25), point in time.

A ``KnowledgeGraph`` holds typed, directed, dated relations between entities (companies, segments, auditors ...): every edge carries ``valid_from`` (when the relation began to hold, e.g. the period end of the
filing that discloses it), ``known_from`` (the day the disclosure was public) and a ``version``; ``as_of(day)`` is the graph a researcher could have built on ``day``: edges known by then, the latest version
of each (so a link revised in a later filing is invisible earlier, and a link that ended is dropped only from the day the ending was disclosed).

Relations: ``supplies_to`` (src supplies dst; ``weight`` = share of the SUPPLIER's revenue sold to dst, the quantity a customer disclosure gives), ``has_segment``, ``subsidiary_of``, ``competes_with``,
``audited_by``. Data are typed or uploaded; the platform holds NO supply-chain data (the S7 supply-chain row is Blocked for the same reason), so every empirical use is on a SIMULATED world.

Measures: customer concentration (HHI over a supplier's disclosed customers), supplier dependency, first-order exposure of a supplier to a customer shock (weight times shock), multi-hop propagation
(``sum_k A^k`` truncated; checked against the matrix power series), and the customer-momentum signal of Cohen and Frazzini (2008, 'Economic Links and Predictable Returns', Journal of Finance: the
supplier's return follows its customers' returns; page and volume were not confirmed in this session): for each date, the link-weighted average of the customers' returns over a look-back, using only the
links known at that date.
"""

from __future__ import annotations

from src.utils.numeric import checked_counts, MAX_COUNT

import math

import networkx as nx
import numpy as np
import pandas as pd

from .book import ts
from src.utils.timeparse import as_datetime, as_datetime64, as_timestamp

RELATIONS = ("supplies_to", "has_segment", "subsidiary_of", "competes_with", "audited_by")


class GraphError(ValueError):
    pass


class KnowledgeGraph:
    def __init__(self):
        self.edges = pd.DataFrame(columns=["src", "dst", "relation", "weight", "valid_from", "valid_to", "known_from", "version", "source"])

    def add(self, records: list[dict]) -> "KnowledgeGraph":
        rows = []
        for k, r in enumerate(records):
            if not isinstance(r, dict) or any(c not in r for c in ("src", "dst", "relation", "known_from")):
                raise GraphError(f"edge {k} needs src, dst, relation and known_from")
            if r["relation"] not in RELATIONS:
                raise GraphError(f"edge {k}: relation must be one of {list(RELATIONS)}")
            if str(r["src"]) == str(r["dst"]):
                raise GraphError(f"edge {k}: a relation of an entity with itself")
            w = r.get("weight", 1.0)
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0:
                raise GraphError(f"edge {k}: weight must be a non-negative number")
            if r["relation"] == "supplies_to" and w > 1:
                raise GraphError(f"edge {k}: a supplier's revenue share cannot exceed 1")
            kf = ts(r["known_from"])
            vf = ts(r.get("valid_from", r["known_from"]))
            if vf > kf:
                raise GraphError(f"edge {k}: valid_from is after known_from (a relation cannot be disclosed before it holds)")
            vt = r.get("valid_to")
            rows.append({"src": str(r["src"]), "dst": str(r["dst"]), "relation": r["relation"], "weight": float(w), "valid_from": vf, "valid_to": None if vt is None else ts(vt), "known_from": kf,
                         "version": int(r.get("version", 0)), "source": str(r.get("source", "user"))})
        self.edges = pd.concat([self.edges, pd.DataFrame(rows)], ignore_index=True) if len(self.edges) else pd.DataFrame(rows)
        return self

    def as_of(self, day) -> nx.MultiDiGraph:
        d = ts(day)
        e = self.edges[self.edges["known_from"] <= d]
        if e.empty:
            return nx.MultiDiGraph()
        e = e.sort_values(["src", "dst", "relation", "version", "known_from"]).drop_duplicates(["src", "dst", "relation"], keep="last")
        g = nx.MultiDiGraph()
        for r in e.itertuples():
            ended = r.valid_to is not None and not pd.isna(r.valid_to) and r.valid_to < d
            if ended:
                continue
            g.add_edge(r.src, r.dst, key=r.relation, relation=r.relation, weight=r.weight, valid_from=r.valid_from, known_from=r.known_from, source=r.source)
        return g

    def customers_of(self, supplier: str, day) -> dict[str, float]:
        g = self.as_of(day)
        return {d: a["weight"] for _, d, k, a in g.out_edges(supplier, keys=True, data=True) if k == "supplies_to"}

    def suppliers_of(self, customer: str, day) -> dict[str, float]:
        g = self.as_of(day)
        return {s: a["weight"] for s, _, k, a in g.in_edges(customer, keys=True, data=True) if k == "supplies_to"}

    def concentration(self, supplier: str, day) -> dict:
        c = self.customers_of(supplier, day)
        if not c:
            raise GraphError(f"no customers of {supplier} are known on that day")
        w = np.array(list(c.values()))
        return {"supplier": supplier, "customers": c, "disclosed_share": float(w.sum()), "hhi_over_disclosed": float(((w / w.sum()) ** 2).sum()), "largest": float(w.max()),
                "undisclosed_share": float(max(0.0, 1.0 - w.sum()))}

    def neighbours(self, entity: str, day, depth: int = 1) -> dict:
        if isinstance(depth, bool) or not isinstance(depth, int) or not 1 <= depth <= 4:
            raise GraphError("depth must be a whole number from 1 to 4")
        g = self.as_of(day)
        if entity not in g:
            return {"entity": entity, "found": False}
        und = g.to_undirected()
        dist = nx.single_source_shortest_path_length(und, entity, cutoff=depth)
        return {"entity": entity, "found": True, "within": {k: v for k, v in dist.items() if k != entity}}

    def adjacency(self, day, relation: str = "supplies_to") -> pd.DataFrame:
        """Matrix ``A[i, j]``: the share of supplier i's revenue sold to j, as known on ``day``."""
        g = self.as_of(day)
        nodes = sorted(g.nodes)
        A = pd.DataFrame(0.0, index=nodes, columns=nodes)
        for s, d, k, a in g.edges(keys=True, data=True):
            if k == relation:
                A.loc[s, d] = a["weight"]
        return A


def propagate(A: pd.DataFrame, shock: dict[str, float], hops: int = 3) -> dict:
    """Exposure of each supplier to a revenue shock of its customers: ``x_1 = A s`` (weight times the customer's shock), ``x_k = A x_{k-1}``; the total is the sum over hops. With weights summing to less than
    one per row the series converges; the result reports the spectral radius. Equals the matrix power series (checked in the tests)."""
    if isinstance(hops, bool) or not isinstance(hops, int) or not 1 <= hops <= 10:
        raise GraphError("hops must be a whole number from 1 to 10")
    s = pd.Series(0.0, index=A.index)
    for k, v in shock.items():
        if k not in s.index:
            raise GraphError(f"{k} is not in the graph")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise GraphError("shocks must be finite numbers")
        s[k] = float(v)
    x, total, by_hop = s.copy(), pd.Series(0.0, index=A.index), []
    for _ in range(hops):
        x = A.dot(x)
        by_hop.append(x.copy())
        total = total + x
    rho = float(np.max(np.abs(np.linalg.eigvals(A.to_numpy())))) if len(A) else 0.0
    return {"total": total, "by_hop": by_hop, "spectral_radius": rho, "converges": rho < 1.0}


def customer_momentum(graph: KnowledgeGraph, returns: pd.DataFrame, lookback: int = 1, min_customers: int = 1) -> pd.DataFrame:
    """Dates by suppliers: the link-weighted mean of its customers' returns over the previous ``lookback`` periods (ending at the date), using only the links known at that date. Suppliers with fewer
    than ``min_customers`` customers in the panel are NaN. The weight of a link is the supplier's revenue share (not renormalised to one: only the relative weights matter for a cross-sectional rank)."""
    if isinstance(lookback, bool) or not isinstance(lookback, int) or lookback < 1:
        raise GraphError("lookback must be a positive whole number")
    cum = (1 + returns).rolling(lookback).apply(np.prod, raw=True) - 1 if lookback > 1 else returns
    out = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    last_key, rows, Wm = None, None, None
    cols = list(cum.columns)
    kf = graph.edges["known_from"].to_numpy("datetime64[ns]")
    vt = as_datetime(graph.edges["valid_to"]).to_numpy("datetime64[ns]")
    for pos, d in enumerate(returns.index):
        dn = as_datetime64(d)
        known = kf <= dn
        if not known.any():
            continue
        ended = known & ~np.isnat(vt) & (vt < dn)
        key = (int(known.sum()), int(ended.sum()))                                   # both sets only grow with the date: the pair of counts changes exactly when the as-of graph changes (new disclosures, links that ended)
        if key != last_key:
            A = graph.adjacency(d)
            rows = [s for s in A.index if s in out.columns]
            Wm = A.reindex(index=rows, columns=cols, fill_value=0.0).to_numpy() if rows else None
            last_key = key
        if Wm is None:
            continue
        r = cum.iloc[pos].to_numpy(dtype=float)
        linked = Wm > 0
        bad = (linked & ~np.isfinite(r)[None, :]).any(axis=1)
        num = Wm @ np.nan_to_num(r)
        den = Wm.sum(axis=1)
        ok = (~bad) & (linked.sum(axis=1) >= min_customers) & (den > 0)
        vals = np.where(ok, num / np.where(den > 0, den, 1.0), np.nan)
        out.loc[d, rows] = vals
    return out


@checked_counts(non_negative=('disclose_lag_days',), whole=('disclose_lag_days',))
@checked_counts(positive=('n_periods',), finite=('n_suppliers', 'n_customers', 'disclose_lag_days'), maximum={'n_suppliers': MAX_COUNT, 'n_customers': MAX_COUNT, 'n_periods': MAX_COUNT, 'disclose_lag_days': MAX_COUNT})
def simulate_supply_chain(n_suppliers: int = 40, n_customers: int = 15, n_periods: int = 160, kappa: float = 0.3, sigma: float = 0.05, seed: int = 0, links_per_supplier: int = 2, disclose_lag_days: int = 60) -> dict:
    """SIMULATED weekly returns: customers have iid returns; a supplier's return is ``kappa * (weighted customer return of the previous period) + noise``. Returns the returns panel, the link list (each link is
    disclosed ``disclose_lag_days`` after a start date) and the truth ``kappa``."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2018-01-05", periods=n_periods, freq="W-FRI")
    cust = [f"C{i:02d}" for i in range(n_customers)]
    sup = [f"S{i:02d}" for i in range(n_suppliers)]
    cr = pd.DataFrame(sigma * rng.standard_normal((n_periods, n_customers)), index=dates, columns=cust)
    links, W = [], pd.DataFrame(0.0, index=sup, columns=cust)
    for s in sup:
        chosen = rng.choice(n_customers, size=links_per_supplier, replace=False)
        shares = rng.uniform(0.1, 0.4, links_per_supplier)
        for c, w in zip(chosen, shares):
            W.loc[s, cust[c]] = w
            links.append({"src": s, "dst": cust[c], "relation": "supplies_to", "weight": float(w), "valid_from": str(dates[0].date()), "known_from": str((dates[0] + pd.Timedelta(days=disclose_lag_days)).date())})
    Wn = W.div(W.sum(axis=1), axis=0)
    sr = pd.DataFrame(kappa * (cr.shift(1).dot(Wn.T)) + sigma * rng.standard_normal((n_periods, n_suppliers)), index=dates, columns=sup)
    sr.iloc[0] = sigma * rng.standard_normal(n_suppliers)
    return {"returns": pd.concat([cr, sr], axis=1), "links": links, "truth": {"kappa": kappa}, "suppliers": sup, "customers": cust}
