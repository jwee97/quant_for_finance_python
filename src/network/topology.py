"""Graph topology stability analysis (MASTER_SPEC 7: graph topology stability analysis).

A network signal is only as good as the network is persistent: if edges flip from window to window, a neighbour-implied residual is mostly noise. This module measures:

* edge persistence: the fraction of the graph dates on which each edge is present, and the mean run length of presence;
* Jaccard similarity of consecutive (and lag-``k``) edge sets, ``|E1 & E2| / |E1 | E2|``, against the value expected for two INDEPENDENT random graphs of the same density, ``~ d / (2 - d)``
  (so a Jaccard of 0.3 means 'persistent' only when the density is far below that);
* spectral stability: the normalised-Laplacian eigenvalue distance and the overlap ``||V1'V2||_F^2 / k`` of the ``k`` leading adjacency eigenvectors of consecutive graphs (1 = same subspace);
* bootstrap edge stability: the selection frequency of each edge over moving-block bootstrap resamples of ONE window (sampling stability of the construction, not stability over time);
* a simple break flag: consecutive-Jaccard drops more than ``z`` robust standard deviations below the median.

All of these describe the network, they do not say the network is informative.
"""

from __future__ import annotations
from src.utils.numeric import checked_counts

import numpy as np
import pandas as pd

from .graphs import GraphError, GraphSeries


def _upper(e: np.ndarray) -> np.ndarray:
    return e[np.triu_indices(len(e), 1)]


def jaccard(e1: np.ndarray, e2: np.ndarray) -> float:
    """Jaccard similarity of two boolean adjacency matrices (undirected, upper triangle); NaN when both are empty."""
    a, b = _upper(np.asarray(e1, bool)), _upper(np.asarray(e2, bool))
    union = int((a | b).sum())
    return float((a & b).sum() / union) if union else float("nan")


def expected_jaccard_random(density: float) -> float:
    """Expected Jaccard of two independent random edge sets with the same edge probability ``d``: ``d^2 / (2d - d^2) = d / (2 - d)``."""
    d = float(density)
    return d / (2.0 - d) if d > 0 else float("nan")


def jaccard_series(series: GraphSeries, lag: int = 1) -> pd.Series:
    if lag < 1 or len(series.graphs) <= lag:
        raise GraphError("lag >= 1 and more graphs than the lag")
    v = [jaccard(series.graphs[i].edges, series.graphs[i + lag].edges) for i in range(len(series.graphs) - lag)]
    return pd.Series(v, index=series.dates[lag:], name=f"jaccard_lag{lag}")


def edge_persistence(series: GraphSeries) -> dict:
    E = series.edge_stack()
    freq = E.mean(axis=0)
    n = E.shape[1]
    runs = np.zeros((n, n))
    counts = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            s = E[:, i, j].astype(int)
            if s.sum() == 0:
                continue
            starts = int(((np.diff(np.r_[0, s]) == 1)).sum())
            runs[i, j] = runs[j, i] = s.sum() / starts
            counts[i, j] = counts[j, i] = starts
    ever = np.triu(freq > 0, 1)
    return {"frequency": freq, "mean_run_length": runs, "n_episodes": counts, "n_edges_ever": int(ever.sum()),
            "n_edges_always": int(np.triu(freq == 1.0, 1).sum()), "share_edges_in_over_half": float((np.triu(freq > 0.5, 1).sum()) / max(int(ever.sum()), 1)),
            "mean_density": float(np.mean([g.density for g in series.graphs]))}


def _normalised_laplacian_eigs(W: np.ndarray) -> np.ndarray:
    d = W.sum(axis=1)
    inv = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
    L = np.eye(len(W)) - inv[:, None] * W * inv[None, :]
    return np.linalg.eigvalsh((L + L.T) / 2.0)


def spectral_stability(series: GraphSeries, k: int = 3) -> pd.DataFrame:
    """For each pair of consecutive graphs: Euclidean distance between the sorted normalised-Laplacian spectra, and the overlap of the ``k`` leading adjacency eigenvectors."""
    rows = []
    for i in range(len(series.graphs) - 1):
        a, b = series.graphs[i].weights, series.graphs[i + 1].weights
        va, Va = np.linalg.eigh((a + a.T) / 2.0)
        vb, Vb = np.linalg.eigh((b + b.T) / 2.0)
        kk = min(k, len(a))
        overlap = float(np.linalg.norm(Va[:, -kk:].T @ Vb[:, -kk:]) ** 2 / kk)
        rows.append({"date": series.dates[i + 1], "laplacian_spectrum_distance": float(np.linalg.norm(_normalised_laplacian_eigs(a) - _normalised_laplacian_eigs(b))),
                     "leading_subspace_overlap": overlap, "spectral_radius": float(vb[-1])})
    return pd.DataFrame(rows).set_index("date")


@checked_counts(positive=('block',), whole=('block',))
def moving_block_bootstrap(a: np.ndarray, block: int, rng: np.random.Generator) -> np.ndarray:
    n = len(a)
    block = max(1, min(int(block), n))
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, nb)
    return np.concatenate([a[s:s + block] for s in starts])[:n]


@checked_counts(non_negative=('n_boot',), whole=('n_boot',))
def bootstrap_edge_stability(x, builder, names=None, n_boot: int = 50, block: int = 10, seed: int = 0) -> dict:
    """Selection frequency of each edge over ``n_boot`` moving-block bootstrap resamples of the window ``x`` (rows = dates). ``builder(array, names) -> Graph``. Resamples the builder refuses are counted."""
    a = np.asarray(x, float)
    names = list(names) if names is not None else [f"X{i}" for i in range(a.shape[1])]
    rng = np.random.default_rng(seed)
    base = builder(a, names)
    count = np.zeros_like(base.edges, float)
    ok = failed = 0
    for _ in range(int(n_boot)):
        try:
            g = builder(moving_block_bootstrap(a, block, rng), names)
        except GraphError:
            failed += 1
            continue
        count += g.edges
        ok += 1
    if ok == 0:
        raise GraphError("every bootstrap resample failed")
    freq = count / ok
    iu = np.triu_indices(len(names), 1)
    f = freq[iu]
    in_base = base.edges[iu]
    return {"frequency": freq, "base_edges": base.edges, "n_boot_used": ok, "n_boot_failed": failed,
            "mean_frequency_of_base_edges": float(f[in_base].mean()) if in_base.any() else float("nan"),
            "share_base_edges_above_0.8": float((f[in_base] >= 0.8).mean()) if in_base.any() else float("nan"),
            "n_edges_ever_selected": int((f > 0).sum()), "n_edges_stable_0.8": int((f >= 0.8).sum())}


BREAK_SCALE_FLOOR = 0.05                  # the robust sd of the consecutive Jaccards is never taken below this (a documented epsilon): with a perfectly stable network it is exactly 0 and the rule would be off


@checked_counts(non_negative=('break_lag',), whole=('break_lag',))
def topology_report(series: GraphSeries, spectral_k: int = 3, break_z: float = 3.0, break_lag: int = 1, break_scale_floor: float = BREAK_SCALE_FLOOR) -> dict:
    """Stability report of a graph series.

    Break flag: the Jaccard similarity between graph ``t`` and graph ``t - break_lag`` (default 1: consecutive graphs) is flagged when it is below ``median - break_z * max(robust_sd, break_scale_floor)``, with the
    robust sd ``1.4826 * MAD``. The floor (0.05) fixes the case of a perfectly stable network, where the robust sd is exactly 0: the earlier rule was then switched off and a complete change of network
    was never flagged. On overlapping-window graphs consecutive graphs share most of their rows, so a change shows as a slide, not a jump, and the flag has low power; ``break_lag`` of about ``window / step``
    compares graphs that share no rows. The date is that of the later graph. Power and false-flag rates on ESTIMATED graphs are measured by ``scripts/measure_network_diagnostics.py`` and quoted in
    the documentation: the flag is a screening heuristic, not a test."""
    if len(series.graphs) < 3:
        raise GraphError("at least three graphs are needed")
    j1 = jaccard_series(series, 1)
    dens = pd.Series([g.density for g in series.graphs], index=series.dates, name="density")
    null = pd.Series([expected_jaccard_random(0.5 * (dens.iloc[i] + dens.iloc[i + 1])) for i in range(len(dens) - 1)], index=j1.index, name="random_graph_jaccard")
    spec = spectral_stability(series, spectral_k)
    lag = int(break_lag)
    if lag < 1 or lag > len(series.graphs) - 2:
        raise GraphError("break_lag must be between 1 and the number of graphs minus 2")
    jl = (j1 if lag == 1 else jaccard_series(series, lag)).dropna()
    med = float(jl.median()) if len(jl) else float("nan")
    mad = float((jl - med).abs().median() * 1.4826) if len(jl) else 0.0
    threshold = med - break_z * max(mad, break_scale_floor)
    breaks = jl[jl < threshold]
    pers = edge_persistence(series)
    return {"dates": series.dates, "density": dens, "jaccard_lag1": j1, "jaccard_random_expectation": null, "mean_jaccard": float(j1.mean()), "mean_random_jaccard": float(null.mean()),
            "jaccard_excess_over_random": float((j1 - null).mean()), "spectral": spec, "persistence": {k: v for k, v in pers.items() if np.isscalar(v)}, "edge_frequency": pers["frequency"],
            "break_dates": [str(d.date()) for d in breaks.index], "break_lag": lag, "break_threshold": threshold,
            "break_rule": f"Jaccard between graphs {lag} step(s) apart below median - {break_z:g} x max(robust sd, {break_scale_floor:g})"}
