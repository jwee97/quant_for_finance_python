"""Topological data analysis (MASTER_SPEC 17.5): Vietoris-Rips persistent homology in dimensions 0 and 1 for small point clouds, delay embedding of a series, and surrogate-based significance.

Definitions and assumptions
---------------------------
* The Vietoris-Rips complex at scale e has a simplex for every set of points with all pairwise distances <= e. Persistent homology records when each homology class is born and dies as e grows
  (Edelsbrunner, Letscher and Zomorodian 2002; Zomorodian and Carlsson 2005). A bar (birth, death) with a long length relative to the others is a feature that persists over many scales; 'long' has no
  absolute meaning: it needs a null (``persistence_null_test``).
* H0 is computed from the minimum spanning tree (Kruskal): one finite bar (0, w) per MST edge of length w and one infinite bar. H1 uses the standard boundary-matrix reduction over Z/2 on the edges
  and triangles (2-skeleton, which is all H1 needs): an edge that joins two components is paired with a vertex (H0); every other edge is a cycle born at its length and is paired with the triangle whose reduced
  boundary has it as its lowest edge, or stays infinite. Pairs of zero length are dropped. Clouds are limited to 50 points (the triangle list is cubic).
* ``betti_at_scale`` recomputes the Betti numbers at one scale by Gaussian elimination over Z/2, independently of the persistence algorithm; the tests use it to cross-check the bars. ``ripser`` and ``gudhi``
  were not installed, so no cross-check against them was possible.
* Delay embedding (Takens 1981): the vectors (x_t, x_{t+tau}, ..., x_{t+(m-1)tau}). Takens' theorem concerns noise-free deterministic systems observed through a generic smooth function and a
  suitable embedding dimension; it gives no licence to read a topology from a noisy, non-stationary financial series. A periodic signal gives a loop; so does a sum of two incommensurate frequencies on a torus, and
  so can the sampling of any strongly autocorrelated series: compare with surrogates before believing a bar.
"""

from __future__ import annotations

import numpy as np

MAX_POINTS = 50


def _dist(points) -> np.ndarray:
    P = np.asarray(points, float)
    P = P[:, None] if P.ndim == 1 else P
    if P.ndim != 2 or len(P) < 3 or not np.all(np.isfinite(P)):
        raise ValueError("a point cloud is a finite array with at least 3 rows")
    if len(P) > MAX_POINTS:
        raise ValueError(f"at most {MAX_POINTS} points (subsample or use farthest-point sampling)")
    return np.sqrt(np.maximum(((P[:, None, :] - P[None]) ** 2).sum(-1), 0.0))


def rips_persistence(points, max_dim: int = 1) -> dict:
    """Persistent homology of the Vietoris-Rips filtration: ``h0`` and ``h1`` as arrays of (birth, death) with death = inf for essential classes."""
    if max_dim not in (0, 1):
        raise ValueError("max_dim must be 0 or 1")
    D = _dist(points)
    n = len(D)
    iu, ju = np.triu_indices(n, 1)
    order = np.lexsort((ju, iu, D[iu, ju]))                                                  # edges by length, ties by index: a total order
    edges = [(int(iu[o]), int(ju[o])) for o in order]
    length = np.array([D[i, j] for i, j in edges])
    rank = {e: r for r, e in enumerate(edges)}
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    h0, positive = [], []
    for r, (i, j) in enumerate(edges):
        a, b = find(i), find(j)
        if a != b:
            parent[a] = b
            if length[r] > 0:
                h0.append((0.0, float(length[r])))
        else:
            positive.append(r)
    h0.append((0.0, float("inf")))
    out = {"h0": np.array(h0), "h1": np.zeros((0, 2)), "n_points": n, "n_edges": len(edges)}
    if max_dim == 0:
        return out
    pos = set(positive)
    tri = []
    for i in range(n):
        for j in range(i + 1, n):
            for k in range(j + 1, n):
                e = (rank[(i, j)], rank[(i, k)], rank[(j, k)])
                tri.append((max(e), e))
    tri.sort()
    low_owner: dict[int, set] = {}
    pairs, killed = [], set()
    for top, e in tri:
        col = {x for x in e if x in pos}                                                      # boundary restricted to cycle-creating edges: the negative ones reduce away against vertices
        # negative edges (MST) are reduced by the H0 pairing; their contribution to a triangle boundary cancels in the quotient, so only positive edges are tracked
        while col:
            lw = max(col)
            if lw in low_owner:
                col = col ^ low_owner[lw]
            else:
                low_owner[lw] = col
                pairs.append((lw, top))
                killed.add(lw)
                break
    h1 = [(float(length[b]), float(length[d])) for b, d in pairs if length[d] > length[b]]
    h1 += [(float(length[b]), float("inf")) for b in positive if b not in killed]
    out["h1"] = np.array(sorted(h1)).reshape(-1, 2)
    return out


def betti_at_scale(points, eps: float) -> dict:
    """Betti numbers b0 and b1 of the Rips complex at scale ``eps`` by rank computations over Z/2: b0 = #components, b1 = (E - V + b0) - rank(boundary of triangles). Independent of ``rips_persistence``."""
    D = _dist(points)
    n = len(D)
    E = [(i, j) for i in range(n) for j in range(i + 1, n) if D[i, j] <= eps]
    eid = {e: k for k, e in enumerate(E)}
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in E:
        parent[find(i)] = find(j)
    b0 = len({find(i) for i in range(n)})
    rows = []
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) not in eid:
                continue
            for k in range(j + 1, n):
                if (i, k) in eid and (j, k) in eid:
                    rows.append((1 << eid[(i, j)]) | (1 << eid[(i, k)]) | (1 << eid[(j, k)]))
    pivots: dict[int, int] = {}
    rank = 0
    for r in rows:
        while r:
            hb = r.bit_length() - 1
            if hb in pivots:
                r ^= pivots[hb]
            else:
                pivots[hb] = r
                rank += 1
                break
    return {"b0": b0, "b1": int(len(E) - n + b0 - rank), "edges": len(E)}


def delay_embedding(x, dim: int = 3, tau: int = 1) -> np.ndarray:
    """Rows (x_t, x_{t+tau}, ..., x_{t+(dim-1)tau}) for t = 0..n-1-(dim-1)tau (Takens 1981)."""
    x = np.asarray(x, float)
    if x.ndim != 1 or dim < 2 or tau < 1 or len(x) < (dim - 1) * tau + 3 or not np.all(np.isfinite(x)):
        raise ValueError("x must be a finite series long enough for the embedding; dim >= 2, tau >= 1")
    m = len(x) - (dim - 1) * tau
    return np.stack([x[j * tau: j * tau + m] for j in range(dim)], axis=1)


def farthest_point_sample(points, k: int, seed: int = 0) -> np.ndarray:
    """k points chosen greedily so that each is farthest from those already chosen (a deterministic-given-seed subsample that covers the cloud)."""
    P = np.asarray(points, float)
    if k >= len(P):
        return P
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(len(P)))]
    d = np.linalg.norm(P - P[idx[0]], axis=1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        idx.append(j)
        d = np.minimum(d, np.linalg.norm(P - P[j], axis=1))
    return P[sorted(idx)]


def max_persistence(bars: np.ndarray) -> float:
    fin = bars[np.isfinite(bars[:, 1])] if len(bars) else bars
    return float((fin[:, 1] - fin[:, 0]).max()) if len(fin) else 0.0


def surrogate_series(x, kind: str, rng) -> np.ndarray:
    x = np.asarray(x, float)
    if kind == "shuffle":
        return x[rng.permutation(len(x))]
    if kind == "phase":
        F = np.fft.rfft(x - x.mean())
        ph = np.exp(1j * rng.uniform(0, 2 * np.pi, len(F)))
        ph[0] = 1.0
        if len(x) % 2 == 0:
            ph[-1] = 1.0
        return np.fft.irfft(F * ph, n=len(x)) + x.mean()
    raise ValueError("surrogate must be 'shuffle' or 'phase'")


def persistence_null_test(x, dim: int = 3, tau: int = 1, n_points: int = 40, n_surrogates: int = 39, surrogate: str = "phase", seed: int = 0) -> dict:
    """Is the longest H1 bar of the delay-embedded series longer than for surrogates? Statistic: longest finite H1 persistence of the standardised, farthest-point-subsampled embedding. ``phase`` surrogates
    (random Fourier phases) keep the autocorrelation and so test for structure beyond a linear Gaussian process; ``shuffle`` surrogates destroy all serial dependence (a weaker null: autocorrelated
    noise already beats it). p = (1 + #{null >= observed})/(1 + B). A periodic signal is itself a linear process: its phase surrogate has the same loop, so the test cannot reject there."""
    x = np.asarray(x, float)

    def stat(series_):
        s = (series_ - series_.mean()) / (series_.std() or 1.0)
        cloud = farthest_point_sample(delay_embedding(s, dim, tau), n_points, seed)
        return max_persistence(rips_persistence(cloud, 1)["h1"])

    obs = stat(x)
    rng = np.random.default_rng(seed)
    null = np.array([stat(surrogate_series(x, surrogate, rng)) for _ in range(n_surrogates)])
    return {"statistic": float(obs), "p_value": float((1 + np.sum(null >= obs)) / (1 + n_surrogates)), "null_mean": float(null.mean()), "null_quantile_95": float(np.quantile(null, 0.95)), "surrogate": surrogate, "n_surrogates": n_surrogates}
