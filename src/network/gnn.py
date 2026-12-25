"""Small graph neural networks over a dynamic asset graph (MASTER_SPEC 7: graph convolutional networks, graph attention networks, temporal graph neural networks, dynamic graph embeddings).

These are minimal, DENSE, fully tested implementations (``N`` of a few dozen assets), written so that each layer equals a stated matrix formula:

* ``GCNLayer`` (Kipf and Welling, ICLR 2017): ``H' = act(A_hat H W + b)`` with ``A_hat = D^-1/2 (A + I) D^-1/2``, ``D`` the degree of ``A + I``. Equals the dense formula (tested).
* ``GATLayer`` (Velickovic et al., ICLR 2018): per head, ``e_ij = LeakyReLU(a_s . W h_i + a_d . W h_j)``, ``alpha_ij = softmax_j over {j : A_ij > 0} + self`` and ``h_i' = act(sum_j alpha_ij W h_j)``; heads
  are concatenated. With ``a = 0`` the attention is uniform over the neighbourhood and the layer is the neighbourhood mean of ``W h`` (tested).
* ``TemporalGNN``: a GCN layer applied to each day's cross-section (with that day's graph) followed by a GRU over the days of the window for each asset, then a linear head. The GRU is causal: the output
  at day ``t`` does not depend on inputs after ``t`` (tested).
* ``dynamic_spectral_embeddings``: the ``d`` leading eigenvectors of the symmetric normalised adjacency of each graph in a ``GraphSeries``, scaled by ``sqrt(|lambda|)`` and rotated to the previous graph's
  embedding by orthogonal Procrustes (embeddings are only defined up to rotation and sign; alignment makes consecutive embeddings comparable). Recovers an exact rotation (tested).

Permutation equivariance: relabelling the assets permutes the outputs the same way (tested for every layer). What they are NOT: validated forecasters. ``fit_node_regressor`` trains on SIMULATED data
with a known mechanism to show the layers can use the graph when the graph matters (and do not when it is wrong); no claim about markets follows. The platform's own ``ml.graph`` models (GCN / GAT
classes trained through the ML lab) use a static graph from training-window correlations and sector labels; these layers take a graph per date.
"""

from __future__ import annotations

from src.utils.torch_threads import restoring_threads

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def gcn_normalise(A: torch.Tensor) -> torch.Tensor:
    """``D^-1/2 (A + I) D^-1/2`` for ``A`` of shape ``(N, N)`` or ``(B, N, N)`` (non-negative, symmetric)."""
    eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    At = A + eye
    d = At.sum(-1).clamp(min=1e-12)
    inv = d.pow(-0.5)
    return inv.unsqueeze(-1) * At * inv.unsqueeze(-2)


class GCNLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int, activation: bool = True):
        super().__init__()
        self.lin = nn.Linear(n_in, n_out, bias=False)
        self.bias = nn.Parameter(torch.zeros(n_out))
        self.activation = activation

    def reset_parameters(self) -> None:
        self.lin.reset_parameters()
        nn.init.zeros_(self.bias)

    def forward(self, H: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        out = gcn_normalise(A) @ self.lin(H) + self.bias
        return F.relu(out) if self.activation else out


class GATLayer(nn.Module):
    def __init__(self, n_in: int, n_out: int, heads: int = 2, activation: bool = True, slope: float = 0.2):
        super().__init__()
        if n_out % heads:
            raise ValueError("n_out must be a multiple of heads")
        self.heads, self.d = heads, n_out // heads
        self.lin = nn.Linear(n_in, n_out, bias=False)
        self.a_src = nn.Parameter(torch.randn(heads, self.d) * 0.1)
        self.a_dst = nn.Parameter(torch.randn(heads, self.d) * 0.1)
        self.bias = nn.Parameter(torch.zeros(n_out))
        self.activation, self.slope = activation, slope
        self.last_attention = None

    def reset_parameters(self) -> None:
        self.lin.reset_parameters()
        with torch.no_grad():
            self.a_src.copy_(torch.randn_like(self.a_src) * 0.1)
            self.a_dst.copy_(torch.randn_like(self.a_dst) * 0.1)
            self.bias.zero_()

    def attention(self, H: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """``(..., heads, N, N)`` attention matrix: row ``i`` sums to one over the neighbourhood of ``i`` (edges of ``A`` plus the self loop), zero elsewhere."""
        Wh = self.lin(H).view(*H.shape[:-1], self.heads, self.d)                   # (..., N, heads, d)
        s = (Wh * self.a_src).sum(-1)                                              # (..., N, heads)
        t = (Wh * self.a_dst).sum(-1)
        e = F.leaky_relu(s.transpose(-1, -2).unsqueeze(-1) + t.transpose(-1, -2).unsqueeze(-2), self.slope)       # (..., heads, N, N)
        allowed = ((A + torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)) > 0)
        allowed = allowed.unsqueeze(-3) if allowed.dim() >= 2 else allowed
        e = e.masked_fill(~allowed, float("-inf"))
        return torch.softmax(e, dim=-1)

    def forward(self, H: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        alpha = self.attention(H, A)
        Wh = self.lin(H).view(*H.shape[:-1], self.heads, self.d)
        out = torch.einsum("...hij,...jhd->...ihd", alpha, Wh).reshape(*H.shape[:-1], self.heads * self.d) + self.bias
        self.last_attention = alpha.detach()
        return F.elu(out) if self.activation else out


class NodeGNN(nn.Module):
    """Stack of ``layers`` GCN or GAT layers and a linear node head (one forecast per asset)."""

    def __init__(self, kind: str, n_features: int, hidden: int = 16, layers: int = 2, heads: int = 2):
        super().__init__()
        if kind not in ("gcn", "gat", "mlp"):
            raise ValueError("kind must be gcn, gat or mlp")
        self.kind = kind
        dims = [n_features] + [hidden] * layers
        if kind == "gcn":
            self.layers = nn.ModuleList([GCNLayer(a, b) for a, b in zip(dims[:-1], dims[1:])])
        elif kind == "gat":
            self.layers = nn.ModuleList([GATLayer(a, b, heads) for a, b in zip(dims[:-1], dims[1:])])
        else:
            self.layers = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.head = nn.Linear(hidden, 1)

    def forward(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        h = X
        for layer in self.layers:
            h = F.relu(layer(h)) if self.kind == "mlp" else layer(h, A)
        return self.head(h).squeeze(-1)


class TemporalGNN(nn.Module):
    """``X`` of shape ``(B, L, N, F)`` and graphs ``A`` of shape ``(L, N, N)`` (one per day) or ``(N, N)``: per-day GCN, then a GRU over days per asset, then a linear head on the last state."""

    def __init__(self, n_features: int, hidden: int = 16):
        super().__init__()
        self.gcn = GCNLayer(n_features, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def hidden_states(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        B, L, N, _ = X.shape
        H = torch.stack([self.gcn(X[:, t], A[t] if A.dim() == 3 else A) for t in range(L)], dim=1)       # (B, L, N, h)
        seq = H.permute(0, 2, 1, 3).reshape(B * N, L, -1)
        out, _ = self.gru(seq)
        return out.reshape(B, N, L, -1).permute(0, 2, 1, 3)                                                # (B, L, N, h)

    def forward(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden_states(X, A)[:, -1]).squeeze(-1)


def reinitialise(model: nn.Module) -> None:
    """Draw every layer's initial parameters again from the CURRENT global generator (call ``torch.manual_seed`` first): the result then depends on the seed and the architecture only."""
    for m in model.modules():
        if m is not model and hasattr(m, "reset_parameters"):
            m.reset_parameters()


@restoring_threads(1)
def fit_node_regressor(model: nn.Module, X: np.ndarray, A: np.ndarray, y: np.ndarray, epochs: int = 150, lr: float = 0.01, weight_decay: float = 1e-4, seed: int = 0, batch: int = 64) -> list:
    """Train ``model`` (``NodeGNN``) by Adam on mean squared error. ``X``: ``(T, N, F)``, ``y``: ``(T, N)``, ``A``: ``(N, N)``. Deterministic given the seed (the parameters are RE-INITIALISED from the seed first, so a model built under any global torch state trains identically); CPU, one thread. Returns the loss per epoch."""
    torch.manual_seed(seed)
    reinitialise(model)                                                                   # the construction's own random weights came from whatever the global generator held: discard them
    Xt, yt, At = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), torch.tensor(A, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        total = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = F.mse_loss(model(Xt[idx], At), yt[idx])
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        losses.append(total / len(perm))
    return losses


def predict(model: nn.Module, X: np.ndarray, A: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32), torch.tensor(A, dtype=torch.float32)).numpy()


# ------------------------------------------------------------------------------------------------------------------------------------ dynamic embeddings
def spectral_embedding(W: np.ndarray, dim: int = 2) -> np.ndarray:
    """``dim`` leading eigenvectors (by absolute eigenvalue) of ``D^-1/2 W D^-1/2``, each scaled by ``sqrt(|lambda|)``."""
    W = np.asarray(W, float)
    d = W.sum(axis=1)
    inv = np.where(d > 0, 1.0 / np.sqrt(np.where(d > 0, d, 1.0)), 0.0)
    N = inv[:, None] * W * inv[None, :]
    vals, vecs = np.linalg.eigh((N + N.T) / 2.0)
    order = np.argsort(-np.abs(vals))[:dim]
    return vecs[:, order] * np.sqrt(np.abs(vals[order]))


def procrustes_rotation(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Orthogonal ``R`` minimising ``||source R - target||_F`` (SVD of ``source' target``)."""
    u, _, vt = np.linalg.svd(source.T @ target)
    return u @ vt


def dynamic_spectral_embeddings(weight_stack: np.ndarray, dim: int = 2) -> np.ndarray:
    """``(T, N, dim)`` embeddings of a stack of weight matrices, each rotated to the previous one (the first is the reference). Uses graph ``t`` and earlier only."""
    out = []
    for t, W in enumerate(weight_stack):
        E = spectral_embedding(W, dim)
        if out:
            E = E @ procrustes_rotation(E, out[-1])
        out.append(E)
    return np.array(out)


def simulate_gnn_task(n_dates: int = 600, n_assets: int = 16, density: float = 0.25, noise: float = 0.5, seed: int = 0) -> dict:
    """SIMULATED regression task with a known mechanism: ``y_i = 0.5 x_i + 1.0 * mean_{j in N(i)} x_j + noise``: the neighbours' features matter. ``X`` is ``(T, N, 2)`` (the second feature is noise)."""
    rng = np.random.default_rng(seed)
    A = np.triu(rng.uniform(size=(n_assets, n_assets)) < density, 1)
    A = (A | A.T).astype(float)
    for i in range(n_assets):                                                               # no isolated node
        if A[i].sum() == 0:
            j = (i + 1) % n_assets
            A[i, j] = A[j, i] = 1.0
    X = rng.normal(size=(n_dates, n_assets, 2))
    deg = A.sum(1, keepdims=True)
    nb = (A @ X[..., 0].T).T / deg.T
    y = 0.5 * X[..., 0] + 1.0 * nb + noise * rng.normal(size=(n_dates, n_assets))
    return {"X": X, "y": y, "A": A, "label": "SIMULATED (synthetic): target depends on the neighbours' features"}
