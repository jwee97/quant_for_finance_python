"""A small neural SDE (MASTER_SPEC 17.1): dX = mu_theta(X) dt + sigma_theta(X) dW with the drift and the diffusion given by small neural networks (PyTorch), fitted to discretely observed paths by *Euler maximum likelihood*
and simulated by Euler-Maruyama.

Estimator: for observations on a grid of spacing h the Euler scheme gives the Gaussian transition density X_{k+1} | X_k ~ N(X_k + mu_theta(X_k) h, sigma_theta(X_k)^2 h); the networks minimise the negative log likelihood of all
transitions (full-batch Adam, seeded). This is consistent for the drift and the diffusion as h -> 0 for a time-homogeneous diffusion with smooth coefficients (the Euler quasi-likelihood), and the drift is estimated with
a standard error that falls only like 1/sqrt(T), the total observed time, *not* with the number of observations: dense sampling pins down the diffusion but not the drift. It is a maximum-likelihood fit of a
parametric (neural) family, not the GAN training of Kidger et al. (2021); there is no latent state and no jumps. Verified against the Ornstein-Uhlenbeck and geometric Brownian motion SDEs whose coefficients are known.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    HAS_TORCH = True
except Exception:                                                                 # pragma: no cover
    torch, HAS_TORCH = None, False


def simulate_sde(drift, diffusion, x0: float, T: float, n_steps: int, n_paths: int, seed: int = 0) -> np.ndarray:
    """Euler-Maruyama paths of dX = drift(X) dt + diffusion(X) dW; returns (n_paths, n_steps + 1). ``drift`` and ``diffusion`` take and return numpy arrays."""
    if n_steps < 1 or n_paths < 1 or n_paths * (n_steps + 1) > 5_000_000 or T <= 0:
        raise ValueError("T > 0 and at most 5 million path points")
    rng = np.random.default_rng(seed)
    h = T / n_steps
    X = np.empty((n_paths, n_steps + 1))
    X[:, 0] = x0
    for k in range(n_steps):
        x = X[:, k]
        X[:, k + 1] = x + drift(x) * h + diffusion(x) * np.sqrt(h) * rng.standard_normal(n_paths)
    return X


def fit_neural_sde(paths, dt: float, hidden: int = 24, epochs: int = 500, lr: float = 0.01, seed: int = 0) -> dict:
    """Fit mu_theta and sigma_theta by Euler maximum likelihood on the transitions of ``paths`` ((n_paths, n_steps + 1) observations at spacing ``dt``). Returns callables ``drift(x)`` and ``diffusion(x)`` (numpy in, numpy out), the loss trace and the number of transitions."""
    if not HAS_TORCH:
        raise ValueError("PyTorch is not installed: the neural SDE is unavailable")
    P = np.asarray(paths, float)
    if P.ndim != 2 or P.shape[1] < 3 or dt <= 0 or not np.all(np.isfinite(P)) or P.size > 400_000:
        raise ValueError("paths must be a finite (n_paths, n_steps + 1) array of at most 400000 values, dt > 0")
    x0, x1 = P[:, :-1].ravel(), P[:, 1:].ravel()
    m, s = float(x0.mean()), float(x0.std() or 1.0)
    torch.manual_seed(seed)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    drift_net = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1)).double()
    diff_net = torch.nn.Sequential(torch.nn.Linear(1, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1)).double()
    sd_scale = float(np.std(x1 - x0) / np.sqrt(dt)) or 1.0                       # starting scale of the diffusion
    with torch.no_grad():
        diff_net[-1].bias.fill_(float(np.log(np.expm1(sd_scale))) if sd_scale < 20 else sd_scale)
    xt0 = torch.tensor((x0 - m) / s, dtype=torch.float64)[:, None]
    dx = torch.tensor((x1 - x0), dtype=torch.float64)

    def coefficients(z):
        mu = drift_net(z)[:, 0]
        sg = torch.nn.functional.softplus(diff_net(z)[:, 0]) + 1e-6
        return mu, sg

    opt = torch.optim.Adam(list(drift_net.parameters()) + list(diff_net.parameters()), lr=lr)
    trace = []
    for _ in range(epochs):
        opt.zero_grad()
        mu, sg = coefficients(xt0)
        var = sg ** 2 * dt
        nll = 0.5 * torch.mean(torch.log(var) + (dx - mu * dt) ** 2 / var)
        nll.backward()
        opt.step()
        trace.append(float(nll.detach()))
    torch.set_num_threads(threads)

    W = {k: v.detach().numpy().copy() for k, v in [("d0w", drift_net[0].weight), ("d0b", drift_net[0].bias), ("d1w", drift_net[2].weight), ("d1b", drift_net[2].bias), ("d2w", drift_net[4].weight), ("d2b", drift_net[4].bias),
                                                   ("s0w", diff_net[0].weight), ("s0b", diff_net[0].bias), ("s1w", diff_net[2].weight), ("s1b", diff_net[2].bias)]}

    def drift(x):                                                                  # the trained network evaluated in numpy: the simulation calls it once per step, where torch's per-call overhead dominates
        z = ((np.asarray(x, float) - m) / s)[:, None]
        h = np.tanh(np.tanh(z @ W["d0w"].T + W["d0b"]) @ W["d1w"].T + W["d1b"])
        return (h @ W["d2w"].T + W["d2b"])[:, 0]

    def diffusion(x):
        z = ((np.asarray(x, float) - m) / s)[:, None]
        return np.logaddexp(0.0, (np.tanh(z @ W["s0w"].T + W["s0b"]) @ W["s1w"].T + W["s1b"])[:, 0]) + 1e-6

    return {"drift": drift, "diffusion": diffusion, "loss": trace, "n_transitions": int(len(x0)), "x_range": (float(np.quantile(x0, 0.02)), float(np.quantile(x0, 0.98))), "dt": dt, "seed": seed}
