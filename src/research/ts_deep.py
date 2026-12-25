"""A real ``ml.deep`` net behind the time-series protocol (Wave 4c, P29.1.01 / P29.10.02).

``forecast.protocol.NetForecaster`` takes any ``fit(X, y)`` / ``predict(X)`` regressor. This module (layer 6, allowed to import ``ml``) supplies one built on the repo's own ``ml.deep.nets.RNNNet``
(LSTM or GRU) so that a deep net can be run through ``forecast_at``, the fair benchmark protocol and the causality harness. The harness registration is explicit, one call at import.

Evidence class: MECHANISM, exploratory. A deep net on daily returns is a complex neural architecture: without a formal benchmark ladder and a registered task policy its output is UNVALIDATED
(``NetForecaster.fails`` says so) and never promotion eligible. Torch is imported lazily; deterministic given the seed (CPU, one thread recommended).
"""

from __future__ import annotations

import numpy as np

from ..forecast import causality
from ..forecast.protocol import NetForecaster


class DeepRNNRegressor:
    """``fit(X, y)`` / ``predict(X)``: ``X`` is ``(m, lags)`` of lagged returns (most recent first) read as a length-``lags`` sequence; ``y`` the next return. Inputs are standardised with the TRAINING mean and
    sd only. ``epochs`` full-batch Adam steps; the seed makes the fit reproducible. ``tuning_budget`` = 0 (no search); ``tuning_trials_used`` is 0 after a fit."""

    tuning_budget = 0

    def __init__(self, kind: str = "lstm", hidden: int = 8, epochs: int = 15, lr: float = 1e-2, seed: int = 0):
        if kind not in ("lstm", "gru"):
            raise ValueError("kind is 'lstm' or 'gru'")
        self.kind, self.hidden, self.epochs, self.lr, self.seed = kind, int(hidden), int(epochs), float(lr), int(seed)
        self.tuning_trials_used = 0

    def fit(self, X, y):
        import torch                                                           # noqa: PLC0415
        from ..ml.deep.nets import RNNNet                                      # noqa: PLC0415

        X, y = np.asarray(X, float), np.asarray(y, float)
        if X.ndim != 2 or len(X) != len(y) or len(y) < 20 or not (np.isfinite(X).all() and np.isfinite(y).all()):
            raise ValueError("need finite (m, lags) inputs and m matching targets, m >= 20")
        torch.manual_seed(self.seed)
        self.mu, self.sd = float(X.mean()), float(X.std()) + 1e-12
        self.net = RNNNet(self.kind, 1, 1, hidden=self.hidden, layers=1, dropout=0.0)
        opt = torch.optim.Adam(self.net.parameters(), self.lr)
        xt = torch.tensor(((X - self.mu) / self.sd)[:, :, None], dtype=torch.float32)
        yt = torch.tensor(y / self.sd, dtype=torch.float32)[:, None]
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = ((self.net(xt) - yt) ** 2).mean()
            loss.backward()
            opt.step()
        self.net.eval()
        return self

    def predict(self, X):
        import torch                                                           # noqa: PLC0415

        with torch.no_grad():
            xt = torch.tensor(((np.asarray(X, float) - self.mu) / self.sd)[:, :, None], dtype=torch.float32)
            return self.net(xt).numpy().ravel() * self.sd


def deep_net_forecaster(kind: str = "lstm", lags: int = 6, **kw) -> NetForecaster:
    """A ``NetForecaster`` driving a ``DeepRNNRegressor``."""
    return NetForecaster(lambda: DeepRNNRegressor(kind, **kw), lags=lags)


causality.register("net_deep_lstm", lambda panel: deep_net_forecaster("lstm", 6), NetForecaster)
