"""Mixture density networks (S10.0.04) and probabilistic neural networks (S10.0.05), small, seeded and CPU-only (torch).

``MixtureDensityNetwork`` (Bishop 1994): a feed-forward network maps the standardised features to the parameters of a ``K``-component Gaussian mixture for the standardised outcome: softmax weights, means and
``softplus`` scales (floored at ``min_scale`` so that a component cannot collapse onto one observation: the likelihood of a mixture is unbounded otherwise). The loss is the negative log likelihood
``-log sum_k pi_k N(y; mu_k, s_k^2)`` computed with ``logsumexp``; the tests check it equals the numpy log score of the same mixture. The returned object is a ``MixtureNormal`` in the original units.

``ProbabilisticNN``: the same network with a single heteroskedastic Gaussian or Student t head (``nu`` learned through ``log(nu - 2)``): ``y | x ~ N(mu(x), sigma(x)^2)`` or ``t_nu(mu(x), sigma(x))``. With
``dropout > 0`` it can be sampled with dropout active (Monte Carlo dropout, Gal and Ghahramani 2016) to give an epistemic spread; this is an approximation of a Bayesian posterior, not the posterior itself:
``ensemble.decompose_uncertainty`` checks it against a known-noise world.

Training: Adam, mini-batches from a seeded generator, weight decay, gradient clipping, and early stopping on the LAST ``validation_fraction`` of the rows (rows are assumed in time order; the best
epoch's weights are restored). Everything uses one thread. A model is a function of its training rows only. Neural nets are noisy: results move with the seed, which is why the tests use tolerances and
several worlds, and why the API reports the validation curve.
"""

from __future__ import annotations

from src.utils.torch_threads import restoring_threads
from src.utils.numeric import checked_counts

import math

import numpy as np

from .density import _Std, _X, _xy
from .predictive import MixtureNormal, Normal, StudentT


def _torch():
    import torch

    return torch


def mixture_nll_torch(torch, y, logits, mu, s):
    """Mean negative log likelihood of a Gaussian mixture (all arguments are ``(n, K)`` except ``y`` ``(n,)``)."""
    logw = torch.log_softmax(logits, dim=1)
    ll = -0.5 * math.log(2 * math.pi) - torch.log(s) - 0.5 * ((y[:, None] - mu) / s) ** 2
    return -(torch.logsumexp(logw + ll, dim=1)).mean()


class _Base:
    def _check(self, hidden, epochs, lr, weight_decay, batch_size, patience, validation_fraction, seed):
        if not (isinstance(hidden, (tuple, list)) and 1 <= len(hidden) <= 3 and all(isinstance(h, int) and 2 <= h <= 128 for h in hidden)):
            raise ValueError("hidden must be 1 to 3 layer sizes between 2 and 128")
        if not (isinstance(epochs, int) and 1 <= epochs <= 400) or not 0 < lr <= 0.1 or weight_decay < 0 or not (isinstance(batch_size, int) and 16 <= batch_size <= 4096) \
                or not (isinstance(patience, int) and 1 <= patience <= 100) or not 0.05 <= validation_fraction <= 0.5 or not isinstance(seed, int):
            raise ValueError("epochs 1..400, lr in (0, 0.1], weight_decay >= 0, batch_size 16..4096, patience 1..100, validation_fraction 0.05..0.5")
        self.hidden, self.epochs, self.lr, self.wd, self.bs, self.patience, self.vf, self.seed = tuple(hidden), epochs, float(lr), float(weight_decay), batch_size, patience, float(validation_fraction), seed

    def _net(self, torch, p: int, out: int, dropout: float):
        layers, d = [], p
        for h in self.hidden:
            layers += [torch.nn.Linear(d, h), torch.nn.Tanh()]
            if dropout > 0:
                layers.append(torch.nn.Dropout(dropout))
            d = h
        layers.append(torch.nn.Linear(d, out))
        return torch.nn.Sequential(*layers)

    def _train(self, torch, net, loss_fn, Z, y, extra_params=()):
        n = len(y)
        cut = int(n * (1.0 - self.vf))
        Zt, yt = torch.tensor(Z[:cut], dtype=torch.float32), torch.tensor(y[:cut], dtype=torch.float32)
        Zv, yv = torch.tensor(Z[cut:], dtype=torch.float32), torch.tensor(y[cut:], dtype=torch.float32)
        opt = torch.optim.Adam(list(net.parameters()) + list(extra_params), lr=self.lr, weight_decay=self.wd)
        gen = torch.Generator().manual_seed(self.seed)
        best, best_state, bad = float("inf"), None, 0
        self.history_ = {"train": [], "validation": []}
        for ep in range(self.epochs):
            net.train()
            perm = torch.randperm(cut, generator=gen)
            for a in range(0, cut, self.bs):
                idx = perm[a:a + self.bs]
                opt.zero_grad()
                loss = loss_fn(net(Zt[idx]), yt[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()
            net.eval()
            with torch.no_grad():
                tl, vl = float(loss_fn(net(Zt), yt)), float(loss_fn(net(Zv), yv))
            self.history_["train"].append(tl)
            self.history_["validation"].append(vl)
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = ({k: v.clone() for k, v in net.state_dict().items()}, [p.detach().clone() for p in extra_params])
            else:
                bad += 1
                if bad >= self.patience:
                    break
        net.load_state_dict(best_state[0])
        for p, v in zip(extra_params, best_state[1]):
            p.data.copy_(v)
        net.eval()
        self.best_epoch_ = int(np.argmin(self.history_["validation"])) + 1
        self.best_validation_ = float(best)


class MixtureDensityNetwork(_Base):
    name = "mixture_density_network"

    def __init__(self, n_components: int = 3, hidden=(32, 32), epochs: int = 120, lr: float = 0.01, weight_decay: float = 1e-5, batch_size: int = 128, patience: int = 15,
                 validation_fraction: float = 0.2, min_scale: float = 0.03, seed: int = 0):
        if not (isinstance(n_components, int) and 1 <= n_components <= 8):
            raise ValueError("n_components must be a whole number from 1 to 8")
        if not (0 < min_scale < 1):
            raise ValueError("min_scale must be between 0 and 1 (in units of the outcome's standard deviation)")
        self._check(hidden, epochs, lr, weight_decay, batch_size, patience, validation_fraction, seed)
        self.K, self.min_scale = n_components, float(min_scale)

    def _split(self, torch, out):
        K = self.K
        return out[:, :K], out[:, K:2 * K], torch.nn.functional.softplus(out[:, 2 * K:]) + self.min_scale

    @restoring_threads(1)
    def fit(self, X, y):
        torch = _torch()
        X, y = _xy(X, y, 100)
        torch.manual_seed(self.seed)
        self.std_ = _Std().fit(X)
        self.ym_, self.ys_ = float(y.mean()), float(y.std() + 1e-12)
        net = self._net(torch, X.shape[1], 3 * self.K, 0.0)
        loss = lambda out, yy: mixture_nll_torch(torch, yy, *self._split(torch, out))
        self._train(torch, net, loss, self.std_(X), (y - self.ym_) / self.ys_)
        self.net_, self.p_, self.n_train_ = net, X.shape[1], len(y)
        return self

    @restoring_threads(1)
    def predict(self, X) -> MixtureNormal:
        torch = _torch()
        Z = torch.tensor(self.std_(_X(X, self.p_)), dtype=torch.float32)
        with torch.no_grad():
            logits, mu, s = self._split(torch, self.net_(Z))
            w = torch.softmax(logits, dim=1).numpy().astype(float)
        w = w / w.sum(axis=1, keepdims=True)
        return MixtureNormal(w, mu.numpy().astype(float) * self.ys_ + self.ym_, s.numpy().astype(float) * self.ys_)

    def diagnostics(self) -> dict:
        return {"n_components": self.K, "hidden": list(self.hidden), "best_epoch": self.best_epoch_, "epochs_run": len(self.history_["train"]), "history": self.history_, "min_scale_in_sd_units": self.min_scale,
                "n_train": self.n_train_, "training_loss": "mixture negative log likelihood, standardised outcome"}


class ProbabilisticNN(_Base):
    name = "probabilistic_nn"

    def __init__(self, family: str = "normal", hidden=(32, 32), epochs: int = 120, lr: float = 0.01, weight_decay: float = 1e-5, batch_size: int = 128, patience: int = 15,
                 validation_fraction: float = 0.2, dropout: float = 0.0, min_scale: float = 0.03, seed: int = 0):
        if family not in ("normal", "student_t"):
            raise ValueError("family must be normal or student_t")
        if not (0.0 <= dropout < 0.9) or not (0 < min_scale < 1):
            raise ValueError("dropout must be in [0, 0.9) and min_scale in (0, 1)")
        self._check(hidden, epochs, lr, weight_decay, batch_size, patience, validation_fraction, seed)
        self.family, self.dropout, self.min_scale = family, float(dropout), float(min_scale)

    def _heads(self, torch, out):
        return out[:, 0], torch.nn.functional.softplus(out[:, 1]) + self.min_scale

    def _nll(self, torch, y, mu, s):
        if self.family == "normal":
            return (0.5 * math.log(2 * math.pi) + torch.log(s) + 0.5 * ((y - mu) / s) ** 2).mean()
        nu = 2.0 + torch.exp(self.log_nu2_)
        u = (y - mu) / s
        return (-(torch.lgamma((nu + 1) / 2) - torch.lgamma(nu / 2) - 0.5 * torch.log(nu * math.pi)) + torch.log(s) + 0.5 * (nu + 1) * torch.log1p(u * u / nu)).mean()

    @restoring_threads(1)
    def fit(self, X, y):
        torch = _torch()
        X, y = _xy(X, y, 100)
        torch.manual_seed(self.seed)
        self.std_ = _Std().fit(X)
        self.ym_, self.ys_ = float(y.mean()), float(y.std() + 1e-12)
        net = self._net(torch, X.shape[1], 2, self.dropout)
        self.log_nu2_ = torch.tensor(math.log(3.0), requires_grad=True)
        extra = (self.log_nu2_,) if self.family == "student_t" else ()
        loss = lambda out, yy: self._nll(torch, yy, *self._heads(torch, out))
        self._train(torch, net, loss, self.std_(X), (y - self.ym_) / self.ys_, extra)
        self.net_, self.p_, self.n_train_ = net, X.shape[1], len(y)
        self.nu_ = float(2.0 + math.exp(float(self.log_nu2_.detach()))) if self.family == "student_t" else None
        return self

    def _raw(self, X, train_mode: bool = False):
        torch = _torch()
        Z = torch.tensor(self.std_(_X(X, self.p_)), dtype=torch.float32)
        self.net_.train(train_mode)
        with torch.no_grad():
            mu, s = self._heads(torch, self.net_(Z))
        self.net_.eval()
        return mu.numpy().astype(float) * self.ys_ + self.ym_, s.numpy().astype(float) * self.ys_

    @restoring_threads(1)
    def predict(self, X):
        mu, s = self._raw(X)
        return Normal(mu, s) if self.family == "normal" else StudentT(mu, s, self.nu_)

    @checked_counts(positive=('n_draws',), whole=('n_draws',))
    @restoring_threads(1)
    def predict_mc(self, X, n_draws: int = 30, seed: int = 0) -> dict:
        """``n_draws`` stochastic forward passes with dropout ON (requires ``dropout > 0``): the location and scale of each pass, ``(n_draws, m)``."""
        if self.dropout <= 0:
            raise ValueError("Monte Carlo dropout needs dropout > 0")
        torch = _torch()
        torch.manual_seed(seed)
        mus, ss = zip(*(self._raw(X, train_mode=True) for _ in range(n_draws)))
        return {"mu": np.array(mus), "scale": np.array(ss)}

    def diagnostics(self) -> dict:
        return {"family": self.family, "nu": self.nu_, "hidden": list(self.hidden), "dropout": self.dropout, "best_epoch": self.best_epoch_, "epochs_run": len(self.history_["train"]), "history": self.history_,
                "n_train": self.n_train_}


__all__ = ["MixtureDensityNetwork", "ProbabilisticNN", "mixture_nll_torch"]
