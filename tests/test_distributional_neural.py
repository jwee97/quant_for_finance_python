"""Mixture density networks and probabilistic neural networks: the loss against the numpy log score, recovery of known mixtures, heavy-tail learning, early stopping, reproducibility, no-skill on noise,
dropout sampling and invalid input. Networks are small; tolerances reflect optimisation noise (stated where they are loose)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from src.distributional import neural as nn
from src.distributional import scoring as sc
from src.distributional import sim
from src.distributional.predictive import MixtureNormal, Normal, StudentT

torch = pytest.importorskip("torch")


def _split(world, n=2500, n_test=2000, seed=0):
    return sim.simulate(world, n, seed=seed), sim.simulate(world, n_test, seed=seed + 1000)


def test_the_mixture_loss_equals_the_numpy_log_score_of_the_same_mixture():
    rng = np.random.default_rng(0)
    logits, mu, s = rng.standard_normal((6, 3)), rng.standard_normal((6, 3)), np.exp(0.3 * rng.standard_normal((6, 3)))
    y = rng.standard_normal(6)
    t = nn.mixture_nll_torch(torch, torch.tensor(y), torch.tensor(logits), torch.tensor(mu), torch.tensor(s))
    w = np.exp(logits - logits.max(axis=1, keepdims=True))
    w /= w.sum(axis=1, keepdims=True)
    assert float(t) == pytest.approx(sc.log_score_mixture_normal(y, w, mu, s).mean(), rel=1e-9)


def test_the_gradient_of_the_mixture_loss_matches_finite_differences():
    rng = np.random.default_rng(1)
    y = torch.tensor(rng.standard_normal(5), dtype=torch.float64)
    mu = torch.tensor(rng.standard_normal((5, 2)), dtype=torch.float64, requires_grad=True)
    logits, s = torch.zeros(5, 2, dtype=torch.float64), torch.ones(5, 2, dtype=torch.float64)
    nn.mixture_nll_torch(torch, y, logits, mu, s).backward()
    g = mu.grad.numpy().copy()
    h, num = 1e-6, np.zeros((5, 2))
    for i in range(5):
        for k in range(2):
            a, b = mu.detach().clone(), mu.detach().clone()
            a[i, k] += h
            b[i, k] -= h
            num[i, k] = (float(nn.mixture_nll_torch(torch, y, logits, a, s)) - float(nn.mixture_nll_torch(torch, y, logits, b, s))) / (2 * h)
    assert np.allclose(g, num, atol=1e-7)


def test_the_mdn_recovers_a_known_bimodal_conditional_law():
    tr, te = _split("bimodal", seed=2)
    m = nn.MixtureDensityNetwork(n_components=2, epochs=100, seed=1).fit(tr["X"], tr["y"])
    pred = m.predict(te["X"])
    assert isinstance(pred, MixtureNormal)
    o = te["oracle"]
    # components: sorted means follow c - 1.5 and c + 1.5 with c = 0.4 x0, weights near one half, scales near 0.5
    lo_idx = np.argsort(pred.mu, axis=1)
    mus = np.take_along_axis(pred.mu, lo_idx, 1)
    ws = np.take_along_axis(pred.w, lo_idx, 1)
    ss = np.take_along_axis(pred.s, lo_idx, 1)
    assert np.abs(mus - o.mu).mean() < 0.15 and np.abs(ws - 0.5).mean() < 0.12 and np.abs(ss - 0.5).mean() < 0.12
    c, c_o = pred.crps(te["y"]).mean(), o.crps(te["y"]).mean()
    gauss = Normal(np.full(2000, tr["y"].mean()), np.full(2000, tr["y"].std()))
    assert (c - c_o) / c_o < 0.06 and c < gauss.crps(te["y"]).mean()
    assert (-pred.logpdf(te["y"])).mean() < (-gauss.logpdf(te["y"])).mean() - 0.3
    assert stats.kstest(pred.pit(te["y"]), "uniform").pvalue > 1e-3


def test_the_mdn_follows_mixture_weights_that_depend_on_the_features():
    tr, te = _split("regime", seed=3)
    pred = nn.MixtureDensityNetwork(n_components=2, epochs=120, seed=2).fit(tr["X"], tr["y"]).predict(te["X"])
    o = te["oracle"]
    c, c_o = pred.crps(te["y"]).mean(), o.crps(te["y"]).mean()
    assert (c - c_o) / c_o < 0.05
    # the forecast mean tracks the oracle mean (which moves with x0 through the weight)
    assert np.corrcoef(pred.mean(), o.mean())[0, 1] > 0.95


def test_the_mdn_with_one_component_is_a_heteroskedastic_gaussian_and_cannot_fit_two_modes():
    tr, te = _split("bimodal", seed=4)
    one = nn.MixtureDensityNetwork(n_components=1, epochs=80, seed=3).fit(tr["X"], tr["y"]).predict(te["X"])
    two = nn.MixtureDensityNetwork(n_components=2, epochs=80, seed=3).fit(tr["X"], tr["y"]).predict(te["X"])
    assert (-two.logpdf(te["y"])).mean() < (-one.logpdf(te["y"])).mean() - 0.3


def test_the_mdn_has_no_edge_on_noise_and_early_stopping_is_reported():
    tr, te = _split("noise", seed=5)
    m = nn.MixtureDensityNetwork(n_components=2, epochs=100, seed=4).fit(tr["X"], tr["y"])
    c = m.predict(te["X"]).crps(te["y"]).mean()
    o = te["oracle"].crps(te["y"]).mean()
    assert c >= o * 0.998 and c < o * 1.06
    d = m.diagnostics()
    assert d["best_epoch"] == int(np.argmin(d["history"]["validation"])) + 1 and d["epochs_run"] <= 100


def test_networks_are_reproducible_for_a_seed_and_depend_only_on_their_training_rows():
    tr, te = _split("hetero", n=600, n_test=20, seed=6)
    a = nn.ProbabilisticNN(epochs=15, seed=5).fit(tr["X"], tr["y"]).predict(te["X"])
    b = nn.ProbabilisticNN(epochs=15, seed=5).fit(tr["X"], tr["y"]).predict(te["X"])
    assert np.array_equal(a.mu, b.mu) and np.array_equal(a.sigma, b.sigma)
    X2, y2 = tr["X"].copy(), tr["y"].copy()
    X2[400:], y2[400:] = np.random.default_rng(0).standard_normal((200, 3)), 5 * np.random.default_rng(1).standard_normal(200)
    c = nn.ProbabilisticNN(epochs=15, seed=5).fit(tr["X"][:400], tr["y"][:400]).predict(te["X"])
    d = nn.ProbabilisticNN(epochs=15, seed=5).fit(X2[:400], y2[:400]).predict(te["X"])
    assert np.array_equal(c.mu, d.mu)


def test_the_gaussian_pnn_recovers_a_known_mean_and_scale():
    tr, te = _split("hetero", seed=7)
    pred = nn.ProbabilisticNN("normal", epochs=120, seed=6).fit(tr["X"], tr["y"]).predict(te["X"])
    o = te["oracle"]
    assert np.corrcoef(pred.mu, o.mu)[0, 1] > 0.9 and np.corrcoef(np.log(pred.sigma), np.log(o.sigma))[0, 1] > 0.85
    assert (pred.crps(te["y"]).mean() - o.crps(te["y"]).mean()) / o.crps(te["y"]).mean() < 0.04
    assert abs(float(((te["y"] >= pred.interval(0.9)[0]) & (te["y"] <= pred.interval(0.9)[1])).mean()) - 0.9) < 0.04


def test_the_student_pnn_learns_the_tail_index_and_beats_the_gaussian_head_on_the_log_score():
    tr, te = _split("student", n=3500, seed=8)
    t = nn.ProbabilisticNN("student_t", epochs=150, seed=7).fit(tr["X"], tr["y"])
    assert isinstance(t.predict(te["X"][:3]), StudentT) and 2.5 < t.nu_ < 8.0, t.nu_              # truth 4; weakly identified, so the interval is wide
    g = nn.ProbabilisticNN("normal", epochs=150, seed=7).fit(tr["X"], tr["y"])
    assert (-t.predict(te["X"]).logpdf(te["y"])).mean() < (-g.predict(te["X"]).logpdf(te["y"])).mean() - 0.02


def test_monte_carlo_dropout_varies_and_a_net_without_dropout_refuses():
    tr, te = _split("hetero", n=800, n_test=30, seed=9)
    m = nn.ProbabilisticNN(epochs=20, dropout=0.2, seed=8).fit(tr["X"], tr["y"])
    mc = m.predict_mc(te["X"], n_draws=20, seed=1)
    assert mc["mu"].shape == (20, 30) and mc["mu"].std(axis=0).mean() > 1e-4
    assert np.array_equal(mc["mu"], m.predict_mc(te["X"], n_draws=20, seed=1)["mu"])
    with pytest.raises(ValueError):
        nn.ProbabilisticNN(epochs=5).fit(tr["X"], tr["y"]).predict_mc(te["X"])


@pytest.mark.parametrize("kw", [dict(n_components=0), dict(n_components=9), dict(hidden=()), dict(hidden=(1,)), dict(epochs=0), dict(lr=1.0), dict(batch_size=4), dict(min_scale=2.0), dict(validation_fraction=0.9)])
def test_invalid_settings_are_refused(kw):
    with pytest.raises(ValueError):
        nn.MixtureDensityNetwork(**kw)


def test_invalid_data_is_refused():
    with pytest.raises(ValueError):
        nn.MixtureDensityNetwork().fit(np.zeros((50, 2)), np.zeros(50))
    with pytest.raises(ValueError):
        nn.ProbabilisticNN("laplace")
    tr, _ = _split("hetero", n=300, n_test=20, seed=10)
    m = nn.ProbabilisticNN(epochs=3).fit(tr["X"], tr["y"])
    with pytest.raises(ValueError):
        m.predict(np.zeros((3, 5)))
