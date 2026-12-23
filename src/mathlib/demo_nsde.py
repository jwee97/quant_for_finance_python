"""Demonstration of the neural SDE (MASTER_SPEC 17.1): drift and diffusion networks fitted by Euler maximum likelihood to generated Ornstein-Uhlenbeck or geometric Brownian motion paths (or your own series)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from . import neuralsde as ns
from .registry import check, integer, line, method, num, select, series, table


# Dependency inversion: mathlib sits below the benchmark policy registry, so it cannot import it. The higher layer that serves research use (src/webapp/mathlib_api.py) installs the resolver
# (``benchmarks.policy.research_mode``: formal/exploratory, with the operator floor QUANT_BENCHMARK_GATE=enforce). Without one, a fit to the user's own series is refused (fail closed).
ResearchModeResolver = Callable[[dict], str]
_research_mode_resolver: ResearchModeResolver | None = None


def set_research_mode_resolver(resolver: ResearchModeResolver | None) -> None:
    global _research_mode_resolver
    _research_mode_resolver = resolver


@method("calculus", "neural_sde", "Neural SDE (Euler maximum likelihood)", "Small drift and diffusion networks fitted to discretely observed paths of a known SDE (Ornstein-Uhlenbeck or geometric Brownian motion), compared with the true coefficients, and a simulation of the learned SDE against the exact moments; or fitted to your own series.",
        [select("model", "True SDE", [("ou", "Ornstein-Uhlenbeck dX = kappa (theta - X) dt + sigma dW"), ("gbm", "Geometric Brownian motion dX = mu X dt + sigma X dW")]), num("kappa", "OU mean reversion kappa (or GBM drift mu)", 2.0, 0.1, 5.0), num("theta", "OU long-run level theta", 0.5, -1.0, 2.0),
         num("sigma", "Volatility sigma", 0.6, 0.05, 1.0), integer("paths", "Paths", 4, 1, 20), integer("steps", "Steps per path", 2000, 200, 4000), num("dt", "Step size", 0.1, 0.005, 0.5), integer("epochs", "Training epochs", 300, 50, 500), integer("hidden", "Hidden units", 16, 4, 24),
         integer("seed", "Seed", 0, 0, 10 ** 6), series("x", "Your series (one path, regularly spaced; replaces the simulation)", max_len=20000),
         select("research_mode", "Research mode for YOUR series", [("formal", "formal (refused: the neural SDE has no benchmark runner yet)"), ("exploratory", "exploratory: UNVALIDATED output")], "formal",
                "Generated paths with a known truth are a library demonstration and need no certificate. A fit to your own series is research use: benchmark policy sde.neural is defined but its runner (classical calibrated SDEs on held-out paths) is not implemented, so only the explicit exploratory mode runs it, and its output is labelled unvalidated.")],
        ["Euler quasi-likelihood: the networks maximise the Gaussian transition likelihood of the observed steps. It is consistent for a smooth time-homogeneous diffusion as dt -> 0; the diffusion is pinned down by the number of steps, but the drift only by the total observed time (kappa dt steps cannot reveal a weak drift in a short record): a flat or noisy drift estimate is the honest answer for a short sample.",
         "Not the GAN training of Kidger et al. (2021): there is no latent state, no jumps and no discriminator. Real return series are not time-homogeneous diffusions on a regular grid; the fit describes the sample only.", "Generated data: the true coefficients are known, which is what makes the fit checkable."],
        ["kidger2021"], "S17.1.05")
def neural_sde(p):
    if not ns.HAS_TORCH:
        raise ValueError("PyTorch is not installed: the neural SDE is unavailable")
    if p["paths"] * (p["steps"] + 1) > 80100:
        raise ValueError("at most 80000 observations (paths x steps)")
    if (len(p["x"]) if p["x"] else p["paths"] * p["steps"]) * p["epochs"] > 8_000_000:
        raise ValueError("transitions x epochs is limited to 8 million so that the fit answers in about ten seconds: reduce the paths, steps or epochs")
    mode = "formal"
    if p["x"]:
        if _research_mode_resolver is None:
            raise ValueError("benchmark policy sde.neural: no research-mode resolver is installed, so a fit to your own series cannot be gated and is refused (the benchmark policy registry is wired in by the web API layer)")
        mode = _research_mode_resolver({"research_mode": p["research_mode"]})
    if p["x"] and mode != "exploratory":
        raise ValueError("benchmark policy sde.neural: a neural SDE fitted to your own series is a research use, and its benchmark runner (classical calibrated SDEs: GBM and OU maximum likelihood, scored on held-out paths) is NOT implemented, so a formal run cannot be benchmarked. "
                         "Choose research_mode 'exploratory' for an explicitly UNVALIDATED fit (the output carries validation_status 'unvalidated' and is not eligible for promotion or downstream strategy use)")
    if p["x"]:
        P = np.array(p["x"])[None, :]
        if len(P[0]) < 200:
            raise ValueError("supply at least 200 observations")
        m = ns.fit_neural_sde(P, p["dt"], p["hidden"], p["epochs"], seed=p["seed"])
        g = np.linspace(*m["x_range"], 9)
        return {"summary": [{"label": "Transitions", "value": m["n_transitions"]}, {"label": "Final training loss", "value": m["loss"][-1]}], "tables": [table("Fitted coefficients", ["x", "drift", "diffusion"], [[float(a), float(b), float(c)] for a, b, c in zip(g, m["drift"](g), m["diffusion"](g))])],
                "charts": [line("Training loss", range(len(m["loss"])), {"loss": m["loss"]}, "epoch", "negative log likelihood")], "checks": [], "source": "user_file",
                "validation_status": "unvalidated", "benchmark_policy": "sde.neural: runner not implemented; exploratory research mode: UNVALIDATED, not eligible for promotion or downstream strategy use"}
    kappa, theta, sg = p["kappa"], p["theta"], p["sigma"]
    if p["model"] == "ou":
        drift_t, diff_t = (lambda x: kappa * (theta - x)), (lambda x: sg + 0 * x)
        x0 = theta
    else:
        drift_t, diff_t = (lambda x: kappa * 0.1 * x), (lambda x: sg * x)
        x0 = 1.0
    if p["model"] == "gbm":                                                                   # many short paths from X(0) = 1: a long geometric path drifts to 0 or infinity and leaves the region where the networks can be fitted
        steps_s = max(20, min(p["steps"], int(3.0 / p["dt"])))
        n_paths = max(p["paths"], p["paths"] * p["steps"] // steps_s)
        T = steps_s * p["dt"]
        P = np.clip(ns.simulate_sde(drift_t, diff_t, x0, T, steps_s, n_paths, p["seed"] + 1), 1e-6, None)
    else:
        T = p["steps"] * p["dt"]
        P = ns.simulate_sde(drift_t, diff_t, x0, T, p["steps"], p["paths"], p["seed"] + 1)
    m = ns.fit_neural_sde(P, p["dt"], p["hidden"], p["epochs"], seed=p["seed"])
    g = np.quantile(P[:, :-1], np.linspace(0.05, 0.95, 9))
    rows = [[float(a), float(drift_t(a)), float(b), float(diff_t(a)), float(c)] for a, b, c in zip(g, m["drift"](g), m["diffusion"](g))]
    horizon = min(1.0, T / 4)
    sim = ns.simulate_sde(m["drift"], m["diffusion"], float(P[0, 0]), horizon, 100, 3000, p["seed"] + 2)
    ref = ns.simulate_sde(drift_t, diff_t, float(P[0, 0]), horizon, 400, 3000, p["seed"] + 3)
    out = {"summary": [{"label": "Transitions used", "value": m["n_transitions"]}, {"label": "Final training loss", "value": m["loss"][-1]}, {"label": "Mean of X(T): learned / true", "value": f"{sim[:, -1].mean():.4f} / {ref[:, -1].mean():.4f}"},
                       {"label": "Variance of X(T): learned / true", "value": f"{sim[:, -1].var():.4f} / {ref[:, -1].var():.4f}"}],
           "tables": [table("Coefficients on the visited range (5th to 95th percentile of the data)", ["x", "True drift", "Learned drift", "True diffusion", "Learned diffusion"], rows)],
           "charts": [line("Drift: true and learned", g, {"true": [r[1] for r in rows], "learned": [r[2] for r in rows]}, "x", "drift"), line("Diffusion: true and learned", g, {"true": [r[3] for r in rows], "learned": [r[4] for r in rows]}, "x", "diffusion")],
           "checks": [check("Diffusion: largest relative error on the visited range", 0.0, float(max(abs(r[4] / r[3] - 1) for r in rows)), 0.25)], "source": "simulated",
           "validation_status": "unvalidated", "benchmark_policy": "sde.neural: library demonstration on generated paths with a known truth (tier 1, no certificate); it validates nothing about a market"}
    if p["model"] == "ou":
        out["checks"].append(check("Drift: largest absolute error on the visited range", 0.0, float(max(abs(r[2] - r[1]) for r in rows)), 0.3 + 2 * kappa * 0.1 / np.sqrt(max(T / 100, 1.0))))
    else:
        out["notes"] = ["For the geometric Brownian motion the drift mu X is weakly identified from a short record (its error does not shrink with the number of steps), so only the diffusion is checked."]
    return out
