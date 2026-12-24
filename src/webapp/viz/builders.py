"""Visualisation builders (PHASE_II P31.1.01/03): each turns validated request parameters into the body of a viz spec by calling the platform's real library code.

Every builder is paired, in ``registry.py``, with an independent recomputation (``recompute.py``) that must reproduce each number of the payload without calling any function of this file or of
the library the builder uses. Presentation metadata (titles, labels, axis units, text) is written here; research numbers come only from calculations.

Builders:

``ou_paths``          sample paths of an Ornstein-Uhlenbeck process (``src.probability.ou.simulate_ou``) with the analytical mean and a mean +- k sd band from the exact transition law.
``normal_density``    a histogram density of simulated normal draws against the analytical bin-average density (differences of the normal CDF).
``normal_cdf``        the empirical CDF of simulated normal draws with its Dvoretzky-Kiefer-Wolfowitz band, against the analytical CDF.
``sequential_eprocess``  the log10 betting e-process (``src.validation.sequential.betting_e_process``) of a simulated bounded series, with the 1/alpha rejection threshold.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats

from ...probability.ou import simulate_ou
from ...utils.numeric import checked_counts
from ...validation import sequential as sq
from .spec import VizError

SEED_MAX = 2 ** 31 - 1
COUNTS = dict(positive=("steps", "n_paths", "n_display", "n", "bins"), non_negative=("seed",), whole=("steps", "n_paths", "n_display", "n", "bins", "seed"), error=VizError)


def _seed(seed) -> int:
    """A reproducible figure needs an explicit seed: an integer in [0, 2**63); None (fresh entropy), booleans, floats and lists are refused."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2 ** 63:
        raise VizError("seed must be an integer in [0, 2**63): a figure drawn from fresh entropy could not be reproduced")
    return int(seed)


def _f(a) -> list:
    return [float(v) for v in np.asarray(a, float).ravel()]


def _series(sid: str, name: str, role: str, origin: str, x, y, lo=None, hi=None) -> dict:
    return {"id": sid, "name": name, "role": role, "origin": origin, "x": _f(x), "y": _f(y), "lo": None if lo is None else _f(lo), "hi": None if hi is None else _f(hi)}


# ------------------------------------------------------------------------------------------------------------------------------------ OU sample paths
@checked_counts(**{**COUNTS, "positive": ("steps", "n_paths", "n_display")})
def ou_paths(*, x0: float, theta: float, mu: float, sigma: float, horizon: float, steps: int, n_paths: int, n_display: int, band_sd: float, seed: int) -> dict:
    seed = _seed(seed)
    if isinstance(horizon, bool) or not isinstance(horizon, (int, float)) or not math.isfinite(horizon) or horizon <= 0:
        raise VizError(f"horizon must be a finite positive number of years, got {horizon!r}")
    if n_display > 1000:
        raise VizError("at most 1000 paths can be drawn")
    n_display = min(n_display, n_paths)
    t = np.linspace(0.0, horizon, steps + 1)
    paths = simulate_ou(x0, theta, mu, sigma, horizon, steps, n_paths, seed=seed)
    mean = mu + (x0 - mu) * np.exp(-theta * t)
    sd = sigma * np.sqrt((1.0 - np.exp(-2.0 * theta * t)) / (2.0 * theta))
    emp_mean = paths.mean(axis=0)
    inside = np.abs(paths[:, -1] - mean[-1]) <= band_sd * sd[-1]
    z = np.abs(emp_mean[1:] - mean[1:]) / (sd[1:] / math.sqrt(n_paths))
    series = [_series(f"path_{i + 1}", f"path {i + 1}", "simulated_path", "synthetic_simulation", t, paths[i]) for i in range(n_display)]
    series.append(_series("empirical_mean", f"empirical mean of {n_paths} paths", "simulated_aggregate", "synthetic_simulation", t, emp_mean))
    series.append(_series("analytical_mean", f"analytical mean +- {band_sd:g} sd", "analytical", "analytical", t, mean, mean - band_sd * sd, mean + band_sd * sd))
    level = math.erf(band_sd / math.sqrt(2.0))
    return {
        "title": "Ornstein-Uhlenbeck sample paths against the analytical mean and band", "subtitle": f"dX = theta (mu - X) dt + sigma dW, exact transition law, {n_paths} paths, seed {seed}",
        "method_key": "probability.ou.simulate_ou", "seed": seed, "dataset_id": None, "data_as_of": None, "data_source": "simulator", "origin_class": "synthetic_simulation",
        "axes": {"x": {"label": "time", "unit": "years", "scale": "linear"}, "y": {"label": "X(t)", "unit": "level of the process", "scale": "linear"}},
        "series": series,
        "transforms": [{"target": "path_1", "op": "downsample_display", "detail": f"the first {n_display} of {n_paths} simulated paths are drawn; every statistic uses all {n_paths}"},
                       {"target": "empirical_mean", "op": "mean_over_paths", "detail": f"arithmetic mean over all {n_paths} paths at each time"},
                       {"target": "analytical_mean", "op": "analytical_formula", "detail": "mean = mu + (x0 - mu) exp(-theta t); sd = sigma sqrt((1 - exp(-2 theta t)) / (2 theta))"}],
        "uncertainty": [{"target": "analytical_mean", "type": "analytical_band", "level": level, "method": f"Gaussian marginal law: mean +- {band_sd:g} sd of X(t) given X(0) = x0", "note": "a pointwise band for one path, not a simultaneous band for the whole path"}],
        "statistics": [
            {"key": "terminal_mean_analytical", "label": "mean at the horizon (analytical)", "value": float(mean[-1]), "unit": "level"},
            {"key": "terminal_mean_empirical", "label": "mean at the horizon (simulated)", "value": float(emp_mean[-1]), "unit": "level"},
            {"key": "terminal_sd_analytical", "label": "standard deviation at the horizon (analytical)", "value": float(sd[-1]), "unit": "level"},
            {"key": "terminal_sd_empirical", "label": "standard deviation at the horizon (simulated, ddof 1)", "value": float(paths[:, -1].std(ddof=1)) if n_paths > 1 else None, "unit": "level"},
            {"key": "band_coverage_nominal", "label": "nominal coverage of the band at the horizon", "value": float(level), "unit": "share"},
            {"key": "band_coverage_empirical", "label": "share of simulated paths inside the band at the horizon", "value": float(inside.mean()), "unit": "share"},
            {"key": "max_mean_error_in_se", "label": "largest |simulated mean - analytical mean| in standard errors", "value": float(z.max()), "unit": "standard errors"}],
        "annotations": [],
        "assumptions": ["The process is Ornstein-Uhlenbeck with constant theta > 0, mu and sigma > 0, started at x0.", "Each step is drawn from the exact Gaussian transition law, so the simulated grid values carry no discretisation error.",
                        "The pseudo-random draws are numpy PCG64 normals seeded with the seed shown."],
        "caveats": ["Synthetic simulation: a demonstration of the mathematics, not market data and not evidence about any market.", "The band is pointwise; a whole path leaves it more often than the nominal share."],
        "parameters": {"x0": x0, "theta": theta, "mu": mu, "sigma": sigma, "horizon": horizon, "steps": steps, "n_paths": n_paths, "n_display": n_display, "band_sd": band_sd, "seed": seed}}


# ------------------------------------------------------------------------------------------------------------------------------------ normal density and CDF
@checked_counts(**{**COUNTS, "positive": ("n", "bins")})
def normal_density(*, mu: float, sigma: float, n: int, bins: int, seed: int) -> dict:
    seed = _seed(seed)
    sample = mu + sigma * np.random.default_rng(seed).standard_normal(n)
    edges = np.linspace(mu - 4.0 * sigma, mu + 4.0 * sigma, bins + 1)
    counts, _ = np.histogram(sample, bins=edges)
    width = edges[1] - edges[0]
    centers = 0.5 * (edges[:-1] + edges[1:])
    emp = counts / (n * width)
    prob = np.diff(stats.norm.cdf(edges, loc=mu, scale=sigma))
    ana = prob / width
    emp_prob = counts / n
    return {
        "title": "Histogram density of normal draws against the analytical density", "subtitle": f"{n} draws from N(mu, sigma^2), {bins} bins over mu +- 4 sigma, seed {seed}",
        "method_key": "scipy.stats.norm.cdf (analytical) and numpy.histogram (simulated)", "seed": seed, "dataset_id": None, "data_as_of": None, "data_source": "simulator", "origin_class": "synthetic_simulation",
        "axes": {"x": {"label": "value", "unit": "units of the variable", "scale": "linear"}, "y": {"label": "density", "unit": "per unit of the variable", "scale": "linear"}},
        "series": [_series("histogram_density", "simulated histogram density", "simulated_aggregate", "synthetic_simulation", centers, emp),
                   _series("analytical_density", "analytical bin-average density", "analytical", "analytical", centers, ana)],
        "transforms": [{"target": "histogram_density", "op": "histogram_density", "detail": "count / (n * bin width), plotted at the bin centre; draws outside mu +- 4 sigma are counted in n but in no bin"},
                       {"target": "analytical_density", "op": "analytical_formula", "detail": "(Phi(b) - Phi(a)) / (b - a) for each bin [a, b], with Phi the normal CDF"}],
        "uncertainty": [],
        "statistics": [{"key": "sample_mean", "label": "sample mean", "value": float(sample.mean()), "unit": "units of the variable"},
                       {"key": "sample_sd", "label": "sample standard deviation (ddof 1)", "value": float(sample.std(ddof=1)) if n > 1 else None, "unit": "units of the variable"},
                       {"key": "total_variation_bins", "label": "total variation distance between the binned sample and the analytical bin probabilities", "value": float(0.5 * np.abs(emp_prob - prob).sum()), "unit": "share"},
                       {"key": "share_outside_range", "label": "share of draws outside mu +- 4 sigma", "value": float(1.0 - counts.sum() / n), "unit": "share"}],
        "annotations": [],
        "assumptions": ["The draws are independent normal variates with the stated mean and standard deviation.", "The analytical comparator is the exact probability of each bin divided by the bin width, not the density at the bin centre."],
        "caveats": ["Synthetic simulation: the sampling error of the histogram is visible, no interval is drawn around it."],
        "parameters": {"mu": mu, "sigma": sigma, "n": n, "bins": bins, "seed": seed}}


@checked_counts(**{**COUNTS, "positive": ("n", "bins")})
def normal_cdf(*, mu: float, sigma: float, n: int, bins: int, seed: int) -> dict:
    seed = _seed(seed)
    sample = np.sort(mu + sigma * np.random.default_rng(seed).standard_normal(n))
    grid = np.linspace(mu - 4.0 * sigma, mu + 4.0 * sigma, bins + 1)
    ecdf = np.searchsorted(sample, grid, side="right") / n
    ana = stats.norm.cdf(grid, loc=mu, scale=sigma)
    eps = math.sqrt(math.log(2.0 / 0.05) / (2.0 * n))
    at = stats.norm.cdf(sample, loc=mu, scale=sigma)
    i = np.arange(1, n + 1)
    ks = float(max((i / n - at).max(), (at - (i - 1) / n).max()))
    return {
        "title": "Empirical CDF of normal draws against the analytical CDF", "subtitle": f"{n} draws from N(mu, sigma^2), evaluated on {bins + 1} points over mu +- 4 sigma, seed {seed}",
        "method_key": "scipy.stats.norm.cdf (analytical) and the empirical distribution function (simulated)", "seed": seed, "dataset_id": None, "data_as_of": None, "data_source": "simulator", "origin_class": "synthetic_simulation",
        "axes": {"x": {"label": "value", "unit": "units of the variable", "scale": "linear"}, "y": {"label": "cumulative probability", "unit": "probability", "scale": "linear"}},
        "series": [_series("empirical_cdf", "empirical CDF", "simulated_aggregate", "synthetic_simulation", grid, ecdf, np.clip(ecdf - eps, 0.0, 1.0), np.clip(ecdf + eps, 0.0, 1.0)),
                   _series("analytical_cdf", "analytical CDF", "analytical", "analytical", grid, ana)],
        "transforms": [{"target": "empirical_cdf", "op": "empirical_cdf", "detail": "share of the sorted sample at or below each grid point"},
                       {"target": "analytical_cdf", "op": "analytical_formula", "detail": "Phi((x - mu) / sigma)"}],
        "uncertainty": [{"target": "empirical_cdf", "type": "confidence", "level": 0.95, "method": "Dvoretzky-Kiefer-Wolfowitz band with Massart's constant: +- sqrt(ln(2 / 0.05) / (2 n)), simultaneous over x", "note": "distribution-free and conservative"}],
        "statistics": [{"key": "ks_statistic", "label": "Kolmogorov-Smirnov distance to the analytical CDF (exact, at the sample points)", "value": ks, "unit": "probability"},
                       {"key": "dkw_epsilon", "label": "half-width of the 95% DKW band", "value": float(eps), "unit": "probability"}],
        "annotations": [],
        "assumptions": ["The draws are independent normal variates with the stated mean and standard deviation.", "The 95% band holds for the whole distribution function at once (DKW inequality) and only for independent draws."],
        "caveats": ["Synthetic simulation: the band describes this sample's sampling error, not any market."],
        "parameters": {"mu": mu, "sigma": sigma, "n": n, "bins": bins, "seed": seed}}


# ------------------------------------------------------------------------------------------------------------------------------------ sequential evidence
@checked_counts(**{**COUNTS, "positive": ("n",)})
def sequential_eprocess(*, n: int, true_mean: float, sd: float, bound: float, alpha: float, seed: int) -> dict:
    seed = _seed(seed)
    x = np.clip(true_mean + sd * np.random.default_rng(seed).standard_normal(n), -bound, bound)
    ep = sq.betting_e_process(x, 0.0, -bound, bound, side="greater", bet="agrapa", cap=0.75)
    y = ep.log_e / math.log(10.0)
    threshold = math.log10(1.0 / alpha)
    hit = np.nonzero(y >= threshold)[0]
    return {
        "title": "Sequential evidence: log10 e-process of a simulated bounded series", "subtitle": f"betting e-process against 'mean <= 0', {n} simulated observations with true mean {true_mean:g}, seed {seed}",
        "method_key": "validation.sequential.betting_e_process", "seed": seed, "dataset_id": None, "data_as_of": None, "data_source": "simulator", "origin_class": "synthetic_simulation",
        "axes": {"x": {"label": "observation number", "unit": "count", "scale": "linear"}, "y": {"label": "log10 of the e-process", "unit": "log10 of capital", "scale": "linear"}},
        "series": [_series("log10_e_process", "log10 e-process", "estimate", "synthetic_simulation", np.arange(1, n + 1), y)],
        "transforms": [{"target": "log10_e_process", "op": "cumulative_log_capital", "detail": "capital K_t = prod (1 + lambda_i (x_i - m)) with the predictable aGRAPA bet lambda_i, shown as log10 K_t"}],
        "uncertainty": [],
        "statistics": [{"key": "final_log10_e", "label": "log10 e-process after the last observation", "value": float(y[-1]), "unit": "log10 of capital"},
                       {"key": "max_log10_e", "label": "largest log10 e-process reached", "value": float(y.max()), "unit": "log10 of capital"},
                       {"key": "threshold_log10", "label": "rejection threshold log10(1/alpha)", "value": float(threshold), "unit": "log10 of capital"},
                       {"key": "first_crossing", "label": "first observation at which the threshold is reached", "value": float(hit[0] + 1) if len(hit) else None, "unit": "observation number"},
                       {"key": "share_clipped", "label": "share of observations at a bound", "value": float(np.mean(np.abs(x) >= bound)), "unit": "share"}],
        "annotations": [{"kind": "hline", "value": float(threshold), "label": f"reject at alpha = {alpha:g}: log10(1/alpha)"}],
        "assumptions": ["Observations lie in [-bound, bound] (the simulation clips them), declared before the data.", "The null is a conditional mean of at most 0; under it the capital is a non-negative supermartingale, so the e-process crosses 1/alpha with probability at most alpha, however often it is inspected.",
                        "The bet is predictable (it uses past observations only)."],
        "caveats": ["The data are simulated with the true mean shown: the chart illustrates the method, it is not evidence about any strategy.", "Anytime-validity belongs to the e-process under its null; the crossing time of a simulated alternative is one draw."],
        "parameters": {"n": n, "true_mean": true_mean, "sd": sd, "bound": bound, "alpha": alpha, "seed": seed}}
