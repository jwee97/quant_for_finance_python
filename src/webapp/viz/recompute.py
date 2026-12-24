"""Independent recomputation of every research number a viz builder puts in a payload (PHASE_II P31.1.03, layer 1 of the genuine-calculation proof).

Each function takes the NORMALISED request parameters and returns ``{"series": {id: {"x", "y", ["lo", "hi"]}}, "statistics": {key: value}, "annotations": [value, ...]}`` using only the
standard library (``math``) and ``numpy``'s generator (the seed protocol: one ``standard_normal`` call of a stated shape). It must not import ``builders``, ``src.probability``,
``src.validation`` or ``scipy``: a guard test parses this file's imports. The formulas are written out again here, in a different form where one exists (a Python recursion instead of a linear
filter, ``math.erf`` instead of ``scipy.stats.norm``, a scalar loop for the betting capital), so a bug in the builder's code path does not reproduce here.
"""

from __future__ import annotations

import math

import numpy as np


def _sem(p: dict, axes: dict, series: dict, uncertainty: dict, annotation_labels: list, units: dict, text: dict) -> dict:
    """The labels a reader relies on, written out again (they are claims about the numbers: units, roles, what a band means, which seed and parameters were used), and the free text that names them:
    the title, subtitle, legend names, statistic labels, annotation kinds, method key, the uncertainty method and note, the transform details, the assumptions and the caveats. Each is stated
    here from the parameters, in its own words, not read back from the builder."""
    return {"axes": axes, "series_origin_role": series, "uncertainty_type": uncertainty, "annotation_labels": annotation_labels, "statistic_units": units, "seed": p["seed"], "parameters": dict(p), "text": text}


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


# ------------------------------------------------------------------------------------------------------------------------------------ OU
def ou_paths(p: dict) -> dict:
    theta, mu, sigma, x0, horizon, steps, n_paths, k = p["theta"], p["mu"], p["sigma"], p["x0"], p["horizon"], p["steps"], p["n_paths"], p["band_sd"]
    n_display = min(p["n_display"], n_paths)
    dt = horizon / steps
    t = [horizon * i / steps for i in range(steps + 1)]
    phi = math.exp(-theta * dt)
    step_sd = sigma * math.sqrt((1.0 - phi * phi) / (2.0 * theta))
    z = np.random.default_rng(p["seed"]).standard_normal((n_paths, steps))
    paths = np.empty((n_paths, steps + 1))
    paths[:, 0] = x0
    for j in range(steps):                                                                    # y_{j+1} = mu + phi (y_j - mu) + step_sd z_j: the exact transition, one step at a time
        paths[:, j + 1] = mu + phi * (paths[:, j] - mu) + step_sd * z[:, j]
    mean = [mu + (x0 - mu) * math.exp(-theta * s) for s in t]
    sd = [sigma * math.sqrt((1.0 - math.exp(-2.0 * theta * s)) / (2.0 * theta)) for s in t]
    series = {f"path_{i + 1}": {"x": t, "y": paths[i].tolist()} for i in range(n_display)}
    emp = [float(sum(paths[:, j])) / n_paths for j in range(steps + 1)]
    series["empirical_mean"] = {"x": t, "y": emp}
    series["analytical_mean"] = {"x": t, "y": mean, "lo": [m - k * s for m, s in zip(mean, sd)], "hi": [m + k * s for m, s in zip(mean, sd)]}
    term = paths[:, -1]
    nominal = math.erf(k / math.sqrt(2.0))
    zs = [abs(emp[j] - mean[j]) / (sd[j] / math.sqrt(n_paths)) for j in range(1, steps + 1)]
    m_emp = float(sum(term)) / n_paths
    var = sum((v - m_emp) ** 2 for v in term.tolist()) / (n_paths - 1) if n_paths > 1 else None
    inside = sum(1 for v in term.tolist() if abs(v - mean[-1]) <= k * sd[-1]) / n_paths
    stats = {"terminal_mean_analytical": mean[-1], "terminal_mean_empirical": emp[-1], "terminal_sd_analytical": sd[-1], "terminal_sd_empirical": None if var is None else math.sqrt(var),
             "band_coverage_nominal": nominal, "band_coverage_empirical": inside, "max_mean_error_in_se": max(zs)}
    sem = _sem(p, {"x": ("time", "years", "linear"), "y": ("X(t)", "level of the process", "linear")},
               {**{f"path_{i + 1}": ("synthetic_simulation", "simulated_path") for i in range(n_display)}, "empirical_mean": ("synthetic_simulation", "simulated_aggregate"), "analytical_mean": ("analytical", "analytical")},
               {"analytical_mean": "analytical_band"}, [], {"terminal_mean_analytical": "level", "terminal_mean_empirical": "level", "terminal_sd_analytical": "level", "terminal_sd_empirical": "level",
                                                          "band_coverage_nominal": "share", "band_coverage_empirical": "share", "max_mean_error_in_se": "standard errors"},
               {"title": "Ornstein-Uhlenbeck sample paths against the analytical mean and band", "subtitle": f"dX = theta (mu - X) dt + sigma dW, exact transition law, {n_paths} paths, seed {p['seed']}",
                "method_key": "probability.ou.simulate_ou", "data_source": "simulator", "origin_class": "synthetic_simulation",
                "series_names": {**{f"path_{i + 1}": f"path {i + 1}" for i in range(n_display)}, "empirical_mean": f"empirical mean of {n_paths} paths", "analytical_mean": f"analytical mean +- {k:g} sd"},
                "statistic_labels": {"terminal_mean_analytical": "mean at the horizon (analytical)", "terminal_mean_empirical": "mean at the horizon (simulated)", "terminal_sd_analytical": "standard deviation at the horizon (analytical)",
                                     "terminal_sd_empirical": "standard deviation at the horizon (simulated, ddof 1)", "band_coverage_nominal": "nominal coverage of the band at the horizon",
                                     "band_coverage_empirical": "share of simulated paths inside the band at the horizon", "max_mean_error_in_se": "largest |simulated mean - analytical mean| in standard errors"},
                "annotation_kinds": [],
                "uncertainty_text": {"analytical_mean": (f"Gaussian marginal law: mean +- {k:g} sd of X(t) given X(0) = x0", "a pointwise band for one path, not a simultaneous band for the whole path")},
                "transforms": [("path_1", "downsample_display", f"the first {n_display} of {n_paths} simulated paths are drawn; every statistic uses all {n_paths}"), ("empirical_mean", "mean_over_paths", f"arithmetic mean over all {n_paths} paths at each time"),
                               ("analytical_mean", "analytical_formula", "mean = mu + (x0 - mu) exp(-theta t); sd = sigma sqrt((1 - exp(-2 theta t)) / (2 theta))")],
                "assumptions": ["The process is Ornstein-Uhlenbeck with constant theta > 0, mu and sigma > 0, started at x0.", "Each step is drawn from the exact Gaussian transition law, so the simulated grid values carry no discretisation error.",
                                "The pseudo-random draws are numpy PCG64 normals seeded with the seed shown."],
                "caveats": ["Synthetic simulation: a demonstration of the mathematics, not market data and not evidence about any market.", "The band is pointwise; a whole path leaves it more often than the nominal share."]})
    return {"series": series, "statistics": stats, "annotations": [], "levels": {"analytical_mean": nominal}, "semantics": sem}


# ------------------------------------------------------------------------------------------------------------------------------------ normal density and CDF
def normal_density(p: dict) -> dict:
    mu, sigma, n, bins = p["mu"], p["sigma"], p["n"], p["bins"]
    sample = (mu + sigma * np.random.default_rng(p["seed"]).standard_normal(n)).tolist()
    lo, hi = mu - 4.0 * sigma, mu + 4.0 * sigma
    edges = [lo + (hi - lo) * i / bins for i in range(bins + 1)]
    edges[-1] = hi
    counts = [0] * bins
    for v in sample:                                                                          # half-open bins [a, b), the last one closed, as the library convention says
        if v < edges[0] or v > edges[-1]:
            continue
        j = bins - 1 if v == edges[-1] else max(0, min(bins - 1, int((v - edges[0]) / (edges[1] - edges[0]))))
        while j > 0 and v < edges[j]:
            j -= 1
        while j < bins - 1 and v >= edges[j + 1]:
            j += 1
        counts[j] += 1
    width = edges[1] - edges[0]
    centers = [0.5 * (edges[j] + edges[j + 1]) for j in range(bins)]
    emp = [c / (n * width) for c in counts]
    prob = [_phi((edges[j + 1] - mu) / sigma) - _phi((edges[j] - mu) / sigma) for j in range(bins)]
    m = sum(sample) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in sample) / (n - 1)) if n > 1 else None
    stats = {"sample_mean": m, "sample_sd": sd, "total_variation_bins": 0.5 * sum(abs(c / n - q) for c, q in zip(counts, prob)), "share_outside_range": 1.0 - sum(counts) / n}
    sem = _sem(p, {"x": ("value", "units of the variable", "linear"), "y": ("density", "per unit of the variable", "linear")},
               {"histogram_density": ("synthetic_simulation", "simulated_aggregate"), "analytical_density": ("analytical", "analytical")}, {}, [],
               {"sample_mean": "units of the variable", "sample_sd": "units of the variable", "total_variation_bins": "share", "share_outside_range": "share"},
               {"title": "Histogram density of normal draws against the analytical density", "subtitle": f"{n} draws from N(mu, sigma^2), {bins} bins over mu +- 4 sigma, seed {p['seed']}",
                "method_key": "scipy.stats.norm.cdf (analytical) and numpy.histogram (simulated)", "data_source": "simulator", "origin_class": "synthetic_simulation",
                "series_names": {"histogram_density": "simulated histogram density", "analytical_density": "analytical bin-average density"},
                "statistic_labels": {"sample_mean": "sample mean", "sample_sd": "sample standard deviation (ddof 1)", "total_variation_bins": "total variation distance between the binned sample and the analytical bin probabilities",
                                     "share_outside_range": "share of draws outside mu +- 4 sigma"},
                "annotation_kinds": [], "uncertainty_text": {},
                "transforms": [("histogram_density", "histogram_density", "count / (n * bin width), plotted at the bin centre; draws outside mu +- 4 sigma are counted in n but in no bin"),
                               ("analytical_density", "analytical_formula", "(Phi(b) - Phi(a)) / (b - a) for each bin [a, b], with Phi the normal CDF")],
                "assumptions": ["The draws are independent normal variates with the stated mean and standard deviation.", "The analytical comparator is the exact probability of each bin divided by the bin width, not the density at the bin centre."],
                "caveats": ["Synthetic simulation: the sampling error of the histogram is visible, no interval is drawn around it."]})
    return {"series": {"histogram_density": {"x": centers, "y": emp}, "analytical_density": {"x": centers, "y": [q / width for q in prob]}}, "statistics": stats, "annotations": [], "semantics": sem}


def normal_cdf(p: dict) -> dict:
    mu, sigma, n, bins = p["mu"], p["sigma"], p["n"], p["bins"]
    sample = sorted((mu + sigma * np.random.default_rng(p["seed"]).standard_normal(n)).tolist())
    lo, hi = mu - 4.0 * sigma, mu + 4.0 * sigma
    grid = [lo + (hi - lo) * i / bins for i in range(bins + 1)]
    grid[-1] = hi
    ecdf, j = [], 0
    for g in grid:                                                                            # two-pointer merge: the number of sample points <= g
        while j < n and sample[j] <= g:
            j += 1
        ecdf.append(j / n)
    eps = math.sqrt(math.log(2.0 / 0.05) / (2.0 * n))
    ks = 0.0
    for i, v in enumerate(sample):
        f = _phi((v - mu) / sigma)
        ks = max(ks, (i + 1) / n - f, f - i / n)
    series = {"empirical_cdf": {"x": grid, "y": ecdf, "lo": [max(0.0, e - eps) for e in ecdf], "hi": [min(1.0, e + eps) for e in ecdf]},
              "analytical_cdf": {"x": grid, "y": [_phi((g - mu) / sigma) for g in grid]}}
    sem = _sem(p, {"x": ("value", "units of the variable", "linear"), "y": ("cumulative probability", "probability", "linear")},
               {"empirical_cdf": ("synthetic_simulation", "simulated_aggregate"), "analytical_cdf": ("analytical", "analytical")}, {"empirical_cdf": "confidence"}, [], {"ks_statistic": "probability", "dkw_epsilon": "probability"},
               {"title": "Empirical CDF of normal draws against the analytical CDF", "subtitle": f"{n} draws from N(mu, sigma^2), evaluated on {bins + 1} points over mu +- 4 sigma, seed {p['seed']}",
                "method_key": "scipy.stats.norm.cdf (analytical) and the empirical distribution function (simulated)", "data_source": "simulator", "origin_class": "synthetic_simulation",
                "series_names": {"empirical_cdf": "empirical CDF", "analytical_cdf": "analytical CDF"},
                "statistic_labels": {"ks_statistic": "Kolmogorov-Smirnov distance to the analytical CDF (exact, at the sample points)", "dkw_epsilon": "half-width of the 95% DKW band"},
                "annotation_kinds": [],
                "uncertainty_text": {"empirical_cdf": ("Dvoretzky-Kiefer-Wolfowitz band with Massart's constant: +- sqrt(ln(2 / 0.05) / (2 n)), simultaneous over x", "distribution-free and conservative")},
                "transforms": [("empirical_cdf", "empirical_cdf", "share of the sorted sample at or below each grid point"), ("analytical_cdf", "analytical_formula", "Phi((x - mu) / sigma)")],
                "assumptions": ["The draws are independent normal variates with the stated mean and standard deviation.", "The 95% band holds for the whole distribution function at once (DKW inequality) and only for independent draws."],
                "caveats": ["Synthetic simulation: the band describes this sample's sampling error, not any market."]})
    return {"series": series, "statistics": {"ks_statistic": ks, "dkw_epsilon": eps}, "annotations": [], "levels": {"empirical_cdf": 0.95}, "semantics": sem}


# ------------------------------------------------------------------------------------------------------------------------------------ sequential e-process
def sequential_eprocess(p: dict) -> dict:
    n, b, alpha = p["n"], p["bound"], p["alpha"]
    z = np.random.default_rng(p["seed"]).standard_normal(n).tolist()
    xs = [min(b, max(-b, p["true_mean"] + p["sd"] * v)) for v in z]
    m = (0.0 - (-b)) / (2.0 * b)                                                              # the null mean 0 on the unit scale
    log_k, run, acc, ys = 0.0, 0.0, 0.0, []
    mu_prev, var_prev = 0.5, 0.25                                                             # the bet at step t uses x_1..x_{t-1} only, shrunk towards 1/2 and 1/4
    for t, x in enumerate(xs, start=1):
        u = (x + b) / (2.0 * b)
        lam = (mu_prev - m) / (var_prev + (mu_prev - m) ** 2)
        lam = min(max(lam, 0.0), 0.75 / m)
        log_k += math.log(1.0 + lam * (u - m))
        ys.append(log_k / math.log(10.0))
        run += u
        mu_t = (0.5 + run) / (t + 1.0)
        acc += (u - mu_t) ** 2
        mu_prev, var_prev = mu_t, (0.25 + acc) / (t + 1.0)
    thr = math.log10(1.0 / alpha)
    first = next((i + 1 for i, v in enumerate(ys) if v >= thr), None)
    stats = {"final_log10_e": ys[-1], "max_log10_e": max(ys), "threshold_log10": thr, "first_crossing": None if first is None else float(first), "share_clipped": sum(1 for x in xs if abs(x) >= b) / n}
    sem = _sem(p, {"x": ("observation number", "count", "linear"), "y": ("log10 of the e-process", "log10 of capital", "linear")}, {"log10_e_process": ("synthetic_simulation", "estimate")}, {},
               [f"reject at alpha = {alpha:g}: log10(1/alpha)"], {"final_log10_e": "log10 of capital", "max_log10_e": "log10 of capital", "threshold_log10": "log10 of capital", "first_crossing": "observation number", "share_clipped": "share"},
               {"title": "Sequential evidence: log10 e-process of a simulated bounded series",
                "subtitle": f"betting e-process against 'mean <= 0', {n} simulated observations with true mean {p['true_mean']:g}, seed {p['seed']}",
                "method_key": "validation.sequential.betting_e_process", "data_source": "simulator", "origin_class": "synthetic_simulation",
                "series_names": {"log10_e_process": "log10 e-process"},
                "statistic_labels": {"final_log10_e": "log10 e-process after the last observation", "max_log10_e": "largest log10 e-process reached", "threshold_log10": "rejection threshold log10(1/alpha)",
                                     "first_crossing": "first observation at which the threshold is reached", "share_clipped": "share of observations at a bound"},
                "annotation_kinds": ["hline"], "uncertainty_text": {},
                "transforms": [("log10_e_process", "cumulative_log_capital", "capital K_t = prod (1 + lambda_i (x_i - m)) with the predictable aGRAPA bet lambda_i, shown as log10 K_t")],
                "assumptions": ["Observations lie in [-bound, bound] (the simulation clips them), declared before the data.",
                                "The null is a conditional mean of at most 0; under it the capital is a non-negative supermartingale, so the e-process crosses 1/alpha with probability at most alpha, however often it is inspected.",
                                "The bet is predictable (it uses past observations only)."],
                "caveats": ["The data are simulated with the true mean shown: the chart illustrates the method, it is not evidence about any strategy.",
                            "Anytime-validity belongs to the e-process under its null; the crossing time of a simulated alternative is one draw."]})
    return {"series": {"log10_e_process": {"x": [float(i) for i in range(1, n + 1)], "y": ys}}, "statistics": stats, "annotations": [thr], "semantics": sem}


RECOMPUTE = {"ou_paths": ou_paths, "normal_density": normal_density, "normal_cdf": normal_cdf, "sequential_eprocess": sequential_eprocess}
