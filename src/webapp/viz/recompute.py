"""Independent recomputation of every research number a viz builder puts in a payload (PHASE_II P31.1.03, layer 1 of the genuine-calculation proof).

Each function takes the NORMALISED request parameters and returns ``{"series": {id: {"x", "y", ["lo", "hi"]}}, "statistics": {key: value}, "annotations": [value, ...]}`` using only the
standard library (``math``) and ``numpy``'s generator (the seed protocol: one ``standard_normal`` call of a stated shape). It must not import ``builders``, ``src.probability``,
``src.validation`` or ``scipy``: a guard test parses this file's imports. The formulas are written out again here, in a different form where one exists (a Python recursion instead of a linear
filter, ``math.erf`` instead of ``scipy.stats.norm``, a scalar loop for the betting capital), so a bug in the builder's code path does not reproduce here.
"""

from __future__ import annotations

import math

import numpy as np


def _sem(p: dict, axes: dict, series: dict, uncertainty: dict, annotation_labels: list, units: dict) -> dict:
    """The labels a reader relies on, written out again (they are claims about the numbers: units, roles, what a band means, which seed and parameters were used)."""
    return {"axes": axes, "series_origin_role": series, "uncertainty_type": uncertainty, "annotation_labels": annotation_labels, "statistic_units": units, "seed": p["seed"], "parameters": dict(p)}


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
                                                          "band_coverage_nominal": "share", "band_coverage_empirical": "share", "max_mean_error_in_se": "standard errors"})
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
               {"sample_mean": "units of the variable", "sample_sd": "units of the variable", "total_variation_bins": "share", "share_outside_range": "share"})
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
               {"empirical_cdf": ("synthetic_simulation", "simulated_aggregate"), "analytical_cdf": ("analytical", "analytical")}, {"empirical_cdf": "confidence"}, [], {"ks_statistic": "probability", "dkw_epsilon": "probability"})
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
               [f"reject at alpha = {alpha:g}: log10(1/alpha)"], {"final_log10_e": "log10 of capital", "max_log10_e": "log10 of capital", "threshold_log10": "log10 of capital", "first_crossing": "observation number", "share_clipped": "share"})
    return {"series": {"log10_e_process": {"x": [float(i) for i in range(1, n + 1)], "y": ys}}, "statistics": stats, "annotations": [thr], "semantics": sem}


RECOMPUTE = {"ou_paths": ou_paths, "normal_density": normal_density, "normal_cdf": normal_cdf, "sequential_eprocess": sequential_eprocess}
