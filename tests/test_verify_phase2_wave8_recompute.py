"""Independent verification of Wave 8 (P31.1.03), layer 1: backend recomputation written by the VERIFIER.

Nothing here imports ``src.webapp.viz.recompute`` or ``proof`` to compute an expected number. Own formulas: OU by the closed-form convolution X_j = mu + e^{-theta t_j}(x0-mu) + e^{-theta t_j} sum e^{theta t_i} sd z_i
(not the builder's recursion/filter and not recompute.py's step recursion), normal pdf/cdf with math.erf, an own betting e-process in plain Python, Ville threshold 1/alpha. The standard-normal stream itself is
the documented seed protocol (numpy PCG64, one standard_normal call of the stated shape) and is shared by definition.
Mutants: 12 source-level mutants of builders.py written by the verifier; each must be caught by the shipped proof and by this file's comparer, or the miss is pinned.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from src.webapp.viz import builders, proof, registry

ROOT = Path(__file__).resolve().parents[1]
VIZ = ROOT / "src" / "webapp" / "viz"
RTOL, ATOL = 1e-9, 1e-12


def Phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def close(a, b):
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)


# ------------------------------------------------------------------------------------------------------------------------ own implementations
def own_ou(p):
    th, mu, sg, x0, H, n, M, k = p["theta"], p["mu"], p["sigma"], p["x0"], p["horizon"], p["steps"], p["n_paths"], p["band_sd"]
    t = np.array([H * j / n for j in range(n + 1)])
    z = np.random.default_rng(p["seed"]).standard_normal((M, n))
    dt = H / n
    stepsd = sg * math.sqrt(-math.expm1(-2 * th * dt) / (2 * th))
    # convolution form
    w = np.exp(th * t[1:])
    acc = np.cumsum(w * stepsd * z, axis=1)                  # sum_{i<=j} e^{theta t_i} stepsd z_i
    X = np.empty((M, n + 1)); X[:, 0] = x0
    X[:, 1:] = mu + np.exp(-th * t[1:]) * (x0 - mu) + np.exp(-th * t[1:]) * acc
    mean = mu + (x0 - mu) * np.exp(-th * t)
    sd = sg * np.sqrt(-np.expm1(-2 * th * t) / (2 * th))
    emp = X.mean(axis=0)
    out = {"mean": mean, "sd": sd, "emp": emp, "X": X, "lo": mean - k * sd, "hi": mean + k * sd}
    term = X[:, -1]
    stats = {"terminal_mean_analytical": mean[-1], "terminal_mean_empirical": emp[-1], "terminal_sd_analytical": sd[-1],
             "terminal_sd_empirical": float(np.sqrt(((term - term.mean()) ** 2).sum() / (M - 1))),
             "band_coverage_nominal": math.erf(k / math.sqrt(2)), "band_coverage_empirical": float((np.abs(term - mean[-1]) <= k * sd[-1]).mean()),
             "max_mean_error_in_se": float(np.max(np.abs(emp[1:] - mean[1:]) * math.sqrt(M) / sd[1:]))}
    return t, out, stats


def own_density(p):
    mu, s, n, B = p["mu"], p["sigma"], p["n"], p["bins"]
    x = mu + s * np.random.default_rng(p["seed"]).standard_normal(n)
    a, b = mu - 4 * s, mu + 4 * s
    w = (b - a) / B
    edges = [a + w * i for i in range(B + 1)]
    cnt = np.zeros(B)
    for v in x:
        if a <= v <= b:
            j = min(B - 1, int((v - a) / w))
            while j > 0 and v < edges[j]:
                j -= 1
            while j < B - 1 and v >= edges[j + 1]:
                j += 1
            cnt[j] += 1
    cen = [a + w * (i + 0.5) for i in range(B)]
    emp = cnt / (n * w)
    pb = np.array([Phi((edges[i + 1] - mu) / s) - Phi((edges[i] - mu) / s) for i in range(B)])
    stats = {"sample_mean": float(x.mean()), "sample_sd": float(math.sqrt(((x - x.mean()) ** 2).sum() / (n - 1))), "total_variation_bins": 0.5 * float(np.abs(cnt / n - pb).sum()),
             "share_outside_range": 1.0 - float(cnt.sum() / n)}
    return cen, emp, pb / w, stats


def own_cdf(p):
    mu, s, n, B = p["mu"], p["sigma"], p["n"], p["bins"]
    x = np.sort(mu + s * np.random.default_rng(p["seed"]).standard_normal(n))
    a, b = mu - 4 * s, mu + 4 * s
    g = [a + (b - a) * i / B for i in range(B + 1)]
    ecdf = [float(np.sum(x <= q)) / n for q in g]
    eps = math.sqrt(math.log(2 / 0.05) / (2 * n))
    ks = max(max((i + 1) / n - Phi((v - mu) / s), Phi((v - mu) / s) - i / n) for i, v in enumerate(x))
    return g, ecdf, [Phi((q - mu) / s) for q in g], eps, ks


def own_eproc(p):
    n, b, alpha, tm, sd = p["n"], p["bound"], p["alpha"], p["true_mean"], p["sd"]
    xs = np.random.default_rng(p["seed"]).standard_normal(n)
    obs = [max(-b, min(b, tm + sd * float(z))) for z in xs]
    u = [(o + b) / (2 * b) for o in obs]                       # to [0,1]
    m = 0.5                                                   # null mean 0 sits in the middle of [-b, b]
    logK, ys = 0.0, []
    for t in range(n):
        past = u[:t]                                          # the bet is a function of the past only
        mh = (0.5 + sum(past)) / (len(past) + 1.0)
        vh = (0.25 + sum((past[i] - (0.5 + sum(past[:i + 1])) / (i + 2.0)) ** 2 for i in range(len(past)))) / (len(past) + 1.0)
        lam = max(0.0, min((mh - m) / (vh + (mh - m) ** 2), 0.75 / m))
        logK += math.log(1 + lam * (u[t] - m))
        ys.append(logK / math.log(10))
    return obs, ys, math.log10(1 / alpha)


def own_eproc_fast(p):
    """O(n) version of the same estimator, cross-checked against the O(n^2) one on small n."""
    n, b, alpha, tm, sd = p["n"], p["bound"], p["alpha"], p["true_mean"], p["sd"]
    xs = np.random.default_rng(p["seed"]).standard_normal(n)
    u = [(max(-b, min(b, tm + sd * float(z))) + b) / (2 * b) for z in xs]
    m, s1, s2, logK, ys = 0.5, 0.0, 0.0, 0.0, []
    mu_prev, var_prev = 0.5, 0.25
    for t in range(n):
        lam = max(0.0, min((mu_prev - m) / (var_prev + (mu_prev - m) ** 2), 0.75 / m))
        logK += math.log(1 + lam * (u[t] - m)); ys.append(logK / math.log(10))
        s1 += u[t]; mu_t = (0.5 + s1) / (t + 2.0); s2 += (u[t] - mu_t) ** 2
        mu_prev, var_prev = mu_t, (0.25 + s2) / (t + 2.0)
    return ys


# ------------------------------------------------------------------------------------------------------------------------ comparers
def ser(spec):
    return {s["id"]: s for s in spec["series"]}


def stat(spec):
    return {s["key"]: s["value"] for s in spec["statistics"]}


def vec_problems(name, got, want):
    got, want = list(got), list(want)
    if len(got) != len(want):
        return [f"{name}: length {len(got)} vs {len(want)}"]
    return [f"{name}[{i}]: {a!r} vs {b!r}" for i, (a, b) in enumerate(zip(got, want)) if not close(a, b)][:3]


def problems_ou(spec, p):
    t, o, st = own_ou(p)
    S, out = ser(spec), []
    nd = min(p["n_display"], p["n_paths"])
    out += vec_problems("x", S["analytical_mean"]["x"], t)
    for i in range(nd):
        out += vec_problems(f"path_{i+1}", S[f"path_{i+1}"]["y"], o["X"][i])
    out += vec_problems("emp", S["empirical_mean"]["y"], o["emp"])
    out += vec_problems("mean", S["analytical_mean"]["y"], o["mean"])
    out += vec_problems("lo", S["analytical_mean"]["lo"], o["lo"])
    out += vec_problems("hi", S["analytical_mean"]["hi"], o["hi"])
    sp = stat(spec)
    out += [f"stat {k}: {sp[k]!r} vs {v!r}" for k, v in st.items() if not close(sp[k], v)]
    assert set(sp) == set(st)
    assert len([k for k in S if k.startswith("path_")]) == nd
    return out


def problems_density(spec, p):
    cen, emp, ana, st = own_density(p)
    S = ser(spec)
    out = vec_problems("x", S["histogram_density"]["x"], cen) + vec_problems("emp", S["histogram_density"]["y"], emp) + vec_problems("ana", S["analytical_density"]["y"], ana)
    sp = stat(spec)
    out += [f"stat {k}: {sp[k]!r} vs {v!r}" for k, v in st.items() if not close(sp[k], v)]
    assert set(sp) == set(st)
    return out


def problems_cdf(spec, p):
    g, e, a, eps, ks = own_cdf(p)
    S = ser(spec)
    out = vec_problems("x", S["empirical_cdf"]["x"], g) + vec_problems("ecdf", S["empirical_cdf"]["y"], e) + vec_problems("ana", S["analytical_cdf"]["y"], a)
    out += vec_problems("lo", S["empirical_cdf"]["lo"], [max(0.0, v - eps) for v in e]) + vec_problems("hi", S["empirical_cdf"]["hi"], [min(1.0, v + eps) for v in e])
    sp = stat(spec)
    for k, v in (("dkw_epsilon", eps), ("ks_statistic", ks)):
        if not close(sp[k], v):
            out.append(f"stat {k}: {sp[k]!r} vs {v!r}")
    assert set(sp) == {"dkw_epsilon", "ks_statistic"}
    assert spec["uncertainty"][0]["level"] == 0.95
    return out


def problems_eproc(spec, p):
    obs, ys, thr = own_eproc_fast(p) if False else (None, None, None)
    ys = own_eproc_fast(p)
    thr = math.log10(1 / p["alpha"])
    S = ser(spec)
    out = vec_problems("x", S["log10_e_process"]["x"], [float(i) for i in range(1, p["n"] + 1)]) + vec_problems("y", S["log10_e_process"]["y"], ys)
    sp = stat(spec)
    first = next((i + 1 for i, v in enumerate(ys) if v >= thr), None)
    want = {"final_log10_e": ys[-1], "max_log10_e": max(ys), "threshold_log10": thr, "first_crossing": None if first is None else float(first)}
    out += [f"stat {k}: {sp[k]!r} vs {v!r}" for k, v in want.items() if not close(sp[k], v)]
    assert len(spec["annotations"]) == 1 and close(spec["annotations"][0]["value"], thr)
    return out


PROB = {"ou_paths": problems_ou, "normal_density": problems_density, "normal_cdf": problems_cdf, "sequential_eprocess": problems_eproc}


def defaults(key):
    return {p["key"]: p["default"] for p in registry.REGISTRY[key]["params"]}


def random_params(key, rng):
    out = {}
    for p in registry.REGISTRY[key]["params"]:
        lo, hi = p["min"], p["max"]
        if p["key"] == "seed":
            out["seed"] = rng.randrange(0, 10 ** 6)
        elif p["type"] == "int":
            hi2 = min(hi, lo * 8 if lo > 0 else hi, 300 if p["key"] in ("n", "n_paths", "steps") else hi)
            out[p["key"]] = rng.randint(lo, max(lo, hi2))
        else:
            out[p["key"]] = round(rng.uniform(lo, hi), 6)
    if "n_display" in out:
        out["n_display"] = min(out["n_display"], 12)
    return out


def edge_params(key):
    """Every parameter at its minimum / maximum, one at a time (the other parameters at default), with n / paths kept moderate for speed."""
    base, sch = defaults(key), {p["key"]: p for p in registry.REGISTRY[key]["params"]}
    cases = []
    for k, p in sch.items():
        for v in (p["min"], p["max"]):
            if k in ("n", "n_paths", "steps") and v > 2000:
                continue
            cases.append({**base, k: v})
    return cases


def render(key, params):
    return registry.render(key, params)


# ------------------------------------------------------------------------------------------------------------------------ tests
@pytest.mark.parametrize("key", list(PROB))
def test_defaults_match_own_computation(key):
    p = registry.normalise(key, None)
    assert PROB[key](render(key, p), p) == []


@pytest.mark.parametrize("key", list(PROB))
def test_twenty_random_parameter_sets(key):
    rng = random.Random(20260101)
    for _ in range(20):
        p = registry.normalise(key, random_params(key, rng))
        probs = PROB[key](render(key, p), p)
        assert probs == [], (p, probs)


@pytest.mark.parametrize("key", list(PROB))
def test_edge_values_one_parameter_at_a_time(key):
    for raw in edge_params(key):
        if key == "sequential_eprocess" and raw["n"] > 600:
            raw = {**raw, "n": 600}
        if key == "ou_paths" and raw["steps"] * raw["n_paths"] > 100000:
            raw = {**raw, "n_paths": 200}
        p = registry.normalise(key, raw)
        probs = PROB[key](render(key, p), p)
        assert probs == [], (raw, probs)


def test_the_fast_and_quadratic_own_eprocess_agree_so_the_oracle_is_self_consistent():
    p = registry.normalise("sequential_eprocess", {"n": 60})
    _, ys, _ = own_eproc(p)
    assert all(close(a, b) for a, b in zip(ys, own_eproc_fast(p)))


def test_largest_ou_request_matches():
    p = registry.normalise("ou_paths", {"steps": 400, "n_paths": 2000, "theta": 10.0, "horizon": 20.0, "sigma": 5.0})
    assert problems_ou(render("ou_paths", p), p) == []


def test_ville_threshold_and_validity_of_the_e_process_under_the_null():
    """Ville: under a null of mean <= 0 the e-process crosses 1/alpha with probability <= alpha. Own Monte Carlo through the builder (true_mean 0)."""
    alpha, hits, reps = 0.2, 0, 300
    for s in range(reps):
        sp = render("sequential_eprocess", {**defaults("sequential_eprocess"), "n": 120, "true_mean": 0.0, "sd": 0.1, "alpha": alpha, "seed": 1000 + s})
        hits += stat(sp)["first_crossing"] is not None
        assert math.isclose(stat(sp)["threshold_log10"], math.log10(1 / alpha), rel_tol=1e-12)
    assert hits / reps <= alpha + 3 * math.sqrt(alpha * (1 - alpha) / reps), hits / reps


def test_dkw_band_has_the_stated_coverage_in_own_monte_carlo():
    bad = 0
    for s in range(200):
        sp = render("normal_cdf", {**defaults("normal_cdf"), "n": 100, "seed": 5000 + s})
        bad += stat(sp)["ks_statistic"] > stat(sp)["dkw_epsilon"]
    assert bad / 200 <= 0.05


# ------------------------------------------------------------------------------------------------------------------------ import graph: independence of the shipped proof
def _imports(path):
    tree = ast.parse(path.read_text())
    mods = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods += [a.name for a in n.names]
        elif isinstance(n, ast.ImportFrom):
            mods.append(("." * n.level) + (n.module or "") + "|" + ",".join(a.name for a in n.names))
    return mods


def test_recompute_does_not_import_the_builder_or_the_library_and_the_builder_does_not_import_recompute():
    rec = " ".join(_imports(VIZ / "recompute.py"))
    for forbidden in ("builders", "registry", "probability", "validation", "scipy", "proof"):
        assert forbidden not in rec, rec
    bld = " ".join(_imports(VIZ / "builders.py"))
    assert "recompute" not in bld and "proof" not in bld


def test_recompute_shares_no_helper_function_object_with_the_builders():
    from src.webapp.viz import recompute
    shared = [n for n in dir(recompute) if not n.startswith("__") and n in dir(builders) and getattr(recompute, n) is getattr(builders, n) and callable(getattr(recompute, n)) and n not in ("annotations",)]
    assert shared == [], shared


# ------------------------------------------------------------------------------------------------------------------------ mutants
def _mutant(tmp_path, name, old, new, count=1):
    src = (VIZ / "builders.py").read_text()
    assert src.count(old) >= 1, f"mutation anchor not found for {name}: {old!r}"
    mod_src = src.replace(old, new, count)
    f = tmp_path / f"builders_mut_{name}.py"
    f.write_text(mod_src)
    spec = importlib.util.spec_from_file_location(f"src.webapp.viz.builders_mut_{name}", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


CAUGHT_BY_VALIDATION = []
MUTANTS = [
    ("band_uses_variance", "ou_paths", "mean - band_sd * sd, mean + band_sd * sd)", "mean - band_sd * sd ** 2, mean + band_sd * sd ** 2)", 1),
    ("time_shift_lag", "ou_paths", "mean = mu + (x0 - mu) * np.exp(-theta * t)", "mean = mu + (x0 - mu) * np.exp(-theta * (t + horizon / steps))", 1),
    ("percent_not_decimal", "normal_cdf", "ecdf = np.searchsorted(sample, grid, side=\"right\") / n", "ecdf = 100.0 * np.searchsorted(sample, grid, side=\"right\") / n", 1),
    ("swapped_axis", "normal_cdf", "\"analytical\", \"analytical\", grid, ana)", "\"analytical\", \"analytical\", ana, grid)", 1),
    ("rounded_series", "ou_paths", "return [float(v) for v in np.asarray(a, float).ravel()]", "return [round(float(v), 4) for v in np.asarray(a, float).ravel()]", 1),
    ("wrong_seed_handling", "normal_density", "sample = mu + sigma * np.random.default_rng(seed)", "sample = mu + sigma * np.random.default_rng(seed + 1)", 1),
    ("ddof_zero", "normal_density", "float(sample.std(ddof=1)) if n > 1 else None", "float(sample.std(ddof=0)) if n > 1 else None", 1),
    ("threshold_natural_log", "sequential_eprocess", "threshold = math.log10(1.0 / alpha)", "threshold = math.log(1.0 / alpha)", 1),
    ("bet_cap_changed", "sequential_eprocess", "cap=0.75", "cap=0.5", 1),
    ("dkw_one_sided_constant", "normal_cdf", "eps = math.sqrt(math.log(2.0 / 0.05) / (2.0 * n))", "eps = math.sqrt(math.log(1.0 / 0.05) / (2.0 * n))", 1),
    ("steps_off_by_one", "ou_paths", "t = np.linspace(0.0, horizon, steps + 1)", "t = np.linspace(0.0, horizon, steps)", 1),
    ("sd_wrong_exponent", "ou_paths", "sd = sigma * np.sqrt((1.0 - np.exp(-2.0 * theta * t)) / (2.0 * theta))", "sd = sigma * np.sqrt((1.0 - np.exp(-theta * t)) / (2.0 * theta))", 1),
    ("mean_over_wrong_axis_density_width", "normal_density", "emp = counts / (n * width)", "emp = counts / n", 1),
    ("empirical_mean_skips_first_path", "ou_paths", "emp_mean = paths.mean(axis=0)", "emp_mean = paths[1:].mean(axis=0)", 1),
]


@pytest.mark.parametrize("name,key,old,new,cnt", MUTANTS, ids=[m[0] for m in MUTANTS])
def test_mutant_is_caught_by_the_shipped_proof_and_by_the_verifiers_comparer(tmp_path, monkeypatch, name, key, old, new, cnt):
    mod = _mutant(tmp_path, name, old, new, cnt)
    monkeypatch.setitem(registry.REGISTRY[key], "fn", getattr(mod, key))
    p = registry.normalise(key, {"true_mean": 0.3, "sd": 0.01, "bound": 0.4} if name == "bet_cap_changed" else None)      # the cap binds only for a strong, low-noise signal
    try:
        spec = registry.render(key, p)
    except Exception as e:                                      # the spec validator itself refused the mutant: also a catch
        CAUGHT_BY_VALIDATION.append(name)
        return
    try:
        own = PROB[key](spec, p)
    except AssertionError as e:                                 # a structural assertion of the comparer fired: caught
        own = [str(e)]
    shipped = proof.compare(spec, registry.REGISTRY[key]["recompute"](p))
    assert own, f"MISS by the verifier's own comparer: {name}"
    assert not shipped["ok"], f"MISS by the shipped proof: {name}"


# ------------------------------------------------------------------------------------------------------------------------ layer 4: labels, units, semantics (the proof compares numbers only)
LABEL_MUTANTS = [
    ("cdf_y_unit_percent", "normal_cdf", '"y": {"label": "cumulative probability", "unit": "probability"', '"y": {"label": "cumulative probability", "unit": "percent"'),
    ("ou_x_unit_days", "ou_paths", '"unit": "years", "scale": "linear"', '"unit": "days", "scale": "linear"'),
    ("ou_band_declared_credible", "ou_paths", '"type": "analytical_band"', '"type": "credible"'),
    ("parameters_echo_wrong_seed", "normal_density", '"parameters": {"mu": mu, "sigma": sigma, "n": n, "bins": bins, "seed": seed}}\n\n\n@checked_counts', '"parameters": {"mu": mu, "sigma": sigma, "n": n, "bins": bins, "seed": seed + 1}}\n\n\n@checked_counts'),
    ("eproc_threshold_label_natural", "sequential_eprocess", '"label": f"reject at alpha = {alpha:g}: log10(1/alpha)"', '"label": f"reject at alpha = {alpha:g}: ln(1/alpha)"'),
    ("density_unit_percent_per_unit", "normal_density", '"unit": "per unit of the variable", "scale": "linear"', '"unit": "percent", "scale": "linear"'),
]


@pytest.mark.parametrize("name,key,old,new", LABEL_MUTANTS, ids=[m[0] for m in LABEL_MUTANTS])
@pytest.mark.xfail(strict=True, reason="DEFECT W8-V1: proof.compare / recompute compare only series, statistics, annotation values and uncertainty levels; axis units, uncertainty type, the echoed parameters and annotation labels are not recomputed, so a mislabelled figure with correct numbers passes layer 1 (and nothing else checks them)")
def test_proof_detects_a_label_or_unit_mutation(tmp_path, monkeypatch, name, key, old, new):
    mod = _mutant(tmp_path, name, old, new)
    monkeypatch.setitem(registry.REGISTRY[key], "fn", getattr(mod, key))
    p = registry.normalise(key, None)
    spec = registry.render(key, p)
    assert not proof.compare(spec, registry.REGISTRY[key]["recompute"](p))["ok"]


def test_the_proof_passes_a_label_mutant_only_because_labels_are_not_covered_control(tmp_path, monkeypatch):
    """Control for the pins above: the mutant is a real change of the spec and the numbers are identical, so numbers-only proof cannot see it."""
    mod = _mutant(tmp_path, "ctl", '"unit": "probability"', '"unit": "percent"')
    clean = registry.render("normal_cdf", registry.normalise("normal_cdf", None))
    monkeypatch.setitem(registry.REGISTRY["normal_cdf"], "fn", mod.normal_cdf)
    dirty = registry.render("normal_cdf", registry.normalise("normal_cdf", None))
    assert clean["axes"]["y"]["unit"] == "probability" and dirty["axes"]["y"]["unit"] == "percent"
    assert [s["y"] for s in clean["series"]] == [s["y"] for s in dirty["series"]]
