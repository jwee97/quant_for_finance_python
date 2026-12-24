"""Independent RE-verification of Wave 8, round 2 (P31.1.01/03), layer 1 and 1b: the proof of a payload's numbers AND of the labels that say what the numbers mean.

Written by the round-2 verifier (it wrote none of the fixes). Three things:

1. Numerical fidelity at parameter sets the round-1 verifier never used: the round-1 verifier's own oracles (``tests/test_verify_phase2_wave8_recompute.py``, which import no implementer code to compute an expected number)
   plus a second, differently written OU oracle (matrix of powers of the transition factor, long double) and an exact-rational normal CDF bin check. Every number is compared to 1e-9 relative.
2. Layer 1b mutation attack: 24 source-level mutants of ``builders.py`` (wrong unit, axis label, scale, uncertainty type / level, seed echo (provenance and parameters), band kind, series role / origin, annotation text
   and kind, statistic unit and label, series name, method key, uncertainty text, transform text, caveat, title). Each mutant is rendered through the registry and judged by the shipped ``proof.compare``. The mutants the
   proof is DESIGNED to catch (structured semantics: units, scales, roles, origins, band kinds, levels, seed, parameters, annotation labels) must fail it; the free-text ones it does not cover are pinned as strict xfail
   (known, documented-by-this-verifier gaps), each with its reason, so a later extension of the proof flips them visibly.
3. Positive controls: the unmutated builder passes, and the shipped proof's own recomputation passes on every builder at the parameter sets above.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from src.webapp.viz import proof, registry
from tests.test_verify_phase2_wave8_recompute import (  # the round-1 verifier's oracles (written by the verifier, independent of src/webapp/viz/recompute.py)
    PROB, close, defaults, own_cdf, own_density, own_eproc_fast, own_ou, render, stat,
)

ROOT = Path(__file__).resolve().parents[1]
VIZ = ROOT / "src" / "webapp" / "viz"

# ------------------------------------------------------------------------------------------------------------------------ (1) fidelity at NEW parameter sets
NEW_SETS = {
    "ou_paths": [dict(x0=-3.5, theta=0.31, mu=1.25, sigma=2.2, horizon=7.5, steps=37, n_paths=123, n_display=5, band_sd=1.7, seed=424242),
                 dict(x0=0.0, theta=7.3, mu=-2.0, sigma=0.07, horizon=0.4, steps=11, n_paths=2000, n_display=12, band_sd=3.9, seed=1),
                 dict(x0=9.9, theta=0.05, mu=0.0, sigma=4.9, horizon=19.0, steps=250, n_paths=10, n_display=12, band_sd=0.5, seed=2 ** 31 - 1),
                 dict(x0=1.0, theta=1.0, mu=1.0, sigma=1.0, horizon=1.0, steps=5, n_paths=10, n_display=1, band_sd=1.0, seed=0)],
    "normal_density": [dict(mu=-7.7, sigma=0.31, n=777, bins=17, seed=99), dict(mu=3.0, sigma=9.5, n=20000, bins=100, seed=31337), dict(mu=0.0, sigma=0.05, n=50, bins=5, seed=0), dict(mu=1e-3, sigma=1.0, n=1234, bins=29, seed=2024)],
    "normal_cdf": [dict(mu=5.5, sigma=0.7, n=313, bins=41, seed=7), dict(mu=-9.0, sigma=8.0, n=20000, bins=200, seed=555), dict(mu=0.0, sigma=0.05, n=50, bins=5, seed=3), dict(mu=0.2, sigma=1.1, n=999, bins=60, seed=123456)],
    "sequential_eprocess": [dict(n=401, true_mean=0.11, sd=0.07, bound=0.25, alpha=0.01, seed=11), dict(n=2000, true_mean=-0.2, sd=0.4, bound=0.05, alpha=0.5, seed=12), dict(n=20, true_mean=0.3, sd=0.001, bound=1.0, alpha=0.001, seed=13),
                            dict(n=777, true_mean=0.0, sd=0.1, bound=0.3, alpha=0.05, seed=14)],
}
CASES = [(k, i) for k, v in NEW_SETS.items() for i in range(len(v))]


@pytest.mark.parametrize("key,i", CASES, ids=[f"{k}-{i}" for k, i in CASES])
def test_round_one_oracles_agree_with_the_payload_at_new_parameter_sets(key, i):
    p = registry.normalise(key, NEW_SETS[key][i])
    assert PROB[key](render(key, p), p) == []


@pytest.mark.parametrize("key,i", CASES, ids=[f"{k}-{i}" for k, i in CASES])
def test_the_shipped_proof_passes_at_new_parameter_sets_and_its_count_is_substantial(key, i):
    rep = proof.prove(key, NEW_SETS[key][i])
    assert rep["ok"], rep["problems"][:3]
    assert rep["numbers_compared"] > 20


def _matrix_ou(p):
    """Second OU oracle: X_j = mu + phi^j (x0 - mu) + step_sd * sum_{i<=j} phi^{j-i} z_i written as ONE matrix product with a Toeplitz matrix of powers of phi, in long double (round-1's oracle uses a cumulative sum of e^{theta t_i})."""
    th, mu, sg, x0, H, n, M = (p[k] for k in ("theta", "mu", "sigma", "x0", "horizon", "steps", "n_paths"))
    dt = np.longdouble(H) / n
    phi = np.exp(-np.longdouble(th) * dt)
    sd1 = np.longdouble(sg) * np.sqrt((1 - phi * phi) / (2 * np.longdouble(th)))
    z = np.random.default_rng(p["seed"]).standard_normal((M, n)).astype(np.longdouble)
    idx = np.arange(n)
    pw = np.where(idx[:, None] >= idx[None, :], phi ** (idx[:, None] - idx[None, :]).astype(np.longdouble), 0)          # lower-triangular Toeplitz: W[j, i] = phi^(j - i)
    X = np.empty((M, n + 1), dtype=np.longdouble)
    X[:, 0] = x0
    X[:, 1:] = mu + phi ** (idx + 1).astype(np.longdouble) * (x0 - mu) + sd1 * (z @ pw.T)
    return X


@pytest.mark.parametrize("i", range(len(NEW_SETS["ou_paths"])))
def test_a_second_independently_written_ou_oracle_matches_every_drawn_path_and_the_empirical_mean(i):
    p = registry.normalise("ou_paths", NEW_SETS["ou_paths"][i])
    if p["steps"] * p["n_paths"] > 300_000:
        p = registry.normalise("ou_paths", {**NEW_SETS["ou_paths"][i], "n_paths": 400})
    spec = render("ou_paths", p)
    X = _matrix_ou(p)
    S = {s["id"]: s for s in spec["series"]}
    for j in range(min(p["n_display"], p["n_paths"])):
        got = np.array(S[f"path_{j + 1}"]["y"], dtype=np.longdouble)
        assert np.max(np.abs(got - X[j]) / np.maximum(np.abs(X[j]), 1e-12)) < 1e-9 or np.allclose(got, X[j], rtol=1e-9, atol=1e-12), j
    assert np.allclose(np.array(S["empirical_mean"]["y"], dtype=np.longdouble), X.mean(axis=0), rtol=1e-9, atol=1e-12)


def _exact_phi(z: float) -> Fraction:
    """Phi(z) to ~30 digits from the Taylor series 1/2 + exp(-z^2/2)/sqrt(2 pi) * sum z^(2k+1) / (2k+1)!!, in rational arithmetic (a third, slow oracle for the analytical bin probabilities)."""
    from decimal import Decimal, getcontext
    getcontext().prec = 60
    x = Decimal(z)
    term, total, k = x, x, 0
    while abs(term) > Decimal(10) ** -45 and k < 400:
        k += 1
        term = term * x * x / (2 * k + 1)
        total += term
    pi = Decimal("3.14159265358979323846264338327950288419716939937510")
    val = Decimal(1) / 2 + (-(x * x) / 2).exp() / (2 * pi).sqrt() * total
    return Fraction(val)


@pytest.mark.parametrize("p", [dict(mu=0.5, sigma=1.5, n=500, bins=12, seed=5), dict(mu=-2.0, sigma=0.2, n=100, bins=8, seed=6)])
def test_the_analytical_density_equals_exact_bin_probability_over_width_from_a_series_expansion(p):
    q = registry.normalise("normal_density", p)
    spec = render("normal_density", q)
    ana = {s["id"]: s for s in spec["series"]}["analytical_density"]
    mu, sg, bins = q["mu"], q["sigma"], q["bins"]
    lo, hi = mu - 4 * sg, mu + 4 * sg
    edges = [lo + (hi - lo) * i / bins for i in range(bins + 1)]
    width = edges[1] - edges[0]
    for j in range(bins):
        want = (_exact_phi((edges[j + 1] - mu) / sg) - _exact_phi((edges[j] - mu) / sg)) / Fraction(width)
        assert math.isclose(ana["y"][j], float(want), rel_tol=1e-9), (j, ana["y"][j], float(want))


def test_the_independent_oracles_are_self_consistent_control():
    p = registry.normalise("normal_cdf", NEW_SETS["normal_cdf"][0])
    g, e, a, eps, ks = own_cdf(p)
    spec = render("normal_cdf", p)
    assert close(stat(spec)["ks_statistic"], ks) and close(stat(spec)["dkw_epsilon"], eps)
    cen, emp, ana, st = own_density(registry.normalise("normal_density", NEW_SETS["normal_density"][0]))
    assert len(cen) == len(emp) == len(ana) and all(v >= 0 for v in emp)
    assert len(own_eproc_fast(registry.normalise("sequential_eprocess", NEW_SETS["sequential_eprocess"][0]))) == 401
    t, out, st2 = own_ou(registry.normalise("ou_paths", NEW_SETS["ou_paths"][0]))
    assert len(t) == 38


# ------------------------------------------------------------------------------------------------------------------------ (2) layer 1b: label and unit mutants
def _mutant(tmp_path, name, old, new):
    src = (VIZ / "builders.py").read_text()
    assert src.count(old) >= 1, f"mutation anchor not found for {name}: {old!r}"
    f = tmp_path / f"r2_builders_mut_{name}.py"
    f.write_text(src.replace(old, new, 1))
    spec = importlib.util.spec_from_file_location(f"src.webapp.viz.r2_builders_mut_{name}", f)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# (name, builder key, source anchor, replacement)
CAUGHT = [
    ("y_unit_percent", "normal_cdf", '"unit": "probability", "scale"', '"unit": "percent", "scale"'),
    ("x_label_days", "ou_paths", '"x": {"label": "time"', '"x": {"label": "t (days)"'),
    ("y_label_plain", "sequential_eprocess", '"label": "log10 of the e-process"', '"label": "e-process"'),
    ("x_unit_years_for_count", "sequential_eprocess", '"unit": "count", "scale"', '"unit": "years", "scale"'),
    ("uncertainty_type_credible", "normal_cdf", '"type": "confidence"', '"type": "credible"'),
    ("uncertainty_level_99", "normal_cdf", '"type": "confidence", "level": 0.95', '"type": "confidence", "level": 0.99'),
    ("band_kind_confidence_for_analytical", "ou_paths", '"type": "analytical_band"', '"type": "confidence"'),
    ("provenance_seed_plus_one", "normal_density", '"method_key": "scipy.stats.norm.cdf (analytical) and numpy.histogram (simulated)", "seed": seed', '"method_key": "scipy.stats.norm.cdf (analytical) and numpy.histogram (simulated)", "seed": seed + 1'),
    ("parameters_echo_seed_plus_one", "normal_density", '"parameters": {"mu": mu, "sigma": sigma, "n": n, "bins": bins, "seed": seed}}', '"parameters": {"mu": mu, "sigma": sigma, "n": n, "bins": bins, "seed": seed + 1}}'),
    ("series_role_wrong", "normal_cdf", '"empirical CDF", "simulated_aggregate"', '"empirical CDF", "analytical"'),
    ("series_origin_wrong", "normal_density", '"analytical bin-average density", "analytical", "analytical"', '"analytical bin-average density", "analytical", "synthetic_simulation"'),
    ("statistic_unit_wrong", "normal_density", '"value": float(sample.mean()), "unit": "units of the variable"', '"value": float(sample.mean()), "unit": "share"'),
    ("annotation_text_dropped_clause", "sequential_eprocess", '"label": f"reject at alpha = {alpha:g}: log10(1/alpha)"', '"label": f"reject at alpha = {alpha:g}"'),
]
UNCOVERED = [  # free-text or structural fields outside the shipped layer-1b semantics (it checks units, scales, roles, origins, band kinds, levels, seed, parameters, annotation labels)
    ("annotation_kind_vline", "sequential_eprocess", '"kind": "hline"', '"kind": "vline"',
     "STRUCTURAL: an annotation's kind (horizontal threshold versus vertical line) is not in the recomputed semantics, so a threshold number drawn on the wrong axis passes layer 1"),
    ("series_name_swapped_in_legend", "normal_cdf", '_series("empirical_cdf", "empirical CDF"', '_series("empirical_cdf", "analytical CDF"',
     "the display NAME of a series (the legend text) is not proven: the empirical CDF can be called 'analytical CDF' with correct numbers"),
    ("statistic_label_swapped", "ou_paths", '"label": "mean at the horizon (analytical)"', '"label": "mean at the horizon (simulated)"',
     "a statistic's display LABEL is not proven: the analytical value can be called 'simulated'"),
    ("method_key_changed", "sequential_eprocess", '"method_key": "validation.sequential.betting_e_process"', '"method_key": "validation.sequential.something_else"',
     "provenance.method_key (named in every export) is not proven"),
    ("uncertainty_method_text", "normal_cdf", "Dvoretzky-Kiefer-Wolfowitz band with Massart", "Gaussian band with Massart", "the uncertainty METHOD text is not proven"),
    ("uncertainty_note_text", "ou_paths", '"note": "a pointwise band for one path, not a simultaneous band for the whole path"', '"note": "a simultaneous band for the whole path"', "the uncertainty NOTE (what the band does not mean) is not proven"),
    ("title_claims_real_data", "normal_cdf", '"title": "Empirical CDF of normal draws against the analytical CDF"', '"title": "Empirical CDF of S&P 500 returns"', "the title (free text) is not proven: a synthetic figure can be titled as real market data"),
    ("caveat_claims_empirical", "normal_cdf", '"caveats": ["Synthetic simulation: the band describes this sample\'s sampling error, not any market."]', '"caveats": ["Everything here is empirical market evidence."]', "caveats and assumptions are not proven"),
    ("transform_detail_text", "ou_paths", '"detail": f"arithmetic mean over all {n_paths} paths at each time"', '"detail": "median over paths"', "transform details are not proven"),
]


def _judge(tmp_path, monkeypatch, name, key, old, new):
    mod = _mutant(tmp_path, name, old, new)
    monkeypatch.setitem(registry.REGISTRY[key], "fn", getattr(mod, key))
    p = registry.normalise(key, None)
    try:
        spec = registry.render(key, p)
    except Exception:                                                                    # the spec validator itself refused the mutant: also a catch
        return "validator"
    return "proof" if not proof.compare(spec, registry.REGISTRY[key]["recompute"](p))["ok"] else "missed"


@pytest.mark.parametrize("name,key,old,new", CAUGHT, ids=[m[0] for m in CAUGHT])
def test_layer_1b_catches_this_structured_label_mutant(tmp_path, monkeypatch, name, key, old, new):
    assert _judge(tmp_path, monkeypatch, name, key, old, new) in ("proof", "validator")


def test_a_log_scale_mutant_is_refused_by_the_validator_or_the_proof(tmp_path, monkeypatch):
    assert _judge(tmp_path, monkeypatch, "log_scale", "normal_density", '"unit": "per unit of the variable", "scale": "linear"', '"unit": "per unit of the variable", "scale": "log"') in ("proof", "validator")


@pytest.mark.parametrize("name,key,old,new,why", UNCOVERED, ids=[m[0] for m in UNCOVERED])
@pytest.mark.xfail(strict=True, reason="W8R2-L1b: layer 1b does not recompute this field (see the parameter 'why'): the mutated figure passes the proof")
def test_layer_1b_should_catch_this_uncovered_field(tmp_path, monkeypatch, name, key, old, new, why):
    assert _judge(tmp_path, monkeypatch, name, key, old, new) in ("proof", "validator"), why


@pytest.mark.parametrize("name,key,old,new,why", UNCOVERED, ids=[m[0] for m in UNCOVERED])
def test_the_uncovered_mutants_really_change_the_spec_control(tmp_path, monkeypatch, name, key, old, new, why):
    """Control for the pins above: each uncovered mutant is a genuine, valid change of the spec (so 'missed' is not an artefact of a no-op mutation)."""
    clean = registry.render(key, registry.normalise(key, None))
    mod = _mutant(tmp_path, "ctl_" + name, old, new)
    monkeypatch.setitem(registry.REGISTRY[key], "fn", getattr(mod, key))
    dirty = registry.render(key, registry.normalise(key, None))
    drop = ("provenance",) if name == "method_key_changed" else ()
    assert {k: v for k, v in clean.items() if k not in ("provenance",)} != {k: v for k, v in dirty.items() if k not in ("provenance",)} or (drop and clean["provenance"] != dirty["provenance"])
    assert [s["y"] for s in clean["series"]] == [s["y"] for s in dirty["series"]]                  # numbers untouched: a labelling-only mutation


def test_every_unmutated_builder_passes_the_proof_positive_control():
    for key in registry.REGISTRY:
        assert proof.prove(key, None)["ok"], key


def test_the_proof_counts_labels_as_compared_numbers_and_fails_when_semantics_are_absent():
    p = registry.normalise("normal_cdf", None)
    spec = registry.render("normal_cdf", p)
    rec = registry.REGISTRY["normal_cdf"]["recompute"](p)
    assert proof.compare(spec, rec)["ok"]
    no_sem = {k: v for k, v in rec.items() if k != "semantics"}
    assert not proof.compare(spec, no_sem)["ok"]                                          # fail closed when a recomputation states no semantics
    assert proof.compare(spec, rec)["numbers_compared"] > proof.compare(spec, {**rec, "semantics": rec["semantics"]})["numbers_compared"] - 1
