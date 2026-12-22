"""Section 6 round-3 fixes: every level-like parameter of every public sequential callable refuses non-numbers and out-of-range numbers with ValueError (never OverflowError / TypeError /
decimal.InvalidOperation / a silent NaN), integer API settings refuse fractions, and every simulation figure in user-visible text is produced by the committed report."""
from __future__ import annotations

import inspect
import json
import re
import warnings
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from src.validation import sequential as sq
from src.webapp.api import ApiError
from src.webapp.sequential_api import SequentialApi

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
REP = json.loads((ROOT / "reports" / "sequential_simulations.json").read_text())
R = np.random.default_rng(5)
X, P, E = R.uniform(-0.05, 0.05, 60), R.uniform(0, 1, 30), R.uniform(0, 5, 30)
L, V, ES = np.abs(R.normal(0, 1, 60)), np.full(60, 2.0), np.full(60, 3.0)
LEVEL_NAMES = {"alpha", "beta", "level", "alpha_levels", "cap", "lam_max", "lam", "kappa"}

# a valid call for every public callable that has a level-like parameter; the introspection test fails if a new one is added without an entry
BASE = {
    "betting_e_process": lambda **k: sq.betting_e_process(X, 0.0, -0.1, 0.1, **k),
    "mixture_e_process": lambda **k: sq.mixture_e_process(X, 0.0, -0.1, 0.1, **k),
    "confidence_sequence_betting": lambda **k: sq.confidence_sequence_betting(X, -0.1, 0.1, grid=11, **k),
    "confidence_sequence_subgaussian": lambda **k: sq.confidence_sequence_subgaussian(X, 0.03, **k),
    "sprt_gaussian": lambda **k: sq.sprt_gaussian(X, 0.0, 0.01, 0.03, **k),
    "e_bh": lambda **k: sq.e_bh(E, **k),
    "e_bonferroni": lambda **k: sq.e_bonferroni(E, **k),
    "online_e_bh": lambda **k: sq.online_e_bh(E, **k),
    "e_lond": lambda **k: sq.e_lond(E, **k),
    "lord_plus_plus": lambda **k: sq.lord_plus_plus(P, **k),
    "saffron": lambda **k: sq.saffron(P, **k),
    "p_to_e": lambda **k: sq.p_to_e(P, **k),
    "sequential_mean_test": lambda **k: sq.sequential_mean_test(X, 0.0, -0.1, 0.1, grid=11, **k),
    "sequential_sharpe_bounds": lambda **k: sq.sequential_sharpe_bounds(X, -0.1, 0.1, grid=11, **k),
    "compare_forecasters": lambda **k: sq.compare_forecasters(L, L[::-1], 5.0, grid=11, **k),
    "var_e_process": lambda **k: sq.var_e_process(L, V, **k),
    "es_e_process": lambda **k: sq.es_e_process(L, V, ES, **k),
    "joint_var_es_e_process": lambda **k: sq.joint_var_es_e_process(L, V, ES, **k),
    "e_detector": lambda **k: sq.e_detector(R.uniform(0, 1, 50), 0.5, 0.0, 1.0, 0.1, **k),
}
CASES = [(n, p) for n, f in inspect.getmembers(sq, inspect.isfunction) if not n.startswith("_") and f.__module__ == sq.__name__ for p in inspect.signature(f).parameters if p in LEVEL_NAMES]
POISON = [10**400, -(10**400), None, "0.5", b"0.5", [0.5], (0.5,), {}, object(), 1 + 0j, Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), float("nan"), float("inf"), 0, 1, -0.1, 1.5, True,
          np.float64("nan"), np.array([0.5, 0.6])]


def _real_parameters(f) -> list:
    """Parameters that carry a real number, found from the signature (float annotation or float default), not from a list of names, so a new parameter named anything is caught."""
    return [p for p, v in inspect.signature(f).parameters.items() if "float" in str(v.annotation) or (isinstance(v.default, float) and not isinstance(v.default, bool))]


PUBLIC = [(n, f) for n, f in inspect.getmembers(sq, inspect.isfunction) if not n.startswith("_") and f.__module__ == sq.__name__]
# full keyword calls (every real-valued parameter spelled out) so that any single one can be replaced by a poison value
FULL = {
    "betting_e_process": (lambda **k: sq.betting_e_process(X, **k), dict(null_mean=0.0, lower=-0.1, upper=0.1, cap=0.75, bet="fixed", fixed_lambda=0.5)),
    "mixture_e_process": (lambda **k: sq.mixture_e_process(X, **k), dict(null_mean=0.0, lower=-0.1, upper=0.1, cap=0.75)),
    "confidence_sequence_betting": (lambda **k: sq.confidence_sequence_betting(X, grid=11, **k), dict(lower=-0.1, upper=0.1, alpha=0.05, cap=0.75, max_cells=4e7)),
    "confidence_sequence_subgaussian": (lambda **k: sq.confidence_sequence_subgaussian(X, **k), dict(sigma=0.03, alpha=0.05)),
    "sprt_gaussian": (lambda **k: sq.sprt_gaussian(X, **k), dict(mu0=0.0, mu1=0.01, sigma=0.03, alpha=0.05, beta=0.2)),
    "e_bh": (lambda **k: sq.e_bh(E, **k), dict(alpha=0.05)), "e_bonferroni": (lambda **k: sq.e_bonferroni(E, **k), dict(alpha=0.05)),
    "e_lond": (lambda **k: sq.e_lond(E, **k), dict(alpha=0.05)), "online_e_bh": (lambda **k: sq.online_e_bh(E, **k), dict(alpha=0.05)),
    "lord_plus_plus": (lambda **k: sq.lord_plus_plus(P, **k), dict(alpha=0.05, w0=0.01)), "saffron": (lambda **k: sq.saffron(P, **k), dict(alpha=0.05, lam=0.5, w0=0.01)),
    "p_to_e": (lambda **k: sq.p_to_e(P, **k), dict(kappa=0.5)),
    "sequential_mean_test": (lambda **k: sq.sequential_mean_test(X, grid=11, **k), dict(null_mean=0.0, lower=-0.1, upper=0.1, alpha=0.05)),
    "sequential_sharpe_bounds": (lambda **k: sq.sequential_sharpe_bounds(X, grid=11, **k), dict(lower=-0.1, upper=0.1, alpha=0.05)),
    "compare_forecasters": (lambda **k: sq.compare_forecasters(L, L[::-1], grid=11, **k), dict(bound=5.0, alpha=0.05)),
    "var_e_process": (lambda **k: sq.var_e_process(L, V, **k), dict(level=0.99, cap=0.75)),
    "es_e_process": (lambda **k: sq.es_e_process(L, V, ES, **k), dict(level=0.975, lam_max=0.75)),
    "joint_var_es_e_process": (lambda **k: sq.joint_var_es_e_process(L, V, ES, **k), dict(level=0.975)),
    "e_detector": (lambda **k: sq.e_detector(np.random.default_rng(1).uniform(0, 1, 50), **k), dict(reference_mean=0.5, lower=0.0, upper=1.0, delta=0.1, alpha=0.01)),
    "dependence_diagnostic": (lambda **k: sq.dependence_diagnostic(P, **k), dict(z=4.0, rho_min=0.3, ks_level=1e-3)),
}
REAL_CASES = [(n, p) for n, f in PUBLIC for p in _real_parameters(f)]
NOT_REAL = [np.complex128(0.5 + 3j), np.complex64(0.2 + 9j), 1 + 0j, float("nan"), float("inf"), -float("inf"), 10**400, "0.5", b"1", True, np.bool_(True), Decimal("sNaN"), [0.5, 0.6], {}]


def test_every_public_level_like_parameter_has_a_base_call():
    assert {n for n, _ in CASES} <= set(BASE), sorted({n for n, _ in CASES} - set(BASE))
    assert {p for _, p in CASES} == LEVEL_NAMES                                     # the audit table really covers each parameter name
    # by SIGNATURE, not by name: any public function with a float-annotated or float-default parameter, however it is named, needs an entry in FULL spelling that parameter out
    missing = [n for n, f in PUBLIC if _real_parameters(f) and n not in FULL]
    assert not missing, missing
    assert not [(n, p) for n, p in REAL_CASES if n not in FULL or p not in FULL[n][1]], "every real-valued parameter must be spelled out in FULL"


@pytest.mark.parametrize("name,param", REAL_CASES)
@pytest.mark.parametrize("bad", NOT_REAL, ids=lambda b: type(b).__name__ + ":" + repr(b)[:14])
def test_every_real_valued_parameter_raises_only_valueerror_on_non_real_or_non_finite_input(name, param, bad):
    call, kw = FULL[name]
    call(**kw)                                                                      # the spelled-out call is itself valid
    with pytest.raises(ValueError):
        call(**(kw | {param: bad}))


@pytest.mark.parametrize("name,param", CASES)
@pytest.mark.parametrize("bad", POISON, ids=lambda b: type(b).__name__ + ":" + repr(b)[:14])
def test_level_like_parameters_raise_only_valueerror(name, param, bad):
    with pytest.raises(ValueError):
        BASE[name](**{param: (bad,) if param == "alpha_levels" else bad})


@pytest.mark.parametrize("name,param", CASES)
@pytest.mark.parametrize("ok", [0.2, Decimal("0.2"), np.float32(0.25), np.array(0.2)], ids=lambda b: type(b).__name__)
def test_valid_levels_of_any_real_type_run(name, param, ok):
    BASE[name](**{param: (ok,) if param == "alpha_levels" else ok})


def test_compare_forecasters_normalises_alpha_and_echoes_a_float():
    out = sq.compare_forecasters(L, L[::-1], 5.0, alpha=Decimal("0.2"), grid=11)
    assert type(out["alpha"]) is float and out["alpha"] == 0.2


@pytest.mark.parametrize("bound", [10**400, float("nan"), float("inf"), "x", [1], 0, -1])
def test_compare_forecasters_bound_refused_with_valueerror(bound):
    with pytest.raises(ValueError):
        sq.compare_forecasters(L, L[::-1], bound, grid=11)


@pytest.mark.parametrize("cap", [1.5, 5.0, -1.0, 0.0, 1.0, float("nan"), 10**400])
def test_mixture_e_process_never_returns_a_nan_process(cap):
    with pytest.raises(ValueError):
        sq.mixture_e_process(np.array([0, 0, 1, 0.2, 0.0]), 0.5, 0.0, 1.0, cap=cap)
    assert np.all(np.isfinite(sq.mixture_e_process(np.array([0, 0, 1, 0.2, 0.0]), 0.5, 0.0, 1.0, cap=0.75).log_e))


# ------------------------------------------------------------------------------------------------------------ API: integer-valued settings
API = SequentialApi(None, None)


@pytest.mark.parametrize("seed", [1.5, 0.1, 2025.9999, float("nan"), -1, True, "7", None, 2**31])
def test_api_simulate_refuses_fractional_or_invalid_seed(seed):
    with pytest.raises(ApiError):
        API.simulate({"study": "peeking", "n_sims": 50, "seed": seed})


@pytest.mark.parametrize("n_sims", [50.5, 60.2])
def test_api_simulate_refuses_fractional_n_sims(n_sims):
    with pytest.raises(ApiError):
        API.simulate({"study": "peeking", "n_sims": n_sims, "seed": 1})


def test_api_every_integer_setting_goes_through_the_integer_check():
    src = (ROOT / "src" / "webapp" / "sequential_api.py").read_text()
    assert not re.search(r"\bint\(_num\(", src), "an int(_num(...)) truncates 1.5 to 1: use _num(..., integer=True)"


def test_api_integer_valued_settings_accept_whole_floats():
    out = API.simulate({"study": "peeking", "n_sims": 50.0, "seed": 3.0})
    assert out["seed"] == 3 and isinstance(out["seed"], int)


# ------------------------------------------------------------------------------------------------------------ S06.0.19: figures come from the report
def test_time_varying_mean_study_is_in_the_report_and_text_is_generated_from_it():
    d = REP["confidence_sequence_time_varying_mean"]
    r = d["ever_missed"]
    t = sq.METHOD_ASSUMPTIONS["confidence_sequence_betting"]["null"]
    assert f"{r['k']} of {r['n']} runs, {100 * r['rate']:.1f}%" in t and d["design"] in t
    assert r["ci95"][0] > d["alpha"]                                                  # outside its assumption the miss rate is distinguishable from alpha, which the text says
    assert "97%" not in t


def test_time_varying_mean_text_follows_the_report_and_degrades_without_it(monkeypatch):
    orig = Path.read_text
    ch = json.loads(json.dumps(REP))
    ch["confidence_sequence_time_varying_mean"]["ever_missed"].update(k=1, n=4, rate=0.25)
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: json.dumps(ch) if self.name == "sequential_simulations.json" else orig(self, *a, **k))
    assert "1 of 4 runs, 25.0%" in sq._time_varying_figure()
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(FileNotFoundError()) if self.name == "sequential_simulations.json" else orig(self, *a, **k))
    assert "see reports/sequential_simulations.json" in sq._time_varying_figure() and not re.search(r"\d%", sq._time_varying_figure())


def test_time_varying_mean_study_is_reproducible_from_the_script_seed():
    from src.validation import sequential_sim as sim
    out = json.loads(json.dumps(sim.confidence_sequence_time_varying_mean(seed=2026 + 11), default=float))
    assert out == REP["confidence_sequence_time_varying_mean"]


def _report_numbers() -> set:
    vals = set()

    def walk(o):
        if isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            for d in (0, 1, 2, 3):
                vals.add(f"{100 * o:.{d}f}")
            vals.add(f"{100 * o:.1f}".rstrip("0").rstrip("."))
    walk(REP)
    return vals


# percentages in docs/sequential_evidence.md outside the generated block that are NOT simulation outputs: parameters of a design or of a procedure, or a level (listed so a new number cannot slip in unnoticed)
DOC_PARAMETERS = {"5", "20", "97.5", "75", "95", "100", "10", "30", "50", "99"}


def test_every_percentage_in_the_sequential_doc_is_a_report_value_a_parameter_or_labelled_historical():
    t = (ROOT / "docs" / "sequential_evidence.md").read_text()
    a, b = t.index("<!-- SIM-GENERATED-START -->"), t.index("<!-- SIM-GENERATED-END -->")
    body = t[:a] + t[b:]
    known = _report_numbers() | DOC_PARAMETERS
    bad = []
    for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s?%", body):
        ctx = body[max(0, m.start() - 700):m.end() + 100]
        if m.group(1) in known or "HISTORICAL" in ctx:
            continue
        bad.append(m.group(0) + " ... " + body[max(0, m.start() - 60):m.start()].replace("\n", " "))
    assert not bad, bad


def test_percentages_in_user_visible_strings_of_the_sequential_modules_are_report_values_or_parameters():
    allowed = {"5": "alpha 0.05 named as the threshold being exceeded", "2": "the 2% of n tie threshold of dependence_diagnostic (a parameter)", "95": "label 'interval 95%'"}
    for rel in ("src/validation/sequential.py", "src/validation/evidence_engine.py", "src/webapp/sequential_api.py", "src/webapp/static/evidence_sequential.js"):
        for i, line in enumerate((ROOT / rel).read_text().splitlines(), 1):
            for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s?%", line):
                assert m.group(1) in allowed or m.group(1) in _report_numbers(), (rel, i, m.group(0))
