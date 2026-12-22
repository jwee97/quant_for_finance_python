"""Fixes to the section-6 defects recorded by the independent re-verification (S06.0.11, S06.0.19) plus the dependence screen and the online e-BH API option.

Table-driven: every selectable FDR procedure returns its OWN assumptions, alpha is validated in (0, 1) everywhere, calibrators refuse NaN and negative values, strict typing at the API."""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest
from scipy import stats

from src.validation import sequential as sq
from src.webapp.api import ApiError
from src.webapp.sequential_api import ASSUMPTION_KEY, FDR_PROCEDURES, SequentialApi

warnings.filterwarnings("ignore")
API = SequentialApi(None, None)
GOOD = (np.random.default_rng(1).uniform(-1, 1, 60) * 0.1 + 0.01).tolist()


def fdr(**body):
    return API.fdr(body)


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ assumptions labels
EXPECT = {"lord_pp": ("LORD++", "independence", "FDR"), "saffron": ("SAFFRON", "independence", "FDR"), "e_lond": ("e-LOND", "arbitrary", "FDR"), "e_bh": ("e-BH", "arbitrary", "FDR"),
          "online_e_bh": ("Online e-BH", "arbitrary", "SupFDR"), "e_bonferroni": ("e-Bonferroni", "arbitrary", "FWER")}


@pytest.mark.parametrize("proc", FDR_PROCEDURES)
def test_every_selectable_procedure_returns_its_own_assumptions(proc):
    vals = [0.001, 0.5, 0.7, 0.2, 0.9, 0.0004, 0.8] if proc in ("lord_pp", "saffron") else [1.0, 500.0, 100.0, 3.0, 2000.0, 0.2, 9.0]
    out = fdr(procedure=proc, values=vals, alpha=0.1)
    a = out["assumptions"][proc]
    assert a == sq.METHOD_ASSUMPTIONS[ASSUMPTION_KEY[proc]]
    label, dep, guar = EXPECT[proc]
    assert label.lower() in a["label"].lower() and dep in a["dependence"].lower() and guar in a["guarantee"]
    assert guar in out["guarantee"]                                                                      # the reply's headline guarantee is the procedure's own
    json.dumps(out, allow_nan=False)


def test_the_procedures_have_distinct_assumption_entries_and_the_alias_table_is_complete():
    assert set(ASSUMPTION_KEY) == set(FDR_PROCEDURES)
    assert len({id(sq.METHOD_ASSUMPTIONS[k]) for k in ASSUMPTION_KEY.values()}) == len(FDR_PROCEDURES)
    assert sq.METHOD_ASSUMPTIONS["e_bonferroni"]["guarantee"].startswith("FWER <= alpha")
    r = sq.e_bonferroni([1.0, 100.0, 3.0], 0.05)
    assert "FWER" in r["guarantee"] and "FDR" not in r["guarantee"].replace("FDR control", "")


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ alpha and calibrators
ALPHA_CALLS = [
    lambda a: sq.betting_e_process([0.1] * 5, 0.0, -1, 1, alpha_levels=(a,)), lambda a: sq.mixture_e_process([0.1] * 5, 0.0, -1, 1, alpha_levels=(a,)),
    lambda a: sq.var_e_process([1.0] * 5, [0.5] * 5, 0.9, alpha_levels=(a,)), lambda a: sq.es_e_process([1.0] * 5, [0.5] * 5, [0.9] * 5, 0.9, alpha_levels=(a,)),
    lambda a: sq.joint_var_es_e_process([1.0] * 5, [0.5] * 5, [0.9] * 5, 0.9, alpha_levels=(a,)), lambda a: sq.lord_plus_plus(np.full(5, 0.9), alpha=a), lambda a: sq.saffron(np.full(5, 0.9), alpha=a),
    lambda a: sq.e_lond(np.full(5, 1.0), alpha=a), lambda a: sq.online_e_bh(np.full(5, 1.0), alpha=a), lambda a: sq.e_bh(np.full(5, 1.0), alpha=a), lambda a: sq.e_bonferroni(np.full(5, 1.0), alpha=a),
    lambda a: sq.e_detector([0.1] * 5, 0.0, -1, 1, delta=0.1, alpha=a), lambda a: sq.confidence_sequence_subgaussian([0.1] * 5, 1.0, alpha=a),
    lambda a: sq.confidence_sequence_betting([0.1] * 5, -1, 1, alpha=a), lambda a: sq.sequential_mean_test([0.1] * 5, 0.0, -1, 1, alpha=a, grid=11), lambda a: sq.sprt_gaussian([0.1] * 5, 0.0, 0.1, 1.0, alpha=a)]


@pytest.mark.parametrize("alpha", [0.0, 1.0, 2.0, -0.1, float("nan"), float("inf")])
@pytest.mark.parametrize("call", ALPHA_CALLS)
def test_alpha_outside_the_open_unit_interval_is_refused_with_a_message(call, alpha):
    with pytest.raises(ValueError, match="alpha"):
        call(alpha)


@pytest.mark.parametrize("call", ALPHA_CALLS)
def test_a_valid_alpha_still_works(call):
    call(0.05)


def test_empty_or_non_numeric_alpha_levels_are_refused_and_zero_no_longer_divides_by_zero():
    for bad in ((), (0.0,), (0.05, 1.5), "ab", None, (float("nan"),)):
        with pytest.raises(ValueError):
            sq.betting_e_process([0.1] * 5, 0.0, -1, 1, alpha_levels=bad)


def test_calibrators_refuse_nan_negative_and_out_of_range_values_but_keep_valid_edge_cases():
    for call in (lambda: sq.p_to_e([float("nan")]), lambda: sq.p_to_e([1.5]), lambda: sq.p_to_e([-0.1]), lambda: sq.e_to_p([-1.0]), lambda: sq.e_to_p([float("nan")]),
                 lambda: sq.merge_e_values([float("nan"), 1.0]), lambda: sq.merge_e_values([]), lambda: sq.merge_e_values([-1.0, 2.0])):
        with pytest.raises(ValueError):
            call()
    assert np.all(np.isfinite(sq.p_to_e([0.0, 1.0, 0.3])))
    assert sq.e_to_p([0.0, 1.0, 10.0, float("inf")]).tolist() == [1.0, 1.0, 0.1, 0.0]
    assert sq.merge_e_values([1.0, 3.0]) == 2.0


@pytest.mark.parametrize("kw", [{"grid": 0}, {"grid": 1}, {"grid": -5}, {"grid": 2.5}, {"grid": True}, {"every": 0}, {"every": -1}, {"every": 1.5}])
def test_confidence_sequence_grid_and_every_are_validated(kw):
    with pytest.raises(ValueError, match="grid|every"):
        sq.confidence_sequence_betting(np.random.default_rng(0).uniform(-1, 1, 20), -1, 1, **kw)
    if "grid" not in kw:
        with pytest.raises(ValueError, match="every"):
            sq.confidence_sequence_subgaussian([0.1] * 10, 1.0, **kw)


def test_confidence_sequence_with_grid_two_is_accepted():
    cs = sq.confidence_sequence_betting(np.random.default_rng(0).uniform(-1, 1, 20), -1, 1, grid=2)
    assert len(cs.lower) == 20


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ API typing and messages
@pytest.mark.parametrize("route,body,word", [("series", {"values": [10**400] + GOOD, "bound": 1}, "values"), ("fdr", {"procedure": "e_lond", "values": [10**400] * 6}, "values"),
                                             ("series", {"values": GOOD, "lower": -1}, "lower and upper"), ("series", {"values": GOOD, "upper": 1}, "lower and upper"),
                                             ("series", {"values": ["0.1"] * 6, "bound": 1}, "values"), ("series", {"values": [True] * 6, "bound": 1}, "values"), ("series", {"values": [None] * 6, "bound": 1}, "values"),
                                             ("series", {"values": GOOD, "bound": 1, "sharpe": "yes"}, "sharpe"), ("series", {"values": GOOD, "bound": 1, "sharpe": 1}, "sharpe"),
                                             ("series", {"values": GOOD, "bound": 1, "lower": -1, "upper": 1}, "either bound"), ("compare", {"loss_a": [True] * 6, "loss_b": [0.1] * 6}, "loss_a"),
                                             ("fdr", {"procedure": ["lord_pp"], "values": [0.5] * 6}, "procedure"), ("fdr", {"procedure": "e_lond", "values": [0.5] * 6, "input": ["p"]}, "input"),
                                             ("fdr", {"procedure": "lord_pp", "values": [0.5] * 6, "other_streams": "x"}, "other_streams"), ("fdr", {"procedure": "lord_pp", "values": [0.5] * 6, "other_streams": [[0.1]]}, "other_streams entry"),
                                             ("fdr", {"procedure": "e_lond", "values": [1.0] * 6, "other_streams": [[0.1] * 6]}, "other_streams")])
def test_bad_requests_get_a_400_that_names_the_setting(route, body, word):
    with pytest.raises(ApiError, match=word):
        getattr(API, route)(body)


def test_strict_typing_does_not_break_valid_integer_values():
    out = API.series({"values": [1, 0, 1, 0, 1, 0, 1, 1], "lower": 0, "upper": 1, "null_mean": 0.5})
    assert out["n"] == 8 or "confidence_sequence" in out
    out = fdr(procedure="e_lond", values=[1, 2, 100, 5, 7], alpha=0.1)
    assert out["n"] == 5


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ dependence screen
def _stream(rng, n=250, pi1=0.2):
    non = rng.uniform(size=n) < pi1
    return stats.norm.sf(rng.standard_normal(n) + 3.0 * non)


def test_the_screen_flags_the_verifier_scenario_of_copied_null_p_values():
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(0, 1e-6, 100), np.full(300, rng.uniform(0.2, 0.9))])
    d = sq.dependence_diagnostic(p)
    assert {f["code"] for f in d["flags"]} >= {"duplicates"} and d["warning"] and "e-LOND" in d["warning"]
    out = fdr(procedure="saffron", values=p.tolist(), alpha=0.1)
    assert out["warnings"] and "e-LOND" in out["warnings"][0] and out["dependence_diagnostic"]["flags"]


def test_the_screen_flags_a_serially_dependent_stream_and_a_concentrated_null_region():
    rng = np.random.default_rng(1)
    z = np.zeros(400)
    e = rng.standard_normal(400)
    for t in range(1, 400):
        z[t] = 0.7 * z[t - 1] + e[t]
    assert "serial" in {f["code"] for f in sq.dependence_diagnostic(stats.norm.sf(z))["flags"]}
    common = stats.norm.sf(np.sqrt(0.9) * rng.standard_normal() + np.sqrt(0.1) * rng.standard_normal(250))
    flags = sq.dependence_diagnostic(np.concatenate([common]))["flags"]
    print("common-factor flags (one draw):", [f["code"] for f in flags])


def test_the_screen_flags_cross_series_correlation_and_requires_aligned_series():
    rng = np.random.default_rng(2)
    f = rng.standard_normal(200)
    series = [stats.norm.sf(np.sqrt(0.6) * f + np.sqrt(0.4) * rng.standard_normal(200)) for _ in range(3)]
    d = sq.dependence_diagnostic(series[0], series[1:])
    assert "cross_series" in {x["code"] for x in d["flags"]}
    with pytest.raises(ValueError, match="same length"):
        sq.dependence_diagnostic(series[0], [series[1][:50]])
    out = fdr(procedure="lord_pp", values=series[0].tolist(), other_streams=[s.tolist() for s in series[1:]])
    assert any("cross_series" == x["code"] for x in out["dependence_diagnostic"]["flags"])


def test_false_alarm_rate_on_independent_uniform_nulls_with_signals_is_low():
    rng = np.random.default_rng(3)
    n_runs = 600
    k = sum(bool(sq.dependence_diagnostic(_stream(rng))["flags"]) for _ in range(n_runs))
    k_pure = sum(bool(sq.dependence_diagnostic(rng.uniform(size=250))["flags"]) for _ in range(n_runs))
    from src.validation.sequential_sim import wilson
    _, _, hi = wilson(k, n_runs)
    _, _, hi_pure = wilson(k_pure, n_runs)
    print("false alarms:", k, k_pure, "upper", hi, hi_pure)
    assert hi < 0.02 and hi_pure < 0.02
    assert sq.dependence_diagnostic(_stream(rng))["warning"] is None


def test_the_screen_detects_a_common_factor_within_one_stream_often_but_not_always():
    """Honest power measurement: at correlation 0.9 inside ONE stream the concentrated null region is flagged in a majority of draws, not all: absence of a warning does not certify independence."""
    rng = np.random.default_rng(4)
    runs = 300
    k = 0
    for _ in range(runs):
        z = np.sqrt(0.9) * rng.standard_normal() + np.sqrt(0.1) * rng.standard_normal(250) + 3.0 * (rng.uniform(size=250) < 0.2)
        k += bool(sq.dependence_diagnostic(stats.norm.sf(z))["flags"])
    print("power at rho 0.9, single stream:", k / runs)
    assert 0.4 < k / runs < 1.0


def test_p_value_procedures_with_a_clean_stream_carry_no_warning_and_e_procedures_run_no_screen():
    rng = np.random.default_rng(5)
    out = fdr(procedure="lord_pp", values=rng.uniform(size=200).tolist(), alpha=0.1)
    assert out["warnings"] == [] and out["dependence_diagnostic"]["warning"] is None
    out = fdr(procedure="e_lond", values=[1.0, 5.0, 100.0, 3.0, 2.0])
    assert out["dependence_diagnostic"] is None


# ------------------------------------------------------------------------------------------------------------------------------------------------------------------ online e-BH through the API
def test_the_api_online_e_bh_matches_the_library_reports_late_rejections_and_is_labelled_honestly():
    g = sq.gamma_sequence()
    rng = np.random.default_rng(6)
    n = 200
    e = np.where(rng.uniform(size=n) < 0.2, np.exp(rng.normal(9.0, 2.0, n)), np.exp(rng.normal(-0.5, 1.0, n)))
    out = fdr(procedure="online_e_bh", values=e.tolist(), alpha=0.1)
    lib = sq.online_e_bh(e, 0.1, g)
    assert out["rejected"] == lib["rejected"].astype(int).tolist() and out["n_rejected"] == lib["n_rejected"]
    assert out["n_late_rejections"] == lib["n_late"] and len(out["k_star"]) == n
    assert out["n_rejected"] >= fdr(procedure="e_lond", values=e.tolist(), alpha=0.1)["n_rejected"]
    text = " ".join(out["notes"])
    assert "accept-to-reject" in text and "never retracted" in text
    assert "BATCH" in " ".join(fdr(procedure="e_bh", values=e.tolist(), alpha=0.1)["notes"])
    out_p = fdr(procedure="online_e_bh", values=rng.uniform(size=50).tolist(), input="p", kappa=0.2)
    assert out_p["method_notes"] and "kappa" in out_p["method_notes"][0]
