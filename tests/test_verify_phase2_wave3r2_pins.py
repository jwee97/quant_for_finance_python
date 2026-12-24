"""Round-2 independent verification of Phase II Wave 3 (D1-D3, D5, D6, D10 re-checks, pin audit, new defect pins).

Written by the round-2 verifier; nothing here is copied from src or from the fixer's tests. Defects found in round 2 are strict xfail pins (each must fail under --runxfail for its stated reason)."""
from __future__ import annotations

import ast
import math
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.validation import assumption_registry as reg
from src.validation import dependent_resampling as dr
from src.validation import dm_tests as dm
from src.validation import inference_adapter as ia
from src.validation import model_confidence_set as mc
from src.validation import selection_leakage as sl
from src.validation import simulation_harness as sh
from src.validation import testing_frontdoor as tf
from src.webapp.api import ApiError
from tests.test_data_health import app  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
VERIFIER_COMMIT, FIX_TIP_PARENT = "86d024e", "ab53ff5"


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True, timeout=60).stdout
    except Exception:       # shallow clone or missing object: the audit is skipped, never silently passed
        pytest.skip("git history for the pin audit is not available")


# ------------------------------------------------------------------------------------------------------------ (1) pin audit
@pytest.mark.parametrize("name", ["math", "leakage", "api_ui"])
def test_round1_verifier_files_changed_only_by_removing_xfail_decorators(name):
    path = f"tests/test_verify_phase2_wave3_{name}.py"
    old, new = ast.parse(_git("show", f"{VERIFIER_COMMIT}:{path}")), ast.parse((ROOT / path).read_text(encoding="utf-8"))

    def strip(tree):
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                n.decorator_list = [d for d in n.decorator_list if "xfail" not in ast.unparse(d)]
        return ast.dump(tree)

    removed = [n.name for n in ast.walk(old) if isinstance(n, ast.FunctionDef) and any("xfail" in ast.unparse(d) for d in n.decorator_list)]
    kept = [n.name for n in ast.walk(new) if isinstance(n, ast.FunctionDef) and any("xfail" in ast.unparse(d) for d in n.decorator_list)]
    assert strip(old) == strip(new), "a body, an assertion or an import of a round-1 pin changed"
    assert len(removed) - len(kept) == {"math": 6, "leakage": 5, "api_ui": 5}[name]
    assert kept == (["test_pin_documented_divergence_between_the_two_stationary_generators_is_false"] if name == "math" else [])


def test_the_one_remaining_round1_xfail_is_a_retired_claim_and_its_replacement_is_faithful():
    """D4 pin: the interface docstring no longer claims 'different random-draw order', so the pin's first assertion fails: a retired claim, not a hidden defect. The replacement asserts the same fact the pin proved."""
    from src.probability import resampling as rs
    from src.validation import robustness as rb

    same = (rs.stationary_indices(500, 10.0, np.random.default_rng(3)) == rb.stationary_bootstrap_indices(500, 10.0, np.random.default_rng(3))).all()
    assert same
    assert "different random-draw order" not in " ".join(dr.__doc__.split())
    assert "identical index sets" in " ".join(dr.__doc__.split())


def test_older_test_edits_audited():
    """The fixer's edits to older tests: (a) hypothesis early return on a degenerate shifted series, (b) browser test word 'bibliographic', (c) reference-match test rewritten."""
    diff = _git("diff", f"{VERIFIER_COMMIT}..{FIX_TIP_PARENT}", "--", "tests/test_inference_dm.py", "tests/test_inference_browser.py")
    assert 'if rsh["degenerate"]:' in diff and '"bibliographic"' in diff
    # (a) faithful: a shift of 5.0 can absorb a 3.5e-62 difference (data really become constant): reproduce
    assert np.array_equal(np.array([3.5e-62, 0.0]) + 5.0, np.array([5.0, 5.0]))


# ------------------------------------------------------------------------------------------------------------ (3) D1: quadratic-spectral weights vs my own formula
def _qs(k, S):
    x = 6.0 * math.pi * (k / S) / 5.0
    return 25.0 / (12.0 * math.pi ** 2 * (k / S) ** 2) * (math.sin(x) / x - math.cos(x))


@pytest.mark.parametrize("S", [0.5, 1.0, 2.0, 7.5, 40.0])
def test_qs_weights_equal_my_formula_at_positive_bandwidth(S):
    ks = np.arange(1, 30)
    assert np.allclose(dm.kernel_weights("qs", ks, S), [_qs(k, S) for k in ks], atol=1e-12)


@pytest.mark.parametrize("S", [0.0, -1.0, 1e-9, 1e-3])
def test_qs_weights_at_bandwidth_zero_are_the_limit_zero(S):
    """lim_{S->0} w(k/S) = 0 for every k >= 1 (the amplitude of the oscillation is 25 / (12 pi^2 z^2) -> 0): variance-only."""
    ks = np.arange(1, 20)
    assert np.allclose(dm.kernel_weights("qs", ks, S), 0.0, atol=1e-5)
    assert np.allclose([abs(_qs(k, max(S, 1e-9))) for k in ks], 0.0, atol=1e-5)


def test_qs_dm_at_h1_equals_the_variance_only_statistic_computed_by_me():
    rng = np.random.default_rng(5)
    a, b = rng.standard_normal(150) ** 2, rng.standard_normal(150) ** 2
    d = a - b
    n = len(d)
    for hln in (False, True):
        r = dm.diebold_mariano(a, b, horizon=1, kernel="qs", hln=hln)
        stat = d.mean() / math.sqrt(((d - d.mean()) ** 2).mean() / n)
        stat *= math.sqrt((n + 1 - 2) / n) if hln else 1.0
        assert not r["degenerate"] and r["statistic"] == pytest.approx(stat, rel=1e-10)


def test_qs_with_a_positive_bandwidth_matches_my_long_run_variance():
    rng = np.random.default_rng(6)
    d = np.convolve(rng.standard_normal(260), [1.0, 0.6, 0.3])[:240]
    n = len(d)
    c = d - d.mean()
    lrv = float(c @ c) / n + 2.0 * sum(_qs(k, 5.0) * float(c[k:] @ c[:-k]) / n for k in range(1, n))
    assert dm.long_run_covariance(d, 5.0, "qs")[0, 0] == pytest.approx(lrv, rel=1e-9)


# ------------------------------------------------------------------------------------------------------------ (3) D2: MCS ties
@pytest.mark.parametrize("stat", ["T_R", "T_max"])
def test_mcs_identical_noisy_models_all_kept_with_p_one(stat):
    e = np.random.default_rng(0).standard_normal(120) ** 2
    r = mc.model_confidence_set(np.column_stack([e, e, e]), 0.10, stat, 199, seed=1)
    assert len(r["members"]) == 3 and all(p == 1.0 for p in r["mcs_pvalues"].values())


@pytest.mark.parametrize("stat", ["T_R", "T_max"])
def test_mcs_still_eliminates_a_noisy_dominated_model_among_identical_ones(stat):
    rng = np.random.default_rng(0)
    e = rng.standard_normal(120) ** 2
    r = mc.model_confidence_set(np.column_stack([e, e, e + 3.0 + 0.1 * rng.standard_normal(120)]), 0.10, stat, 199, seed=1)
    assert r["members"] == ["model_0", "model_1"] and r["mcs_pvalues"]["model_2"] < 0.10


@pytest.mark.parametrize("stat", ["T_R", "T_max"])
@pytest.mark.xfail(strict=True, reason="D11 (round 2): a model dominated by an EXACT constant margin (loss differential with zero variance, e.g. e+3 against e) is never eliminated: with every pair variance zero the tie rule sets p = 1 without checking that the observed differences are zero, so a deterministic dominance reads as a tie")
def test_pin_mcs_eliminates_a_model_dominated_by_a_constant_margin(stat):
    e = np.random.default_rng(0).standard_normal(100) ** 2
    r = mc.model_confidence_set(np.column_stack([e, e, e + 3.0]), 0.10, stat, 199, seed=1)
    assert "model_2" not in r["members"]


def test_mcs_deterministic_given_seed_and_refuses_bad_seeds():
    L = np.random.default_rng(1).standard_normal((60, 3)) ** 2
    assert mc.model_confidence_set(L, n_boot=99, seed=4) == mc.model_confidence_set(L, n_boot=99, seed=4)
    for bad in (None, True, 1.5, -1, "3", np.float64(2.0), np.True_):
        with pytest.raises(ValueError):
            mc.model_confidence_set(L, n_boot=99, seed=bad)


# ------------------------------------------------------------------------------------------------------------ (3) D3: Storey lambda
def test_storey_lambda_battery():
    p = [0.001, 0.01, 0.2, 0.5, 0.9]
    for lam in (1.0, 1, 1.0000001, -0.1, float("nan"), float("inf"), True, "0.5"):
        for m in ("storey", "saffron"):
            with pytest.raises(dm.InferenceError):
                tf.multiple_testing(m, p=p, lam=lam)
    for lam in (0.5, np.float64(0.5), 0.999999):
        assert np.isfinite(tf.multiple_testing("storey", p=p, lam=lam).adjusted_p).all()


@pytest.mark.xfail(strict=True, reason="D13 (round 2, minor): lam=[0.5] / np.array([0.5]) escape the lam check as a raw TypeError instead of InferenceError (float() of a sequence); the HTTP route is protected by its own numeric check")
def test_pin_storey_lambda_sequence_is_an_inference_error():
    with pytest.raises(dm.InferenceError):
        tf.multiple_testing("storey", p=[0.1, 0.9], lam=[0.5])


def test_repo_storey_with_fixed_lambda_equals_my_own_implementation():
    from tests.verify_wave3r2_storey import my_storey_q

    rng = np.random.default_rng(8)
    for _ in range(25):
        p = np.where(rng.random(80) < 0.3, rng.random(80) ** 4, rng.random(80))
        q, pi0 = my_storey_q(p, 0.5)
        r = tf.multiple_testing("storey", p=p.tolist(), lam=0.5, alpha=0.1)
        assert np.allclose(r.adjusted_p, q, atol=1e-12) and r.extras["pi0"] == pytest.approx(pi0)


# ------------------------------------------------------------------------------------------------------------ (3) D5: references
# bibliographic facts looked up by the round-2 verifier on api.crossref.org (title, volume, issue, pages, year): bibliographic only, no content verified
VERIFIED = {
    "Diebold & Mariano (1995)": ("13", "3", "253-263", "1995"), "Giacomini & White (2006)": ("74", "6", "1545-1578", "2006"), "Hansen, Lunde & Nason (2011)": ("79", "2", "453-497", "2011"),
    "Politis & Romano (1994)": ("89", "428", "1303-1313", "1994"), "Romano & Wolf (2005)": ("73", "4", "1237-1282", "2005"), "Wang & Ramdas (2022)": ("84", "3", "822-852", "2022"),
    "Vovk & Wang (2021)": ("49", "3", "1736-1754", "2021"), "Barber & Candes (2015)": ("43", "5", "2055-2085", "2015"), "Clark & West (2007)": ("138", "1", "291-311", "2007"),
    "Harvey, Leybourne & Newbold (1997)": ("13", "2", "281-291", "1997"), "Politis & White (2004)": ("23", "1", "53-70", "2004"), "Hochberg (1988)": ("75", "4", "800-802", "1988"),
    "Storey (2002)": ("64", "3", "479-498", "2002"), "Benjamini & Yekutieli (2001)": ("29", "4", "1165-1188", "2001"), "Benjamini & Hochberg (1995)": ("57", "1", "289-300", "1995"),
    "Javanmard & Montanari (2018)": ("46", "2", "526-554", "2018"),
}
EXPECT_UNVERIFIED = {"Holm (1979)", "Xu & Ramdas (2024)", "Ramdas, Zrnic, Wainwright & Jordan (2018)"}   # Crossref did not return them in round 2 either (Holm 1979 and the two proceedings papers)


def _refs():
    seen = {}
    for e in reg.REGISTRY.values():
        for r in e["references"]:
            seen[r["citation"]] = r
    return list(seen.values())


def test_every_bibliographic_reference_matches_the_facts_i_looked_up_and_nothing_is_above_bibliographic():
    refs = _refs()
    assert len(refs) == 19
    for r in refs:
        key = next((k for k in list(VERIFIED) + list(EXPECT_UNVERIFIED) if r["citation"].startswith(k)), None)
        assert key, r["citation"]
        assert r["verification_level"] in ("bibliographic", "unverified")       # nothing above 'bibliographic'
        assert r["label"] in ("bibliographic", "UNVERIFIED REFERENCE")
        if key in EXPECT_UNVERIFIED:
            assert r["verification_level"] == "unverified" and r["label"] == "UNVERIFIED REFERENCE" and r["source"] == "unlisted_unverified" and r["note"]
        else:
            vol, iss, pages, year = VERIFIED[key]
            assert r["verification_level"] == "bibliographic"
            assert f"({year})" in r["citation"] and f"{vol}({iss}):{pages}" in r["citation"].replace(" ", ""), r["citation"]
            assert r["source"] in ("requirements_table", "crossref")
            if r["source"] == "crossref":
                assert r["doi"] and r["doi"].startswith("10.")


def test_method_to_source_attribution():
    cites = {k: " ".join(r["citation"] for r in reg.REGISTRY[k]["references"]) for k in reg.REGISTRY}
    assert "Benjamini & Hochberg (1995)" in cites["mt_bh"] and "Benjamini & Yekutieli" in cites["mt_by"] and "Hochberg (1988)" in cites["mt_hochberg"]
    assert "Xu & Ramdas" in cites["mt_e_lond"] and "Wang & Ramdas" in cites["mt_e_bh"] and "Storey" in cites["mt_storey"]
    assert "Hansen, Lunde & Nason" in cites["mcs"] if "mcs" in cites else True


def test_clark_west_registry_doi_is_the_working_paper_and_says_so():
    r = next(x for x in _refs() if x["citation"].startswith("Clark & West"))
    assert r["doi"] == "10.2139/ssrn.874146" and "working-paper" in r["note"]      # the journal DOI is 10.1016/j.jeconom.2006.05.023 (confirmed by me); the registry does not give it, but does not hide the mismatch


@pytest.mark.xfail(strict=True, reason="D14 (round 2): at the merge tip tests/test_inference_testing_frontdoor.py::test_references_are_not_invented_they_match_the_requirements_table FAILS: the registry cites Romano & Wolf (2005) from 'requirements_table' but the tracker merge removed that citation from the CSV row, so the shipped evidence command does not pass")
def test_pin_every_requirements_table_reference_is_present_in_the_csv():
    rows = (ROOT / "tracking" / "phase_ii_requirements.csv").read_text(encoding="utf-8")
    for r in _refs():
        if r["source"] == "requirements_table":
            authors, year = r["citation"].split(" (")[0], r["citation"].split(" (")[1][:4]
            assert any(year in w for w in (rows[i.start():i.start() + len(authors) + 40] for i in re.finditer(re.escape(authors), rows))), r["citation"]


# ------------------------------------------------------------------------------------------------------------ (3) D6: seeds at every seeded public entry point
SEEDED_MODULES = ["dependent_resampling", "model_confidence_set", "selection_leakage", "simulation_harness"]


def _public_seeded(module):
    tree = ast.parse((ROOT / "src" / "validation" / f"{module}.py").read_text(encoding="utf-8"))
    return [n for n in tree.body if isinstance(n, ast.FunctionDef) and not n.name.startswith("_") and "seed" in [a.arg for a in n.args.args + n.args.kwonlyargs]]


def test_ast_every_public_seeded_function_of_the_wave3_modules_carries_explicit_seed():
    seen = 0
    for m in SEEDED_MODULES:
        for f in _public_seeded(m):
            seen += 1
            assert any("explicit_seed" in ast.unparse(d) for d in f.decorator_list), f"{m}.{f.name}"
    assert seen >= 9
    # known exceptions, listed so that a new undecorated entry point fails this test
    undecorated = {(m, f.name) for m in ("inference_adapter", "testing_frontdoor", "dm_tests") for f in _public_seeded(m) if not any("explicit_seed" in ast.unparse(d) for d in f.decorator_list)}
    assert undecorated == {("inference_adapter", "series_interval")}


BAD_SEEDS = [None, True, np.True_, 1.5, 2.0, np.float64(2.0), -1, np.int64(-1), "3", [3]]
GOOD_SEEDS = [3, np.int64(3), np.int32(3), np.uint8(3)]


def _calls():
    x = np.random.default_rng(0).standard_normal(120)
    L = np.random.default_rng(0).standard_normal((40, 3)) ** 2
    X = np.random.default_rng(1).standard_normal((60, 3))
    y = X[:, 0] + np.random.default_rng(2).standard_normal(60)
    task = lambda rng, **k: {"a": bool(rng.random() < 0.5)}      # noqa: E731
    return {
        "mcs": lambda s: mc.model_confidence_set(L, n_boot=20, seed=s),
        "dr.bootstrap_means": lambda s: dr.bootstrap_means(L, 20, 5.0, s),
        "dr.dependent_interval": lambda s: dr.dependent_interval(x, "mean", "stationary", n_boot=20, seed=s),
        "dr.bootstrap_distribution": lambda s: dr.bootstrap_distribution(x, "mean", "stationary", n_boot=20, seed=s),
        "dr.resample_indices": lambda s: dr.resample_indices(50, "stationary", 5.0, s),
        "dr.wild_multipliers": lambda s: dr.wild_multipliers(10, "rademacher", s),
        "sl.selection_leakage_test": lambda s: sl.selection_leakage_test(sl.clean_screen, X, y, 40, 3, s),
        "sl.scramble_rows": lambda s: sl.scramble_rows(X, y, 30, s),
        "ia.series_interval(stationary)": lambda s: ia.series_interval(x, "mean", "stationary", n_boot=20, seed=s),
        "sh.run_study": lambda s: sh.run_study("t", task, 4, seed=s),
    }


@pytest.mark.parametrize("name", list(_calls()))
def test_every_seeded_entry_point_refuses_none_bool_float_negative_str_and_accepts_numpy_ints(name):
    f = _calls()[name]
    for bad in BAD_SEEDS:
        with pytest.raises(ValueError):
            f(bad)
    for good in GOOD_SEEDS:
        f(good)


@pytest.mark.xfail(strict=True, reason="D12 (round 2): the front door's romano_wolf passes options['seed'] straight to stats.romano_wolf: seed=None draws operating-system entropy (two identical calls differ), seed=True is accepted as 1, and float/str seeds escape as raw TypeError")
def test_pin_front_door_romano_wolf_refuses_bad_seeds():
    R = np.random.default_rng(3).standard_normal((60, 3))
    for bad in (None, True, 1.5, "3"):
        with pytest.raises(ValueError):
            tf.multiple_testing("romano_wolf", returns=R, n_boot=50, seed=bad)


def test_front_door_romano_wolf_is_deterministic_with_an_explicit_seed():
    R = np.random.default_rng(3).standard_normal((60, 3))
    a = tf.multiple_testing("romano_wolf", returns=R, n_boot=50, seed=5).adjusted_p
    assert a == tf.multiple_testing("romano_wolf", returns=R, n_boot=50, seed=5).adjusted_p


# ------------------------------------------------------------------------------------------------------------ (3) D10: evidence class in replies
def post(app, route, body):  # noqa: F811
    return app.extra_post[f"/api/inference/{route}"](body)


def test_every_multiple_testing_reply_carries_the_registry_evidence_class(app):  # noqa: F811
    cls = {}
    for m, kw in {"bh": {"p": [0.001, 0.2, 0.7]}, "by": {"p": [0.001, 0.2, 0.7]}, "holm": {"p": [0.001, 0.2, 0.7]}, "storey": {"p": [0.001, 0.01, 0.5, 0.7, 0.9]}, "e_bh": {"e": [30.0, 1.0, 0.2]}}.items():
        r = post(app, "multiple_testing", {"method": m, **kw})
        assert r["evidence_class"].startswith(reg.REGISTRY[f"mt_{m}"]["evidence_class"]), m
        cls[m] = r["evidence_class"].split()[0]
    assert cls["bh"] == "theorem" and cls["storey"] == "simulation"
    assert reg.REGISTRY["mt_storey"]["failure_modes"] and any("equicorrelation" in f for f in reg.REGISTRY["mt_storey"]["failure_modes"])


def test_docs_and_registry_state_that_storey_does_not_control_fdr_under_dependence():
    doc = (ROOT / "docs" / "inference_foundations.md").read_text(encoding="utf-8")
    assert "Storey q-values do NOT" in doc and "equicorrelation 0.5" in doc
    assert "strong dependence" in tf.SPECS["storey"]["invalid"] and "asymptotic" in tf.SPECS["storey"]["error_rate"]


def test_api_rejects_storey_lambda_one_and_qs_default_lag_and_mcs_identical(app):  # noqa: F811
    with pytest.raises(ApiError):
        post(app, "multiple_testing", {"method": "storey", "p": [0.1, 0.9], "lam": 1.0})
    A = (np.random.default_rng(0).standard_normal(60) ** 2).tolist()
    B = (np.random.default_rng(1).standard_normal(60) ** 2).tolist()
    r = post(app, "forecast_comparison", {"test": "dm", "loss_a": A, "loss_b": B, "kernel": "qs"})
    assert not r.get("degenerate") and r["statistic"] is not None
    assert len(post(app, "mcs", {"losses": [[1.0, 1.0]] * 30, "n_boot": 99})["members"]) == 2
