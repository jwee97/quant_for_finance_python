"""The benchmark harness and the optimisations it measures: every optimised method returns the same numbers as the implementation it replaced (bit-identical, or within the stated tolerance), and the
BLAS context behaves (restores what it found, also with overlapping holders)."""

from __future__ import annotations

import json
import threading

import numpy as np
import pytest
from scipy.special import logsumexp as scipy_lse

from scripts import benchmark_methods as bm
from scripts import benchmark_reference as ref
from src.models import regime_bayes as rb
from src.utils import threads
from src.validation import sequential as sq


def test_fingerprint_is_stable_sensitive_to_one_bit_and_walks_nested_results():
    a = {"x": np.arange(5.0), "y": [1, 2.5, "s"], "z": {"k": np.array([[1.0, 2.0]])}}
    b = {"z": {"k": np.array([[1.0, 2.0]])}, "y": [1, 2.5, "s"], "x": np.arange(5.0)}
    assert bm.fingerprint(a) == bm.fingerprint(b)
    c = {**a, "x": np.nextafter(np.arange(5.0), 10.0)}
    assert bm.fingerprint(c) != bm.fingerprint(a)
    assert bm.fingerprint(np.array([1.0])) != bm.fingerprint(np.array([[1.0]]))


def test_max_difference_reports_absolute_and_relative_and_flags_structure_changes():
    assert bm.max_difference({"a": np.array([1.0, 2.0])}, {"a": np.array([1.0, 2.0])}) == (0.0, 0.0)
    ab, rel = bm.max_difference(np.array([100.0, 1.0]), np.array([100.0, 1.0 + 1e-9]))
    assert ab == pytest.approx(1e-9) and rel == pytest.approx(1e-9, rel=1e-3)
    assert bm.max_difference([1.0, 2.0], [1.0]) == (float("inf"), float("inf"))
    assert bm.max_difference(np.array([np.nan, 1.0]), np.array([np.nan, 1.0])) == (0.0, 0.0)


@pytest.mark.parametrize("seed", range(12))
def test_vectorised_confidence_sequence_is_bit_identical_to_the_loop_it_replaced(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(3, 250))
    x = np.clip(rng.uniform(-1, 1, n) * rng.uniform(0.1, 1.0) + rng.uniform(-0.6, 0.6), -1, 1)
    for every in (1, 4):
        for grid in (3, 41, 201):
            a = sq.confidence_sequence_betting(x, -1.0, 1.0, 0.05, grid, every=every)
            b = ref.confidence_sequence_betting(x, -1.0, 1.0, 0.05, grid, every=every)
            for k in ("times", "lower", "upper", "estimate"):
                assert np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True), (seed, every, grid, k)


@pytest.mark.parametrize("seed", range(6))
def test_blocked_evaluation_is_bit_identical_for_any_block_size_and_every_and_spacing(seed):
    rng = np.random.default_rng(100 + seed)
    T = int(rng.integers(1, 260))
    x = np.clip(rng.uniform(-1, 1, T) * rng.uniform(0.1, 1.0) + rng.uniform(-0.5, 0.5), -1, 1)
    for every in (1, 3, 7):
        for grid in (1, 5, 41, 201):
            for block in (1, 50, 333, 10**9):
                for spacing in ("linear", "log"):
                    a = sq.confidence_sequence_betting(x, -1.0, 1.0, 0.05, grid, every=every, block_cells=block, spacing=spacing)
                    b = ref.confidence_sequence_betting(x, -1.0, 1.0, 0.05, grid, every=every, spacing=spacing)
                    for k in ("times", "lower", "upper", "estimate"):
                        assert np.array_equal(getattr(a, k), getattr(b, k), equal_nan=True), (seed, every, grid, block, spacing, k)


def test_the_blocked_evaluation_needs_far_less_memory_than_the_whole_table():
    import tracemalloc
    x = np.random.default_rng(1).uniform(-0.9, 0.9, 3000) + 0.1
    peaks = []
    for fn in (lambda: sq.confidence_sequence_betting(x, -1.0, 1.0, 0.05, 401), lambda: ref.confidence_sequence_betting(x, -1.0, 1.0, 0.05, 401)):
        tracemalloc.start()
        fn()
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[0] * 5 < peaks[1], peaks


def test_confidence_sequence_with_no_accepted_grid_point_still_reports_nan_rows():
    x = np.full(60, 0.99)                                                            # a constant series far from most grid points: rows where everything is rejected must stay NaN as before
    a = sq.confidence_sequence_betting(x, -1.0, 1.0, 0.05, 11)
    b = ref.confidence_sequence_betting(x, -1.0, 1.0, 0.05, 11)
    assert np.array_equal(a.lower, b.lower, equal_nan=True) and np.array_equal(a.upper, b.upper, equal_nan=True)


@pytest.mark.parametrize("a", [np.array([0.0]), np.array([-1e300, -1e300]), np.array([-np.inf, -np.inf]), np.array([-np.inf, 0.0]), np.array([np.inf, 1.0]), np.array([np.nan, 1.0]), np.array([]),
                               np.linspace(-800, 5, 50), np.random.default_rng(0).standard_normal(1000) * 50])
def test_lean_logsumexp_agrees_with_scipy_including_the_special_cases(a):
    mine, theirs = rb.logsumexp(a), float(scipy_lse(a))
    if np.isnan(theirs):
        assert np.isnan(mine)
    elif np.isinf(theirs):
        assert mine == theirs
    else:
        assert abs(mine - theirs) <= 1e-13 * max(1.0, abs(theirs))


def test_bocpd_output_is_unchanged_by_the_lean_logsumexp_within_1e_12():
    x = np.random.default_rng(2).standard_normal(500)
    x[250:] += 1.5
    cur = rb.run_bocpd(x, rb.prior_from_sample(x[:100], kind="student_t"), rb.ConstantHazard(100.0), max_run=200)
    saved = rb.logsumexp
    rb.logsumexp = lambda a: float(scipy_lse(a))
    try:
        old = rb.run_bocpd(x, rb.prior_from_sample(x[:100], kind="student_t"), rb.ConstantHazard(100.0), max_run=200)
    finally:
        rb.logsumexp = saved
    for k in ("cp_prob", "expected_run_length", "log_pred"):
        assert np.allclose(getattr(cur, k), getattr(old, k), rtol=1e-12, atol=1e-12), k
    assert cur.log_marginal == pytest.approx(old.log_marginal, rel=1e-12)
    assert np.array_equal(cur.map_run_length, old.map_run_length)


def test_the_blas_context_restores_the_original_limit_even_with_overlapping_holders():
    """Repeated, because the defect this guards (two bundled OpenBLAS libraries with different counts restored to one number) showed in about one run in six."""
    from threadpoolctl import threadpool_info
    import numpy.linalg  # noqa: F401  (make sure a BLAS is loaded)
    import scipy.linalg  # noqa: F401
    counts = lambda: [d["num_threads"] for d in threadpool_info() if d["user_api"] == "blas"]      # noqa: E731
    before = counts()
    assert before
    for _ in range(12):
        inside, errors = [], []
        barrier = threading.Barrier(3)

        def hold():
            try:
                with threads.blas_serial():
                    barrier.wait(10)
                    inside.append(counts())
                    barrier.wait(10)
            except Exception as e:                                          # noqa: BLE001
                errors.append(e)

        ts = [threading.Thread(target=hold) for _ in range(3)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(30)
        assert not errors
        assert inside and all(n == 1 for row in inside for n in row)
        assert counts() == before, (counts(), before)


def test_the_blas_context_restores_libraries_with_different_counts_each_to_its_own_value():
    from threadpoolctl import ThreadpoolController
    libs = list(ThreadpoolController().select(user_api="blas").lib_controllers)
    if len(libs) < 2:
        pytest.skip("only one BLAS library is loaded")
    original = [lib.num_threads for lib in libs]
    try:
        threads._GOVERNOR.call(lambda: (libs[0].set_num_threads(2), libs[1].set_num_threads(3)))        # the governor thread owns the setting in this process: only it can change it
        with threads.blas_serial():
            assert [lib.num_threads for lib in libs] == [1] * len(libs)
            with threads.blas_serial():
                pass
            assert [lib.num_threads for lib in libs] == [1] * len(libs)
        assert [lib.num_threads for lib in libs][:2] == [2, 3]
    finally:
        threads._GOVERNOR.call(lambda: [lib.set_num_threads(n) for lib, n in zip(libs, original)])


def test_the_serial_blas_decorator_exposes_the_undecorated_function_and_returns_the_same_value():
    @threads.serial_blas
    def f(a):
        return a @ a

    m = np.random.default_rng(0).standard_normal((30, 30))
    assert np.array_equal(f(m), f.__wrapped__(m))


def test_the_engine_solve_is_bit_identical_with_and_without_the_blas_context_and_the_old_import_still_works():
    import pandas as pd
    from src.portfolio.engine import core
    assert core.blas_serial is threads.blas_serial
    n = 30
    rng = np.random.default_rng(6)
    a = rng.standard_normal((n, n)) * 0.05
    idx = [f"A{i}" for i in range(n)]
    obj = core.Objective(cov=pd.DataFrame(a @ a.T + np.eye(n) * 0.01, index=idx, columns=idx), mu=pd.Series(rng.standard_normal(n) * 0.01, index=idx), risk_aversion=5.0)
    cons = core.EngineConstraints(min_weight=-0.1, max_weight=0.2, gross_leverage=1.6, net_exposure=1.0)
    s1, s2 = core.solve(obj, cons), core._solve(obj, cons, tol=1e-7)
    assert s1.status == s2.status == "optimal"
    assert np.max(np.abs(s1.weights.to_numpy() - s2.weights.to_numpy())) <= 1e-12


def test_the_hawkes_fit_is_unchanged_by_the_blas_context():
    from src.microstructure import hawkes as hk
    from src.microstructure import hawkes_sim as hs
    p = hk.HawkesParams.simple([0.5, 0.7], [[0.3, 0.1], [0.2, 0.4]], [[2.0, 3.0], [4.0, 5.0]])
    data = hs.simulate_hawkes(p, T=80.0, seed=5)
    a, b = hk.fit_mle(data, kernel="exp"), hk.fit_mle.__wrapped__(data, kernel="exp")
    assert abs(a.loglik - b.loglik) <= 1e-9 * max(1.0, abs(b.loglik)) and np.allclose(a.params.mu, b.params.mu, rtol=1e-9, atol=1e-12)


def test_the_harness_runs_every_benchmark_quickly_and_reports_identical_or_tolerated_results(tmp_path):
    out = tmp_path / "b.json"
    assert bm.main(["--quick", "--repeats", "2", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    names = {r["name"] for r in report["benchmarks"]}
    assert {"confidence_sequence_betting", "bocpd", "portfolio_engine_qp", "hawkes_fit_mle", "blas_serial_cholesky", "nonlinear_shrinkage", "peeking_type1", "hawkes_simulate"} <= names
    assert report["environment"]["cpu_count"] and "protocol" in report
    for r in report["benchmarks"]:
        assert r["current"]["median_s"] > 0 and len(r["current"]["fingerprint"]) == 64 and r["peak_python_mb"] >= 0
        if "reference" in r:
            assert r["within_tolerance"], (r["name"], r["max_abs_difference"], r["max_rel_difference"])
    assert next(r for r in report["benchmarks"] if r["name"] == "confidence_sequence_betting")["bit_identical"]


def test_the_harness_is_reproducible_the_same_seeds_give_the_same_fingerprints(tmp_path):
    for name in ("peeking_type1", "bocpd", "confidence_sequence_betting"):
        fps = []
        for i in range(2):
            out = tmp_path / f"{name}{i}.json"
            bm.main(["--quick", "--repeats", "1", "--only", name, "--out", str(out)])
            fps.append(json.loads(out.read_text())["benchmarks"][0]["current"]["fingerprint"])
        assert fps[0] == fps[1], name


def test_an_unknown_benchmark_name_is_refused(tmp_path):
    assert bm.main(["--only", "nope", "--out", str(tmp_path / "x.json")]) == 2
