"""The conftest isolation guard (tests/conftest.py): a test that leaves os.environ, the working directory or the BLAS thread counts changed is an ERROR of that test, and the state is restored so it is one error, not a cascade.
Each case runs a probe test file in a child pytest so the guard under test is not the guard that is judging this file."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _run(tmp_path, body: str, mode: str | None = None):
    env = {k: v for k, v in os.environ.items() if k != "QUANT_ISOLATION_GUARD"}
    if mode:
        env["QUANT_ISOLATION_GUARD"] = mode
    # the probe must sit inside ``tests/`` so that the repository's conftest (and its guard) applies to it
    target = ROOT / "tests" / "_isolation_probe_tmp.py"
    # the first and the last test of a module are compared for the working directory only (see the conftest): the probes put the interesting tests in the middle
    target.write_text("def test_a_first():\n    pass\n\n" + textwrap.dedent(body) + "\n\ndef test_z_last():\n    pass\n", encoding="utf-8")
    try:
        return subprocess.run([sys.executable, "-m", "pytest", str(target), "-q", "-o", "addopts=", "-p", "no:cacheprovider", "-p", "no:randomly", "--tb=line"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    finally:
        target.unlink(missing_ok=True)


def test_a_leaked_environment_variable_is_an_error_once_and_is_restored(tmp_path):
    r = _run(tmp_path, """
        import os
        def test_leaks():
            os.environ["ISOLATION_PROBE_X"] = "1"
        def test_next_sees_a_clean_environment():
            assert "ISOLATION_PROBE_X" not in os.environ
        def test_monkeypatch_is_not_a_leak(monkeypatch):
            monkeypatch.setenv("ISOLATION_PROBE_Y", "1")
    """)
    assert "1 error" in r.stdout and "5 passed" in r.stdout and "ISOLATION_PROBE_X" in r.stdout, r.stdout[-1500:]


def test_a_changed_working_directory_is_an_error_and_is_restored(tmp_path):
    r = _run(tmp_path, f"""
        import os
        def test_leaks():
            os.chdir({str(tmp_path)!r})
        def test_next():
            assert os.getcwd() != {str(tmp_path)!r}
    """)
    assert "1 error" in r.stdout and "4 passed" in r.stdout and "working directory" in r.stdout, r.stdout[-1500:]


def test_a_global_blas_thread_limit_left_behind_is_an_error_and_is_restored():
    r = _run(None, """
        import numpy as np
        import src.utils.threads  # noqa: F401  (the guard compares thread counts once this module is loaded)
        from threadpoolctl import threadpool_info, threadpool_limits

        def test_leaks():
            np.linalg.inv(np.eye(3))
            if not threadpool_info():
                import pytest; pytest.skip("no BLAS library reported")
            global _L
            _L = threadpool_limits(limits=1)           # never released: a process-wide change the next test would inherit
    """)
    out = r.stdout
    assert ("1 error" in out and "BLAS/OpenMP thread counts" in out) or "1 skipped" in out, out[-1500:]


def test_the_guard_can_be_switched_to_a_warning(tmp_path):
    r = _run(tmp_path, """
        import os
        def test_leaks():
            os.environ["ISOLATION_PROBE_Z"] = "1"
    """, mode="warn")
    assert "3 passed" in r.stdout and "error" not in r.stdout.lower().replace("0 error", ""), r.stdout[-800:]
