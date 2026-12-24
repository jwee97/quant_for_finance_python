"""Environment hygiene guards for the installed dependency set (new file; no existing assertion changed)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _run(code: str, threads: str, timeout: int) -> subprocess.CompletedProcess:
    env = {**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads, "OPENBLAS_NUM_THREADS": threads}      # tests/conftest.py sets all three to 4; pinning only OMP leaves MKL threads alive and the forked child still hangs
    return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=timeout, env=env, cwd=str(ROOT))


def test_compat_script_reads_metadata_and_finds_no_violated_core_bound():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "dependency_compat.py")], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    assert out.returncode == 0, out.stdout + out.stderr


def test_constraints_file_pins_the_core_versions_in_use():
    import numpy, pandas, scipy
    text = (ROOT / "constraints-py313.txt").read_text()
    for name, mod in (("numpy", numpy), ("pandas", pandas), ("scipy", scipy)):
        assert f"{name}=={mod.__version__}" in text


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/maps")
def test_openmp_runtime_listing_is_machine_readable():
    out = subprocess.run([sys.executable, "-I", str(ROOT / "scripts" / "openmp_runtimes.py"), "numpy"], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr
    assert isinstance(json.loads(out.stdout)["openmp_runtimes"], list)


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="fork semantics")
def test_a_forked_child_may_use_torch_after_the_parent_when_openmp_is_pinned_to_one_thread():
    """The pinned environment (OMP/MKL/OPENBLAS_NUM_THREADS=1) is the supported configuration: libgomp is not fork-safe with a live thread pool (see scripts/openmp_runtimes.py)."""
    pytest.importorskip("torch")
    code = ("import os, torch\na = torch.randn(300, 300); (a @ a).sum()\npid = os.fork()\n"
            "if pid == 0:\n    (a @ a).sum(); os._exit(0)\n_, st = os.waitpid(pid, 0)\nraise SystemExit(0 if st == 0 else 1)\n")
    r = _run(code, "1", 60)
    assert r.returncode == 0, r.stderr[-500:]
