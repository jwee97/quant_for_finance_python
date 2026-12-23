#!/usr/bin/env python
"""Record the environment a baseline run executes in: ``python scripts/baseline_environment.py [--workers 2] [--chunk-size 12] [--out reports/baseline/environment.json]``.

Records only what can be read from the machine and the repository (nothing is estimated): git commit and whether the tree is dirty, Python, the versions of the dependencies the suite
depends on (read from package metadata, nothing imported; ``not installed`` when absent), operating system, CPU model and count, memory, GPU presence, the BLAS/OpenMP thread settings (environment
variables and, when ``threadpoolctl`` is installed, the libraries it finds loaded after numpy/scipy are imported), the random-seed settings, and the exact baseline command.  Seeds: only
``PYTHONHASHSEED`` is a process-wide setting; the tests seed their own generators, which this file cannot enumerate (stated in ``seeds.note``).  Importing this module has no side effects.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "baseline" / "environment.json"
DEPENDENCIES = {"numpy": "numpy", "scipy": "scipy", "pandas": "pandas", "pyarrow": "pyarrow", "torch": "torch", "duckdb": "duckdb", "sklearn": "scikit-learn", "statsmodels": "statsmodels",
                "threadpoolctl": "threadpoolctl", "pytest": "pytest", "pytest-xdist": "pytest-xdist", "playwright": "playwright", "hypothesis": "hypothesis"}
THREAD_ENV = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_THREAD_LIMIT", "MKL_THREADING_LAYER")
SEED_ENV = ("PYTHONHASHSEED",)
OTHER_ENV = ("QUANT_BENCHMARK_GATE", "QUANT_OBSERVED_ONLY", "CUDA_VISIBLE_DEVICES", "PYTHONDONTWRITEBYTECODE")


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def git_state() -> dict:
    return {"commit": _git("rev-parse", "HEAD"), "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")), "dirty_files": _git("status", "--porcelain", "--untracked-files=no").splitlines()[:40]}


def dependency_versions() -> dict:
    from importlib import metadata

    out = {}
    for label, dist in DEPENDENCIES.items():
        try:
            out[label] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[label] = "not installed"
    return out


def os_info() -> dict:
    info = {"system": platform.system(), "release": platform.release(), "version": platform.version(), "machine": platform.machine(), "platform": platform.platform()}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if line.startswith("PRETTY_NAME="):
                info["distribution"] = line.split("=", 1)[1].strip().strip('"')
    except OSError:
        pass
    return info


def cpu_info() -> dict:
    info: dict = {"logical_cpus": os.cpu_count()}
    try:
        info["usable_cpus"] = len(os.sched_getaffinity(0))
    except AttributeError:
        pass
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                info["memory_total_kib"] = int(line.split()[1])
                break
    except (OSError, ValueError):
        pass
    for name, p in (("cgroup_cpu_max", "/sys/fs/cgroup/cpu.max"), ("cgroup_memory_max", "/sys/fs/cgroup/memory.max")):
        try:
            info[name] = Path(p).read_text().strip()
        except OSError:
            pass
    try:
        info["load_average"] = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        pass
    return info


def gpu_info() -> dict:
    info: dict = {"nvidia_smi": bool(shutil.which("nvidia-smi")), "cuda_available": None, "devices": []}
    try:
        import torch

        info["torch_cuda_build"] = torch.version.cuda
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["devices"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] if info["cuda_available"] else []
    except Exception as e:                                                  # torch missing or broken: recorded, not hidden
        info["torch_error"] = f"{type(e).__name__}: {e}"[:160]
    return info


def blas_openmp() -> dict:
    info: dict = {"environment": {k: os.environ.get(k) for k in THREAD_ENV}, "threadpoolctl": None}
    try:
        import numpy  # noqa: F401  (load the BLAS the suite will use)
        import scipy  # noqa: F401
        from threadpoolctl import threadpool_info

        info["threadpoolctl"] = [{k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version", "threading_layer")} | {"library": Path(p.get("filepath", "")).name} for p in threadpool_info()]
    except Exception as e:
        info["threadpoolctl_error"] = f"{type(e).__name__}: {e}"[:160]
    try:
        import numpy as np

        cfg = np.show_config(mode="dicts")
        info["numpy_blas"] = {"name": cfg.get("Build Dependencies", {}).get("blas", {}).get("name"), "version": cfg.get("Build Dependencies", {}).get("blas", {}).get("version")}
    except Exception:
        pass
    return info


def baseline_command(workers: int = 4, chunk_size: int = 12) -> dict:
    return {"runner": f"{Path(sys.executable).name} scripts/run_baseline.py --chunk-size {chunk_size} --workers {workers}",
            "per_chunk": f"{Path(sys.executable).name} -m pytest <chunk files> -q -p no:cacheprovider -n {workers} --dist loadfile -o addopts=",
            "isolated_rerun": f"{Path(sys.executable).name} -m pytest <test id> -q -p no:cacheprovider -n 0 -o addopts=",
            "recommended_environment": "OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0 (run_baseline.py --pin-env sets them when unset)"}


def collect(workers: int = 4, chunk_size: int = 12) -> dict:
    return {"schema": 1, "recorded_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "git": git_state(), "python": {"version": platform.python_version(), "implementation": platform.python_implementation(), "executable": sys.executable},
            "dependencies": dependency_versions(), "os": os_info(), "cpu": cpu_info(), "gpu": gpu_info(), "blas_openmp": blas_openmp(),
            "seeds": {"environment": {k: os.environ.get(k) for k in SEED_ENV}, "note": "PYTHONHASHSEED is the only process-wide seed; each test seeds its own numpy/torch generators, which this file does not enumerate"},
            "other_environment": {k: os.environ.get(k) for k in OTHER_ENV}, "test_workers": workers, "chunk_size": chunk_size, "command": baseline_command(workers, chunk_size)}


def write(path: Path = OUT, **kw) -> dict:
    rec = collect(**kw)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rec, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    return rec


def main(argv: list | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--chunk-size", type=int, default=12)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    rec = write(Path(a.out), workers=a.workers, chunk_size=a.chunk_size)
    print(f"wrote {a.out}: commit {rec['git']['commit'][:12]}{' (dirty)' if rec['git']['dirty'] else ''}, python {rec['python']['version']}, "
          + ", ".join(f"{k} {v}" for k, v in rec["dependencies"].items() if k in ("numpy", "scipy", "pandas", "torch", "duckdb")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
