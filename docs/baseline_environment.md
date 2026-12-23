# Baseline environment and failure classification

`python scripts/baseline_environment.py [--workers 2] [--chunk-size 12]` writes `reports/baseline/environment.json`; `scripts/run_baseline.py` writes it at the start of every sweep.

## What is recorded

Git commit, branch and dirty state; Python; versions of numpy, scipy, pandas, pyarrow, torch, duckdb, scikit-learn, statsmodels, threadpoolctl, pytest, pytest-xdist, playwright, hypothesis (read from package metadata, `not installed` when absent: nothing is imported to find out); OS and distribution; CPU model, logical and usable CPUs, memory, cgroup limits, load average; GPU (nvidia-smi present, `torch.cuda.is_available()`, device names); BLAS/OpenMP thread variables and, through `threadpoolctl`, the libraries actually loaded after numpy and scipy (here OpenBLAS pthreads and libgomp, with their thread counts); seeds (`PYTHONHASHSEED` is the only process-wide one: each test seeds its own generators, which the file does not list); the exact commands.

Reproducible settings: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0`, at most 2 workers. `run_baseline.py --pin-env` sets the four when unset (off by default so older chunks stay comparable). `--chunk-timeout SECONDS` kills a hung chunk and records exit 124. Neither retries anything.

## Commands

```
python scripts/run_baseline.py --pin-env --chunk-size 12 --workers 2     # sweep, resumable; writes status.csv, chunks/NNN.txt, chunk_commits.csv, environment.json
python scripts/run_baseline.py --rerun-failures [--rerun-timeout 900]    # one isolated rerun (single process, -n 0) per failing test, recorded in reruns.csv; never repeated
python scripts/run_baseline.py --report [--json]                         # totals, classification of every recorded failure, coverage, clean-suite verdict
```

## Failure classes

| Class | Rule |
|---|---|
| deterministic | failed in its chunk and failed on its one isolated rerun |
| load-sensitive | failed in its chunk, passed on its one isolated rerun (stays listed; a passing rerun is not a fix) |
| unavailable dependency | the failure text shows `ModuleNotFoundError`, `ImportError`, `No module named`, a missing browser executable |
| infrastructure | chunk exit 124/137/-9/-11/-15, a crashed xdist worker, out-of-memory or disk, or the isolated rerun timed out |
| known-environmental | listed in `reports/baseline/known_environmental.json` with `reason` and `evidence`; never inferred (an entry without evidence is ignored; the file is not created by the tools) |
| not rerun | failed in the chunk, no rerun recorded (or the rerun did not execute the test, exit 2-5): unclassified, not a verdict |

Order of precedence: registry, infrastructure, dependency, rerun result. The failing text is read from the chunk log (which keeps only the last 20,000 characters, so a traceback section can be missing; the one-line summary is then used). Skipped tests are counted, not classified.

## Clean-suite verdict

`--report` prints "clean-suite claim permitted: yes" only when every recorded chunk exited 0, every current test file lies inside a recorded chunk's file range, and every chunk has a recorded commit in `chunk_commits.csv`. Chunks recorded before this tooling have no commit (their code state is unknown), so the verdict is NO until a full sweep is re-run with the new runner. At the time of writing the 68 recorded chunks are all legacy (Python 3.11 in their logs, 15 chunks exit non-zero with 24 recorded failures, all `not rerun`, 59 current test files outside the recorded ranges); no clean claim is made.

## Not covered

* The classification of pre-existing failures is deliberately not completed: re-running them here would attach this machine's outcome to failures recorded elsewhere. They remain `not rerun`.
* A failure that passes alone may still be a real race; `load-sensitive` is a label of evidence, not a diagnosis.
* GPU-dependent tests: this environment has no CUDA device (recorded), so GPU paths are untested here.
* Pre-existing failing tests at the tip, unrelated to this work (also failing on a clean checkout of `cbc6439`): `tests/test_verification_queue.py::test_committed_artefacts_are_fresh_within_tolerance` and two `tests/test_engineering_docs.py` freshness tests (dependency report: installed-package counts differ from the committed document).
