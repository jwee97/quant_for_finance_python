# Gate stage 4, round 8: independent verification of P24.14.01

Verifier: gate-stage-r8-verifier
Date: 2026-12-30
Commit verified: aa4110e plus merge (gate source files unchanged since 9a698ca except none; `git diff 9a698ca..tip -- src/dataplatform src/webapp/server.py` is `rawstore.py` only)
mapping_digest (computed from the code at the tip): da80a9759a20accd10324373654cae9fa1695067ec7072a1716425b38ddca4ea

## Result: STAGE 4 FAIL

Nothing activated; no `config/gate_activation.json` was created; all activation records were synthetic and lived in temporary roots. Machine record: `tracking/updates/verify_phase2_gatestage8.json` (In progress, not Verified). 35 new strict-xfail pins stand, and 5 existing gate tests are red at the tip.

## Round-7 pins
All 17 fail under `--runxfail` on the pre-fix tree (44e612f plus the r7 test files from 45d61aa; 17 failed, 136 passed) and pass at the tip (151 passed, 2 skipped); the three r7 files differ only by removed xfail decorators and the parametrize filter. 45d61aa itself cannot be used as the pre-fix tree (53 errors: `/api/inference/report` unclassified there).
The 6 retired ids, judged one by one: (1) scan count test, (2) futures-series "internal returns whole series" test, (3) table/no-stale test, (4) coverage counts, (5) 40 paths / 25 refuse, (6) shadow index: all legitimate premise changes (miss set now empty; display class; 41 paths; inference route inventoried), each with a replacement in tests/test_verify_phase2_gatestage7.py. One assertion was lost: the round-6 case that `route.lab_dynamic` and `route.training_archive` stay internal and unrefused; restored in r8_routes. Replacement (1) is equivalent; (2) is stronger.

## Pins standing (35, strict xfail, new files tests/test_verify_phase2_gatestage_r8_*.py)
* R8-S1 (12): 149 fresh writer idioms (none text-identical to rounds 2-7): 108 detected, 41 missed; 22 misses are documented residuals (assignment aliases, computed getattr/importlib, csv onto an unseen file, third-party client with an unlisted method), 7 are streams or fds opened elsewhere (not pinned), 12 pinned: `tarfile.extract`, `zipapp.create_archive`, polars `write_ipc_stream`, ctypes libc `fopen`/`write`/`rename`, `asyncio.create_subprocess_exec/shell`, `os.execl`, `os.posix_spawn`, `from shutil import *; copy()`, `print(file=fh)`. 12 read-only idioms are not flagged. (`sqlite3.connect` alone is flagged: conservative false positive.)
* R8-L1 (10): the display limit counts the longest single list only. Served from a display route under an activation record: 10 keys x 250, 40 keys x 250, a date-keyed dict of 5000 points, a 250x250 matrix, CSV text, base64 text, one-column text, space-separated text, and a series hidden behind more than 50,000 nodes or deeper than 24 levels (the walk fails OPEN). Real evidence: `/api/crypto/funding` returns 1525 numbers with longest list 120; `/api/assets/catalog` 325 numbers; the limit never sees that.
* R8-D1 (6): classless route (default-deny) serves a 5000-number list under an unknown key, a date-keyed dict, MIME base64 with newlines (`base64.encodebytes`), one-column text, and a dataset behind the node or depth budget (fail OPEN; the safe answer is to refuse).
* R8-G1 (4): the mapping digest does not cover DISPLAY_MAX_POINTS, COLUMN_MIN_LEN, BLOB_MIN_CHARS, HEX_MIN_CHARS: the verified 250 can become anything and the record stays valid (class table, reasons and prefix table ARE covered).
* R8-V1 (1): a record built from a report that concludes `STAGE 4 FAIL` validates; the validator checks only the digest and a `Verifier:` line, never the verdict. Every report of rounds 2-7 would pass.
* R8-C2 (1): the record is read whole with no size cap; a sparse 400 MB file grows RSS by 657 MB (2 GiB: 4.3 GB, 6 s) before it is found invalid.
* R8-C3 (1): `config/` as a BIND MOUNT of an outside directory (real directory, not a symlink, `os.path.ismount` False) holding a valid record activates the gate. Root-only test, skipped without mount rights.

## Red at the tip, not pinned (gate tests the implementer must repair, never weakened)
* `scripts/verify_wave3s_ar1_coverage.py` has no record in gate_scripts: 4 tests red (gatestage4, gatestage5, r6_records, r7_scripts).
* `test_verify_phase2_gatestage_r4_scan.py::test_non_writers_are_not_flagged[py_compile]` contradicts the round-7 fix (py_compile is now a writer); needs retirement with a replacement.

## What held
Exact boundaries 249/250 pass and 251 refuse for lists, tuples, nested lists, rows; shadow never limits. Over HTTP `/api/futures/series` (120 bars served, 400 refused) under 14 query variants (limit, percent-encoded fullwidth digits, offset/page, format=csv, repeated limit), 6 headers (gzip, Range, If-None-Match, Origin, Accept csv/event-stream) and 6 other methods: no series bytes leave; refusal bodies under 1500 bytes. The default-deny still refuses zip base64, parallel columns, deep rows, 'series' lists, bytes, CSV text, 130-byte hex and passes prose, hashes and small objects. Forgeries: hardlinked record accepted but an edit through the other link is seen at once; case variants never activate and a tracked record renamed by case fails closed; roots through `..` or a symlinked parent validate; record swapped between stat and validation is corrected on the next call; 13 JSON oddities (BOM, NaN, NUL, list, null, escaped duplicate key, nested duplicates, 100000-deep nesting, 5000-digit int, unicode extra key) fail closed without raising; 12 report-path spellings refused; side-branch commit and report-after-commit refused; no-digest report refused. Cache: 120 alternating same-size rewrites with mtime restored (os.utime) and 120 with inode churn (os.replace): 0 stale decisions; two or three rewrites between checks leave the last content in force (kernel 6.18 multigrain timestamps help; coarser kernels not assessed). Digest changes for display->internal, reason text, a new route entry and a removed one.

## The 25 would-refuse / 14 no-runtime paths (re-judged; unchanged by the display class and the inference route)
41 inventoried paths (`route.inference_report` class not_provider_data, echoes caller input, not refusing), 25 would refuse, 11 enforced at run time: bundle.rawstore_export, route.fund_pit_export, route.health_export, route.ml_delay_report, route.ml_report, route.ml_report_html, route.options_snapshot, route.research_export, route.storage_backup, route.storage_backup_download, route.viz_export.
14 with no runtime check: bundle.any, client.download (no server hook), data.committed_altdata, data.committed_crypto, data.committed_etf_csv, data.committed_factors, data.committed_fomc_text, data.committed_framework, data.committed_macro, data.committed_manifests, package.free_data_csv, writer.markdown_renderers, writer.reports, writer.scripts (commit time only).

## Hostile route sweep (outbound sockets blocked, 4 threads, GET fields as query string, enumerations read from refusal text)
545 routes; exercised 310 (296 answered 200, 14 licence refused) versus 247 in round 7; 215 stop at a 400 (state needed: 23 unknown experiment, 16 unknown id, 11 no companies, 10 no import item, 8 no company id, 4 invalid run id, others validation), 13 time out (/api/dataplatform/gate, futures curve/research/roll/spread, mllab/training, observatory catalog/coverage/papers, options distribution/studio-recommend/surface-research/vol-surface), 5 destructive routes skipped (/api/data/delete, /api/jobs/clear, /api/reload, /api/storage/cache/clear, /api/trials/reset), 2 other: `/api/futures/margin` answers 500 to a hostile body (application bug, not gate), `/api/signalroute/audit` 403 (authorisation, not licence). 235 routes remain unexercised; reaching them needs seeded experiments, companies, import batches, downloaded series or a provider key, which this verifier did not create. Earlier probe sweeps (round-7 sweep function, then the first r8 version) ran before the outbound block was added; they were local and wrote only to temporary roots, but a network attempt through the sandbox proxy cannot be excluded for the timing-out routes.
Bulk: 58 routes return more than 250 numbers or a list over 250; 43 are class none, 12 internal, 3 display; 17 have a list over 250 (alphaexp, cash, distribution, mathlib, microstructure, mllab, rates, regimes illustration): classified routes are not inspected, so a mis-class is served (synthetic data here).

## Counts
New r8 files, excluding the 10-minute sweep: 178 passed, 35 xfailed (scan 133 collected; routes 41 incl. sweep; records 40). Sweep test: 1 passed (602 s). Regression one worker (OMP_NUM_THREADS=1 PYTHONHASHSEED=0): tests/test_verify_phase2_gatestage*.py, test_dataplatform*.py, test_server_*.py, test_architecture.py: 2066 passed, 115 skipped, 35 xfailed, 6 failed in 3196 s. The 6: 4 missing script record (verify_wave3s_ar1_coverage.py), 1 r4 py_compile contradiction, 1 flake of my own R8-C2 test (XPASS under a loaded machine; rewritten to measure RSS growth, now deterministic, rerun alone 3 of 3 as expected).

## Not assessed
Operator-key authorisation, real provider rights values, route class correctness beyond payload probes, wheel/Docker packaging, Windows or macOS case-insensitive paths, kernels with coarse ctime, independence of the verifier beyond its declared name (the validator trusts the Verifier line).

## Owner acceptance list (all needed before activation, after the pins are fixed and stage 4 repeated)
1. The 14 no-runtime paths above.
2. The 250-point display limit is the implementer's rule of thumb, not a rights finding; route classes are the implementer's.
3. Classified routes (none, internal) are not content-inspected.
4. Third-party client writers (22 named residuals) and fd/stream writes are undetectable by the scan.
5. The activation validator trusts a self-declared verifier name.
6. Internal display of provider data stays allowed up to the limit; local backup creation is refused under enforcement.
7. 235 routes unexercised by any sweep.

STAGE 4 FAIL
mapping_digest da80a9759a20accd10324373654cae9fa1695067ec7072a1716425b38ddca4ea
