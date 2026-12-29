# Gate stage 4, round 7: independent verification of P24.14.01

Verifier: gate-stage-r7-verifier
Date: 2026-12-29
Commit verified: 44e612f (tip of claude/multi-asset-quant-platform-uwqect)
mapping_digest (computed from the code at the tip): a5d37152bcfca424da1f32cf3d6c26ab21ee9417f66f86ff053a1c6beec85278

## Result: STAGE 4 FAIL

Nothing was activated; no `config/gate_activation.json` exists or was created; all activation records used were synthetic and lived in temporary roots. Machine record: `tracking/updates/verify_phase2_gatestage7.json` (status In progress, not Verified).

## Round-6 pins
All 32 round-6 pin cases fail under `--runxfail` on the pre-fix tree 76ec5e0 and pass on 44e612f; the r6 test files differ only by removed xfail decorators. The 11 retired cases were judged one by one: all are legitimate premise changes (resolver asked once per request; the backup split into a metadata route and an export download route; 40 paths and 25 refusing; six idioms now detected; shadow index gains the download route), each with a replacement in `tests/test_verify_phase2_gatestage6.py`.

## Pins remaining (17, strict xfail, fail under --runxfail)
* R7-S1 (12): standard-library, numpy and pandas writers the writer scan misses and no named residual covers: `cProfile.Profile().dump_stats`, `cProfile.run(cmd, file)`, `distutils copy_tree`, a DataFrame writer passed by reference (`map(df.to_csv, ...)`, `functools.partial(df.to_csv, p)`, `operator.methodcaller("to_csv", p)`, `df.pipe(pd.DataFrame.to_csv, p)`), `np.lib.format.write_array`, `pprint(stream=fh)`, `py_compile(cfile=)`, `runpy.run_path`, `traceback.print_exc(file=fh)`. Of 68 new idioms 32 were detected and 36 missed; 24 of the misses are third-party client calls covered by the documented generic residual.
* R7-D1 (4): the runtime default-deny `looks_tabular` does not recognise a base64 zip string, parallel column arrays, rows nested deeper than three levels, or a long hex string, so a classless route added after start returns them ungated.
* R7-C1 (1): `config/` as a symlink to a directory outside the repository, holding a valid record, activates the gate (only the file's own symlink flag is checked).

## The 14 paths with no runtime check
`bundle.any`, `client.download`, `data.committed_etf_csv`, `data.committed_macro`, `data.committed_framework`, `data.committed_altdata`, `data.committed_crypto`, `data.committed_factors`, `data.committed_fomc_text`, `data.committed_manifests`, `package.free_data_csv`, `writer.reports`, `writer.scripts`, `writer.markdown_renderers`. Of 40 inventoried paths 25 would refuse. The owner must accept or remediate each of the 14.

## What held
Route table covers every registered route; 15 URL spellings, 6 further HTTP methods and Range/conditional/Origin/SSE headers do not unlock the backup download; docs and job prefixes do not traverse; resolvers ignore client claims and refuse unknown, empty, mixed and raising answers; 23 forged activation records do not validate (including homoglyph, fullwidth, zero-width and symlink forgeries); the override variable cannot lower a record; git index tricks and a missing git binary stay fail-closed; garbage and duplicate-key records fail closed; the digest changes for every table edit tested; 91 script records re-read against their text (277 cases; stage34_foundation.py never run); the acquisition helper refuses paths into data/raw; 31 internal flows are not refused under enforcement; the browser backup flow works in shadow and is refused without leaking bytes under enforcement.

## Honest limits (not pinned)
* `/api/futures/series` is class internal yet returns the entire downloaded provider close series as JSON to any API client; internal display is not distinguished from extraction.
* Route classes are the implementer's; a route mis-classed `none` is served because classified routes are not inspected.
* The activation cache may keep a valid decision up to 20 s after a same-size, same-mtime in-place corruption.
* Without `.git` an absent record is shadow.
* Under enforcement local backup creation is refused (export class).

## Counts
New r7 files: scan 23 passed + 12 xfailed; routes 58 + 5 xfailed; records 54 + 1 xfailed; scripts 277; acquisition 10; flows 33; browser 2 (run one at a time). Regression (one worker, OMP_NUM_THREADS=1, PYTHONHASHSEED=0): gate-stage tests, `test_dataplatform*`, `test_server_*`: 1824 passed, 108 skipped, 18 xfailed, 1 failed (`test_dataplatform_revisions` sub-millisecond message: time-parse wording, not gate). A further 14 reds in `test_verify_phase2_temporal_v2*` (base-commit and identity checks) are not gate.

## Not assessed
Operator-key authorisation, real provider rights values, route class correctness beyond payload probes on about 230 routes that answer 200 with default arguments, wheel/Docker packaging, Windows paths.
