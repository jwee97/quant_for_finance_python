"""Per-script record of the experiment, benchmark and Phase II scripts that the writer scan maps to the ``writer.scripts`` path (gate stage round 3, finding V3: "per-script verification of the 23 experiment and benchmark
script mappings").

Each record says what the script READS (provider data or synthetic), whether it DOWNLOADS, and what it WRITES and where. ``implementer_reviewed`` means that the implementer enumerated every write, download and data-read site
of the script (by an AST and text extraction of the whole file, then reading each hit with its context), not that the whole script was read line by line; ``independently_verified`` stays False until stage 4. ``data_read`` names the
registry datasets (the keys of ``gate.PATHS``) the script's inputs come from, ``()`` for none. A script that reads provider data and writes a repository file is an EXPORT path under the stage-3 rule (the mapping
``writer.scripts`` is class ``export``): its outputs are derived results of provider data, and a derived result is not redistributable until the rights say so."""
from __future__ import annotations

YAHOO, FRED, CFTC = "yahoo/equity_etf_daily", "fred/macro_series_csv", "cftc/commitments_of_traders"
DERIBIT, FOMC = "deribit/perpetual_daily_funding", "federal_reserve/fomc_statements"
_MACRO_ACQ = "load_default_bundle with macro on (the default): ensure_macro_raw and the framework FRED downloader download a missing series into data/acquired (round 4); a complete committed set is read in place"
_ETF = (YAHOO,)

SCRIPTS: dict = {
    "benchmarks/fundamentals_importer/generate.py": dict(kind="benchmark", downloads=False, data_read=(), synthetic=True,
        writes=("benchmarks/fundamentals_importer/data/*.pdf|html|xlsx|truth.json", "manifest.json", "heldout.lock"), note="deterministic synthetic documents and their ground truth; deletes and rebuilds its own data directory (shutil.rmtree on that directory only)"),
    "benchmarks/fundamentals_importer/harness.py": dict(kind="benchmark", downloads=False, data_read=(), synthetic=True, writes=("results/*.json",), note="reads the synthetic documents, writes the scored report"),
    "benchmarks/fundamentals_importer/real_structures.py": dict(kind="benchmark", downloads=False, data_read=(), synthetic=True, writes=("--out JSON",), note="synthetic look-alikes of seven real report layouts; no real filing text is read or stored"),
    "benchmarks/fundamentals_importer/report.py": dict(kind="benchmark", downloads=False, data_read=(), synthetic=True, writes=("docs/importer_benchmark_report.md",), note="renders results/*.json"),
    "benchmarks/fundamentals_perf.py": dict(kind="benchmark", downloads=False, data_read=(), synthetic=True, writes=(), note="timing on a simulated world; the service lives in a temporary directory; prints only (the writer pattern is the tempfile.mkdtemp)"),
    "experiments/context.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("tables/*.csv via write_table", "processed panels via cleaned.write"), note="shared context: reads the committed ETF panel through MarketData.build (data/raw or data/acquired) and writes derived tables"),
    "experiments/forecast_study.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("results folder JSON",), note="forecast comparison on the platform's ETFs; the tables quoted in docs/forecasting.md are derived from yahoo data"),
    "experiments/institutional_findings.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=True, writes=("docs/institutional_findings.md", "tables/institutional_*.csv"), note="real ETF panel plus synthetic markets; publishes derived tables into docs/"),
    "experiments/library_survey.py": dict(kind="experiment", downloads=True, acquisition=_MACRO_ACQ, data_read=_ETF + (FRED,), synthetic=False, writes=("docs/strategy_survey.md", "tables/*.csv"), note="runs the rule-based library on the ETF panel and writes derived tables and docs"),
    "experiments/live_feed_smoke.py": dict(kind="experiment", downloads=True, acquisition="network read of public feeds for a smoke check; NOTHING is retained (a temporary directory is read back and deleted); the only writes are --json and the GITHUB step summary", data_read=(), synthetic=False,
        writes=("--json path", "step summary file (append)"), note="does not write to data/raw or data/acquired; the fetched content is checked for shape and discarded"),
    "experiments/plant_bugs.py": dict(kind="experiment", downloads=False, data_read=(), synthetic=True, writes=("a temporary COPY of the repository (never the checkout)", "--out record outside the tracked trees"),
        note="mutation testing tool: plants one bug at a time in a SCRATCH copy; since round 3 audit() refuses a real checkout and main() refuses an --out inside a tracked tree"),
    "experiments/run_all.py": dict(kind="experiment", downloads=True, acquisition="stage1 --download through experiments/stage01_data.py; stage15 (--download/--force) macro, stage16 and the default bundle (FRED), stage23 (altdata, CFTC), stage28 (Federal Reserve texts) and stage32 (Deribit crypto) through their ensure_* helpers; all now write into the ignored data/acquired (round 4: stage15, stage28 and src/framework/data.py were pointed at the tracked data/raw before)", data_read=_ETF + (FRED, CFTC, DERIBIT, FOMC), synthetic=False, writes=("--fresh removes generated outputs only (shutil.rmtree on output directories); raw data left untouched",),
        note="orchestrates the numbered stages; the --fresh deletion is of generated outputs, and the log line says the raw data is left untouched"),
    "experiments/stage01_data.py": dict(kind="experiment", downloads=True, acquisition="YahooDownloader writes into data/acquired (ignored by git) since round 3; a complete committed set in data/raw is read in place and never rewritten", data_read=_ETF, synthetic=False,
        writes=("data/acquired/*.csv (new downloads)", "data/metadata manifest (tracked)", "tables, figures and processed panels"), note="the only experiment that downloads market data. The metadata manifest it updates is still tracked (documented limitation)"),
    "experiments/stage12_results.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("figures", "tables"), note="assembles results from earlier stages"),
    "experiments/stage16_regimes.py": dict(kind="experiment", downloads=True, acquisition="ensure_macro_raw: a missing macro series is downloaded into data/acquired/macro (round 3); a complete committed set is read in place", data_read=_ETF + (FRED,), synthetic=False,
        writes=("cache pickles under the stage cache directory", "figures", "tables"), note="regime study on ETF and macro data; the cache pickles hold derived values"),
    "experiments/stage17_dynamic_covariance.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("cache pickles", "figures", "tables"), note="derived covariance forecasts"),
    "experiments/stage21_bayesian.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("cached books CSV", "figures", "tables"), note="derived portfolio books"),
    "experiments/stage24_combination.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("saved run CSVs (gross returns, trades)", "figures"), note="derived returns and trades"),
    "experiments/stage26_distributed.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("processed/stage26_grid_returns.npy", "figures", "tables"), note="grid search; the .npy holds derived strategy returns"),
    "experiments/stage30_library.py": dict(kind="experiment", downloads=True, acquisition=_MACRO_ACQ, data_read=_ETF + (FRED,), synthetic=False, writes=("processed/stage30_returns.csv", "figures", "tables"), note="library search on the ETF bundle"),
    "experiments/stage34_foundation.py": dict(kind="experiment", downloads=True, acquisition="MUST NOT BE RUN without owner approval and a recorded model identity, weight checksum and training cutoff (nothing is downloaded by the gate or by any test). MODEL WEIGHTS only: a Hugging Face hub download at run time when the optional chronos package is installed (cached outside the repository); stage34_model.json records the model name and hub revision", data_read=_ETF, synthetic=False,
        writes=("tables/stage34_model.json", "figures", "tables"), note="a weights download is not provider data, but the owner's rule applies: record identity, checksum and training cutoff BEFORE a download; only the revision is recorded here, so the stage must not be run until that record exists (limitation)"),
    "experiments/strategies.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("cached weight CSVs with a stamp file",), note="model ladder weight builders; the cache is keyed by the data, so a re-downloaded dataset invalidates it"),
    "experiments/timing_world.py": dict(kind="experiment", downloads=True, acquisition=_MACRO_ACQ, data_read=_ETF + (FRED,), synthetic=False, writes=("a CSV inside a temporary directory",),
        note="CORRECTED in round 4: the simulated worlds are synthetic, but etf_table() calls load_default_bundle on the platform's 15 real ETFs and the point-in-time FRED macro series"),
    "scripts/run_ts_simulations.py": dict(kind="script", downloads=False, data_read=(), synthetic=True, writes=("reports/ts_simulations.json",), note="Wave 4 time-series simulations: synthetic only"),
    "scripts/run_ts_retrospective.py": dict(kind="script", downloads=False, data_read=_ETF, synthetic=False, writes=("reports/ts_retrospective.json",), note="Wave 4 pre-registered retrospective study: reads data/raw/{SPY,TLT,GLD,EEM}.csv (yahoo, redistribution 'no') and commits a derived JSON; evidence class retrospective, not prospective"),
    "scripts/verify_wave4r_simulations.py": dict(kind="script", downloads=False, data_read=(), synthetic=True, writes=("reports/verify_wave4r_simulations.json",), note="Independent-verifier simulations for the Wave 4 econometrics rows (smoother oracle, Johansen table, IRF coverage, DFM selection rates): synthetic only, no data read, writes a derived report"),
    "scripts/measure_bai_ng_rates.py": dict(kind="script", downloads=False, data_read=(), synthetic=True, writes=("reports/ts_bai_ng_rates.json",), note="Wave 4 measurement of Bai-Ng IC1/IC2/IC3 selection rates on simulated factor panels: synthetic only, no data read, writes a derived report"),
    "scripts/seal_legacy_status.py": dict(kind="script", downloads=False, data_read=(), synthetic=False, writes=("artifacts/ml/<experiment>/benchmark_status.json",), note="S14.0.27 legacy status migration: reads the local ML registry (no market data, no provider data) and, only with --apply, writes sealed benchmark_status.json records next to each experiment under the gitignored artifacts/ml registry root; dry run by default; never downloads; the lead runs it, nothing here is independently verified"),
}

# ---------------------------------------------------------------------------------------------------------------------------------- scripts/*.py (round 4, V4: the scripts that map to writer.scripts)
# One record each: what the script reads, whether it downloads, what it writes. Reviewed at every read, download and write site (see the module docstring); nothing is independently verified.
_NONE = ()
def _tool(writes, note, data_read=_NONE, synthetic=False, downloads=False, acquisition="none", kind="script"):
    return dict(kind=kind, downloads=downloads, acquisition=acquisition, data_read=data_read, synthetic=synthetic, writes=tuple(writes), note=note)


_SYN = lambda writes, note: _tool(writes, note, synthetic=True)
SCRIPTS.update({
    "scripts/allocator_robustness_study.py": _tool(("/tmp/study/robustness.json",), "Yahoo daily adjusted closes of a larger universe fetched through the platform's TickerStore (yahoo_fetch) into /tmp/study/prices, outside the repository; the result JSON stays in /tmp. Run only on request: it downloads market data",
        data_read=_ETF, downloads=True, acquisition="yahoo_fetch through TickerStore into /tmp/study/prices (outside the repository, not data/raw and not data/acquired)"),
    "scripts/audit_api_consistency.py": _tool(("--json path",), "static AST audit of src/webapp; reads source only"),
    "scripts/audit_engineering.py": _tool(("--out JSON path",), "static audit of src; reads source only"),
    "scripts/baseline_environment.py": _tool(("baseline environment record JSON",), "records git commit and package versions; no provider data"),
    "scripts/benchmark_gradient_monitoring.py": _SYN(("--out JSON",), "times a synthetic training run; child processes of itself"),
    "scripts/benchmark_methods.py": _SYN(("docs/benchmark section", "--out JSON"), "times the expensive methods on synthetic inputs"),
    "scripts/benchmark_training.py": _SYN(("--out JSON",), "checkpoint cost on synthetic training"),
    "scripts/build_distributional_tracker_update.py": _tool(("tracking/updates/distributional.json",), "writes a tracker update; no data"),
    "scripts/causal_forest_coverage.py": _SYN(("--out JSON (committed numbers)",), "simulated data coverage study"),
    "scripts/check_architecture.py": _tool(("--json path", "architecture baseline JSON"), "import-graph check of src; reads source only"),
    "scripts/data_raw_inventory.py": _tool(("reports/data_raw_inventory.json", "docs/data_raw_inventory.md"), "reads and HASHES every tracked file under data/ (provider data: contents are hashed, not republished); writes the inventory. Rights stay UNKNOWN where unknown",
        data_read=(YAHOO, FRED, CFTC, DERIBIT, FOMC)),
    "scripts/dependency_compat.py": _tool(("docs/dependency_compatibility.md", "constraints-py313.txt"), "reads installed package metadata"),
    "scripts/engineering_dependencies.py": _tool(("docs/engineering_dependencies.md", "JSON reports"), "imports each optional package in a child process; reads metadata"),
    "scripts/frontend_conformance_report.py": _SYN(("docs report", "report JSON"), "runs browser probes against synthetic-data apps"),
    "scripts/measure_network_diagnostics.py": _SYN(("--out JSON",), "SYNTHETIC measured size and power"),
    "scripts/nvda_mu_allocation_study.py": _tool(("/tmp/study/{develop,plan,final}.json",), "THE CONSUMED NVDA/MU STUDY: Yahoo adjusted closes 2008-2026 through yahoo_fetch into /tmp/study/prices; its holdout is permanently consumed and the window is protected. It must NOT be run to produce a claim; the record exists so that the gate knows it downloads and what it writes (outside the repository)",
        data_read=_ETF, downloads=True, acquisition="yahoo_fetch through TickerStore into /tmp/study/prices (outside the repository); consumed holdout: do not run"),
    "scripts/observatory_report.py": _tool(("docs/research_observatory.md section",), "reads the registry and test counts; rewrites a docs section"),
    "scripts/phase2_consolidate.py": _tool(("tracking/phase_ii_requirements.csv", "PHASE_II_*.md"), "merges planning documents; no data"),
    "scripts/phase2_readiness.py": _SYN(("PHASE_II_WAVE1_READINESS.md blocks",), "measurements on synthetic frames and code structure; no provider data"),
    "scripts/phase2_tracker.py": _tool(("tracking/phase_ii_requirements.csv", "PHASE_II_IMPLEMENTATION_TRACKER.md"), "tracker; no data"),
    "scripts/preregistration_freeze.py": _tool(("a freeze record JSON",), "computes digests of an owner-approved plan and writes the freeze record. PROTECTED-HOLDOUT-ADJACENT: never run by an agent; the owner's separate approval is required"),
    "scripts/preregistration_power.py": _SYN(("--out JSON",), "power arithmetic and Monte Carlo on simulated data"),
    "scripts/requirement_dependencies.py": _tool(("reports/requirement_dependencies.json", ".md"), "reads the tracker and git log"),
    "scripts/run_alpha_ml_studies.py": _tool(("--out JSON",), "seeded studies; the real-data part calls load_default_bundle with macro on, which reads ETF and FRED data and may download a missing series into data/acquired",
        data_read=_ETF + (FRED,), downloads=True, acquisition=_MACRO_ACQ),
    "scripts/run_baseline.py": _tool(("baseline status and log files under reports/baseline",), "runs the test suite in chunks; writes logs"),
    "scripts/run_distributional_studies.py": _tool(("--out JSON",), "synthetic worlds plus the historical walk-forward on data/raw/{ticker}.csv (yahoo ETF): the committed JSON quotes derived numbers", data_read=_ETF),
    "scripts/run_execution_realism_studies.py": _SYN(("--out JSON",), "seeded synthetic execution studies"),
    "scripts/run_fundamentals_studies.py": _tool(("--out JSON",), "seeded studies on simulated fundamentals; reads the committed FOMC corpus data/raw/text/fomc (federal_reserve/fomc_statements: rights unknown) for one study", data_read=(FOMC,)),
    "scripts/run_microstructure_studies.py": _SYN(("reports/microstructure_hawkes_studies.json",), "synthetic Hawkes studies"),
    "scripts/run_network_illustration.py": _tool(("--out JSON",), "ETF panel through load_default_bundle(with_macro=False): reads the committed ETF CSVs, no macro and no download", data_read=_ETF),
    "scripts/run_options_studies.py": _SYN(("--out JSON",), "seeded synthetic options studies"),
    "scripts/run_portfolio_studies.py": _tool(("--out JSON", "docs/portfolio_engine.md tables"), "seeded studies plus a real-data section reading data/raw/{ticker}.csv (yahoo ETF); the document quotes derived numbers", data_read=_ETF),
    "scripts/run_regime_studies.py": _SYN(("reports/regime_studies.json",), "synthetic truth studies"),
    "scripts/run_research_architecture_studies.py": _SYN(("reports/research_architecture_studies.json",), "seeded simulated studies"),
    "scripts/run_sequential_simulations.py": _SYN(("reports/sequential_simulations.json", "docs section"), "Monte Carlo evidence; synthetic"),
    "scripts/run_systemic_studies.py": _SYN(("reports/systemic_studies.json",), "seeded synthetic worlds"),
    "scripts/test_order_smoke.py": _tool(("summary.json under a scratch output directory",), "runs test files in shuffled orders"),
    "scripts/tracker.py": _tool(("tracking/requirements.csv", "IMPLEMENTATION_TRACKER.md", "tracking meta"), "requirements tracker; no data"),
    "scripts/vendor_libs.py": _tool(("src/webapp/static/vendor/*.js and licences",), "copies front-end libraries OUT of installed pip packages (third-party code with its licence file); no network, no provider data"),
    "scripts/verification_coverage.py": _tool(("--json path", "tracking/verification_coverage baseline"), "reads tests and the tracker"),
    "scripts/verification_queue.py": _tool(("reports/verification_queue.json",), "reads the tracker"),
    "scripts/verify_exchanges.py": _tool(("tests/fixtures/exchanges/*.json (trimmed live responses, COMMITTED)", "docs/exchange_capabilities.md", "exchange_capabilities.json"), "sends read-only public GET requests to exchange APIs and COMMITS trimmed copies of the responses as fixtures: a retention and repository-bundling concern whose rights are per venue and not verified",
        downloads=True, acquisition="live public GETs; the trimmed responses are written into the tracked tests/fixtures/exchanges (not data/acquired): a documented gap", data_read=("exchange_public_feeds/unregistered",)),
    "scripts/verify_windows_recovery.py": _tool(("temporary files in a scratch directory",), "checkpoint-recovery probe on the local operating system"),
})

SCRIPTS.update({
    "scripts/gen_johansen_tables.py": _SYN(("src/econometrics/johansen_nodrift.json",), "Monte Carlo critical values of the Johansen tests on simulated random walks; synthetic, no provider data"),
    "scripts/notebook_io.py": _tool(("docs/notebooks/*.ipynb (executed tutorial notebooks)",), "writes an executed nbformat notebook; the tutorial code runs on the committed ETF bundle, so the notebook outputs are derived results", data_read=_ETF),
    "scripts/__init__.py": _tool((), "empty package marker (zero bytes); reads and writes nothing"),
    "scripts/run_inference_simulations.py": _SYN(("reports/phase2_inference_simulations.json", "docs section"), "Monte Carlo size, power and coverage of the Phase II inference foundations; synthetic"),
    "scripts/verify_wave3s_ar1_coverage.py": _SYN(("standard output (JSON lines)",), "an independent verifier's Monte Carlo of AR(1) coverage (Wave 3 rows); synthetic, prints results, reads no provider data"),
    "scripts/verify_wave3s_leakage_power.py": _SYN(("standard output (JSON lines)",), "an independent verifier's Monte Carlo of the leakage audit power (Wave 3 rows); synthetic, prints results, reads no provider data"),
    "scripts/verify_wave3s_mcs_size.py": _SYN(("standard output (JSON lines)",), "an independent verifier's Monte Carlo of the model-confidence-set size (Wave 3 rows); synthetic, prints results, reads no provider data"),
    "scripts/verify_wave3s_panel_coverage.py": _SYN(("standard output (JSON lines)",), "an independent verifier's Monte Carlo of the panel interval coverage (Wave 3 rows); synthetic, prints results, reads no provider data"),
    "scripts/verify_wave4e_simulations.py": _SYN(("reports/verify_wave4e_simulations.json",), "an independent verifier's Monte Carlo (Wave 4e rows); synthetic"),
    "experiments/stage15_macro.py": dict(kind="experiment", downloads=True, acquisition="--download / --force go to data/acquired through working_dir(refresh=...) (round 4; they overwrote the tracked data/raw/macro before); a missing series is downloaded there", data_read=_ETF + (FRED,), synthetic=False, writes=("tables", "figures"), note="macro features; derived tables"),
    "experiments/stage19_probabilistic.py": dict(kind="experiment", downloads=True, acquisition="ensure_macro_raw: a missing macro series is downloaded into data/acquired", data_read=_ETF + (FRED,), synthetic=False, writes=("tables", "figures"), note="probabilistic forecasts on ETF and macro data"),
    "experiments/stage23_altdata.py": dict(kind="experiment", downloads=True, acquisition="ensure_macro_raw and ensure_alt_raw: missing series (FRED, Yahoo indices, CFTC zip files) are downloaded into data/acquired", data_read=_ETF + (FRED, CFTC), synthetic=False, writes=("tables", "figures"), note="non-price data tested against price features"),
    "experiments/stage28_text.py": dict(kind="experiment", downloads=True, acquisition="a missing FOMC corpus is downloaded into data/acquired/text/fomc through working_dir (round 4; it was data/raw/text/fomc before)", data_read=_ETF + (FRED, FOMC), synthetic=False, writes=("tables", "figures"), note="FOMC statement text features"),
})
SCRIPTS.update({
    "scripts/alpha_ml_studies_doc.py": _tool(("docs/alpha_ml_lab.md numbers block",), "regenerates a docs block from reports/alpha_ml_studies.json; no provider data read directly"),
    "scripts/benchmark_reference.py": _SYN((), "pre-optimisation reference implementations used for timing; a module, writes nothing"),
    "scripts/calibrate_network_costs.py": _SYN((), "times the network building blocks on synthetic inputs and prints constants; writes nothing"),
    "scripts/count_guard_audit.py": _tool((), "static audit of count parameters in the source; prints JSON; reads source only"),
    "scripts/dataplatform_identity_demo.py": _SYN((), "prints dataset-identity observations for synthetic frames; writes nothing"),
    "scripts/dependency_registry.py": _tool((), "a registry of approved packages (data in code); writes nothing, downloads nothing (no model weights)"),
    "scripts/openmp_runtimes.py": _tool((), "lists OpenMP runtimes from /proc/self/maps; writes nothing"),
    "scripts/options_studies_doc.py": _tool(("docs/options_vol_lab.md numbers block",), "regenerates a docs block from reports/options_studies.json"),
    "scripts/preregistration_verify.py": _tool((), "verifies a pre-registration plan (digests); read-only; PROTECTED-HOLDOUT-ADJACENT: run by the owner only against a plan, never against holdout data"),
    "scripts/stress_blas_context.py": _SYN((), "stress test of a thread context manager in a fresh process; writes nothing"),
    "scripts/tracker_seed_audit.py": _tool(("tracking/requirements.csv",), "seeds the requirements tracker; no provider data"),
})
for _f, _r in SCRIPTS.items():
    _r.setdefault("acquisition", "none")
    _r["implementer_reviewed"] = True
    _r["independently_verified"] = False
    _r["reviewed_on"] = "2026-12-25"


def summary() -> dict:
    return {"scripts": len(SCRIPTS), "downloading": sorted(f for f, r in SCRIPTS.items() if r["downloads"]), "reading_provider_data": sorted(f for f, r in SCRIPTS.items() if r["data_read"]),
            "synthetic_only": sorted(f for f, r in SCRIPTS.items() if r["synthetic"] and not r["data_read"]), "implementer_reviewed": sum(r["implementer_reviewed"] for r in SCRIPTS.values()),
            "independently_verified": sum(r["independently_verified"] for r in SCRIPTS.values())}
