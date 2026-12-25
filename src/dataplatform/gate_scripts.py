"""Per-script record of the experiment, benchmark and Phase II scripts that the writer scan maps to the ``writer.scripts`` path (gate stage round 3, finding V3: "per-script verification of the 23 experiment and benchmark
script mappings").

Each record says what the script READS (provider data or synthetic), whether it DOWNLOADS, and what it WRITES and where. ``implementer_reviewed`` means that the implementer enumerated every write, download and data-read site
of the script (by an AST and text extraction of the whole file, then reading each hit with its context), not that the whole script was read line by line; ``independently_verified`` stays False until stage 4. ``data_read`` names the
registry datasets (the keys of ``gate.PATHS``) the script's inputs come from, ``()`` for none. A script that reads provider data and writes a repository file is an EXPORT path under the stage-3 rule (the mapping
``writer.scripts`` is class ``export``): its outputs are derived results of provider data, and a derived result is not redistributable until the rights say so."""
from __future__ import annotations

YAHOO, FRED, CFTC = "yahoo/equity_etf_daily", "fred/macro_series_csv", "cftc/commitments_of_traders"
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
    "experiments/library_survey.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("docs/strategy_survey.md", "tables/*.csv"), note="runs the rule-based library on the ETF panel and writes derived tables and docs"),
    "experiments/live_feed_smoke.py": dict(kind="experiment", downloads=True, acquisition="network read of public feeds for a smoke check; NOTHING is retained (a temporary directory is read back and deleted); the only writes are --json and the GITHUB step summary", data_read=(), synthetic=False,
        writes=("--json path", "step summary file (append)"), note="does not write to data/raw or data/acquired; the fetched content is checked for shape and discarded"),
    "experiments/plant_bugs.py": dict(kind="experiment", downloads=False, data_read=(), synthetic=True, writes=("a temporary COPY of the repository (never the checkout)", "--out record outside the tracked trees"),
        note="mutation testing tool: plants one bug at a time in a SCRATCH copy; since round 3 audit() refuses a real checkout and main() refuses an --out inside a tracked tree"),
    "experiments/run_all.py": dict(kind="experiment", downloads=True, acquisition="stage 1 --download only, through experiments/stage01_data.py (now into data/acquired)", data_read=_ETF, synthetic=False, writes=("--fresh removes generated outputs only (shutil.rmtree on output directories); raw data left untouched",),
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
    "experiments/stage30_library.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("processed/stage30_returns.csv", "figures", "tables"), note="library search on the ETF bundle"),
    "experiments/stage34_foundation.py": dict(kind="experiment", downloads=True, acquisition="MODEL WEIGHTS only: a Hugging Face hub download at run time when the optional chronos package is installed (cached outside the repository); stage34_model.json records the model name and hub revision", data_read=_ETF, synthetic=False,
        writes=("tables/stage34_model.json", "figures", "tables"), note="a weights download is not provider data, but the owner's rule applies: record identity, checksum and training cutoff BEFORE a download; only the revision is recorded here, so the stage must not be run until that record exists (limitation)"),
    "experiments/strategies.py": dict(kind="experiment", downloads=False, data_read=_ETF, synthetic=False, writes=("cached weight CSVs with a stamp file",), note="model ladder weight builders; the cache is keyed by the data, so a re-downloaded dataset invalidates it"),
    "experiments/timing_world.py": dict(kind="experiment", downloads=False, data_read=(), synthetic=True, writes=("a CSV inside a temporary directory",), note="simulated worlds with a known truth; no provider data"),
    "scripts/run_ts_simulations.py": dict(kind="script", downloads=False, data_read=(), synthetic=True, writes=("reports/ts_simulations.json",), note="Wave 4 time-series simulations: synthetic only"),
    "scripts/run_ts_retrospective.py": dict(kind="script", downloads=False, data_read=_ETF, synthetic=False, writes=("reports/ts_retrospective.json",), note="Wave 4 pre-registered retrospective study: reads data/raw/{SPY,TLT,GLD,EEM}.csv (yahoo, redistribution 'no') and commits a derived JSON; evidence class retrospective, not prospective"),
}
for _f, _r in SCRIPTS.items():
    _r.setdefault("acquisition", "none")
    _r["implementer_reviewed"] = True
    _r["independently_verified"] = False
    _r["reviewed_on"] = "2026-12-25"


def summary() -> dict:
    return {"scripts": len(SCRIPTS), "downloading": sorted(f for f, r in SCRIPTS.items() if r["downloads"]), "reading_provider_data": sorted(f for f, r in SCRIPTS.items() if r["data_read"]),
            "synthetic_only": sorted(f for f, r in SCRIPTS.items() if r["synthetic"] and not r["data_read"]), "implementer_reviewed": sum(r["implementer_reviewed"] for r in SCRIPTS.values()),
            "independently_verified": sum(r["independently_verified"] for r in SCRIPTS.values())}
