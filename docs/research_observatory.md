# Quantitative Research Observatory and verification coverage (MASTER_SPEC sections 20 and 23)

Status of every claim on this page: **Implemented, not independently verified.** The numbers below are printed by `python scripts/observatory_report.py` and `python scripts/verification_coverage.py --report` (measured on the repository at the commit that added this page, on a shared and loaded machine).

## 1. What it is

* **One source of truth.** `RESEARCH_REGISTRY.md` (the tables every workstream appended to) is parsed by `src/research/observatory.py` into one record per table row (240 rows: the 236 earlier ones and OB1-OB4 added here). Nothing is stored twice. The module reads the file on every change of its modification time.
* **No invention.** A field the registry (or the repository) does not state is `not_recorded` and every page prints it as **NOT RECORDED**. `partial` marks a heuristic hit: a formula-like statement in the one-line hypothesis, an assumption inside the limits cell, an implementation token that resolves to no single file.
* **Where it shows.** A card "Research Observatory" at the bottom of the *Research Evidence* page (`#evidence`; `src/webapp/static/observatory.js`, mounted by a MutationObserver, no edit of that page's script). Tabs: *Papers* (search, filters, sort, one record with all 20 fields), *Registry coverage*, *Verification coverage*.
* **API** (`src/webapp/observatory_api.py`): `GET /api/observatory/{catalog, papers, paper?id=, coverage, verification, verification/family?name=}` and `POST /api/observatory/papers` (strict JSON body). Replies carry `source: platform`.

## 2. The per-paper record (section 20)

The 20 fields of the specification: bibliographic information, DOI or verified source, hypothesis, mathematical formulation, assumptions, dataset requirements, original sample period, original benchmark, original reported results, replication methodology, replication results, reproducibility status, deviations, statistical evidence, transaction-cost assumptions, economic significance, limitations, implementation files, tests, integration opportunities.

The registry's columns carry: reference, hypothesis/result used, implementation, tests, reproducibility, deviations **and** limits (one column; the record shows it under both fields), verification status. Everything else is NOT RECORDED unless a row carries a **labelled fact**, written `[[Original sample: ...]]` (labels: Original sample, Original benchmark, Reported results, Transaction costs, Economic significance, Statistical evidence, Dataset requirements, Assumptions, Formulation, Integration) and only where the fact was read in a named source. Only OB1-OB4 carry labelled facts.

Coverage of the 240 records (`scripts/observatory_report.py`):

| Field | recorded | partial | not recorded |
|---|---|---|---|
| Bibliographic information | 240 | 0 | 0 |
| DOI or verified source | 139 | 71 | 30 |
| Hypothesis | 179 | 0 | 61 |
| Mathematical formulation | 0 | 23 | 217 |
| Assumptions | 0 | 5 | 235 |
| Dataset requirements / Original sample period / Original benchmark / Original reported results | 1 / 2 / 2 / 3 | 0 | 239 / 238 / 238 / 237 |
| Replication methodology / results / reproducibility status | 240 / 215 / 215 | 0 | 0 / 25 / 25 |
| Deviations, Limitations | 198 | 0 | 42 |
| Statistical evidence, Economic significance, Integration opportunities | 0 | 0 | 240 |
| Transaction-cost assumptions | 1 | 0 | 239 |
| Implementation files | 151 | 17 | 72 |
| Tests | 105 | 0 | 135 |

**The registry is a bibliographic and implementation record, not a research dossier**: it never recorded the original sample period, benchmark, reported results, costs or economic significance of the papers. That is a gap in the registry, shown as such, not something the Observatory can fill. Sections 4 and 6 say what was done about it for the priority papers.

### Derived labels (rule-based; precision measured)

* `reading_depth` - the deepest reading the *row itself* claims: `read_in_full`, `read_in_part`, `abstract_only`, `bibliographic_only` (record verified, nothing of the text read), `not_read` (named from memory / not verified), `mixed` (a bundled row with both kinds of claim), `not_recorded`. Over the 240 rows: bibliographic only 152, abstract only 39, not read 24, read in part 7, mixed 8, not recorded 10, **read in full 0**.
* `publication_status` (venue class from the reference text) and `maturity`: *established* = a peer-reviewed venue or a classical book whose record was verified; *preliminary* = preprint, working paper, unknown venue, or a record not verified (189 / 51). This describes the **record**; it is not a statement about whether a result is true.
* `replication_status`: `replicated` (published numbers reproduced), `not_replicated` (implemented or derived without that claim), `not_implemented`, `not_recorded` (203 / 12 / 25; **replicated 0**: no row claims a reproduced number).
* 125 of the 240 rows bundle several references in one row (heuristic: distinct years and DOIs); the labels are then per row, which is why `mixed` exists.

**Measured accuracy** against hand labels (`tests/fixtures/observatory_labels.json`; one labeller, the rules' author; the registry text was read by the labeller, nothing else): on the 60-row sample the rules were tuned on, reading depth 60/60, publication 60/60, replication 57/60; on a **held-out** 40-row sample labelled afterwards, reading depth 37/40, publication 38/40, replication 38/40. The held-out figures are the honest ones; the errors are listed in `tests/test_observatory.py`'s fixtures (for example two bundled rows labelled `mixed` that are bibliographic-only because the unverified item is a constant, not a paper). Precision of the `mixed` label is low (0 of 2 on the held-out sample); read it as "review this row".

### Links

Implementation tokens (in backticks) are resolved to existing files by suffix match (`validation/sequential.py`, `network.factors.rolling_pca_residuals`), a bare identifier is looked up as a definition in the files of the same cell or, if unique, in `src` (`symbol_global`). Test paths (with globs) are checked on disk. Of 279 tokens 18 do not resolve to one file or are ambiguous; 216 symbols were looked up and all were found. 72 rows name no implementation (references used for context) and 135 name no tests. Tracker rows are linked through the `references` column of `tracking/requirements.csv` (ranges such as `RC1-RC24` expand); 158 records are cited by at least one tracker row. The status shown is the status of the **implementing requirement**, never of the paper.

## 3. The specification's priority list and foundational authors

Keyword matches in registry rows (`GET /api/observatory/coverage`); a match says a row *mentions* the topic, not that it is a particular paper (the specification cites none).

| Priority topic | rows |
|---|---|
| Dynamic residual network statistical arbitrage | N1, N2, OB1 |
| Common-factor-adjusted Hawkes | RH4, RH8 |
| Sequential inference | R1, R2, R3, R8 |
| E-backtesting of ES | R9 |
| Eigenvector-regularised covariance | RC4, RC5, RC6, RC7 |
| BOCPD | RG1 |
| Distributional alpha forecasting | DF1-DF3, DF6-DF10, ... (10) |
| RL for delta-vega hedging | OB2, OV9, OV10 |
| Liquidity-driven forced selling | SY9, SY10 |
| Rough volatility | ML25, OV3, OV5 |
| Robust portfolio construction | ML14, ML18, PE3, PE4 |
| Financial ML replication | AM9, AM17, OB4 |

Foundational authors, all with at least one row: Ramdas et al. (10 rows), Adams and MacKay (RG1), Ledoit and Wolf (RC1-RC4, DF22), Fan et al. (RC7), Avellaneda and Lee (N1), Bacry et al. (RH4-RH6), Gatheral et al. (ML25, OV1, OV3, OV5, OV16), Buehler et al. (OV10), Greenwood et al. (SY9), Gibbs and Candes (DF7), Gneiting and Raftery (DF1), Chernozhukov et al. (DF5, ML44). **No foundational author was missing**; what was missing were rows naming a specific recent paper for four priority topics, which is what section 4 adds. All of these rows are at most "bibliographic" or "abstract" level: not one source was read in full, and not one result was replicated.

## 4. Rows added (RESEARCH_REGISTRY.md, section "Research Observatory additions")

Each was checked on 2026-12-11 by fetching the arXiv abstract page (OB1-OB3) or by a web search whose result summarised the published abstract (OB4). **No full text was read.** All carry `reading_depth = abstract_only` and `replication = not_implemented`.

| id | paper | what the abstract states (recorded as labelled facts) | what stays NOT RECORDED |
|---|---|---|---|
| OB1 | Zhu, Zhu, Martin, Cucuringu, *Graph-Informed Deep Factor Model for Statistical Arbitrage*, arXiv:2611.34209 (v1 25 Nov 2026, v2 28 Nov 2026) | daily U.S. equities 2015-2024; benchmarks classical factor models, deep-learning methods, Avellaneda-Lee rule; out-of-sample Sharpe 1.78 under that rule | costs, whether the Sharpe ratio is net, tables |
| OB2 | Colombi, Di Francesco, Rossi, *Delta-Vega Hedging with Deep Reinforcement Learning: From Simulation to Reality*, arXiv:2611.32790 (24 Nov 2026) | PPO on synthetic stochastic-volatility paths; S&P 500 index options; Delta and Delta-Vega benchmarks; qualitative results (PPO matches Delta-Vega at baseline costs, outperforms as costs rise; two-instrument hedges roughly halve P&L dispersion of the Delta hedge) | the historical period, numbers, cost model details |
| OB3 | Cao et al., *Gamma and Vega Hedging Using Deep Distributional Reinforcement Learning*, arXiv:2205.05614 (v1 2022, v4 4 Jan 2023) | method (D4PG with quantile regression, three objectives) | data, sample, benchmark (the abstract gives none); journal venue unconfirmed, so the record is labelled preliminary |
| OB4 | Hou, Xue, Zhang, *Replicating Anomalies*, Review of Financial Studies 33(5):2019-2133 (2020) | 65% of 452 anomalies fail |t| > 1.96 with microcaps mitigated; 82% fail the multiple-testing hurdle 2.78 (search-result summary of the abstract; the working paper reports 447) | DOI (not retrieved), full numbers |

OB1 is the *closest verified match* to the specification's "dynamic residual network statistical arbitrage"; the specification cites no paper, so the identification is an inference. The arXiv identifiers and dates (November 2026) were confirmed on the arXiv pages, not from memory. **Not added** although a search surfaced them: *Price-mediated contagion with endogenous market liquidity* (arXiv:2311.05977) and arXiv:2603.14546 for "liquidity-driven forced selling" - the search results named no authors and the pages were not fetched, so no row was written (the priority topic is covered by SY9, SY10 and SY12).

## 5. Verification coverage (section 23)

`src/research/verification_coverage.py` scans `tests/test_*.py` with `ast` (nothing is imported or run): 10 101 tests in 768 files (about 12 s on a loaded machine; the API starts the scan in a background thread and the page polls).

* **Attribution.** A test counts for a code family (a top-level package of `src`, 53 of them) only if its body, or a fixture or same-file helper it reaches (two levels), references a name imported from that family (*direct*, 9 388 tests). Files that import a family without any test reaching it are reported as *file level* and never added. Per module, the report lists modules that no test reaches.
* **Three matrices** per family: the **15 test categories** of section 23, the **11 "where applicable" techniques** (property-based, finite-difference, Monte Carlo confidence interval, simulation-based calibration, gradient verification, solver feasibility, PSD, no-arbitrage, conservation/accounting, leakage, timestamp integrity) and the **11 empirical-strategy requirements** (walk-forward, purged CV, embargo, out-of-sample, nested selection, multiple testing, costs, liquidity, benchmarks, robustness, prospective; for the 17 strategy-bearing families, a declared list). Beside them: the tracker's rows and statuses for the family (`files` column), so *tests tagged* and *independently verified* are never confused.
* **Infrastructure families** (webapp, utils, store, ops, ...; declared list `INFRASTRUCTURE`) are shown but excluded from the model gap totals, because most categories do not apply to them. Applicability is a judgement; it is in the code, not hidden.
* **Findings** (`--report`): of 570 model-family x category cells (38 families x 15) **346** have at least one tagged test and 224 have none; 5 871 tests carry no category tag. Families with the most empty categories: signalbook (14 of 15), swaps (13), universelab (13), causal (12), numerics (12), riskengine (12). **No test in the repository uses the `hypothesis` library** (the report's "property-based (hypothesis) tests" is 0); 19 tests are tagged *property-based* by name only ("holds for random inputs"), which is a weaker thing.
* **The tagging rules are heuristics, and weak.** Measured on stratified hand-judged samples of the tags (`tests/fixtures/verification_labels.json`; one judge; drawn after two earlier rounds of rule tightening whose own samples were discarded): **test categories 48 of 60 tags correct (80%)**, techniques 20 of 33 (61%), empirical requirements 24 of 33 (73%). The rules scored 45 of 75 (60%) on the second round's sample, before the last round of tightening that this sample (80%) follows. Per category: analytical, known solutions, parameter recovery, synthetic recovery, convergence and reproducibility 100% (4 of 4 each), the rest 50-75% (extreme values and dimensional consistency and performance: 2 of 4). **Recall is poor**: on a uniform random sample of 30 tests, a reader would assign 20 category tags in all; the rules found 8 (40%), and 7 further tags they gave were not in that list, and the counts are therefore *lower bounds on what exists* and *upper bounds on what is verified*. "Stability" is tagged for only 6 tests: that is mostly the rules not finding the wording, not proof of absence. Samples are small; the intervals are wide.
* **Regression check.** `python scripts/verification_coverage.py` compares the repository with `tracking/verification_coverage_baseline.json` and exits 1 if a family's direct tests or any category/technique/empirical count fell, a family disappeared, the number of modules with no direct test grew, or the baseline was made with other rules. `--update-baseline` rewrites it (do this deliberately); `--report` prints the findings above; `--json PATH` writes the full matrices. A new module without a test counts as a regression by design; the lead updates the baseline after a merge that adds modules.

## 6. What is not done

* Not one record is read in full; the Observatory cannot raise a record above what its row claims. Priority-paper details (sample, benchmark, results, costs) are recorded for OB1-OB2 and partly OB4 only, from abstracts; the other 236 rows still lack them, and filling them needs the papers read.
* The mathematical formulation, assumptions, dataset requirements and integration opportunities are not recorded for any paper; 23 rows carry a formula-like one-line statement (shown as `partial`).
* "Replication results" are derived: no registry row claims a reproduced number; none is replicated.
* The verification matrices are name- and docstring-based; there is no coverage by execution (no line or branch coverage was run), no mutation testing, and per-function attribution is name-reachability, not call tracing.
* Browser tests run in Chromium only. The page was checked at 390 px width for horizontal overflow and console errors.
* The tracker rows S20.* and S23.* are *Implemented - unverified*; an independent verification pass is still needed.

## 7. References

All entries are in `RESEARCH_REGISTRY.md` (OB1-OB4 for this work). No reference on this page was added from memory.
