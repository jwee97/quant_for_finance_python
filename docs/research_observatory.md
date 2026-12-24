# Quantitative Research Observatory and verification coverage (MASTER_SPEC sections 20 and 23)

Status of every claim on this page: **Implemented, not independently verified** (an independent pass verified S20.0.02 only, and found defects in the rest that this revision fixes). The numbers in this page sit behind invisible HTML marker comments (a `k:` marker before a number, an `n:` pair around a text) and are written by `python scripts/observatory_report.py --write-docs` from the repository (`--check-docs` reports stale ones; `tests/test_observatory.py` fails when any is stale). They were measured on a shared, loaded machine.

## 1. What it is

* **One source of truth.** `RESEARCH_REGISTRY.md` (the tables every workstream appended to) is parsed by `src/research/observatory.py` into one record per table row (<!--k:rows-->240 rows: the 236 earlier ones and OB1-OB4 added here). Nothing is stored twice. The module re-reads the file when its modification time changes.
* **No invention.** A field the registry (or the repository) does not state is `not_recorded` and every page prints it as **NOT RECORDED**. `partial` marks a heuristic hit, always **one verbatim clause of one registry cell** (never text joined across cells): a formula-like clause of the one-line hypothesis, an assumption clause of the limits or reproducibility cell, an implementation token that resolves to no single file.
* **Publication year** is shown only when it can be read from a recognised citation position: the first parenthesised year `(2004)` (a later year that follows a corrigendum, working-paper, NBER or arXiv mention of the same citation is ignored), a conference year (`ICLR 2017`, `(published 1995)`, `Nov. 1990`), else an `arXiv:YYMM` identifier. Page numbers and other four-digit numbers are never read as years. A row that cites several references with different years has **no** year (<!--k:year_none-->31 of the rows are undated); `sort=year` lists undated rows last in both directions.
* **Where it shows.** A card "Research Observatory" at the bottom of the *Research Evidence* page (`#evidence`; `src/webapp/static/observatory.js`, mounted by a MutationObserver, no edit of that page's script). Tabs: *Papers* (search, filters, sort, one record with all 20 fields), *Registry coverage*, *Verification coverage*.
* **API** (`src/webapp/observatory_api.py`): `GET /api/observatory/{catalog, papers, paper?id=, coverage, verification, verification/family?name=}` and `POST /api/observatory/papers` (strict JSON body). Replies carry `source: platform`.

## 2. The per-paper record (section 20)

The 20 fields of the specification: bibliographic information, DOI or verified source, hypothesis, mathematical formulation, assumptions, dataset requirements, original sample period, original benchmark, original reported results, replication methodology, replication results, reproducibility status, deviations, statistical evidence, transaction-cost assumptions, economic significance, limitations, implementation files, tests, integration opportunities.

The registry's columns carry: reference, hypothesis/result used, implementation, tests, reproducibility, deviations **and** limits (one column; the record shows it under both fields), verification status. Everything else is NOT RECORDED unless a row carries a **labelled fact**, written `[[Original sample: ...]]` (labels: Original sample, Original benchmark, Reported results, Transaction costs, Economic significance, Statistical evidence, Dataset requirements, Assumptions, Formulation, Integration) and only where the fact was read in a named source. Only OB1-OB4 carry labelled facts.

Coverage of the records (`python scripts/observatory_report.py`):

<!--t:fields-->
| Field | recorded | partial | not recorded |
|---|---|---|---|
| Bibliographic information | 240 | 0 | 0 |
| DOI or verified source | 139 | 72 | 29 |
| Hypothesis | 179 | 0 | 61 |
| Mathematical formulation | 0 | 23 | 217 |
| Assumptions | 0 | 5 | 235 |
| Dataset requirements | 1 | 0 | 239 |
| Original sample period | 2 | 0 | 238 |
| Original benchmark | 2 | 0 | 238 |
| Original reported results | 3 | 0 | 237 |
| Replication methodology | 240 | 0 | 0 |
| Replication results | 209 | 0 | 31 |
| Reproducibility status | 209 | 0 | 31 |
| Deviations | 198 | 0 | 42 |
| Statistical evidence | 0 | 0 | 240 |
| Transaction-cost assumptions | 1 | 0 | 239 |
| Economic significance | 0 | 0 | 240 |
| Limitations | 198 | 0 | 42 |
| Implementation files | 150 | 18 | 72 |
| Tests | 105 | 0 | 135 |
| Integration opportunities | 0 | 0 | 240 |
<!--/t-->

**The registry is a bibliographic and implementation record, not a research dossier**: it never recorded the original sample period, benchmark, reported results, costs or economic significance of the papers. That is a gap in the registry, shown as such, not something the Observatory can fill. Sections 4 and 6 say what was done about it for the priority papers.

### Derived labels (rule-based; accuracy measured)

* `reading_depth` - the deepest reading the *row itself* claims: `read_in_full`, `read_in_part` (a row says which parts of the text were read; a negated statement such as "text not re-read" does not count), `abstract_only`, `bibliographic_only` (record verified, nothing of the text read), `not_read` (named from memory / not verified), `mixed` (a **bundled** row with both kinds of claim; a single-reference row that says "volume not verified" or "constants as recalled" is not mixed), `not_recorded`. Over the <!--k:rows-->240 rows: bibliographic only <!--k:rd_biblio-->161, abstract only <!--k:rd_abstract-->39, not read <!--k:rd_notread-->24, read in part <!--k:rd_part-->6, mixed <!--k:rd_mixed-->5, not recorded <!--k:rd_notrec-->5, **read in full <!--k:rd_full-->0**.
* `publication_status` (venue class from the reference text) and `maturity`: *established* = a peer-reviewed venue or a classical book whose record was verified; *preliminary* = preprint, working paper, unknown venue, or a record not verified (<!--k:mat_est-->198 / <!--k:mat_prelim-->42). This describes the **record**; it is not a statement about whether a result is true. Venues are recognised from a curated list of journal and proceedings names that occur in the registry's own rows (including Physical Review, Advances in Mathematics, IEE Proceedings); practitioner magazines (Risk, Wilmott) and bank notes stay `unknown`.
* `replication_status`: `replicated` (published numbers reproduced), `not_replicated` (implemented or derived without that claim), `not_implemented`, `not_recorded` (a cell that says nothing of the kind) - <!--k:rep_notrep-->197 / <!--k:rep_notimpl-->12 / <!--k:rep_notrec-->31; **replicated <!--k:rep_done-->0**: no row claims a reproduced number.
* <!--k:bundled-->26 of the rows bundle several references (the count of distinct citation years or identifiers; a heuristic); the labels are then per row, which is why `mixed` exists.

**Measured accuracy** against hand labels (`tests/fixtures/observatory_labels.json`; one labeller, the rules' author): on the 60-row sample the rules were tuned on, <!--n:acc_tuned-->reading depth 60/60, publication 60/60, replication 58/60<!--/n-->; on the 40-row sample labelled afterwards, <!--n:acc_held-->reading depth 39/40, publication 40/40, replication 38/40<!--/n-->. This second sample is **no longer fully held out**: the replication rule for rows that have no reproducibility cell was widened on 2026-12-14 using words from five of its rows (DF3, DF5, DF12, N4, N6), so the replication figure is tuned on it; the figures before the fixes were 37/40, 38/40 and 38/40. The independent verifier's own 40 fresh rows scored 38/40, 38/40 and 37/40 against the earlier rules. Precision of the `mixed` label remains low; read it as "review this row".

### Links

Implementation tokens (in backticks) are resolved to existing files by suffix match (`validation/sequential.py`, `network.factors.rolling_pca_residuals`), a bare identifier is looked up as a definition in the files of the same cell or, if unique, in `src` (`symbol_global`). Test paths (with globs) are checked on disk. Of <!--k:tok_total-->279 tokens <!--k:tok_unres-->19 do not resolve to one file or are ambiguous; <!--k:sym_checked-->215 symbols were looked up and all were found. <!--k:no_impl-->72 rows name no implementation (references used for context) and <!--k:no_tests-->135 name no tests. Tracker rows are linked through the `references` column of `tracking/requirements.csv` (ranges such as `RC1-RC24` expand); <!--k:tracker_cited-->159 records are cited by at least one tracker row. The status shown is the status of the **implementing requirement**, never of the paper.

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

Foundational authors, all with at least one row: Ramdas et al. (10 rows), Adams and MacKay (RG1), Ledoit and Wolf (RC1-RC4, DF22), Fan et al. (RC7), Avellaneda and Lee (N1), Bacry et al. (RH4-RH6), Gatheral et al. (ML25, OV1, OV3, OV5; OV16, a catch-all row of classical results that says "NOT re-verified", is listed apart as excluded, not counted), Buehler et al. (OV10), Greenwood et al. (SY9), Gibbs and Candes (DF7), Gneiting and Raftery (DF1), Chernozhukov et al. (DF5, ML44). **No foundational author was missing**; what was missing were rows naming a specific recent paper for four priority topics, which is what section 4 adds. The independent verifier compared 31 of these rows (all 12 groups) with Crossref, arXiv, PMLR and RePEc on 2026-12-14 and found no wrong bibliographic detail. All of these rows are at most "bibliographic" or "abstract" level in what the *registry* says was read: not one source was read in full, and not one result was replicated.

## 4. Rows added (RESEARCH_REGISTRY.md, section "Research Observatory additions")

OB1, OB2 and OB4 were checked on 2026-12-11 by fetching the arXiv abstract page (OB1, OB2) or by a web search whose result summarised the published abstract (OB4); OB3 was checked on the arXiv page and, on 2026-12-14, against its Crossref record. **No full text was read.** All carry `reading_depth = abstract_only` and `replication = not_implemented`.

| id | paper | what the abstract states (recorded as labelled facts) | what stays NOT RECORDED |
|---|---|---|---|
| OB1 | Zhu, Zhu, Martin, Cucuringu, *Graph-Informed Deep Factor Model for Statistical Arbitrage*, arXiv:2611.34209 (v1 25 Nov 2026, v2 28 Nov 2026) | daily U.S. equities 2015-2024; benchmarks classical factor models, deep-learning methods, Avellaneda-Lee rule; out-of-sample Sharpe 1.78 under that rule | costs, whether the Sharpe ratio is net, tables |
| OB2 | Colombi, Di Francesco, Rossi, *Delta-Vega Hedging with Deep Reinforcement Learning: From Simulation to Reality*, arXiv:2611.32790 (24 Nov 2026) | PPO on synthetic stochastic-volatility paths; S&P 500 index options; Delta and Delta-Vega benchmarks; qualitative results (PPO matches Delta-Vega at baseline costs, outperforms as costs rise; two-instrument hedges roughly halve P&L dispersion of the Delta hedge) | the historical period, numbers, cost model details |
| OB3 | Cao et al., *Gamma and Vega Hedging Using Deep Distributional Reinforcement Learning*, arXiv:2205.05614; published in *Frontiers in Artificial Intelligence* 6 (2023), article 1129370, doi:10.3389/frai.2023.1129370 (Crossref) | method (D4PG with quantile regression, three objectives) | data, sample, benchmark (the abstract gives none; the article text was not read) |
| OB4 | Hou, Xue, Zhang, *Replicating Anomalies*, Review of Financial Studies 33(5):2019-2133 (2020) | 65% of 452 anomalies fail an absolute t-value of 1.96 with microcaps mitigated; 82% fail the multiple-testing hurdle 2.78 (search-result summary of the abstract; the working paper reports 447) | DOI (not retrieved), full numbers |

OB1 is the *closest verified match* to the specification's "dynamic residual network statistical arbitrage"; the specification cites no paper, so the identification is an inference. **Not added** although a search surfaced them: *Price-mediated contagion with endogenous market liquidity* (arXiv:2311.05977) and arXiv:2603.14546 for "liquidity-driven forced selling" - no authors were seen and the pages were not fetched (the topic is covered by SY9, SY10 and SY12).

## 5. Verification coverage (section 23)

<<<<<<< HEAD
`src/research/verification_coverage.py` scans `tests/test_*.py` with `ast` (nothing is imported or run): <!--k:tests-->14 995 tests in <!--k:files-->1067 files (about 12-17 s on a loaded machine; the API starts the scan in a background thread, reports `progress` (files done of total) while it runs, and the page polls; a failed scan is retried after a growing pause of 2, 4, ... 60 s).

* **Attribution.** A test counts for a code family (a top-level package of `src`, <!--k:families-->56 of them) only if its body, or a fixture or same-file helper it reaches (two levels), references a name imported from that family (*direct*, <!--k:direct-->13 343 tests; `from src import signalbook` counts for `signalbook`, not for the root). Files that import a family without any test reaching it are reported as *file level* and never added. Per module, the report lists modules that no test reaches.
* **Three matrices** per family: the **15 test categories** of section 23, the **11 "where applicable" techniques** (property-based, finite-difference, Monte Carlo confidence interval, simulation-based calibration, gradient verification, solver feasibility, PSD, no-arbitrage, conservation/accounting, leakage, timestamp integrity) and the **11 empirical-strategy requirements** (walk-forward, purged CV, embargo, out-of-sample, nested selection, multiple testing, costs, liquidity, benchmarks, robustness, prospective; for the 17 strategy-bearing families, a declared list). Beside them: the tracker's rows and statuses for the family (`files` column), so *tests tagged* and *independently verified* are never confused. The page prints each tag's measured precision as the first row of the matrix.
* **Infrastructure families** (webapp, utils, store, ops, ...; declared list `INFRASTRUCTURE`) are shown but excluded from the model gap totals, because most categories do not apply to them. Applicability is a judgement; it is in the code, not hidden.
* **Findings** (`--report`): of <!--k:cells_total-->615 model-family x category cells (<!--k:model_families-->41 families x 15) <!--k:cells_cov-->383 have at least one tagged test and <!--k:cells_empty-->232 have none; of the covered cells only <!--k:cells_supp-->254 have 3 or more tagged tests and <!--k:cells_thin-->129 have just 1-2, which at the measured precision can be false positives alone: read those as hints, not coverage. <!--k:no_tag-->8 490 tests carry no category tag. Families with the most empty categories: <!--n:gaps_top-->causal (12 of 15), numerics (12 of 15), riskengine (12 of 15), signalbook (12 of 15), swaps (12 of 15), finml (11 of 15)<!--/n-->. **Tests use the `hypothesis` library** (approved as a pinned test-only dependency, OD-11; the report's "property-based (hypothesis) tests" count is <!--k:hyp_tests-->667); a few tests are tagged *property-based* by name only ("holds for random inputs"), which is a weaker thing.
=======
`src/research/verification_coverage.py` scans `tests/test_*.py` with `ast` (nothing is imported or run): <!--k:tests-->14 995 tests in <!--k:files-->1067 files (about 12-17 s on a loaded machine; the API starts the scan in a background thread, reports `progress` (files done of total) while it runs, and the page polls; a failed scan is retried after a growing pause of 2, 4, ... 60 s).

* **Attribution.** A test counts for a code family (a top-level package of `src`, <!--k:families-->56 of them) only if its body, or a fixture or same-file helper it reaches (two levels), references a name imported from that family (*direct*, <!--k:direct-->13 343 tests; `from src import signalbook` counts for `signalbook`, not for the root). Files that import a family without any test reaching it are reported as *file level* and never added. Per module, the report lists modules that no test reaches.
* **Three matrices** per family: the **15 test categories** of section 23, the **11 "where applicable" techniques** (property-based, finite-difference, Monte Carlo confidence interval, simulation-based calibration, gradient verification, solver feasibility, PSD, no-arbitrage, conservation/accounting, leakage, timestamp integrity) and the **11 empirical-strategy requirements** (walk-forward, purged CV, embargo, out-of-sample, nested selection, multiple testing, costs, liquidity, benchmarks, robustness, prospective; for the 17 strategy-bearing families, a declared list). Beside them: the tracker's rows and statuses for the family (`files` column), so *tests tagged* and *independently verified* are never confused. The page prints each tag's measured precision as the first row of the matrix.
* **Infrastructure families** (webapp, utils, store, ops, ...; declared list `INFRASTRUCTURE`) are shown but excluded from the model gap totals, because most categories do not apply to them. Applicability is a judgement; it is in the code, not hidden.
* **Findings** (`--report`): of <!--k:cells_total-->615 model-family x category cells (<!--k:model_families-->41 families x 15) <!--k:cells_cov-->383 have at least one tagged test and <!--k:cells_empty-->232 have none; of the covered cells only <!--k:cells_supp-->254 have 3 or more tagged tests and <!--k:cells_thin-->129 have just 1-2, which at the measured precision can be false positives alone: read those as hints, not coverage. <!--k:no_tag-->8 490 tests carry no category tag. Families with the most empty categories: <!--n:gaps_top-->causal (12 of 15), numerics (12 of 15), riskengine (12 of 15), signalbook (12 of 15), swaps (12 of 15), finml (11 of 15)<!--/n-->. **Tests use the `hypothesis` library** (approved as a pinned test-only dependency, OD-11; the report's "property-based (hypothesis) tests" count is <!--k:hyp_tests-->667); a few tests are tagged *property-based* by name only ("holds for random inputs"), which is a weaker thing.
>>>>>>> worktree-agent-adf335221f1ea2ff9
* **The tagging rules are heuristics, and weak.** Measured on stratified hand-judged samples of the tags (`tests/fixtures/verification_labels.json`; one judge; drawn after earlier rounds of rule tightening whose own samples were discarded): **test categories <!--n:p_cat-->48 of 60 (80%)<!--/n--> of the judged tags correct**, techniques <!--n:p_tech-->28 of 35 (80%)<!--/n-->, empirical requirements <!--n:p_emp-->24 of 33 (73%)<!--/n-->. Per tag the figures are in the page. **Recall is poor**: on a uniform random sample of <!--k:recall_tests-->30 tests a reader would assign category tags in all; the rules found <!--n:recall-->8 of 20 (40%)<!--/n-->. Therefore a count is **approximate in both directions**: some tagged tests do not check the thing, and many tests that do are not tagged ("stability" is tagged for only a handful of tests: mostly the rules not finding the wording, not proof of absence). Samples are small; the intervals are wide. After the independent verification the three weakest technique rules were rewritten (conservation/accounting had been right in 3 of 8 judged tags, Monte Carlo CI in 1 of 3, gradient verification mostly picked up gradient-monitoring tests); on a fresh sample of 5 tests each the rewritten rules were right in 3, 3 and 5; two false positives of the first two ("conservative", "recovers the true") were then removed by word-boundary fixes made after seeing them, so those two figures are tuned on their own sample.
* **Regression check.** `python scripts/verification_coverage.py` (the CI check) compares the repository with `tracking/verification_coverage_baseline.json` and exits 1 if a family's direct tests or any category/technique/empirical count fell, a family disappeared, the number of modules with no direct test grew, or the baseline was made with other rules. Every failure names up to five tests that caused it, read from the per-test detail kept beside the baseline (`tracking/verification_coverage_baseline.tests.json.gz`: which family and tags each test had); a test renamed inside its file with its tags kept is not a cause (and does not change a count). A deliberate removal or rewording is accepted by `python scripts/verification_coverage.py --update-baseline` (review the diff first), then `python scripts/observatory_report.py --write-docs`. `--report` prints the findings above; `--json PATH` writes the full matrices. A new module without a test counts as a regression by design.
* **What the unit tests pin, and what they do not.** Numbers that come from the registry (rows, labels, field coverage, tracker citations) are pinned exactly: they fail when the registry or tracker changes without `--write-docs`. Numbers that depend on how many tests the repository has (tests, files, cells, gaps) are written from the **committed baseline**; the tests check that the page agrees with the baseline and that the baseline is loadable and internally consistent, not that either equals the live repository, so adding a test anywhere never breaks them. The live comparison is the CI script above.

## 6. What is not done

* Not one record is read in full; the Observatory cannot raise a record above what its row claims. Priority-paper details (sample, benchmark, results, costs) are recorded for OB1, OB2 and OB4 only, from abstracts; the other rows still lack them, and filling them needs the papers read.
* The mathematical formulation, assumptions, dataset requirements and integration opportunities are not recorded for any paper; some rows carry a formula-like clause or an assumption clause of the registry (shown as `partial`).
* "Replication results" are derived: no registry row claims a reproduced number; none is replicated.
* The verification matrices are name- and docstring-based; there is no coverage by execution (no line or branch coverage was run), no mutation testing, and per-function attribution is name-reachability, not call tracing. The scan returns progress but no partial matrix.
* Browser tests run in Chromium only. The page was checked at 390 px width for horizontal overflow and console errors.
* The tracker rows S20.0.01, S20.0.03 and S23.0.01-.03 are not Verified; an independent re-verification is still needed.

## 7. References

All entries are in `RESEARCH_REGISTRY.md` (OB1-OB4 for this work). No reference on this page was added from memory.
