# Fundamentals Lab expansion (MASTER_SPEC section 15): audit of what existed, and what was added

Made before any code: each of the 44 rows was mapped to the code that already served it (`src/fundamentals`, `src/alphalab`, `src/ml`, `src/webapp`), then only the gaps were built. Nothing below is claimed
*verified*: "exists" means a module with that purpose and tests was found, not that it was checked against this specification's acceptance criteria.

The one new abstraction is `src/fundamentals/lab/book.py::StatementBook`: a point-in-time view over the platform's own long table (`pitstore.frame`: value, vintage, `available_at`), also buildable from typed
records, the four real SEC files bundled for tests, or a seeded simulated world whose identities hold exactly. It adds no second store; the SQLite store, the importer and the PIT engine are unchanged.

| Row | Existing (unverified) | Gap found | Added or wired |
|---|---|---|---|
| S15.1.01 International filing ingestion | `filings/*` connectors (SEC, EDINET, OpenDART, CVM, ESEF, link-only), importer, `docs/fundamentals_audit.md` | no single statement of what a program may do per market | `lab/jurisdictions.py` reads the registry; API and UI |
| S15.1.02 Annual, quarterly, interim | `quarters.decumulate`, `providers/sec_quarters.py` (10-Q de-cumulation) | PIT availability of derived quarters, half-year reporters, closure check, TTM | `lab/fiscal.py` |
| S15.1.03 XBRL and iXBRL | `importer/xbrl.py`, tests `test_fund_import.py`, `test_fund_real_structures.py` | none found by inspection | reused; not re-verified |
| S15.1.04 PDF table extraction | `importer/pdf.py`, `layout/`, `ocr.py` | none found by inspection | reused; not re-verified (scanned PDFs refused, no OCR run) |
| S15.1.05 Manual filing ingestion | `manual.py`, Enter reports, Report import | typed point-in-time entry for the lab | `StatementBook.from_records` |
| S15.1.06 Historical restatements | `store.py` vintages, `pit.py` | as-of semantics tested by rewriting the future | `StatementBook.as_of`, tests |
| S15.1.07 Publication timestamps | `pit.availability`, `pit_quality` | look-ahead refusal on typed data | `StatementBook` refuses `available_at < period_end` |
| S15.1.08 Fiscal alignment | `importer/periods.py` (nominal month, fiscal year of an end date) | calendarisation of flows and stocks, PIT | `lab/fiscal.py` |
| S15.1.09 Accounting standards | `accounting_standard` column only | differences and comparability adjustments | `lab/standards.py` (difference table unverified) |
| S15.1.10 Currency conversion | `importer/currency.py` (import time), `fx_rates` table | conversion of a PIT book, identity preserved | `lab/fxconv.py` |
| S15.1.11 Segment reporting | none (an importer note only) | everything | `lab/segments.py` |
| S15.1.12 Corporate actions | `corporate_actions.py` (split detection, market cap) | per-share restatement as known on a date, share-count reconciliation | `lab/actions.py` |
| S15.1.13 Provenance | `observation_provenance`, `lineage.py` | a report of what is missing, provenance of derived figures | `lab/identities.py` |
| S15.1.14 Confidence scores | importer column confidence | one auditable score per value and its calibration | `lab/identities.py` (heuristic, uncalibrated) |
| S15.1.15 Identity validation | `quality.py`, `importer/reconcile.py`, `manual.check_entry` | explicit residuals on any PIT book | `lab/identities.py` |
| S15.1.16 US, SG, JP, KR, CN | US, JP, KR connectors; SG and CN link-only | matrix | `lab/jurisdictions.py` |
| S15.2.01-04 anomaly, manipulation, accruals, quality | factor family "earnings quality" in `factors.py` | Benford, robust anomalies, Beneish, modified Jones, Dechow-Dichev | `lab/earnings.py` |
| S15.2.05 Nowcasting | none | pseudo-real-time nowcast against own-history | `lab/surprise.py` |
| S15.2.06 Fundamental momentum | `factors.py` families | F-score and composite on a PIT book | `lab/surprise.py` |
| S15.2.07 Earnings revisions | none (no analyst data; `docs/fundamentals_audit.md` says so) | mechanism on user-typed vintages | `lab/surprise.py::revisions` (data Blocked) |
| S15.2.08-10 Surprises | none | model-based SUE; financing and its surprise | `lab/surprise.py` |
| S15.2.11-14 Factor families | `factors.py` (104 factors), `evaluate.py`, `discovery.py` | the same definitions on a typed or simulated book with Holm / BH over the family | `lab/factorlab.py` |
| S15.2.15-16 Economic profit, ROIC vs WACC | `valuation.py` yardsticks only | EP, ROIC, WACC | `lab/valuation.py` |
| S15.2.17-20 Peers, reverse DCF, SOTP, segment value | `valuation.py` scenarios | all four | `lab/valuation.py` |
| S15.2.21 Filing event studies | none | market-model event study, Patell, BMP | `lab/events.py` |
| S15.2.22-23 Text change, MD&A | `data/raw/text/fomc` is used by the macro code only | change measures, sections, MD&A tone and readability | `lab/textlab.py` |
| S15.2.24-25 Knowledge graph, suppliers and customers | S7 network (supply-chain row Blocked: no data) | point-in-time typed graph and customer momentum | `lab/graph.py` |
| S15.2.26 Orthogonalisation | `alphalab/orthogonal.py` | wiring to fundamental factors | `lab/factorlab.py` |
| S15.2.27 Decay and capacity | `alphalab/ic.py`, `economics.py` | event-time decay (a step panel's lagged IC is flat) | `lab/factorlab.py` |
| S15.2.28 Integration | `alphalab/registry.py`, `ml/pit.py`, `alphalab/calibrate.py`, `alphalab/lifecycle.py` | one hand-off from fundamentals | `lab/factorlab.py`; API dry run |

## Data actually present (checked)
`data/` holds ETF prices, Fama-French factors, macro and FOMC texts: no fundamentals. `tests/fixtures/sec` holds four real SEC company-facts files (Apple, Walmart, JPMorgan, SAP; annual, 2016 on; SAP is IFRS and
maps to no US-GAAP lines). There is no network access to SEC or any regulator from this environment, no analyst estimate, no supply-chain, intraday or filing-time price data.
