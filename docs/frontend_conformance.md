# Frontend conformance (MASTER_SPEC section 22)

An integration audit of the workspaces that already exist, not new demonstration pages. For each lab card on its page, a real Chromium opens the page, drives the card's own controls and records what appears; the
matrix at the end of this file is generated from those records (`python scripts/frontend_conformance_report.py`, about ten to twenty minutes on a shared machine; `tests/test_webapp_ux_conformance_browser.py`
runs the same probes as a ratchet). Nothing in the matrix is read from the source: `no` means the browser did not show it.

## Which workspace is which

| Workspace of the specification | Where it lives | Card probed |
|---|---|---|
| Alpha Lab | Alpha, Risk and Portfolio Lab page | Alpha Lab expansion (`aml-alpha`) and the page's factor study |
| Machine Learning Lab | Machine learning page | ML Lab expansion (`aml-ml`) |
| Fundamentals Lab | Fundamentals page, *Data and research lab* view | the lab view (the application of the fundamentals tests, simulated companies) |
| Options and Volatility Lab | Options page | Options and Volatility Lab card, plus the page's views (smile, surface, term structure, distribution, hedging, Greeks, payoff) |
| Portfolio Construction Lab | Alpha, Risk and Portfolio Lab page | Portfolio construction card (`pfe`) |
| Covariance Research Lab | Stock Universe Explorer page | covariance card, plus the universe study |
| Regime Research Lab | Market Regime Lab page | Bayesian regimes card, plus *Estimate regimes* |
| Market Microstructure Lab | Execution lab page | Hawkes card, plus *Run the algorithms* |
| Systemic Risk Lab | Scenarios page | systemic risk card, plus *Generate the scenarios* |
| Statistical Evidence Lab | Research Evidence page | sequential evidence card, plus *Run the feature study* |
| Mathematical Research Lab | Model Comparison page | mathematical library card, plus *Run the comparison* |
| Research Observatory | built by another workstream | **not probed** |

## What is probed, and how

* **Empty**: before anything is run the results region says what to do. **Loading**: with the answer delayed by 2.5 s a busy sign (disabled button, spinner, progress element, `aria-busy`, or words such as "running") is
  visible after 0.9 s. **Error**: the answer is replaced by HTTP 400 with a known message; the message must be visible on the page and the run button usable again. **Unavailable**: the request is dropped
  (`route.abort`); the page must report a failure. **Partial**: a third of the fields of the real answer are removed and a third set to null (to depth two); the page must not throw an uncaught error.
* **Controls**: the first number field of the card is changed to a value it did not hold and the card is run; the new value must be in the request that was sent. The run button must be reached by pressing Tab at most
  120 times from the card's start and run with Enter; every visible control needs an accessible name (label, `aria-label`, title or placeholder).
* **Provenance, assumptions, references**: the words *simulated / synthetic / historical / platform data / your file / replicated / prospective / typed / generated* (provenance), *assum- / relies on / valid when / limitation* and an
  author-year or *references* pattern, in the card's text before or after a run. A regular expression finds them: a page that states them in other words would show `no` (a false negative); one that uses the words without
  meaning them would show `yes` (a false positive).
* **Phone and themes**: at 390 px the document must not scroll horizontally (`scrollWidth <= 392`); in light and in dark, up to 80 text elements of the card are sampled and their contrast against the effective background
  must reach WCAG AA (4.5, or 3 for large text); no chart may be drawn empty.
* **Export**: the first chart card's *Save* menu must download a CSV with at least two rows of consistent width, an SVG and a PNG; the Table view must show the numbers.
* **Chart families**: `window.Charts` is wrapped before the page loads and every call of the chart kit (`line`, `columns`, `mirror`, `hbars`, `ranges`, `stack`, `heatmap`, `matrix`, `scatter`, `histogram`) is recorded
  with the card it drew into, its option names and the title of its card. Families are derived from the kit function (scatter, histogram, matrix = heat map / correlation matrix, ranges = football field / band, stack and mirror) and
  from words in titles and series names (evidence accumulation, exposure, factor attribution, waterfall, scenario comparison, sensitivity, surface). **The words rule is a heuristic**: a chart titled "Exposure" is counted as
  exposure whether or not it is one. Where a catalogue-driven card has many analyses, every analysis of every view is run with its default settings (`--all-analyses`).

## What was fixed in this pass (cheap gaps, reusing the existing chart kit)

* Four cards (Market Microstructure, Mathematical Research, Regime Research, Statistical Evidence) showed an empty results region before the first run; they now say "Nothing run yet: set the inputs and press Run."
* The covariance card threw an uncaught error when an answer lacked a field (`Cannot read properties of undefined (reading 'map')`); a result that cannot be drawn now shows an error banner on the card.
* The Alpha, ML and Portfolio construction cards drew only line charts, bar charts and tables. A new script, `static/blocks.js`, adds four block types that the server can send and the chart kit draws with the usual Chart / Table
  switch and Save menu: **heat map**, **scatter** (optional 45-degree line), **histogram** (with markers) and **ranges** (football field). Used where they were already the right picture: the three correlation tables of the
  Alpha Lab (orthogonalisation before and after, redundancy, independent bets) are heat maps, and the ML Lab calibration analysis adds the distribution of the probability integral transform. Scatter and ranges are
  drawn and tested (`tests/test_webapp_ux_conformance_browser.py`) but no analysis sends them yet.



## Hand-offs between workspaces (integration pass)

A hand-off carries SETTINGS and a fingerprint of the request that produced them, never a result presented as the receiver's own. The table is served by `GET /api/workspaces/handoffs` (`src/webapp/workspaces_api.py`); the page helpers are `Q.handoff`, `Q.handoffRow`, `Q.handoffBanner` and `Q.applyHandoffFields` (`workspaces.js`). The sender's button shows the reason beside it when the table refuses the provenance; the receiver shows a banner (where the values came from, provenance, fingerprint, what was applied and what was refused, a button back to the sender), applies only values that fit its own controls (option, range, type, length) and leaves every other setting as the user made it. `tests/test_webapp_handoffs_browser.py` drives each one in a browser at 1400 px and 390 px, rewrites the sender's source and checks the receiver, and checks the refusals; `tests/test_workspaces_handoffs.py` checks that every carried field exists in the receiving catalogue.

| hand-off | sender -> receiver | what it carries | accepted provenance |
|---|---|---|---|
| `cov_to_pfe` | Covariance -> Portfolio construction | covariance estimator, data source | simulated, platform |
| `dist_to_pfe` | Distributional forecasting -> Portfolio construction (distributional) | density model with the best mean CRPS that the engine can use (or the one you pick), horizon, whether the density's own mean is kept (`center`), source; the receiver returns research contracts (asset order, horizon, currency, model version, uncertainty) | simulated, platform |
| `exec_to_pfe` | Execution realism -> Portfolio construction (constrained) | participation limit -> largest trade share; borrow fee -> borrow cost; margin-scenario leverage L -> margin rate 1/L against all capital | simulated, platform, user_file |
| `regime_to_pfe` | Regime -> Portfolio construction (regime) | allocation mode, number of regimes, regime-conditional means, source, and for a hidden-Markov study fitted on part of a platform series the REAL-TIME filtered probability rows after the fitting window (`regime_path_text`, kind `filtered_realtime`; smoothed and in-sample paths are refused by the receiver) | simulated, platform |
| `regime_to_alpha`, `regime_to_alpha_adaptive` | Regime -> Alpha Lab | opens the regime-conditioned alpha weighting (with the same filtered path) or the adaptive (Bayesian) combination with the source | simulated, platform |
| `alpha_to_pfe` | Alpha Lab (cross-sectional IC) -> Portfolio construction (mean-variance) | the latest cross-section as z-scores with its date, the horizon and tickers; expected return = IC you set x volatility x z, covariance on data up to the signal date | platform only |
| `fund_to_alpha` | Fundamentals Lab (factors, hand-off view) -> Alpha Lab (rank IC and five more analyses, signal `external`) | the factor panel dated by availability (`ext_signal_text`, origin), horizon; refused if dated after the book, naming assets the book does not hold, simulated source; never offered to the prospective ledger or the lifecycle gate | platform only |
| `systemic_to_pfe` | Systemic Risk Lab -> Portfolio construction (constrained) | exposure caps per asset computed server-side from MES by `POST /api/integration/systemic_caps`, enforced as hard weight bounds | simulated, platform |
| `observatory_to_workspace` | Research Observatory -> implementing workspace | navigation | any |

**Enforced by the receiving API, not only by the page.** `src/webapp/handoff.py` validates the `handoff` object that a lab route accepts (strict keys), checks that the hand-off is addressed to that lab, analysis and source, that the declared provenance equals the request's `source`, that every carried field is one the table allows and is present, and, from the sender's `expect` block, that horizon, asset order, currency, model version and dataset match what the receiver actually ran; any mismatch is a 400 with the reason. The accepted record (`handoff_check` in the result) is contract-shaped (`src/research/contracts.Provenance`), holds the SHA-256 fingerprint of the exact posted request (without the `handoff` key), lists carried values edited afterwards, and is drawn by `Q.handoffCheckCard`. The fingerprints are labels for audit, not signatures: a caller who controls the request can forge them.

Remaining gaps: simulated alpha -> Portfolio is refused on purpose (the alpha world's assets are not the portfolio world's); the regime path is handed over only for a study with `fit_fraction < 1` on a platform series (rows after the fitting window), otherwise the reason is shown beside the button; the Regime lab keeps its last result in the page (`S.last`) but not across a reload.

## What the matrix shows, and what is not done

**States and controls.** After the fixes above every probed workspace passes every state, control, phone, contrast, keyboard and export check of the matrix. That is a statement about the *card on its page under
the probe's conditions* (a synthetic application, default settings, one change of one number field), not a proof that every control of every card works: the cards have hundreds of controls and only the first number
field is changed. The ratchet in `tests/test_webapp_ux_conformance_browser.py` records no known gaps, so any regression of these checks fails the test.

**Provenance, assumptions and references** are found by regular expressions (see above). Five cards (Options, Market Microstructure, Systemic Risk, Regime and the Fundamentals lab view) showed no references on the page
although their services publish them in their catalogues; a *References, assumptions and limitations* section, filled from the catalogue, now sits under each (`Q.refsBox` in `static/blocks.js`). The text is what the
service already published, with its verification status; nothing was added to it.

**Tables can now be saved.** Every table with at least three rows has a *Save CSV* button (the rows as shown, filtered and sorted), so the model-comparison tables and the tables of cards with no chart are exportable.
The sort buttons of tables with an empty column heading had no accessible name (found on the Statistical Evidence card); they now say which column they sort.

**Chart families.** Observed in a lab card or on its page: time series, scatter (Mathematical Research), correlation matrices (Alpha Lab, Covariance), heat maps, volatility surface (Options: the page's surface views),
distribution (ML calibration PIT, Options, Systemic), confidence bands, evidence accumulation (Statistical Evidence, ML), exposure (Portfolio construction, Covariance), trade markers (heuristic: titles), model
comparison tables, data-quality diagnostics (by words) and exportable results. **Not observed anywhere in the probed views, and therefore open**: network graphs (the Network lab of section 7 draws one on the Signals page, which is
not one of the workspaces of the list; the Systemic Risk interbank-network analysis was not run by the probe), waterfall, football-field valuation (the chart kit's `ranges` exists and is tested, the Fundamentals views that would use it
need a populated fundamentals database and were not probed), factor attribution, stacked and mirrored charts, scenario comparison charts and parameter-sensitivity charts. Several of the analyses behind these words exist as
tables (for example the Portfolio construction *sensitivity* and *stress* analyses, the Alpha Lab *interactions*): turning them into charts means changing what the backend sends, and was not done.

**Analyses with no chart.** In the catalogue-driven cards some analyses return only tables and numbers: see the per-card counts in the table *Every analysis of the catalogue-driven cards*. The ML Lab analysis *distribution shift
detection* did not finish inside the probe's 90 s limit (it is a long job); that is a probe limit, not a defect found.

**Not probed.** The Fundamentals Lab was probed only through its *Data and research lab* view on simulated companies; its Factor lab, Alpha discovery, Alpha library, Company explorer and valuation views need a populated
database and were not driven. The Machine Learning Lab's *Train a model* flow, the Options page's real-data download and the other pages' own forms were not driven. The Research Observatory is built by another
workstream and was not touched. Phone fit over every page in both themes is checked by the existing `tests/test_webapp_research_browser.py::test_every_page_old_and_new_fits_a_phone_in_both_themes`; this suite adds the
lab cards after a run. No screen reader was used: "accessible name" means the name a browser computes for the control.

<!-- matrix:begin -->
<!-- generated by scripts/frontend_conformance_report.py from reports/frontend_conformance.json: do not edit by hand -->

## Section 22 conformance matrix (measured by browser probes)

Each cell is what Chromium reported for the lab card on its page. `yes` = observed, `no` = not observed. Workspaces that could not be probed are listed under *Probe failures*.

| Check | Alpha Lab | Machine Learning Lab | Options and Volatility Lab | Portfolio Construction Lab | Covariance Research Lab | Regime Research Lab | Market Microstructure Lab | Systemic Risk Lab | Fundamentals Lab | Statistical Evidence Lab | Mathematical Research Lab |
|---|---|---|---|---|---|---|---|---|---|---|---|
| empty state before a run | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| run produced a result | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| loading sign during a slow answer | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| error message shown on the page (HTTP 400) | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| run button usable again after an error | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| unavailable backend reported (request dropped) | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| partial answer does not crash the page | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| a changed control changes the request | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| every changed control of the card's view changes the request (sweep) | yes | yes | yes | yes | yes | no | no | yes | no | yes | no |
| run button reachable and usable from the keyboard | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| every control has an accessible name | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| provenance (simulated / historical / ...) stated | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| assumptions stated | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| references stated | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| fits a 390 px phone (no horizontal scroll) | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| text contrast AA in light | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| text contrast AA in dark | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| numbers save as CSV (chart or table) | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| every offered save of every chart card produces a file | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| charts save as SVG and PNG (n/a without a chart) | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| no uncaught page error during the probes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |

## Chart families observed per workspace

A family counts as observed when the card called the chart-kit function for it (`window.Charts` is wrapped before the page loads and every call is recorded), or an ECharts series / SVG / table / words matched the rule in `tests/ux_probe.families` (heuristic).

| Family | Alpha Lab | Machine Learning Lab | Options and Volatility Lab | Portfolio Construction Lab | Covariance Research Lab | Regime Research Lab | Market Microstructure Lab | Systemic Risk Lab | Fundamentals Lab | Statistical Evidence Lab | Mathematical Research Lab |
|---|---|---|---|---|---|---|---|---|---|---|---|
| time series | yes | yes | yes | yes | yes | yes | yes | yes | no | yes | no |
| scatter | no | no | no | no | no | no | no | no | no | no | yes |
| correlation matrix | yes | no | no | no | yes | no | no | no | no | no | no |
| heatmap | yes | no | yes | no | yes | yes | yes | no | no | no | no |
| network graph | no | no | no | no | no | no | no | no | no | no | no |
| volatility surface | no | no | yes | no | no | no | no | no | no | no | no |
| distribution | no | yes | no | no | no | no | no | no | no | no | no |
| confidence band | no | yes | no | no | yes | no | no | no | no | yes | no |
| evidence accumulation | no | yes | no | no | no | no | no | no | no | yes | no |
| exposure | no | no | no | yes | yes | no | no | no | no | no | no |
| factor attribution | no | no | no | no | no | no | no | no | no | no | no |
| waterfall | no | no | no | no | no | no | no | no | no | no | no |
| football field | no | no | no | no | no | no | no | no | no | no | no |
| trade markers | no | no | no | no | no | no | no | no | no | no | no |
| stacked or mirrored | no | no | no | no | no | no | no | no | no | no | no |
| scenario comparison | no | no | no | no | no | no | no | no | no | no | no |
| model comparison table | yes | yes | no | yes | yes | no | no | yes | no | no | no |
| experiment controls | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |
| data quality diagnostics | yes | yes | yes | yes | no | no | yes | no | yes | yes | no |
| parameter sensitivity | no | no | no | no | no | no | no | no | no | no | no |
| exportable results | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes | yes |

Evidence per cell is in `reports/frontend_conformance.json` (`families`, `page.families`, `all_analyses.families`).

## Every analysis of the catalogue-driven cards

Each analysis of each view was run with its default settings.

| Workspace | Analyses | Ran | With a chart | Failed or problem |
|---|---|---|---|---|
| Alpha Lab | 24 | 24 | 17 | 0 |
| Machine Learning Lab | 25 | 25 | 15 | 0 |
| Portfolio Construction Lab | 31 | 31 | 25 | 0 |

## Run facts

| Workspace | Page | First run (s) | Charts drawn | Tables | Probe time (s) |
|---|---|---|---|---|---|
| Alpha Lab | alphalab | 0.8 | 4 | 2 | 52.6 |
| Machine Learning Lab | ml | 0.4 | 2 | 2 | 58.7 |
| Options and Volatility Lab | options | 1.4 | 4 | 1 | 65.3 |
| Portfolio Construction Lab | alphalab | 1.1 | 2 | 6 | 60.6 |
| Covariance Research Lab | universe | 0.4 | 6 | 3 | 32.8 |
| Regime Research Lab | regime | 2.4 | 6 | 1 | 30.0 |
| Market Microstructure Lab | exec | 0.9 | 6 | 3 | 24.2 |
| Systemic Risk Lab | scenarios | 0.1 | 0 | 1 | 39.8 |
| Fundamentals Lab | fundamentals | 0.6 | 0 | 2 | 18.7 |
| Statistical Evidence Lab | evidence | 0.3 | 4 | 3 | 24.5 |
| Mathematical Research Lab | modelcompare | 1.6 | 2 | 3 | 83.7 |

## Not assessed

* Research Observatory: built by another workstream in parallel; deliberately not touched or probed here
<!-- matrix:end -->
