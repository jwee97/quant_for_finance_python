# Phase II audit, Section 31: Mathematical Visualisation (part C)

Scope: `src/webapp/static` (about 70 JS files, 21.5k lines), the chart kit (`charts.js` SVG kit, `charts_ec.js` ECharts adapter, `blocks.js` result blocks, `surface3d.js`), the export path in `app.js`, the Mathematical Research Lab
(`mathlib.js` + `src/mathlib/registry.py` + `src/webapp/mathlib_api.py`), `docs/charts.md`, and the tests that touch them. Requirements are `P31.<sub>.<nn>` in `requirements_c.csv`. Nothing was built.

## 1. What exists (verified by reading code)

| Piece | Evidence | Notes |
|---|---|---|
| Shared chart kit `window.Charts` | `charts.js` exports `line, columns, mirror, hbars, ranges, stack, heatmap, matrix, scatter, histogram`; `charts_ec.js` renders the same options on ECharts (SVG renderer), falling back to the SVG kit | log axis, bands, markers, tooltips, zoom strip exist |
| Chart card | `app.js` `chartCard(parent, title, note, opts)` (exposed as `Q.chartCard`): Chart/Table switch, expand, Save menu | the "chart cards": `app.js` alone has 32 `chartCard(` call sites and `chartCard(` occurs 341 times in 40 files (grep count, includes definitions and `Q.chartCard`). The brief's "19 chart cards" was not reproduced as a single figure; the backtest result page in `app.js` (lines about 843-965) holds the largest single group, but I did not count it as 19 |
| Export | `app.js` `exportChart`: SVG (clone with computed styles; canvas charts wrapped as an image), PNG (2x raster), CSV (from the Table view) | no provenance, origin or parameters in any exported file |
| Result blocks | `blocks.js` `Q.drawBlock` registry DRAW: heatmap, scatter (45-degree line), histogram (markers), ranges; unknown types return false; errors become a banner | used by `alpha_ml.js`, `portfolio_engine.js`; no `origin` field in any block |
| Mathematical Research Lab | `mathlib.js`: form generated from `/api/mathlib/catalog` (`registry.py`: 10 areas, 51 methods); charts are `line`/`scatter` dicts built in `src/mathlib/demo_*.py`; banner "Synthetic data" / "Your data" from `result.source` | the only existing origin label: binary (simulated vs user file); no analytical vs synthetic vs empirical distinction |
| 3-D surface | `surface3d.js` (canvas, rotate/zoom/keyboard, table view, missing cells open) used by `vol_surface.js` and options pages | no arbitrage-violation overlay |
| Domain charts | covariance eigenvalue spectrum before/after (`covariance_lab.js` ~152, no Marchenko-Pastur overlay); Q-Q plots re-implemented in `microstructure.js`, `ml.js`, `signals.js`; persistence-diagram scatter built in `mathlib/demo_dynamics.py` (~230); e-process charts in `evidence_sequential.js`; fan charts in `forecast.js`; cost-risk frontier in `app.js` (execution) | each page owns its own drawing code |
| Tests | `tests/test_blocks.py`, `tests/chart_helpers.py`, `tests/test_webapp_interactive_charts_browser.py`, `tests/test_webapp_charts_touch_browser.py`, `tests/test_webapp_mathlib_browser.py`, `tests/test_verify_mathlib_browser.py`, `tests/test_vol_surface.py` | none checks that a plotted number equals a payload number recomputed independently |

## 2. Gaps against the Phase II requirement

1. **Origin is not a first-class, three-way, machine-checked property.** Only the Mathematical Lab labels data, binary. `S22.0.14` (In progress) states the rule in prose. P31.1.01 and P31.1.02 add the schema and the fail-closed badge
   (counted with a recorded `new_scope_over_original`).
2. **No proof that displayed numbers are genuine calculations.** P31.1.03 designs the proof (section 3).
3. **Duplicated drawing code** (three Q-Q implementations, per-page frontier and spectrum code). P31.4.01 and P31.1.07 consolidate.
4. **No provenance in exports.** P31.1.04.
5. **Missing visual kinds**: parameter sweeps/tornado (P31.2.01), stochastic-path fans with analytical quantile overlay (P31.3.01 PARTIAL), convergence-order plots with fitted slope (P31.5.01), sampler diagnostics R-hat/ESS/rank plots (P31.5.02), typed uncertainty bands with
   coverage plots (P31.6.01), geometry views (P31.7.01), Marchenko-Pastur overlay (P31.8.01), order-book depth/heat map (P31.9.01), arbitrage overlay on surfaces (P31.10.01), frontier with active constraints (P31.11.01),
   evidence displays with explicit guarantee wording (P31.12.01).
6. **No live parameter controls**: the lab form needs a Run click; P31.1.06 adds server-driven sliders with race protection.

Overlap with the original denominator: `S22.0.11` (Mathematical Research Lab, Verified), `S22.0.13` (interactive charts, In progress), `S22.0.14` (real calculations or labelled synthetic, In progress), `S18.0.27` (portfolio sensitivity, Verified),
`S18.0.29` (solver validation, Verified), `S11.0.26` (event-level data, Blocked), `S10/S06` evidence rows. Rows that touch them are counted only where they add a stated new scope (marker `new_scope_over_original` in the row text);
no pointer rows were needed in S31. Candidate for consolidation: if the owner prefers zero overlap, P31.1.01/.03/.07 and P31.13.01 can be folded into S22.0.13/14 as acceptance criteria and removed from the denominator (decision D6).

## 3. Design of the "genuine calculation" proof (P31.1.03)

Three independent layers, each automated:

1. **Server payload recomputation.** Every viz block carries `calc = {fn: "<registry key>", params: {...}, seed}`. A parametrised test iterates the registry (and every block builder), calls the public API route, recomputes the
   plotted series by invoking the library function directly (or an independent reference implementation in the test) and asserts `max |displayed - recomputed| / scale < 1e-9`, or exact equality for seeded Monte Carlo.
   A paired mutation control: the test monkeypatches one library function to add a constant and requires the comparison to FAIL (so the test cannot pass vacuously).
2. **Browser-vs-payload equality.** A Playwright test (pattern of `tests/test_webapp_interactive_charts_browser.py`) loads the page, reads the numeric values from the SVG elements/ECharts option and from the Table view, and requires equality with
   the API payload up to display precision. A tampered payload served by a test route must be shown with its tampered values (the page only displays; the test then shows the mismatch is detected by layer 1).
3. **Static lint.** A test scans `src/webapp/static/*.js` for numeric array literals or numeric constants feeding `Charts.*` / `Q.chartCard` options, with an allow-list of axis defaults, and includes a seeded positive control
   (a fixture file containing a hard-coded series must be flagged).

Analytical overlays are computed server-side by the closed form and labelled `analytical`; the sampled series is `synthetic`; user or stored data are `empirical`. A block may combine kinds (e.g. synthetic paths with an analytical
mean) but each series carries its own origin, and the card badge lists all kinds present.

## 4. Counts (Section 31)

Counted rows 20: PARTIAL 17, MISSING 3 (P31.1.03, P31.2.01, P31.5.02); no pointer rows. Priorities: P0 3, P1 10, P2 7. See `requirements_c.csv`.

## 5. Risks and limitations

* The dataviz skill guidance was not consulted in this planning pass and no UI was built; it should be read before the first implementation task. Any new chart must keep the Chart/Table parity and the colour tokens already in the theme.
* ECharts canvas/SVG differences: the SVG exporter in `app.js` handles `svg.chart` only; canvas charts are wrapped as images (documented). Provenance embedding (P31.1.04) needs a different path for canvas charts.
* Mathlib registry methods (51) mostly return `line`/`scatter` dicts without origin: the migration (P31.13.01) needs a tracked exception list; the registry staleness guards must be re-baselined after changes.
* "Interactive" must not mean "client-side computing": controls re-run server calculations; latency and cancellation (race tests) are part of the acceptance criteria.
* A visualisation of simulated paths is not empirical evidence; the badge wording and docs must say so, consistent with the owner's rule that simulation recovery is not market validation.
