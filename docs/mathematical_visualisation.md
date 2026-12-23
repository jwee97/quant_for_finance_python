# Mathematical visualisation framework (Phase II, P31.1.01-P31.1.06)

Status: implemented, unverified (no independent verification has been run). The framework extends the existing chart kit (`window.Charts`, `Q.chartCard`, `src/webapp/static/blocks.js`); it is not a
separate demonstration platform. The first consumers are two existing workspaces: the Model Comparison page (below the Mathematical research library card) and the Research Evidence page (below the
Sequential evidence card).

## Parts

| Part | File |
|---|---|
| Typed specification, validation, canonical JSON, hash, export header | `src/webapp/viz/spec.py` |
| Builders (call the real library code) | `src/webapp/viz/builders.py` |
| Independent recomputation (layer 1 of the proof) | `src/webapp/viz/recompute.py`, `src/webapp/viz/proof.py` |
| Registry: parameter schemas, code identity, `render()` | `src/webapp/viz/registry.py` |
| Static lint (layer 3) | `src/webapp/viz/lint.py` |
| CSV / JSON exports | `src/webapp/viz/export.py` |
| Routes | `src/webapp/viz_api.py` (`/api/viz/catalog`, `render`, `export`, `validate`, `prove`; slot `viz`) |
| Client | `src/webapp/static/viz.js`; export hooks in `app.js` (`card._prov`, `card._caption`, `card._exports`); origin badges in `blocks.js` |

## The specification (P31.1.01)

A viz spec (`schema: "viz-spec/1"`, `kind: "line"`) holds: title, builder key, **origin** (`class`, `data_source`), **provenance** (request hash, code identity = builder, version and the sha256 of the
builder's source, seed, dataset id, method key, data-as-of date), axes (label, unit, linear or log scale), series (`id`, `name`, `role`, own origin class, `x`, `y`, optional `lo`/`hi` band; all series of a
figure share one x grid so that the Table view has one x column), **transforms** (what was aggregated or derived, one declaration for every aggregate, estimate or formula series), **uncertainty**
(`target`, type, level, method, note; a band without a declaration is refused), statistics (key, label, value, unit; a value may be null), annotations (horizontal or vertical reference lines),
assumptions (at least one) and caveats, and the echoed request parameters.

Validation is strict: unknown fields are refused at every level, numbers must be finite JSON numbers (no booleans, strings, NaN, infinity), lengths must agree, dates go through
`src.utils.timeparse.parse_time`. The canonical form is sorted-key compact ASCII JSON with shortest round-trip floats; `spec_hash` is its sha256 and is identical for identical requests.

## Origin classes and enforcement (P31.1.02)

| class | meaning | data source | needs |
|---|---|---|---|
| analytical | closed form at the request parameters | closed_form | no dataset id |
| numerical | deterministic numerical method | closed_form | no dataset id |
| synthetic_simulation | pseudo-random draws from a model with a known law | simulator | seed |
| simulation_recovery | a method run on simulated data to recover a known truth | simulator | seed |
| historical_descriptive | description of stored historical data | dataset | dataset id |
| retrospective_oos | retrospective out-of-sample result on stored history | dataset | dataset id |
| user_supplied | numbers the user supplied | user_input | |
| live | live observations | live_feed | dataset id |

The Phase II requirement text names three kinds (analytical, synthetic, empirical). This framework refines that into the eight classes of the owner directive; `empirical` corresponds to
historical_descriptive, retrospective_oos, user_supplied and live, and `synthetic` to synthetic_simulation and simulation_recovery. A class that contradicts its data source (a simulator labelled
`historical_descriptive`), a simulation without a seed, a dataset class without a dataset id, a figure that mixes two non-analytical classes, or a figure with no origin is refused by the server
(`VizError`, HTTP 400 on the routes) and by the browser (an error banner instead of a chart). An analytical or numerical curve may overlay a figure of any one other class. The badge (the exact class word)
is on the card, in the provenance line, in every export; `blocks.js` badges every heatmap, scatter, histogram and ranges block (legacy blocks that declare nothing are badged `unlabelled`, with a
tooltip, and a block that declares a contradictory origin is an error banner).

## The three-layer proof of genuine calculation (P31.1.03)

1. **Independent recomputation (server).** Every registered builder is paired with a function in `recompute.py` that recomputes the payload's numbers from the request parameters without calling the
   builder or the library it calls (a guard test parses its imports: only `math` and `numpy`). Formulas are written again in a different form (a Python recursion instead of a linear filter,
   `math.erf` instead of `scipy.stats.norm`, a scalar loop for the betting capital). `proof.compare` checks every series value, band edge, statistic, annotation and declared uncertainty level with
   relative tolerance 1e-9 (absolute 1e-12); a number the recomputation does not cover is a failure. The test runs each builder through the HTTP API, at default and extreme parameters.
   *Mutation controls:* perturbing one payload number by one part in a million, a statistic by 1e-7, adding an uncovered annotation, dropping or swapping a series, changing a declared level, scaling a
   series (ln instead of log10), changing sigma by 0.01% inside the builder, adding 1e-6 to the library's output, or perturbing the recomputation: each makes the proof fail.
2. **Browser versus payload.** Playwright reads (a) the Table view (every cell) and the statistics table, compared with the payload to the 8-significant-digit display rule; (b) the SVG geometry: the
   scale of each axis is **fitted from the drawn tick labels and their positions**, never taken from the framework, and the vertex of every series line and both edges of every band must equal the
   payload mapped through that scale within 0.05 px; (c) the page's figure is tied to the payload by `spec_hash`. *Mutation controls:* patched copies of `viz.js` served through a route (rounding the
   plotted series, rounding the aggregates, swapping two series, shifting one Table cell by 0.01%, scaling a statistic) and a patched `charts_ec.js` must each fail the same check; the unpatched script
   passes it. The proof found a real defect in the shared chart kit: an ECharts band whose lower edge is negative was drawn from 0 to `hi - lo` (stacking of positive values on a zero floor). Fixed with
   `stackStrategy: "all"` in `charts_ec.js`, with a regression test and a mutant that re-introduces it.
3. **Static fabricated-number lint** (`lint.py`). Flags, in every `src/webapp/static/*.js` and every server viz builder, hard-coded numeric data: an array of three or more numeric literals, a numeric
   array under a data-bearing key (`values`, `xs`, `counts`, `edges`, `points`, `lo`, `hi`, `series` ...), a numeric literal in a data position of a payload dict; and, in `viz.js`, any use of
   `Math.random/exp/log/sqrt/pow` or `**` (the framework formats and draws, it does not compute). Every legitimate hit (tick-step ladders, colour channels, request defaults, ...) is in an explicit
   allowlist **with a reason**; an allowlist entry that no longer matches anything fails the test (so the list cannot rot). Positive controls plant a hard-coded series in JavaScript and in a Python builder
   and require a flag. One pre-existing hit is recorded honestly: `fundamentals_expansion.js` builds typed demonstration rows from a seeded LCG on a user click (flagged for the verifier).

**What the proof does and does not show.** It detects fabricated numbers, transformation errors, rounding, swapped series and drawing errors. It does not show that the model is a good description of
any market, that an analytical result is appropriate, or that the independent recomputation is itself bug-free (it is checked against theory in `test_the_known_answer_...`). The lint cannot see a
number fabricated by a computation (layers 1 and 2 do). A synthetic figure is evidence about the mathematics, never about a market.

## Exports (P31.1.04)

`card._prov` (the server's `export_header`: title, origin, data source, builder, method key, request hash, code identity, seed, dataset id, data-as-of, spec hash, parameters, and one line per
uncertainty declaration) is written into: CSV leading `# key: value` comment lines (the table below parses as plain CSV; its numbers are the Table view's); SVG `<title>`, `<desc>` and `<metadata>`
(JSON); PNG a caption strip under the picture **and** one `tEXt` chunk per pair (`viz-origin`, `viz-request_hash`, ...); JSON the whole specification with its hash. The server's
`POST /api/viz/export` returns CSV (full-precision numbers) and JSON with the same header. The browser test downloads all four, parses them and compares with the Table view and the server export.

## Chart / table parity and accessibility (P31.1.05)

Every viz figure uses `Q.chartCard`: a Chart / Table switch (buttons with `aria-pressed`, keyboard operable), the same numbers in both (tested cell by cell), an SVG with `role="img"` and an
`aria-label`, a text alternative line (`viz-alt`), a log-scale option offered only when the plotted quantity is positive and spans two or more decades, and the platform theme tokens
(`--s1`..`--s3`, `--muted`, `--crit`) in both themes. The categorical hues used (the platform's first three slots) are listed in the report of the task that added this framework with the
validator's output.

## Parameter controls (P31.1.06)

`GET /api/viz/catalog` publishes, for every builder, each parameter's type, range, default and step. The browser builds a number box and a slider for each from that schema and sends nothing else. A
change is debounced (300 ms) and becomes one `POST /api/viz/render`; the previous request is aborted, and a late answer is still dropped by a sequence number (tested with the abort patched out). The
server refuses unknown keys, booleans, strings, NaN and out-of-range numbers (HTTP 400). States: loading (`aria-busy`, "Computing on the server"), empty (catalogue not yet loaded), error (banner, no stale
chart), partial (a banner when only some of the simulated paths are drawn; every statistic uses all of them). Seeds are explicit; "Next seed" adds one; the same seed gives the identical figure hash for hash.

## Registered builders

| key | consumer | real calculation | independent recomputation | origin |
|---|---|---|---|---|
| `ou_paths` | Model Comparison | `src.probability.ou.simulate_ou`; analytical mean and sd from the exact transition law | Python recursion on the same seeded normals, closed forms | synthetic_simulation (analytical overlay) |
| `normal_density` | Model Comparison | `numpy.histogram`, `scipy.stats.norm.cdf` bin probabilities | counting loop, `math.erf` | synthetic_simulation |
| `normal_cdf` | Model Comparison | empirical CDF, DKW band, exact KS distance, `scipy.stats.norm.cdf` | two-pointer merge, `math.erf` | synthetic_simulation |
| `sequential_eprocess` | Research Evidence | `src.validation.sequential.betting_e_process` (aGRAPA) | scalar-loop capital with running plug-in moments | synthetic_simulation |

## How to add a viz

1. Write the builder in `builders.py`: validated keyword arguments, the real library call, a body dict (title, axes with units, series with roles and origins, transforms, uncertainty, statistics,
   annotations, assumptions, caveats, parameters). Put no number in a data position that is not computed.
2. Write its independent recomputation in `recompute.py` (math + numpy only) returning series, statistics, annotations and declared levels.
3. Register it in `registry.py` with its parameter schema (ranges are the server's contract), add it to `RECOMPUTE` and to a `Q.vizCard(root, { builders: [...] })` mount in an existing page script.
4. The parametrised tests pick it up (layer 1 and the mutation controls); add it to `PAGES` in `tests/test_viz_browser.py` for layer 2.

## Limitations

* One figure kind (`line`: all series on one x grid). Heat maps, histograms with bars and 3-D views remain `blocks.js` blocks, which gain badges but not yet the full spec.
* Only synthetic and analytical origins exist today: no historical, live or user-supplied viz has been built, so the empirical classes are enforced by the validator and tested on constructed specs only.
* The geometry check reads series lines and band edges, not marker shapes, legends, tooltips or the band fill; the fill is checked only through its edges. Tick labels are used to fit the scale (the
  chart kit's own padding rules are not re-derived).
* The three-class wording of P31.1.01 (analytical / synthetic / empirical) is refined to eight classes; the badge text is the class word.
* The client re-implements the origin consistency rules in a short function (so that a bad payload is a banner); the server is the authority and the browser test covers both.
* No independent verification has been done; every row stays at most `Implemented - unverified`.
