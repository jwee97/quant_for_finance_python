# Mathematical visualisation framework (Phase II, P31.1.01-P31.1.06)

Status: independent verification has run four times (this text is the round-4 fix revision; it marks nothing verified). After round 2 P31.1.01, .03, .04, .05 and .06 are verified; P31.1.02 (origin badge on every chart card) stays `In progress`: this revision is the round-2 fix round and it does not claim it. Nothing here marks a row verified. The framework extends the existing chart kit (`window.Charts`, `Q.chartCard`, `src/webapp/static/blocks.js`); it is not a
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
| Routes | `src/webapp/viz_api.py` (`/api/viz/catalog`, `render`, `export`, `validate`, `prove`, `reproduce`; slot `viz`) |
| Client | `src/webapp/static/viz.js`; export hooks in `app.js` (`card._prov`, `card._caption`, `card._exports`); origin badges in `blocks.js` |

## The specification (P31.1.01)

A viz spec (`schema: "viz-spec/1"`, `kind: "line"`) holds: title, builder key, **origin** (`class`, `data_source`), **provenance** (request hash, code identity = builder, version, the sha256 of the
builder's source **and the sha256 of its call closure** (every library function the builder can call, found by name, plus the numpy and scipy versions: changing `simulate_ou` changes it), seed, dataset id, method key, data-as-of date), axes (label, unit, linear or log scale), series (`id`, `name`, `role`, own origin class, `x`, `y`, optional `lo`/`hi` band; all series of a
figure share one x grid so that the Table view has one x column), **transforms** (what was aggregated or derived, one declaration for every aggregate, estimate or formula series), **uncertainty**
(`target`, type, level, method, note; a band without a declaration is refused), statistics (key, label, value, unit; a value may be null), annotations (horizontal or vertical reference lines),
assumptions (at least one) and caveats, and the echoed request parameters.

**Request normalisation.** `registry.normalise` is the one place parameters are made canonical: every key present, typed, inside its range; booleans, strings, NaN and unknown keys refused; a number too large for a
float is a clean refusal (HTTP 400), not an exception; `-0.0` becomes `0.0`; and `n_display` is reduced to `n_paths` when larger (a documented rule), so the request hash is the sha256 of `{builder, parameters}`
where `parameters` is exactly what the spec echoes.

**Canonical float JSON (one rule, both sides).** The canonical text is Python's `json.dumps(sort_keys, compact separators, ensure_ascii, allow_nan=False)`: floats are written with the shortest round-trip `repr`
and keep their `.0` (`2.0` stays `2.0`), integers stay integers. The page never re-serialises a number (JavaScript's `JSON.stringify` writes `2.0` as `2`): `POST /api/viz/render` returns the server's
canonical text as `spec_canonical`, and `Save specification (JSON)` embeds that text verbatim, so the file re-hashes to its own `spec_hash` with the platform's rule.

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

The Phase II requirement text names three kinds (analytical, synthetic, empirical). The owner directive has eight classes. **The badge shows exactly one of the three words of the requirement; the technical class
(one of the eight) is the tooltip and the `data-origin` attribute, so no class is hidden or merged in the data:**

| class (tooltip, `data-origin`) | badge word | why that word |
|---|---|---|
| analytical | analytical | a closed-form formula at the request parameters |
| numerical | analytical | a deterministic numerical method: no random draws and no stored data |
| synthetic_simulation, simulation_recovery | synthetic | pseudo-random draws from a model with a known law (a method run on simulated data to recover a known truth is still simulated) |
| historical_descriptive, retrospective_oos, live | empirical | numbers that describe stored, out-of-sample or live observations |
| user_supplied | empirical | numbers the user typed or pasted: not generated here. The tooltip says the platform cannot check whether they are observed or invented |
| (nothing declared) | unlabelled (tooltip: "Origin not declared") | not a class: the visible flag of a card whose call site never declared an origin |

The word is a coarse reading; the class is the precise claim. Round 3 made it visible and accessible without adding a fourth word: the badge itself stays one of the three words and has an `aria-label` (`empirical: user supplied, numbers you supplied ...`, so the text is not hover-only), and for the five classes whose word hides a distinction a reader needs (`numerical`, `simulation_recovery`, `retrospective_oos`, `user_supplied`, `live`) a small visible chip (`[data-role=origin-qualifier]`: `numerical`, `recovery`, `retrospective`, `user-supplied`, `live`) is drawn next to the badge. The chip is not a badge: a card still has exactly one `[data-role=origin-badge]`, and the chip appears in a saved picture only through the class named in the caption. `user_supplied` is the least comfortable assignment (a typed series can be invented): it is shown as `empirical` only because the
three words leave no other honest choice, and its tooltip carries the caveat. Where a page offers a made-up example that the user can edit (the Wave 3 "Load a synthetic example"), the page labels the result
`Synthetic example (unedited)` while the form is exactly as the button left it and `Your numbers` after any change; the server cannot know how the posted rows were made and still reports `user_provided`.

A class that contradicts its data source (a simulator labelled `historical_descriptive`), a simulation without a seed, a dataset class without a dataset id, a figure that mixes two non-analytical classes,
or a figure with no origin is refused by the server (`VizError`, HTTP 400 on the routes) and by the browser, which applies the same rules, including series origin against figure class (an error banner
instead of a chart). `Q.chartCard` also fails closed: an `opts.origin` that is not one of the eight classes, is malformed, or belongs to another data source than the origin the page's own payload declares
(`data-origin-class` on an ancestor) is an error banner in place of the chart (`[data-role=origin-error]`), as is a block drawn by `drawBlock` inside a payload of another origin. An analytical or numerical curve may overlay a figure of any one other class.

**Every chart card shows an origin or the visible `unlabelled` badge.** `Q.chartCard` takes `opts.origin` (a class word or an origin object). Without it the card inherits the origin of the nearest ancestor
that carries `data-origin-class`, which `WS.provenance(root, payload)` sets from the SAME provenance the page already prints for that payload (kind `historical_observed` or `observed_delayed` or source
`platform` / `downloaded` -> historical_descriptive; `synthetic` or source `simulated` -> synthetic_simulation; source `user_file` -> user_supplied; `observed_live` -> live). A payload that mixes sources, a
calibrated model, or an unknown source declares nothing, so its cards show `unlabelled`: a figure carries one class and nothing is guessed. **Mixtures (round 4):** a payload whose known parts are of different classes (platform and simulated, generated and downloaded tickers, a user's file next to stored history) is shown with ONE badge word, the word of the WEAKEST class present (evidence order: synthetic_simulation, user_supplied, historical_descriptive, live), and a visible `mixed` chip beside it (`[data-role=origin-qualifier]`, `data-origin` = the class shown; the card's saved SVG, PNG and CSV carry `origin_mixed`). This is a stated rule of the platform, not a claim that every number is of that class. A payload with a part of UNKNOWN origin (a source that is null, empty or not one the platform knows) is not a mixture of known parts: it stays `unlabelled`. Only the word `unavailable` means a part is absent. `declareOrigin` always starts clean: a payload that is not an object, or declares nothing, removes the class and the mixed marker left by the previous payload. The Compare page keeps its own rule (one class only when every run says the same; runs that differ stay `unlabelled`), and the empty Compare page (no run) claims no class and shows `unlabelled`. The Alpha Lab and ML Lab heatmap, scatter, histogram and ranges blocks
are stamped server-side from `Result.source` (simulated -> synthetic_simulation with the request's integer seed; platform -> historical_descriptive naming the bundled dataset; typed numbers -> user_supplied;
a simulation without a seed in the request stays unlabelled). Cards whose origin is still undeclared are counted in `reports/viz/origin_census.json` (cards drawn at rest) and, by call site, in the status
section below. `unlabelled` is a flag, not a verdict: it means this card has not been classified.

## The three-layer proof of genuine calculation (P31.1.03)

1. **Independent recomputation (server).** Every registered builder is paired with a function in `recompute.py` that recomputes the payload's numbers from the request parameters without calling the
   builder or the library it calls (a guard test parses its imports: only `math` and `numpy`). Formulas are written again in a different form (a Python recursion instead of a linear filter,
   `math.erf` instead of `scipy.stats.norm`, a scalar loop for the betting capital). `proof.compare` checks every series value, band edge, statistic, annotation and declared uncertainty level with
   relative tolerance 1e-9 (absolute 1e-12); a number the recomputation does not cover is a failure. **Layer 1b** also checks the labels that say what the numbers mean: axis label, unit and scale,
   each series' origin and role, the kind of each band, annotation labels, statistic units, the echoed seed and the echoed parameters, and the free text that names them (title, subtitle, method key, legend names, statistic labels, annotation kinds, the uncertainty method and note, the transform details, the assumptions and the caveats), each against a separately written expectation in `recompute.py`. The **order** of the series (legend order, colour by position) and of the statistics (table row order) is proven too: the same numbers in another order fail. A figure titled "S&P 500 returns", or a caveat that calls a simulation market evidence, fails the proof. The test runs each builder through the HTTP API, at default and extreme parameters.
   *Mutation controls:* perturbing one payload number by one part in a million, a statistic by 1e-7, adding an uncovered annotation, dropping or swapping a series, changing a declared level, scaling a
   series (ln instead of log10), changing sigma by 0.01% inside the builder, adding 1e-6 to the library's output, or perturbing the recomputation: each makes the proof fail.
2. **Browser versus payload.** Playwright reads (a) the Table view (every cell) and the statistics table, compared with the payload to the 8-significant-digit display rule; (b) the SVG geometry: the
   scale of each axis is **fitted from the drawn tick labels and their positions**, never taken from the framework, and the vertex of every series line and both edges of every band must equal the
   payload mapped through that scale within 0.05 px; (c) the page's figure is tied to the payload by `spec_hash`. *Mutation controls:* patched copies of `viz.js` served through a route (rounding the
   plotted series, rounding the aggregates, swapping two series, shifting one Table cell by 0.01%, scaling a statistic) and a patched `charts_ec.js` must each fail the same check; the unpatched script
   passes it. The proof found a real defect in the shared chart kit: an ECharts band whose lower edge is negative was drawn from 0 to `hi - lo` (stacking of positive values on a zero floor). Fixed with
   `stackStrategy: "all"` in `charts_ec.js`, with a regression test and a mutant that re-introduces it.
3. **Static fabricated-number lint** (`lint.py`): a **tripwire, not a proof**. It is token-level for JavaScript (comments, strings, template literals and regular-expression literals are tokenised; a `/` that cannot be a division opens
   a regex literal that is ONE token: after an operator, a keyword, the start of the text, the `)` that closes an `if` / `while` / `for` / `with` header, or a `}` followed by a new line. A regex ending in `//` therefore no longer hides the rest of its line. After any other `)` or `}` a `/` is read as division, which is the one place where the tokenizer is still a heuristic). Flags, in every `src/webapp/static/*.js` and every server viz builder: an array (any number of lines) with three or more numeric
   elements (hex, `Number('0.1')` and `parseFloat('..')` count), three or more tuples of numbers (`[[x, y], [x, y], [x, y]]`), a numeric array under a data-bearing key (`values`, `xs`, `counts`, `edges`, `points`, `lo`,
   `hi`, `series` ...), a string or template that holds a JSON array of numbers or a number list that is `.split(...)` into values, three or more numbers hidden in a `+` chain of strings, a series generated by a
   formula of numeric literals over an index range (`Array.from({length}, (_, i) => ...)`, `Array(n).fill(0).map(...)`, `[...Array(n).keys()].map(...)`), and, in Python, a list of numeric literals anywhere (also wrapped in
   `np.array(...)`), tuples of numbers, a comprehension (list, set, dict) or arithmetic over a literal `arange`/`linspace`/`range`, a string constant that holds a list of numbers, and a numeric literal in a data position.
   In `viz.js` it also bans every `Math` member except the layout set `min, max, abs, floor, ceil, round` (so `Math.expm1`, `Math['exp']`, `const { exp } = Math` and `**` are flagged). Every legitimate hit
   (tick-step ladders, colour channels, request defaults, ...) is in an explicit allowlist **with a reason**. An allowlist entry is **role-bound**: its text is the whole enclosing construct (the loop header, the call or the option object that gives the numbers their meaning, for example `for (const t of [0, 0.5, 1]) el("stop", {` for gradient offsets or `encode: { x: [1, 2], y: 0 }` for ECharts column indexes); it must occur in the flagged lines and cover the exact extent of the flagged construct. The same three numbers written as `const ys = [0, 0.5, 1];` have another role, are not covered and are reported; so is a fabricated array placed on the same line as an allowlisted tick ladder. An entry that no longer matches anything fails the test (so the
   list cannot rot). Positive controls plant a hard-coded series in JavaScript and Python and require a flag. **True counts at this commit: 48 hits over `src/webapp/static/*.js`, matched by 39 allowlist entries (some entries
   cover several hits); no allowlist entry is a bare list of numbers (round 4: every entry carries the statement, loop header, call or option that gives its numbers their role, and is checked to occur in its file); no unallowlisted hit and no stale entry.** Two entries are client-side generators of demonstration INPUT, not research output: `fundamentals_expansion.js` (typed rows from a seeded LCG on a
   user click, pre-existing) and `inference_foundations.js` (Wave 3: the "Load a synthetic example" button fills the form with 200 x 4 loss rows from a seeded generator; the rows are posted as the user's input and
   the page labels the result `Synthetic example (unedited)` until the form is changed). `datacontracts.js` holds both quantile levels and invented example values in one typed contract record (one entry says so).
   Round 4 closed these blind spots: a `/` after the `)` of a `for await` header or after the `}` of a block on the same line (a block is told from an object literal by what precedes `{`), a method NAMED `with`, `if`, `for` or `while` (its `)` ends a call, so `a.with(0, 1) / 2` divides), BigInt literals (`1n`), an array of three numeric strings that is mapped (`['0.1','0.2','0.3'].map(Number)`), `\uXXXX` and `\xXX` escapes inside strings of numbers, and `Array.from({length}, () => 0.37)`; in Python `list(range(a, b))`, literal bytes, `np.frombuffer` and `map(lambda, range(n))` in a payload. Round 3 widened the rules to: `new Array(n).fill(x)` with a non-integer x; `Array.of` and typed-array calls with three numbers; numeric separators (`1_000`) and `Math.PI`-style constants inside an array; `[...'123']`; a template with three numeric placeholders; `atob('...')` text; a backslash escape outside a string (an escaped number); an object literal of numbers handed to `Object.values` or `entries`; a list of label-and-number tuples handed to `Object.fromEntries` or `new Map`; an array under a data-bearing key with two numeric items (spreads and `.concat` parts count); a one-float-literal index formula (`k * k * 0.5`); and in `viz.js` the string key `'Math'`. In Python: a payload value that reads no variable at all and is a sequence, a dict of three numbers, a comprehension over a literal range wrapped in `float()`, short lists added or repeated into a series, `np.full` of literals, `sin` / `cumsum` of a literal grid, and a numeric string that is split. A numeric docstring is no longer a false positive.
   **What the tripwire does not see** (kept as documented gaps): an object literal of named numbers (`{a: 0.12, b: 0.34, c: 0.56}`, indistinguishable from the many configuration maps), a single scalar result (`{value: 0.8734}`), a number built across several statements or in another function, a `/` after a `)` or `}` that the tokenizer reads as division when it is a regex, `Math.exp` outside `viz.js`, and a series assembled from names whose literal values are defined elsewhere. A three-element array of axis levels (`[0, 0.5, 1]`) is flagged and allowlisted by role on purpose: it cannot be told from a three-point series. A number built by a computation is caught by layers 1 and 2, not by the lint.

**What the proof does and does not show.** It detects fabricated numbers, transformation errors, rounding, swapped series and drawing errors. It does not show that the model is a good description of
any market, that an analytical result is appropriate, or that the independent recomputation is itself bug-free (it is checked against theory in `test_the_known_answer_...`). The lint cannot see a
number fabricated by a computation (layers 1 and 2 do). A synthetic figure is evidence about the mathematics, never about a market.

## Exports (P31.1.04)

`card._prov` (the server's `export_header`: title, origin, data source, builder, method key, request hash, code identity, code closure, seed, dataset id, data-as-of, spec hash, parameters, the x and y axis
(label, unit, scale), one `series` line per series (id, name, role, origin, band), and one line per uncertainty declaration) is written into: CSV leading `# key: value` comment lines (the table below parses as plain CSV; its numbers are the Table view's); SVG `<title>`, `<desc>` and `<metadata>`
(JSON); PNG a caption strip under the picture **and** one `tEXt` chunk per pair (`viz-origin`, `viz-request_hash`, ...); JSON the whole specification as the server's canonical text with its hash. The server's
`POST /api/viz/export` returns CSV (full-precision numbers) and JSON with the same header. The browser test downloads all four, parses them and compares with the Table view and the server export.

**Reproduce (genuineness of a file or posted spec).** `POST /api/viz/validate` only checks labelling and shape; a spec with an edited number and a consistent label is valid there, by design. `POST /api/viz/reproduce`
`{spec}` re-makes the figure from the spec's own declared builder and parameters and compares: an edited number, a made-up request hash, a changed parameter echo or unit is `reproduced: false` with the parts that
differ; a different code identity (the platform now runs other code) is reported separately from edited numbers. The reasons name what differs: edited numbers (`numbers differ in series: ...`), edited names or labels around unchanged numbers (`the labels, names or structure of series differ ...; the numbers in series are unchanged`), and other text (`text or structure differs ...: title`).

**Any chart card, not only a viz figure, carries its origin into a saved file.** A card whose badge is set (`Q.originBadge`) writes `origin_class`, `origin_badge` (the word shown) and `origin_declared` into the saved SVG (`<title>`, `<desc>`, `<metadata>`), a PNG text chunk and a caption line, and the CSV header; a card with no declared origin says `unlabelled` and `origin_declared: false`.

## Chart / table parity and accessibility (P31.1.05)

Every viz figure uses `Q.chartCard`: a Chart / Table switch (buttons with `aria-pressed`, keyboard operable), the same numbers in both (tested cell by cell), an SVG with `role="img"` and an
`aria-label`, a text alternative line (`viz-alt`), a log-scale option offered only when the plotted quantity is positive and spans two or more decades, and the platform theme tokens
(`--s1`..`--s3`, `--muted`, `--ink-2` for a decision threshold: a threshold is not a status) in both themes. The y axis is titled `<label> (<unit>)` from the spec and the x axis likewise; only the axis' own round
ticks are labelled (the raw data extremes are not), so no tick label runs past the chart box at 1400 or 390 px. The OU figure's simulated paths are one legend entry ("simulated paths (k drawn)"); the legend has at
most four entries (empirical mean, analytical mean, the band, the paths); direct end-of-line labels were not used because the two means coincide at the horizon and would collide. The categorical hues used (the platform's first three slots) are listed in the report of the task that added this framework with the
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

## Status of origin declaration on existing chart cards

**The class follows the data, not the page.** A result page no longer assumes it holds stored history. The universe builder states what it holds (`data_provenance.kind` on the universe record of every backtest, forecast, tuning, lab and signal payload: `synthetic` when the platform default bundle was RECORDED by its creator as generated (`MarketBundle.data_origin == "generated"`; the name of a bundle is never read), `historical_observed` when it was recorded as stored history (the platform loader) and for downloaded tickers, `unknown` when nobody recorded it (the page then shows `unlabelled`: fail closed, never empirical), `mixed` when generated and downloaded series are in one universe, shown as the weakest class with the `mixed` chip), and `QL.declareOrigin` turns that into the class of the cards under it. The Backtest result, the Compare page (one class when every run says the same, none when they differ), the Forecast, Tune, Cash and Builder pages and the Alpha research stages read it. Saved research results say their `data_kind` and the Research Comparison page uses the common one. A part that is `unavailable` does not make the others `mixed` (the server's own `overall_source` rule); a part called `model` counts as simulated. The Rates page says `synthetic` while the yields in the box are exactly the made-up example (the page invented them) and `user_supplied` after any edit. The Fundamentals workspace takes its class from its own switch (the Demo database is a simulated world; the Real database holds statements fetched from a provider or entered by the person); the Scenarios workspace is `synthetic_simulation` (the percentiles are of generated scenarios; the history drawn beside them is named in each legend); the options and systemic labs use the payload's own `source`. A payload with no provenance, or a mixture, declares nothing and the cards say `unlabelled` (fail visible, never a guess).

Counted statically at this commit: `Q.chartCard(` is called at **344 sites in 41 scripts** (outside the definition). **319** are in 34 scripts whose own text declares an origin (`WS.provenance`, `QL.declareOrigin`, `chainOrigin`, an explicit `originClass` or `QL.originProvider`). 25 sites in 7 scripts have no such pattern: `blocks.js` (4, badged by `drawBlock` from the block's own origin) and `viz.js` (1, declared by its spec); `fundamentals_lab.js` (14) and `fundamentals_expansion.js` (3), which draw inside the Fundamentals view that has an origin provider; `importance.js` (1) and `modelcompare.js` (1), which draw inside a payload root that declares (measured for `modelcompare.js` in the actions census, not measured for `importance.js`); and `signals.js` (1: the paper-portfolio chart), which since round 4 declares from the follow entry's own `data_provenance` (the provenance of the data that follow was read on: recorded generator flag for equity, `synthetic` for simulated futures curves and options, `unknown` for the crypto loader, which does not record it). Round 4 states the inheritance exactly: `fundamentals_lab.js` and `fundamentals_expansion.js` register no page of their own and draw inside `#view-fundamentals`, whose origin provider (`Q.originProvider("fundamentals", ...)`) is re-evaluated every time a card is drawn; `importance.js` is drawn by `ml.js` inside a result root declared by `W.provenance` from the experiment's own provenance (that source reads `platform` for the ETF universe, so a generated default bundle used through the ML lab is badged by its `source`, not by the bundle flag: see Limitations); `modelcompare.js` declares from the compare payload's `data_provenance`. The census of cards drawn at rest on all 32 workspace pages (`reports/viz/origin_census.json`) and after a representative action on seven pages (`reports/viz/origin_census_actions.json`) are the measured counts; pages not driven by a test are not claimed. P31.1.02 is therefore not complete and stays `In progress`: its literal criterion (the exact word on every card of every page) is met on every page the tests drive and not on the Signals paper portfolio card.

**Row conflict, kept as is.** P31.1.02 says a block with no origin is an error banner; P31.1.01 says legacy blocks are served as `unlabelled`. The platform follows P31.1.01 for legacy chart cards (the visible `unlabelled` flag, never a silent default) and applies the error banner to every card that DECLARES an origin which is unknown, malformed or contradicts its page, and to every viz figure without an origin. Resolving the wording needs an owner decision on the row text (recorded in KNOWN_LIMITATIONS.md).

## Limitations

* One figure kind (`line`: all series on one x grid). Heat maps, histograms with bars and 3-D views remain `blocks.js` blocks, which gain badges but not yet the full spec.
* Only synthetic and analytical origins exist today: no historical, live or user-supplied viz has been built, so the empirical classes are enforced by the validator and tested on constructed specs only.
* The geometry check reads series lines and band edges, not marker shapes, legends, tooltips or the band fill; the fill is checked only through its edges. Tick labels are used to fit the scale (the
  chart kit's own padding rules are not re-derived).
* The three-class wording of P31.1.01 (analytical / synthetic / empirical) is refined to eight classes; the badge shows one of the three words and the class is the tooltip. The mapping loses information on the badge itself (a numerical method reads `analytical`; a live feed, a retrospective result and a user's typed series all read `empirical`): the tooltip and the `data-origin` attribute keep the class.
* `validate` is a labelling check, not a genuineness check (see `reproduce`). The density figure's y axis is padded below zero by the chart kit (observed by the verifier, left as is).
* The client re-implements the origin consistency rules in a short function (so that a bad payload is a banner); the server is the authority and the browser test covers both.
* P31.1.01, .03, .04, .05 and .06 were verified by the round-2 verifier before this revision; this revision changes code they cover (layer 1b free text, the lint, tick labels, exports of non-viz cards), so they need re-checking by a verifier. P31.1.02 is not complete (see the status section).
* Y axis labels of a viz figure are round ticks only: the padded data extremes are no longer labelled (`yEdges: false`), and a figure whose y unit is `probability` is clamped to [0, 1] with ticks at 0 and 1 (a log-scale view is not clamped). Every number in the Table, the tooltips and the exports keeps eight significant digits.
* The shared line chart says in words above the chart when a log axis is asked for data that has a zero or negative value (`[data-role=log-refused]`); those points are still left out of the log chart, as before.
* A card's `Save numbers (CSV)` prefixes a text cell that starts with `=`, `+`, `-` or `@` (or a tab or carriage return) with an apostrophe; a plain number keeps its sign.
* The class of a universe depends on what the CREATOR of the bundle recorded (`data_origin`), not on a name. A bundle built by a generic constructor (`bundle_from_prices`) without the flag has an unknown origin and is shown `unlabelled`, including every test fixture that does not set it. A creator that sets `generated` or `stored_history` wrongly is believed: the flag is a statement by the code that made the bundle, not an inspection of the numbers. The ML lab pages still badge by the experiment's `source` (`platform` reads as stored history for the ETF universe even when the default bundle is generated); only the Backtest family, Compare, Signals and Model comparison read the bundle flag.
* `declareOrigin` on a mixture of classes shows the weakest class with a `mixed` chip. This is the platform's stated rule, and the row text (analytical, synthetic or empirical on every card) is read as satisfied by it; whether a mixed card should rather be split by part is an owner/spec question (see the row conflict). The Compare page does not apply it (runs that differ stay `unlabelled`).
* A figure whose y unit is `probability` is clamped to [0, 1] only when every number is inside it; otherwise the axis is widened and the figure says so (`[data-role=prob-outside]`).
* The envelope of every `/api/viz` route carries the class of the figure (`synthetic` for the simulated builders, `mixed` for a spec whose class is unreadable, which pages read as undeclared), not the platform's `historical_observed`.
* Layer 1b proves the order of series and statistics against the recomputation's own order; it does not prove that a legend or a table row is drawn in the order of the payload (layer 2 reads the table and the geometry, not the legend order).
