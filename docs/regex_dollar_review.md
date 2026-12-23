# Review of the remaining `^...$` constants (W1D-X, Wave 1d fixer round)

Python's `$` matches before a trailing newline, so `re.match(r"^[A-Z]{3}$", "USD\n")` succeeds and the value is stored with the newline (two spellings of one value). `\Z` (or `re.fullmatch`) does not.
The inventory (an AST scan of `src/` and `scripts/` for string constants that start with `^` and end with `$`) listed 120 sites at the tip of the wave 1d verification. Each was reviewed for one question:
is the pattern reachable from an API, CLI or file-name sink with user text that is NOT stripped first? Reachable and unstripped: converted to `\Z` (**converted**). Parses text that the caller normalises, a fixed label, scraped
or internal text, or is reachable only after `strip()`: left (**left, reason**). The inventory test (`tests/test_verify_phase2_wave1d_regex.py`) asserts 60 to 200 remaining sites; after this round 92 remain (lower bound unchanged: the bound is about the review staying meaningful, not about the count being fixed).

Not reviewed for conversion: `src/ml/*` (owned by the Section 5 fixer in this round: `config.py` line 262, `param_schema.py` lines 37-39, `targets.py` line 51 are listed as left; FEATURE_NAME is stripped before use per the control test).

| site | stripped before use? | decision | reason |
|---|---|---|---|
| `src/assets/free_data/cboe_futures.py:29` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `src/assets/free_data/crypto.py:33` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/assets/free_data/crypto.py:475` | yes | left | the caller strips before matching |
| `src/assets/free_data/finzdata_catalog.py:28` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/assets/free_data/futures.py:42` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/assets/free_data/options.py:30` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/assets/free_data/options.py:37` | yes | left | the caller strips before matching |
| `src/assets/free_data/yahoo_futures.py:35` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/assistant/explain.py:61` | n/a | left | `re.M` multi-line search: `$` is meant to match before every line end |
| `src/assistant/explain.py:62` | n/a | left | `re.M` multi-line search: `$` is meant to match before every line end |
| `src/framework/dashboard.py:30` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `src/fundamentals/importer/columns.py:30` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/layout/_cells.py:8` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/layout/_cells.py:9` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/layout/_cells.py:10` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/layout/_cells.py:11` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/layout/_cells.py:34` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/layout/_cells.py:29` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/layout/html_layout.py:12` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/layout/pdf_layout.py:23` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/observations.py:31` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/pdf.py:26` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:73` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:74` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:46` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:47` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:48` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:49` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:50` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:51` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:52` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:53` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:54` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:55` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:56` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:57` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:58` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:59` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:60` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:61` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:62` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:63` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:64` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:65` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:66` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:67` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:68` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:69` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/importer/taxonomy.py:70` | n/a | left | matches normalised statement labels / cell text from imported documents, not an input field |
| `src/fundamentals/lab/textlab.py:36` | n/a | left | `re.M` multi-line search: `$` is meant to match before every line end |
| `src/fundamentals/lab/textlab.py:186` | n/a | left | `re.M` multi-line search: `$` is meant to match before every line end |
| `src/fundamentals/manual.py:49` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/manual.py:50` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/manual.py:176` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:177` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:235` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:283` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:287` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:306` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:240` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:291` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:291` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:291` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:292` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:245` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/manual.py:481` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/manual.py:485` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/manual.py:249` | yes | left | dates, periods and numbers are parsed from text the function strips and lower-cases first |
| `src/fundamentals/providers/openfilings.py:47` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/providers/openfilings.py:48` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/providers/openfilings.py:49` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/providers/openfilings.py:50` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/providers/openfilings.py:107` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/providers/sec_edgar.py:68` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/fundamentals/providers/sec_edgar.py:69` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/instruments/crypto.py:31` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `src/instruments/crypto.py:32` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `src/instruments/crypto.py:33` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `src/instruments/crypto.py:34` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `src/instruments/master.py:577` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `src/ml/config.py:262` | yes | left (not touched: other fixer) | parses an internal target name built by the program |
| `src/ml/param_schema.py:37` | yes | left (not touched: other fixer) | the callers strip first (control test `test_feature_names_are_stripped_before_the_pattern`) |
| `src/ml/param_schema.py:38` | yes | left (not touched: other fixer) | the callers strip first (control test `test_feature_names_are_stripped_before_the_pattern`) |
| `src/ml/param_schema.py:39` | yes | left (not touched: other fixer) | the callers strip first (control test `test_feature_names_are_stripped_before_the_pattern`) |
| `src/ml/targets.py:51` | yes | left (not touched: other fixer) | parses an internal target name built by the program |
| `src/mllab/gate.py:147` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `src/research/observatory.py:110` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `src/signalbook/store.py:22` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/signalbook/store.py:23` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/data_finzdata.py:32` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/fundamentals_api.py:378` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/fundamentals_api.py:408` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/ml_api.py:75` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/ml_api.py:76` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/ml_api.py:1233` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/ml_api.py:801` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/ml_api.py:834` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/ml_api.py:186` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/ml_api.py:440` | no | converted | reachable from an API/CLI/file-name sink with unstripped text; now `\Z` |
| `src/webapp/tuning.py:153` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:172` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:173` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:174` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:175` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:176` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:177` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:178` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:179` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:180` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:181` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:182` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:183` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:184` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:185` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:186` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:187` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:188` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `src/webapp/tuning.py:189` | n/a | left | matches internal parameter names to choose help text; the input is a code-defined name |
| `scripts/phase2_tracker.py:59` | yes/internal | left | parses a symbol or id that is upper-cased and stripped by the caller, or an internal constant |
| `scripts/run_baseline.py:102` | n/a | left | `re.M` multi-line search: `$` is meant to match before every line end |

Converted sites by file: `src/webapp/ml_api.py` (7), `src/signalbook/store.py` (2), `src/webapp/fundamentals_api.py` (2), `src/fundamentals/manual.py` (4), `src/fundamentals/providers/openfilings.py` (5), `src/fundamentals/providers/sec_edgar.py` (2), `src/assets/free_data/crypto.py` (1), `src/assets/free_data/options.py` (1), `src/assets/free_data/futures.py` (1), `src/assets/free_data/finzdata_catalog.py` (1), `src/assets/free_data/yahoo_futures.py` (1), `src/webapp/data_finzdata.py` (1). Total converted: 28.
Re-check: `python - <<EOF` with the AST scan of the test file lists the remaining constants; any new `^...$` constant that is reachable from an API/CLI sink must use `\Z` or be reviewed here.
