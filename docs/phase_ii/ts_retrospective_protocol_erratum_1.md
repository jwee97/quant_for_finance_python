# Erratum 1 to the retrospective protocol (`ts_retrospective_protocol.md`)

The protocol file is left byte-for-byte as committed before the first run (a test checks it was never edited); this erratum is a separate dated file.

## Dated 2026-12-25 (Wave 4c)
An independent verification found three statements in this protocol that do not match the code that was run. They are corrected here by appending, not by rewriting.
1. **Baselines.** The protocol names three baselines (random walk, drift, AR-BIC). `default_baselines()` also contains `ridge_ar`, so four baselines were run. The Holm family of one run therefore has 7 hypotheses (4 candidates plus the 3 non-benchmark baselines), not 4.
2. **Search size.** The protocol declared a search size of 32 (4 assets x 2 metrics x 4 candidates). Every non-benchmark model of a run is DM-tested and Holm-adjusted, baselines included, so the actual search is 4 x 2 x 7 = **56** hypotheses. The runner now computes this number and the comparison report refuses a smaller one. The Bonferroni statement in the first results note (raw p 0.0046 times 32) is superseded: see `ts_retrospective_results.md`.
3. **QLIKE skill sign.** The first report computed skill as `1 - L_model / L_benchmark`, which is sign-inverted for negative-valued losses such as QLIKE (about -7 at return scale), and its "beats benchmark" flag could never be true for QLIKE. Skill is now `(L_benchmark - L_model) / |L_benchmark|` and the flag uses the loss difference. The 4 QLIKE runs of the first results note carried inverted skill values and no valid beat flags; the re-run replaces them.
4. **Also changed by the same verification, affecting the numbers:** after a failed fit, a model's refit schedule is no longer shifted relative to the others (one common schedule), and the evidence identity now hashes every model's settings, the dates, origins and the origin spacing. Neither changes the design (assets, horizon, origins, metrics, candidates, tuning budget, seed), which is as pre-registered; results were re-run unchanged in design.
The design fields were not touched; any change to the design would be a new, logged trial.
