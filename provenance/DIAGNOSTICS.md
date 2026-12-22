# Diagnostic table replay

`diagnostics_replay.build(input_dir, output_dir)` writes Tables 1–4 and 15–17. It uses only Python's standard library and eight immutable JSON input files. It does not read article targets, raw observations, individual identities, fitted objects, marker matrices or another research checkout. It performs no training, inference, downloads or PCA fitting.

In the release layout, place `diagnostics_replay.py` in `src/` and the contents of `inputs/` in the repository's `inputs/` directory. Run:

```bash
python -m src.diagnostics_replay --input-dir inputs --output-dir output/tables
```

The calling orchestrator may choose a different output directory. Only the seven owned CSVs and `diagnostics_replay_receipt.json` are written. The receipt records input/output hashes and the verification boundary for each input family. Input hashes are checked before any outputs are created. Two clean runs produce identical bytes.

## What is recalculated

| Tables | Aggregate input | Public calculation and boundary |
|---|---|---|
| 1 | `split_facts.json` | Projects privately verified entry, trial and line counts from the six frozen rosters. Identity/profile isolation was checked during construction; anonymous counts cannot independently re-establish identity isolation. |
| 2 | `similarity_pca_facts.json` | Computes mean categorical similarity from saved per-line sums and counts, and expresses archived explained variance as a percentage. Minima/maxima and PCA variance are metadata facts. No marker similarity or PCA is refitted. |
| 3 | `effective_settings.json` | Maps effective settings from all six completed benchmark receipts and invoked adapter code. The MLP penalty multiplier is calculated as recorded alpha divided by recorded training-weight sum. Zero RealMLP validation fraction/refit count are represented as false. |
| 4 | `group_support.json` | Sums anonymous trial-by-fold frequency bins for comparison-group counts, rank availability and larger-group support. Distinct original-trial counts are privately verified metadata. |
| 15 | `sampling_diagnostics.json` | Reduces paired rank sums and centered-error sums within each saved draw. Positive rank gain means PC minus field; positive error gain means field minus PC. Larger-group sensitivity requires at least three distinct lines. Training sizes and shared-line counts were checked from archived rosters. |
| 16 | `exposure_diagnostics.json` | Computes equal-trial subgroup metrics within each draw, then gives equal weight to the three draws. Both models must have defined rank correlation for a paired rank denominator. An unavailable draw is not silently omitted. Full-history/disjoint forecast reuse does not constitute three independent model fits. |
| 17 | `weather_diagnostics.json` | Reduces trial rank/centered-MAE/RMSE sums. RMSE is the mean of trial RMSEs; R² uses pooled entry SSE and centered observed sum of squares. Feature lists, interaction constraints and weather timing are archived metadata. |

Counts/sums are binned by group size and distinct-line count rather than released with trial identifiers. A bin may contain one group but contains no individual observed value, prediction or identity. The only individual-row analysis occurred in private, read-only construction. The public replay verifies the derived sufficient-statistic package, not an end-to-end reconstruction of the underlying private archives.

## Source provenance and construction checks

`source_provenance.json` lists the exact source-relative filenames, SHA-256 digests before and after construction, byte counts and verification roles. All 161 consumed files retained the same digest. Source-relative filenames identify the archived study families without disclosing local absolute paths. The source families are:

- `rice_final_eight_benchmarks`: completed benchmark configuration, final and continuation adapters, fit receipts, roster/profile metadata, primary forecasts and forecast inventories. Effective settings include the completed RealMLP/xRFM continuation rather than an earlier incomplete benchmark.
- `rice_genomic_g1_g5`: original frozen rosters, saved PCA metadata/artifact digests, HGB receipts, weather feature/timing metadata, row forecasts and scoring definitions. The G5 field/PC controls reuse G3 forecasts with identical SHA-256 digests and identical support.
- `rice_genomic_g6_g8`: saved sampled rosters and HGB forecasts for the count-matched and trial-quota checks.
- `rice_genomic_g8_g10`: saved categorical-neighbor statistics, exposure memberships and diagnostic validation summaries.
- `rice_predictive_signal_e1_e5`: archived cohort metadata used to verify the upstream complete-field/genomic eligibility flow.

Construction independently recomputed the owned score reductions from saved row forecasts using average-tie Spearman ranks, separate within-group centering and the specified trial/draw averaging. Archived score summaries were reconciliation references, never calculation inputs. The construction passed 655 checks, including source-hash preservation. The article target file was used only after replay as an independent check: all 253 non-key cells in the seven tables matched. These counts describe this bounded extraction audit, not all article tables or a model refit.

The `private/` directory is **not part of the public release**. It contains the source-reading construction program and local validation records. No public replay dependency points to that directory. Focused tests cover denominator handling, unavailable draws, immutable-input tampering, source-digest metadata and deterministic clean replay.

No new license is granted for archived source material by this replay description.
