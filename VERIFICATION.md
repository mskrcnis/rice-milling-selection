# Verification record

The saved-result package passed the private article checker: **17 tables, 630 displayed values/settings and 62 plotted values**. Numerical targets were used only by that independent checker and are excluded from the repository. The public verifier instead checks immutable input hashes and independently regenerates outputs in a new temporary directory.

| Check | Result |
|---|---:|
| Main forecast cells verified from saved row predictions | 54 / 54 |
| Main method-row predictions verified | 56,790 / 56,790 |
| Main archive reconciliation checks | 95,175 |
| Independent main endpoint comparisons | 198 |
| Maximum independent main discrepancy | 1.066 × 10⁻¹⁴ |
| Maximum main archived-score discrepancy | 2.274 × 10⁻¹³ |
| Residual/control construction checks | 230,751 |
| Maximum residual archived-cell discrepancy | 3.184 × 10⁻¹² |
| Sampling/exposure/weather construction checks | 655 |
| Public standard-library tests | 19 passed |
| Optional production static/algebraic tests | 12 passed |
| Vector figures visually reviewed | 4 / 4 |
| New supervised fits / PCA fits / inference calls / model loads | 0 / 0 / 0 / 0 |
| Scientific mismatches | 0 |

The independently checked files, source hashes and numerical boundaries are in [benchmark_source_audit.json](provenance/benchmark_source_audit.json), [residual_source_audit.json](provenance/residual_source_audit.json) and [diagnostics_source_audit.json](provenance/diagnostics_source_audit.json). Consumed original research files were hashed before and after and remained unchanged. Existing environments were preserved. No research data or weather was downloaded.

Group-mean equality and common-offset invariance passed. The matched primary/raw pair counts were independently counted as 17/18 and 2/18, then checked against the correlation identity. Later-year sensitivity retains 595 entries after omitting GID 9411. Group and fold isolation, singleton handling, cell versus entry weights, paired defined-rank support and MSE decomposition were checked. Changed and missing immutable inputs fail verification. All scoring runs start from empty output directories.

The original absolute-MAE ranks are retained in [benchmark_endpoint_ranks.csv](results/benchmark_endpoint_ranks.csv): fifth in G3 and eighth in G2 for the primary method. The change in emphasis toward ranking was exploratory after inspecting outcomes.

## Exercised and unexercised paths

Numerical replay and the public test suite run with `python3 -S` (site packages disabled). Figure rendering uses only the recorded plotting environment and is network-blocked. All four PDFs were rasterized and inspected. The supplied design is retained; Figure 2's title font was reduced from 7.95 to 7.5 points to prevent right-edge clipping. Published numerical files and figures have hashes in `provenance/`.

Optional preparation/fitting is a separate explicit path. Its fit-free environment/input-contract preflight and focused checks are reported in `provenance/production_preflight.json`. No preparation/PCA/fit/predict path was executed to establish fresh-fit equivalence. Public-source reconstruction must meet the archived exact roster/design contracts; archived weather inputs remain a separately documented prerequisite. See [production/README.md](production/README.md).

The publication check clones the exact candidate commit without hardlinks into a clean path containing spaces, clears inherited project paths, runs replay/verification/tests, renders the figures, and compares a second fresh replay. The independent private article checker is applied separately. Final commit and remote readback status are recorded in the publication receipt returned to the author; the repository does not contain a circular self-referencing commit hash.

The manuscript was not edited. Its old code-availability sentence must be updated by the authors to identify the genomic release commit and distinguish aggregate replay from unexecuted fresh fitting.
