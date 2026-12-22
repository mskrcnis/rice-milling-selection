# Numerical outputs

Recovery errors are percentage points. Correlations are within-group recovery Spearman coefficients. `NA` is unavailable, not zero. CSVs retain full precision; article displays were checked separately at their stated rounding precision.

| Outputs | Inputs | Generating function |
|---|---|---|
| [Tables 1–4](table_01.csv) | Verified split, profile, PCA, effective-setting and support facts | `diagnostics_replay.build` |
| [Tables 5–7](table_05.csv) | Residual/control group statistics; fixed years and folds | `residual_replay.build` |
| [Tables 8–9](table_08.csv) | Nine-method benchmark group statistics | `benchmark_replay.build` |
| [Table 10](table_10.csv) | Pair and larger-group residual/control statistics | `residual_replay.build` |
| [Tables 11–12](table_11.csv) | Frozen benchmark and matched-raw sensitivities | Both replay modules, merged by `replay.build` |
| [Table 13](table_13.csv) | Benchmark error sums and cohort SST | `benchmark_replay.build` |
| [Table 14](table_14.csv) | Common-level and deviation MSE components | `residual_replay.build` |
| [Tables 15–17](table_15.csv) | Sampling, exposure and weather group statistics | `diagnostics_replay.build` |
| [Original endpoint ranks](benchmark_endpoint_ranks.csv) | All nine main methods | `benchmark_replay.build` |
| [Figure series](figure_data.json) | Annual/fold contrasts, rank sensitivity and error components | Residual and benchmark replay modules |
| [Figure 1](../figures/Fig1.pdf) | Method diagram | `render_figures.method` |
| [Figure 2](../figures/Fig2.pdf) | `drho`, `dc` | `render_figures.paired_changes` |
| [Figure 3](../figures/Fig3.pdf) | `later`, `later3`, `hist`, `hist3` | `render_figures.ranks` |
| [Figure 4](../figures/Fig4.pdf) | `means`, `var` | `render_figures.decomposition` |

Tables 1–4 include archived metadata whose original numerical inputs are intentionally not redistributed. Their provenance and verification levels are declared in [DATA.md](../DATA.md) and `provenance/`. Replay reaggregates sufficient statistics for performance tables. It cannot independently recover withheld row outcomes or marker profiles.
