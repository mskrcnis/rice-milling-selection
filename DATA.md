# Inputs, provenance and replay boundary

The source is INIA Uruguay, [Dryad DOI 10.5061/dryad.x69p8czn8](https://doi.org/10.5061/dryad.x69p8czn8), with the archived Zenodo mirror record 8222856. Exact filenames, byte counts, repository checksums and SHA-256 hashes are recorded in [production/contracts/sources.json](production/contracts/sources.json): `Phenotypes.txt`, `Trials.txt`, `Lines.txt`, `GenomicInformation.txt`, `SNPs.txt` and the source `README.md`. Source attribution and restrictions remain those of the original repository; this package makes no new licensing assertion.

The original observations reduce from 34,423 paired Uruguay records to 26,810 complete agronomic entries, then 6,310 genotyped entries in 701 trials for 936 lines. The released marker columns number 61,260. Original full-field yield ratios/ranks, joins and 12-significant-digit intermediate serialization are part of the analysis definition. [Production instructions](production/README.md) describe the offline source-to-analysis construction and contracts; a private author ZIP is not an implicit input.

## What is distributed

`inputs/` contains small, non-identifying comparison-group error statistics, support counts, cohort sums of squares and archived methodological metadata. Pair-order counts are reconstructed from two-line group correlations and checked against a separate direct-count reference in `provenance/`. Group labels are local surrogate integers used solely to preserve averaging within original trials. No source row IDs, line-level responses, individual forecasts or genomic matrices are published. The named omission of GID 9411 identifies the prespecified sensitivity, not a distributed individual record.

The public replay independently computes means, paired differences, ranges, sensitivity summaries, error decompositions, rankings and plotting series from these facts. It does not recompute a correlation from individual ranks: per-group correlations were calculated and verified privately from the frozen row forecasts. Likewise, individual group centered errors were privately verified before aggregation. `inputs/manifest.json` locks the complete replay input set. Generated CSVs and figures are separate; neither is a scoring input. The independent article-display targets are not distributed or imported by replay.

## Verification levels

The complete final nine-method comparison was joined privately to exact saved identities and outcomes: 54 forecast cells and 56,790 predictions, all prediction digests and rosters checked. Group and cohort metrics were reconstructed and compared with archived full-precision tables. The matched raw/centered residual controls were separately checked from saved predictions, including group-mean equality, common-offset invariance, pair ordering and error decomposition. Sampling, exposure and weather summaries were reconstructed from their saved forecast files.

Split counts, disjointness and profile separation were checked against source rosters and verified profile/split receipts. Marker agreement and PCA explained variance are **archived metadata**, verified against the original similarity/PCA artifacts; public replay reaggregates those facts and does not read markers or refit PCA. Table 3 is an audit of effective code/configuration/fit receipts, not a new fit. Details and source hashes are in `provenance/` and `inputs/source_provenance.json`.

## Fresh fitting and weather

Optional fitting is separate from replay and requires explicit `--allow-training`. Use the original core and missing-benchmark environments specified under `production/`; RealMLP-TD requires `pytabkit==1.8.0`, and xRFM requires `xrfm==0.4.5`. CPU-only fitting commands and preflight are documented there. No fitting or prediction command was executed for this release, so fresh-fit numerical equivalence is unverified.

The weather extension uses ten archived flowering-specific variables derived from hourly ERA5 data. [Weather contracts](production/contracts/weather_sources.json) specify the archived source files and hashes. Exact historical hourly/anchor or row-level weather inputs are required; the implementation never substitutes current API data. Historical marker availability and the allele-count meaning of released numeric codes are unresolved. Markers were jointly BEAGLE-imputed by the source. Weather timing remains provisional for all 676 later-year evaluation entries.
