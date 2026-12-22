# Future preparation and fitting

This is a small, self-contained extraction of the **completed genomic study's recipes**. It is separate from saved-output replay. No source preparation, PCA, model fit, transform, prediction, or new data acquisition was executed while building this package. Static and algebraic checks do **not** establish that a fresh refit reproduces the article.

Use the repository root as the working directory. Importing `production` does nothing. Fitting is offline, CPU-only, limited to eight threads, and requires the explicit flag shown below. It never computes held-out performance or selects a configuration.

## Inputs and fit-free preflight

Obtain these six original files yourself from Dryad DOI **[10.5061/dryad.x69p8czn8](https://doi.org/10.5061/dryad.x69p8czn8)** or its exact [Zenodo mirror, record 8222856](https://zenodo.org/records/8222856): `README.md`, `Phenotypes.txt`, `Trials.txt`, `Lines.txt`, `GenomicInformation.txt`, and `SNPs.txt`. Keep their original filenames together in a local directory. `contracts/sources.json` provides every download URL, byte count, repository checksum and SHA-256. No raw records, marker matrices or fitted checkpoints are distributed here.

```bash
PYTHONDONTWRITEBYTECODE=1 python -m production preflight \
  --raw-dir /path/to/original-files --environment core \
  --report local/preflight.json
```

Preflight uses only the standard library: hashes files and reads installed distribution metadata. It does not import NumPy, pandas, scikit-learn or torch, instantiate a learner, parse marker values, load a checkpoint, fit PCA, or predict. A nonzero exit identifies absent files or version differences. A pass establishes these checks only.

## Preparation boundary

```bash
PYTHONDONTWRITEBYTECODE=1 python -m production prepare \
  --raw-dir /path/to/original-files --output-dir local/prepared \
  --allow-preparation
```

The public-source reconstruction removes exact duplicate phenotype records, joins exact trial/line identifiers, and averages valid positive field yield and valid 0–100 PHR **separately** within each candidate. Height and days to flowering are candidate means. Relative yield and average-tie percentile rank use **all valid positive-yield field candidates**, before restricting to candidates with measured PHR or complete traits. The earlier release required at least ten paired candidates per original trial. Four-field completeness and marker matching then define the genomic cohort; no pedigree-completeness restriction is added. This is a retrospective observed-answer cohort.

The construction retains the upstream default-CSV candidate-mean round trip and linkage's **12-significant-digit CSV boundary**, then the default pandas parser. It preserves source row order. These precision and ordering boundaries have not been verified by running this new reconstruction. Mandatory hashes in `contracts/article_inputs.json` check the 6,310-row cohort, each ordered split, four field predictors and training responses. A mismatch stops preparation, writes `preparation_blocker.json`, and permits no downstream fit. Do not bypass the contract or substitute a different cohort to obtain a run.

**Exact intermediate bridge, if needed:** an authorized researcher who already holds the archived `features.parquet` and `targets.parquet` can supply their directory with `--verified-cache-dir /path/to/article-cache`. The contract gives both complete file SHA-256 values and their schemas. Those files are not included and no private author ZIP is a hidden prerequisite. They were constructed by the source recipes identified in `contracts/extraction_provenance.json`. The public-source route above is the implemented reconstruction route; an unresolved precision/order discrepancy remains an explicit reproducibility blocker until audited. Raw source files are still required and hash checked for the bridge route.

Preparation itself performs no PCA, estimator fit or prediction. It writes local features, targets, the selected numeric marker matrix, exact ordered rosters, and a manifest. Preserve them locally; they are not automatically suitable for public redistribution.

## Environments and explicit fitting

The recorded environments conflict and must stay separate. Both used CPython **3.12.4**. `environment/requirements-core.txt` records NumPy 2.0.1, scikit-learn 1.8.0, torch 2.5.1+cu121 and TabM 0.0.3. `environment/requirements-missing.txt` records NumPy 2.3.5, torch 2.8.0+cpu, pytabkit 1.8.0 and xrfm 0.4.5. The CUDA-tagged original core torch is used on CPU. These are recorded runtime pins, **not a tested portable installation or a wheel-hash lock**. No installation was performed during packaging. Create two environments yourself, install the corresponding requirements, and pass preflight in each.

With the **core** interpreter:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m production preflight \
  --prepared-dir local/prepared --environment core
PYTHONDONTWRITEBYTECODE=1 python -m production fit --allow-training \
  --prepared-dir local/prepared --output-dir local/core --suite main
```

This fits G3 once through 2016 and applies that fixed fit to 2017–2020, plus the five exact historical G2 folds. It fits the residual and raw full-marker ridges, four-field HGB, HGB with 16 PCs, MLP, ExtraTrees, RandomForest and TabM, and creates the matched reconstruction/constant controls. `--splits G3` explicitly requests a partial run; it is not a completed six-split reproduction.

With the **separate missing-methods** interpreter:

```bash
PYTHONDONTWRITEBYTECODE=1 python -m production preflight \
  --prepared-dir local/prepared --environment missing
PYTHONDONTWRITEBYTECODE=1 python -m production fit --allow-training \
  --prepared-dir local/prepared --output-dir local/missing --suite missing \
  --design-dir local/core
```

This fits RealMLP and xRFM on the hash-sealed core designs; it never recomputes PCs in the conflicting environment. Every cell records its inputs, recipe, warnings, runtime and output hashes. Completed cells can be reused only if their hashes agree. A started/failed cell is not retried automatically: inspect the receipt and use a new output directory for an explicit new attempt. Forecast files contain ordered row IDs and predictions; receipts do not claim article agreement. Article scoring/replay remains separate.

## Preserved methods

* **Splits:** G2 uses seed-17, size-balanced exact-profile grouping into five folds. G3 removes every historical row sharing a later GID/profile: 3,479 training rows, 324 trials, 875 GIDs; 676 later rows, 127 trials, 61 GIDs. Original G2 is 5,634 rows and 574 trials; 2,229 trial-by-fold comparison cells. Genetically related but nonidentical lines are not family-held-out.
* **PCs:** distinct training GIDs only; float32 mean and population SD; training-monomorphic removal; randomized PCA with 16 components and seed 17. Test genotypes never affect these moments or the PCA fit. The source's existing BEAGLE imputation was joint, and historical availability is unresolved. Numeric codes 0/1/2 are verified; their allele-count/heterozygote interpretation is not.
* **Proposed ridge:** subtract each retained training trial's arithmetic mean, including zero residuals for singletons; row weights `N/(T*n_trial)`; weighted response aggregation by GID; genotype weights rescaled to mean one. Float32 standardized markers feed float64 block products, `K=ZZ'/m`, penalty 1 and an unpenalized intercept. The saved linear-equation checks must pass. Reconstruction is `mean_cell(field_HGB) + q - mean_cell(q)`, with G2 cells within each held-out fold. The raw-response ridge changes only the response; same-level, median-level and level-only controls retain the recorded equations. No ridge or HGB prediction clipping is added.
* **HGB:** squared error, learning rate .05, 150 iterations, 15 leaves, minimum leaf 10, L2=1, no early stopping, seed 17, mean-one trial weights. Field-only HGB uses four fields; tabular benchmarks use those fields plus 16 PCs.
* **MLP:** weighted feature/target scaling, tanh `(16,8)`, L-BFGS, `alpha=.01*sum(1/n_trial)`, maximum 2,000 iterations, tolerance 1e-6. **Trees:** 150 trees, leaf size 5, seed 17, other recorded defaults, mean-one trial weights. **TabM:** official 0.0.3 package, two 64-wide blocks, 16 members, dropout .1; AdamW .002/.0003; exactly 138 updates using shuffled batches of 32 whole trials and trial-weighted memberwise MSE; gradient clip 1. All use seed 17.
* **RealMLP:** official TD regressor, 256 epochs, batch 256, no validation fraction, `n_cv=1`, `n_refit=0`. **xRFM:** one tree, leaf cap 1,024, AGOP subset 1,024; fixed 20% inner trial-disjoint validation, seed 17; scaling from inner-fit rows only, MAE tuning metric, no outer refit. These two use ordinary rows, not trial weighting. MLP, TabM, RealMLP and xRFM are clipped to 0–100 as in the completed adapters.

## Supplementary future runs and limits

`--suite g7` in a **new output directory** implements the exact seed-17/29/43 identifier-only N and T roster selection, maximum-cardinality recurring-GID reservation, source-order fitting and model seed 17. It runs A/AG HGB for G1, G3 and the six matched rosters. PCA is shared where training-GID sets match. Unlike the historical staged investigation, a standalone fresh run refits G1/G3 references; it does not pretend to reuse unavailable historical forecasts or satisfy that investigation's incremental fit cap.

`--suite g5` requires the verified intermediate bridge with the ten `flower21_*` predictors, timing and completeness fields. It fits A, AG, AW, AGW and constrained AGW (A+G or A+W per tree path). The archived hourly requests/hashes are listed in `contracts/weather_sources.json`; **automatic flowering-anchor linkage and weather reconstruction are not implemented here**. They depended on plot flowering dates or sowing-plus-duration fallback, 21 local-calendar-day windows, separate instantaneous/rain timestamp conventions, completeness checks, and averaging plot windows before the 12-digit boundary. Current API responses must not silently replace the archived bytes. All 676 later G5 entries have provisional harvest-unknown/invalid timing, so this is not verified prospective preharvest validation.

All supplied data were already outcome-exposed in the original research. The article's rank-focused analysis is exploratory. This package makes no new performance, uncertainty, prospective deployment, allele-dosage, or historical-genomic-availability claim.

## Tests performed without fitting

The production tests are separate from the standard-library saved-replay tests:

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s production/tests -v
```

They require NumPy/pandas for literal arithmetic fixtures. They check module syntax, import/preflight isolation, the explicit training gate, source/split contract consistency, environment separation, trial weights, residual aggregation, system assembly **without solving**, and common-offset reconstruction. They never construct or execute an estimator or PCA. No synthetic model smoke test or full-source reconstruction was run.
