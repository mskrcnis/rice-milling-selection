# X0 cross-program recovery prediction

This repository reconstructs a retrospective experiment predicting initial head rice recovery from two archived field-yield features: `yield_rel` and `yield_rank`. Fixed-half is the retrospectively chosen focal configuration. Its two ablations and the eight benchmarks below were selected for reporting after results were available. The earlier selection study is preserved in [Git history](https://github.com/mskrcnis/rice-milling-selection/blob/a74a909eb9cf2d54f3d8a78d2953b096263fc743/README.md).

## Offline reproduction

Python 3.10 or later and its standard library are sufficient. No dataset, model, network access or third-party package is needed:

```bash
python3 -B score.py --output "output"
python3 -B -m unittest discover -s tests -v
```

The scorer checks 620 saved seed-direction MAEs, producing 220 averages: 11 methods × 20 transfers. It reconstructs all matrices, seven overlapping scope summaries, ranks, first places, paired direction wins/ties/losses and seed support. `reference/` contains the verified outputs. A tie is an absolute difference no greater than 1e-9 recovery percentage points. Positive `left_minus_right_pp` means the left method has higher error.

The public data contain program-level aggregates only. Errors were calculated per seed and entry, averaged within trial, then across seeds within trial, then equally across trials. Averaging saved seed-direction errors is equivalent here because the trial support is identical. Predictions were never averaged before calculating errors. Scope summaries weight directions equally. Shared targets make these directions dependent.

## Selected-set results

| Method | Overall MAE (pp) | Mean direction rank | First places / 20 |
|---|---:|---:|---:|
| Fixed-half | 6.342478366 | 3.85 | 5 |
| Global | 6.346590144 | 4.55 | 0 |
| Uncentered | 6.948288342 | 8.45 | 4 |
| Historical mean | 6.731027153 | 3.85 | 6 |
| MLP | 6.758346988 | 4.30 | 1 |
| Extra Trees | 6.957856808 | 5.40 | 1 |
| Random Forest | 7.193617909 | 8.60 | 0 |
| HGB squared | 7.037860428 | 7.05 | 1 |
| TabM, compact | 6.881104131 | 4.85 | 1 |
| RealMLP-TD | 7.068360113 | 6.15 | 1 |
| xRFM | 7.355513009 | 8.95 | 0 |

Fixed-half has the lowest overall MAE in this selected set. Historical mean takes more first places and ties its mean rank. Global beats Uncentered in all 16 US-target directions and loses in all four Uruguay-target directions. Global beats Fixed-half in those four Uruguay targets and loses in all 16 US targets. The fixed-half/global overall difference is only 0.004111778 pp. These observations do not establish universal superiority or statistical significance.

## Code and future training

`src/joint.py` provides the complete Gaussian architecture, likelihood, conditional law and historical gain-supervision objective. `src/data.py` implements archive loading and source-only preprocessing. `src/benchmarks.py`, `src/tabm_model.py` and `src/xrfm_model.py` retain the eight comparator recipes. `train.py` explicitly fits one source/method/seed and writes predictions and scores for its four other programs.

**The following commands perform new work and were not run for this project.** They require the separately supplied checksum-locked `Rice_Milling_Datasets.zip` and the method's dependencies. Use separate environments for the recorded joint and benchmark dependency sets; do not combine their pins.

```bash
# Joint recipe: requirements-joint.txt
python3 -B train.py --data /path/to/Rice_Milling_Datasets.zip \
  --method Fixed-half --source Uruguay --seed 17 --output "future_runs/fixed_half_uy_17"

# Comparator recipes: requirements-benchmarks.txt
python3 -B train.py --data /path/to/Rice_Milling_Datasets.zip \
  --method "Extra trees" --source Arkansas --seed 29 --output "future_runs/extra_trees_ar_29"
```

Repeat explicitly for sources `Uruguay`, `Arkansas`, `Mississippi`, `Missouri`, `Louisiana` and seeds 17, 29, 43 as required. Historical mean is deterministic and should be fit/scored once per source; its saved seed is blank. Valid method keys are exactly those in `registry.py`. Existing output directories are rejected. Training outputs can contain row identifiers and are ignored by Git.

Preparation executed saved-prediction replay, receipt/hash checks, syntax/import checks and offline table reconstruction. It executed **zero training starts, zero optimizer steps and zero new inference calls**. Future training code was extracted and reviewed, but was not validated by a new fit or prediction. See [methods](METHODS.md), [data](DATA.md), [references](REFERENCES.md) and [verification](VERIFICATION.md).

The evaluation programs and outcomes had previously been inspected. Source sizes, trial exposures, weighting and optimization regimes differ. Seeds are computational repetitions, not independent biological replication. Repeated cultivars, sites, few independent years and potentially different recovery definitions limit transfer interpretation. The seven strictly later-harvest transfers require every target harvest to follow the latest source harvest; unknown release dates prevent interpreting this as deployment validation. There are no prospective milling-saving claims. No repository-wide software license is asserted. The [earlier data terms](https://github.com/mskrcnis/rice-milling-selection/blob/a74a909eb9cf2d54f3d8a78d2953b096263fc743/DATA_TERMS.md) remain available for source-specific reuse information.
