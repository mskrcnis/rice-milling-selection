# Trial-centered genomic ridge regression for ranking rice lines by head rice recovery

This package asks whether genomic prediction of deviations from training-trial means improves recovery ranking within rice trials. It contains the frozen INIA Uruguay analysis, 17 numerical tables, four vector figures, offline replay, and optional preparation and fitting code.

Two evaluations are kept separate: five historical genotype-disjoint folds (5,634 entries) and later harvests after purging every test genotype from training (676 entries, 127 trials, 2017–2020). All 54 main forecast cells and 56,790 row predictions were verified privately before exporting non-identifying group statistics.

The centered model's recovery Spearman correlation was 0.320 in historical validation and 0.358 in later years. Its absolute MAE ranked eighth and fifth, respectively, among nine methods. Emphasis on ranking followed inspection of the original endpoints. These are retrospective results on previously inspected data; seeds are not biological replications. Related lines, source-wide marker imputation and unresolved historical marker availability limit interpretation. Full-marker ridge and 16-PC benchmarks have different representations. Weather timing is provisional for all later-year entries.

## Reproduce the saved analysis

Python 3.12 is sufficient for numerical replay; no estimator packages are imported.

```bash
python3 -B replay.py --output output/replay
python3 -B verify.py --results output/replay
python3 -B -m unittest discover -s tests -q
```

Use an empty output directory each time. Replay and verification disable network access, subprocess execution, model imports and checkpoint access. They independently aggregate the published group facts, without reading delivered tables or private article targets. Raw observations and individual forecasts are not distributed. See [DATA.md](DATA.md) for the verification boundary and source access.

To render the supplied figure designs in an existing environment matching [requirements-figures.txt](requirements-figures.txt):

```bash
python3 -B render_figures.py output/replay/figure_data.json output/figures
```

[Results and figure index](results/README.md) · [Numerical verification](VERIFICATION.md) · [Methods](METHODS.md) · [Optional fresh fitting](production/README.md)

Fresh fitting requires documented source/intermediate inputs and explicit opt-in. It was not executed during this release; offline replay does not establish bitwise refit reproducibility. No repository-wide software license is asserted. Existing method attribution is retained in [REFERENCES.md](REFERENCES.md).

Earlier X0 work remains available at its [immutable version](https://github.com/mskrcnis/rice-milling-selection/tree/5f6ae49e280b11326be39863a5d562f417c128d5).
