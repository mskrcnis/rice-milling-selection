# Data and evidence provenance

The separately held derived archive is `Rice_Milling_Datasets.zip`, SHA-256:

```
588230dc81b48d6f2135cb035712b0629b5e5f9ca89ed80deb8ad7c1629f9cbb
```

The loader reads exactly six CSVs under `Rice_Milling_Datasets/data/`, in sorted filename order, using round-trip floating-point parsing. The archive contains 38,269 paired rows in 1,044 trials. It is not distributed with this project. It is available in the private author evidence package; a reader without that archive can fully reproduce the aggregate tables but cannot refit the models from this project alone.

| Program | Training harvests; trials / entries | Test harvests; trials / entries |
|---|---|---|
| Uruguay | through 2016; 727 / 26,855 | 2017–2020; 188 / 7,568 |
| Arkansas | 2017–2025; 62 / 1,611 | 2017–2025; 62 / 1,611 |
| Mississippi | 2019–2022; 25 / 874 | 2019–2022; 25 / 874 |
| Missouri | 2024; 8 / 192 | 2024; 8 / 192 |
| Louisiana | 2023; 29 / 999 | 2023; 29 / 999 |

All ordered transfers exclude the diagonal. Mississippi 2023 is outside this experiment. Missouri combines five planting-date trials and three other sites. The source for a particular model is its sole training program; sharing a program's roster across other transfer evaluations does not make those evaluations independent.

`yield_rel` and `yield_rank` retain the archive's full observed-field roster definitions. Neither is recomputed on the milling-only subset. Recovery is the archived reported head/whole rice percentage, whose denominator and interpretation can differ between source programs. Native grain-yield units are not harmonized into a cross-program mass scale. No absolute yield output is pooled across programs. Source unit definitions and row/trial mappings are retained privately with the derived archive.

The seven strictly later-harvest directions are Uruguay → each US program, Mississippi → Missouri and Louisiana, and Louisiana → Missouri. This checks harvest ordering only, not information release dates.

Source provenance is preserved in the earlier repository's [historical data documentation](https://github.com/mskrcnis/rice-milling-selection/blob/a74a909eb9cf2d54f3d8a78d2953b096263fc743/docs/data.md) and the derived archive. Principal source links supplied with that archive: [INIA/Dryad](https://doi.org/10.5061/dryad.x69p8czn8), [Mississippi annual reports](https://www.mafes.msstate.edu/variety-trials/includes/crops/rice.php), [Missouri 2024 report](https://missouririce.com/wp-content/uploads/2024/12/2024cultivartrials.pdf), and [Louisiana 2023 report](https://www.lsuagcenter.com/~/media/system/b/f/3/0/bf30a7b8b8857aabc502b5a3c2f0acf8/2023%20rice%20station%20annual%20report%20-%20completepdf.pdf). These links identify original sources; they do not replace the checksum-locked analysis archive.

`data/seed_scores.csv` contains 180 authoritative local joint scores and 440 selected benchmark scores. The latter comprise 20 deterministic mean records and 420 records for seven three-seed methods. Joint predictions and the 45 recent-method prediction archives were replayed against exact roster IDs; original script-dependent cache digests were verified privately. MLP's original per-seed errors were selected by seed label from the five-seed archive and checked against stored trial scores. Tree results have stored seed-direction scores; their row-level forecasts are unavailable in the supplied evidence. No row-level uncertainty estimate is inferred from aggregate scores. Printed historical joint matrices were used only as rounded cross-checks.
