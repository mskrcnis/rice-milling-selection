# Frozen analysis definitions

The outcome is recorded head rice recovery (`head_rice_pct`) in percentage points. Recovery is ranked within the comparison group. The four agronomic inputs are archived full-field relative yield and yield rank, height in centimetres, and days to heading. Yield features are not recalculated after filtering for genomic availability.

The released 61,260-marker matrix is jointly BEAGLE-imputed. Transformations use distinct training genotypes. Genotype and exact-profile separation is required in each main split. Historical validation uses the five saved folds. Later-year validation removes 2,155 historical observations of the 53 recurring test lines; 3,479 historical entries train the model applied unchanged to 676 later entries.

For the primary model, training responses are deviations from arithmetic training-trial means. Singleton residuals are zero. Entry weights are reciprocal trial sizes; responses and weights are aggregated per genotype, and genotype weights are normalized to mean one. Standardized full markers define the kernel `Z Zᵀ / m`. Weighted ridge uses penalty 1 and an unpenalized intercept. The final forecast is the group mean of the four-feature HGB predictions plus the genomic score minus its group mean. No test outcome enters this construction. The matched raw control changes only the training response. Both share the same group mean.

The nine-method leaderboard comprises that primary model, a trial-weighted historical mean, MLP, Extra Trees, Random Forest, HGB squared error, compact TabM, RealMLP-TD and xRFM. The seven learned benchmarks receive four agronomic variables plus 16 training-only PCs. Table 3 gives the recorded settings. Other controls and weather/sampling diagnostics are outside this leaderboard.

## Aggregation

G3 comparison groups are trials; G2 groups are trial × held-out fold. Average ranks handle ties. Constant or insufficient correlations are unavailable. Defined group correlations are averaged within original trial before averaging trials. Centered MAE also averages groups within trial, retaining singleton zeros. Absolute MAE, RMSE and signed bias first pool each original trial's held-out entries, then give trials equal weight. RMSE is the mean of trial RMSEs. Pooled R² counts each held-out entry once. Squared group-mean error and residual error variance are weighted by group size within each original trial; their sums equal mean trial MSE, not squared mean trial RMSE.

Sensitivity filters retain frozen predictions: at least three distinct genotypes per comparison group, or omission of GID 9411. Year omissions never refit. Paired rank contrasts use common defined-cell support. The 18 two-line trials contribute 64.8% of the primary versus raw ranking gain; groups with at least three lines contribute 90.2% of the centered-MAE reduction. These decompositions are descriptive.

Historical frequency and exposure diagnostics reuse recorded draws (17, 29, 43). Marker similarity is categorical agreement, invariant to global relabeling of SNP codes; it is not claimed to be pedigree relatedness. Weather integration uses the archived ten flowering-window variables. Preharvest availability is provisional for all 676 later observations.
