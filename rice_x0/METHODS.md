# Recorded methods

All predictors use only `yield_rel` and `yield_rank`. Raw grain yield enters the historical joint objective and original index-based scorers, never the predictor vector. The evaluated endpoint in this addition is initial recovery MAE.

## Joint family

Within each source, rows are ordered by trial and a SHA-256 tie key of the row ID with the fixed prefix `rice-milling-tie-v1|`. Source-only finite-column medians impute missing values; row-weighted source means and population standard deviations standardize the two columns. Scales below 1e-8 become one. Transform outputs are float32. Identifiers control grouping/order only.

The encoder is Linear(2,32), SiLU, Dropout(0.1), Linear(32,32), SiLU. Masked mean pooling supplies trial context to each row. A linear head on the concatenated 64-vector outputs location mu, a scale argument and two factor loadings a. A separate linear head on the pooled context supplies a common trial intercept scale. The covariance is

```
d_i = (softplus(scale_argument_i) + 0.02)^2 + 1e-6
tau = softplus(common_head(context)) + 0.001
a'_i = a_i - alpha * mean_valid_rows(a)
V_i = [tau, a'_i]
Sigma = V V^T + diag(d)
```

Factors and pooling respect the valid-entry mask. Fixed-half freezes both zero gate parameters, giving alpha=sigmoid(0)=0.5. Global learns only b, initially zero, with alpha=sigmoid(b); its dispersion slope w stays frozen at zero. Uncentered uses alpha=0 and has no gates. The explicit trial-intercept factor remains in every variant. The archived inactive `linear_scale` parameter is retained to preserve parameter registration. Location and scale biases initialize at 1.2 and -2; factor-head weights are multiplied by 0.1; the common-head bias is -2. All other initialization follows PyTorch.

Recovery targets use z=logit(clip(h/100, 1e-4, 1-1e-4)). The reported point forecast is 100*sigmoid(mu), the marginal transformed-Gaussian median. It is not a sample mean. No forecast calibration is applied for this initial-prediction experiment.

The exact implementation is in `src/joint.py`. Its likelihood and conditioning calculations use float64 and the determinant lemma/latent Gaussian posterior. For n valid entries, k=ceil(n/10), q=max(ceil(n/4),k), and r=ceil(q/2). The r largest native-yield entries form the first observed set S, with stable tie order. Each trial contributes

```
NLL(z_all)/n
+ [NLL(z_all) - NLL(z_S)] / max(n-r, 1)
+ 100 * gain_loss
```

Gain loss uses 16 conditional Gaussian scenarios. Observed values are inserted into each scenario, recovery is transformed by sigmoid, and yield is normalized by its within-trial mean in float64. The utility is normalized yield × recovery/100. For prefixes of sizes r and r+floor((q-r)/2), the loss compares the expected normalized positive increment above the current kth cutoff with its observed counterpart. Each increment is divided by the scenario's full-trial top-k sum; the target uses the observed top-k sum. Smooth-L1 is applied to k times each increment, averaged over remaining entries, active prefixes and trials. Denominator floors, masks, empty-prefix handling and detach operations are explicit in the code. Conditional/gain supervision is part of the historical training objective; this addition does not evaluate a feedback policy.

All 45 archived model cells completed 138 AdamW updates (lr 0.001, weight decay 0.0003), with 32 whole trials per batch and the final short batch retained. Gradient norm is clipped at 5. Seeds are 17, 29, 43. Trial permutations use a source/seed NumPy generator. Common initialization, trial order and random streams match across variants. No scheduler, target-based stopping, tuning or intermediate evaluation selects these endpoints. Ten seed-17 checkpoints were reused, including exact US-source continuations; 35 other cells were already completed before this packaging task.

| Source | Training trials | Entries | Trial exposures per joint model |
|---|---:|---:|---:|
| Uruguay | 727 | 26,855 | 4,362 |
| Arkansas | 62 | 1,611 | 4,278 |
| Mississippi | 25 | 874 | 3,450 |
| Missouri | 8 | 192 | 1,104 |
| Louisiana | 29 | 999 | 4,002 |

Equal updates do not equalize sample size, epoch count or exposure.

## Eight retrospectively selected comparators

| Key | Recorded implementation and weighting |
|---|---|
| Mean | Source recovery mean with each row weighted 1/(source trial size); one score per transfer. |
| MLP | Trial-weighted StandardScaler and target mean/SD; hidden layers (16,8), tanh, L-BFGS, alpha=0.01 × sum(1/trial size), max_iter=2000, tol=1e-6; trial-weighted fit; inverse target transform and clipping to [0,100]. |
| Extra trees | 150 estimators, min_samples_leaf=5, n_jobs=1; source row weights 1/trial size normalized to mean one; otherwise scikit-learn defaults. |
| Random forest | Same forest settings and source weighting as Extra Trees. |
| HGB squared | squared_error, max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20, early_stopping=False; same normalized trial weights. |
| TabM | Compact TabM: 16 members, two blocks of width 64, dropout=0.1; trial-weighted feature/target scaling and MSE; batches of 32 whole trials; 138 AdamW updates, lr=0.002, weight_decay=0.0003, gradient norm clip=1. Member outputs are averaged inside this single model. |
| RealMLP | RealMLP-TD with n_epochs=256, batch_size=256, val_fraction=0, n_cv=1, n_refit=0, n_threads=1, CPU; source rows receive the library's ordinary row weighting. |
| xRFM | One tree; CPU, n_threads=1, max_leaf_size=1024, split AGOP subset_size=1024, tuning_metric=mae, refill_size=0. GroupShuffleSplit reserves ceil(20% of source trials), by seed; feature and target scaling use fit rows only with ordinary row weighting. Validation receives source-only trials. |

All stochastic comparators use the same three seed labels. Forests and HGB use native two-column inputs without StandardScaler. Recent methods receive float32 target features and clip inverse-transformed predictions to [0,100]. xRFM's source validation and unequal budgets/weights are method-specific differences, not controlled equality of compute. Optional libraries are imported only by explicit fitting commands.

`requirements-joint.txt` records the versions observed in the local joint environment (the archived Torch build was 2.5.1+cu121, used on CPU). `requirements-benchmarks.txt` records the supplied benchmark environment; its older scikit-learn methods were documented with Python 3.12.16. The public scorer needs none of these packages. Dependency installation and fresh numerical equivalence of future fits were not tested in this zero-compute preparation.
