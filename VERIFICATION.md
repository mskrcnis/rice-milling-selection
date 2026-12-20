# Verification receipt

This preparation reused completed experiments. It started no training, performed no optimizer steps and ran no new inference.

- 45 unique joint source/configuration/seed cells: all receipts record 138 updates; ten reused cells were followed to their original checkpoints. Checkpoint hashes, initialization/order receipts, exposures and coefficients were checked. The earlier independent gate/optimizer-state audit remains in the private evidence.
- 180 joint saved forecast cells were joined to exact archive row/trial/year/yield support and rescored. Maximum MAE discrepancy from authoritative scores: 2.6645352591003757e-15 pp.
- 45 recent-method prediction archives, covering 180 transfers, passed original script-dependent digest, row-order and source-split checks. All 11,232 stored recent-method trial scores were reconstructed. Maximum seed-direction MAE discrepancy: 7.105427357601002e-15 pp.
- All 440 selected benchmark records were traced to the supplied original archives. The MLP seeds were selected by label; original five-seed combined values were not used. Older MLP/mean trial-score aggregation and tree seed-direction aggregation are weaker evidence levels than direct saved-prediction replay. Tree row forecasts are unavailable.
- The independent standard-library scorer reconstructed all 620 records and 220 averages. All 11 printed reference means matched within 1e-8 pp. All 16 reference output files matched byte-for-byte in a fresh export whose path contained spaces. Three offline tests passed, including rejection of duplicated support and the observed direction reversal.
- All 11 Python source files passed syntax checks. Core modules were imported without executing fits, model construction or prediction. Optional benchmark modules received syntax checks. The active objective and Gaussian helper function ASTs match the original implementation; inactive, unrelated objective branches were removed. No new numerical training or inference equivalence check is claimed.
- New public content passed scope/schema and disclosure scans. It contains only program-level aggregates, source hashes and code/docs. No source dataset, private archive, checkpoint, draft or row/trial identifier is included in this project.

Machine-readable receipts: `provenance/evidence_verification.json`, `provenance/public_verification.json`, `provenance/joint_fits.csv`, `provenance/source_archives.json`, and `reference/verification.json`. The anonymized score input SHA-256 is `49774d3b897ea4104d4d0dbe7711445e00c802a7c52e43a7a1a64e274f25f27b`.

The earlier studies and reproduction commands are preserved in [Git history](https://github.com/mskrcnis/rice-milling-selection/blob/a74a909eb9cf2d54f3d8a78d2953b096263fc743/README.md). Their fitting commands were not run for this project. Future training entry points are provided for researchers, with dependency/version and evidence limitations documented in `METHODS.md`.

The X0 project now occupies the repository root. The prior root files were removed in a normal descendant commit; their history remains intact. The root-layout verification replays saved aggregate tables only.
