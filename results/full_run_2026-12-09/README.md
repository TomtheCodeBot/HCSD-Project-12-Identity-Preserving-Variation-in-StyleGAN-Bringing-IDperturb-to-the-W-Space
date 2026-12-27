# Full run, 9 Dec 2026 (complete)

- Setup: `RUN_MODE='full'`, 100 anchors x 10 variants, 31 conditions, 31,000 images, Colab T4, 39.8 min main loop.
- Threshold: tau = 0.388 at FMR 1e-3 from 124,750 impostor pairs (500 calibration identities, seeds from 100000). No seeds rejected; no detection failures in any condition.
- Eq. 6 bound among the anchors' W offsets: mean 0.846 (range 0.792 to 0.894).
- Recognizer: InsightFace `buffalo_l` (SCRFD detection + ArcFace R50 `w600k_r50`).

Files: `summary.csv` (one row per condition, with 95% bootstrap CIs over anchors and the verification metrics
`gen_cos`, `imp_cos`, `EER`, `FNMR_at_tau`, `FMR_at_tau`, `FDR`), `w_ang_vs_w_gauss.csv` (paired comparison),
`calibration.json`, `env.json`, `figs/` (plots, anchor grids, strength sweeps), `var_*.parquet` (per image),
`grp_*.parquet` (per anchor), `emb_*.npy` (per-image ArcFace embeddings, float16, row = anchor * 10 + variant).
The `var_*`, `grp_*` and `emb_*` files are not in the repository; those of the 11 Dec rerun are in Google Drive `hcsd_p12_full`.

Retained share / identity variation (1 - mean pairwise cosine) / intra-class LPIPS:

| c_min | Z_ang | W_ang | W_gauss | Wp_coarse | Wp_middle | Wp_fine |
|---|---|---|---|---|---|---|
| 0.95 | 0.986 / 0.382 / 0.224 | 1.000 / 0.092 / 0.048 | 1.000 / 0.091 / 0.048 | 1.000 / 0.028 / 0.024 | 1.000 / 0.044 / 0.014 | 1.000 / 0.028 / 0.012 |
| 0.85 | 0.782 / 0.605 / 0.327 | 1.000 / 0.201 / 0.098 | 1.000 / 0.195 / 0.096 | 1.000 / 0.058 / 0.050 | 1.000 / 0.096 / 0.032 | 1.000 / 0.068 / 0.030 |
| 0.7 | 0.543 / 0.719 / 0.382 | 0.987 / 0.334 / 0.152 | 1.000 / 0.308 / 0.142 | 0.998 / 0.097 / 0.078 | 1.000 / 0.166 / 0.053 | 1.000 / 0.114 / 0.052 |
| 0.55 | 0.353 / 0.804 / 0.425 | 0.903 / 0.438 / 0.192 | 0.994 / 0.387 / 0.177 | 0.995 / 0.132 / 0.102 | 0.998 / 0.226 / 0.070 | 1.000 / 0.155 / 0.071 |
| 0.4 | 0.275 / 0.835 / 0.440 | 0.791 / 0.515 / 0.223 | 0.982 / 0.453 / 0.207 | 0.994 / 0.153 / 0.118 | 0.988 / 0.276 / 0.084 | 1.000 / 0.189 / 0.087 |

`W_ang_safe`: 1.000 / 0.210 / 0.100.

This run replaces the incomplete 7 Dec run (progress log only, not in the repository); the shared numbers agree within 0.002
(GPU nondeterminism in synthesis and detection; seeds are identical).
