# IDperturb, original method (HCSD P12)

`HCSD_P12_IDperturb_original.ipynb` runs the official IDperturb sampler ([fdbtrs/IDperturb](https://github.com/fdbtrs/IDperturb) @ `e236a4f`) with the released CASIA-WebFace LDM (UIFace weights) and evaluates the generated faces with ArcFace R50 and LPIPS.

- Generated from `build_notebook.py`: edit that, then `python build_notebook.py`.
- Colab, T4, run cells one at a time. `RUN_MODE='quick'` (8 ids x 8 images x 4 conditions) first, then `'full'` (100 x 20 x 7).
- `USE_DRIVE=True` writes every identity's samples to Drive as soon as it is generated; rerunning the generation cell resumes.

## Deviations from the official repo

The released code does not run as published; the notebook makes two minimal fixes and otherwise uses the repo's code (the two perturbation functions are executed verbatim from `sample.py`):

1. `configs/model/unet_cond_ca_cpd25_uncond20.yaml` contains `unconditioned_probability`, which `ConditionalUNet` does not accept (training-only). The key is dropped.
2. `SpatialEmbeddingCrossAttentionBlock.forward` returns `(x, self_attn_map, cross_attn_map)`, but the UNet blocks expect `x`. The block is wrapped to return `x`.

Lightning/Hydra (multi-GPU orchestration in `sample.py`) are not used; `utils/helpers.py`'s `pytorch_lightning` import is stubbed. Each identity's batch uses a fixed initial noise and fixed perturbation draws shared across conditions (paired comparison); the official script uses unseeded per-device noise.

## Finding before any image is generated

With the official default config (`min_cos=0.4`, `safe_min_cos=True`), Eq. 6 raises c_min to about 0.80 for every one of the 10k reference identities (5-95%: 0.794-0.806). The effective cap is therefore arccos 0.80 = 37 degrees, not arccos 0.4 = 66 degrees.

## Full-run results (Colab T4, 100 ids x 20 images x 7 conditions, 2026-12-09)

Outputs in `results_full/` (`SUMMARY.csv` with bootstrap CIs, `threshold.json`, `generation_log.txt`, `figs/`); samples stay in Drive `MyDrive/hcsd_p12_idperturb_full`. tau = 0.208 (FMR 1e-3 on 1.98M baseline impostor pairs).

| condition | eff c_min | gen cos | EER | FNMR@tau | FDR | retention cos | retained | intra LPIPS |
|---|---|---|---|---|---|---|---|---|
| baseline | 1.00 | 0.681 | 0.1% | 0.1% | 31.7 | 0.813 | 100% | 0.354 |
| cmin0.9 | 0.90 | 0.598 | 0.3% | 0.5% | 22.0 | 0.773 | 100% | 0.379 |
| cmin0.7 | 0.70 | 0.430 | 2.4% | 7.7% | 7.2 | 0.647 | 99.0% | 0.429 |
| cmin0.55 | 0.55 | 0.325 | 6.6% | 26.7% | 3.4 | 0.557 | 95.3% | 0.458 |
| cmin0.4 | 0.40 | 0.242 | 13.7% | 49.8% | 1.8 | 0.475 | 85.4% | 0.482 |
| cmin0.4_safe (official default) | 0.80 | 0.514 | 0.9% | 2.1% | 13.0 | 0.712 | 99.8% | 0.404 |
| noise | 0.00 | 0.013 | 50.2% | 99.8% | 0.0 | 0.025 | 0.2% | 0.557 |

Monotone trade-off: lowering c_min buys intra-class variation (LPIPS +0.03 to +0.13) at the cost of identity separability. The official default lands between cmin0.9 and cmin0.7 because Eq. 6 makes it effectively c_min 0.80. Below 0.7 the identity starts to drift (in the same-noise grids, identity 0 turns into a man in one column at cmin0.55/0.4). The noise option destroys identity completely.

**Agreement with the paper.** The paper's Table 1 reports direct measurements for the same model (ElasticFace R100, 10k x 50 images). Its mean genuine similarity is 0.670 / 0.580 / 0.412 / 0.228 for no perturbation / lb 0.9 / 0.7 / 0.4; ours is 0.681 / 0.598 / 0.430 / 0.242. Our official-default condition (0.514) matches the paper's lb 0.8 row (0.494), not its lb 0.4 row, so the paper's lb values behave like fixed lower bounds without Eq. 6.

The full write-up (concept, benchmark, findings, and the StyleGAN transfer) is in the draft report, shared with the group directly.

## Not reproduced

Training an FR model on the generated data (the paper's main LFW/AgeDB/CFP/IJB results).
