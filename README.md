# Identity-Preserving Variation in StyleGAN: Bringing IDperturb to the W Space

HCSD (Human-Centric Synthetic Data) student project 12, WS 2026/27.

**Research question.** Can angular perturbation inspired by IDperturb increase intra-class variation in
StyleGAN-generated faces while retaining identity, and how does it compare with Gaussian perturbation of the same
magnitude?

IDperturb (Boutros, Caldeira, Chettaoui, Damer, CVPR 2026;
[paper](https://openaccess.thecvf.com/content/CVPR2026/html/Boutros_IDperturb_Enhancing_Variation_in_Synthetic_Face_Generation_via_Angular_Perturbations_CVPR_2026_paper.html),
[code](https://github.com/fdbtrs/IDperturb)) samples identity embeddings from a spherical cap around the original:
`c ~ U(c_min, 1)`, `v' = c·v + sqrt(1 - c²)·n` with `n ⊥ v`. This project transfers that rule to StyleGAN2-ADA
latent spaces. **The transfer is exploratory**: W is neither an identity space nor unit-normalised, so rotating a W
offset is not equivalent to perturbing an identity embedding, and negative results are reported as such.

## Methods compared

| Method | Perturbation |
|---|---|
| `baseline` | none: anchor latent unchanged, only StyleGAN's per-layer noise resampled (stored with c_min = 1); the reference for every gain |
| `Z_ang` | IDperturb rule on z (norm kept), then mapping + truncation (ψ = 0.7) |
| `W_ang` | IDperturb rule on the centred offset d = w − w̄; norm rule: ‖d′‖ = ‖d‖ (pure rotation) |
| `W_gauss` | w + ‖Δ‖·ε, ε an isotropic unit direction, ‖Δ‖ matched per sample to the paired `W_ang` step |
| `Wp_coarse` / `Wp_middle` / `Wp_fine` | the same `W_ang` sample written only into W+ layers 0–3 / 4–7 / 8–17 |
| `W_ang_safe` | `W_ang` with c_min raised to the paper's Eq. 6 bound (half-angle to the nearest other anchor) |

Strength sweep: c_min ∈ {0.95, 0.85, 0.7, 0.55, 0.4}. `W_ang`, `W_gauss` and `Wp_*` share the same random draws,
so comparisons are paired.

**Evaluation** (InsightFace `buffalo_l`: SCRFD + ArcFace R50, `w600k_r50`): identity retention as cosine to the anchor and the
share above τ, calibrated at FMR 1e-3 on impostor pairs from 500 disjoint synthetic identities; intra-class
variation as 1 − mean pairwise cosine and pairwise LPIPS; inter-class separation as rank-1 against all anchors and
the margin to the nearest other anchor; 95% bootstrap CIs over anchors.

## Quick start (Google Colab)

1. Open `notebooks/HCSD_P12_IDperturb_StyleGAN.ipynb` in Colab and select a **T4 GPU** runtime.
2. Run the cells **one at a time** (Shift+Enter). The setup cell installs dependencies and downloads the FFHQ 1024
   checkpoint.
3. Keep `RUN_MODE = 'quick'` for a smoke test (main loop about 3 min). Check that cell 3 lists
   `CUDAExecutionProvider` and cell 5 prints `angular_perturb ok`.
4. Set `RUN_MODE = 'full'` (100 anchors, 31 conditions, about 41 min on a T4) and run cells 2–20 again.
5. Results go to Google Drive (`MyDrive/hcsd_p12_<mode>`, `USE_DRIVE = True`): approve the Drive prompt in the
   config cell. Colab deletes `/content` when it reclaims an idle runtime. The last cell also downloads a zip of the
   tables and figures.
6. Every generated image is kept (`SAVE_IMAGES = True`): the 512 px images that were measured, as JPEG, one zip per
   condition in `images/` (`<method>_<c_min>.zip` holding `a<anchor>_v<variant>.jpg`, plus `anchors.zip`). The full
   run needs about 2 to 3 GB of Drive space; set `SAVE_IMAGES = False` to skip it.

The notebook is generated from `tools/build_notebook.py`; edit that file and run `python tools/build_notebook.py`
rather than editing the `.ipynb` by hand.

## Results

Full run of 9 Dec 2026 (100 anchors x 10 variants, 31 conditions; all outputs in `results/full_run_2026-12-09/`,
including 95% bootstrap CIs, rank-1, margins, EER/FNMR/FDR, figures and grids). Values are retained share /
identity variation (1 − mean pairwise cosine among variants) / intra-class LPIPS, τ = 0.388.

| c_min | Z_ang | W_ang | W_gauss | Wp_coarse | Wp_middle | Wp_fine |
|---|---|---|---|---|---|---|
| 0.85 | .782 / .605 / .327 | 1.00 / .201 / .098 | 1.00 / .195 / .096 | 1.00 / .058 / .050 | 1.00 / .096 / .032 | 1.00 / .068 / .030 |
| 0.55 | .353 / .804 / .425 | .903 / .438 / .192 | .994 / .387 / .177 | .995 / .132 / .102 | .998 / .226 / .070 | 1.00 / .155 / .071 |
| 0.40 | .275 / .835 / .440 | .791 / .515 / .223 | .982 / .453 / .207 | .994 / .153 / .118 | .988 / .276 / .084 | 1.00 / .189 / .087 |

- Z-space rotation breaks identity quickly (rank-1 0.414 at c_min 0.4).
- In W, the angular rule does **not** beat Gaussian noise of the same step length: from c_min 0.7 on it loses identity
  faster (retained 0.791 [0.761, 0.822] vs 0.982 [0.972, 0.990] at c_min 0.4), and variants of different
  anchors become more alike (impostor mean 0.115 vs 0.045).
- W+ layer restriction keeps identity (≥ 98.8% retained); the middle layers give the most identity variation, the
  coarse layers the most perceptual variation among them.
- The Eq. 6 bound raises c_min to about 0.85 for these anchors and keeps 100% retention (identity variation 0.210).

**Images.** The 9 Dec run did not keep its images. The run was repeated on 11 Dec 2026 with `SAVE_IMAGES = True`:
all 31,000 variant images and the 100 anchors (32 zips, 1.94 GB, 512 px JPEG) are in Google Drive
`MyDrive/hcsd_p12_full/images`, next to that run's tables and figures. The repeat reproduces the table above to
within 0.001 in retained share (τ = 0.3877 against 0.3876; identity variation and LPIPS equal to four decimals).
The numbers reported here and in the report are those of the 9 Dec run.

**Baseline.** The 11 Dec rerun also adds the no-perturbation baseline (`results/full_run_2026-12-11/baseline.csv`):
retained 1.000, identity variation 0.082 [0.079, 0.085], LPIPS 0.051. All perturbed conditions use fixed noise, so
mild settings can lie below it (W+ groups at c_min 0.95: 0.03 to 0.04); `W_gauss` at c_min 0.4 reaches 0.453, 5.5
times the baseline, at 98.2% retained.

The rerun of the original IDperturb method (diffusion model) is in [`idperturb-original/`](idperturb-original/README.md). The
draft report covering both experiments is shared with the group directly.

A code walkthrough with figures is in [`docs/HCSD_P12_code_explainer.pdf`](docs/HCSD_P12_code_explainer.pdf).
Project plan, work packages and backlog: [`PROJECT_PLAN.md`](PROJECT_PLAN.md).

## Repository layout

```
data/        anchor dataset description (the files are on Google Drive)
notebooks/   stylegan_setup.ipynb: StyleGAN setup and anchor generation
             HCSD_P12_IDperturb_StyleGAN.ipynb: perturbation and evaluation (generated, outputs stripped)
tools/       build_notebook.py: single source of truth for the notebook
docs/        code explainer PDF and its generator
results/     curated summaries per run (raw parquet/embeddings/images are not committed)
idperturb-original/   rerun of the original IDperturb method: notebook, builder, results
```

**Anchor sets differ.** `stylegan_setup.ipynb` and the anchor set in `data/README.md` use truncation 1.0; the results above
use truncation 0.7 with the same seeds (0-99). The faces and W vectors differ, so results from the two sets must not be mixed
until the group settles on one.

## Data, models and ethics

- StyleGAN2-ADA code and the FFHQ checkpoint are fetched at runtime from NVIDIA and are covered by the NVIDIA Source
  Code License (non-commercial). InsightFace `buffalo_l` models are for non-commercial research use. None of these
  are redistributed here.
- All faces are synthetic. No real-person data is used, and no attempt is made to identify individuals.
- Synthetic images are not automatically free of privacy, copyright or licensing concerns (course guidelines).

## Citation

```bibtex
@inproceedings{boutros2026idperturb,
  title     = {IDperturb: Enhancing Variation in Synthetic Face Generation via Angular Perturbations},
  author    = {Boutros, Fadi and Caldeira, Eduarda and Chettaoui, Tahar and Damer, Naser},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages     = {40119--40129},
  year      = {2026}
}
```
