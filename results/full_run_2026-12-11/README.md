# Rerun of 11 Dec 2026: images saved, baseline added

Same notebook, seeds and protocol as `../full_run_2026-12-09` (Colab T4), run again with `SAVE_IMAGES = True` and one
extra condition. All outputs are in Google Drive `MyDrive/hcsd_p12_full` (account used for the Colab runs):
`summary.csv` (32 conditions), per-image tables, embeddings, figures, and `images/` with 33 zips of 512 px JPEGs
(31 perturbed conditions x 1,000, baseline x 1,000, 100 anchors: 32,100 images, about 2.0 GB).

Kept here:

- `baseline.csv`: the summary row of the new `baseline` condition (anchor latent unchanged, only StyleGAN's per-layer
  noise resampled, 100 anchors x 10 images). Retained share 1.000, identity variation 0.082 [0.079, 0.085], LPIPS
  0.051, rank-1 1.000, impostor mean 0.067.
- `calibration.json`: calibration of the session that produced the baseline row (tau = 0.3875).
- `anchor0_tiles/`: anchor 0 and its first three variants for every condition (256 px copies taken from the image
  archive) with `cos.csv`, their cosines to the anchor. Used for the strength figure of the project documentation.

The 31 perturbed conditions reproduce the 9 Dec summary to within 0.001 in retained share and 0.003 in rank-1;
identity variation, LPIPS and impostor mean agree to within 0.0001. tau varies in the fourth decimal between
sessions (0.3876, 0.3877, 0.3875), so the runs are not bit-identical. The report's numbers are those of the 9 Dec run.
