# Synthetic Anchor Dataset

## Overview

This dataset contains 100 synthetic anchor faces generated using pretrained StyleGAN2-ADA for Project 12 of the Human-Centric Synthetic Data course.

Each anchor includes its original image and corresponding latent vectors for subsequent identity-preserving perturbation experiments.

## Dataset Access

The dataset is privately shared with all project members via Google Drive. It can be accessed under **Shared with me**.

## Dataset Structure

```text
data/
└── anchors/
    ├── w_avg.npy
    ├── 0000/
    │   ├── image.png
    │   └── latents.npz
    ├── 0001/
    │   ├── image.png
    │   └── latents.npz
    ├── ...
    └── 0099/
        ├── image.png
        └── latents.npz
```

## Dataset Contents

- `image.png`: Original synthetic anchor face.
- `latents.npz`: Random seed, Z vector, W vector and layer-wise style vectors.
- `w_avg.npy`: Mean W latent vector for centered angular perturbation.

## Usage

1. Download the dataset from Google Drive.
2. Place the `anchors` folder inside the local `data/` directory.
3. Use the saved latent vectors for perturbation and the generated images for evaluation.

## Reproducibility

The generation pipeline is available in [stylegan_setup.ipynb](../notebooks/stylegan_setup.ipynb).

All team members should use the same anchor dataset for consistent and reproducible experiments.

The original dataset should remain unchanged. Perturbed variants and experimental results should be stored separately.
