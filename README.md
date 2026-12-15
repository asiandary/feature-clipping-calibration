# Feature Clipping for Uncertainty Calibration: a small replication

Paper lecture in the seminar **Applied Deep Learning** (Technische Hochschule Ingolstadt, Prof. Dr. Torsten Schön), topic *Model calibration and trustworthiness*.
Presented on 15 December 2026 by Anh Duc Nguyen.

**Paper:** Tao, L., Dong, M., & Xu, C. (2025). *Feature Clipping for Uncertainty Calibration.* Proceedings of the AAAI Conference on Artificial Intelligence, 39(19), 20841–20849. https://doi.org/10.1609/aaai.v39i19.34297

## Question

The paper claims that clipping the penultimate features at a threshold *c* is a better post-hoc fix for overconfidence than temperature scaling (TS). I tested this on a smaller model: a pretrained **ResNet-56 on CIFAR-10**.

## Repository structure

```
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── 01_feature_extraction.ipynb   # extract features h, logits z, labels, W, b
│   └── 02_demo.ipynb                 # TS vs. FC, live slider, 20 splits, TS + FC
├── data/
│   └── cifar10_resnet56_features.npz # output of notebook 01 (3 MB)
└── slides/
    ├── Feature_Clipping_Paper_Lecture.pptx
    └── Feature_Clipping_Paper_Lecture.pdf
```

## How to run

Both notebooks were run on **Google Colab**.

1. **`01_feature_extraction.ipynb`** (GPU recommended)
   - Downloads the official CIFAR-10 test set (10,000 images).
   - Loads the pretrained ResNet-56 from [`chenyaofo/pytorch-cifar-models`](https://github.com/chenyaofo/pytorch-cifar-models) via `torch.hub` (test accuracy 94.37 %).
   - Registers a forward hook on the last layer to capture the 64 penultimate features.
   - Saves `H` (features, 10000 × 64), `Z` (logits), `Y` (labels), `W`, `b` (last layer) to `cifar10_resnet56_features.npz`.
   - You can skip this notebook: the resulting file is already in `data/`.

2. **`02_demo.ipynb`** (CPU is enough)
   - Set `DRIVE_DIR` in the first cell to the folder that contains `cifar10_resnet56_features.npz`.
   - **Note on paths:** notebook 01 saves to `MyDrive/feature_clipping`; I later moved the folder to `MyDrive/Uni/feature_clipping`, which notebook 02 uses. Point both to the same folder.
   - Outside Colab, remove the `google.colab` import and set `DRIVE_DIR = "../data"`.

## Method

- **Split:** the 10,000 test images are randomly split into 5,000 validation and 5,000 test images (seed 0 for the main run).
- **Temperature scaling:** logits divided by *T*; grid search over *T* ∈ [0.5, 5.0] (step 0.01), lowest validation NLL.
- **Feature clipping:** features clipped to [−*c*, *c*] before the last layer; grid search over *c* ∈ [0.05, 7.0) (step 0.01), lowest validation NLL.
- **TS + FC:** a temperature fitted on the logits of the clipped features.
- **Metric:** ECE with 15 equal-width bins, as in the paper.
- **Robustness:** the whole procedure is repeated on 20 random validation/test splits (seeds 0–19, *c* grid step 0.02); FC vs. TS compared with a Wilcoxon signed-rank test.

## Results

**Main split (seed 0), test set:**

| Method | Parameter | ECE | Accuracy | NLL |
|---|---|---|---|---|
| Original | – | 3.43 % | 94.70 % | 0.233 |
| Temperature scaling | T = 1.76 | **0.81 %** | 94.70 % | 0.179 |
| Feature clipping | c = 1.33 | 1.25 % | 94.72 % | 0.188 |
| TS + FC | c = 1.33, T = 1.02 | 1.24 % | 94.72 % | 0.189 |

**20 random splits (mean ± std):**

| | Value |
|---|---|
| ECE original | 3.75 ± 0.18 % |
| ECE TS | **1.08 ± 0.16 %** |
| ECE FC | 1.26 ± 0.19 % |
| ECE TS + FC | 1.27 ± 0.19 % |
| FC better than TS | 2 of 20 splits (both by < 0.02 points) |
| Wilcoxon FC vs. TS | p ≈ 1.9 · 10⁻⁵ |

**Feature statistics** (all 640,000 values): min 0, max 6.68, mean 0.52, median 0.17, exactly zero 0.37 %, above *c* = 1.33: 13.7 %.

**Conclusion:** feature clipping clearly reduces overconfidence (3.75 → 1.26 %), but on this model it does **not** beat temperature scaling, alone or combined. This qualifies the paper's claim, which is based on single runs and other architectures.

**Limitations:** one model, one dataset; the 20 splits reuse the same 10,000 images and are therefore not fully independent; no distribution shift tested.

## Use of AI

Claude (Anthropic) was used to explain concepts, to draft the demo code step by step, and to draft and revise the slides, speaker script and figures. I ran all experiments myself and checked every reported number against the notebook outputs or the AAAI version of the paper.
