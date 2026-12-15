# Monocular Depth Estimation — Swin-T + FPN decoder

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?logo=pytorch&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-blue)

Estimating a **per-pixel metric depth map from a single RGB image** on a
synthetic Unreal Engine dataset. The model pairs an ImageNet-pretrained
**Swin-T** encoder with a lightweight, purely convolutional **FPN decoder**.

**Result:** this project ranked **1st** in the university Deep Learning course challenge, on the hidden extended test set: **SSIM 0.7422 · RMSE 2.0066 m**, +0.062 SSIM over the runner-up.

---

## Highlights

- **Transformer encoder + lightweight CNN decoder.** The hierarchical Swin-T
  backbone supplies a native multi-scale feature pyramid; an FPN-style decoder
  reconstructs full-resolution depth with ~1/3 of the parameters of a hybrid
  attention decoder, at a cost of only **−0.007 SSIM** (documented ablation).
- **Metric-aligned objective.** The loss is weighted toward **SSIM** (the
  primary challenge metric), with a robust SmoothL1 term anchoring absolute
  metres.
- **Engineering driven by evidence, not habit.** Discriminated learning rates
  per encoder stage, scheduled unfreezing, gradient clipping added *after* a
  quantitative log analysis, and an augmentation pipeline where every transform
  was kept or dropped on measured impact (HFlip, ScaleCrop and ImageNet
  normalisation were all removed because they *hurt* on this domain).
- **Small-data regime.** ~4,000 synthetic training images — pretraining,
  regularisation and augmentation matter as much as the architecture.

---

## Architecture

<p align="center">
  <img src="./architecture_EN_expanded.png" alt="Swin-T encoder + FPN decoder — monocular depth estimation" width="100%">
</p>

The Swin-T encoder produces a feature pyramid (`c2…c5`, strides 4→32). The FPN
decoder normalises every scale to 256 channels with 1×1 lateral projections,
then climbs back up through three `UpFuse` stages, each fusing the upsampled
decoder tensor with the matching skip connection. A full-resolution refinement,
a 1×1 head and a `20·σ(·)` activation produce the metric depth map.

Swin-T requires input sizes divisible by 32, so the forward pass **reflect-pads
144→160**, runs the whole network at 160×256, and **crops back to 144×256
before the sigmoid** (padding rows never enter the loss or the metrics).

| Stage | Skip | Channels | Resolution (padded) |
| ----- | ---- | -------- | ------------------- |
| 0     | c2   | 96       | H/4  — 40×64 |
| 1     | c3   | 192      | H/8  — 20×32 |
| 2     | c4   | 384      | H/16 — 10×16 |
| 3     | c5   | 768      | H/32 — 5×8   |

**Block definitions (exactly as implemented in `model.py`):**

```
UpFuse    = bilinear upsample → concat(skip) → Conv1×1 (512→256) → ConvBlock
ConvBlock = [ Conv3×3 · BN · ReLU · Dropout(0.08) · Conv3×3 · BN · ReLU ]
Refine    = [ Conv3×3 · ReLU · Dropout(0.04) · Conv3×3 · ReLU ]      # no BatchNorm
Head      = Conv1×1 : 256 → 1
Output    = 20 · sigmoid(logit)                                     # depth ∈ (0, 20] m
```

`concat(skip)` is a genuine channel-wise concatenation (256 + 256 = 512),
projected back to 256 by the 1×1 convolution.

---

## Results

**Decoder ablation** (validation holdout, 40 images)

| Decoder                          | SSIM      | RMSE       | Decoder params |
| -------------------------------- | --------- | ---------- | -------------- |
| Hybrid (TransformerFusionBlock)  | 0.789     | 1.41 m     | ~10 M          |
| **CNN (delivered)**              | **0.781** | **1.41 m** | **~3–4 M**     |

The plain CNN decoder closes ~90 % of the gap to the hybrid at one-third of the
decoder parameter count — confirming that the dominant contribution comes from
the Swin-T encoder (~28 M params, ~85 % of the total) rather than decoder
complexity.

---

## Dataset

Synthetic indoor/outdoor scenes rendered with Unreal Engine.
RGB images 256 × 144 px; depth stored as `.npy`, range 0–20 m.

| Split | Samples |
| ----- | ------- |
| Train | 4,019   |
| Validation (holdout) | 40 |
| Test  | internal + extended (challenge) |

```
DepthEstimationUnreal/
├── rgb/   { train, val, test }/*.png
└── depth/ { train, val, test }/*.npy
```

---

## Project structure

```
.
├── main.py                       # entry point, argument parser
├── model.py                      # Swin-T encoder + FPN decoder
├── solver.py                     # training loop, evaluation, paired augmentations
├── dataset.py                    # DepthDataset (paired RGB/depth transforms)
├── utils.py                      # SSIM metric/loss, visualisation
├── architecture_EN_expanded.png  # architecture diagram (used in this README)
├── checkpoint/
│   └── depth_70.pth              # delivered model weights
├── related_papers/               # reference papers (PDF)
│   ├── Swin Transformer - Hierarchical Vision Transformer using Shifted Windows.pdf
│   ├── Feature Pyramid Networks for Object Detection.pdf
│   ├── Vision Transformers for Dense Prediction.pdf
│   └── Global local path networks for monocular depth estimation.pdf
└── README.md
```

Files are grouped as **source code** (`*.py`), **model artefacts**
(`checkpoint/`) and **documentation** (`architecture_EN_expanded.png`,
`related_papers/`). The dataset is not included in the repository (see
[Dataset](#dataset)).

---

## Requirements

```bash
pip install "torch>=2.0" "torchvision>=0.15" numpy matplotlib
```

---

## Training

**PyCharm / Windows** — set `--data_dir` in `main.py`, then:

```bash
python main.py --is_train True --max_epochs 75 --batch_size 32 --lr 0.001
```

**Colab** — switch the commented lines in `main.py` / `solver.py` (flat imports,
Drive `data_dir`, `num_workers=4`).

| Hyperparameter        | Value                                                   |
| --------------------- | ------------------------------------------------------- |
| Batch size            | 32                                                      |
| Max epochs            | 75                                                      |
| Decoder LR            | 1e-3                                                    |
| Encoder LR (stage1/2/3) | 5e-6 / 1e-5 / 2e-5                                     |
| stage0 LR (ep ≥ 40)   | 5e-7                                                    |
| Optimizer             | AdamW, weight_decay = 1e-2                               |
| LR scheduler          | ReduceLROnPlateau → MultiStepLR (final run) — see below |
| Gradient clipping     | max_norm = 1.0                                           |
| Input normalisation   | RGB / 255 → [0, 1]  (no ImageNet standardisation)       |

### Learning-rate schedule

Through most of development the schedule was **metric-driven**:
`ReduceLROnPlateau` (factor = 0.5, patience = 4, cooldown = 8) monitoring the
validation RMSE, so the learning rate adapted to the actual training curve.

For the final run the priority shifted to **exploiting the small dataset to the
fullest**: the validation holdout was shrunk to the minimum (40 images) so that
almost all of the labelled data could be returned to training. With so few
validation samples the RMSE signal became too noisy to detect plateaus
reliably, so the schedule was switched to a **deterministic**
`MultiStepLR([33, 47, 60], gamma = 0.5)` — the milestones taken from the epochs
where the learning-rate drops had consistently helped in the earlier runs
(which still used a large validation set).

In short: `ReduceLROnPlateau` while the validation signal was trustworthy, then
fixed milestones once it was traded away for more training data.

> **Reproducibility:** `solver.py` uses `ReduceLROnPlateau` by default. To
> reproduce the delivered checkpoint (final run), enable `MultiStepLR` by
> following the commented instructions in `solver.py` (use
> `self.scheduler.step()` with no argument in the fit loop).

---

## Pretrained weights

The delivered checkpoint (`depth_70.pth`, ~126 MB) is not stored in the
repository. Download it from the
[Releases page](https://github.com/francescopiancatelli/monocular-depth-estimation-/releases) and place it in
the `checkpoint/` folder:

```bash
curl -L -o checkpoint/depth_70.pth \
  https://github.com/francescopiancatelli/monocular-depth-estimation-/releases/download/v1.0/depth_70.pth
```

---

## Inference / test

```bash
python main.py --ckpt_file depth_70.pth      # delivered checkpoint (CNN decoder), loaded from ./checkpoint
```

> **Note:** argparse `type=bool` does not parse `False` from the CLI; switch
> train/test by editing the default of `--is_train` in `main.py`.

---

## Loss and metrics

|           | Formula                       | Weight |
| --------- | ----------------------------- | ------ |
| SmoothL1  | pixel-wise robust regression  | 0.25   |
| SSIM loss | 1 − SSIM (gaussian window 11) | 0.75   |

SSIM carries the dominant weight because it is the **primary challenge metric**
— the objective is aligned with what is evaluated. Evaluation metrics: **SSIM**
(primary, ↑) and **RMSE** (↓, also the scheduler signal in the plateau phase).

---

## Training strategy

- **Selective freezing.** `stage0` is frozen for epochs 1–39 (near-universal
  low-level features), then unfrozen at epoch 40 with `lr = 5e-7` via
  `add_param_group`, which preserves the AdamW momentum of the other groups.
  Measured gain: **+0.002 SSIM**.
- **Discriminated learning rates.** LR grows with encoder depth (deeper stages
  are more domain-specific and need more adaptation); the decoder, trained from
  scratch, uses a 200× larger LR.
- **Diagnosis-driven gradient clipping.** `max_norm = 1.0` was added after log
  analysis showed **15.6 % of batches with loss spikes > 0.35**.

---

## Augmentations

Geometric transforms are applied **identically** to RGB and depth; photometric
transforms touch RGB only (scene depth does not change with lighting).

| Transform                   | Config               | Note                           |
| --------------------------- | -------------------- | ------------------------------ |
| PairedRandomRotation        | ±4°, p = 0.4         | reflect-pad before rotate      |
| RGBRandomErasing            | p = 0.30, noise fill | **+0.012 SSIM — best single aug** |
| RGBRandomGamma              | γ ∈ (0.85, 1.15)     | photometric pool               |
| RGBRandomBrightnessContrast | ±0.04 / 0.9–1.1      | photometric pool               |
| RGBRandomChannelMultiply    | 0.90–1.10            | photometric pool               |
| RGBGaussianNoise            | σ ∈ (0, 0.02)        | photometric pool               |
| RGBGaussianBlur             | k = 3, σ ∈ (0.1, 1)  | photometric pool               |

Photometric transforms are applied to a sample singly (30 %) or in pairs
(50 %), and never all at once (20 % untouched).

**Removed on measured evidence:** HFlip (−0.008 SSIM — Unreal scenes are not
flip-symmetric), ScaleCrop (scheduler instability), ImageNet normalisation
(−0.04 SSIM — the whole pipeline is calibrated on the native [0, 1] range).

---

## References

| Paper | Role |
| ----- | ---- |
| Liu et al., *Swin Transformer*, ICCV 2021 — [arXiv:2103.14030](https://arxiv.org/abs/2103.14030) | Encoder backbone |
| Lin et al., *Feature Pyramid Networks*, CVPR 2017 — [arXiv:1612.03144](https://arxiv.org/abs/1612.03144) | Decoder structure |
| Ranftl et al., *DPT*, ICCV 2021 — [arXiv:2103.13413](https://arxiv.org/abs/2103.13413) | Transformer encoder + conv decoder paradigm |
| Kim et al., *GLPDepth*, 2022 — [arXiv:2201.07436](https://arxiv.org/abs/2201.07436) | Lightweight decoder design |
| Lee et al., *BTS*, 2019 — [arXiv:1907.10326](https://arxiv.org/abs/1907.10326) | FPN conv decoder for depth |

---

## Author

Developed by **Francesco Piancatelli** for the Deep Learning course
(MSc in Computer Engineering).

## License

Released under the MIT License — free to reuse with attribution.
