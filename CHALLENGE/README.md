# Monocular Depth Estimation — Deep Learning Challenge

Monocular depth estimation on a synthetic Unreal Engine dataset.  
**Encoder:** Swin-T (ImageNet pretrained) · **Decoder:** plain FPN (Conv3×3)

---

## Architecture

```
Input RGB (3 × 144 × 256)
        │
  ┌─────▼──────┐
  │  Swin-T    │  Encoder — 4 stages, pretrained on ImageNet
  │  Encoder   │  stage0 frozen → released at epoch 40
  └──┬──┬──┬──┘
     │  │  │  │   multi-scale features  c2 (96ch) … c5 (768ch)
     │  │  │  │
  ┌──▼──▼──▼──▼──┐
  │ Lateral 1×1  │  normalise all encoder channels → 256
  └──┬──┬──┬──┬──┘
     │  │  │  │   skip connections  x2 … x5
     │  │  │  │
  ┌──▼──▼──▼──▼──┐
  │  FPN Decoder  │  3 × UpFuse (bilinear↑ · cat · Conv1×1 · ConvBlock)
  │  (CNN only)   │  + Conv3×3 refine at full resolution
  └──────┬────────┘
         │
    Conv1×1 head → 20 × sigmoid(raw)
         │
  Depth map (1 × 144 × 256)  ∈ (0, 20] metres
```

Each **UpFuse** stage:

1. Bilinear upsample decoder tensor to skip resolution
2. Concatenate with lateral-projected skip (256 + 256 → 512ch)
3. Conv 1×1 projection → 256ch
4. ConvBlock (Conv3×3 · BN · ReLU · Dropout2d · Conv3×3)

---

## Dataset

Synthetic indoor/outdoor scenes rendered with Unreal Engine.  
Images: 256 × 144 px · RGB. Depth: `.npy` files, range 0–20 m.

```
DepthEstimationUnreal/
├── rgb/
│   ├── train/   *.png
│   ├── val/     *.png
│   └── test/    *.png
└── depth/
    ├── train/   *.npy
    ├── val/     *.npy
    └── test/    *.npy
```

---

## Project structure

```
CHALLENGE/
├── model.py       # Swin-T encoder + plain FPN decoder
├── solver.py      # training loop, evaluation, augmentations
├── dataset.py     # DepthDataset (paired transform support)
├── utils.py       # SSIM metric/loss, visualize_img
└── main.py        # argument parser, entry point
```

---

## Requirements

```
torch >= 2.0
torchvision >= 0.15
numpy
matplotlib
```

Install:

```bash
pip install torch torchvision numpy matplotlib
```

---

## Training

**PyCharm / Windows** — edit `--data_dir` in `main.py`, then:

```bash
python main.py --is_train True --max_epochs 75 --batch_size 32 --lr 0.001
```

**Colab** — in `main.py` and `solver.py` switch the commented lines:

```python
# from solver import Solver          # flat import
# data_dir = "/content/drive/..."    # Colab path
# num_workers = 4                    # Colab DataLoader
```

Key hyperparameters:

| Parameter           | Value                                                  |
| ------------------- | ------------------------------------------------------ |
| Batch size          | 32                                                     |
| Max epochs          | 75                                                     |
| Decoder LR          | 1e-3                                                   |
| Stage1/2/3 LR       | 5e-6 / 1e-5 / 2e-5                                     |
| stage0 LR (ep ≥ 40) | 5e-7                                                   |
| Scheduler           | ReduceLROnPlateau (factor=0.5, patience=4, cooldown=8) |
| Gradient clipping   | max_norm = 1.0                                         |

---

## Inference / test

Set `--is_train False` (default) and point to a checkpoint:

```bash
python main.py --ckpt_file depth_73.pth
```

> **Note:** `type=bool` in argparse does not parse `False` from CLI correctly.  
> Edit the default directly in `main.py` to switch between train and test mode.

---

## Loss and metrics

|           | Formula                      | Weight |
| --------- | ---------------------------- | ------ |
| SmoothL1  | pixel-wise robust regression | 0.25   |
| SSIM loss | 1 − SSIM (window=11)         | 0.75   |

Evaluation metrics: **SSIM** (primary, ↑) and **RMSE** (↓).

---

## Training strategy

- **Stage0 frozen** for epochs 1–39 (low-level ImageNet features, no domain shift).
- **Unfreeze stage0 at epoch 40** with lr = 5e-7 via `add_param_group` — preserves AdamW momentum of other groups. Gain: +0.002 SSIM.
- **Gradient clipping** (max_norm = 1.0) added after log analysis showed 15.6 % of batches with loss spikes > 0.35.

---

## Augmentations

Applied to RGB only; depth maps are never modified geometrically or photometrically.

| Transform                   | Config              | Note                          |
| --------------------------- | ------------------- | ----------------------------- |
| PairedRandomRotation        | ±4°, p=0.4          | reflect-pad before rotate     |
| RGBRandomErasing            | p=0.30, mode=random | +0.012 SSIM — best single aug |
| RGBRandomGamma              | (0.85, 1.15)        | photometric pool              |
| RGBRandomBrightnessContrast | ±0.04 / 0.9–1.1     | photometric pool              |
| RGBRandomChannelMultiply    | 0.90–1.10           | photometric pool              |
| RGBGaussianNoise            | σ ∈ (0, 0.02)       | photometric pool              |
| RGBGaussianBlur             | k=3, σ ∈ (0.1, 1.0) | photometric pool              |

Photometric transforms applied singly (30 %) or in pairs (50 %), never all at once.

Augmentations tested and **removed**: HFlip (−0.008 SSIM, scenes not flip-symmetric), ScaleCrop (scheduler instability).

---

## Results

| Model                    | Best SSIM | Best RMSE  | Notes               |
| ------------------------ | --------- | ---------- | ------------------- |
| Hybrid FPN (TFB decoder) | 0.788     | 1.41 m     | ~10M decoder params |
| **CNN FPN (this repo)**  | **0.781** | **1.41 m** | ~3M decoder params  |

The plain CNN decoder closes 90 % of the gap at one-third the decoder parameter count, confirming that the dominant contribution comes from the Swin-T encoder rather than the decoder complexity.

---

## References

| Paper                                                                                            | Role                                        |
| ------------------------------------------------------------------------------------------------ | ------------------------------------------- |
| Liu et al., _Swin Transformer_, ICCV 2021 — [arXiv:2103.14030](https://arxiv.org/abs/2103.14030) | Encoder backbone                            |
| Lin et al., _FPN_, CVPR 2017 — [arXiv:1612.03144](https://arxiv.org/abs/1612.03144)              | Decoder structure                           |
| Ranftl et al., _DPT_, ICCV 2021 — [arXiv:2103.13413](https://arxiv.org/abs/2103.13413)           | Transformer encoder + conv decoder paradigm |
| Kim et al., _GLPDepth_, 2022 — [arXiv:2201.07436](https://arxiv.org/abs/2201.07436)              | Lightweight decoder design                  |
| Lee et al., _BTS_, 2019 — [arXiv:1907.10326](https://arxiv.org/abs/1907.10326)                   | FPN conv decoder for depth                  |
