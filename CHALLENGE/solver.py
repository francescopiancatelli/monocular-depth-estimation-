# solver.py
#
# ── LOSS ──────────────────────────────────────────────────────────────────────
# 0.25 * SmoothL1 + 0.75 * SSIM.
#
# ── OPTIMIZER ─────────────────────────────────────────────────────────────────
# AdamW, weight_decay=1e-2, different LRs per encoder stage:
#   stage0: frozen → unfrozen at ep40 with lr=5e-7
#   stage1=5e-6 | stage2=1e-5 | stage3=2e-5 | decoder=1e-3
# Deeper stages receive higher LRs
#
# ── SCHEDULER ─────────────────────────────────────────────────────────────────
# ReduceLROnPlateau(factor=0.5, patience=4, cooldown=8) on val RMSE.
# Minimum 12 epochs between steps (patience=4 + cooldown=8).
#
# ── GRADIENT CLIPPING ─────────────────────────────────────────────────────────
# Added in the final run after log analysis showed several  batches produced
# loss spikes > 0.35 (mean 0.258), with L1 peaks up to 2.1.
# max_norm=1.0: standard for Transformer-based models (as Swin-T).
#
# ── AUGMENTATIONS ─────────────────────────────────────────────────────────────
# HFlip removed: bad results
# ScaleCrop removed: bad results
# RandomErasing (p=0.30): best single augmentation, +0.012 SSIM.
# PairedRandomRotation (±4°, p=0.4): adds camera-tilt variance.
# Photometric (gamma, brightness/contrast, channel multiply, noise, blur):
#   applied singly (30%) or in pairs (50%), never to depth maps.

import os
import random

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import DataLoader
from torchvision.transforms.functional import InterpolationMode
from CHALLENGE.dataset import DepthDataset
from CHALLENGE.model   import DepthEstimator
from CHALLENGE.utils   import visualize_img, ssim


class Solver:

    def __init__(self, args):
        self.args   = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net    = DepthEstimator().to(self.device)

        if self.args.is_train:
            # ── Datasets ──────────────────────────────────────────────────────
            self.train_data = DepthDataset(
                data_dir=args.data_dir, train=DepthDataset.TRAIN,
                transform=self._make_train_transform(),
            )
            self.val_data = DepthDataset(
                data_dir=args.data_dir, train=DepthDataset.VAL,
                transform=None,
            )

            # ── Encoder: freeze stage0 ────────────────────────────────────────
            # stage0 (patch embedding + first Swin block) holds low-level
            # ImageNet features.
            # it is released at epoch 40 with a conservative lr to avoid convergence
            # issues.
            for p in self.net.encoder.stage0.parameters():
                p.requires_grad = False
            self._stage0_unfrozen = False

            # ── Optimizer ─────────────────────────────────────────────────────
            stage1_lr, stage2_lr, stage3_lr = 5e-6, 1e-5, 2e-5 
            decoder_lr, wd = 1e-3, 1e-2

            self.optim = torch.optim.AdamW([
                {"params": filter(lambda p: p.requires_grad,
                                  self.net.encoder.stage1.parameters()),
                 "lr": stage1_lr,  "weight_decay": wd},
                {"params": filter(lambda p: p.requires_grad,
                                  self.net.encoder.stage2.parameters()),
                 "lr": stage2_lr,  "weight_decay": wd},
                {"params": filter(lambda p: p.requires_grad,
                                  self.net.encoder.stage3.parameters()),
                 "lr": stage3_lr,  "weight_decay": wd},
                {"params": self.net.decoder.parameters(),
                 "lr": decoder_lr, "weight_decay": wd},
            ])

            # ReduceLROnPlateau driven by val RMSE (challenge metric).
            # cooldown=8 → minimum 12 epochs between steps.
            # [Colab final run] Replace with:
            #   self.scheduler = torch.optim.lr_scheduler.MultiStepLR(
            #       self.optim, milestones=[33, 47, 60], gamma=0.5)
            #   and call self.scheduler.step() (no argument) in the fit loop.
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optim, mode="min", factor=0.5, patience=4,
                threshold=1e-4, min_lr=1e-6, cooldown=8,
            )

            os.makedirs(args.ckpt_dir, exist_ok=True)

        else:
            self.test_set = DepthDataset(
                data_dir=self.args.data_dir, train=DepthDataset.TEST,
            )
            ckpt_path = os.path.join(self.args.ckpt_dir, self.args.ckpt_file)
            self.net.load_state_dict(
                torch.load(ckpt_path, map_location=self.device))


    def _make_train_transform(self):
        """Build the training augmentation pipeline."""
        RGB_CLAMP = (0.0, 1.0)

        photo_pool = [
            RGBRandomGamma(gamma_range=(0.85, 1.15), p=1.0, clamp=RGB_CLAMP),
            RGBRandomBrightnessContrast(brightness_delta=(-0.04, 0.04),
                                        contrast=(0.90, 1.10),
                                        p=1.0, clamp=RGB_CLAMP),
            RGBRandomChannelMultiply(mul_range=(0.90, 1.10), p=1.0,
                                     clamp=RGB_CLAMP),
            RGBGaussianNoise(sigma=(0.0, 0.02), p=1.0, clamp=RGB_CLAMP),
            RGBGaussianBlur(kernel_size=3, sigma=(0.1, 1.0), p=1.0),
        ]

        class _Identity:
            def __call__(self, rgb, depth):
                return rgb, depth

        return PairedCompose([
            # Small-angle rotation: adds camera-tilt variance absent in the
            # dataset. Reflect-padding avoids black borders in depth maps.
            PairedRandomRotation(angle=4, p=0.4),
            # Photometric: 20% no-op | 30% single | 50% two in sequence.
            PairedOneOf(
                [_Identity(),
                 PairedOneOf(photo_pool),
                 PairedRandomN(photo_pool, n=2)],
                p=[0.20, 0.30, 0.50],
            ),
            # Best single augmentation: +0.012 SSIM vs no augmentation.
            # mode='random' fills the erased patch with uniform noise [0,1],
            # more regularising than zero-filling.
            RGBRandomErasing(p=0.30, scale=(0.02, 0.06), ratio=(0.3, 3.3),
                             mode="random", clamp=RGB_CLAMP),
        ])

    # ──────────────────────────────────────────────────────────────────────────
    # Training loop
    # ──────────────────────────────────────────────────────────────────────────

    def fit(self):
        args = self.args

        # num_workers=0: required on Windows.
        # Colab: set num_workers=2 or 4 for faster loading.
        train_loader = DataLoader(
            self.train_data, batch_size=args.batch_size,
            num_workers=0, shuffle=True, drop_last=True,
        )

        for epoch in range(args.max_epochs):

            # Unfreeze stage0 at epoch 40 with lr=5e-7 (1/10 of stage1).
            # By epoch 40 the scheduler has already stepped 1-2 times and
            # val loss has stabilised — safe to let stage0 adapt.
            if epoch + 1 == 40 and not self._stage0_unfrozen:
                stage0_lr = 5e-7
                for p in self.net.encoder.stage0.parameters():
                    p.requires_grad = True
                self.optim.add_param_group(
                    {"params": self.net.encoder.stage0.parameters(),
                     "lr": stage0_lr, "weight_decay": 1e-2})
                self._stage0_unfrozen = True
                print(f"[Epoch {epoch+1}] stage0 unfrozen — lr={stage0_lr:.2e}")

            self.net.train()
            running = running_l1 = running_ssim = 0.0

            for i, (images, depth) in enumerate(train_loader):
                images = images.to(self.device)
                depth  = depth.to(self.device)

                output    = self.net(images)
                l1_term   = F.smooth_l1_loss(output, depth)
                ssim_term = 1.0 - ssim(output, depth)
                loss      = 0.25 * l1_term + 0.75 * ssim_term

                self.optim.zero_grad()
                loss.backward()
                # Gradient clipping: cuts anomalous spikes without affecting
                # normal gradient steps. max_norm=1.0 is standard for
                # Transformer-based models (Swin-T), effective also with CNN decoder.
                torch.nn.utils.clip_grad_norm_(
                    self.net.parameters(), max_norm=1.0)
                self.optim.step()

                running      += loss.item()
                running_l1   += l1_term.item()
                running_ssim += ssim_term.item()

                if (i + 1) % 10 == 0:
                    print(f"Epoch [{epoch+1}/{args.max_epochs}] "
                          f"Batch [{i+1}/{len(train_loader)}] "
                          f"Loss: {loss.item():.6f} | "
                          f"L1: {l1_term.item():.6f} | "
                          f"SSIM_loss: {ssim_term.item():.6f}")

            if (epoch + 1) % args.evaluate_every == 0:
                n = len(train_loader)
                print(f"Epoch [{epoch+1}] "
                      f"Loss: {running/n:.6f} | "
                      f"L1_raw: {running_l1/n:.6f} | "
                      f"L1_weighted: {0.25*running_l1/n:.6f} | "
                      f"SSIM_loss_raw: {running_ssim/n:.6f} | "
                      f"SSIM_loss_weighted: {0.75*running_ssim/n:.6f}")

                self.evaluate(DepthDataset.TRAIN)
                val_rmse, _ = self.evaluate(DepthDataset.VAL)

                self.scheduler.step(val_rmse)
                print(f"Scheduler metric (val RMSE): {val_rmse:.6f} | "
                      f"best seen: {self.scheduler.best:.6f} | "
                      f"bad_epochs: {self.scheduler.num_bad_epochs}/"
                      f"{self.scheduler.patience} | "
                      f"cooldown: {self.scheduler.cooldown_counter}/"
                      f"{self.scheduler.cooldown}")

                labels = (["stage1", "stage2", "stage3", "decoder"]
                          + (["stage0"] if self._stage0_unfrozen else []))
                lrs    = [pg["lr"] for pg in self.optim.param_groups]
                print("Current LRs: " + ", ".join(
                    f"{labels[i]}={lrs[i]:.8f}" for i in range(len(lrs))))

                self.save(args.ckpt_dir, args.ckpt_name, epoch + 1)

    # ──────────────────────────────────────────────────────────────────────────
    # Evaluate / test / save
    # ──────────────────────────────────────────────────────────────────────────

    def evaluate(self, split):
        args = self.args
        if split == DepthDataset.TRAIN:
            dataset, suffix = self.train_data, "TRAIN"
        elif split == DepthDataset.VAL:
            dataset, suffix = self.val_data, "VALIDATION"
        else:
            raise ValueError("Invalid split value")

        # num_workers=0: Windows constraint (see fit()).
        # Colab: num_workers=4.
        loader = DataLoader(dataset, batch_size=args.batch_size,
                            num_workers=0, shuffle=False, drop_last=False)

        self.net.eval()
        ssim_acc = rmse_acc = l1_acc = 0.0

        with torch.no_grad():
            for i, (images, depth) in enumerate(loader):
                output = self.net(images.to(self.device))
                depth  = depth.to(self.device)
                ssim_acc += ssim(output, depth).item()
                rmse_acc += torch.sqrt(F.mse_loss(output, depth)).item()
                l1_acc   += F.smooth_l1_loss(output, depth).item()
                if i % args.visualize_every == 0:
                    visualize_img(images[0].cpu(), depth[0].cpu(),
                                  output[0].cpu().detach(), suffix=suffix)

        n = len(loader)
        rmse, ssim_val, l1_val = rmse_acc/n, ssim_acc/n, l1_acc/n

        print(f"RMSE on {suffix} : {rmse}")
        print(f"SSIM on {suffix} : {ssim_val}")
        if suffix == "VALIDATION":
            print(f"L1 on {suffix} : {l1_val}")

        return rmse, l1_val

    def save(self, ckpt_dir, ckpt_name, global_step):
        save_path = os.path.join(ckpt_dir, f"{ckpt_name}_{global_step}.pth")
        torch.save(self.net.state_dict(), save_path)

    def test(self):
        loader = DataLoader(self.test_set, batch_size=self.args.batch_size,
                            num_workers=0, shuffle=False, drop_last=False)

        self.net.eval()
        ssim_acc = rmse_acc = 0.0

        with torch.no_grad():
            for i, (images, depth) in enumerate(loader):
                output = self.net(images.to(self.device))
                depth  = depth.to(self.device)
                ssim_acc += ssim(output, depth).item()
                rmse_acc += torch.sqrt(F.mse_loss(output, depth)).item()
                if i % self.args.visualize_every == 0:
                    visualize_img(images[0].cpu(), depth[0].cpu(),
                                  output[0].cpu().detach(), suffix="TEST")

        print(f"RMSE on TEST : {rmse_acc / len(loader)}")
        print(f"SSIM on TEST: {ssim_acc  / len(loader)}")


# ==============================================================================
# TRANSFORMATIONS
# All transforms operate on paired (rgb, depth) tensors.
# Photometric transforms modify RGB only; depth is always passed through.
# RGB is assumed to be in [0, 1] before any augmentation is applied.
# ==============================================================================

class PairedCompose:
    """Apply a sequence of paired transforms in order."""
    def __init__(self, transforms):
        self.transforms = list(transforms)

    def __call__(self, rgb, depth):
        for t in self.transforms:
            rgb, depth = t(rgb, depth)
        return rgb, depth


class PairedOneOf:
    """Pick one transform at random from a list, with optional weights."""
    def __init__(self, transforms, p=None):
        self.transforms = list(transforms)
        self.p = p

    def __call__(self, rgb, depth):
        t = (random.choices(self.transforms, weights=self.p, k=1)[0]
             if self.p is not None else random.choice(self.transforms))
        return t(rgb, depth)


class PairedRandomN:
    """Apply n randomly sampled transforms from the pool (no replacement)."""
    def __init__(self, transforms, n=2, replace=False):
        self.transforms = list(transforms)
        self.n, self.replace = n, replace

    def __call__(self, rgb, depth):
        k      = min(self.n, len(self.transforms))
        chosen = (random.choices(self.transforms, k=k) if self.replace
                  else random.sample(self.transforms, k=k))
        for t in chosen:
            rgb, depth = t(rgb, depth)
        return rgb, depth


class PairedRandomRotation:
    """
    Small-angle paired rotation applied identically to RGB and depth.

    Reflect-padding (8% of the longer side ≈ 20 px for ±4° on 256 px)
    prevents black borders that would corrupt depth supervision. A
    centre-crop after rotation restores the original resolution (144×256).
    """
    def __init__(self, angle: float = 4.0, p: float = 0.4):
        self.angle, self.p = angle, p

    def __call__(self, rgb, depth):
        if random.random() >= self.p:
            return rgb, depth
        angle    = random.uniform(-self.angle, self.angle)
        _, H, W  = rgb.shape
        pad      = int(max(H, W) * 0.08)
        rgb_p    = TF.pad(rgb,   [pad]*4, padding_mode="reflect")
        depth_p  = TF.pad(depth, [pad]*4, padding_mode="reflect")
        rgb_r    = TF.rotate(rgb_p,   angle, InterpolationMode.BILINEAR)
        depth_r  = TF.rotate(depth_p, angle, InterpolationMode.BILINEAR)
        _, Hp, Wp = rgb_r.shape
        top, left = (Hp - H) // 2, (Wp - W) // 2
        return (TF.crop(rgb_r,   top, left, H, W),
                TF.crop(depth_r, top, left, H, W))


# ── Photometric augmentations (RGB only) ──────────────────────────────────────

class RGBRandomGamma:
    def __init__(self, gamma_range=(0.85, 1.15), p=0.5, clamp=None, eps=1e-6):
        self.g_lo, self.g_hi = gamma_range
        self.p, self.clamp, self.eps = p, clamp, eps

    def __call__(self, rgb, depth):
        if random.random() >= self.p:
            return rgb, depth
        rgb = torch.clamp(rgb, min=self.eps) ** random.uniform(self.g_lo, self.g_hi)
        if self.clamp:
            rgb = rgb.clamp(*self.clamp)
        return rgb, depth


class RGBRandomBrightnessContrast:
    def __init__(self, brightness_delta=(-0.05, 0.05),
                 contrast=(0.90, 1.10), p=0.5, clamp=None):
        self.b_lo, self.b_hi = brightness_delta
        self.c_lo, self.c_hi = contrast
        self.p, self.clamp = p, clamp

    def __call__(self, rgb, depth):
        if random.random() >= self.p:
            return rgb, depth
        mean = rgb.mean(dim=(1, 2), keepdim=True)
        rgb  = (rgb - mean) * random.uniform(self.c_lo, self.c_hi) + mean
        rgb  = rgb + random.uniform(self.b_lo, self.b_hi)
        if self.clamp:
            rgb = rgb.clamp(*self.clamp)
        return rgb, depth


class RGBRandomChannelMultiply:
    def __init__(self, mul_range=(0.9, 1.1), p=0.5, clamp=None):
        self.lo, self.hi = mul_range
        self.p, self.clamp = p, clamp

    def __call__(self, rgb, depth):
        if random.random() >= self.p:
            return rgb, depth
        m   = torch.empty(3, 1, 1, device=rgb.device,
                          dtype=rgb.dtype).uniform_(self.lo, self.hi)
        rgb = rgb * m
        if self.clamp:
            rgb = rgb.clamp(*self.clamp)
        return rgb, depth


class RGBGaussianNoise:
    def __init__(self, sigma=(0.0, 0.02), p=0.5, clamp=None):
        self.sigma, self.p, self.clamp = sigma, p, clamp

    def __call__(self, rgb, depth):
        if random.random() >= self.p:
            return rgb, depth
        rgb = rgb + torch.randn_like(rgb) * random.uniform(*self.sigma)
        if self.clamp:
            rgb = rgb.clamp(*self.clamp)
        return rgb, depth


class RGBGaussianBlur:
    def __init__(self, kernel_size=3, sigma=(0.1, 1.0), p=0.3):
        self.kernel_size, self.sigma, self.p = kernel_size, sigma, p

    def __call__(self, rgb, depth):
        if random.random() >= self.p:
            return rgb, depth
        s = random.uniform(*self.sigma)
        return TF.gaussian_blur(rgb, [self.kernel_size]*2, [s, s]), depth


class RGBRandomErasing:
    """
    Random Erasing (CutOut) on RGB only — depth is never modified.
    mode='random': fills the patch with uniform noise in [0, 1].
    Best single augmentation: +0.012 SSIM vs no augmentation at p=0.30.
    """
    def __init__(self, p=0.30, scale=(0.02, 0.06), ratio=(0.3, 3.3),
                 mode="random", clamp=(0.0, 1.0)):
        self.p, self.scale, self.ratio = p, scale, ratio
        self.mode, self.clamp = mode, clamp

    def __call__(self, rgb, depth):
        if random.random() >= self.p:
            return rgb, depth
        _, H, W = rgb.shape
        area    = H * W
        for _ in range(10):
            target = random.uniform(*self.scale) * area
            ar     = random.uniform(*self.ratio)
            h, w   = int(round((target * ar)**0.5)), int(round((target / ar)**0.5))
            if 0 < h < H and 0 < w < W:
                top, left = random.randint(0, H-h), random.randint(0, W-w)
                fill = (torch.rand(rgb.shape[0], h, w, device=rgb.device,
                                   dtype=rgb.dtype)
                        if self.mode != "zeros" else torch.zeros(
                            rgb.shape[0], h, w, device=rgb.device,
                            dtype=rgb.dtype))
                rgb[:, top:top+h, left:left+w] = fill
                if self.clamp:
                    rgb = rgb.clamp(*self.clamp)
                return rgb, depth
        return rgb, depth
