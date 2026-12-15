# model.py
#
# Architecture: Swin-T encoder + FPN decoder.
# Encoder produces multi-scale features at H/4 … H/32.
# Decoder fuses them bottom-up through three UpFuse stages (bilinear upsample →
# skip concatenation → Conv1×1 projection → ConvBlock), followed by a Conv3×3
# refinement at full resolution and a 1×1 head.


import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# ==============================================================================
# ENCODER
# ==============================================================================

class SwinTEncoder(nn.Module):
    """
    Swin-T backbone split into four individually accessible stages.
    stage0 is frozen at training start and released at epoch 40.

        stage0 → c2:  96 ch @ H/4  × W/4
        stage1 → c3: 192 ch @ H/8  × W/8
        stage2 → c4: 384 ch @ H/16 × W/16
        stage3 → c5: 768 ch @ H/32 × W/32
    """
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.Swin_T_Weights.IMAGENET1K_V1 if pretrained else None
        swin = models.swin_t(weights=weights)
        self.stage0 = nn.Sequential(swin.features[0], swin.features[1])
        self.stage1 = nn.Sequential(swin.features[2], swin.features[3])
        self.stage2 = nn.Sequential(swin.features[4], swin.features[5])
        self.stage3 = nn.Sequential(swin.features[6], swin.features[7])

    @staticmethod
    def _bhwc_to_bchw(x):
        return x.permute(0, 3, 1, 2).contiguous()

    def forward(self, x):
        x  = self.stage0(x);  c2 = self._bhwc_to_bchw(x)
        x  = self.stage1(x);  c3 = self._bhwc_to_bchw(x)
        x  = self.stage2(x);  c4 = self._bhwc_to_bchw(x)
        x  = self.stage3(x);  c5 = self._bhwc_to_bchw(x)
        return {"c2": c2, "c3": c3, "c4": c4, "c5": c5}


# ==============================================================================
# DECODER BUILDING BLOCKS
# ==============================================================================

class ConvBlock(nn.Module):
    """Double Conv3×3 with BatchNorm, ReLU and Dropout2d."""
    def __init__(self, in_ch, out_ch, p_drop=0.08):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p_drop),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UpFuse(nn.Module):
    """
    Bilinear upsample → concat skip → Conv1×1 projection → ConvBlock.
    """
    def __init__(self, x_ch, skip_ch, out_ch, p_drop=0.08):
        super().__init__()
        self.proj = nn.Conv2d(x_ch + skip_ch, out_ch, 1, bias=False)
        self.conv = ConvBlock(out_ch, out_ch, p_drop=p_drop)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:],
                          mode="bilinear", align_corners=False)
        return self.conv(self.proj(torch.cat([x, skip], dim=1)))


# ==============================================================================
# DECODER
# ==============================================================================

class DepthDecoder(nn.Module):
    """
    FPN decoder — Conv3×3 at every upsampling stage.

    Lateral 1×1 projections normalise encoder channels to dec_ch=256.
    Pipeline:
        c5 (H/32) → lateral proj → x5
        UpFuse(x5, c4) → H/16
        UpFuse(x,  c3) → H/8
        UpFuse(x,  c2) → H/4
        bilinear upsample → full resolution
        Conv3×3 refine → 1×1 head → raw depth logit
    """
    def __init__(self, dec_ch=256, p_drop=0.08):
        super().__init__()
        self.c5r = nn.Conv2d(768, dec_ch, 1)
        self.c4r = nn.Conv2d(384, dec_ch, 1)
        self.c3r = nn.Conv2d(192, dec_ch, 1)
        self.c2r = nn.Conv2d(96,  dec_ch, 1)

        self.up4 = UpFuse(dec_ch, dec_ch, dec_ch, p_drop=p_drop)
        self.up3 = UpFuse(dec_ch, dec_ch, dec_ch, p_drop=p_drop)
        self.up2 = UpFuse(dec_ch, dec_ch, dec_ch, p_drop=p_drop)

        self.refine = nn.Sequential(
            nn.Conv2d(dec_ch, dec_ch, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p_drop / 2),
            nn.Conv2d(dec_ch, dec_ch, 3, padding=1),
            nn.ReLU(inplace=True),
        )
        self.head = nn.Conv2d(dec_ch, 1, 1)

    def forward(self, feats, out_size):
        c2, c3, c4, c5 = feats["c2"], feats["c3"], feats["c4"], feats["c5"]
        x = self.up4(self.c5r(c5), self.c4r(c4))
        x = self.up3(x,            self.c3r(c3))
        x = self.up2(x,            self.c2r(c2))
        x = F.interpolate(x, size=out_size, mode="bilinear", align_corners=False)
        return self.head(self.refine(x))


# ==============================================================================
# FULL MODEL
# ==============================================================================

class DepthEstimator(nn.Module):
    """
    End-to-end monocular depth estimator

    Input : (B, 3, H, W) RGB in [0, 1].
    Output: (B, 1, H, W) depth in [0, max_depth] metres.
    """
    def __init__(self, max_depth=20.0, pretrained_encoder=True):
        super().__init__()
        self.max_depth = float(max_depth)
        self.encoder   = SwinTEncoder(pretrained=pretrained_encoder)
        self.decoder   = DepthDecoder(dec_ch=256, p_drop=0.08)

    @staticmethod
    def _pad_to_multiple(size, multiple=32):
        return (multiple - size % multiple) % multiple

    def forward(self, x):
        orig_h, orig_w = x.shape[-2], x.shape[-1]
        pad_h = self._pad_to_multiple(orig_h)
        pad_w = self._pad_to_multiple(orig_w)
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        padded_h, padded_w = x.shape[-2], x.shape[-1]
        raw = self.decoder(self.encoder(x), out_size=(padded_h, padded_w))
        raw = raw[..., :orig_h, :orig_w]
        return self.max_depth * torch.sigmoid(raw)


# ==============================================================================
# QUICK TEST
# ==============================================================================
if __name__ == "__main__":
    model = DepthEstimator(max_depth=20.0, pretrained_encoder=False)
    x = torch.randn(2, 3, 144, 256)
    y = model(x)
    print("Input :", x.shape, "→ Output:", y.shape)
    total = sum(p.numel() for p in model.parameters()) / 1e6
    enc   = sum(p.numel() for p in model.encoder.parameters()) / 1e6
    dec   = sum(p.numel() for p in model.decoder.parameters()) / 1e6
    print(f"Encoder: {enc:.1f}M  |  Decoder: {dec:.1f}M  |  Total: {total:.1f}M")
