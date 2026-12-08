"""Background-Guided Truncated SRM High-Frequency Branch (BG-SRM & Vanilla SRM ablation).

Separates high-frequency thermal paper/sensor grain noise from low-frequency paper tone (PPE)
and 8x8 block JPEG quantization artifacts (FPH). Prevents collapsing into edge detection via:
  1. ImageNet denormalization -> [0, 255] luma + SRM high-pass + strict [-3, +3] truncation.
  2. Background-guided local noise variance deviation referenced against pure paper (ocr_mask == 0).
  3. Zero-initialized residual feature modulation (1 + srm_scale) * feat + srm_bias.
  4. Optional Saturation Guard (sat_guard=True): pixels clipped at <= sat_low or >= sat_high carry
     no grain noise; windows with >= sat_frac_thresh clipped pixels get bg_dev=0 and are excluded
     from v_bg so clipped ink / blown-out paper do not mimic AI over-smoothing (-3.0).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _build_srm_kernels() -> torch.Tensor:
    """Return 3 classic 5x5 SRM high-pass filters shaped [3, 1, 5, 5]."""
    f1 = (
        np.array(
            [
                [0, 0, 0, 0, 0],
                [0, -1, 2, -1, 0],
                [0, 2, -4, 2, 0],
                [0, -1, 2, -1, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        / 4.0
    )
    f2 = (
        np.array(
            [
                [-1, 2, -2, 2, -1],
                [2, -6, 8, -6, 2],
                [-2, 8, -12, 8, -2],
                [2, -6, 8, -6, 2],
                [-1, 2, -2, 2, -1],
            ],
            dtype=np.float32,
        )
        / 12.0
    )
    f3 = (
        np.array(
            [
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
                [0, 1, -2, 1, 0],
                [0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0],
            ],
            dtype=np.float32,
        )
        / 2.0
    )
    kernels = np.stack([f1, f2, f3], axis=0)[:, None, :, :]
    return torch.from_numpy(kernels)


class SRMHighFreqBranch(nn.Module):
    """Fixed 3-kernel SRM extractor with optional background-guided variance normalization."""

    VALID_MODES = ("bgsrm", "vanilla")

    def __init__(
        self,
        mode: str = "bgsrm",
        out_channels: int = 96,
        trunc_threshold: float = 3.0,
        local_win: int = 9,
        hidden_channels: int = 16,
        eps: float = 1e-4,
        log_delta: float = 0.05,
        sat_guard: bool = False,
        sat_low: float = 1.0,
        sat_high: float = 254.5,
        sat_frac_thresh: float = 0.5,
    ):
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported srm_mode '{mode}', expected one of {self.VALID_MODES}")
        if local_win < 3 or local_win % 2 == 0:
            raise ValueError(f"local_win must be an odd integer >= 3, got {local_win}")

        self.mode = mode
        self.out_channels = int(out_channels)
        self.trunc_threshold = float(trunc_threshold)
        self.local_win = int(local_win)
        self.hidden_channels = int(hidden_channels)
        self.eps = float(eps)
        self.log_delta = float(log_delta)
        self.sat_guard = bool(sat_guard)
        self.sat_low = float(sat_low)
        self.sat_high = float(sat_high)
        self.sat_frac_thresh = float(sat_frac_thresh)

        # Match exact normalization in src/ds.py:227: mean=(0.485, 0.455, 0.406), std=(0.229, 0.224, 0.225)
        self.register_buffer(
            "img_mean",
            torch.tensor([0.485, 0.455, 0.406], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "img_std",
            torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "luma_weight",
            torch.tensor([0.299, 0.587, 0.114], dtype=torch.float32).view(1, 3, 1, 1),
        )
        self.register_buffer("srm_weight", _build_srm_kernels())

        in_ch = 6 if self.mode == "bgsrm" else 3
        self.res_net = nn.Sequential(
            nn.Conv2d(in_ch, self.hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, self.hidden_channels),
            nn.GELU(),
            nn.Conv2d(self.hidden_channels, 1, kernel_size=3, padding=1, bias=True),
        )
        self.srm_scale = nn.Conv2d(1, self.out_channels, kernel_size=1, bias=True)
        self.srm_bias = nn.Conv2d(1, self.out_channels, kernel_size=1, bias=True)
        nn.init.zeros_(self.srm_scale.weight)
        nn.init.zeros_(self.srm_scale.bias)
        nn.init.zeros_(self.srm_bias.weight)
        nn.init.zeros_(self.srm_bias.bias)

    @torch.no_grad()
    def _build_bg_mask(
        self,
        ocr_mask: torch.Tensor | None,
        v_loc: torch.Tensor,
        valid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Select clean background paper pixels while guarding against pad_collate borders & all-text crops."""
        bsz, _, h, w = v_loc.shape
        device = v_loc.device
        if ocr_mask is None:
            raw_bg = torch.ones((bsz, 1, h, w), dtype=torch.float32, device=device)
            text_f = torch.zeros((bsz, 1, h, w), dtype=torch.float32, device=device)
        else:
            ocr_f = ocr_mask.float()
            if ocr_f.dim() == 3:
                ocr_f = ocr_f.unsqueeze(1)
            if ocr_f.shape[-2:] != (h, w):
                ocr_f = F.interpolate(ocr_f, size=(h, w), mode="nearest")
            text_f = (ocr_f > 0).float()
            raw_bg = (ocr_f == 0).float()

        # Exclude 2px halo around text strokes where truncated edge residuals still leak slightly
        text_dilated = F.max_pool2d(text_f, kernel_size=5, stride=1, padding=2)
        eroded_bg = (text_dilated == 0).float()

        # Exclude zero-padded borders created by pad_collate (constant zero regions have v_loc == 0)
        non_pad = (v_loc.mean(dim=1, keepdim=True) > 1e-6).float()
        ones = torch.ones_like(raw_bg)

        if valid is None:
            m1 = eroded_bg * non_pad
            m2 = raw_bg * non_pad
            m3 = raw_bg
            c1 = m1.sum(dim=(2, 3), keepdim=True)
            c2 = m2.sum(dim=(2, 3), keepdim=True)
            c3 = m3.sum(dim=(2, 3), keepdim=True)
            return torch.where(
                c1 >= 64.0,
                m1,
                torch.where(c2 >= 16.0, m2, torch.where(c3 >= 1.0, m3, ones)),
            )

        m1 = eroded_bg * non_pad * valid
        m2 = raw_bg * non_pad * valid
        m3 = raw_bg * valid
        m4 = valid  # blown-out paper fallback: use every unsaturated pixel rather than clipped regions
        c1 = m1.sum(dim=(2, 3), keepdim=True)
        c2 = m2.sum(dim=(2, 3), keepdim=True)
        c3 = m3.sum(dim=(2, 3), keepdim=True)
        c4 = m4.sum(dim=(2, 3), keepdim=True)
        return torch.where(
            c1 >= 64.0,
            m1,
            torch.where(
                c2 >= 16.0,
                m2,
                torch.where(c3 >= 1.0, m3, torch.where(c4 >= 1.0, m4, ones)),
            ),
        )

    def extract_srm_features(
        self, img: torch.Tensor, ocr_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute denormalized truncated SRM residuals and optional background variance deviation in float32."""
        with torch.amp.autocast(device_type=img.device.type, enabled=False):
            rgb_255 = (img.float() * self.img_std + self.img_mean).clamp(0.0, 1.0) * 255.0
            gray_255 = (rgb_255 * self.luma_weight).sum(dim=1, keepdim=True)
            padded_gray = F.pad(gray_255, (2, 2, 2, 2), mode="reflect")
            res = F.conv2d(padded_gray, self.srm_weight, padding=0)
            res_trunc = torch.clamp(res, -self.trunc_threshold, self.trunc_threshold)

            if self.mode == "vanilla":
                return res_trunc, None

            pad = self.local_win // 2
            mu_loc = F.avg_pool2d(
                F.pad(res_trunc, (pad, pad, pad, pad), mode="reflect"),
                kernel_size=self.local_win,
                stride=1,
            )
            diff_sq = (res_trunc - mu_loc) ** 2
            v_loc = F.avg_pool2d(
                F.pad(diff_sq, (pad, pad, pad, pad), mode="reflect"),
                kernel_size=self.local_win,
                stride=1,
            ).clamp_min(0.0)

            valid = None
            if self.sat_guard:
                sat = ((gray_255 <= self.sat_low) | (gray_255 >= self.sat_high)).float()
                sat_frac = F.avg_pool2d(
                    F.pad(sat, (pad, pad, pad, pad), mode="reflect"),
                    kernel_size=self.local_win,
                    stride=1,
                )
                valid = (sat_frac < self.sat_frac_thresh).float()

            bg_mask = self._build_bg_mask(ocr_mask, v_loc, valid=valid)
            v_bg = (v_loc * bg_mask).sum(dim=(2, 3), keepdim=True) / bg_mask.sum(
                dim=(2, 3), keepdim=True
            ).clamp_min(1.0)

            sigma_loc = torch.sqrt(v_loc + self.eps)
            sigma_bg = torch.sqrt(v_bg + self.eps)
            bg_dev = torch.log((sigma_loc + self.log_delta) / (sigma_bg + self.log_delta)).clamp(
                -3.0, 3.0
            )
            if valid is not None:
                bg_dev = bg_dev * valid
            return res_trunc, bg_dev

    def forward(
        self,
        img: torch.Tensor,
        feat: torch.Tensor,
        ocr_mask: torch.Tensor | None = None,
        return_maps: bool = False,
    ):
        """Modulate decoder features with zero-init high-frequency residual scale & bias."""
        res_trunc, bg_dev = self.extract_srm_features(img, ocr_mask=ocr_mask)

        with torch.amp.autocast(device_type=img.device.type, enabled=False):
            if self.mode == "bgsrm":
                srm_in = torch.cat([res_trunc / self.trunc_threshold, bg_dev / 3.0], dim=1)
            else:
                srm_in = res_trunc / self.trunc_threshold

            srm_map = self.res_net(srm_in)
            scale = self.srm_scale(srm_map)
            bias = self.srm_bias(srm_map)
            feat_out = (feat.float() * (1.0 + scale) + bias).to(dtype=feat.dtype)

        if return_maps:
            return feat_out, {
                "srm_residuals": res_trunc,
                "bg_dev": bg_dev,
                "srm_map": srm_map,
            }
        return feat_out

    def modulation_stats(self) -> tuple[float, float]:
        """Return mean |weight| of zero-init modulation projections for training telemetry."""
        return (
            float(self.srm_scale.weight.detach().abs().mean().item()),
            float(self.srm_bias.weight.detach().abs().mean().item()),
        )
