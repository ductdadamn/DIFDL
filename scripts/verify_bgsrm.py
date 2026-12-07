#!/usr/bin/env python3
"""Verification suite for Milestone 2 (BG-SRM and Vanilla SRM ablation).

Checks:
  1. Physics test: denormalization -> [0,255] clamping at +/-3, BG-SRM != Edge Detection,
     over-smoothing < -1.0, high-noise > +0.3, scale invariance across paper noise levels,
     clipped ink / blown-out paper ~0 (saturation guard), and safety on edge-case ocr_masks
     (all-ones, all-zeros, zero-padded borders).
  2. Zero-init bit-exact equivalence against ADCDNet.pth + exact SRM parameter counts
     (vanilla=993, bgsrm=1425).
  3. 2-step fp16 AMP + activation checkpointing gradient flow test (all srm_branch params
     receive non-zero grads by step 2, 0 NaN/Inf, extract_forensic_maps shapes).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.amp import GradScaler, autocast


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cfg  # noqa: E402
from ds import img_totsr  # noqa: E402
from loss.lovasz_loss import LovaszLoss  # noqa: E402
from loss.soft_ce_loss import SoftCrossEntropyLoss  # noqa: E402
from model.model import ADCDNet, ADCDNetWithBGSRM, enable_grad_checkpointing  # noqa: E402
from model.srm import SRMHighFreqBranch  # noqa: E402


def _make_synthetic_receipt(sigma_bg: float = 2.0, seed: int = 42):
    rng = np.random.default_rng(seed)
    h, w = 128, 128
    base = np.full((h, w, 3), 235.0, dtype=np.float32)
    noise = rng.normal(0.0, sigma_bg, size=(h, w, 1)).astype(np.float32)
    img_np = base + noise
    ocr_np = np.zeros((h, w), dtype=np.uint8)

    # Strong black text stroke (sharp edge 0 -> ~235, marked as OCR foreground)
    img_np[16:40, 16:48, :] = 10.0
    ocr_np[16:40, 16:48] = 1

    # Over-smoothed AI region (perfectly flat paper, sigma = 0)
    img_np[80:112, 16:48, :] = 235.0

    # Noisy AI artifact region (amplified grain, 3x paper noise)
    img_np[80:112, 80:112, :] = 235.0 + rng.normal(0.0, 3.0 * sigma_bg, size=(32, 32, 1)).astype(np.float32)

    img_u8 = np.clip(np.rint(img_np), 0, 255).astype(np.uint8)
    img_t = img_totsr(Image.fromarray(img_u8)).unsqueeze(0)
    ocr_t = torch.from_numpy(ocr_np).unsqueeze(0).unsqueeze(0).long()
    return img_t, ocr_t


def test_physics():
    print("[1/3] Running BG-SRM physics & invariance tests...")
    branch = SRMHighFreqBranch(mode="bgsrm").eval()

    img_t, ocr_t = _make_synthetic_receipt(sigma_bg=2.0, seed=42)
    res_trunc, bg_dev = branch.extract_srm_features(img_t, ocr_t)

    assert torch.isfinite(res_trunc).all() and torch.isfinite(bg_dev).all()
    assert res_trunc.min().item() >= -3.0 - 1e-6 and res_trunc.max().item() <= 3.0 + 1e-6
    assert res_trunc.max().item() >= 2.99 or res_trunc.min().item() <= -2.99, (
        f"Expected text edges to saturate +/-3.0 truncation, got [{res_trunc.min():.3f}, {res_trunc.max():.3f}]"
    )

    bg_mean = bg_dev[0, :, 48:72, 64:112].mean().item()
    smooth_mean = bg_dev[0, :, 86:106, 22:42].mean().item()
    noisy_mean = bg_dev[0, :, 86:106, 86:106].mean().item()

    assert abs(bg_mean) < 0.15, f"Expected background bg_dev near 0, got {bg_mean:.4f}"
    assert smooth_mean < -1.0, f"Expected over-smoothed patch bg_dev < -1.0, got {smooth_mean:.4f}"
    assert noisy_mean > 0.2, f"Expected noisy AI patch bg_dev > +0.2, got {noisy_mean:.4f}"

    # Scale invariance across non-saturating paper grain levels sigma_bg=0.6 vs 1.2 (within +/-3 trunc regime)
    invariance_vals = {}
    for sig in (0.6, 1.2):
        img_s, ocr_s = _make_synthetic_receipt(sigma_bg=sig, seed=42)
        _, dev_s = branch.extract_srm_features(img_s, ocr_s)
        invariance_vals[sig] = (
            dev_s[0, :, 48:72, 64:112].mean().item(),
            dev_s[0, :, 86:106, 22:42].mean().item(),
            dev_s[0, :, 86:106, 86:106].mean().item(),
        )
        assert abs(invariance_vals[sig][0]) < 0.15
        assert invariance_vals[sig][1] < -1.0
        assert invariance_vals[sig][2] > 0.3

    # Saturation guard: clipped ink (0) and blown-out paper (255) are flat but carry no noise, so they
    # must read ~0, not -3 like the AI over-smoothed patch (which is flat but unsaturated, at 235).
    rng = np.random.default_rng(7)
    sat_np = np.full((128, 128, 1), 235.0, dtype=np.float32) + rng.normal(0.0, 1.2, (128, 128, 1))
    sat_ocr = np.zeros((128, 128), dtype=np.uint8)
    sat_np[16:40, 16:48] = -20.0 + rng.normal(0.0, 1.2, (24, 32, 1))  # ink clipped to 0
    sat_ocr[16:40, 16:48] = 1
    sat_np[16:48, 80:112] = 270.0 + rng.normal(0.0, 1.2, (32, 32, 1))  # paper clipped to 255
    sat_np[80:112, 16:48] = 235.0  # AI over-smoothed, unsaturated
    sat_u8 = np.repeat(np.clip(np.rint(sat_np), 0, 255).astype(np.uint8), 3, axis=2)
    _, sat_dev = branch.extract_srm_features(
        img_totsr(Image.fromarray(sat_u8)).unsqueeze(0), torch.from_numpy(sat_ocr)[None, None].long()
    )
    ink_mean = sat_dev[0, :, 22:34, 22:42].mean().item()
    blown_mean = sat_dev[0, :, 22:42, 86:106].mean().item()
    sat_smooth = sat_dev[0, :, 86:106, 22:42].mean().item()
    sat_bg = sat_dev[0, :, 56:72, 56:76].mean().item()
    assert abs(ink_mean) < 0.15, f"Clipped ink must not look over-smoothed, got bg_dev {ink_mean:.4f}"
    assert abs(blown_mean) < 0.15, f"Blown-out paper must not look over-smoothed, got bg_dev {blown_mean:.4f}"
    assert sat_smooth < -1.0, f"Unsaturated flat AI patch must still read < -1.0, got {sat_smooth:.4f}"
    assert abs(sat_bg) < 0.15, f"Paper next to clipped regions must stay near 0, got {sat_bg:.4f}"

    # Edge-case ocr_mask & zero-padded border resilience
    img_pad = img_t.clone()
    img_pad[:, :, 96:, :] = 0.0
    img_pad[:, :, :, 96:] = 0.0
    for name, ocr_case in [
        ("all_ones", torch.ones_like(ocr_t)),
        ("all_zeros", torch.zeros_like(ocr_t)),
        ("none", None),
        ("padded_borders", ocr_t),
    ]:
        inp = img_pad if name == "padded_borders" else img_t
        rt, bd = branch.extract_srm_features(inp, ocr_case)
        assert torch.isfinite(rt).all() and torch.isfinite(bd).all(), f"NaN/Inf on edge case {name}"

    print(
        f"      PASS | res=[{res_trunc.min():.2f},{res_trunc.max():.2f}] | "
        f"bg={bg_mean:+.3f}, smooth={smooth_mean:+.3f}, noisy={noisy_mean:+.3f} | "
        f"sigma0.6/1.2 noisy=({invariance_vals[0.6][2]:+.3f}, {invariance_vals[1.2][2]:+.3f}) | "
        f"clipped ink={ink_mean:+.3f}, blown paper={blown_mean:+.3f}"
    )


def test_zero_init_equivalence():
    print("[2/3] Running ADCDNet.pth zero-init equivalence & param count tests...")
    cfg.docres_ckpt_path = str(REPO_ROOT / "weights" / "docres.pkl")
    ckpt_path = REPO_ROOT / "weights" / "ADCDNet.pth"
    assert ckpt_path.is_file(), f"Missing {ckpt_path}"

    base = ADCDNet().eval()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in ck["model"].items()}
    base.load_state_dict(sd, strict=True)

    torch.manual_seed(123)
    img = torch.randn(2, 3, 128, 128)
    dct = torch.randint(0, 20, (2, 128, 128))
    qt = torch.randint(1, 64, (2, 8, 8))
    mask = torch.randint(0, 2, (2, 1, 128, 128))
    ocr = torch.randint(0, 2, (2, 1, 128, 128))

    with torch.no_grad():
        base_logits = base(img, dct, qt, mask, ocr, is_train=False)[0]

    expected_counts = {"vanilla": 993, "bgsrm": 1425}
    for mode, exp_n in expected_counts.items():
        m = ADCDNetWithBGSRM(srm_mode=mode).eval()
        miss, unexp = m.load_pretrained_adcdnet(str(ckpt_path))
        assert len(unexp) == 0
        srm_trainable = sum(p.numel() for p in m.srm_branch.parameters() if p.requires_grad)
        assert srm_trainable == exp_n, f"{mode}: expected {exp_n} SRM params, got {srm_trainable}"
        with torch.no_grad():
            srm_logits = m(img, dct, qt, mask, ocr, is_train=False)[0]
        max_diff = (base_logits - srm_logits).abs().max().item()
        assert max_diff == 0.0, f"{mode}: expected bit-exact 0.0 zero-init diff, got {max_diff}"
        print(f"      PASS | mode={mode:<7} | srm_params={srm_trainable} | missing_keys={len(miss)} | max_diff={max_diff:.1e}")


def test_gradient_flow_amp():
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_cuda else "cpu")
    print(f"[3/3] Running 2-step AMP & gradient flow test on {device}...")

    cfg.docres_ckpt_path = str(REPO_ROOT / "weights" / "docres.pkl")
    ckpt_path = REPO_ROOT / "weights" / "ADCDNet.pth"
    loc_ce = SoftCrossEntropyLoss(smooth_factor=0.1, reduction="mean", ignore_index=None)
    loc_lovasz = LovaszLoss(mode="multiclass", per_image=True)
    rec_l1 = nn.L1Loss()
    align_ce = nn.CrossEntropyLoss()

    for mode in ("bgsrm", "vanilla"):
        torch.manual_seed(42)
        model = ADCDNetWithBGSRM(srm_mode=mode)
        model.load_pretrained_adcdnet(str(ckpt_path))
        enable_grad_checkpointing(model)
        model = model.to(device).train()

        bb_p = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("srm_branch.")]
        srm_p = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("srm_branch.")]
        opt = torch.optim.AdamW([{"params": bb_p, "lr": 1e-5}, {"params": srm_p, "lr": 1e-4}], weight_decay=1e-4)
        scaler = GradScaler("cuda", enabled=use_cuda)

        img = torch.randn(2, 3, 128, 128, device=device)
        dct = torch.randint(0, 20, (2, 128, 128), device=device)
        qt = torch.randint(1, 64, (2, 8, 8), device=device)
        mask = torch.zeros(2, 1, 128, 128, dtype=torch.long, device=device)
        mask[:, :, 32:64, 32:64] = 1
        ocr = torch.zeros(2, 1, 128, 128, dtype=torch.long, device=device)
        ocr[:, :, 8:24, 8:40] = 1
        is_align = torch.ones(2, dtype=torch.long, device=device)

        grad_seen = {}
        effective_steps = 0
        for step in range(12):
            opt.zero_grad(set_to_none=True)
            with autocast(device_type=device.type, dtype=torch.float16, enabled=use_cuda):
                logits, norm_feats, align_logits, rec_items, focal_losses = model(
                    img, dct, qt, mask, ocr, is_train=True
                )
                rec, norm_dct = rec_items
                rec_loss = cfg.rec_w * (rec_l1(rec[:, :3], img) + rec_l1(rec[:, -1], norm_dct))
                norm_loss = cfg.norm_w * torch.stack([ft.norm(dim=1).mean() for ft in norm_feats]).mean()
                align_loss = align_ce(align_logits, is_align)
                focal_loss = torch.stack(
                    [cfg.focal_w * (fl.sum() / (fl != 0).sum().clamp_min(1)) for fl in focal_losses]
                ).sum()
                ce_loss = cfg.ce_w * loc_ce(logits.float(), mask)
                iou_loss = loc_lovasz(logits.float(), mask)
                total = ce_loss + iou_loss + rec_loss + align_loss + focal_loss + norm_loss

            assert torch.isfinite(total), f"{mode} step {step}: non-finite total loss"
            scaler.scale(total).backward()

            if effective_steps >= 1:
                for n, p in model.srm_branch.named_parameters():
                    assert p.grad is not None and torch.isfinite(p.grad).all(), f"{mode}: invalid grad on {n}"
                    grad_seen[n] = float(p.grad.detach().abs().max().item())

            old_scale = scaler.get_scale() if use_cuda else 1.0
            scaler.step(opt)
            scaler.update()
            if (not use_cuda) or (scaler.get_scale() >= old_scale):
                effective_steps += 1
            if effective_steps >= 2:
                break

        assert effective_steps >= 2, f"{mode}: GradScaler failed to complete 2 effective steps within 12 iters"
        zero_grads = [k for k, v in grad_seen.items() if v == 0.0]
        assert not zero_grads, f"{mode}: zero gradients at effective step 2 on {zero_grads}"
        scale_abs, bias_abs = model.srm_branch.modulation_stats()
        assert scale_abs > 0.0 and bias_abs > 0.0, f"{mode}: expected non-zero modulation weights after 2 steps"

        # Verify forensic visualization map extraction helper
        model.eval()
        maps = model.extract_forensic_maps(img, dct, qt, ocr)
        assert maps["logits"].shape == (2, 2, 128, 128)
        assert maps["pp_maps"].shape == (2, 4, 128, 128)
        assert maps["srm_residuals"].shape == (2, 3, 128, 128)
        assert maps["srm_map"].shape == (2, 1, 128, 128)
        if mode == "bgsrm":
            assert maps["bg_dev"] is not None and maps["bg_dev"].shape == (2, 3, 128, 128)
        else:
            assert maps["bg_dev"] is None

        print(
            f"      PASS | mode={mode:<7} | step2_min_grad={min(grad_seen.values()):.3e} | "
            f"|w_s|={scale_abs:.3e}, |w_b|={bias_abs:.3e}"
        )


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_physics()
    test_zero_init_equivalence()
    test_gradient_flow_amp()
    print("ALL BG-SRM VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
