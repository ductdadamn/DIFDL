#!/usr/bin/env python3
"""Verification suite for Milestone 2 (BG-SRM and Vanilla SRM ablation).

Checks:
  1. Physics test: denormalization -> [0,255] clamping at +/-3, BG-SRM != Edge Detection,
     over-smoothing < -1.0, high-noise > +0.2, scale invariance across paper noise levels,
     Saturation Guard checks (1.0/254.5 keeps near-white 254 forged regions while zeroing
     clipped 0/255 vs 2.0/253.0), and safety on edge-case ocr_masks / all-0 / all-255 images.
  2. Zero-init bit-exact equivalence against ADCDNet.pth + exact SRM parameter counts
     (vanilla=993, bgsrm=1425, bgsrm+sat_guard=1425).
  3. 2-step fp16 AMP + activation checkpointing gradient flow test (all srm_branch params
     receive non-zero grads by step 2, 0 NaN/Inf, extract_forensic_maps shapes).
  4. Backward-compatibility checkpoint load test for existing Mốc 2b (sat_guard=False).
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

    # Saturation Guard physics comparison: (1.0, 254.5) vs (2.0, 253.0)
    rng_sat = np.random.default_rng(7)
    sat_np = np.full((128, 128, 1), 235.0, dtype=np.float32) + rng_sat.normal(0.0, 1.2, (128, 128, 1))
    sat_ocr = np.zeros((128, 128), dtype=np.uint8)
    sat_np[16:40, 16:48] = -20.0 + rng_sat.normal(0.0, 1.2, (24, 32, 1))  # clipped ink -> 0
    sat_ocr[16:40, 16:48] = 1
    sat_np[16:48, 80:112] = 270.0 + rng_sat.normal(0.0, 1.2, (32, 32, 1))  # blown-out paper -> 255
    sat_np[80:112, 16:48] = 235.0  # unsaturated AI over-smoothed patch
    sat_np[80:112, 80:112] = 254.0  # near-white LaMa-like over-smoothed patch (not clipped at 255!)
    sat_u8 = np.repeat(np.clip(np.rint(sat_np), 0, 255).astype(np.uint8), 3, axis=2)
    sat_img_t = img_totsr(Image.fromarray(sat_u8)).unsqueeze(0)
    sat_ocr_t = torch.from_numpy(sat_ocr)[None, None].long()

    b_sg_strict = SRMHighFreqBranch(mode="bgsrm", sat_guard=True, sat_low=1.0, sat_high=254.5).eval()
    _, dev_strict = b_sg_strict.extract_srm_features(sat_img_t, sat_ocr_t)
    ink_s = dev_strict[0, :, 22:34, 22:42].mean().item()
    blown_s = dev_strict[0, :, 22:42, 86:106].mean().item()
    smooth235_s = dev_strict[0, :, 86:106, 22:42].mean().item()
    smooth254_s = dev_strict[0, :, 86:106, 86:106].mean().item()
    bg_s = dev_strict[0, :, 56:72, 56:76].mean().item()
    assert abs(ink_s) < 0.15, f"[1.0/254.5] Clipped ink must be ~0, got {ink_s:.4f}"
    assert abs(blown_s) < 0.15, f"[1.0/254.5] Blown paper must be ~0, got {blown_s:.4f}"
    assert smooth235_s < -1.0, f"[1.0/254.5] Flat 235 AI patch must stay < -1.0, got {smooth235_s:.4f}"
    assert smooth254_s < -1.0, f"[1.0/254.5] Flat 254 LaMa patch must stay < -1.0, got {smooth254_s:.4f}"
    assert abs(bg_s) < 0.15, f"[1.0/254.5] Paper next to clipped areas must stay ~0, got {bg_s:.4f}"

    b_sg_253 = SRMHighFreqBranch(mode="bgsrm", sat_guard=True, sat_low=2.0, sat_high=253.0).eval()
    _, dev_253 = b_sg_253.extract_srm_features(sat_img_t, sat_ocr_t)
    smooth254_253 = dev_253[0, :, 86:106, 86:106].mean().item()
    assert abs(dev_253[0, :, 22:34, 22:42].mean().item()) < 0.15
    assert abs(dev_253[0, :, 22:42, 86:106].mean().item()) < 0.15
    assert dev_253[0, :, 86:106, 22:42].mean().item() < -1.0
    assert abs(smooth254_253) < 0.15, f"[2.0/253.0] Expected 254 patch masked out (~0), got {smooth254_253:.4f}"

    # All-0 and all-255 fully clipped images must remain finite and read 0.0
    for fill_val in (0, 255):
        flat_u8 = np.full((64, 64, 3), fill_val, dtype=np.uint8)
        flat_t = img_totsr(Image.fromarray(flat_u8)).unsqueeze(0)
        flat_ocr = torch.zeros((1, 1, 64, 64), dtype=torch.long)
        rt_f, bd_f = b_sg_strict.extract_srm_features(flat_t, flat_ocr)
        assert torch.isfinite(rt_f).all() and torch.isfinite(bd_f).all()
        assert bd_f.abs().max().item() == 0.0, f"Expected all-{fill_val} bg_dev==0.0, got {bd_f.abs().max().item()}"

    print(
        f"      PASS | res=[{res_trunc.min():.2f},{res_trunc.max():.2f}] | "
        f"bg={bg_mean:+.3f}, smooth={smooth_mean:+.3f}, noisy={noisy_mean:+.3f} | "
        f"sat_guard(1/254.5): ink={ink_s:+.3f}, blown={blown_s:+.3f}, smooth254={smooth254_s:+.3f} "
        f"(vs 2/253: {smooth254_253:+.3f})"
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

    expected_configs = [
        ("vanilla", False, 993),
        ("bgsrm", False, 1425),
        ("bgsrm", True, 1425),
    ]
    for mode, sg, exp_n in expected_configs:
        m = ADCDNetWithBGSRM(srm_mode=mode, sat_guard=sg).eval()
        miss, unexp = m.load_pretrained_adcdnet(str(ckpt_path))
        assert len(unexp) == 0
        srm_trainable = sum(p.numel() for p in m.srm_branch.parameters() if p.requires_grad)
        assert srm_trainable == exp_n, f"{mode}(sg={sg}): expected {exp_n} SRM params, got {srm_trainable}"
        with torch.no_grad():
            srm_logits = m(img, dct, qt, mask, ocr, is_train=False)[0]
        max_diff = (base_logits - srm_logits).abs().max().item()
        assert max_diff == 0.0, f"{mode}(sg={sg}): expected bit-exact 0.0 zero-init diff, got {max_diff}"
        print(
            f"      PASS | mode={mode:<7} sat_guard={str(sg):<5} | srm_params={srm_trainable} | "
            f"missing_keys={len(miss)} | max_diff={max_diff:.1e}"
        )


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

    for mode, sg in (("bgsrm", False), ("bgsrm", True), ("vanilla", False)):
        torch.manual_seed(42)
        model = ADCDNetWithBGSRM(srm_mode=mode, sat_guard=sg)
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
            f"      PASS | mode={mode:<7} sat_guard={str(sg):<5} | step2_min_grad={min(grad_seen.values()):.3e} | "
            f"|w_s|={scale_abs:.3e}, |w_b|={bias_abs:.3e}"
        )


def test_backward_compat_ckpt():
    legacy_ckpt = REPO_ROOT / "moc2_srm_20261206" / "exp_out" / "moc2_bgsrm_6040" / "ckpt" / "best.pth"
    if not legacy_ckpt.is_file():
        print("[4/4] Skipping backward-compat load (moc2_srm_20261206 checkpoint not present locally).")
        return
    print("[4/4] Verifying backward compatibility with existing Mốc 2b (sat_guard=False) checkpoint...")
    cfg.docres_ckpt_path = str(REPO_ROOT / "weights" / "docres.pkl")
    ck = torch.load(legacy_ckpt, map_location="cpu", weights_only=False)
    m = ADCDNetWithBGSRM(
        srm_mode=ck.get("srm_mode", "bgsrm"),
        trunc_threshold=ck.get("srm_trunc", 3.0),
        local_win=ck.get("srm_win", 9),
        sat_guard=ck.get("srm_sat_guard", False),
    ).eval()
    m.load_state_dict(ck["model"], strict=True)
    assert not m.sat_guard
    with torch.no_grad():
        logits = m(
            torch.randn(2, 3, 128, 128),
            torch.randint(0, 20, (2, 128, 128)),
            torch.randint(1, 64, (2, 8, 8)),
            torch.zeros(2, 1, 128, 128, dtype=torch.long),
            torch.zeros(2, 1, 128, 128, dtype=torch.long),
            is_train=False,
        )[0]
    assert torch.isfinite(logits).all()
    print(f"      PASS | strict=True loaded Mốc 2b ep={ck['epoch']} (sat_guard={m.sat_guard}) | logits={tuple(logits.shape)}")


def main():
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    test_physics()
    test_zero_init_equivalence()
    test_gradient_flow_amp()
    test_backward_compat_ckpt()
    print("ALL BG-SRM VERIFICATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
