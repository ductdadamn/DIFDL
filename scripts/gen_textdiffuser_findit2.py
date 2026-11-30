#!/usr/bin/env python3
"""Generate TextDiffuser-2 Replacement samples (Unseen Test Set 2) on findit2/test.

Builds `data_synth/manifest_textdiffuser.jsonl` from `manifest_anytext.jsonl` (default: all
`op == "replacement"` rows on `findit2/test`, i.e. 175 samples — right in the 150-200 target
range, strictly unseen during training and sharing clean QA-verified crops/boxes).

Per entry (findit2/test only):
  - Crop the 512x512 window from pristine findit2/test
  - Run TextDiffuser-2 inpainting (`JingyeChen22/textdiffuser2-full-ft-inpainting`)
  - Soft-blend result back with ~3px Gaussian border:
        I_out = M_soft * I_AI + (1 - M_soft) * I_orig
  - GT mask = binary box mask (dilated by `mask_dilate`) BEFORE blurring
  - Outputs: data_synth/textdiffuser/test/{images,masks,pristine,raw}/<id>.png

Resumable; supports `--stop-at-hour 18` for the 00:00-18:00 server window.

Usage (inside textdiffuser2 conda env):
  python scripts/gen_textdiffuser_findit2.py --limit 5
  python scripts/gen_textdiffuser_findit2.py --stop-at-hour 18
  python scripts/gen_textdiffuser_findit2.py --backend dummy --limit 5   # CPU dry-run
"""

from __future__ import annotations

import argparse
import datetime
import json
import string
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from synth_common import (
    blend,
    boxes_to_mask,
    load_rgb,
    read_jsonl,
    resolve_findit2_root,
    sample_paths,
    save_mask,
    save_png,
    soft_blend_mask,
    to_crop_coords,
)

ROOT = Path(__file__).resolve().parents[1]
ALPHABET = string.digits + string.ascii_lowercase + string.ascii_uppercase + string.punctuation + " "


def build_or_load_manifest(
    source_manifest: Path,
    out_manifest: Path,
    include_insertion: bool = False,
    max_samples: int = 0,
) -> list[dict]:
    """Create `manifest_textdiffuser.jsonl` from `manifest_anytext.jsonl` if not yet created."""
    if out_manifest.is_file():
        entries = [e for e in read_jsonl(out_manifest) if e["gen"] == "textdiffuser"]
        if entries:
            return entries

    src_entries = [e for e in read_jsonl(source_manifest) if e.get("split") == "test"]
    if not include_insertion:
        src_entries = [e for e in src_entries if e.get("op", "replacement") == "replacement"]
    if max_samples > 0:
        src_entries = src_entries[:max_samples]

    td_entries = []
    for e in src_entries:
        rec = dict(e)
        orig_id = rec["id"]
        rec["pair_anytext_id"] = orig_id
        rec["gen"] = "textdiffuser"
        rec["id"] = orig_id.replace("anytext_", "td2_", 1) if orig_id.startswith("anytext_") else f"td2_{orig_id}"
        rec["seed"] = int(rec["seed"]) + 10000
        td_entries.append(rec)

    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    with open(out_manifest, "w", encoding="utf-8") as f:
        for rec in td_entries:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[TD2] Wrote {len(td_entries)} entries to {out_manifest}")
    return td_entries


def _build_td2_prompt(text: str, box: tuple[int, int, int, int], img_size: int = 512) -> str:
    """Format TextDiffuser-2 layout prompt with quantized [0..127] position tokens."""
    x1, y1, x2, y2 = box
    scale = 128.0 / float(img_size)
    qx1 = max(0, min(127, int(round(x1 * scale))))
    qy1 = max(0, min(127, int(round(y1 * scale))))
    qx2 = max(qx1 + 1, min(127, int(round(x2 * scale))))
    qy2 = max(qy1 + 1, min(127, int(round(y2 * scale))))
    # Keep printable ASCII characters supported by TextDiffuser-2 tokenizer
    clean = "".join(ch for ch in text if ch in ALPHABET).strip() or "0.00"
    char_tokens = " ".join(f"[{ch}]" if ch != " " else "[ ]" for ch in clean)
    return (
        f'a scanned thermal paper receipt with black printed text "{clean}" '
        f"l{qx1} t{qy1} r{qx2} b{qy2} {char_tokens}"
    )


def make_backend(args):
    if args.backend == "dummy":
        def run(crop_rgb, box, gt_mask, text, seed):
            out = crop_rgb.copy()
            x1, y1, x2, y2 = box
            out[y1:y2, x1:x2] = np.median(crop_rgb.reshape(-1, 3), axis=0).astype(np.uint8)
            im = Image.fromarray(out)
            ImageDraw.Draw(im).text((x1 + 2, y1), text, fill=(30, 30, 30), font=ImageFont.load_default())
            return np.array(im)

        return run

    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKL, DDPMScheduler, UNet2DConditionModel
    from transformers import CLIPTextModel, CLIPTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float32 if args.fp32 or device.type == "cpu" else torch.float16

    base_model = args.base_model
    td2_model = args.model
    print(f"[TD2] Loading tokenizer/text_encoder/vae from {base_model} and unet from {td2_model} ({weight_dtype})...")

    try:
        tokenizer = CLIPTokenizer.from_pretrained(td2_model, subfolder="tokenizer")
    except OSError:
        tokenizer = CLIPTokenizer.from_pretrained(base_model, subfolder="tokenizer")
        extra_tokens = (
            [f"l{i}" for i in range(128)]
            + [f"t{i}" for i in range(128)]
            + [f"r{i}" for i in range(128)]
            + [f"b{i}" for i in range(128)]
            + [f"[{ch}]" for ch in ALPHABET]
        )
        tokenizer.add_tokens(extra_tokens)

    try:
        text_encoder = CLIPTextModel.from_pretrained(td2_model, subfolder="text_encoder", torch_dtype=weight_dtype).to(device)
    except OSError:
        text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder", torch_dtype=weight_dtype).to(device)

    if len(tokenizer) != text_encoder.get_input_embeddings().weight.shape[0]:
        text_encoder.resize_token_embeddings(len(tokenizer))

    vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae", torch_dtype=weight_dtype).to(device)
    try:
        unet = UNet2DConditionModel.from_pretrained(td2_model, subfolder="unet", torch_dtype=weight_dtype).to(device)
    except OSError:
        unet = UNet2DConditionModel.from_pretrained(td2_model, torch_dtype=weight_dtype).to(device)
    scheduler = DDPMScheduler.from_pretrained(base_model, subfolder="scheduler")

    text_encoder.eval()
    vae.eval()
    unet.eval()

    @torch.no_grad()
    def run(crop_rgb: np.ndarray, box: tuple[int, int, int, int], gt_mask: np.ndarray, text: str, seed: int) -> np.ndarray:
        h, w = crop_rgb.shape[:2]
        prompt = _build_td2_prompt(text, box, img_size=w)

        # Encode conditional & unconditional prompts
        cond_in = tokenizer(prompt, padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
        uncond_in = tokenizer("", padding="max_length", max_length=tokenizer.model_max_length, truncation=True, return_tensors="pt")
        cond_emb = text_encoder(cond_in.input_ids.to(device))[0]
        uncond_emb = text_encoder(uncond_in.input_ids.to(device))[0]
        text_embeddings = torch.cat([uncond_emb, cond_emb], dim=0)

        # Prepare image & mask tensors: image in [-1, 1], mask in {0, 1}
        img_t = torch.from_numpy(crop_rgb).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=weight_dtype)
        img_t = img_t / 127.5 - 1.0
        mask_t = torch.from_numpy((gt_mask > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device=device, dtype=weight_dtype)
        masked_img_t = img_t * (1.0 - mask_t)

        # Encode masked image to VAE latent space (scale 0.18215)
        masked_latents = vae.encode(masked_img_t).latent_dist.sample() * vae.config.scaling_factor
        mask_latents = F.interpolate(mask_t, size=(h // 8, w // 8), mode="nearest")

        # Initial noise latents
        gen = torch.Generator(device=device).manual_seed(int(seed) % (2 ** 31))
        latents = torch.randn((1, 4, h // 8, w // 8), generator=gen, device=device, dtype=weight_dtype)

        scheduler.set_timesteps(args.steps, device=device)
        latents = latents * scheduler.init_noise_sigma

        in_channels = unet.config.in_channels
        for t in scheduler.timesteps:
            latent_model_input = torch.cat([latents] * 2)
            latent_model_input = scheduler.scale_model_input(latent_model_input, t)

            if in_channels == 9:
                mask_in = torch.cat([mask_latents] * 2)
                masked_in = torch.cat([masked_latents] * 2)
                unet_in = torch.cat([latent_model_input, mask_in, masked_in], dim=1)
            else:
                unet_in = latent_model_input

            noise_pred = unet(unet_in, t, encoder_hidden_states=text_embeddings).sample
            noise_uncond, noise_cond = noise_pred.chunk(2)
            noise_pred = noise_uncond + args.cfg_scale * (noise_cond - noise_uncond)
            latents = scheduler.step(noise_pred, t, latents).prev_sample

        # Decode back to RGB uint8
        decoded = vae.decode(latents / vae.config.scaling_factor).sample
        decoded = (decoded / 2.0 + 0.5).clamp(0.0, 1.0)
        ai = (decoded[0].permute(1, 2, 0).float().cpu().numpy() * 255.0).round().astype(np.uint8)
        if ai.shape[:2] != (h, w):
            ai = np.array(Image.fromarray(ai).resize((w, h), Image.Resampling.BICUBIC))
        return ai

    return run


def main():
    ap = argparse.ArgumentParser(description="Generate TextDiffuser-2 Test Set 2 samples on findit2/test")
    ap.add_argument("--findit2-root", type=Path, default=ROOT / "findit2")
    ap.add_argument("--source-manifest", type=Path, default=ROOT / "data_synth" / "manifest_anytext.jsonl",
                    help="Source AnyText manifest from nb01-prep to derive replacement test crops/boxes")
    ap.add_argument("--manifest", type=Path, default=ROOT / "data_synth" / "manifest_textdiffuser.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "data_synth")
    ap.add_argument("--backend", choices=["td2", "dummy"], default="td2")
    ap.add_argument("--model", default="JingyeChen22/textdiffuser2-full-ft-inpainting",
                    help="HuggingFace repo id or local dir for TextDiffuser-2 inpainting")
    ap.add_argument("--base-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5",
                    help="Base SD-1.5 repo for VAE & scheduler")
    ap.add_argument("--include-insertion", action="store_true",
                    help="Also include insertion rows (default: replacement only -> 175 samples)")
    ap.add_argument("--max-samples", type=int, default=0,
                    help="Cap manifest length when creating manifest_textdiffuser.jsonl (0 = all replacement)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--cfg-scale", type=float, default=7.5)
    ap.add_argument("--fp32", action="store_true")
    ap.add_argument("--blend-grow", type=int, default=3)
    ap.add_argument("--blend-sigma", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0, help="Generate at most N pending samples this run")
    ap.add_argument("--stop-at-hour", type=int, default=-1,
                    help="Gracefully stop when local hour >= N (e.g. 18 for 00:00-18:00 server window; -1 disables)")
    args = ap.parse_args()

    args.findit2_root = resolve_findit2_root(args.findit2_root).resolve()
    args.out = args.out.resolve()
    args.manifest = args.manifest.resolve()
    args.source_manifest = args.source_manifest.resolve()

    entries = build_or_load_manifest(
        source_manifest=args.source_manifest,
        out_manifest=args.manifest,
        include_insertion=args.include_insertion,
        max_samples=args.max_samples,
    )
    assert all(e["split"] == "test" for e in entries), "TextDiffuser is Unseen Test only — manifest has non-test rows"

    todo = [e for e in entries if not all(p.exists() for p in sample_paths(args.out, e).values())]
    if args.limit > 0:
        todo = todo[: args.limit]
    print(f"[TD2] {len(entries)} entries in manifest, {len(todo)} to generate")
    if not todo:
        return

    run = make_backend(args)
    failed, t0 = [], time.time()
    for i, e in enumerate(todo, 1):
        if args.stop_at_hour >= 0:
            now_h = datetime.datetime.now().hour
            if now_h >= args.stop_at_hour:
                print(f"[TD2] Reached stop hour ({now_h:02d}:xx >= {args.stop_at_hour:02d}:00). Stopping cleanly.")
                break

        x0, y0, x1, y1 = e["crop"]
        crop = load_rgb(args.findit2_root / e["src"])[y0:y1, x0:x1]
        box = to_crop_coords(e["boxes"], e["crop"])[0]
        gt = boxes_to_mask(crop.shape[0], crop.shape[1], [box], dilate=e["mask_dilate"])
        text = unicodedata.normalize("NFKC", e["new_text"])

        try:
            ai = run(crop, box, gt, text, e["seed"])
        except Exception as exc:
            failed.append((e["id"], str(exc)[:200]))
            print(f"  [ERR] {e['id']}: {exc}")
            continue

        alpha = soft_blend_mask(gt, grow=args.blend_grow, sigma=args.blend_sigma)
        p = sample_paths(args.out, e)
        save_png(ai, p["images"].parent.parent / "raw" / p["images"].name)
        save_png(blend(ai, crop, alpha), p["images"])
        save_mask(gt, p["masks"])
        save_png(crop, p["pristine"])

        if i % 10 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"  {i}/{len(todo)}  {el / i:.1f}s/img  ETA {(len(todo) - i) * el / i / 60:.1f} min")

    if failed:
        print(f"[WARN] {len(failed)} failed:")
        for sid, msg in failed[:20]:
            print(f"   {sid}: {msg}")


if __name__ == "__main__":
    main()
