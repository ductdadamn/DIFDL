#!/usr/bin/env python3
"""TextDiffuser-2 text inpainting (Unseen Test Set 2), PAIRED with AnyText: same crop, same box, same new_text.

manifest_textdiffuser.jsonl is derived from manifest_anytext.jsonl (nb01): one row per AnyText row (175 replacement +
75 insertion), id 'td2_<...>', pair_id = AnyText id, own seed. Written to <out>/ so the dataset is self-describing.
Per row: TD-2 repaints the box (quantized outwards to its 4-px coordinate grid -> GT = that rectangle, which contains
the AnyText GT), then the same ~3px Gaussian soft blend as AnyText:  I_out = M_soft*I_TD + (1-M_soft)*I_orig.
Outputs: <out>/textdiffuser/test/{images,masks,pristine,raw}/<id>.png, textdiffuser/gen_params.json (config lock),
qa/textdiffuser_skipped.jsonl (texts TD-2 cannot encode: non-ASCII or prompt > 77 tokens).

  python scripts/gen_textdiffuser_findit2.py --findit2-root auto --anytext-manifest <nb01>/manifest_anytext.jsonl \
      --out /kaggle/working/data_synth [--pilot 10] [--steps 20 --guidance 2.5]
CPU dry run (draws the text with PIL, tests manifest/blend/I/O):  --backend dummy
"""

from __future__ import annotations

import argparse
import json
import time
import unicodedata
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import td2_loader as td  # module level is stdlib-only (torch/diffusers are imported inside load/inpaint)
from synth_common import (blend, boxes_to_mask, load_rgb, read_jsonl, resolve_findit2_root, sample_paths, save_mask,
                          save_png, soft_blend_mask, stable_seed, to_crop_coords, write_jsonl)

ROOT = Path(__file__).resolve().parents[1]
GEN = "textdiffuser"
DEFAULT_STEPS, DEFAULT_GUIDANCE = 20, 2.5   # official TD-2 inpainting demo defaults; pilot sweep may change them


def derive_manifest(anytext_rows: list[dict]) -> list[dict]:
    out = []
    for e in sorted(anytext_rows, key=lambda r: r["id"]):
        assert e["gen"] == "anytext" and e["split"] == "test", e["id"]
        tid = "td2_" + e["id"].removeprefix("anytext_")
        out.append({**e, "id": tid, "gen": GEN, "pair_id": e["id"], "seed": stable_seed(GEN, tid)})
    return out


def pilot_pick(rows: list[dict], n: int) -> list[dict]:
    """n rows spread over the manifest (both ops), deterministic."""
    if n <= 0 or n >= len(rows):
        return rows
    step = len(rows) / n
    return [rows[int(i * step)] for i in range(n)]


def check_params(out_root: Path, params: dict):
    f = out_root / GEN / "gen_params.json"
    if f.exists():
        old = json.loads(f.read_text())
        if old != params:
            diff = {k: (old.get(k), params.get(k)) for k in sorted(set(old) | set(params)) if old.get(k) != params.get(k)}
            raise SystemExit(f"[STOP] {f} was generated with other settings (old, new): {diff}. "
                             f"Use another --out, or delete {out_root / GEN} to regenerate.")
        return
    if (out_root / GEN).is_dir() and any((out_root / GEN).rglob("*.png")):
        raise SystemExit(f"[STOP] {out_root / GEN} has outputs but no gen_params.json. Delete it or use another --out.")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(params, indent=2))


def make_backend(args):
    if args.backend == "dummy":
        from td2_loader import edit_mask, quantize_box

        def run(crop, box, text, seed):
            mask = edit_mask(quantize_box(box))
            out = crop.copy()
            out[mask > 0] = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
            im = Image.fromarray(out)
            ImageDraw.Draw(im).text((box[0] + 2, box[1]), text, fill=(30, 30, 30), font=ImageFont.load_default())
            return np.array(im), mask
        return run, "dummy"

    import td2_loader as td
    mdir, src = td.resolve_model(args.model)
    print(f"[TD-2] model: {mdir} ({src})", flush=True)
    m = td.load(mdir)

    def run(crop, box, text, seed):
        return td.inpaint(m, crop, box, text, seed, steps=args.steps, guidance=args.guidance)
    return run, f"{td.TD2_REPO}@{td.TD2_REVISION[:7]}+{td.SD_REPO}@{td.SD_REVISION[:7]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--findit2-root", default=str(ROOT / "findit2"))
    ap.add_argument("--anytext-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "data_synth")
    ap.add_argument("--backend", choices=["td2", "dummy"], default="td2")
    ap.add_argument("--model", default="auto", help="auto | input | download | <dir with td2/ + sd15/>")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--guidance", type=float, default=DEFAULT_GUIDANCE)
    ap.add_argument("--blend-grow", type=int, default=3)
    ap.add_argument("--blend-sigma", type=float, default=3.0)
    ap.add_argument("--pilot", type=int, default=0, help="only N rows spread over both ops (sweep)")
    args = ap.parse_args()
    root = resolve_findit2_root(args.findit2_root)

    rows = derive_manifest([e for e in read_jsonl(args.anytext_manifest) if e["gen"] == "anytext"])
    args.out.mkdir(parents=True, exist_ok=True)
    write_jsonl(rows, args.out / f"manifest_{GEN}.jsonl")
    rows = pilot_pick(rows, args.pilot)
    params = {"backend": args.backend, "model": "dummy" if args.backend == "dummy" else
              f"{td.TD2_REPO}@{td.TD2_REVISION}+{td.SD_REPO}@{td.SD_REVISION}",
              "steps": args.steps, "guidance": args.guidance, "scheduler": "DDPM", "caption": td.CAPTION,
              "grid": td.GRID, "blend_grow": args.blend_grow, "blend_sigma": args.blend_sigma}
    check_params(args.out, params)  # before the "nothing to do" exit, so a rerun with other settings is caught
    todo = [e for e in rows if not all(p.exists() for p in sample_paths(args.out, e).values())]
    print(f"[TD-2] {len(rows)} rows ({sum(e['op'] == 'replacement' for e in rows)} replacement), {len(todo)} to generate")
    if not todo:
        return
    run, _ = make_backend(args)

    skipped, failed, t0, n_norm = [], [], time.time(), 0
    for i, e in enumerate(todo, 1):
        text = unicodedata.normalize("NFKC", e["new_text"])  # full-width punctuation -> ASCII (as AnyText, #13)
        n_norm += text != e["new_text"]
        bad = td.unsupported_chars(text)
        if bad:
            skipped.append({"id": e["id"], "reason": f"unsupported chars {bad}", "text": text}); continue
        x0, y0, x1, y1 = e["crop"]
        crop = load_rgb(root / e["src"])[y0:y1, x0:x1]
        gt_box = boxes_to_mask(512, 512, [to_crop_coords(e["boxes"], e["crop"])[0]], dilate=e["mask_dilate"])
        ys, xs = np.nonzero(gt_box)
        box = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
        try:
            ai, gt = run(crop, box, text, e["seed"])
        except ValueError as exc:  # prompt too long
            skipped.append({"id": e["id"], "reason": str(exc), "text": text}); continue
        except Exception as exc:
            failed.append((e["id"], f"{type(exc).__name__}: {str(exc)[:200]}")); continue
        assert (gt >= gt_box).all(), "TD-2 edit rectangle must contain the AnyText GT"
        p = sample_paths(args.out, e)
        save_png(ai, p["images"].parent.parent / "raw" / p["images"].name)
        save_png(blend(ai, crop, soft_blend_mask(gt, grow=args.blend_grow, sigma=args.blend_sigma)), p["images"])
        save_mask(gt, p["masks"])
        save_png(crop, p["pristine"])
        if i % 10 == 0 or i == len(todo):
            el = time.time() - t0
            print(f"  {i}/{len(todo)}  {el / i:.1f}s/img  ETA {(len(todo) - i) * el / i / 60:.1f} min", flush=True)

    (args.out / "qa").mkdir(parents=True, exist_ok=True)
    write_jsonl(skipped, args.out / "qa" / f"{GEN}_skipped.jsonl")
    print(f"[TD-2] done: {len(todo) - len(skipped) - len(failed)} generated, {len(skipped)} skipped "
          f"(cannot be encoded, see qa/{GEN}_skipped.jsonl), {len(failed)} failed, {n_norm} texts NFKC-normalized")
    for s in skipped[:10]:
        print(f"   [skip] {s['id']}: {s['reason']} {s['text']!r}")
    for sid, msg in failed[:20]:
        print(f"   [fail] {sid}: {msg}")


if __name__ == "__main__":
    main()
