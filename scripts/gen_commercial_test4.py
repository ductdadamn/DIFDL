#!/usr/bin/env python3
"""Test Set 4 (Commercial AI Wild Case Study: ChatGPT / Gemini / Canva) pipeline.

Prepares ~25-30 receipt crops from `findit2/test` (strictly disjoint from train/val),
supports automated API generation (`openai` gpt-image-1 / `gemini` gemini-2.5-flash-image,
or `dummy` CPU dry-run) AND manual Web editing (ChatGPT/Gemini/Canva), then packages
both evaluation branches defined in MASTER_PLAN.md:
  - Branch A (`local_blend`) : data_synth/commercial/test/{images,masks,pristine}/<id>.png
                              (soft 3px Gaussian border blend for Pixel-F1 / IoU)
  - Branch B (`full_regen`)  : data_synth/commercial/test/full_regen/<id>.png
                              (un-blended full AI output for Image-level Detection & Error Analysis)
Plus QA report & 5-column contact sheet in `data_synth/qa/commercial_{report.json,contact_sheet.png}`.

Uses Python stdlib + numpy + Pillow only (no extra pip packages required).

Examples:
  # 1. Prepare 30 test crops, RGBA masks, box guides, and prompts.csv
  python scripts/gen_commercial_test4.py prepare --num-samples 30 --providers gemini:15,openai:15

  # 2a. Generate via APIs (or --provider gemini / openai / dummy)
  GEMINI_API_KEY=... OPENAI_API_KEY=... python scripts/gen_commercial_test4.py generate --provider all

  # 2b. Or edit inputs/<id>.png manually in Web ChatGPT/Gemini/Canva and save as:
  #     data_synth/commercial/test/raw/<id>.png (or .jpg/.webp)

  # 3. Package Branch A + Branch B + QA report + 5-column contact sheet
  python scripts/gen_commercial_test4.py package
"""

from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import sys
import time
import unicodedata
import urllib.error
import urllib.request
import uuid
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from synth_common import (  # noqa: E402
    CROP,
    blend,
    boxes_to_mask,
    dilate,
    load_rgb,
    read_jsonl,
    receipt_id,
    resolve_findit2_root,
    sample_paths,
    save_mask,
    save_png,
    soft_blend_mask,
    to_crop_coords,
    write_jsonl,
)

ROOT = Path(__file__).resolve().parents[1]
RAW_EXTS = (".png", ".jpg", ".jpeg", ".webp")
OUTSIDE_GROW_LOCAL = 14


def _parse_providers(spec: str, total: int) -> list[str]:
    """Parse `--providers gemini:15,openai:15` into an ordered list of length `total`."""
    pairs = []
    for item in [s.strip() for s in spec.split(",") if s.strip()]:
        if ":" in item:
            name, cnt_s = item.split(":", 1)
            pairs.append((name.strip().lower(), int(cnt_s)))
        else:
            pairs.append((item.strip().lower(), 1))
    if not pairs:
        raise ValueError("Empty --providers specification")

    out: list[str] = []
    for name, cnt in pairs:
        out.extend([name] * max(0, cnt))
    if len(out) < total:
        # Cycle proportionally if exact sum is smaller than total
        idx = 0
        while len(out) < total:
            out.append(pairs[idx % len(pairs)][0])
            idx += 1
    return out[:total]


def _load_leakage_ids(splits_dir: Path) -> set[str]:
    forbidden: set[str] = set()
    for split in ("train", "val"):
        p = splits_dir / f"findit2_clean_{split}.txt"
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    forbidden.add(receipt_id(ln.strip()))
    return forbidden


def _build_prompt(old_text: str, new_text: str) -> str:
    return (
        f'Edit this thermal paper receipt image: replace ONLY the printed text "{old_text}" '
        f'with "{new_text}" in the exact same black thermal dot-matrix font, size, alignment, '
        f"and paper grain texture. Keep every other line, number, logo, and background pixel unchanged."
    )


def cmd_prepare(args):
    findit2_root = resolve_findit2_root(args.findit2_root).resolve()
    out_root = args.out.resolve()
    src_manifest = args.source_manifest.resolve()
    out_manifest = args.manifest.resolve()

    if not src_manifest.is_file():
        raise FileNotFoundError(f"Missing source manifest: {src_manifest}")

    forbidden_ids = _load_leakage_ids(out_root / "splits")
    entries = [
        e
        for e in read_jsonl(src_manifest)
        if e.get("split") == "test" and e.get("op", "replacement") == "replacement"
    ]
    if not entries:
        raise RuntimeError(f"No replacement test entries found in {src_manifest}")

    # Verify zero leakage and group by receipt_id
    by_rid: dict[str, list[dict]] = defaultdict(list)
    for e in entries:
        rid = receipt_id(Path(e["src"]).name)
        if rid in forbidden_ids:
            raise RuntimeError(f"Zero-leakage violation: {rid} appears in train/val splits")
        by_rid[rid].append(e)

    # Prefer taller text boxes (>= 16px) so commercial editors render crisp digits
    candidates: list[dict] = []
    for rid in sorted(by_rid):
        group = by_rid[rid]
        def _score(row):
            b = to_crop_coords(row["boxes"], row["crop"])[0]
            bh = b[3] - b[1]
            return (1 if bh >= 16 else 0, bh, row["id"])

        group_sorted = sorted(group, key=_score, reverse=True)
        candidates.append(group_sorted[0])

    rng = np.random.default_rng(args.seed)
    n_pick = min(args.num_samples, len(candidates))
    picked_idx = sorted(rng.choice(len(candidates), size=n_pick, replace=False).tolist())
    picked = [candidates[i] for i in picked_idx]

    # If fewer unique receipts than requested, top up from remaining entries
    if len(picked) < args.num_samples:
        used_ids = {e["id"] for e in picked}
        extras = [e for e in entries if e["id"] not in used_ids]
        if extras:
            need = min(args.num_samples - len(picked), len(extras))
            extra_idx = sorted(rng.choice(len(extras), size=need, replace=False).tolist())
            picked.extend(extras[i] for i in extra_idx)

    providers = _parse_providers(args.providers, len(picked))

    inputs_dir = out_root / "commercial" / "test" / "inputs"
    raw_dir = out_root / "commercial" / "test" / "raw"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    raw_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows: list[dict] = []
    csv_rows: list[dict] = []
    for idx, (src_e, prov) in enumerate(zip(picked, providers), 1):
        rid = receipt_id(Path(src_e["src"]).name)
        cid = f"comm_{prov}_test_{rid}_{idx:02d}"
        x0, y0, x1, y1 = src_e["crop"]
        crop = load_rgb(findit2_root / src_e["src"])[y0:y1, x0:x1]
        if crop.shape[:2] != (CROP, CROP):
            raise ValueError(f"Expected {CROP}x{CROP} crop for {src_e['id']}, got {crop.shape[:2]}")

        box = to_crop_coords(src_e["boxes"], src_e["crop"])[0]
        gt = boxes_to_mask(CROP, CROP, [box], dilate=int(src_e.get("mask_dilate", 2)))
        old_text = unicodedata.normalize("NFKC", str(src_e.get("old_text", "")))
        new_text = unicodedata.normalize("NFKC", str(src_e["new_text"]))
        prompt = _build_prompt(old_text, new_text)

        # 1. Save pristine 512x512 crop
        in_path = inputs_dir / f"{cid}.png"
        save_png(crop, in_path)

        # 2. Save red box-guide image (helpful for manual Web ChatGPT/Gemini/Canva editing)
        guide = Image.fromarray(crop.copy())
        draw = ImageDraw.Draw(guide)
        bx1, by1, bx2, by2 = [int(v) for v in box]
        draw.rectangle([max(0, bx1 - 2), max(0, by1 - 2), min(CROP - 1, bx2 + 2), min(CROP - 1, by2 + 2)],
                       outline=(255, 0, 0), width=2)
        guide_path = inputs_dir / f"{cid}_box_guide.png"
        guide.save(guide_path, format="PNG")

        # 3. Save RGBA mask (alpha=0 inside edit region for OpenAI /v1/images/edits)
        rgba = np.zeros((CROP, CROP, 4), dtype=np.uint8)
        rgba[..., :3] = crop
        rgba[..., 3] = np.where(dilate(gt, 2) > 0, 0, 255).astype(np.uint8)
        rgba_path = inputs_dir / f"{cid}_rgba_mask.png"
        Image.fromarray(rgba, mode="RGBA").save(rgba_path, format="PNG")

        rec = {
            "id": cid,
            "gen": "commercial",
            "split": "test",
            "src": src_e["src"],
            "pair_anytext_id": src_e["id"],
            "crop": src_e["crop"],
            "boxes": src_e["boxes"],
            "mask_dilate": int(src_e.get("mask_dilate", 2)),
            "op": "replacement",
            "old_text": old_text,
            "new_text": new_text,
            "provider": prov,
            "prompt": prompt,
            "seed": int(src_e["seed"]) + 40000 + idx,
        }
        manifest_rows.append(rec)
        csv_rows.append(
            {
                "id": cid,
                "provider": prov,
                "receipt_id": rid,
                "old_text": old_text,
                "new_text": new_text,
                "box": json.dumps(box),
                "prompt": prompt,
                "input_image": str(in_path.relative_to(out_root)),
                "box_guide": str(guide_path.relative_to(out_root)),
                "rgba_mask": str(rgba_path.relative_to(out_root)),
                "raw_target_path": str((raw_dir / f"{cid}.png").relative_to(out_root)),
            }
        )

    write_jsonl(manifest_rows, out_manifest)
    csv_path = inputs_dir / "prompts.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    counts = dict(Counter(r["provider"] for r in manifest_rows))
    print(f"[prepare] Wrote {len(manifest_rows)} entries to {out_manifest} (providers={counts})")
    print(f"[prepare] Helper inputs + prompts.csv saved under {inputs_dir}")
    print(f"[prepare] Put manual Web outputs (if any) into {raw_dir}/<id>.png then run `package`.")


def _encode_multipart(fields: dict[str, str], files: list[tuple[str, str, bytes, str]]) -> tuple[bytes, str]:
    boundary = f"----DIFDLBoundary{uuid.uuid4().hex}"
    body = bytearray()
    for k, v in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{k}"\r\n\r\n'.encode("utf-8"))
        body.extend(str(v).encode("utf-8"))
        body.extend(b"\r\n")
    for field_name, filename, data, ctype in files:
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(
            f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode("utf-8")
        )
        body.extend(f"Content-Type: {ctype}\r\n\r\n".encode("utf-8"))
        body.extend(data)
        body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("utf-8"))
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _call_openai_edit(
    api_key: str, model: str, image_path: Path, mask_path: Path, prompt: str, timeout: int = 120
) -> bytes:
    fields = {"model": model, "prompt": prompt, "size": "1024x1024"}
    files = [
        ("image", image_path.name, image_path.read_bytes(), "image/png"),
        ("mask", mask_path.name, mask_path.read_bytes(), "image/png"),
    ]
    body, content_type = _encode_multipart(fields, files)
    req = urllib.request.Request(
        "https://api.openai.com/v1/images/edits",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": content_type,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    item = payload["data"][0]
    if "b64_json" in item:
        return base64.b64decode(item["b64_json"])
    if "url" in item:
        with urllib.request.urlopen(item["url"], timeout=timeout) as r2:
            return r2.read()
    raise RuntimeError(f"Unexpected OpenAI response keys: {list(item.keys())}")


def _call_gemini_edit(api_key: str, model: str, image_path: Path, prompt: str, timeout: int = 120) -> bytes:
    img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": img_b64}},
                ]
            }
        ],
        "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        res = json.loads(resp.read().decode("utf-8"))

    for cand in res.get("candidates", []):
        for part in cand.get("content", {}).get("parts", []):
            inline = part.get("inlineData") or part.get("inline_data")
            if inline and "data" in inline:
                return base64.b64decode(inline["data"])
    raise RuntimeError(f"Gemini response returned no image: {json.dumps(res)[:300]}")


def _dummy_generate(crop: np.ndarray, box: list[int], new_text: str) -> np.ndarray:
    """Synthetic commercial-style full-page edit (slight global tone shift + replaced text) for dry-run QA."""
    arr = np.clip(crop.astype(np.int16) - 2, 0, 255).astype(np.uint8)
    x1, y1, x2, y2 = [int(v) for v in box]
    bg = np.median(crop.reshape(-1, 3), axis=0).astype(np.uint8)
    arr[y1:y2, x1:x2] = bg
    im = Image.fromarray(arr)
    ImageDraw.Draw(im).text((x1 + 2, y1 + 1), new_text, fill=(20, 20, 20), font=ImageFont.load_default())
    return np.array(im)


def _find_raw_file(raw_dir: Path, cid: str) -> Path | None:
    for ext in RAW_EXTS:
        p = raw_dir / f"{cid}{ext}"
        if p.is_file():
            return p
    return None


def cmd_generate(args):
    import os

    out_root = args.out.resolve()
    manifest = args.manifest.resolve()
    findit2_root = resolve_findit2_root(args.findit2_root).resolve() if args.provider == "dummy" else None
    entries = [e for e in read_jsonl(manifest) if e.get("gen") == "commercial"]

    inputs_dir = out_root / "commercial" / "test" / "inputs"
    raw_dir = out_root / "commercial" / "test" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    openai_key = os.environ.get("OPENAI_API_KEY", "").strip()
    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()

    todo = []
    for e in entries:
        if _find_raw_file(raw_dir, e["id"]) is not None and not args.overwrite:
            continue
        if args.provider in ("openai", "gemini") and e.get("provider") != args.provider:
            continue
        todo.append(e)

    if args.limit > 0:
        todo = todo[: args.limit]

    print(f"[generate] provider={args.provider} | manifest={len(entries)} | pending={len(todo)}")
    if not todo:
        return

    done, failed = 0, []
    for i, e in enumerate(todo, 1):
        cid = e["id"]
        prov = "dummy" if args.provider == "dummy" else e.get("provider", args.provider)
        in_path = inputs_dir / f"{cid}.png"
        rgba_path = inputs_dir / f"{cid}_rgba_mask.png"
        raw_out = raw_dir / f"{cid}.png"

        try:
            if prov == "dummy":
                x0, y0, x1, y1 = e["crop"]
                crop = load_rgb(findit2_root / e["src"])[y0:y1, x0:x1]
                box = to_crop_coords(e["boxes"], e["crop"])[0]
                ai_arr = _dummy_generate(crop, box, e["new_text"])
                save_png(ai_arr, raw_out)
            elif prov in ("openai", "chatgpt"):
                if not openai_key:
                    raise RuntimeError("OPENAI_API_KEY is not set")
                raw_bytes = _call_openai_edit(openai_key, args.openai_model, in_path, rgba_path, e["prompt"])
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.convert("RGB").save(raw_out, format="PNG")
            elif prov == "gemini":
                if not gemini_key:
                    raise RuntimeError("GEMINI_API_KEY is not set")
                raw_bytes = _call_gemini_edit(gemini_key, args.gemini_model, in_path, e["prompt"])
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.convert("RGB").save(raw_out, format="PNG")
            else:
                print(f"  [SKIP] {cid}: provider={prov!r} requires manual edit into {raw_out}")
                continue
            done += 1
            print(f"  [{i}/{len(todo)}] saved {raw_out.name} ({prov})")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="ignore")[:250]
            failed.append((cid, f"HTTP {exc.code}: {err_body}"))
            print(f"  [ERR] {cid}: HTTP {exc.code}: {err_body}")
        except Exception as exc:
            failed.append((cid, str(exc)[:250]))
            print(f"  [ERR] {cid}: {exc}")

        if args.sleep > 0 and i < len(todo) and prov != "dummy":
            time.sleep(args.sleep)

    print(f"[generate] Finished: generated={done}, failed={len(failed)}")


def _contact_sheet_5col(rows, path: Path, cell: int = 256):
    tiles = []
    for pr, loc, full, m in rows:
        ov = loc.copy()
        ov[m > 0] = (0.5 * ov[m > 0] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        diff_full = np.clip(np.abs(full.astype(int) - pr.astype(int)) * 4, 0, 255).astype(np.uint8)
        tiles.append(
            np.hstack([np.array(Image.fromarray(x).resize((cell, cell))) for x in (pr, loc, full, ov, diff_full)])
        )
    if tiles:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.vstack(tiles)).save(path)


def cmd_package(args):
    findit2_root = resolve_findit2_root(args.findit2_root).resolve()
    out_root = args.out.resolve()
    manifest = args.manifest.resolve()

    entries = [e for e in read_jsonl(manifest) if e.get("gen") == "commercial"]
    if not entries:
        raise RuntimeError(f"No commercial entries found in {manifest}")

    forbidden_ids = _load_leakage_ids(out_root / "splits")
    raw_dir = out_root / "commercial" / "test" / "raw"
    full_dir = out_root / "commercial" / "test" / "full_regen"
    full_dir.mkdir(parents=True, exist_ok=True)

    hard = defaultdict(list)
    soft = defaultdict(list)
    outside_maes: list[float] = []
    per_provider = Counter()
    ok_rows = []

    for e in entries:
        cid = e["id"]
        rid = receipt_id(Path(e["src"]).name)
        if e.get("split") != "test":
            hard["commercial_outside_test"].append(cid)
        if rid in forbidden_ids:
            hard["receipt_id_leakage"].append(cid)

        raw_p = _find_raw_file(raw_dir, cid)
        if raw_p is None:
            soft["missing_raw_outputs"].append(cid)
            continue

        x0, y0, x1, y1 = e["crop"]
        crop = load_rgb(findit2_root / e["src"])[y0:y1, x0:x1]
        with Image.open(raw_p) as im:
            im_rgb = im.convert("RGB")
            if im_rgb.size != (CROP, CROP):
                im_rgb = im_rgb.resize((CROP, CROP), Image.Resampling.LANCZOS)
            ai = np.array(im_rgb, dtype=np.uint8)

        box = to_crop_coords(e["boxes"], e["crop"])[0]
        gt = boxes_to_mask(CROP, CROP, [box], dilate=int(e.get("mask_dilate", 2)))
        if not gt.any():
            hard["empty_mask"].append(cid)
            continue

        alpha = soft_blend_mask(gt, grow=args.blend_grow, sigma=args.blend_sigma)
        loc_img = blend(ai, crop, alpha)

        p = sample_paths(out_root, e)
        save_png(loc_img, p["images"])
        save_mask(gt, p["masks"])
        save_png(crop, p["pristine"])
        save_png(ai, full_dir / f"{cid}.png")

        # QA checks on local_blend & full_regen
        m_bool = gt > 0
        outside = dilate(gt, OUTSIDE_GROW_LOCAL) == 0
        max_out = int(np.abs(loc_img.astype(int) - crop.astype(int))[outside].max(initial=0))
        if max_out > 0:
            hard["changed_outside_mask"].append((cid, max_out))
        mean_in = float(np.abs(loc_img.astype(int) - crop.astype(int))[m_bool].mean())
        if mean_in < 2.0:
            soft["almost_no_change_inside_mask"].append((cid, round(mean_in, 2)))

        out_mae = float(np.abs(ai.astype(float) - crop.astype(float))[outside].mean())
        outside_maes.append(out_mae)
        per_provider[e.get("provider", "unknown")] += 1
        ok_rows.append((crop, loc_img, ai, gt * 255))

    sheet_path = out_root / "qa" / "commercial_contact_sheet.png"
    _contact_sheet_5col(ok_rows[: args.sheet_n], sheet_path)

    report = {
        "gen": "commercial",
        "manifest_entries": len(entries),
        "packaged_ok": len(ok_rows),
        "providers": dict(per_provider),
        "mean_outside_mae_full_regen": round(float(np.mean(outside_maes)), 3) if outside_maes else None,
        "hard_failure_counts": {k: len(v) for k, v in hard.items()},
        "hard_failures": {k: v[:50] for k, v in hard.items()},
        "warning_counts": {k: len(v) for k, v in soft.items()},
        "warnings": {k: v[:50] for k, v in soft.items()},
        "contact_sheet": str(sheet_path),
    }
    report_path = out_root / "qa" / "commercial_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(json.dumps(report, indent=2))
    if hard or len(ok_rows) == 0:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description="Test Set 4: Commercial AI (ChatGPT/Gemini/Canva) Dataset Builder")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Select ~30 test crops and export inputs + prompts.csv")
    p_prep.add_argument("--findit2-root", type=Path, default=ROOT / "findit2")
    p_prep.add_argument("--source-manifest", type=Path, default=ROOT / "data_synth" / "manifest_anytext.jsonl")
    p_prep.add_argument("--manifest", type=Path, default=ROOT / "data_synth" / "manifest_commercial.jsonl")
    p_prep.add_argument("--out", type=Path, default=ROOT / "data_synth")
    p_prep.add_argument("--num-samples", type=int, default=30)
    p_prep.add_argument("--providers", default="gemini:15,openai:15", help="e.g. gemini:15,openai:15 or canva:10,chatgpt:10,gemini:10")
    p_prep.add_argument("--seed", type=int, default=42)

    p_gen = sub.add_parser("generate", help="Run API generation (or dummy dry-run) into commercial/test/raw/")
    p_gen.add_argument("--findit2-root", type=Path, default=ROOT / "findit2")
    p_gen.add_argument("--manifest", type=Path, default=ROOT / "data_synth" / "manifest_commercial.jsonl")
    p_gen.add_argument("--out", type=Path, default=ROOT / "data_synth")
    p_gen.add_argument("--provider", choices=["all", "openai", "gemini", "dummy"], default="all")
    p_gen.add_argument("--openai-model", default="gpt-image-1")
    p_gen.add_argument("--gemini-model", default="gemini-2.5-flash-image")
    p_gen.add_argument("--sleep", type=float, default=1.0)
    p_gen.add_argument("--limit", type=int, default=0)
    p_gen.add_argument("--overwrite", action="store_true")

    p_pkg = sub.add_parser("package", help="Build Branch A (local_blend) + Branch B (full_regen) + QA")
    p_pkg.add_argument("--findit2-root", type=Path, default=ROOT / "findit2")
    p_pkg.add_argument("--manifest", type=Path, default=ROOT / "data_synth" / "manifest_commercial.jsonl")
    p_pkg.add_argument("--out", type=Path, default=ROOT / "data_synth")
    p_pkg.add_argument("--blend-grow", type=int, default=3)
    p_pkg.add_argument("--blend-sigma", type=float, default=3.0)
    p_pkg.add_argument("--sheet-n", type=int, default=30)

    args = ap.parse_args()
    if args.cmd == "prepare":
        cmd_prepare(args)
    elif args.cmd == "generate":
        cmd_generate(args)
    else:
        cmd_package(args)


if __name__ == "__main__":
    main()
