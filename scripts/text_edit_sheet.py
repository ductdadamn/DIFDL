#!/usr/bin/env python3
"""Zoomed comparison sheet for text-editing generators (TD-2 pilot sweep vs AnyText on the SAME crop/box).

Each row = one manifest entry: a strip around the edited box (zoomed 2x) for: original | col 1 | col 2 | ...
Columns are <gen>/test dirs; a row id is looked up as its own id, else as its pair_id (AnyText).
  python scripts/text_edit_sheet.py --manifest OUT/manifest_textdiffuser.jsonl \
      --col g2.5s20=/kaggle/working/sweep/a/textdiffuser/test --col anytext=/kaggle/input/.../anytext/test --out sheet.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from synth_common import read_jsonl, to_crop_coords

PAD_X, PAD_Y, ZOOM = 40, 28, 2


def strip(img_path: Path, box) -> Image.Image:
    x0, y0, x1, y1 = box
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        w, h = im.size
        c = im.crop((max(0, x0 - PAD_X), max(0, y0 - PAD_Y), min(w, x1 + PAD_X), min(h, y1 + PAD_Y)))
    return c.resize((c.width * ZOOM, c.height * ZOOM), Image.Resampling.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--col", action="append", required=True, help="LABEL=<gen>/test dir (repeatable)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-rows", type=int, default=12)
    args = ap.parse_args()
    cols = [(c.split("=", 1)[0], Path(c.split("=", 1)[1])) for c in args.col]
    first = cols[0][1]
    rows = [e for e in read_jsonl(args.manifest) if (first / "images" / f"{e['id']}.png").exists()][:args.max_rows]
    if not rows:
        raise SystemExit(f"[ERROR] no generated image of {args.manifest} under {first}/images")

    lines, width = [], 0
    for e in rows:
        box = to_crop_coords(e["boxes"], e["crop"])[0]
        tiles = [("original", strip(first / "pristine" / f"{e['id']}.png", box))]
        for label, d in cols:
            p = next((d / "images" / f"{i}.png" for i in (e["id"], e.get("pair_id")) if i and (d / "images" / f"{i}.png").exists()), None)
            tiles.append((label, strip(p, box) if p else Image.new("RGB", tiles[0][1].size, (200, 200, 200))))
        tw, th = tiles[0][1].size
        row = Image.new("RGB", (tw * len(tiles), th + 18), "white")
        d = ImageDraw.Draw(row)
        d.text((4, 2), f"{e['id']}  [{e['op']}]  -> {e['new_text']!r}", fill=(0, 0, 200))
        for k, (label, t) in enumerate(tiles):
            row.paste(t.resize((tw, th)), (k * tw, 18))
            d.text((k * tw + 4, 20), label, fill=(200, 0, 0))
        lines.append(row)
        width = max(width, row.width)
    sheet = Image.new("RGB", (width, sum(r.height + 6 for r in lines)), (230, 230, 230))
    y = 0
    for r in lines:
        sheet.paste(r, (0, y)); y += r.height + 6
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(args.out)
    print(f"[sheet] {len(rows)} rows x {len(cols) + 1} cols -> {args.out}")


if __name__ == "__main__":
    main()
