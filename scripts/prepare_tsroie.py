#!/usr/bin/env python3
"""T-SROIE on Kaggle (notebook 06): check every image/mask pair and lay T-SROIE out like the other generators.

Input : the private Kaggle dataset holding T-SROIE_test/{images/*.jpg, masks/*.png} (resolved with --tsroie-root auto)
        + <splits-dir>/tsroie_{train,val,test}.txt written by split_findit2_ids.py (ID-disjoint with findit2).
Output: <out>/tsroie/{train,val,test}/{images/<id>.jpg, masks/<id>.png}   BYTE-EXACT copies (never re-encoded:
                                                                        the source JPEG is part of the data)
        <out>/qa/tsroie_report.json        counts, sizes, source JPEG quality / subsampling, mask stats, failures
        <out>/qa/tsroie_contact_sheet.png  8 test samples: image | mask overlay
Hard failures (exit 1): split count != expected, missing/unreadable mask, image/mask size mismatch, image not JPEG,
findit2 clean lists differing from notebook 01 (--ref-splits), any name in two splits.

    python scripts/prepare_tsroie.py --tsroie-root auto --splits-dir /kaggle/working/data_synth/splits \
        --ref-splits auto --out /kaggle/working/data_synth
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from make_jpeg_stress import expected_luma_table
from synth_common import KAGGLE_INPUT, SPLITS, resolve_tsroie_root

EXPECTED = {"train": 998, "val": 255, "test": 326}


def estimate_qf(im: Image.Image) -> str:
    """IJG quality whose scaled luma table equals the file's (order-free); '~q' if no exact match (custom table)."""
    luma = (getattr(im, "quantization", None) or {}).get(0)
    if luma is None:
        return "none"
    s = sorted(luma)
    best = min(range(1, 101), key=lambda q: sum(abs(a - b) for a, b in zip(s, sorted(expected_luma_table(q)))))
    return str(best) if s == sorted(expected_luma_table(best)) else f"~{best}"


def subsampling(im: Image.Image) -> str:
    layer = getattr(im, "layer", None)
    if not layer or len(layer) < 3:
        return "gray"
    return {(1, 1): "4:4:4", (2, 1): "4:2:2", (2, 2): "4:2:0"}.get(tuple(layer[0][1:3]), str(layer[0][1:3]))


def find_ref_splits(p):
    if p in (None, "", "none"):
        return None
    if p != "auto":
        return Path(p)
    hits = sorted({h.parent for h in KAGGLE_INPUT.rglob("findit2_clean_train.txt")})
    if len(hits) != 1:
        raise SystemExit(f"[ERROR] --ref-splits auto: expected one notebook-01 splits/ dir under /kaggle/input, got {hits}. "
                         f"Add Input nb01-prep (or pass the path / 'none').")
    print(f"[auto] notebook-01 splits: {hits[0]}")
    return hits[0]


def read_list(p: Path) -> list[str]:
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def contact_sheet(rows, path: Path, n=8, tile=192):
    rows = rows[:n]
    if not rows:
        return
    sheet = Image.new("RGB", (2 * tile, tile * len(rows)), "white")
    for r, (img_p, msk_p) in enumerate(rows):
        im = Image.open(img_p).convert("RGB").resize((tile, tile))
        m = np.array(Image.open(msk_p).convert("L").resize((tile, tile), Image.NEAREST)) > 127
        ov = np.array(im).copy()
        ov[m] = (0.5 * ov[m] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
        sheet.paste(im, (0, r * tile))
        sheet.paste(Image.fromarray(ov), (tile, r * tile))
        ImageDraw.Draw(sheet).text((4, r * tile + 2), Path(img_p).stem, fill=(0, 0, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsroie-root", default="auto")
    ap.add_argument("--splits-dir", type=Path, required=True, help="output of split_findit2_ids.py (tsroie_*.txt)")
    ap.add_argument("--ref-splits", default="none",
                    help="notebook-01 splits/ dir ('auto' = search /kaggle/input): findit2_clean_*.txt must be identical")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--no-expect", action="store_true", help="skip the 998/255/326 count check (local fixtures)")
    args = ap.parse_args()

    root = resolve_tsroie_root(args.tsroie_root)
    if root is None or not root.exists():
        raise SystemExit("[ERROR] T-SROIE not found. Add Input the private T-SROIE dataset (folder with images/ + masks/).")
    fails, warns = [], []
    rep = {"tsroie_root": str(root), "splits": {}, "source_qf": {}, "subsampling": {}, "image_size": {},
           "mask_values": {}, "mask_fraction": {}, "empty_masks": [], "copied": {}, "skipped_existing": 0}

    # 1. findit2 clean lists must equal notebook 01's (else LaMa/SD/AnyText and T-SROIE splits could disagree)
    ref = find_ref_splits(args.ref_splits)
    if ref is not None:
        for s in SPLITS:
            a, b = read_list(args.splits_dir / f"findit2_clean_{s}.txt"), read_list(ref / f"findit2_clean_{s}.txt")
            if a != b:
                fails.append(f"findit2_clean_{s}.txt differs from notebook 01 ({len(a)} vs {len(b)} names)")
        rep["ref_splits"] = str(ref)

    # 2. split lists
    lists = {s: read_list(args.splits_dir / f"tsroie_{s}.txt") for s in SPLITS}
    seen = Counter(n for s in SPLITS for n in lists[s])
    dup = [n for n, c in seen.items() if c > 1]
    if dup:
        fails.append(f"{len(dup)} T-SROIE names in several splits, e.g. {dup[:3]}")
    for s in SPLITS:
        rep["splits"][s] = len(lists[s])
        if not args.no_expect and len(lists[s]) != EXPECTED[s]:
            fails.append(f"tsroie {s}: {len(lists[s])} images, expected {EXPECTED[s]} (wrong/partial upload?)")

    # 3. per-pair checks + byte-exact copy
    sheet_rows = []
    for s in SPLITS:
        qf, sub, size, mval, frac = Counter(), Counter(), Counter(), Counter(), []
        n_ok = 0
        for name in lists[s]:
            img_p = root / "images" / name
            msk_p = root / "masks" / f"{Path(name).stem}.png"
            try:
                with Image.open(img_p) as im:
                    if im.format != "JPEG":
                        fails.append(f"{s}/{name}: image format {im.format}"); continue
                    qf[estimate_qf(im)] += 1
                    sub[subsampling(im)] += 1
                    isz = im.size
                size[f"{isz[0]}x{isz[1]}"] += 1
                if not msk_p.exists():
                    fails.append(f"{s}/{name}: mask missing ({msk_p.name})"); continue
                with Image.open(msk_p) as mm:
                    m = np.array(mm.convert("L"))
                if m.shape[::-1] != isz:
                    fails.append(f"{s}/{name}: mask {m.shape[::-1]} != image {isz}"); continue
            except Exception as exc:  # truncated/corrupt file
                fails.append(f"{s}/{name}: unreadable ({type(exc).__name__}: {exc})"); continue
            vals = np.unique(m)
            mval["binary" if set(vals.tolist()) <= {0, 255} or set(vals.tolist()) <= {0, 1} else "graded"] += 1
            f = float((m > 127).mean()) if m.max() > 1 else float((m > 0).mean())
            frac.append(f)
            if f == 0:
                rep["empty_masks"].append(f"{s}/{name}")
            for src, dst in [(img_p, args.out / "tsroie" / s / "images" / name),
                             (msk_p, args.out / "tsroie" / s / "masks" / msk_p.name)]:
                if dst.exists() and dst.stat().st_size == src.stat().st_size:
                    rep["skipped_existing"] += 1
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
            n_ok += 1
            if s == "test" and len(sheet_rows) < 8 and f > 0:
                sheet_rows.append((img_p, msk_p))
        rep["copied"][s] = n_ok
        rep["source_qf"][s] = dict(sorted(qf.items()))
        rep["subsampling"][s] = dict(sub)
        rep["image_size"][s] = dict(size)
        rep["mask_values"][s] = dict(mval)
        if frac:
            a = np.array(frac)
            rep["mask_fraction"][s] = {"mean": round(float(a.mean()), 4), "median": round(float(np.median(a)), 4),
                                       "min": round(float(a.min()), 4), "max": round(float(a.max()), 4)}
        print(f"[tsroie] {s}: {n_ok}/{len(lists[s])} ok | QF {dict(qf.most_common(4))} | {dict(sub)} | sizes {dict(size)}",
              flush=True)

    if rep["empty_masks"]:
        warns.append(f"{len(rep['empty_masks'])} masks are empty (image has no tampered pixel), e.g. {rep['empty_masks'][:3]}")
    if any(v.get("graded") for v in rep["mask_values"].values()):
        warns.append("some masks are not strictly binary (anti-aliased?) -> evaluation must threshold at 127")
    rep["warnings"], rep["failures"], rep["n_failures"] = warns, fails[:50], len(fails)
    (args.out / "qa").mkdir(parents=True, exist_ok=True)
    (args.out / "qa" / "tsroie_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    contact_sheet(sheet_rows, args.out / "qa" / "tsroie_contact_sheet.png")
    print(json.dumps({k: rep[k] for k in ("splits", "copied", "source_qf", "subsampling", "mask_values",
                                          "mask_fraction")}, indent=1))
    for w in warns:
        print("[WARN]", w)
    if fails:
        print("[FAIL] " + "\n[FAIL] ".join(fails[:20]))
        sys.exit(1)
    print(f"[OK] T-SROIE checked and copied -> {args.out / 'tsroie'}")


if __name__ == "__main__":
    main()
