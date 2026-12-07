#!/usr/bin/env python3
"""Build a leakage-free CSV manifest for MEFNet_V1 from DIFDL datasets.

Reads splits and synthesized datasets from `data_synth/` and `T-SROIE_test/` and writes
a CSV matching `MEFNet_V1/run.py` schema:
    image,mask,source_id,split,generator,operation

Usage:
    python build_difdl_manifest.py
    python build_difdl_manifest.py --out difdl_manifest.csv
"""

from __future__ import annotations

import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple


def extract_source_id(name: str) -> str:
    """Extract canonical findit2 receipt ID (e.g. X51006619709) from a filename."""
    stem = Path(name).stem
    for prefix in (
        "lama_rem_",
        "sd15_rem_",
        "anytext_rep_",
        "anytext_ins_",
        "td2_rep_",
        "td2_ins_",
        "td2_",
    ):
        if stem.startswith(prefix):
            stem = stem[len(prefix) :]
            break
    for sp in ("train_", "val_", "test_"):
        if stem.startswith(sp):
            stem = stem[len(sp) :]
            break
    return stem.split("_")[0]


def find_mask_for_tsroie(masks_dir: Path, img_name: str) -> Path:
    stem = Path(img_name).stem
    for ext in (".png", ".jpg", ".jpeg"):
        cand = masks_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Missing T-SROIE mask for {img_name} in {masks_dir}")


def collect_synth_split(
    gen_dir: Path,
    split: str,
    generator: str,
    default_op: str,
    include_pristine: bool = False,
) -> List[Tuple[Path, Path | None, str, str, str, str]]:
    rows: List[Tuple[Path, Path | None, str, str, str, str]] = []
    img_dir = gen_dir / split / "images"
    mask_dir = gen_dir / split / "masks"
    if not img_dir.is_dir():
        return rows

    for img_path in sorted(img_dir.glob("*.png")):
        mask_path = mask_dir / img_path.name
        if not mask_path.is_file():
            raise FileNotFoundError(f"Missing mask for {img_path}: {mask_path}")
        op = "insertion" if "_ins_" in img_path.stem else default_op
        sid = extract_source_id(img_path.name)
        rows.append((img_path, mask_path, sid, split, generator, op))

    if include_pristine:
        pristine_dir = gen_dir / split / "pristine"
        if pristine_dir.is_dir():
            for p_path in sorted(pristine_dir.glob("*.png")):
                sid = extract_source_id(p_path.name)
                rows.append((p_path, None, sid, split, "none", "clean"))
    return rows


def collect_tsroie_split(
    splits_dir: Path, tsroie_root: Path, split: str
) -> List[Tuple[Path, Path | None, str, str, str, str]]:
    split_file = splits_dir / f"tsroie_{split}.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing T-SROIE split file: {split_file}")

    img_dir = tsroie_root / "images" if (tsroie_root / "images").is_dir() else tsroie_root
    mask_dir = tsroie_root / "masks"
    rows: List[Tuple[Path, Path | None, str, str, str, str]] = []

    for line in split_file.read_text(encoding="utf-8").splitlines():
        name = line.strip()
        if not name:
            continue
        img_name = Path(name).name
        img_path = img_dir / img_name
        if not img_path.is_file():
            raise FileNotFoundError(f"Missing T-SROIE image: {img_path}")
        mask_path = find_mask_for_tsroie(mask_dir, img_name)
        sid = extract_source_id(img_name)
        rows.append((img_path, mask_path, sid, split, "srnet", "replacement"))
    return rows


def main() -> None:
    default_repo = Path(__file__).resolve().parents[2]
    default_out = Path(__file__).resolve().parent / "difdl_manifest.csv"

    ap = argparse.ArgumentParser(description="Build DIFDL manifest.csv for MEFNet_V1")
    ap.add_argument("--repo-root", type=Path, default=default_repo, help="Path to DIFDL repo root")
    ap.add_argument("--data-synth-root", type=Path, default=None, help="Path to data_synth/ (default: <repo>/data_synth)")
    ap.add_argument("--tsroie-root", type=Path, default=None, help="Path to T-SROIE_test/ (default: <repo>/T-SROIE_test)")
    ap.add_argument("--out", type=Path, default=default_out, help="Output CSV path")
    ap.add_argument("--absolute", action="store_true", help="Write absolute paths instead of paths relative to CSV")
    args = ap.parse_args()

    repo_root = args.repo_root.resolve()
    data_synth = (args.data_synth_root or (repo_root / "data_synth")).resolve()
    tsroie_root = (args.tsroie_root or (repo_root / "T-SROIE_test")).resolve()
    splits_dir = data_synth / "splits"
    out_csv = args.out.resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    for label, p in [("data_synth", data_synth), ("splits", splits_dir), ("T-SROIE_test", tsroie_root)]:
        if not p.is_dir():
            raise FileNotFoundError(f"Required directory '{label}' not found: {p}")

    raw_rows: List[Tuple[Path, Path | None, str, str, str, str]] = []
    for split in ("train", "val", "test"):
        raw_rows.extend(collect_tsroie_split(splits_dir, tsroie_root, split))
        raw_rows.extend(collect_synth_split(data_synth / "lama", split, "lama", "removal", include_pristine=True))
        raw_rows.extend(collect_synth_split(data_synth / "sd15", split, "sd15", "removal", include_pristine=False))

    # Unseen Test Set 2 generators (test only)
    raw_rows.extend(collect_synth_split(data_synth / "anytext", "test", "anytext", "replacement", include_pristine=False))
    raw_rows.extend(
        collect_synth_split(data_synth / "textdiffuser", "test", "textdiffuser", "replacement", include_pristine=False)
    )

    seen_images = set()
    sid_to_split: Dict[str, str] = {}
    csv_rows: List[Dict[str, str]] = []
    summary = Counter()

    for img_p, mask_p, sid, split, gen, op in raw_rows:
        img_abs = str(img_p.resolve())
        if img_abs in seen_images:
            raise ValueError(f"Duplicate image path detected: {img_abs}")
        seen_images.add(img_abs)

        prev_split = sid_to_split.get(sid)
        if prev_split is not None and prev_split != split:
            raise ValueError(f"Source ID leakage across splits: {sid} in both '{prev_split}' and '{split}'")
        sid_to_split[sid] = split

        img_val = img_abs if args.absolute else os.path.relpath(img_abs, out_csv.parent)
        if mask_p is None:
            mask_val = ""
        else:
            mask_abs = str(mask_p.resolve())
            mask_val = mask_abs if args.absolute else os.path.relpath(mask_abs, out_csv.parent)

        csv_rows.append(
            {
                "image": img_val,
                "mask": mask_val,
                "source_id": sid,
                "split": split,
                "generator": gen,
                "operation": op,
            }
        )
        summary[(split, gen, op)] += 1

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "mask", "source_id", "split", "generator", "operation"])
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"Wrote {len(csv_rows)} rows ({len(sid_to_split)} unique source_ids) to {out_csv}")
    for (split, gen, op), cnt in sorted(summary.items()):
        print(f"  {split:5s} | {gen:12s} | {op:11s} : {cnt}")


if __name__ == "__main__":
    main()
