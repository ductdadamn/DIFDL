#!/usr/bin/env python3
"""Extract binary text-region OCR masks (.png, lossless) via PaddleOCR PP-OCRv5_server_det.

All outputs are saved as lossless `.png` (<stem>.png) under `ocr_mask/` by default so
original reference datasets (`T-SROIE_test/`, `findit2/`) are never modified in-place.

Examples:
  # Run on all project datasets present on disk (resumable, skips existing .png)
  python src/seg_char.py --all-project --gpu 0

  # Run on a specific folder
  python src/seg_char.py --input-dir data_synth/textdiffuser/test/images \
                         --output-dir ocr_mask/textdiffuser/test
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ROOT = Path(__file__).resolve().parents[1]


class TextDetector:
    def __init__(self, score_thresh: float = 0.5):
        from paddleocr import TextDetection

        self.model = TextDetection(model_name="PP-OCRv5_server_det")
        self.score_thresh = score_thresh

    def get_mask(self, img_path: Path, save_path: Path) -> bool:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] Failed to read image: {img_path}", file=sys.stderr)
            return False
        h, w = img.shape[:2]

        output = self.model.predict(input=str(img_path), batch_size=1)
        mask = np.zeros((h, w), dtype=np.uint8)
        if output:
            res = output[0]
            polys = res.get("dt_polys", []) if isinstance(res, dict) else res["dt_polys"]
            scores = res.get("dt_scores", []) if isinstance(res, dict) else res["dt_scores"]
            for poly, score in zip(polys, scores):
                if float(score) > self.score_thresh:
                    cv2.fillPoly(mask, [np.asarray(poly, dtype=np.int32)], 1)

        save_path = save_path.with_suffix(".png")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), mask * 255)
        return True


def list_images(img_dir: Path) -> list[Path]:
    if not img_dir.is_dir():
        return []
    return sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)


def collect_project_jobs(
    repo_root: Path,
    ocr_root: Path,
    include_pristine: bool = True,
    include_stress: bool = True,
) -> list[tuple[str, list[Path], Path]]:
    """Build (job_name, image_paths, out_dir) for every dataset present in the workspace."""
    jobs: list[tuple[str, list[Path], Path]] = []

    # 1. T-SROIE_test (read-only original dataset -> save under ocr_mask/T-SROIE_test)
    tsroie_imgs = list_images(repo_root / "T-SROIE_test" / "images")
    if not tsroie_imgs:
        tsroie_imgs = list_images(repo_root / "T-SROIE_test")
    if tsroie_imgs:
        jobs.append(("T-SROIE_test", tsroie_imgs, ocr_root / "T-SROIE_test"))

    # 2. Pristine findit2/{val,test} clean receipts from split list if available
    split_clean_val = repo_root / "data_synth" / "splits" / "findit2_clean_val.txt"
    findit2_val_dir = repo_root / "findit2" / "val"
    if include_pristine and split_clean_val.is_file() and findit2_val_dir.is_dir():
        val_names = [ln.strip() for ln in split_clean_val.read_text(encoding="utf-8").splitlines() if ln.strip()]
        val_paths = [findit2_val_dir / Path(n).name for n in val_names if (findit2_val_dir / Path(n).name).is_file()]
        if val_paths:
            jobs.append(("findit2_clean_val", val_paths, ocr_root / "findit2" / "val"))

    split_clean_test = repo_root / "data_synth" / "splits" / "findit2_clean_test.txt"
    findit2_test_dir = repo_root / "findit2" / "test"
    if split_clean_test.is_file() and findit2_test_dir.is_dir():
        names = [ln.strip() for ln in split_clean_test.read_text(encoding="utf-8").splitlines() if ln.strip()]
        clean_paths = [findit2_test_dir / Path(n).name for n in names if (findit2_test_dir / Path(n).name).is_file()]
        if clean_paths:
            jobs.append(("findit2_clean_test", clean_paths, ocr_root / "findit2_clean_test"))
    elif findit2_test_dir.is_dir():
        jobs.append(("findit2_test", list_images(findit2_test_dir), ocr_root / "findit2_test"))

    # 3. Synthetic AI datasets under data_synth/
    synth_root = repo_root / "data_synth"
    for gen in ("lama", "sd15", "anytext", "textdiffuser", "commercial"):
        gen_dir = synth_root / gen
        if not gen_dir.is_dir():
            continue
        for split in ("train", "val", "test"):
            img_dir = gen_dir / split / "images"
            imgs = list_images(img_dir)
            if imgs:
                jobs.append((f"{gen}/{split}/images", imgs, ocr_root / gen / split / "images"))
            if gen == "commercial" and split == "test":
                full_dir = gen_dir / split / "full_regen"
                full_imgs = list_images(full_dir)
                if full_imgs:
                    jobs.append((f"{gen}/{split}/full_regen", full_imgs, ocr_root / gen / split / "full_regen"))
            if include_pristine and split in ("val", "test"):
                pr_dir = gen_dir / split / "pristine"
                pr_imgs = list_images(pr_dir)
                if pr_imgs:
                    jobs.append((f"{gen}/{split}/pristine", pr_imgs, ocr_root / gen / split / "pristine"))

    # 4. JPEG Stress Test datasets under data_synth_stress/
    stress_root = repo_root / "data_synth_stress"
    if include_stress and stress_root.is_dir():
        for gen_dir in sorted(p for p in stress_root.iterdir() if p.is_dir()):
            for qf_dir in sorted(p for p in gen_dir.iterdir() if p.is_dir() and p.name.startswith("test_qf")):
                for sub in ("images", "pristine"):
                    if sub == "pristine" and not include_pristine:
                        continue
                    sub_dir = qf_dir / sub
                    imgs = list_images(sub_dir)
                    if imgs:
                        rel = f"stress/{gen_dir.name}/{qf_dir.name}/{sub}"
                        jobs.append((rel, imgs, ocr_root / rel))

    return jobs


def collect_commercial_v2_pairs(
    commercial_root: Path,
    ocr_root: Path,
    include_pristine: bool = True,
) -> list[tuple[Path, Path]]:
    """Build explicit (image_path, save_path) pairs for Mỹ's commercial-test-v2 bundle."""
    import json

    root = commercial_root.resolve()
    if (root / "manifest_commercial.jsonl").is_file():
        data_synth = root
    elif (root / "data_synth" / "manifest_commercial.jsonl").is_file():
        data_synth = root / "data_synth"
    else:
        raise FileNotFoundError(
            f"manifest_commercial.jsonl not found under {root} or {root / 'data_synth'}"
        )

    out_dir = ocr_root.resolve() / "commercial"
    pairs: list[tuple[Path, Path]] = []
    manifest_jsonl = data_synth / "manifest_commercial.jsonl"
    for line in manifest_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        cid = str(item["case_id"]).strip()
        scen = str(item["scenario"]).strip()
        tool = str(item["tool"]).strip()
        lbl = int(item["label"])
        case_dir = data_synth / "commercial" / scen / tool / "test"

        img_p = case_dir / "images" / f"{cid}.png"
        if img_p.is_file():
            pairs.append((img_p, out_dir / f"{cid}.png"))

        if include_pristine and lbl == 1:
            pri_p = case_dir / "pristine" / f"{cid}.png"
            if pri_p.is_file():
                pairs.append((pri_p, out_dir / f"ctrl_{cid}.png"))
    return pairs


def main():
    ap = argparse.ArgumentParser(description="Extract lossless .png OCR masks with PaddleOCR PP-OCRv5_server_det")
    ap.add_argument("--gpu", default="0", help="CUDA_VISIBLE_DEVICES (default: 0)")
    ap.add_argument("--score-thresh", type=float, default=0.5)
    ap.add_argument("--all-project", action="store_true",
                    help="Process all datasets present in the repo and save under --ocr-root")
    ap.add_argument("--ocr-root", type=Path, default=ROOT / "ocr_mask",
                    help="Root output directory for --all-project (default: ocr_mask/)")
    ap.add_argument("--no-pristine", action="store_true", help="Skip pristine/ folders in --all-project")
    ap.add_argument("--no-stress", action="store_true", help="Skip data_synth_stress/ in --all-project")
    ap.add_argument("--input-dir", type=Path, default=None, help="Single input image folder")
    ap.add_argument("--output-dir", type=Path, default=None, help="Output folder for --input-dir")
    ap.add_argument(
        "--commercial-v2-root",
        type=Path,
        default=None,
        help="Extract OCR masks for Mỹ's commercial-test-v2 bundle (to <ocr-root>/commercial/)",
    )
    ap.add_argument("--overwrite", action="store_true", help="Re-generate even if target .png already exists")
    ap.add_argument("--limit", type=int, default=0, help="Process at most N pending images per job (0 = all)")
    args = ap.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    pair_jobs: list[tuple[str, list[tuple[Path, Path]], Path]] = []
    if args.all_project:
        for name, img_paths, out_dir in collect_project_jobs(
            ROOT,
            args.ocr_root.resolve(),
            include_pristine=not args.no_pristine,
            include_stress=not args.no_stress,
        ):
            pair_jobs.append((name, [(p, out_dir / f"{p.stem}.png") for p in img_paths], out_dir))
    elif args.commercial_v2_root is not None:
        ocr_root_res = args.ocr_root.resolve()
        pairs = collect_commercial_v2_pairs(
            args.commercial_v2_root,
            ocr_root_res,
            include_pristine=not args.no_pristine,
        )
        if pairs:
            pair_jobs.append(("commercial_v2", pairs, ocr_root_res / "commercial"))
    elif args.input_dir is not None:
        out_dir = args.output_dir or (args.input_dir.parent / "ocr")
        img_paths = list_images(args.input_dir)
        pair_jobs = [(str(args.input_dir), [(p, out_dir / f"{p.stem}.png") for p in img_paths], out_dir)]
    else:
        ap.error("Specify --all-project, --commercial-v2-root <dir>, or --input-dir <dir>")

    if not pair_jobs:
        print("[seg_char] No images found to process.")
        return

    detector = TextDetector(score_thresh=args.score_thresh)

    total_done = 0
    total_skipped = 0
    total_failed = 0
    for name, pairs, out_dir in pair_jobs:
        pending = []
        for src_path, save_path in pairs:
            if not args.overwrite and save_path.is_file():
                total_skipped += 1
                continue
            pending.append((src_path, save_path))

        if args.limit > 0:
            pending = pending[: args.limit]

        print(f"[seg_char] {name}: total={len(pairs)}, pending={len(pending)}, out={out_dir}")
        for img_path, save_path in tqdm(pending, desc=name):
            ok = detector.get_mask(img_path=img_path, save_path=save_path)
            if ok:
                total_done += 1
            else:
                total_failed += 1

    print(f"[seg_char] Finished: generated={total_done}, skipped={total_skipped}, failed={total_failed}")


if __name__ == "__main__":
    main()
