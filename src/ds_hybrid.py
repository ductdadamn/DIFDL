"""Hybrid 60/40 Multi-Generator DataLoader for Mốc 1 & Mốc 2 (100% Document/Receipt).

Combines:
  - 60% Receipt AI (Seen AI, ID-disjoint via findit2):
      * T-SROIE_test (998 train / 255 val) — SRNet GAN Replacement
      * LaMa-FindIt2 (1,000 train / 200 val) — FFC CNN Removal
      * SD-1.5 Inpainting (500 train / 100 val) — Latent Diffusion Removal
  - 40% DocTamperV1-TrainingSet (default 1,800 samples/epoch) — Replay Buffer

Enforces:
  1. Zero Data Leakage verified across train / val / test receipt IDs.
  2. Uniform JPEG augmentation (min_qf=65 from Epoch 1) across ALL sources
     (including JPEG-95 T-SROIE and PNG LaMa/SD-1.5) to prevent format shortcuts.
  3. Binary GT thresholding (>127) to handle 17 anti-aliased T-SROIE masks.
  4. Binary PNG ocr_mask loading synchronized with Albumentations geometric transforms.
  5. Safe QT lookup covering QF 50..100 (clamped 0..63 for FPH.qt_proj Embedding(64, 16)).
  6. Lazy LMDB open per worker process so num_workers > 0 works safely.
"""

from __future__ import annotations

import io
import os.path as op
import pickle
from copy import deepcopy
from pathlib import Path
from random import randint, random
from typing import Dict, List, Optional, Tuple

import albumentations as A
import cv2
import lmdb
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

import cfg
from ds import (
    AlignCrop,
    NonAlignCrop,
    bbox_2_mask,
    img_totsr,
    load_data,
    load_or_fallback_bboxes,
    mask_totsr,
    multi_jpeg,
)


def extract_receipt_id(name: str) -> str:
    """Extract canonical findit2 receipt ID (e.g. X51006619709) from any filename."""
    stem = Path(name).stem
    for prefix in (
        "lama_rem_",
        "sd15_rem_",
        "anytext_rep_",
        "anytext_ins_",
        "td2_rep_",
        "td2_ins_",
    ):
        if stem.startswith(prefix):
            stem = stem[len(prefix):]
            break
    for sp in ("train_", "val_", "test_"):
        if stem.startswith(sp):
            stem = stem[len(sp):]
            break
    return stem.split("_")[0]


def resolve_data_roots(
    repo_root: Path,
    data_synth_root: Optional[Path] = None,
    ocr_root: Optional[Path] = None,
    tsroie_root: Optional[Path] = None,
) -> Tuple[Path, Path, Optional[Path]]:
    """Locate data_synth/, ocr_mask/, and T-SROIE_test/ directories automatically."""
    repo_root = Path(repo_root)

    if data_synth_root is None:
        candidates = [
            repo_root / "data_synth",
            repo_root / "difdl_data_ocr_20261130" / "data_synth",
            repo_root / "difdl-synth-v2" / "data_synth",
        ]
        for cand in candidates:
            if (cand / "lama").is_dir() and (cand / "splits").is_dir():
                data_synth_root = cand
                break
        if data_synth_root is None:
            raise FileNotFoundError(
                "Could not locate data_synth/ (checked data_synth/, difdl_data_ocr_20261130/data_synth/, difdl-synth-v2/data_synth/)"
            )
    data_synth_root = Path(data_synth_root)

    if ocr_root is None:
        candidates = [
            data_synth_root.parent / "ocr_mask",
            repo_root / "ocr_mask",
            repo_root / "difdl_data_ocr_20261130" / "ocr_mask",
        ]
        for cand in candidates:
            if cand.is_dir():
                ocr_root = cand
                break
        if ocr_root is None:
            raise FileNotFoundError("Could not locate ocr_mask/ directory.")
    ocr_root = Path(ocr_root)

    if tsroie_root is None:
        if (data_synth_root / "tsroie" / "train" / "images").is_dir():
            tsroie_root = data_synth_root / "tsroie"
        elif (repo_root / "T-SROIE_test" / "images").is_dir():
            tsroie_root = repo_root / "T-SROIE_test"
    else:
        tsroie_root = Path(tsroie_root)

    return data_synth_root, ocr_root, tsroie_root


def build_qt_lookup(qt_path: str | Path, min_qf: int = 50) -> Dict[int, torch.LongTensor]:
    """Load DocTamper qt_table.pk (QF 75..100) and fill QF min_qf..74 with exact Pillow IJG row-major 8x8 tables."""
    with open(qt_path, "rb") as f:
        raw_pk = pickle.load(f)

    qts: Dict[int, torch.LongTensor] = {}
    for q, tbl in raw_pk.items():
        qts[int(q)] = torch.LongTensor(tbl).clamp(0, 63)

    dummy_im = Image.new("RGB", (16, 16), (128, 128, 128))
    for q in range(min(min_qf, 74), 101):
        if q in qts:
            continue
        buf = io.BytesIO()
        dummy_im.save(buf, format="JPEG", quality=int(q))
        buf.seek(0)
        with Image.open(buf) as im_q:
            q64 = im_q.quantization.get(0)
            q8 = np.array(q64, dtype=np.int64).reshape(8, 8)
        qts[int(q)] = torch.from_numpy(q8).clamp(0, 63)

    return qts


def _read_lines(path: Path) -> List[str]:
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def collect_receipt_records(
    split: str,
    data_synth_root: Path,
    ocr_root: Path,
    tsroie_root: Optional[Path] = None,
) -> List[Dict]:
    """Collect (img_path, mask_path, ocr_path, source, receipt_id) tuples for a split."""
    assert split in ("train", "val", "test"), f"Invalid split: {split}"
    records: List[Dict] = []

    # 1. T-SROIE (either packed data_synth/tsroie/<split>/ or raw T-SROIE_test/ + splits/tsroie_<split>.txt)
    packed_ts_dir = data_synth_root / "tsroie" / split
    if (packed_ts_dir / "images").is_dir():
        for img_p in sorted((packed_ts_dir / "images").glob("*")):
            if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                continue
            stem = img_p.stem
            mask_p = packed_ts_dir / "masks" / f"{stem}.png"
            ocr_p = ocr_root / "tsroie" / split / "images" / f"{stem}.png"
            if not ocr_p.is_file():
                ocr_p = ocr_root / "T-SROIE_test" / f"{stem}.png"
            if not mask_p.is_file():
                raise FileNotFoundError(f"Missing T-SROIE mask: {mask_p}")
            if not ocr_p.is_file():
                raise FileNotFoundError(f"Missing T-SROIE ocr_mask: {ocr_p}")
            records.append(
                {
                    "img_path": str(img_p),
                    "mask_path": str(mask_p),
                    "ocr_path": str(ocr_p),
                    "source": "tsroie",
                    "img_name": stem,
                    "receipt_id": extract_receipt_id(stem),
                }
            )
    else:
        split_file = data_synth_root / "splits" / f"tsroie_{split}.txt"
        if not split_file.is_file() or tsroie_root is None or not (tsroie_root / "images").is_dir():
            raise FileNotFoundError(
                f"Cannot find T-SROIE split ({split_file}) or T-SROIE_test/images ({tsroie_root})"
            )
        for fname in _read_lines(split_file):
            stem = Path(fname).stem
            img_p = tsroie_root / "images" / fname
            mask_p = tsroie_root / "masks" / f"{stem}.png"
            ocr_p = ocr_root / "T-SROIE_test" / f"{stem}.png"
            if not ocr_p.is_file():
                ocr_p = ocr_root / "tsroie" / split / "images" / f"{stem}.png"
            if not img_p.is_file():
                raise FileNotFoundError(f"Missing T-SROIE image: {img_p}")
            if not mask_p.is_file():
                raise FileNotFoundError(f"Missing T-SROIE mask: {mask_p}")
            if not ocr_p.is_file():
                raise FileNotFoundError(f"Missing T-SROIE ocr_mask: {ocr_p}")
            records.append(
                {
                    "img_path": str(img_p),
                    "mask_path": str(mask_p),
                    "ocr_path": str(ocr_p),
                    "source": "tsroie",
                    "img_name": stem,
                    "receipt_id": extract_receipt_id(stem),
                }
            )

    # 2. LaMa & SD-1.5 Removal (only images/ + masks/; NEVER pristine/ or raw/)
    for gen in ("lama", "sd15"):
        img_dir = data_synth_root / gen / split / "images"
        mask_dir = data_synth_root / gen / split / "masks"
        ocr_dir = ocr_root / gen / split / "images"
        if not img_dir.is_dir():
            raise FileNotFoundError(f"Missing {gen} {split} images dir: {img_dir}")
        for img_p in sorted(img_dir.glob("*.png")):
            stem = img_p.stem
            mask_p = mask_dir / f"{stem}.png"
            ocr_p = ocr_dir / f"{stem}.png"
            if not mask_p.is_file():
                raise FileNotFoundError(f"Missing {gen} mask: {mask_p}")
            if not ocr_p.is_file():
                raise FileNotFoundError(f"Missing {gen} ocr_mask: {ocr_p}")
            records.append(
                {
                    "img_path": str(img_p),
                    "mask_path": str(mask_p),
                    "ocr_path": str(ocr_p),
                    "source": gen,
                    "img_name": stem,
                    "receipt_id": extract_receipt_id(stem),
                }
            )

    return records


def verify_zero_leakage(
    train_records: List[Dict],
    val_records: List[Dict],
    splits_dir: Optional[Path] = None,
) -> Dict[str, int]:
    """Assert zero receipt_id overlap across train, val, and test splits."""
    train_ids = {r["receipt_id"] for r in train_records}
    val_ids = {r["receipt_id"] for r in val_records}

    overlap_tv = sorted(train_ids & val_ids)
    assert not overlap_tv, f"Data leakage between train and val receipt IDs: {overlap_tv[:5]}"

    test_ids = set()
    if splits_dir is not None and splits_dir.is_dir():
        for fn in ("tsroie_test.txt", "findit2_clean_test.txt"):
            p = splits_dir / fn
            if p.is_file():
                test_ids.update(extract_receipt_id(ln) for ln in _read_lines(p))

    overlap_tt = sorted(train_ids & test_ids)
    overlap_vt = sorted(val_ids & test_ids)
    assert not overlap_tt, f"Data leakage between train and test receipt IDs: {overlap_tt[:5]}"
    assert not overlap_vt, f"Data leakage between val and test receipt IDs: {overlap_vt[:5]}"

    return {
        "train_receipt_ids": len(train_ids),
        "val_receipt_ids": len(val_ids),
        "test_receipt_ids": len(test_ids),
    }


def _get_hybrid_align_aug(img_size: int) -> A.Compose:
    return A.Compose(
        [
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_REFLECT_101, p=1.0),
            AlignCrop(img_size, img_size, p=1.0),
            A.OneOf(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.Transpose(p=0.5),
                ],
                p=1.0,
            ),
            A.OneOf(
                [
                    A.Downscale(scale_range=(0.5, 0.99), p=0.5),
                    A.OneOf(
                        [
                            A.RandomBrightnessContrast(p=1.0),
                            A.RandomGamma(p=1.0),
                            A.RandomToneCurve(p=1.0),
                            A.Sharpen(p=1.0),
                        ],
                        p=1.0,
                    ),
                ],
                p=0.5,
            ),
        ],
        p=1.0,
        additional_targets={"ocr_mask": "mask"},
    )


def _get_hybrid_non_align_aug(img_size: int) -> A.Compose:
    return A.Compose(
        [
            A.RandomScale(scale_limit=(-0.45, 0.5), p=0.5),
            A.PadIfNeeded(min_height=img_size, min_width=img_size, border_mode=cv2.BORDER_REFLECT_101, p=1.0),
            NonAlignCrop(img_size, img_size, p=1.0),
            A.Compose(
                [
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.5),
                    A.RandomRotate90(p=0.5),
                    A.Transpose(p=0.5),
                ],
                p=1.0,
            ),
            A.OneOf(
                [
                    A.GaussianBlur(blur_limit=(3, 9), sigma_limit=(0.5, 0.9), p=0.5),
                    A.OneOf(
                        [
                            A.GaussNoise(p=1.0),
                            A.ISONoise(p=1.0),
                        ],
                        p=0.5,
                    ),
                    A.OneOf(
                        [
                            A.RandomBrightnessContrast(p=1.0),
                            A.RandomGamma(p=1.0),
                            A.RandomToneCurve(p=1.0),
                            A.Sharpen(p=1.0),
                        ],
                        p=0.5,
                    ),
                ],
                p=0.5,
            ),
        ],
        p=1.0,
        additional_targets={"ocr_mask": "mask"},
    )


class HybridReceiptTrainDs(Dataset):
    """60% Receipt AI (T-SROIE + LaMa + SD-1.5) / 40% DocTamperV1 training dataset."""

    def __init__(
        self,
        receipt_records: List[Dict],
        doctamper_root: Path,
        qt_lookup: Dict[int, torch.LongTensor],
        doctamper_per_epoch: int = 1800,
        min_qf: int = 65,
        img_size: int = 256,
        seed: int = 42,
    ):
        self.receipt_records = list(receipt_records)
        self.lmdb_path = op.join(str(doctamper_root), "DocTamperV1", "DocTamperV1-TrainingSet")
        self.ocr_dir = op.join(str(doctamper_root), "DocTamperData", "TrainingSet", "char_seg")
        self._lmdb_env = None

        probe = lmdb.open(self.lmdb_path, max_readers=8, readonly=True, lock=False, readahead=False, meminit=False)
        with probe.begin(write=False) as txn:
            self.doctamper_total = int(txn.get(b"num-samples"))
        probe.close()

        self.qts = qt_lookup
        self.doctamper_per_epoch = int(doctamper_per_epoch)
        self.min_qf = int(min_qf)
        self.img_size = int(img_size)
        self.seed = int(seed)

        self.align_aug = _get_hybrid_align_aug(self.img_size)
        self.non_align_aug = _get_hybrid_non_align_aug(self.img_size)
        self.img_totsr = img_totsr
        self.mask_totsr = mask_totsr

        self.cur_epoch = 1
        self.doctamper_indices: List[int] = []
        self.set_epoch(1)

    def _get_lmdb(self):
        if self._lmdb_env is None:
            self._lmdb_env = lmdb.open(
                self.lmdb_path,
                max_readers=64,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
            )
        return self._lmdb_env

    def set_epoch(self, epoch: int):
        self.cur_epoch = int(epoch)
        if self.doctamper_per_epoch > 0:
            rng = np.random.default_rng(self.seed + self.cur_epoch)
            n = min(self.doctamper_per_epoch, self.doctamper_total)
            self.doctamper_indices = rng.choice(self.doctamper_total, size=n, replace=False).tolist()
        else:
            self.doctamper_indices = []

    def __len__(self) -> int:
        return len(self.receipt_records) + len(self.doctamper_indices)

    def _load_receipt_item(self, rec: Dict):
        bgr = cv2.imread(rec["img_path"], cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {rec['img_path']}")
        img_np = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        raw_m = cv2.imread(rec["mask_path"], cv2.IMREAD_GRAYSCALE)
        if raw_m is None:
            raise FileNotFoundError(f"Failed to read mask: {rec['mask_path']}")
        # Threshold > 127 handles 17 anti-aliased T-SROIE masks cleanly
        mask = (raw_m > 127).astype(np.uint8)

        raw_ocr = cv2.imread(rec["ocr_path"], cv2.IMREAD_GRAYSCALE)
        if raw_ocr is None:
            raise FileNotFoundError(f"Failed to read ocr_mask: {rec['ocr_path']}")
        ocr_mask = (raw_ocr > 0).astype(np.uint8)

        return img_np, mask, ocr_mask, rec["img_name"], rec["source"]

    def _load_doctamper_item(self, real_idx: int):
        env = self._get_lmdb()
        img_name = "%06d" % real_idx
        with env.begin(write=False) as txn:
            img_pil, mask = load_data(real_idx, txn)
        img_np = np.array(img_pil.convert("RGB"))
        c_bbox = load_or_fallback_bboxes(img_np, self.ocr_dir, img_name)
        h, w = mask.shape[:2]
        ocr_mask = bbox_2_mask(c_bbox, h, w).astype(np.uint8)
        return img_np, mask.astype(np.uint8), ocr_mask, img_name, "doctamper"

    def __getitem__(self, idx: int):
        n_receipt = len(self.receipt_records)
        if idx < n_receipt:
            img_np, mask, ocr_mask, img_name, source = self._load_receipt_item(self.receipt_records[idx])
        else:
            real_idx = self.doctamper_indices[idx - n_receipt]
            img_np, mask, ocr_mask, img_name, source = self._load_doctamper_item(real_idx)

        if random() > 0.5:
            aug_fn = self.align_aug
            is_align = True
        else:
            aug_fn = self.non_align_aug
            is_align = False

        aug_out = aug_fn(image=img_np, mask=mask, ocr_mask=ocr_mask)
        img_aug = aug_out["image"]
        mask_aug = (aug_out["mask"] > 0).astype(np.uint8)
        ocr_aug = (aug_out["ocr_mask"] > 0).astype(np.uint8)

        # Apply JPEG compression uniformly across ALL sources from Epoch 1 (prevents T-SROIE QF95 vs PNG shortcut)
        num_jpeg = randint(1, 3)
        dct, img_jpeg, qfs = multi_jpeg(
            deepcopy(Image.fromarray(img_aug)),
            num_jpeg=num_jpeg,
            min_qf=self.min_qf,
            upper_bound=100,
        )
        qf = int(qfs[-1])
        qt = self.qts[qf]

        img_t = self.img_totsr(img_jpeg)
        mask_t = self.mask_totsr(image=mask_aug.copy())["image"]
        ocr_t = self.mask_totsr(image=ocr_aug.copy())["image"]

        return {
            "img": img_t,
            "dct": np.clip(np.abs(dct), 0, 20),
            "qt": qt.clamp(0, 63),
            "mask": mask_t.long(),
            "ocr_mask": ocr_t.long(),
            "img_name": img_name,
            "min_qf": self.min_qf,
            "is_align": is_align,
            "source": source,
        }


class ReceiptValDs(Dataset):
    """Validation dataset for T-SROIE, LaMa, or SD-1.5 (compatible with src.ds.pad_collate)."""

    def __init__(
        self,
        records: List[Dict],
        qt_lookup: Dict[int, torch.LongTensor],
        val_max_size: int = 512,
        limit: int = 0,
    ):
        self.records = list(records)[:limit] if limit > 0 else list(records)
        self.qts = qt_lookup
        self.val_max_size = int(val_max_size)
        self.img_totsr = img_totsr
        self.mask_totsr = mask_totsr
        self.resize_func = A.Compose(
            [A.LongestMaxSize(self.val_max_size, p=1.0)],
            additional_targets={"mask2": "mask"},
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        bgr = cv2.imread(rec["img_path"], cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read val image: {rec['img_path']}")
        img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]

        raw_m = cv2.imread(rec["mask_path"], cv2.IMREAD_GRAYSCALE)
        if raw_m is None:
            raise FileNotFoundError(f"Failed to read val mask: {rec['mask_path']}")
        mask = (raw_m > 127).astype(np.uint8)

        raw_ocr = cv2.imread(rec["ocr_path"], cv2.IMREAD_GRAYSCALE)
        if raw_ocr is None:
            raise FileNotFoundError(f"Failed to read val ocr_mask: {rec['ocr_path']}")
        ocr_mask = (raw_ocr > 0).astype(np.uint8)

        if h > self.val_max_size or w > self.val_max_size:
            aug = self.resize_func(image=img, mask=mask, mask2=ocr_mask)
            img, mask, ocr_mask = aug["image"], aug["mask"], aug["mask2"]

        dct, img_jpeg, qfs = multi_jpeg(
            deepcopy(Image.fromarray(img)),
            num_jpeg=-1,
            min_qf=-1,
            upper_bound=-1,
            jpeg_record=[100],
        )
        qt = self.qts[int(qfs[-1])]
        img_t = self.img_totsr(img_jpeg)
        mask_t = self.mask_totsr(image=mask.copy())["image"]
        ocr_t = self.mask_totsr(image=ocr_mask.copy())["image"]

        return {
            "img": img_t,
            "dct": np.clip(np.abs(dct), 0, 20),
            "qt": qt.clamp(0, 63),
            "mask": mask_t.long(),
            "ocr_mask": ocr_t.long(),
            "img_name": rec["img_name"],
        }
