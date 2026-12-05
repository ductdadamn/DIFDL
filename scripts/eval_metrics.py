#!/usr/bin/env python3
"""Unified evaluation on the 4 receipt test sets (CSV #12, #13, #14, #15).

Modes
  --ckpt PATH      Run an ADCD-Net-family checkpoint: weights/ADCDNet.pth (zero-shot), Moc 1 best.pth,
                   Moc 2a/2b best.pth. The SRM branch and its mode are detected from the checkpoint.
  --pred-dir DIR   Score probability maps saved by another model (TruFor, DTD):
                   DIR/<subset>/<stem>.npy, float in [0,1], any size (resized to the GT mask).
                   Needs only numpy, opencv and scikit-learn. Subset names and image lists are
                   written to inventory.json (run --check-only first).

Test sets (layout of difdl-synth-v2 + ocr_mask/ from `src/seg_char.py --all-project`)
  TS1 seen     ts1/tsroie (326), ts1/lama (200), ts1/sd15 (200) + lama/sd15 pristine crops
  TS2 unseen   ts2/anytext (250), ts2/textdiffuser (249) + pristine crops; extra rows per op
  TS3 stress   ts3/findit2_clean (183 clean full receipts), ts3/qf{70,50}/<gen> (+ pristine)
  TS4 wild     --wild-root DIR with images/, optional masks/<stem>.png and pristine/;
               OCR masks in <ocr-root>/wild/{images,pristine}/

Metrics
  Pixel P/R/F1/IoU: per forged image that has a GT mask, prob > --pix-thr, averaged over images.
    Same formula as the Moc 1/2 validation, so test numbers are comparable with val numbers.
  Image score: max pixel prob ("max") and mean of the top --topk-frac pixels ("topk"). Both are
    reported because the Metrics Protocol (CSV #11) has not fixed one yet.
  AUC: forged vs the paired pristine crops (same size and format; a pristine crop shared by two
    generators is counted once), and vs the 183 clean receipts (auc_*_vs_clean183).
  TPR / FPR: share of forged / pristine images with score > --img-thr.

Model-mode input protocol (--dct-source)
  recompress (default): decode, re-encode at QF100, read DCT. Same as Moc 1/2 validation.
  native: a .jpg file gives its own DCT; its QF is matched against the training QT lookup.
    PNG files still use recompress. Pick one per report and use it for every model (DATA_SYNTH.md).

Outputs (exp_out/eval/<tag>/): per_image.csv, summary.csv, summary.json, inventory.json.

Usage
  python scripts/eval_metrics.py --self-test
  python scripts/eval_metrics.py --ckpt weights/ADCDNet.pth --check-only
  TMPDIR=/dev/shm python scripts/eval_metrics.py --ckpt weights/ADCDNet.pth --tag adcdnet_zeroshot
  TMPDIR=/dev/shm python scripts/eval_metrics.py --ckpt exp_out/moc1_finetune_6040/ckpt/best.pth
  python scripts/eval_metrics.py --pred-dir exp_out/preds/trufor --tag trufor_zeroshot
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
IMG_EXTS = {".png", ".jpg", ".jpeg"}
EPS = 1e-8
PIX_KEYS = ("precision", "recall", "f1", "iou")
SYNTH_GENS = ("lama", "sd15", "anytext", "textdiffuser")
EXPECTED_N = {
    "ts1/tsroie": 326, "ts1/lama": 200, "ts1/sd15": 200,
    "ts2/anytext": 250, "ts2/textdiffuser": 249, "ts3/findit2_clean": 183,
}


@dataclass
class Subset:
    name: str
    test_set: str
    label: int  # 1 = forged, 0 = pristine
    items: list
    pristine: str | None = None  # name of the paired pristine subset


# ----------------------------------------------------------------------------- discovery


def _list(d: Path) -> list:
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXTS) if d.is_dir() else []


def _read_lines(p: Path) -> list:
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _root(explicit, cands, flag):
    """An explicit path must exist (never silently replaced); otherwise the first existing candidate."""
    if explicit is not None:
        if not Path(explicit).is_dir():
            raise SystemExit(f"{flag} not found: {explicit}")
        return Path(explicit)
    return next((c for c in cands if c.is_dir()), None)


def _imread(path, flag=cv2.IMREAD_COLOR):
    im = cv2.imread(str(path), flag)
    if im is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return im


def _make_subset(name, ts, label, imgs, mask_dir, ocr_dirs, pristine=None, mask_optional=False):
    items = []
    for p in imgs:
        m = mask_dir / f"{p.stem}.png" if mask_dir is not None else None
        if m is not None and not m.is_file():
            if not mask_optional:
                raise FileNotFoundError(f"[{name}] missing GT mask: {m}")
            m = None
        ocr = next((d / f"{p.stem}.png" for d in ocr_dirs if (d / f"{p.stem}.png").is_file()), None)
        op = "replacement" if "_rep_" in p.stem else "insertion" if "_ins_" in p.stem else ""
        items.append({"img": p, "mask": m, "ocr": ocr, "op": op})
    return Subset(name, ts, label, items, pristine)


def discover(a):
    """Return (subsets, aggregates, skipped). Aggregates are (row name, test set, forged subset names)."""
    ds, ocr = a.data_synth_root, a.ocr_root or Path("__no_ocr__")
    subsets, aggs, skipped = [], [], []

    def add(sub):
        (subsets.append(sub) if sub.items else skipped.append(sub.name))

    def pair(ts, name, base, ocr_rel, mask_optional=False):
        pr_name = f"{name}_pristine" if _list(base / "pristine") else None
        add(_make_subset(name, ts, 1, _list(base / "images"), base / "masks", [ocr / ocr_rel / "images"],
                         pr_name, mask_optional))
        if pr_name:
            add(_make_subset(pr_name, ts, 0, _list(base / "pristine"), None, [ocr / ocr_rel / "pristine"]))

    if 1 in a.sets:
        ts_dir = ds / "tsroie" / "test"
        if (ts_dir / "images").is_dir():
            imgs, mdir = _list(ts_dir / "images"), ts_dir / "masks"
        else:  # raw T-SROIE_test/ + split list, same fallback as ds_hybrid.collect_receipt_records
            split = ds / "splits" / "tsroie_test.txt"
            raw = REPO / "T-SROIE_test"
            imgs = [raw / "images" / n for n in _read_lines(split)] if split.is_file() and (raw / "images").is_dir() else []
            mdir = raw / "masks"
        add(_make_subset("ts1/tsroie", "TS1", 1, imgs, mdir, [ocr / "tsroie" / "test" / "images", ocr / "T-SROIE_test"]))
        for g in ("lama", "sd15"):
            pair("TS1", f"ts1/{g}", ds / g / "test", f"{g}/test")
        aggs.append(("ts1/lama+sd15", "TS1", ["ts1/lama", "ts1/sd15"]))

    if 2 in a.sets:
        for g in ("anytext", "textdiffuser"):
            pair("TS2", f"ts2/{g}", ds / g / "test", f"{g}/test")
        aggs.append(("ts2/anytext+textdiffuser", "TS2", ["ts2/anytext", "ts2/textdiffuser"]))

    if 3 in a.sets:
        split = ds / "splits" / "findit2_clean_test.txt"
        imgs = [a.findit2_root / "test" / Path(n).name for n in _read_lines(split)] if split.is_file() else []
        lost = [p for p in imgs if not p.is_file()]
        if lost and len(lost) < len(imgs):
            raise FileNotFoundError(f"[ts3/findit2_clean] {len(lost)} listed receipts missing, e.g. {lost[0]}")
        add(_make_subset("ts3/findit2_clean", "TS3", 0, [] if lost else imgs, None,
                         [ocr / "findit2_clean_test", ocr / "findit2_test"]))
        for qf in (70, 50):
            for g in ("tsroie",) + SYNTH_GENS:
                pair("TS3", f"ts3/qf{qf}/{g}", a.stress_root / g / f"test_qf{qf}", f"stress/{g}/test_qf{qf}")
            # T-SROIE stress is a second compression (QF95 -> qf) and has no pristine: reported on its own row.
            aggs.append((f"ts3/qf{qf}/synth_all", "TS3", [f"ts3/qf{qf}/{g}" for g in SYNTH_GENS]))

    if 4 in a.sets:
        if a.wild_root is None:
            skipped.append("ts4/wild (no --wild-root)")
        else:
            pair("TS4", "ts4/wild", a.wild_root, "wild", mask_optional=True)

    if a.limit > 0:
        for s in subsets:
            s.items = s.items[: a.limit]
    return subsets, aggs, skipped


# ----------------------------------------------------------------------------- metrics


def pixel_scores(prob, gt, thr):
    """Same as compute_f1_iou in run_moc1/2 for one image: P, R, F1 of (P, R), IoU."""
    pred, gt = prob > thr, gt > 0
    tp, ps, gs = float((pred & gt).sum()), float(pred.sum()), float(gt.sum())
    p, r = tp / (ps + EPS), tp / (gs + EPS)
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r + EPS), "iou": tp / (ps + gs - tp + EPS)}


def image_row(sub, it, prob, gt, a):
    flat = prob.ravel().astype(np.float32)
    k = max(1, int(round(a.topk_frac * flat.size)))
    row = {
        "subset": sub.name, "test_set": sub.test_set, "label": sub.label, "name": it["img"].stem,
        "op": it["op"], "has_mask": int(gt is not None),
        "score_max": float(flat.max()), "score_topk": float(np.partition(flat, -k)[-k:].mean()),
        "pred_frac": float((flat > a.pix_thr).mean()), "pix_hash": "",
        **{key: None for key in PIX_KEYS},
    }
    if gt is not None:
        row.update(pixel_scores(prob, gt, a.pix_thr))
    if sub.label == 0:  # lama/sd15 (and anytext/textdiffuser) share pristine crops: dedupe by pixels
        row["pix_hash"] = hashlib.md5(_imread(it["img"], cv2.IMREAD_UNCHANGED).tobytes()).hexdigest()
    return row


def _mean(v):
    return float(np.mean(v)) if len(v) else None


def _auc(pos, neg, key):
    if not pos or not neg:
        return None
    return float(roc_auc_score([1] * len(pos) + [0] * len(neg), [r[key] for r in pos + neg]))


def summarize(name, ts, fakes, reals, clean, thr):
    reals = list({r["pix_hash"]: r for r in reals}.values())
    pix = [r for r in fakes if r["has_mask"]]
    row = {"row": name, "test_set": ts, "n_forged": len(fakes), "n_pixel": len(pix), "n_pristine": len(reals)}
    row.update({k: _mean([r[k] for r in pix]) for k in PIX_KEYS})
    for s in ("max", "topk"):
        key = f"score_{s}"
        row[f"auc_{s}"] = _auc(fakes, reals, key)
        row[f"auc_{s}_vs_clean183"] = _auc(fakes, clean, key)
        row[f"tpr_{s}"] = _mean([r[key] > thr for r in fakes])
        row[f"fpr_{s}"] = _mean([r[key] > thr for r in reals])
    return row


def build_summary(rows, subsets, aggs, thr):
    by = defaultdict(list)
    for r in rows:
        by[r["subset"]].append(r)
    pristine_of = {s.name: s.pristine for s in subsets}
    clean = by.get("ts3/findit2_clean", [])
    out = []
    for s in subsets:
        if s.label == 0:
            out.append(summarize(s.name, s.test_set, [], by[s.name], [], thr))
            continue
        reals = by.get(s.pristine, []) if s.pristine else []
        out.append(summarize(s.name, s.test_set, by[s.name], reals, clean, thr))
        for op in sorted({r["op"] for r in by[s.name]} - {""}):
            out.append(summarize(f"{s.name}[{op}]", s.test_set, [r for r in by[s.name] if r["op"] == op],
                                 reals, clean, thr))
    for name, ts, fake_names in aggs:
        names = [n for n in fake_names if by.get(n)]
        if len(names) < 2:
            continue
        fakes = [r for n in names for r in by[n]]
        reals = [r for n in names if pristine_of.get(n) for r in by[pristine_of[n]]]
        out.append(summarize(name, ts, fakes, reals, clean, thr))
    return out


# ----------------------------------------------------------------------------- inference


def match_qf(path, qt_sorted):
    """IJG QF whose clamped luma table holds the same values as the file's, order-free: the repo disagrees
    on Pillow's table order (src/get_qt.py says zigzag, ds_hybrid.build_qt_lookup says row-major), and the
    model must get the exact table it was trained with for that QF. Returns (qf, exact_match)."""
    with Image.open(path) as im:
        luma = (getattr(im, "quantization", None) or {}).get(0)
    if luma is None:
        return None, False
    s = sorted(min(int(v), 63) for v in luma)
    best = min(qt_sorted, key=lambda q: sum(abs(x - y) for x, y in zip(s, qt_sorted[q])))
    return best, s == qt_sorted[best]


class EvalDs:
    """Like ds_hybrid.ReceiptValDs, plus optional GT mask and native JPEG DCT (map-style, for DataLoader)."""

    def __init__(self, items, qts, max_size):
        import albumentations as A
        from ds import img_totsr, mask_totsr, multi_jpeg

        self.items, self.qts, self.max_size = items, qts, max_size
        self.img_totsr, self.mask_totsr, self.multi_jpeg = img_totsr, mask_totsr, multi_jpeg
        self.resize = A.Compose([A.LongestMaxSize(max_size, p=1.0)], additional_targets={"mask2": "mask"})

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        img = cv2.cvtColor(_imread(it["img"]), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        mask = (_imread(it["mask"], 0) > 127).astype(np.uint8) if it["mask"] else np.zeros((h, w), np.uint8)
        ocr = (_imread(it["ocr"], 0) > 0).astype(np.uint8)
        native = it.get("qf") is not None and max(h, w) <= self.max_size
        if max(h, w) > self.max_size:
            out = self.resize(image=img, mask=mask, mask2=ocr)
            img, mask, ocr = out["image"], out["mask"], out["mask2"]
        if native:
            from jpeg2dct.numpy import load

            dct_y, _, _ = load(str(it["img"]), normalized=False)
            r, c, _ = dct_y.shape
            dct = dct_y.reshape(r, c, 8, 8).transpose(0, 2, 1, 3).reshape(8 * r, 8 * c).astype(np.int32)
            with Image.open(it["img"]) as im:
                jpg = im.convert("L").convert("RGB")  # multi_jpeg also feeds the luma plane as RGB
            qt = self.qts[it["qf"]]
        else:
            dct, jpg, _ = self.multi_jpeg(Image.fromarray(img), num_jpeg=-1, min_qf=-1, upper_bound=-1,
                                          jpeg_record=[100])
            qt = self.qts[100]
        return {
            "img": self.img_totsr(jpg), "dct": np.clip(np.abs(dct), 0, 20), "qt": qt.clamp(0, 63),
            "mask": self.mask_totsr(image=mask)["image"].long(),
            "ocr_mask": self.mask_totsr(image=ocr)["image"].long(), "img_name": str(i),
        }


def run_model(a, subsets, info):
    sys.path.insert(0, str(REPO / "src"))
    import torch
    from torch.utils.data import DataLoader
    from tqdm import tqdm

    import cfg

    cfg.docres_ckpt_path = str(a.docres_ckpt)  # ADCDNet() loads DocRes in __init__; the ckpt overwrites it
    cfg.qt_path = str(a.doctamper_root / "exp_data" / "qt_table.pk")
    from ds import pad_collate
    from ds_hybrid import build_qt_lookup
    from model.model import ADCDNet, ADCDNetWithBGSRM

    obj = torch.load(str(a.ckpt), map_location="cpu", weights_only=False)
    sd = obj.get("model", obj.get("state_dict", obj))
    sd = {k[7:] if k.startswith("module.") else k: v for k, v in sd.items()}
    if any(k.startswith("srm_branch.") for k in sd):
        model = ADCDNetWithBGSRM(srm_mode=obj.get("srm_mode", "bgsrm"), trunc_threshold=obj.get("srm_trunc", 3.0),
                                 local_win=obj.get("srm_win", 9))
    else:
        model = ADCDNet()
    model.load_state_dict(sd, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    model.to(device).eval()
    info.update({"arch": type(model).__name__, "srm_mode": obj.get("srm_mode"), "ckpt_epoch": obj.get("epoch"),
                 "ckpt_val_scores": obj.get("val_scores"), "device": str(device)})
    print(f"[eval] {info['arch']} (srm_mode={info['srm_mode']}, epoch={info['ckpt_epoch']}) on {device}")

    qts = build_qt_lookup(cfg.qt_path, min_qf=1)
    if a.dct_source == "native":
        qt_sorted = {q: sorted(t.flatten().tolist()) for q, t in qts.items()}
        approx = 0
        for s in subsets:
            for it in s.items:
                if it["img"].suffix.lower() in (".jpg", ".jpeg"):
                    it["qf"], exact = match_qf(it["img"], qt_sorted)
                    approx += not exact
        info["native_qt_not_ijg"] = approx
        if approx:
            print(f"[eval] WARNING: {approx} JPEG files have a non-IJG luma table; using the nearest QF table.")

    for sub in subsets:
        dl = DataLoader(EvalDs(sub.items, qts, cfg.val_max_size), batch_size=a.bs, num_workers=a.workers,
                        collate_fn=pad_collate, pin_memory=device.type == "cuda")
        with torch.no_grad():
            for imgs, dcts, qt_b, masks, ocrs, names, sizes in tqdm(dl, desc=sub.name):
                with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    logits = model(imgs.to(device), dcts.to(device), qt_b.to(device), masks.to(device),
                                   ocrs.to(device), is_train=False)[0]
                probs = logits.float().softmax(1)[:, 1].cpu().numpy()
                for prob, m, (h, w), n in zip(probs, masks, sizes.tolist(), names):
                    if n == "padding":
                        continue
                    it = sub.items[int(n)]
                    yield sub, it, prob[:h, :w], (m[0, :h, :w].numpy() if it["mask"] is not None else None)


def pred_path(a, sub, it):
    return a.pred_dir / sub.name / f"{it['img'].stem}.npy"


def run_pred_dir(a, subsets):
    for sub in subsets:
        for it in sub.items:
            prob = np.load(pred_path(a, sub, it)).astype(np.float32).squeeze()
            if prob.ndim != 2 or prob.min() < 0 or prob.max() > 1:
                raise ValueError(f"{pred_path(a, sub, it)}: need a 2-D probability map in [0,1], got shape "
                                 f"{prob.shape}, range [{prob.min():.3f}, {prob.max():.3f}]")
            gt = None
            if it["mask"] is not None:
                gt = _imread(it["mask"], 0) > 127
                if prob.shape != gt.shape:
                    prob = cv2.resize(prob, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)
            yield sub, it, prob, gt


# ----------------------------------------------------------------------------- main


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Evaluate on the 4 receipt test sets (pixel F1/IoU, image AUC/FPR).")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--ckpt", type=Path, help="ADCD-Net / ADCDNetWithBGSRM checkpoint")
    src.add_argument("--pred-dir", type=Path, help="Saved prob maps: <dir>/<subset>/<stem>.npy")
    src.add_argument("--self-test", action="store_true", help="Check the metric code on a tiny fake dataset")
    ap.add_argument("--tag", default=None, help="Output folder name under exp_out/eval/")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--data-synth-root", type=Path, default=None, help="data_synth/ (auto-detected)")
    ap.add_argument("--stress-root", type=Path, default=None, help="data_synth_stress/ (auto-detected)")
    ap.add_argument("--ocr-root", type=Path, default=None, help="ocr_mask/ (auto-detected)")
    ap.add_argument("--findit2-root", type=Path, default=REPO / "findit2")
    ap.add_argument("--wild-root", type=Path, default=None, help="Test Set 4: images/, masks/ (optional), pristine/")
    ap.add_argument("--doctamper-root", type=Path, default=REPO / "doctamper_root", help="for exp_data/qt_table.pk")
    ap.add_argument("--docres-ckpt", type=Path, default=REPO / "weights" / "docres.pkl")
    ap.add_argument("--sets", default="1,2,3,4", help="Comma-separated test sets to run")
    ap.add_argument("--dct-source", choices=("recompress", "native"), default="recompress")
    ap.add_argument("--pix-thr", type=float, default=0.5)
    ap.add_argument("--img-thr", type=float, default=0.5)
    ap.add_argument("--topk-frac", type=float, default=0.01)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpu", default=None, help="CUDA_VISIBLE_DEVICES")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="Images per subset (smoke test)")
    ap.add_argument("--check-only", action="store_true", help="List subsets, check files, write inventory.json")
    a = ap.parse_args(argv)
    if not (a.ckpt or a.pred_dir or a.self_test):
        ap.error("give --ckpt, --pred-dir or --self-test")
    a.sets = {int(s) for s in a.sets.split(",") if s.strip()}

    a.data_synth_root = _root(a.data_synth_root, [REPO / "data_synth", REPO / "difdl_data_ocr_20261130" / "data_synth",
                                                  REPO / "difdl-synth-v2" / "data_synth"], "--data-synth-root")
    if a.data_synth_root is None and not a.self_test:
        ap.error("data_synth/ not found; pass --data-synth-root")
    if a.data_synth_root is not None:
        a.stress_root = _root(a.stress_root, [a.data_synth_root.parent / "data_synth_stress",
                                              REPO / "data_synth_stress"], "--stress-root") or Path("__no_stress__")
        a.ocr_root = _root(a.ocr_root, [a.data_synth_root.parent / "ocr_mask", REPO / "ocr_mask",
                                        REPO / "difdl_data_ocr_20261130" / "ocr_mask"], "--ocr-root")
    if a.tag is None and a.ckpt:
        stem = f"{a.ckpt.parents[1].name}_{a.ckpt.stem}" if a.ckpt.parent.name == "ckpt" else a.ckpt.stem
        a.tag = f"{stem}_{a.dct_source}"
    elif a.tag is None and a.pred_dir:
        a.tag = a.pred_dir.name
    if a.out_dir is None and a.tag:
        a.out_dir = REPO / "exp_out" / "eval" / a.tag
    return a


def _fmt(v):
    return "" if v is None else f"{v:.4f}" if isinstance(v, float) else v


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows({k: _fmt(v) for k, v in r.items()} for r in rows)


def main(argv=None):
    a = parse_args(argv)
    if a.self_test:
        return self_test()
    if a.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu

    subsets, aggs, skipped = discover(a)
    if not subsets:
        raise SystemExit(f"No test images found under {a.data_synth_root} (skipped: {skipped})")
    print(f"[eval] data_synth={a.data_synth_root}  stress={a.stress_root}  ocr={a.ocr_root}")
    problems = []
    for s in subsets:
        no_ocr = sum(it["ocr"] is None for it in s.items)
        no_mask = sum(it["mask"] is None for it in s.items) if s.label == 1 else 0
        exp = EXPECTED_N.get(s.name)
        note = f" (expected {exp})" if exp and exp != len(s.items) and a.limit == 0 else ""
        print(f"  {s.name:<28} {'forged' if s.label else 'pristine':<8} n={len(s.items):<5}{note}"
              f"{f'  no_ocr={no_ocr}' if no_ocr else ''}{f'  no_mask={no_mask}' if no_mask else ''}")
        if a.ckpt and no_ocr:
            problems.append(f"{s.name}: {no_ocr} images without OCR mask (run src/seg_char.py --all-project)")
        if a.pred_dir:
            miss = [pred_path(a, s, it) for it in s.items if not pred_path(a, s, it).is_file()]
            if miss:
                problems.append(f"{s.name}: {len(miss)} missing predictions, e.g. {miss[0]}")
    for name in skipped:
        print(f"  {name:<28} SKIPPED (no images)")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    inventory = {s.name: [str(it["img"]) for it in s.items] for s in subsets}
    (a.out_dir / "inventory.json").write_text(json.dumps(inventory, indent=1), encoding="utf-8")
    if problems:
        raise SystemExit("[eval] cannot run:\n  " + "\n  ".join(problems))
    if a.check_only:
        print(f"[eval] check passed; inventory -> {a.out_dir / 'inventory.json'}")
        return 0

    info = {}
    stream = run_model(a, subsets, info) if a.ckpt else run_pred_dir(a, subsets)
    rows = [image_row(sub, it, prob, gt, a) for sub, it, prob, gt in stream]
    summary = build_summary(rows, subsets, aggs, a.img_thr)

    write_csv(a.out_dir / "per_image.csv", rows)
    write_csv(a.out_dir / "summary.csv", summary)
    try:
        commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    meta = {"config": {k: (sorted(v) if isinstance(v, set) else str(v) if isinstance(v, Path) else v)
                       for k, v in vars(a).items()},
            "git_commit": commit, "model": info, "skipped": skipped, "summary": summary}
    (a.out_dir / "summary.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")

    cols = ("row", "n_forged", "n_pristine", "f1", "iou", "auc_max", "fpr_max", "tpr_max")
    print("\n" + " | ".join(f"{c:>9}" if c != "row" else f"{c:<32}" for c in cols))
    for r in summary:
        print(" | ".join(f"{_fmt(r[c]):>9}" if c != "row" else f"{r[c]:<32}" for c in cols))
    print(f"\n[eval] wrote {a.out_dir}")
    return 0


# ----------------------------------------------------------------------------- self-test


def self_test():
    """Pred-dir mode on a tiny fake layout with known answers (model mode needs GPU, weights and data)."""
    p = pixel_scores(np.array([[0.9, 0.9, 0.1, 0.1]]), np.array([[1, 0, 1, 1]]), 0.5)
    assert abs(p["precision"] - 0.5) < 1e-6 and abs(p["recall"] - 1 / 3) < 1e-6
    assert abs(p["f1"] - 0.4) < 1e-6 and abs(p["iou"] - 0.25) < 1e-6

    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ds, preds = root / "data_synth", root / "preds"
        shared = [rng.integers(0, 255, (32, 32, 3), dtype=np.uint8) for _ in range(2)]

        def put(path, arr):
            path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), arr)

        def pred(sub, stem, arr):
            (preds / sub).mkdir(parents=True, exist_ok=True)
            np.save(preds / sub / f"{stem}.npy", arr)

        mask = np.zeros((32, 32), np.uint8)
        mask[8:16, 8:24] = 255
        good = np.where(mask > 0, 0.9, 0.1).astype(np.float32)
        for g in ("lama", "sd15"):
            for i in range(2):
                stem = f"{g}_rem_test_X{i}_00"
                put(ds / g / "test" / "images" / f"{stem}.png", rng.integers(0, 255, (32, 32, 3), dtype=np.uint8))
                put(ds / g / "test" / "masks" / f"{stem}.png", mask)
                put(ds / g / "test" / "pristine" / f"{stem}.png", shared[i])  # same crop for both generators
                # sd15 image 1 is missed entirely -> F1 0 for that image
                pred(f"ts1/{g}", stem, np.full((32, 32), 0.1, np.float32) if (g, i) == ("sd15", 1) else good)
                pred(f"ts1/{g}_pristine", stem, np.full((32, 32), 0.2, np.float32))
        put(ds / "tsroie" / "test" / "images" / "X9_0_0.jpg", rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
        put(ds / "tsroie" / "test" / "masks" / "X9_0_0.png", cv2.resize(mask, (64, 64), interpolation=cv2.INTER_NEAREST))
        pred("ts1/tsroie", "X9_0_0", good)  # 32x32 pred, 64x64 GT -> resized
        (ds / "splits").mkdir(parents=True)
        (ds / "splits" / "findit2_clean_test.txt").write_text("X7.png\n", encoding="utf-8")
        put(root / "findit2" / "test" / "X7.png", shared[0])
        pred("ts3/findit2_clean", "X7", np.full((40, 20), 0.95, np.float32))  # a false alarm

        main(["--pred-dir", str(preds), "--data-synth-root", str(ds), "--findit2-root", str(root / "findit2"),
              "--sets", "1,2,3,4", "--out-dir", str(root / "out")])
        with open(root / "out" / "summary.csv", encoding="utf-8") as f:
            got = {r["row"]: r for r in csv.DictReader(f)}

    def num(row, key):
        return float(got[row][key])

    assert num("ts1/lama", "f1") > 0.999 and num("ts1/lama", "auc_max") == 1.0, got["ts1/lama"]
    assert abs(num("ts1/sd15", "f1") - 0.5) < 1e-3 and abs(num("ts1/sd15", "tpr_max") - 0.5) < 1e-6
    assert abs(num("ts1/sd15", "auc_max") - 0.5) < 1e-6  # 0.9 > 0.2 once, 0.1 < 0.2 once
    assert num("ts1/tsroie", "iou") > 0.999 and got["ts1/tsroie"]["auc_max"] == ""
    assert int(got["ts1/lama+sd15"]["n_pristine"]) == 2  # 4 pristine files, 2 distinct crops
    assert num("ts3/findit2_clean", "fpr_max") == 1.0 and num("ts1/lama", "auc_max_vs_clean183") == 0.0
    assert num("ts1/lama_pristine", "fpr_max") == 0.0
    print("[self-test] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
