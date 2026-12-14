#!/usr/bin/env python3
"""Unified benchmark inference runner producing (H, W) float32 probability maps for eval_metrics.py.

Supports:
  - adcdnet : original weights/ADCDNet.pth (zero-shot) or Moc 1 fine-tuned checkpoint
  - bgsrm   : Moc 2a (Vanilla SRM) or Moc 2b (BG-SRM) checkpoint (auto-reads SRM config from ckpt)
  - trufor  : official TruFor repository or custom Python adapter (--adapter path/to/mod.py:predict)
  - dtd     : official DTD repository or custom Python adapter (--adapter path/to/mod.py:predict)

Key benchmark guarantees:
  1. Output maps are ALWAYS restored to exact input (image.height, image.width) grid in [0.0, 1.0].
  2. Supports both `--dct-mode native_jpeg` (reads real .jpg DCT + quantization table without QF100
     re-encoding) and `--dct-mode reencode_qf100` (matching GeneralValDs/ReceiptValDs), recorded in
     `<out_dir>/infer_run.json`.
  3. Supports `--export-forensic-maps` to dump low-freq PPE and high-freq BG-SRM maps for 300 DPI figures.
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import json
import os
import pickle
import platform
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from eval_metrics import read_records, sha256_file


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _ensure_src_on_path():
    src_dir = _repo_root() / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def resize_for_inference(rgb: np.ndarray, max_size: int) -> tuple[np.ndarray, bool]:
    """Cap the longest input edge while preserving aspect ratio."""
    h, w = rgb.shape[:2]
    if max_size <= 0 or max(h, w) <= max_size:
        return rgb, False
    scale = max_size / float(max(h, w))
    size = (max(16, round(w * scale)), max(16, round(h * scale)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), True


def build_qt_dict(qt_path: Path | None = None, min_qf: int = 1) -> dict[int, np.ndarray]:
    """Load DocTamper qt_table.pk if present and fill missing QFs with Pillow IJG 8x8 luma tables."""
    qts: dict[int, np.ndarray] = {}
    if qt_path is not None and qt_path.is_file():
        with qt_path.open("rb") as f:
            raw_pk = pickle.load(f)
        for q, tbl in raw_pk.items():
            qts[int(q)] = np.clip(np.asarray(tbl, dtype=np.int64), 0, 63)

    dummy = Image.new("RGB", (16, 16), (128, 128, 128))
    for q in range(min_qf, 101):
        if q in qts:
            continue
        buf = io.BytesIO()
        dummy.save(buf, format="JPEG", quality=int(q), subsampling=2, optimize=False, progressive=False)
        buf.seek(0)
        with Image.open(buf) as im_q:
            q64 = im_q.quantization.get(0)
            q8 = np.asarray(q64, dtype=np.int64).reshape(8, 8)
        qts[int(q)] = np.clip(q8, 0, 63)
    return qts


def extract_text_mask_morph(rgb: np.ndarray) -> np.ndarray:
    """Morphological fallback OCR mask matching src/ds.py and scripts/poc_option_b.py."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 12
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    dilated = cv2.dilate(thresh, kernel, iterations=1)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(dilated)
    ocr_mask = np.zeros((h, w), dtype=np.uint8)
    for i in range(1, num_labels):
        x, y, bw, bh, area = stats[i]
        if 4 <= bh <= int(0.5 * h) and 4 <= bw <= int(0.9 * w) and area >= 16:
            ocr_mask[y : y + bh, x : x + bw] = 1
    return ocr_mask


def load_ocr_mask(record: dict, rgb_shape: tuple[int, int], ocr_mode: str, rgb: np.ndarray) -> tuple[np.ndarray, str]:
    h, w = rgb_shape
    if ocr_mode == "zeros":
        return np.zeros((h, w), dtype=np.uint8), "zeros"

    ocr_path = record.get("ocr")
    if ocr_path is not None and Path(ocr_path).is_file():
        raw = cv2.imread(str(ocr_path), cv2.IMREAD_GRAYSCALE)
        if raw is None:
            raise FileNotFoundError(f"Failed to read OCR mask: {ocr_path}")
        if raw.shape != (h, w):
            raw = cv2.resize(raw, (w, h), interpolation=cv2.INTER_NEAREST)
        return (raw > 0).astype(np.uint8), "manifest"

    if ocr_mode == "manifest":
        raise FileNotFoundError(f"OCR mask required (--ocr-mode manifest) but missing for {record['id']}")

    return extract_text_mask_morph(rgb), "fallback_morph"


def _read_dct_from_jpeg_path(jpeg_path: Path) -> tuple[np.ndarray, np.ndarray]:
    from jpeg2dct.numpy import load as jpeg2dct_load

    dct_y, _, _ = jpeg2dct_load(str(jpeg_path), normalized=False)
    rows, cols, _ = dct_y.shape
    dct = (
        dct_y.reshape(rows, cols, 8, 8)
        .transpose(0, 2, 1, 3)
        .reshape(8 * rows, 8 * cols)
        .astype(np.int32)
    )
    with Image.open(jpeg_path) as im:
        q64 = (getattr(im, "quantization", None) or {}).get(0)
    if q64 is None:
        raise ValueError(f"JPEG file has no luma quantization table: {jpeg_path}")
    qt = np.clip(np.asarray(q64, dtype=np.int64).reshape(8, 8), 0, 63)
    return np.clip(np.abs(dct), 0, 20), qt


def extract_dct_and_rgb(
    image_path: Path,
    rgb_proc: np.ndarray,
    was_resized: bool,
    dct_mode: str,
    qt_dict: dict[int, np.ndarray],
) -> tuple[np.ndarray, Image.Image, np.ndarray, str]:
    """Return (dct_abs_clipped, img_pil_for_norm, qt_8x8, actual_dct_source)."""
    h, w = rgb_proc.shape[:2]
    is_jpeg = image_path.suffix.lower() in (".jpg", ".jpeg")

    if dct_mode == "native_jpeg" and is_jpeg and not was_resized:
        dct, qt = _read_dct_from_jpeg_path(image_path)
        return dct[:h, :w], Image.fromarray(rgb_proc), qt, "native_jpeg"

    # Re-encode at QF100 matching GeneralValDs / ReceiptValDs (Windows-safe temp dir)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_jpg = Path(tmpdir) / "qf100.jpg"
        Image.fromarray(rgb_proc).convert("L").save(tmp_jpg, "JPEG", quality=100)
        dct, _ = _read_dct_from_jpeg_path(tmp_jpg)
        with Image.open(tmp_jpg) as im_tmp:
            img_rgb_pil = im_tmp.convert("RGB")
    qt = qt_dict[100]
    return dct[:h, :w], img_rgb_pil, qt, "reencode_qf100"


def _strip_module(state_dict: dict) -> dict:
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}


def _load_adcd_or_bgsrm(args, device):
    import torch

    _ensure_src_on_path()
    import cfg
    from model.model import ADCDNet, ADCDNetWithBGSRM

    if args.docres_ckpt is not None:
        cfg.docres_ckpt_path = str(args.docres_ckpt)

    if args.ckpt is None or not args.ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found for {args.model_type}: {args.ckpt}")

    ckpt_obj = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    state_dict = _strip_module(ckpt_obj.get("model", ckpt_obj.get("state_dict", ckpt_obj)))

    docres_available = Path(cfg.docres_ckpt_path).is_file()
    orig_load_docres = ADCDNet.load_docres
    if not docres_available:
        # Full ADCDNet / Mốc 1 / Mốc 2 checkpoints already contain all restormer_loc weights.
        ADCDNet.load_docres = lambda self: None  # type: ignore[assignment]

    try:
        if args.model_type == "adcdnet":
            model = ADCDNet()
            model_meta = {"arch": "ADCDNet"}
        else:
            srm_mode = args.srm_mode or ckpt_obj.get("srm_mode", "bgsrm")
            srm_trunc = float(args.srm_trunc if args.srm_trunc is not None else ckpt_obj.get("srm_trunc", 3.0))
            srm_win = int(args.srm_win if args.srm_win is not None else ckpt_obj.get("srm_win", 9))
            srm_sat_guard = (
                bool(args.srm_sat_guard)
                if getattr(args, "srm_sat_guard", None) is not None
                else bool(ckpt_obj.get("srm_sat_guard", False))
            )
            srm_sat_low = float(
                args.srm_sat_low
                if getattr(args, "srm_sat_low", None) is not None
                else ckpt_obj.get("srm_sat_low", 1.0)
            )
            srm_sat_high = float(
                args.srm_sat_high
                if getattr(args, "srm_sat_high", None) is not None
                else ckpt_obj.get("srm_sat_high", 254.5)
            )
            model = ADCDNetWithBGSRM(
                srm_mode=srm_mode,
                trunc_threshold=srm_trunc,
                local_win=srm_win,
                srm_hidden=args.srm_hidden,
                sat_guard=srm_sat_guard,
                sat_low=srm_sat_low,
                sat_high=srm_sat_high,
            )
            model_meta = {
                "arch": "ADCDNetWithBGSRM",
                "srm_mode": srm_mode,
                "srm_trunc": srm_trunc,
                "srm_win": srm_win,
                "srm_hidden": args.srm_hidden,
                "srm_sat_guard": srm_sat_guard,
                "srm_sat_low": srm_sat_low,
                "srm_sat_high": srm_sat_high,
            }
    finally:
        ADCDNet.load_docres = orig_load_docres  # type: ignore[assignment]

    missing, unexpected = model.load_state_dict(state_dict, strict=True)
    assert not missing and not unexpected
    model = model.to(device).eval()
    model_meta["ckpt_epoch"] = ckpt_obj.get("epoch")
    model_meta["ckpt_best_f1"] = ckpt_obj.get("best_f1")
    model_meta["docres_preloaded"] = docres_available
    return model, model_meta


def _load_custom_adapter(spec: str):
    if ":" not in spec:
        raise ValueError("--adapter must have form PATH_TO_PY:FUNCTION_NAME")
    path_str, fn_name = spec.rsplit(":", 1)
    mod_path = Path(path_str).resolve()
    if not mod_path.is_file():
        raise FileNotFoundError(f"Adapter module not found: {mod_path}")
    spec_obj = importlib.util.spec_from_file_location("zam_custom_adapter", str(mod_path))
    if spec_obj is None or spec_obj.loader is None:
        raise ImportError(f"Unable to load adapter module: {mod_path}")
    mod = importlib.util.module_from_spec(spec_obj)
    spec_obj.loader.exec_module(mod)
    if not hasattr(mod, fn_name):
        raise AttributeError(f"Function '{fn_name}' not found in {mod_path}")
    return getattr(mod, fn_name)


def _make_external_predictor(args, device, qt_dict):
    if args.adapter:
        fn = _load_custom_adapter(args.adapter)
        def predict_adapter(rec, rgb, was_resized=False):
            return np.asarray(fn(rec, rgb, ckpt=args.ckpt, device=device), dtype=np.float32)

        return predict_adapter, {"adapter": args.adapter}

    if args.external_repo is None or not args.external_repo.is_dir():
        raise FileNotFoundError(
            f"{args.model_type} requires --external-repo <repo_dir> (or --adapter path/to/mod.py:fn). "
            f"Provided: {args.external_repo}"
        )
    if args.ckpt is None or not args.ckpt.is_file():
        raise FileNotFoundError(f"{args.model_type} requires --ckpt <weights_file>. Provided: {args.ckpt}")

    repo = args.external_repo.resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import torch
    import torch.nn.functional as F

    if args.model_type == "trufor":
        # Compatible with TruFor's official test_docker/src layout or root repo layout
        for sub in (repo / "test_docker" / "src", repo / "src"):
            if sub.is_dir() and str(sub) not in sys.path:
                sys.path.insert(0, str(sub))
        from config import update_config, _C as trufor_cfg  # type: ignore
        from models.cmx.builder_np_conf import myEncoderDecoder as TruForModel  # type: ignore

        cfg_copy = trufor_cfg.clone()
        cfg_copy.defrost()
        yaml_path = repo / "test_docker" / "src" / "trufor.yaml"
        if not yaml_path.is_file():
            raise FileNotFoundError(f"TruFor test config not found: {yaml_path}")
        cfg_copy.merge_from_file(str(yaml_path))
        cfg_copy.TEST.MODEL_FILE = str(args.ckpt)
        cfg_copy.freeze()

        model = TruForModel(cfg=cfg_copy)
        ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
        sd = _strip_module(ckpt.get("state_dict", ckpt.get("model", ckpt)))
        model.load_state_dict(sd, strict=False)
        model = model.to(device).eval()

        def predict_trufor(rec, rgb, was_resized=False):
            h, w = rgb.shape[:2]
            t = torch.from_numpy(np.array(rgb, copy=True)).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            with torch.no_grad():
                # Official TruFor forward returns (tamper_logits, confidence, detection, noiseprint).
                pred, _, _, _ = model(t)
                prob = F.softmax(pred.float(), dim=1)[0, 1].cpu().numpy()
            if prob.shape != (h, w):
                prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
            return np.clip(prob, 0.0, 1.0).astype(np.float32)

        return predict_trufor, {"external_repo": str(repo)}

    # DTD adapter (Document Tampering Detection)
    for sub in (repo, repo / "models"):
        if sub.is_dir() and str(sub) not in sys.path:
            sys.path.insert(0, str(sub))
    import torchvision.transforms as T  # type: ignore

    # DocTamper's inference module imports jpegio but never uses it; its dataset
    # and metrics modules need the real package. Avoid that optional import here.
    if importlib.util.find_spec("jpegio") is None:
        sys.modules["jpegio"] = types.ModuleType("jpegio")

    # DocTamper targets an older segmentation-models-pytorch keyword.
    import segmentation_models_pytorch.base.modules as smp_modules  # type: ignore

    conv2d_relu_init = smp_modules.Conv2dReLU.__init__

    def conv2d_relu_init_compat(self, *args, use_batchnorm=None, **kwargs):
        if use_batchnorm is not None:
            kwargs["use_norm"] = "batchnorm" if use_batchnorm else False
        conv2d_relu_init(self, *args, **kwargs)

    smp_modules.Conv2dReLU.__init__ = conv2d_relu_init_compat

    try:
        from models.dtd import seg_dtd  # type: ignore
    except ImportError as exc:
        raise ImportError(
            f"Could not import DTD model from {repo}. Pass --adapter my_dtd_adapter.py:predict instead."
        ) from exc

    # DTD's serialized backbone checkpoint uses timm's pre-0.9 module path.
    # Alias the moved module name before torch.load unpickles those classes.
    import timm.layers.drop as timm_drop  # type: ignore

    sys.modules.setdefault("timm.models.layers.drop", timm_drop)
    # The authors' pickled Swin backbone references classes as __main__.*.
    import swins  # type: ignore

    for name, value in vars(swins).items():
        if isinstance(value, type) and value.__module__ == "swins":
            setattr(sys.modules["__main__"], name, value)
    model = seg_dtd("", 2)
    # Older serialized VPH/Swin modules predate this PyTorch GELU attribute.
    for module in model.modules():
        if isinstance(module, torch.nn.GELU) and not hasattr(module, "approximate"):
            module.approximate = "none"
        if module.__class__.__name__ == "DropPath" and not hasattr(module, "scale_by_keep"):
            module.scale_by_keep = True
    ckpt = torch.load(str(args.ckpt), map_location="cpu", weights_only=False)
    sd = _strip_module(ckpt.get("state_dict", ckpt.get("model", ckpt)))
    model.load_state_dict(sd, strict=True)
    model = model.to(device).eval()
    norm = T.Compose([T.ToTensor(), T.Normalize(mean=(0.485, 0.455, 0.406), std=(0.229, 0.224, 0.225))])

    def predict_dtd(rec, rgb, was_resized=False):
        h, w = rgb.shape[:2]
        dct_arr, img_pil, qt_arr, _ = extract_dct_and_rgb(
            rec["image"], rgb, was_resized=was_resized, dct_mode=args.dct_mode, qt_dict=qt_dict
        )
        t_img = norm(img_pil).unsqueeze(0).to(device)
        t_dct = torch.from_numpy(dct_arr[:h, :w]).long().unsqueeze(0).to(device)
        t_qt = torch.from_numpy(qt_arr).long().unsqueeze(0).unsqueeze(1).to(device)
        side = ((max(h, w) + 15) // 16) * 16
        ph = side - h
        pw = side - w
        if ph or pw:
            t_img = F.pad(t_img, (0, pw, 0, ph), value=0.0)
            t_dct = F.pad(t_dct, (0, pw, 0, ph), value=0)
        with torch.no_grad():
            logits = model(t_img, t_dct, t_qt)[0, :, :h, :w]
            prob = F.softmax(logits.float(), dim=0)[1].cpu().numpy()
        return np.clip(prob, 0.0, 1.0).astype(np.float32)

    return predict_dtd, {"external_repo": str(repo)}


def _validate_resume_metadata(out_dir: Path, current: dict, force_resume: bool) -> None:
    meta_path = out_dir / "infer_run.json"
    if force_resume:
        return
    if not meta_path.is_file():
        if any(out_dir.glob("*.npy")):
            raise RuntimeError(
                f"Refusing --resume into {out_dir}: found existing .npy maps without infer_run.json. "
                "Use a new --out-dir or pass --force-resume."
            )
        return
    prev = json.loads(meta_path.read_text(encoding="utf-8"))
    mismatches = []
    for key in (
        "model_type",
        "ckpt_sha256",
        "manifest_sha256",
        "max_size",
        "dct_mode_requested",
        "ocr_mode_requested",
    ):
        if prev.get(key) != current.get(key):
            mismatches.append(f"{key}: prev={prev.get(key)!r} != curr={current.get(key)!r}")
    prev_mm = prev.get("model_meta") or {}
    curr_mm = current.get("model_meta") or {}
    for key in ("arch", "srm_mode", "srm_trunc", "srm_win", "srm_sat_guard", "srm_sat_low", "srm_sat_high"):
        if key in prev_mm or key in curr_mm:
            if prev_mm.get(key) != curr_mm.get(key):
                mismatches.append(f"model_meta.{key}: prev={prev_mm.get(key)!r} != curr={curr_mm.get(key)!r}")
    if mismatches:
        joined = "; ".join(mismatches)
        raise RuntimeError(
            f"Refusing --resume into {out_dir} with mismatched run config ({joined}). "
            "Use a new --out-dir or pass --force-resume."
        )


def run_inference(args) -> dict:
    import torch
    import torch.nn.functional as F
    import torchvision.transforms as T

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")

    records = [r for r in read_records(args.manifest) if r["split"] == args.split]
    if args.condition:
        conds = set(args.condition)
        records = [r for r in records if r["condition"] in conds]
    if args.dataset:
        dss = set(args.dataset)
        records = [r for r in records if r["dataset"] in dss]
    if args.limit > 0:
        records = records[: args.limit]
    if not records:
        raise ValueError("No manifest records match the selected filters")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.export_forensic_maps is not None:
        args.export_forensic_maps.mkdir(parents=True, exist_ok=True)

    qt_dict = build_qt_dict(args.qt_path)
    img_norm = T.Compose([T.ToTensor(), T.Normalize(mean=(0.485, 0.455, 0.406), std=(0.229, 0.224, 0.225))])

    if args.model_type in ("adcdnet", "bgsrm"):
        model, model_meta = _load_adcd_or_bgsrm(args, device)
        ext_predict = None
    else:
        model = None
        ext_predict, model_meta = _make_external_predictor(args, device, qt_dict)

    ckpt_hash = sha256_file(args.ckpt) if args.ckpt and args.ckpt.is_file() else None
    manifest_hash = sha256_file(args.manifest)
    try:
        git_rev = subprocess.run(
            ["git", "-C", str(_repo_root()), "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        git_rev = ""

    base_meta = {
        "status": "running",
        "model_type": args.model_type,
        "model_meta": model_meta,
        "ckpt": str(args.ckpt.resolve()) if args.ckpt and args.ckpt.is_file() else None,
        "ckpt_sha256": ckpt_hash,
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": manifest_hash,
        "code_revision": git_rev,
        "split": args.split,
        "conditions": args.condition or "ALL",
        "datasets": args.dataset or "ALL",
        "max_size": args.max_size,
        "dct_mode_requested": args.dct_mode,
        "ocr_mode_requested": args.ocr_mode,
        "device": str(device),
        "amp_fp16": use_amp,
        "n_records": len(records),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
    }
    if args.resume:
        _validate_resume_metadata(
            args.out_dir,
            base_meta,
            force_resume=bool(getattr(args, "force_resume", False)),
        )
    (args.out_dir / "infer_run.json").write_text(json.dumps(base_meta, indent=2), encoding="utf-8")

    dct_sources = {}
    ocr_sources = {}
    forensic_exported = 0
    skipped_existing = 0
    t0 = time.perf_counter()

    for idx, rec in enumerate(records, start=1):
        out_npy = args.out_dir / f"{rec['id']}.npy"
        if args.resume and out_npy.is_file():
            skipped_existing += 1
            continue

        with Image.open(rec["image"]) as im:
            rgb_orig = np.asarray(im.convert("RGB"))
        orig_h, orig_w = rgb_orig.shape[:2]
        rgb_proc, was_resized = resize_for_inference(rgb_orig, args.max_size)

        if ext_predict is not None:
            prob = ext_predict(rec, rgb_proc, was_resized)
            if prob.shape != (orig_h, orig_w):
                prob = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            prob = np.clip(prob, 0.0, 1.0).astype(np.float32)
        else:
            h_proc, w_proc = rgb_proc.shape[:2]

            ocr_np, ocr_src = load_ocr_mask(rec, (h_proc, w_proc), args.ocr_mode, rgb_proc)
            ocr_sources[ocr_src] = ocr_sources.get(ocr_src, 0) + 1

            dct_np, img_pil, qt_np, dct_src = extract_dct_and_rgb(
                rec["image"], rgb_proc, was_resized, args.dct_mode, qt_dict
            )
            dct_sources[dct_src] = dct_sources.get(dct_src, 0) + 1

            t_img = img_norm(img_pil)
            t_dct = torch.from_numpy(dct_np).long()
            t_ocr = torch.from_numpy(ocr_np).unsqueeze(0).long()
            t_qt = torch.from_numpy(qt_np).long().unsqueeze(0).to(device)

            s_max = ((max(h_proc, w_proc) + 15) // 16) * 16
            t_img_p = F.pad(t_img, (0, s_max - w_proc, 0, s_max - h_proc), value=0.0).unsqueeze(0).to(device)
            t_dct_p = F.pad(t_dct, (0, s_max - w_proc, 0, s_max - h_proc), value=0).unsqueeze(0).to(device)
            t_ocr_p = F.pad(t_ocr, (0, s_max - w_proc, 0, s_max - h_proc), value=0).unsqueeze(0).to(device)
            t_dummy_m = torch.zeros_like(t_ocr_p)

            want_forensic = (
                args.export_forensic_maps is not None
                and (args.forensic_max <= 0 or forensic_exported < args.forensic_max)
            )

            with torch.no_grad():
                if want_forensic and hasattr(model, "extract_forensic_maps"):
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        fmaps = model.extract_forensic_maps(t_img_p, t_dct_p, t_qt, t_ocr_p)
                    logits = fmaps["logits"]
                else:
                    with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                        logits = model(t_img_p, t_dct_p, t_qt, t_dummy_m, t_ocr_p, is_train=False)[0]
                    fmaps = None

            crop_logit = logits[0, :, :h_proc, :w_proc]
            prob = F.softmax(crop_logit.float(), dim=0)[1].cpu().numpy()
            if (h_proc, w_proc) != (orig_h, orig_w):
                prob = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
            prob = np.clip(prob, 0.0, 1.0).astype(np.float32)

            if want_forensic and fmaps is not None:
                dump = {"prob": prob}
                for k, v in fmaps.items():
                    if k == "logits" or v is None:
                        continue
                    arr = v[0, :, :h_proc, :w_proc].float().cpu().numpy()
                    if (h_proc, w_proc) != (orig_h, orig_w):
                        arr = np.stack(
                            [cv2.resize(c, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) for c in arr],
                            axis=0,
                        )
                    dump[k] = arr.astype(np.float32)
                np.savez_compressed(args.export_forensic_maps / f"{rec['id']}.npz", **dump)
                forensic_exported += 1

        if not np.isfinite(prob).all() or prob.shape != (orig_h, orig_w):
            raise RuntimeError(f"Invalid predicted map for {rec['id']}: shape={prob.shape}")
        np.save(out_npy, prob)

        if idx % 100 == 0 or idx == len(records):
            print(f"[{args.model_type}] {idx}/{len(records)} maps saved -> {args.out_dir}", flush=True)

    elapsed = time.perf_counter() - t0
    meta = {
        **base_meta,
        "status": "complete",
        "dct_sources_actual": dct_sources,
        "ocr_sources_actual": ocr_sources,
        "skipped_existing": skipped_existing,
        "forensic_maps_exported": forensic_exported,
        "elapsed_sec": round(elapsed, 2),
    }
    (args.out_dir / "infer_run.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def parse_args():
    repo = _repo_root()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--model-type", choices=("adcdnet", "bgsrm", "trufor", "dtd"), required=True)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--docres-ckpt", type=Path, default=repo / "weights" / "docres.pkl")
    ap.add_argument("--qt-path", type=Path, default=repo / "weights" / "DTD" / "qt_table.pk")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--condition", nargs="*", default=None)
    ap.add_argument("--dataset", nargs="*", default=None)
    ap.add_argument("--max-size", type=int, default=512)
    ap.add_argument("--dct-mode", choices=("native_jpeg", "reencode_qf100"), default="native_jpeg")
    ap.add_argument("--ocr-mode", choices=("auto", "manifest", "fallback_morph", "zeros"), default="auto")
    ap.add_argument("--srm-mode", choices=("bgsrm", "vanilla"), default=None)
    ap.add_argument("--srm-trunc", type=float, default=None)
    ap.add_argument("--srm-win", type=int, default=None)
    ap.add_argument("--srm-hidden", type=int, default=16)
    ap.add_argument(
        "--srm-sat-guard",
        dest="srm_sat_guard",
        action="store_true",
        default=None,
        help="Enable BG-SRM saturation guard (default: auto-read from checkpoint)",
    )
    ap.add_argument(
        "--no-srm-sat-guard",
        dest="srm_sat_guard",
        action="store_false",
        help="Force disable BG-SRM saturation guard",
    )
    ap.add_argument("--srm-sat-low", type=float, default=None)
    ap.add_argument("--srm-sat-high", type=float, default=None)
    ap.add_argument("--external-repo", type=Path, default=None)
    ap.add_argument("--adapter", type=str, default=None, help="Optional PATH_TO_PY:FUNCTION_NAME")
    ap.add_argument("--export-forensic-maps", type=Path, default=None)
    ap.add_argument("--forensic-max", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--amp", dest="amp", action="store_true", default=True)
    ap.add_argument("--no-amp", dest="amp", action="store_false")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument(
        "--force-resume",
        action="store_true",
        help="Allow --resume even when infer_run.json config differs (not recommended)",
    )
    ap.add_argument("--limit", type=int, default=0)
    return ap.parse_args()


def main():
    args = parse_args()
    meta = run_inference(args)
    print(f"[OK] Inference finished ({meta['n_records']} records in {meta['elapsed_sec']}s) -> {args.out_dir}")


if __name__ == "__main__":
    main()
