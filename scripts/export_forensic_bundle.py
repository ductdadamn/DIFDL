#!/usr/bin/env python3
"""Select representative cases and render 300 DPI PPE vs BG-SRM forensic figures for report/slides.

Subcommands:
  1. select : Pick ~18-20 representative cases across T-SROIE, LaMa, SD-1.5, AnyText, TextDiffuser-2,
              optional Commercial Test 4, plus 183-clean contrast cases where Vanilla SRM false-alarms
              while BG-SRM stays clean. Writes `forensic_case_ids.txt` and metadata CSV.
  2. plot   : Render 300 DPI 6-panel visual figures from `.npz` forensic dumps exported by
              `run_benchmark_infer.py --export-forensic-maps` (plus optional Vanilla vs BG-SRM side-by-side).
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_metrics import load_binary_mask, read_records  # noqa: E402
from run_benchmark_infer import extract_text_mask_morph  # noqa: E402


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def select_representative_cases(
    *,
    manifest: Path,
    out_ids: Path,
    out_meta: Path | None = None,
    error_cases_csv: Path | None = None,
    per_image_csv: Path | None = None,
    per_group: int = 2,
    clean_contrast: int = 4,
    condition: str = "original",
) -> list[dict]:
    """Select curated sample IDs covering all generators, operations, and Vanilla vs BG-SRM contrast."""
    records = [r for r in read_records(manifest) if r["condition"] == condition]
    by_id = {r["id"]: r for r in records}
    selected: list[tuple[str, dict]] = []
    picked_ids: set[str] = set()

    def _add(cat: str, rec: dict) -> bool:
        if rec["id"] in picked_ids:
            return False
        picked_ids.add(rec["id"])
        selected.append((cat, rec))
        return True

    def _pick_pool(cat: str, cands: list[dict], limit: int):
        cnt = 0
        for rec in cands:
            if _add(cat, rec):
                cnt += 1
                if cnt >= limit:
                    break

    # 1. Seen AI: T-SROIE, LaMa, SD-1.5 (prefer clean QA)
    _pick_pool("seen_tsroie", [r for r in records if r["dataset"] == "tsroie" and r["label"] == 1], per_group)
    _pick_pool("seen_lama", [r for r in records if r["dataset"] == "lama" and r["label"] == 1], per_group)
    sd_cands = sorted(
        [r for r in records if r["dataset"] == "sd15" and r["label"] == 1],
        key=lambda r: (1 if r["qa_flag"] else 0, r["id"]),
    )
    _pick_pool("seen_sd15", sd_cands, per_group)

    # 2. Unseen Open-Source AI: balance replacement & insertion
    for gen in ("anytext", "textdiffuser"):
        rep = [r for r in records if r["dataset"] == gen and r["label"] == 1 and r["op"] == "replacement"]
        ins = [r for r in records if r["dataset"] == gen and r["label"] == 1 and r["op"] == "insertion"]
        n_rep = max(1, per_group // 2) if ins else per_group
        n_ins = max(0, per_group - n_rep)
        _pick_pool(f"unseen_{gen}_rep", rep, n_rep)
        _pick_pool(f"unseen_{gen}_ins", ins, n_ins)

    # 3. Commercial Test Set 4 (if present in manifest)
    comm_local = [r for r in records if r["subset"] == "commercial" and r["localization"] == 1]
    comm_full = [r for r in records if r["subset"] == "commercial" and r["localization"] == 0]
    if comm_local:
        _pick_pool("commercial_local", comm_local, per_group)
    if comm_full:
        _pick_pool("commercial_fullpage", comm_full, per_group)

    # 4. Pristine 183 contrast cases (Vanilla SRM false-alarm high vs BG-SRM clean)
    clean_cands: list[dict] = []
    if per_image_csv is not None and per_image_csv.is_file():
        per_rows = _read_csv(per_image_csv)
        scores_by_model: dict[str, dict[str, float]] = {}
        for row in per_rows:
            if row.get("condition") == condition and row.get("control_population") == "full_receipt":
                scores_by_model.setdefault(row["model"], {})[row["id"]] = float(row["image_score"])
        van = scores_by_model.get("moc2a_vanilla", {})
        bg = scores_by_model.get("moc2b_bgsrm", {})
        ranked_ids = sorted(
            [sid for sid in van if sid in by_id],
            key=lambda sid: (van[sid] - bg.get(sid, 0.0), van[sid]),
            reverse=True,
        )
        clean_cands.extend(by_id[sid] for sid in ranked_ids)

    if error_cases_csv is not None and error_cases_csv.is_file():
        err_rows = [
            row
            for row in _read_csv(error_cases_csv)
            if row.get("category") == "false_alarm_full_receipt"
            and row.get("model") in ("moc2a_vanilla", "moc1")
            and row.get("condition") == condition
        ]
        err_rows.sort(
            key=lambda r: (0 if r.get("model") == "moc2a_vanilla" else 1, -float(r.get("image_score") or 0.0))
        )
        for row in err_rows:
            rec = by_id.get(row["id"])
            if rec is not None and rec not in clean_cands:
                clean_cands.append(rec)

    for rec in records:
        if rec["label"] == 0 and rec["control_population"] == "full_receipt" and rec not in clean_cands:
            clean_cands.append(rec)
    _pick_pool("clean_183_contrast", clean_cands, clean_contrast)

    out_ids.parent.mkdir(parents=True, exist_ok=True)
    id_lines = [
        "# Curated representative cases for Mốc 2b (BG-SRM) forensic visualization (300 DPI)",
        f"# Manifest: {manifest.resolve()}",
    ]
    last_cat = None
    meta_rows = []
    for cat, rec in selected:
        if cat != last_cat:
            id_lines.append(f"# --- {cat} ---")
            last_cat = cat
        id_lines.append(rec["id"])
        meta_rows.append(
            {
                "category": cat,
                "id": rec["id"],
                "source_id": rec["source_id"],
                "dataset": rec["dataset"],
                "subset": rec["subset"],
                "op": rec["op"],
                "label": rec["label"],
                "localization": rec["localization"],
                "image": str(rec["image"]),
                "mask": str(rec["mask"]) if rec["mask"] else "",
                "ocr": str(rec["ocr"]) if rec["ocr"] else "",
            }
        )
    out_ids.write_text("\n".join(id_lines) + "\n", encoding="utf-8")

    meta_path = out_meta or out_ids.with_suffix(".meta.csv")
    if meta_rows:
        with meta_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(meta_rows[0]))
            writer.writeheader()
            writer.writerows(meta_rows)
    return meta_rows


def _robust_norm(arr: np.ndarray, p_low: float = 1.0, p_high: float = 99.5) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    lo = float(np.percentile(arr, p_low))
    hi = float(np.percentile(arr, p_high))
    if hi - lo < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _collapse_feature_map(tensor: np.ndarray | None, mode: str = "l2") -> np.ndarray | None:
    if tensor is None:
        return None
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.ndim == 2:
        return _robust_norm(np.abs(arr))
    if arr.ndim == 3:
        if mode == "abs_mean":
            return _robust_norm(np.abs(arr).mean(axis=0))
        return _robust_norm(np.sqrt(np.mean(arr ** 2, axis=0)))
    return None


def _load_ocr_for_vis(rec: dict, shape_hw: tuple[int, int], rgb: np.ndarray) -> np.ndarray:
    ocr_p = rec.get("ocr")
    if ocr_p is not None and Path(ocr_p).is_file():
        with Image.open(ocr_p) as im:
            arr = np.asarray(im.convert("L"))
        if arr.shape != shape_hw:
            arr = np.asarray(
                Image.fromarray(arr).resize((shape_hw[1], shape_hw[0]), resample=Image.NEAREST)
            )
        return (arr > 0).astype(np.uint8)
    return extract_text_mask_morph(rgb)


def _topk_score(prob: np.ndarray, pct: float = 0.1) -> float:
    flat = prob.reshape(-1)
    k = max(1, int(np.ceil(flat.size * (pct / 100.0))))
    return float(np.mean(np.partition(flat, -k)[-k:]))


def render_forensic_plots(
    *,
    manifest: Path,
    id_list: Path,
    forensic_dir: Path,
    out_dir: Path,
    vanilla_maps_dir: Path | None = None,
    dpi: int = 300,
) -> dict:
    """Render 300 DPI 6-panel forensic figures (+ optional Vanilla vs BG-SRM panels) and contact sheet."""
    records = {r["id"]: r for r in read_records(manifest)}
    ids = [
        ln.split("#", 1)[0].strip()
        for ln in id_list.read_text(encoding="utf-8").splitlines()
        if ln.split("#", 1)[0].strip()
    ]
    if not ids:
        raise ValueError(f"No sample IDs found in {id_list}")

    cases_dir = out_dir / "cases"
    comp_dir = out_dir / "vanilla_vs_bgsrm"
    cases_dir.mkdir(parents=True, exist_ok=True)
    if vanilla_maps_dir is not None:
        comp_dir.mkdir(parents=True, exist_ok=True)

    rendered = []
    skipped = []
    thumbs = []

    for sid in ids:
        rec = records.get(sid)
        npz_path = forensic_dir / f"{sid}.npz"
        if rec is None or not npz_path.is_file():
            skipped.append(sid)
            continue

        with Image.open(rec["image"]) as im:
            rgb = np.asarray(im.convert("RGB"))
        h, w = rgb.shape[:2]

        if rec["mask"] is not None and Path(rec["mask"]).is_file():
            gt = load_binary_mask(rec["mask"]).astype(np.float32)
            if gt.shape != (h, w):
                gt = np.asarray(Image.fromarray((gt * 255).astype(np.uint8)).resize((w, h), Image.NEAREST)) > 127
                gt = gt.astype(np.float32)
        else:
            gt = np.zeros((h, w), dtype=np.float32)

        ocr = _load_ocr_for_vis(rec, (h, w), rgb)

        with np.load(npz_path, allow_pickle=False) as z:
            prob = np.asarray(z["prob"], dtype=np.float32)
            ppe_map = _collapse_feature_map(z["pp_maps"] if "pp_maps" in z else None, mode="l2")
            if "bg_dev" in z:
                srm_vis = _collapse_feature_map(z["bg_dev"], mode="abs_mean")
                srm_title = "High-Freq BG-SRM (|bg_dev|)"
            elif "srm_map" in z:
                srm_vis = _collapse_feature_map(z["srm_map"], mode="l2")
                srm_title = "High-Freq SRM Map"
            else:
                srm_vis = _collapse_feature_map(z["srm_residuals"] if "srm_residuals" in z else None, mode="abs_mean")
                srm_title = "High-Freq SRM Residuals"

        if ppe_map is None:
            ppe_map = np.zeros((h, w), dtype=np.float32)
        if srm_vis is None:
            srm_vis = np.zeros((h, w), dtype=np.float32)

        fig, axes = plt.subplots(1, 6, figsize=(19.5, 4.0), constrained_layout=True)
        lbl_str = "FORGED" if rec["label"] == 1 else "PRISTINE (Clean)"
        fig.suptitle(
            f"{sid} | {rec['dataset']}:{rec['op']} | {lbl_str} | "
            f"max={float(prob.max()):.3f}, top0.1%={_topk_score(prob, 0.1):.3f}",
            fontsize=11,
            fontweight="bold",
        )

        axes[0].imshow(rgb)
        axes[0].set_title("1. Input RGB", fontsize=9.5)

        axes[1].imshow(gt, cmap="gray", vmin=0.0, vmax=1.0)
        axes[1].set_title("2. Ground Truth" if rec["label"] == 1 else "2. GT (Clean=0)", fontsize=9.5)

        # Show background (ocr == 0) bright paper vs dark text strokes
        bg_vis = np.where(ocr == 0, 0.90, 0.15)
        axes[2].imshow(bg_vis, cmap="gray", vmin=0.0, vmax=1.0)
        axes[2].set_title("3. OCR BG (white: ocr==0)", fontsize=9.5)

        axes[3].imshow(ppe_map, cmap="inferno", vmin=0.0, vmax=1.0)
        axes[3].set_title("4. Low-Freq PPE", fontsize=9.5)

        axes[4].imshow(srm_vis, cmap="magma", vmin=0.0, vmax=1.0)
        axes[4].set_title(f"5. {srm_title}", fontsize=9.5)

        axes[5].imshow(rgb)
        axes[5].imshow(prob, cmap="jet", alpha=0.52, vmin=0.0, vmax=1.0)
        axes[5].set_title("6. BG-SRM Pred Overlay", fontsize=9.5)

        for ax in axes:
            ax.axis("off")

        panel_out = cases_dir / f"{sid}.png"
        fig.savefig(panel_out, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        rendered.append(sid)

        with Image.open(panel_out) as im_p:
            thumbs.append((sid, np.asarray(im_p.convert("RGB"))))

        if vanilla_maps_dir is not None and (vanilla_maps_dir / f"{sid}.npy").is_file():
            van_prob = np.load(vanilla_maps_dir / f"{sid}.npy", allow_pickle=False).astype(np.float32)
            vfig, vax = plt.subplots(1, 3, figsize=(11.5, 4.0), constrained_layout=True)
            vfig.suptitle(
                f"{sid} ({rec['dataset']}): Vanilla SRM (max={float(van_prob.max()):.3f}) "
                f"vs BG-SRM (max={float(prob.max()):.3f})",
                fontsize=10.5,
                fontweight="bold",
            )
            vax[0].imshow(rgb)
            vax[0].set_title("Input RGB", fontsize=9.5)
            vax[1].imshow(rgb)
            vax[1].imshow(van_prob, cmap="jet", alpha=0.55, vmin=0.0, vmax=1.0)
            vax[1].set_title(f"Vanilla SRM (top0.1%={_topk_score(van_prob, 0.1):.3f})", fontsize=9.5)
            vax[2].imshow(rgb)
            vax[2].imshow(prob, cmap="jet", alpha=0.55, vmin=0.0, vmax=1.0)
            vax[2].set_title(f"BG-SRM (top0.1%={_topk_score(prob, 0.1):.3f})", fontsize=9.5)
            for ax in vax:
                ax.axis("off")
            vfig.savefig(comp_dir / f"{sid}_vanilla_vs_bgsrm.png", dpi=dpi, bbox_inches="tight")
            plt.close(vfig)

    if thumbs:
        nrows = len(thumbs)
        sheet, s_axes = plt.subplots(nrows, 1, figsize=(16.0, 2.8 * nrows), constrained_layout=True)
        if nrows == 1:
            s_axes = [s_axes]
        for ax, (sid, img_arr) in zip(s_axes, thumbs):
            ax.imshow(img_arr)
            ax.axis("off")
        sheet.savefig(out_dir / "forensic_contact_sheet.png", dpi=150, bbox_inches="tight")
        plt.close(sheet)

    readme = [
        "# Forensic Maps Bundle (300 DPI) — PPE (Low-Freq) vs BG-SRM (High-Freq)",
        "",
        f"- Rendered cases ({len(rendered)}): {', '.join(rendered)}",
        f"- Skipped (missing record or `.npz`): {len(skipped)}" + (f" ({', '.join(skipped)})" if skipped else ""),
        "",
        "## Panel Layout (`cases/<id>.png`, 300 DPI)",
        "1. **Input RGB**: Ảnh hóa đơn đầu vào.",
        "2. **Ground Truth**: Vùng giả mạo thực tế (hoặc toàn đen cho ảnh sạch đối chứng).",
        "3. **OCR Background (`ocr_mask == 0`)**: Vùng nền giấy thật (trắng) dùng để đối chiếu phương sai nhiễu nền cục bộ; nét chữ (đen) bị loại trừ.",
        "4. **Low-Freq PPE**: L2 norm các kênh `pp_maps` từ nhánh Paper-Print Enhancement (nhạy màu nền / độ sáng vĩ mô).",
        "5. **High-Freq BG-SRM (`|bg_dev|`)**: Độ lệch nhiễu tần số cao chuẩn hóa theo nền giấy thật `log((sigma_loc + delta) / (sigma_bg + delta))`.",
        "6. **BG-SRM Pred Overlay**: Xác suất dự đoán cuối cùng phủ trên ảnh gốc.",
        "",
        "## Raw `.npz` Tensor Keys",
        "- `prob`: `(H, W)` float32 probability map in `[0, 1]`",
        "- `pp_maps`: `(C, H, W)` float32 low-frequency PPE feature maps",
        "- `srm_residuals`: `(3, H, W)` float32 truncated SRM residuals `[-3, +3]`",
        "- `bg_dev`: `(3, H, W)` float32 background-guided variance deviation map (only for BG-SRM)",
        "- `srm_map`: `(H_hidden, H, W)` float32 learned SRM residual feature map",
    ]
    (out_dir / "README_FOR_MY.md").write_text("\n".join(readme) + "\n", encoding="utf-8")
    return {"rendered": rendered, "skipped": skipped, "out_dir": str(out_dir)}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="subcmd", required=True)

    p_sel = sub.add_parser("select", help="Select representative IDs covering all generators & contrast cases")
    p_sel.add_argument("--manifest", type=Path, required=True)
    p_sel.add_argument("--out-ids", type=Path, required=True)
    p_sel.add_argument("--out-meta", type=Path, default=None)
    p_sel.add_argument("--error-cases", type=Path, default=None)
    p_sel.add_argument("--per-image", type=Path, default=None)
    p_sel.add_argument("--per-group", type=int, default=2)
    p_sel.add_argument("--clean-contrast", type=int, default=4)
    p_sel.add_argument("--condition", default="original")

    p_plt = sub.add_parser("plot", help="Render 300 DPI forensic comparison figures from .npz dumps")
    p_plt.add_argument("--manifest", type=Path, required=True)
    p_plt.add_argument("--id-list", type=Path, required=True)
    p_plt.add_argument("--forensic-dir", type=Path, required=True)
    p_plt.add_argument("--vanilla-maps", type=Path, default=None)
    p_plt.add_argument("--out-dir", type=Path, required=True)
    p_plt.add_argument("--dpi", type=int, default=300)
    return ap.parse_args()


def main():
    args = parse_args()
    if args.subcmd == "select":
        rows = select_representative_cases(
            manifest=args.manifest,
            out_ids=args.out_ids,
            out_meta=args.out_meta,
            error_cases_csv=args.error_cases,
            per_image_csv=args.per_image,
            per_group=args.per_group,
            clean_contrast=args.clean_contrast,
            condition=args.condition,
        )
        print(f"[OK] Selected {len(rows)} representative cases -> {args.out_ids}")
    else:
        summary = render_forensic_plots(
            manifest=args.manifest,
            id_list=args.id_list,
            forensic_dir=args.forensic_dir,
            out_dir=args.out_dir,
            vanilla_maps_dir=args.vanilla_maps,
            dpi=args.dpi,
        )
        print(
            f"[OK] Rendered {len(summary['rendered'])} 300 DPI forensic figures -> {args.out_dir} "
            f"(skipped={len(summary['skipped'])})"
        )


if __name__ == "__main__":
    main()
