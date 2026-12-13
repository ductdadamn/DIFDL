#!/usr/bin/env python3
"""Calibrate per-model image-level thresholds strictly on the validation split (zero test leakage).

Sweeps candidate thresholds over saved Val probability maps for one or more aggregation rules
(e.g., max, topk:0.1, topk:0.5, topk:1.0) and reports:
  - youden_j : threshold maximizing (TPR - FPR)
  - max_f1   : threshold maximizing image-level F1
  - fpr_05   : threshold achieving Val FPR <= 0.05 with highest TPR
  - fpr_10   : threshold achieving Val FPR <= 0.10 with highest TPR
  - fixed_05 : baseline reference at threshold 0.50

Outputs JSON files directly consumable by `eval_metrics.py --image-thresholds-json`
plus a concise Markdown report (`val_calibration_report.md`) for academic review.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_metrics import (  # noqa: E402
    _deduplicate,
    _roc_auc_score,
    read_records,
    score_records,
    sha256_file,
)


def parse_agg_spec(spec: str) -> tuple[str, float, str]:
    """Parse 'max' or 'topk:0.1' into (aggregation, top_percent, slug)."""
    raw = spec.strip().lower()
    if raw == "max":
        return "max", 1.0, "max"
    if raw.startswith("topk:"):
        pct_str = raw.split(":", 1)[1]
        pct = float(pct_str)
        if not 0.0 < pct <= 100.0:
            raise ValueError(f"top_percent out of (0, 100]: {spec}")
        slug = f"topk_{pct_str.replace('.', 'p')}"
        return "topk", pct, slug
    raise ValueError(f"Invalid aggregation spec '{spec}' (expected 'max' or 'topk:<pct>')")


def _metrics_at(y_true: np.ndarray, y_score: np.ndarray, thr: float) -> dict[str, float]:
    pred = y_score >= thr
    pos = y_true == 1
    neg = ~pos
    tp = int(np.count_nonzero(pred & pos))
    fp = int(np.count_nonzero(pred & neg))
    fn = int(np.count_nonzero((~pred) & pos))
    n_pos = int(np.count_nonzero(pos))
    n_neg = int(np.count_nonzero(neg))
    tpr = tp / n_pos if n_pos else 0.0
    fpr = fp / n_neg if n_neg else 0.0
    prec = tp / max(tp + fp, 1)
    f1 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    return {
        "threshold": round(float(thr), 6),
        "tpr": round(float(tpr), 6),
        "fpr": round(float(fpr), 6),
        "precision": round(float(prec), 6),
        "f1": round(float(f1), 6),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def calibrate_binary_scores(y_true: np.ndarray, y_score: np.ndarray) -> dict[str, dict]:
    """Find optimal thresholds under multiple criteria from (y_true, y_score)."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    if not np.any(y_true == 1) or not np.any(y_true == 0):
        raise ValueError("Calibration requires both forged (label=1) and clean (label=0) records")

    uniq = np.unique(np.clip(y_score, 0.0, 1.0))
    cands = [0.0, 0.5, 1.0]
    cands.extend(uniq.tolist())
    if len(uniq) > 1:
        cands.extend(((uniq[:-1] + uniq[1:]) * 0.5).tolist())
    max_s = float(uniq.max())
    if max_s < 1.0:
        cands.append(min(1.0, max_s + 1e-6))
    candidates = sorted({round(float(np.clip(t, 0.0, 1.0)), 6) for t in cands})

    evaluated = [_metrics_at(y_true, y_score, t) for t in candidates]

    youden = max(
        evaluated,
        key=lambda m: (m["tpr"] - m["fpr"], m["f1"], -abs(m["threshold"] - 0.5)),
    )
    max_f1 = max(
        evaluated,
        key=lambda m: (m["f1"], -m["fpr"], -abs(m["threshold"] - 0.5)),
    )

    within_05 = [m for m in evaluated if m["fpr"] <= 0.05]
    if within_05:
        fpr_05 = max(within_05, key=lambda m: (m["tpr"], -m["fpr"], -m["threshold"]))
    else:
        fpr_05 = min(evaluated, key=lambda m: (m["fpr"], -m["tpr"], m["threshold"]))

    within_10 = [m for m in evaluated if m["fpr"] <= 0.10]
    if within_10:
        fpr_10 = max(within_10, key=lambda m: (m["tpr"], -m["fpr"], -m["threshold"]))
    else:
        fpr_10 = min(evaluated, key=lambda m: (m["fpr"], -m["tpr"], m["threshold"]))

    fixed_05 = _metrics_at(y_true, y_score, 0.5)
    auc = float(_roc_auc_score(y_true, y_score))

    return {
        "image_auc": round(auc, 6),
        "youden_j": youden,
        "max_f1": max_f1,
        "fpr_05": fpr_05,
        "fpr_10": fpr_10,
        "fixed_05": fixed_05,
    }


def _select_val_controls(controls: list[dict], control_population: str) -> list[dict]:
    if control_population == "full_receipt":
        picked = [r for r in controls if r["control_population"] == "full_receipt"]
    elif control_population == "paired_crop":
        picked = [r for r in controls if r["control_population"] == "paired_crop"]
    else:
        picked = list(controls)
    return _deduplicate(picked)


def run_calibration(
    *,
    manifest: Path,
    preds: dict[str, Path],
    out_dir: Path,
    aggregations: list[str],
    control_population: str = "full_receipt",
    pixel_threshold: float = 0.5,
) -> tuple[list[Path], Path]:
    records = read_records(manifest)
    non_val = [r for r in records if r["split"] != "val"]
    if non_val:
        raise ValueError(
            f"Anti-leakage violation: {manifest} contains {len(non_val)} non-val rows "
            f"(first id={non_val[0]['id']}, split={non_val[0]['split']}). Calibration is Val-only."
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_sha = sha256_file(manifest)
    json_paths: list[Path] = []
    report_lines = [
        "# Validation Threshold Calibration Report (Val-Only, Zero Test Leakage)",
        "",
        f"- Manifest: `{manifest.resolve()}` (`sha256={manifest_sha[:12]}...`)",
        f"- Clean control population: `{control_population}`",
        "",
    ]

    for spec in aggregations:
        agg, top_pct, slug = parse_agg_spec(spec)
        models_out: dict[str, dict] = {}
        n_forged = 0
        n_ctrl = 0

        for model_name, pred_dir in preds.items():
            scored = score_records(records, pred_dir, model_name, pixel_threshold, agg, top_pct)
            forged = [r for r in scored if r["label"] == 1]
            controls = _select_val_controls([r for r in scored if r["label"] == 0], control_population)
            if not forged or not controls:
                raise ValueError(
                    f"Insufficient Val data for model={model_name} (forged={len(forged)}, "
                    f"controls[{control_population}]={len(controls)})"
                )
            n_forged = len(forged)
            n_ctrl = len(controls)
            pool = forged + controls
            y_true = np.array([r["label"] for r in pool], dtype=np.int64)
            y_score = np.array([r["image_score"] for r in pool], dtype=np.float64)
            models_out[model_name] = calibrate_binary_scores(y_true, y_score)

        payload = {
            "protocol": "difdl-val-calibration-v1",
            "manifest": str(manifest.resolve()),
            "manifest_sha256": manifest_sha,
            "aggregation": agg,
            "top_percent": top_pct,
            "control_population": control_population,
            "n_val_forged": n_forged,
            "n_val_controls": n_ctrl,
            "models": models_out,
        }
        out_json = out_dir / f"val_thresholds_{slug}.json"
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        json_paths.append(out_json)

        agg_label = f"topk:{top_pct}%" if agg == "topk" else "max"
        report_lines.extend(
            [
                f"## Aggregation: `{agg_label}` (`n_forged={n_forged}`, `n_clean={n_ctrl}`)",
                "",
                "| Model | Val AUC | Fixed 0.5 (TPR / FPR) | Youden-J thr (TPR / FPR) | Max-F1 thr (TPR / FPR) | FPR<=5% thr (TPR / FPR) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for m_name, res in models_out.items():
            f05 = res["fixed_05"]
            yj = res["youden_j"]
            mf1 = res["max_f1"]
            fp5 = res["fpr_05"]
            report_lines.append(
                f"| `{m_name}` | {res['image_auc']:.4f} | "
                f"{f05['tpr']:.3f} / {f05['fpr']:.3f} | "
                f"**{yj['threshold']:.4f}** ({yj['tpr']:.3f} / {yj['fpr']:.3f}) | "
                f"**{mf1['threshold']:.4f}** ({mf1['tpr']:.3f} / {mf1['fpr']:.3f}) | "
                f"**{fp5['threshold']:.4f}** ({fp5['tpr']:.3f} / {fp5['fpr']:.3f}) |"
            )
        report_lines.append("")

    report_md = out_dir / "val_calibration_report.md"
    report_md.write_text("\n".join(report_lines), encoding="utf-8")
    return json_paths, report_md


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True, help="Validation-only CSV manifest")
    ap.add_argument("--pred", action="append", required=True, help="MODEL=DIRECTORY; repeatable")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--aggregations",
        nargs="+",
        default=["max", "topk:0.1", "topk:0.5", "topk:1.0"],
        help="Aggregation rules to sweep (e.g. max topk:0.1 topk:0.5 topk:1.0)",
    )
    ap.add_argument(
        "--control-population",
        choices=("full_receipt", "paired_crop", "all"),
        default="full_receipt",
        help="Val clean population used for threshold calibration (default: full_receipt)",
    )
    ap.add_argument("--pixel-threshold", type=float, default=0.5)
    return ap.parse_args()


def main():
    args = parse_args()
    preds: dict[str, Path] = {}
    for spec in args.pred:
        if "=" not in spec:
            raise ValueError("--pred must use MODEL=DIRECTORY")
        name, d = spec.split("=", 1)
        if not name or not d or name in preds:
            raise ValueError(f"Invalid or duplicate --pred spec: {spec}")
        preds[name] = Path(d)

    json_paths, report_md = run_calibration(
        manifest=args.manifest,
        preds=preds,
        out_dir=args.out_dir,
        aggregations=args.aggregations,
        control_population=args.control_population,
        pixel_threshold=args.pixel_threshold,
    )
    print(f"[OK] Calibration report -> {report_md}")
    for jp in json_paths:
        print(f"[OK] Threshold JSON     -> {jp}")


if __name__ == "__main__":
    main()
