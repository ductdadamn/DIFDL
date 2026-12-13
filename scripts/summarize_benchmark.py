#!/usr/bin/env python3
"""Merge eval_metrics.py outputs across models into report-ready tables and error-case indices."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


def _read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _fmt(val: str | None, digits: int = 4) -> str:
    if val is None or val == "":
        return "N/A"
    return f"{float(val):.{digits}f}"


def _fmt_pair(f1: str | None, iou: str | None) -> str:
    if (f1 is None or f1 == "") and (iou is None or iou == ""):
        return "N/A"
    return f"{_fmt(f1)} / {_fmt(iou)}"


def build_comparison_rows(summary_rows: list[dict], model_order: list[str] | None = None) -> list[dict]:
    by_key = {
        (r["model"], r["condition"], r["group"], r["value"]): r
        for r in summary_rows
    }
    models = list(dict.fromkeys(r["model"] for r in summary_rows))
    if model_order:
        ordered = [m for m in model_order if m in models]
        ordered.extend(m for m in models if m not in ordered)
        models = ordered

    def get(m, cond, grp, val):
        return by_key.get((m, cond, grp, val), {})

    out = []
    for m in models:
        ts = get(m, "original", "dataset", "tsroie")
        lama = get(m, "original", "dataset", "lama")
        sd15 = get(m, "original", "dataset", "sd15")
        lama_sd = get(m, "original", "pool", "lama+sd15")
        sd15_qa = get(m, "original", "pool", "sd15_clean_qa")
        anyt = get(m, "original", "dataset", "anytext")
        anyt_rep = get(m, "original", "dataset_op", "anytext:replacement")
        anyt_ins = get(m, "original", "dataset_op", "anytext:insertion")
        td2 = get(m, "original", "dataset", "textdiffuser")
        td2_rep = get(m, "original", "dataset_op", "textdiffuser:replacement")
        td2_ins = get(m, "original", "dataset_op", "textdiffuser:insertion")
        comm = get(m, "original", "dataset", "commercial")
        comm_local = get(m, "original", "pool", "commercial_local")
        comm_full = get(m, "original", "pool", "commercial_fullpage")
        comm_auc = get(m, "original", "pool", "commercial_vs_full_receipt")
        fpr183 = get(m, "original", "control_population", "full_receipt")

        qf70_seen = get(m, "qf70", "pool", "seen_single_pass") or get(m, "qf70", "pool", "lama+sd15")
        qf70_unseen = get(m, "qf70", "subset", "unseen")
        qf70_tsroie = get(m, "qf70", "dataset", "tsroie")
        qf50_seen = get(m, "qf50", "pool", "seen_single_pass") or get(m, "qf50", "pool", "lama+sd15")
        qf50_unseen = get(m, "qf50", "subset", "unseen")
        qf50_tsroie = get(m, "qf50", "dataset", "tsroie")

        out.append(
            {
                "model": m,
                "tsroie_f1": _fmt(ts.get("pixel_f1")),
                "tsroie_iou": _fmt(ts.get("pixel_iou")),
                "lama_f1": _fmt(lama.get("pixel_f1")),
                "lama_iou": _fmt(lama.get("pixel_iou")),
                "sd15_f1": _fmt(sd15.get("pixel_f1")),
                "sd15_iou": _fmt(sd15.get("pixel_iou")),
                "sd15_clean_qa_f1": _fmt(sd15_qa.get("pixel_f1")),
                "lama_sd15_f1": _fmt(lama_sd.get("pixel_f1")),
                "lama_sd15_iou": _fmt(lama_sd.get("pixel_iou")),
                "lama_sd15_auc": _fmt(lama_sd.get("image_auc")),
                "anytext_f1": _fmt(anyt.get("pixel_f1")),
                "anytext_iou": _fmt(anyt.get("pixel_iou")),
                "anytext_rep_f1": _fmt(anyt_rep.get("pixel_f1")),
                "anytext_ins_f1": _fmt(anyt_ins.get("pixel_f1")),
                "textdiffuser_f1": _fmt(td2.get("pixel_f1")),
                "textdiffuser_iou": _fmt(td2.get("pixel_iou")),
                "textdiffuser_rep_f1": _fmt(td2_rep.get("pixel_f1")),
                "textdiffuser_ins_f1": _fmt(td2_ins.get("pixel_f1")),
                "commercial_auc": _fmt(
                    comm_auc.get("image_auc") or comm_full.get("image_auc") or comm.get("image_auc")
                ),
                "commercial_f1": _fmt(comm_local.get("pixel_f1") or comm.get("pixel_f1")),
                "clean_183_fpr": _fmt(fpr183.get("image_fpr")),
                "clean_183_n": fpr183.get("n_pristine") or "0",
                "qf70_seen_1pass_f1": _fmt(qf70_seen.get("pixel_f1")),
                "qf70_unseen_f1": _fmt(qf70_unseen.get("pixel_f1")),
                "qf70_tsroie_2pass_f1": _fmt(qf70_tsroie.get("pixel_f1")),
                "qf50_seen_1pass_f1": _fmt(qf50_seen.get("pixel_f1")),
                "qf50_unseen_f1": _fmt(qf50_unseen.get("pixel_f1")),
                "qf50_tsroie_2pass_f1": _fmt(qf50_tsroie.get("pixel_f1")),
            }
        )
    return out


def render_markdown(rows: list[dict]) -> str:
    headers = [
        "Model",
        "Seen: T-SROIE (F1 / IoU)",
        "Seen: LaMa + SD-1.5 (F1 / IoU)",
        "Unseen: AnyText (F1 / IoU)",
        "Unseen: TextDiffuser (F1 / IoU)",
        "Wild: Commercial (AUC / F1)",
        "183 Clean (FPR ↓)",
        "QF70 Seen1P / Unseen / T-SROIE2P (F1)",
        "QF50 Seen1P / Unseen / T-SROIE2P (F1)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        vals = [
            r["model"],
            f"{r['tsroie_f1']} / {r['tsroie_iou']}",
            f"{r['lama_sd15_f1']} / {r['lama_sd15_iou']}",
            f"{r['anytext_f1']} / {r['anytext_iou']}",
            f"{r['textdiffuser_f1']} / {r['textdiffuser_iou']}",
            f"{r['commercial_auc']} / {r['commercial_f1']}",
            f"{r['clean_183_fpr']} (n={r['clean_183_n']})",
            f"{r['qf70_seen_1pass_f1']} / {r['qf70_unseen_f1']} / {r['qf70_tsroie_2pass_f1']}",
            f"{r['qf50_seen_1pass_f1']} / {r['qf50_unseen_f1']} / {r['qf50_tsroie_2pass_f1']}",
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def build_commercial_rows(summary_rows: list[dict], model_order: list[str] | None = None) -> list[dict]:
    """Build separated Test Set 4 (Commercial AI) summary rows: local vs fullpage vs passthrough."""
    by_key = {
        (r["model"], r["condition"], r["group"], r["value"]): r
        for r in summary_rows
    }
    models = list(dict.fromkeys(r["model"] for r in summary_rows))
    if model_order:
        ordered = [m for m in model_order if m in models]
        ordered.extend(m for m in models if m not in ordered)
        models = ordered

    def get(m, grp, val):
        return by_key.get((m, "original", grp, val), {})

    out = []
    for m in models:
        loc = get(m, "pool", "commercial_local")
        full = get(m, "pool", "commercial_fullpage")
        pt = get(m, "pool", "commercial_passthrough")

        loc_gpt = get(m, "op", "local_chatgpt")
        loc_gem = get(m, "op", "local_gemini")
        loc_cnv = get(m, "op", "local_canva")
        full_gpt = get(m, "op", "fullpage_chatgpt")
        full_gem = get(m, "op", "fullpage_gemini")
        full_cnv = get(m, "op", "fullpage_canva")

        out.append(
            {
                "model": m,
                "local_n": loc.get("n_forged") or "0",
                "local_f1": _fmt(loc.get("pixel_f1")),
                "local_iou": _fmt(loc.get("pixel_iou")),
                "local_auc": _fmt(loc.get("image_auc")),
                "local_paired_fpr": _fmt(loc.get("image_fpr")),
                "fullpage_n": full.get("n_forged") or "0",
                "fullpage_auc": _fmt(full.get("image_auc")),
                "fullpage_tpr": _fmt(full.get("image_tpr")),
                "fullpage_paired_fpr": _fmt(full.get("image_fpr")),
                "passthrough_n": pt.get("n_pristine") or "0",
                "passthrough_fpr": _fmt(pt.get("image_fpr")),
                "local_chatgpt_f1": _fmt(loc_gpt.get("pixel_f1")),
                "local_gemini_f1": _fmt(loc_gem.get("pixel_f1")),
                "local_canva_f1": _fmt(loc_cnv.get("pixel_f1")),
                "fullpage_chatgpt_auc": _fmt(full_gpt.get("image_auc")),
                "fullpage_gemini_auc": _fmt(full_gem.get("image_auc")),
                "fullpage_canva_auc": _fmt(full_cnv.get("image_auc")),
            }
        )
    return out


def render_commercial_markdown(rows: list[dict]) -> str:
    headers = [
        "Model",
        "Local (F1 / IoU)",
        "Local (AUC / Paired FPR↓)",
        "Fullpage (AUC / TPR↑ / Paired FPR↓)",
        "Pass-through (FPR↓)",
        "Local GPT / Gemini / Canva (F1)",
        "Fullpage GPT / Gemini / Canva (AUC)",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        vals = [
            r["model"],
            f"{r['local_f1']} / {r['local_iou']} (n={r['local_n']})",
            f"{r['local_auc']} / {r['local_paired_fpr']}",
            f"{r['fullpage_auc']} / {r['fullpage_tpr']} / {r['fullpage_paired_fpr']} (n={r['fullpage_n']})",
            f"{r['passthrough_fpr']} (n={r['passthrough_n']})",
            f"{r['local_chatgpt_f1']} / {r['local_gemini_f1']} / {r['local_canva_f1']}",
            f"{r['fullpage_chatgpt_auc']} / {r['fullpage_gemini_auc']} / {r['fullpage_canva_auc']}",
        ]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


def extract_error_cases(per_image_rows: list[dict], top_k: int = 10) -> list[dict]:
    out = []
    models = sorted({r["model"] for r in per_image_rows})
    for m in models:
        m_rows = [r for r in per_image_rows if r["model"] == m]
        # 1. Worst localization errors per (condition, dataset)
        by_ds = {}
        for r in m_rows:
            if r["label"] == "1" and r["pixel_f1"] not in (None, ""):
                by_ds.setdefault((r["condition"], r["dataset"]), []).append(r)
        for (cond, ds), items in sorted(by_ds.items()):
            items.sort(key=lambda x: float(x["pixel_f1"]))
            for rank_i, item in enumerate(items[:top_k], start=1):
                out.append(
                    {
                        "category": "worst_localization",
                        "model": m,
                        "condition": cond,
                        "dataset": ds,
                        "op": item["op"],
                        "rank": rank_i,
                        "id": item["id"],
                        "source_id": item["source_id"],
                        "pixel_f1": item["pixel_f1"],
                        "pixel_iou": item["pixel_iou"],
                        "image_score": item["image_score"],
                        "qa_flag": item.get("qa_flag", ""),
                        "image_path": item["image_path"],
                    }
                )

        # 2. Highest false alarms on 183 clean full receipts
        fp_full = [
            r for r in m_rows if r["label"] == "0" and r["control_population"] == "full_receipt"
        ]
        fp_full.sort(key=lambda x: float(x["image_score"]), reverse=True)
        for rank_i, item in enumerate(fp_full[:top_k], start=1):
            out.append(
                {
                    "category": "false_alarm_full_receipt",
                    "model": m,
                    "condition": item["condition"],
                    "dataset": item["dataset"],
                    "op": item["op"],
                    "rank": rank_i,
                    "id": item["id"],
                    "source_id": item["source_id"],
                    "pixel_f1": "",
                    "pixel_iou": "",
                    "image_score": item["image_score"],
                    "qa_flag": item.get("qa_flag", ""),
                    "image_path": item["image_path"],
                }
            )
    return out


def summarize_dirs(eval_dirs: list[Path], out_dir: Path, model_order: list[str] | None = None, top_k: int = 10):
    summary_rows, per_image_rows = [], []
    for d in eval_dirs:
        s_csv = d / "summary.csv"
        p_csv = d / "per_image.csv"
        if not s_csv.is_file():
            raise FileNotFoundError(f"Missing summary.csv in {d}")
        summary_rows.extend(_read_csv(s_csv))
        if p_csv.is_file():
            per_image_rows.extend(_read_csv(p_csv))

    comp_rows = build_comparison_rows(summary_rows, model_order=model_order)
    out_dir.mkdir(parents=True, exist_ok=True)

    comp_csv = out_dir / "comparison_table.csv"
    with comp_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comp_rows[0]))
        writer.writeheader()
        writer.writerows(comp_rows)

    comp_md = out_dir / "comparison_table.md"
    comp_md.write_text(render_markdown(comp_rows), encoding="utf-8")

    has_comm = any(
        r.get("group") == "pool"
        and r.get("value") in ("commercial_local", "commercial_fullpage", "commercial_passthrough")
        for r in summary_rows
    )
    if has_comm:
        comm_rows = build_commercial_rows(summary_rows, model_order=model_order)
        comm_csv = out_dir / "commercial_table.csv"
        with comm_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(comm_rows[0]))
            writer.writeheader()
            writer.writerows(comm_rows)
        (out_dir / "commercial_table.md").write_text(render_commercial_markdown(comm_rows), encoding="utf-8")

    err_rows = extract_error_cases(per_image_rows, top_k=top_k) if per_image_rows else []
    err_csv = out_dir / "error_cases.csv"
    if err_rows:
        with err_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(err_rows[0]))
            writer.writeheader()
            writer.writerows(err_rows)

    return comp_csv, comp_md, err_csv


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--eval-dir", type=Path, action="append", required=True, help="Directory with summary.csv")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model-order", nargs="*", default=None)
    ap.add_argument("--top-k", type=int, default=10)
    return ap.parse_args()


def main():
    args = parse_args()
    comp_csv, comp_md, err_csv = summarize_dirs(args.eval_dir, args.out, args.model_order, args.top_k)
    print(f"[OK] Comparison table -> {comp_csv}, {comp_md}")
    if (args.out / "commercial_table.md").is_file():
        print(f"[OK] Commercial table -> {args.out / 'commercial_table.csv'}, {args.out / 'commercial_table.md'}")
    if err_csv.is_file():
        print(f"[OK] Error cases      -> {err_csv}")


if __name__ == "__main__":
    main()
