"""Score saved probability maps using one declared manifest and metric protocol."""

from __future__ import annotations

from collections import defaultdict
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform

import numpy as np
from PIL import Image
try:
    from sklearn import __version__ as sklearn_version
    from sklearn.metrics import average_precision_score as _sklearn_ap_score
    from sklearn.metrics import roc_auc_score as _sklearn_roc_auc_score
except ImportError:  # Allow inference/manifest scripts & minimal venvs without scikit-learn
    sklearn_version = "numpy-fallback"
    _sklearn_ap_score = None
    _sklearn_roc_auc_score = None

PROTOCOL_VERSION = "difdl-eval-v2"


def _roc_auc_score(y_true, y_score) -> float:
    if _sklearn_roc_auc_score is not None:
        return float(_sklearn_roc_auc_score(y_true, y_score))
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.count_nonzero(y_true_arr == 1))
    n_neg = int(len(y_true_arr) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Only one class present in y_true. ROC AUC score is not defined in that case.")
    order = np.argsort(y_score_arr, kind="mergesort")
    scores_sorted = y_score_arr[order]
    true_sorted = y_true_arr[order]
    n = len(scores_sorted)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores_sorted[j + 1] == scores_sorted[i]:
            j += 1
        ranks[i : j + 1] = 0.5 * (i + j) + 1.0
        i = j + 1
    return float((ranks[true_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _average_precision_score(y_true, y_score) -> float:
    if _sklearn_ap_score is not None:
        return float(_sklearn_ap_score(y_true, y_score))
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_score_arr = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.count_nonzero(y_true_arr == 1))
    if n_pos == 0:
        return 0.0
    order = np.argsort(-y_score_arr, kind="mergesort")
    scores_desc = y_score_arr[order]
    true_desc = (y_true_arr[order] == 1).astype(np.int64)
    tp = 0
    total = 0
    prev_recall = 0.0
    ap = 0.0
    n = len(scores_desc)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores_desc[j + 1] == scores_desc[i]:
            j += 1
        tp += int(true_desc[i : j + 1].sum())
        total = j + 1
        recall = tp / n_pos
        precision = tp / total
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j + 1
    return float(ap)


def _mask_size_bin(area_pct: float | None) -> str | None:
    if area_pct is None:
        return None
    if area_pct < 0.2:
        return "tiny_lt_0.2pct"
    if area_pct < 1.0:
        return "small_0.2_to_1pct"
    return "medium_ge_1pct"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_binary_mask(mask_path: Path) -> np.ndarray:
    """Load grayscale mask and binarize (>127 for 0..255 masks incl. T-SROIE anti-aliased edges, >0 for 0/1)."""
    with Image.open(mask_path) as mask:
        arr = np.asarray(mask.convert("L"))
    if arr.max(initial=0) > 1:
        return arr > 127
    return arr > 0


def read_records(path: Path) -> list[dict]:
    path = Path(path).resolve()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Manifest needs unique column names")
        if "mask" not in reader.fieldnames:
            raise ValueError("Manifest missing 'mask' column")
        rows = list(reader)
    if not rows:
        raise ValueError("Manifest is empty")

    required = ("id", "source_id", "image", "label", "dataset", "subset", "split")
    ids, splits = set(), {}
    for row in rows:
        for key in required:
            if not row.get(key, "").strip():
                raise ValueError(f"Missing {key} in manifest row")
        sid = row["id"].strip()
        if sid.casefold() in ids:
            raise ValueError(f"Duplicate sample ID: {sid}")
        ids.add(sid.casefold())
        row["id"] = sid
        row["source_id"] = row["source_id"].strip()
        row["dataset"] = row["dataset"].strip()
        row["subset"] = row["subset"].strip()
        row["split"] = row["split"].strip()
        row["label"] = int(row["label"])
        if row["label"] not in (0, 1):
            raise ValueError(f"Invalid label for {sid}")
        if row["subset"] not in ("seen", "unseen", "commercial", "pristine"):
            raise ValueError(f"Invalid subset for {sid}")
        if (row["subset"] == "pristine") != (row["label"] == 0):
            raise ValueError(f"Pristine subset and label disagree for {sid}")
        if row["subset"] in ("unseen", "commercial") and row["split"] != "test":
            raise ValueError(f"{row['subset']} must be test-only: {sid}")

        loc = row.get("localization", "").strip()
        row["localization"] = int(loc) if loc else row["label"]
        if row["localization"] not in (0, 1) or (row["localization"] and not row["label"]):
            raise ValueError(f"Invalid localization label for {sid}")
        if row["label"] and not row["localization"] and row["subset"] != "commercial":
            raise ValueError(f"Only commercial positives may omit localization: {sid}")

        for key, default in (
            ("condition", "original"),
            ("op", "unspecified"),
            ("control_for", ""),
            ("control_id", ""),
            ("control_population", "unspecified"),
            ("pair_id", ""),
            ("qa_flag", ""),
        ):
            row[key] = row.get(key, "").strip() or default
        if row["label"] == 0 and row["control_population"] not in ("paired_crop", "full_receipt", "unspecified"):
            raise ValueError(f"Invalid control_population for {sid}: {row['control_population']}")

        for key in ("image", "mask", "ocr"):
            value = row.get(key, "").strip()
            if key == "mask" and value in ("0", "none", "None"):
                value = ""
            row[key] = (path.parent / value).resolve() if value else None

        previous = splits.setdefault(row["source_id"].casefold(), row["split"])
        if previous != row["split"]:
            raise ValueError(f"source_id crosses splits: {row['source_id']}")
        if row["localization"] and not row["mask"]:
            raise ValueError(f"Localization mask missing: {sid}")

    by_id = {r["id"]: r for r in rows}
    for row in rows:
        if not row["control_for"]:
            continue
        edited = by_id.get(row["control_for"])
        if row["label"] or edited is None or not edited["label"]:
            raise ValueError(f"Invalid control_for for {row['id']}")
        fields = ("source_id", "split", "condition", "dataset", "op")
        if any(row[k].casefold() != edited[k].casefold() for k in fields):
            raise ValueError(f"Paired control metadata differs: {row['id']}")
    return rows


def score_records(records, prediction_dir, model, pixel_threshold, aggregation, top_percent):
    results = []
    for record in records:
        stem = Path(prediction_dir) / record["id"]
        found = [Path(str(stem) + ext) for ext in (".npy", ".npz") if Path(str(stem) + ext).is_file()]
        if len(found) != 1:
            raise FileNotFoundError(f"Expected exactly one saved map for {record['id']} in {prediction_dir}")
        loaded = np.load(found[0], allow_pickle=False)
        if isinstance(loaded, np.ndarray):
            prob = loaded
        else:
            with loaded:
                if "map" not in loaded:
                    raise ValueError(f"NPZ map key missing: {record['id']}")
                prob = loaded["map"]
        if (
            prob.ndim != 2
            or prob.size == 0
            or prob.dtype.kind not in "buif"
            or not np.isfinite(prob).all()
            or prob.min() < 0
            or prob.max() > 1
        ):
            raise ValueError(f"Invalid probability map: {record['id']}")
        prob = prob.astype(np.float64, copy=False)

        with Image.open(record["image"]) as image:
            if prob.shape != (image.height, image.width):
                raise ValueError(
                    f"Map shape {prob.shape} != input image grid {(image.height, image.width)}: {record['id']}"
                )

        score = float(prob.max())
        if aggregation == "topk":
            n = max(1, math.ceil(prob.size * top_percent / 100.0))
            score = float(np.partition(prob.ravel(), prob.size - n)[-n:].mean(dtype=np.float64))

        f1 = iou = mask_area_pct = None
        if record["localization"]:
            gt = load_binary_mask(record["mask"])
            if gt.shape != prob.shape or not gt.any():
                raise ValueError(f"Invalid forged GT mask: {record['id']}")
            mask_area_pct = float(gt.mean() * 100.0)
            pred = prob >= pixel_threshold
            tp = int(np.count_nonzero(pred & gt))
            denom = int(pred.sum()) + int(gt.sum())
            union = denom - tp
            f1 = (2.0 * tp / denom) if denom > 0 else 0.0
            iou = (tp / union) if union > 0 else 0.0
        elif record["mask"]:
            if load_binary_mask(record["mask"]).any():
                raise ValueError(f"Pristine mask must be empty: {record['id']}")

        results.append(
            dict(
                model=model,
                id=record["id"],
                source_id=record["source_id"],
                dataset=record["dataset"],
                subset=record["subset"],
                split=record["split"],
                condition=record["condition"],
                op=record["op"],
                pair_id=record["pair_id"],
                qa_flag=record["qa_flag"],
                label=record["label"],
                localization=record["localization"],
                control_for=record["control_for"],
                control_id=record["control_id"],
                control_population=record["control_population"],
                mask_area_pct=mask_area_pct,
                image_score=score,
                pixel_f1=f1,
                pixel_iou=iou,
                image_path=str(record["image"]),
                image_sha256=sha256_file(record["image"]) if not record["label"] else "",
            )
        )
    return results


def _deduplicate(controls):
    unique = {}
    for row in controls:
        key = (row["source_id"].casefold(), row["control_id"] or "path:" + row["image_path"].casefold())
        old = unique.get(key)
        if old and any(old[k] != row[k] for k in ("image_sha256", "image_score", "control_population")):
            raise ValueError(f"Conflicting shared pristine control: {row['id']}")
        unique.setdefault(key, row)
    return list(unique.values())


def _select_controls_for_group(group, value, selected, forged, pristine, allow_unbound_controls):
    if not forged:
        return [r for r in selected if not r["label"]]

    linked = {r["id"] for r in forged}
    paired_controls = [r for r in pristine if r["control_for"] and r["control_for"] in linked]

    if group == "all":
        # Global condition pool includes paired controls + full-receipt controls when present.
        if allow_unbound_controls:
            return [r for r in pristine if not r["control_for"] or r["control_for"] in linked]
        return paired_controls + [
            r for r in pristine if not r["control_for"] and r["control_population"] == "full_receipt"
        ]

    if group == "pool" and value == "commercial_vs_full_receipt":
        return [r for r in pristine if r["control_population"] == "full_receipt"]

    if paired_controls:
        return paired_controls

    if allow_unbound_controls:
        return [r for r in pristine if not r["control_for"] and r["control_population"] != "full_receipt"]

    return []


def _clustered_bootstrap_ci(forged, localized, controls, image_threshold, n_iters, rng):
    """Compute 95% CIs clustered by unique source_id so derived crops/QFs stay coupled."""
    by_src_forged = defaultdict(list)
    by_src_loc = defaultdict(list)
    by_src_ctrl = defaultdict(list)
    sources_set = set()
    for r in forged:
        k = r["source_id"].casefold()
        by_src_forged[k].append(r)
        sources_set.add(k)
    for r in localized:
        k = r["source_id"].casefold()
        by_src_loc[k].append(r)
        sources_set.add(k)
    for r in controls:
        k = r["source_id"].casefold()
        by_src_ctrl[k].append(r)
        sources_set.add(k)

    sources = sorted(sources_set)
    n_src = len(sources)
    if n_src == 0 or n_iters <= 0:
        return {}

    samples = {"pixel_f1": [], "image_auc": [], "image_pr_auc": [], "image_recall": [], "image_fpr": []}
    for _ in range(n_iters):
        picked = [sources[int(i)] for i in rng.integers(0, n_src, size=n_src)]
        b_forged, b_loc, b_ctrl = [], [], []
        for s in picked:
            if s in by_src_forged:
                b_forged.extend(by_src_forged[s])
            if s in by_src_loc:
                b_loc.extend(by_src_loc[s])
            if s in by_src_ctrl:
                b_ctrl.extend(by_src_ctrl[s])
        if b_loc:
            samples["pixel_f1"].append(float(np.mean([r["pixel_f1"] for r in b_loc])))
        if b_forged:
            samples["image_recall"].append(float(np.mean([r["image_score"] >= image_threshold for r in b_forged])))
        if b_ctrl:
            samples["image_fpr"].append(float(np.mean([r["image_score"] >= image_threshold for r in b_ctrl])))
        if b_forged and b_ctrl:
            b_pool = b_forged + b_ctrl
            y_true_b = [r["label"] for r in b_pool]
            y_score_b = [r["image_score"] for r in b_pool]
            samples["image_auc"].append(float(_roc_auc_score(y_true_b, y_score_b)))
            samples["image_pr_auc"].append(float(_average_precision_score(y_true_b, y_score_b)))

    ci_out = {}
    for metric, vals in samples.items():
        if len(vals) >= 2:
            lo, hi = np.percentile(vals, [2.5, 97.5])
            ci_out[f"{metric}_ci_low"] = float(lo)
            ci_out[f"{metric}_ci_high"] = float(hi)
        else:
            ci_out[f"{metric}_ci_low"] = None
            ci_out[f"{metric}_ci_high"] = None
    return ci_out


def _build_condition_groups(batch):
    pristine = [r for r in batch if not r["label"]]
    forged_all = [r for r in batch if r["label"]]

    groups = [("all", "ALL", batch)]
    for field in ("subset", "dataset", "op", "control_population"):
        pool_src = pristine if field == "control_population" else batch
        values = {r[field] for r in pool_src}
        groups.extend(
            (field, value, [r for r in pool_src if r[field] == value])
            for value in sorted(values)
        )

    dataset_ops = sorted(
        {(r["dataset"], r["op"]) for r in forged_all if r["op"] != "unspecified"}
    )
    for ds, op_val in dataset_ops:
        groups.append(
            (
                "dataset_op",
                f"{ds}:{op_val}",
                [r for r in batch if r["dataset"] == ds and r["op"] == op_val],
            )
        )

    size_bins = defaultdict(list)
    for r in forged_all:
        if r.get("pixel_f1") is not None:
            bname = _mask_size_bin(r.get("mask_area_pct"))
            if bname is not None:
                size_bins[bname].append(r)
    for bname in ("tiny_lt_0.2pct", "small_0.2_to_1pct", "medium_ge_1pct"):
        if size_bins.get(bname):
            groups.append(("size_bin", bname, size_bins[bname]))

    lama_sd = [r for r in batch if r["dataset"] in ("lama", "sd15")]
    if any(r["dataset"] == "lama" for r in lama_sd) and any(r["dataset"] == "sd15" for r in lama_sd):
        groups.append(("pool", "lama+sd15", lama_sd))

    if any(r["dataset"] == "tsroie" for r in forged_all) and any(
        r["dataset"] in ("lama", "sd15") for r in forged_all
    ):
        groups.append(
            (
                "pool",
                "seen_single_pass",
                [r for r in batch if r["subset"] == "seen" and r["dataset"] != "tsroie"],
            )
        )

    sd15_flagged = [r for r in forged_all if r["dataset"] == "sd15" and r["qa_flag"]]
    if sd15_flagged:
        groups.append(
            (
                "pool",
                "sd15_clean_qa",
                [r for r in batch if r["dataset"] == "sd15" and not r["qa_flag"]],
            )
        )

    comm_forged = [r for r in forged_all if r["subset"] == "commercial"]
    full_clean = [r for r in pristine if r["control_population"] == "full_receipt"]
    if comm_forged and full_clean:
        groups.append(("pool", "commercial_vs_full_receipt", comm_forged + full_clean))

    return pristine, groups


def summarize(rows, image_threshold, allow_unbound_controls=False, bootstrap_iters=0, bootstrap_seed=42):
    rng = np.random.default_rng(bootstrap_seed) if bootstrap_iters > 0 else None
    output = []
    for model in sorted({r["model"] for r in rows}):
        for condition in sorted({r["condition"] for r in rows if r["model"] == model}):
            batch = [r for r in rows if r["model"] == model and r["condition"] == condition]
            pristine, groups = _build_condition_groups(batch)

            for group, value, selected in groups:
                forged = [r for r in selected if r["label"]]
                localized = [r for r in forged if r["pixel_f1"] is not None]
                controls = _select_controls_for_group(
                    group, value, selected, forged, pristine, allow_unbound_controls
                )
                n_rows = len(controls)
                controls = _deduplicate(controls)
                pool = forged + controls
                if forged and controls:
                    y_true = [r["label"] for r in pool]
                    y_score = [r["image_score"] for r in pool]
                    auc = float(_roc_auc_score(y_true, y_score))
                    pr_auc = float(_average_precision_score(y_true, y_score))
                else:
                    auc = None
                    pr_auc = None
                row_out = dict(
                    model=model,
                    condition=condition,
                    group=group,
                    value=value,
                    n_forged=len(forged),
                    n_localization=len(localized),
                    n_pristine_rows=n_rows,
                    n_pristine=len(controls),
                    n_forged_receipts=len({r["source_id"].casefold() for r in forged}),
                    n_pristine_receipts=len({r["source_id"].casefold() for r in controls}),
                    n_source_receipts=len({r["source_id"].casefold() for r in pool}),
                    pixel_f1=float(np.mean([r["pixel_f1"] for r in localized])) if localized else None,
                    pixel_iou=float(np.mean([r["pixel_iou"] for r in localized])) if localized else None,
                    image_auc=auc,
                    image_pr_auc=pr_auc,
                    image_recall=(
                        float(np.mean([r["image_score"] >= image_threshold for r in forged]))
                        if forged
                        else None
                    ),
                    image_fpr=(
                        float(np.mean([r["image_score"] >= image_threshold for r in controls]))
                        if controls
                        else None
                    ),
                )
                if bootstrap_iters > 0 and rng is not None:
                    row_out.update(
                        _clustered_bootstrap_ci(forged, localized, controls, image_threshold, bootstrap_iters, rng)
                    )
                output.append(row_out)
    return output


def _group_metrics(forged, localized, controls, image_threshold):
    out = {
        "pixel_f1": float(np.mean([r["pixel_f1"] for r in localized])) if localized else None,
        "image_recall": float(np.mean([r["image_score"] >= image_threshold for r in forged])) if forged else None,
        "image_fpr": float(np.mean([r["image_score"] >= image_threshold for r in controls])) if controls else None,
        "image_auc": None,
        "image_pr_auc": None,
    }
    if forged and controls:
        pool = forged + controls
        y_t = [r["label"] for r in pool]
        y_s = [r["image_score"] for r in pool]
        out["image_auc"] = float(_roc_auc_score(y_t, y_s))
        out["image_pr_auc"] = float(_average_precision_score(y_t, y_s))
    return out


def summarize_paired_diffs(
    rows,
    pairs: list[tuple[str, str]],
    image_threshold: float,
    allow_unbound_controls: bool = False,
    bootstrap_iters: int = 0,
    bootstrap_seed: int = 42,
):
    """Compute paired A - B differences and optional source_id-clustered 95% CIs."""
    rng = np.random.default_rng(bootstrap_seed) if bootstrap_iters > 0 else None
    allowed_groups = {"all", "subset", "dataset", "control_population", "size_bin", "pool"}
    models_present = {r["model"] for r in rows}
    output = []

    for model_a, model_b in pairs:
        if model_a not in models_present or model_b not in models_present:
            raise ValueError(f"--compare-pair model not found in predictions: {model_a}:{model_b}")
        conds = sorted({r["condition"] for r in rows if r["model"] in (model_a, model_b)})
        for condition in conds:
            batch_a = [r for r in rows if r["model"] == model_a and r["condition"] == condition]
            batch_b = [r for r in rows if r["model"] == model_b and r["condition"] == condition]
            pri_a, grp_a = _build_condition_groups(batch_a)
            pri_b, grp_b = _build_condition_groups(batch_b)
            map_b = {(g, v): sel for g, v, sel in grp_b}

            for group, value, sel_a in grp_a:
                if group not in allowed_groups or (group, value) not in map_b:
                    continue
                sel_b = map_b[(group, value)]
                fg_a = [r for r in sel_a if r["label"]]
                fg_b = [r for r in sel_b if r["label"]]
                loc_a = [r for r in fg_a if r["pixel_f1"] is not None]
                loc_b = [r for r in fg_b if r["pixel_f1"] is not None]
                ct_a = _deduplicate(_select_controls_for_group(group, value, sel_a, fg_a, pri_a, allow_unbound_controls))
                ct_b = _deduplicate(_select_controls_for_group(group, value, sel_b, fg_b, pri_b, allow_unbound_controls))

                m_a = _group_metrics(fg_a, loc_a, ct_a, image_threshold)
                m_b = _group_metrics(fg_b, loc_b, ct_b, image_threshold)

                row_out = {
                    "pair": f"{model_a}_minus_{model_b}",
                    "model_a": model_a,
                    "model_b": model_b,
                    "condition": condition,
                    "group": group,
                    "value": value,
                    "n_source_receipts": len({r["source_id"].casefold() for r in (fg_a + ct_a)}),
                }
                metrics = ("pixel_f1", "image_auc", "image_pr_auc", "image_recall", "image_fpr")
                for m in metrics:
                    row_out[f"delta_{m}"] = (
                        (m_a[m] - m_b[m]) if (m_a[m] is not None and m_b[m] is not None) else None
                    )

                if bootstrap_iters > 0 and rng is not None:
                    def _by_src(items):
                        d = defaultdict(list)
                        for x in items:
                            d[x["source_id"].casefold()].append(x)
                        return d

                    a_fg_s, a_lc_s, a_ct_s = _by_src(fg_a), _by_src(loc_a), _by_src(ct_a)
                    b_fg_s, b_lc_s, b_ct_s = _by_src(fg_b), _by_src(loc_b), _by_src(ct_b)
                    sources = sorted(set(a_fg_s) | set(a_ct_s) | set(b_fg_s) | set(b_ct_s))
                    n_src = len(sources)
                    deltas = {m: [] for m in metrics}
                    if n_src > 0:
                        for _ in range(bootstrap_iters):
                            picked = [sources[int(i)] for i in rng.integers(0, n_src, size=n_src)]
                            ba_fg, ba_lc, ba_ct = [], [], []
                            bb_fg, bb_lc, bb_ct = [], [], []
                            for s in picked:
                                ba_fg.extend(a_fg_s.get(s, ()))
                                ba_lc.extend(a_lc_s.get(s, ()))
                                ba_ct.extend(a_ct_s.get(s, ()))
                                bb_fg.extend(b_fg_s.get(s, ()))
                                bb_lc.extend(b_lc_s.get(s, ()))
                                bb_ct.extend(b_ct_s.get(s, ()))
                            ma_i = _group_metrics(ba_fg, ba_lc, ba_ct, image_threshold)
                            mb_i = _group_metrics(bb_fg, bb_lc, bb_ct, image_threshold)
                            for m in metrics:
                                if ma_i[m] is not None and mb_i[m] is not None:
                                    deltas[m].append(ma_i[m] - mb_i[m])
                    for m in metrics:
                        vals = deltas[m]
                        if len(vals) >= 2:
                            lo, hi = np.percentile(vals, [2.5, 97.5])
                            row_out[f"delta_{m}_ci_low"] = float(lo)
                            row_out[f"delta_{m}_ci_high"] = float(hi)
                        else:
                            row_out[f"delta_{m}_ci_low"] = None
                            row_out[f"delta_{m}_ci_high"] = None
                output.append(row_out)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pred", action="append", required=True, help="MODEL=DIRECTORY; repeat for each model")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--aggregation", choices=("max", "topk"), default="max")
    parser.add_argument("--top-percent", type=float, default=1.0)
    parser.add_argument("--pixel-threshold", type=float, default=0.5)
    parser.add_argument("--image-threshold", type=float, default=0.5)
    parser.add_argument(
        "--allow-unbound-controls",
        action="store_true",
        help="Allow sharing unbound paired_crop controls when control_for is absent",
    )
    parser.add_argument(
        "--bootstrap-ci",
        type=int,
        default=0,
        help="Clustered bootstrap replicates by source_id for 95%% CIs (0 disables)",
    )
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument(
        "--compare-pair",
        action="append",
        default=[],
        help="MODEL_A:MODEL_B paired difference (A - B); repeat for multiple pairs",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output directory must be new")
    if args.bootstrap_ci < 0:
        parser.error("--bootstrap-ci must be >= 0")
    if not 0 < args.top_percent <= 100 or not all(
        0 <= x <= 1 for x in (args.pixel_threshold, args.image_threshold)
    ):
        parser.error("Thresholds must be in [0,1] and top percent in (0,100]")

    try:
        records = [r for r in read_records(args.manifest) if r["split"] == args.split]
        if not records:
            raise ValueError(f"No records for split {args.split}")
        predictions, rows = {}, []
        for spec in args.pred:
            if "=" not in spec:
                raise ValueError("--pred must use MODEL=DIRECTORY")
            name, directory = spec.split("=", 1)
            if not name or name in predictions or not directory:
                raise ValueError("--pred values must be unique MODEL=DIRECTORY")
            predictions[name] = str(Path(directory).resolve())
            rows.extend(
                score_records(
                    records, directory, name, args.pixel_threshold, args.aggregation, args.top_percent
                )
            )
        summaries = summarize(
            rows,
            args.image_threshold,
            allow_unbound_controls=args.allow_unbound_controls,
            bootstrap_iters=args.bootstrap_ci,
            bootstrap_seed=args.bootstrap_seed,
        )
        pairs = []
        for pspec in args.compare_pair:
            if ":" not in pspec:
                raise ValueError("--compare-pair must use MODEL_A:MODEL_B")
            ma, mb = pspec.split(":", 1)
            if not ma or not mb or ma == mb:
                raise ValueError(f"Invalid --compare-pair: {pspec}")
            pairs.append((ma, mb))
        paired_diffs = (
            summarize_paired_diffs(
                rows,
                pairs,
                args.image_threshold,
                allow_unbound_controls=args.allow_unbound_controls,
                bootstrap_iters=args.bootstrap_ci,
                bootstrap_seed=args.bootstrap_seed,
            )
            if pairs
            else []
        )
    except (OSError, ValueError, KeyError, csv.Error) as error:
        parser.error(str(error))

    args.out.mkdir(parents=True)
    outputs = [("per_image.csv", rows), ("summary.csv", summaries)]
    if paired_diffs:
        outputs.append(("paired_diffs.csv", paired_diffs))
    for name, data in outputs:
        with (args.out / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    run = dict(
        protocol_version=PROTOCOL_VERSION,
        manifest=str(args.manifest.resolve()),
        manifest_sha256=sha256_file(args.manifest),
        evaluator_sha256=sha256_file(Path(__file__)),
        split=args.split,
        predictions=predictions,
        aggregation=args.aggregation,
        top_percent=args.top_percent,
        pixel_threshold=args.pixel_threshold,
        image_threshold=args.image_threshold,
        allow_unbound_controls=bool(args.allow_unbound_controls),
        bootstrap_ci=int(args.bootstrap_ci),
        bootstrap_seed=int(args.bootstrap_seed),
        compare_pairs=[f"{a}:{b}" for a, b in pairs],
        threshold_selection="explicit; select on validation, not test",
        clean_control_identity="source_id + control_id within condition",
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        sklearn_version=sklearn_version,
    )
    (args.out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
