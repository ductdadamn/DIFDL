"""Score saved probability maps using one declared manifest and metric protocol."""

from __future__ import annotations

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
    from sklearn.metrics import roc_auc_score as _sklearn_roc_auc_score
except ImportError:  # Allow inference/manifest scripts & minimal venvs without scikit-learn
    sklearn_version = "numpy-fallback"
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

        f1 = iou = None
        if record["localization"]:
            gt = load_binary_mask(record["mask"])
            if gt.shape != prob.shape or not gt.any():
                raise ValueError(f"Invalid forged GT mask: {record['id']}")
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


def load_model_thresholds(path: Path, criterion: str = "youden_j") -> dict[str, float]:
    """Load per-model image thresholds from flat {model: thr} or calibrate_val_thresholds JSON."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected JSON object in {path}")
    raw_models = payload.get("models", payload)
    if not isinstance(raw_models, dict):
        raise ValueError(f"Invalid thresholds payload in {path}")

    out: dict[str, float] = {}
    for model, val in raw_models.items():
        if isinstance(val, (int, float)):
            thr = float(val)
        elif isinstance(val, dict):
            if "threshold" in val and isinstance(val["threshold"], (int, float)):
                thr = float(val["threshold"])
            elif criterion in val:
                entry = val[criterion]
                thr = float(entry["threshold"] if isinstance(entry, dict) else entry)
            else:
                raise ValueError(f"Criterion '{criterion}' missing for model '{model}' in {path}")
        else:
            raise ValueError(f"Invalid threshold entry for model '{model}' in {path}")
        if not 0.0 <= thr <= 1.0:
            raise ValueError(f"Threshold for '{model}' out of [0,1]: {thr}")
        out[str(model)] = thr
    return out


def summarize(rows, image_threshold, allow_unbound_controls=False, model_thresholds=None):
    output = []
    for model in sorted({r["model"] for r in rows}):
        thr = (
            float(model_thresholds[model])
            if model_thresholds and model in model_thresholds
            else float(image_threshold)
        )
        for condition in sorted({r["condition"] for r in rows if r["model"] == model}):
            batch = [r for r in rows if r["model"] == model and r["condition"] == condition]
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

            # Dataset x Operation breakdown (e.g. anytext:replacement, anytext:insertion, textdiffuser:replacement)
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

            # Pooled paired LaMa + SD-1.5 group (required by MASTER_PLAN Table V.2 & ZAM_BENCHMARK_NOTES)
            lama_sd = [r for r in batch if r["dataset"] in ("lama", "sd15")]
            if any(r["dataset"] == "lama" for r in lama_sd) and any(r["dataset"] == "sd15" for r in lama_sd):
                groups.append(("pool", "lama+sd15", lama_sd))

            # Separate single-pass seen stress from T-SROIE 2nd-pass compression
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

            # SD-1.5 ink-QA sensitivity row when flagged samples exist
            sd15_flagged = [r for r in forged_all if r["dataset"] == "sd15" and r["qa_flag"]]
            if sd15_flagged:
                groups.append(
                    (
                        "pool",
                        "sd15_clean_qa",
                        [r for r in batch if r["dataset"] == "sd15" and not r["qa_flag"]],
                    )
                )

            # Commercial vs 183 full clean receipts (when both exist in same condition)
            comm_forged = [r for r in forged_all if r["subset"] == "commercial"]
            full_clean = [r for r in pristine if r["control_population"] == "full_receipt"]
            if comm_forged and full_clean:
                groups.append(("pool", "commercial_vs_full_receipt", comm_forged + full_clean))

            # Separate Test Set 4 local vs fullpage vs passthrough (never mixed into FPR-183)
            if comm_forged:
                comm_local = [r for r in comm_forged if r["localization"] == 1]
                if comm_local:
                    groups.append(("pool", "commercial_local", comm_local))
                comm_full = [r for r in comm_forged if r["localization"] == 0]
                if comm_full:
                    groups.append(("pool", "commercial_fullpage", comm_full))
            comm_pass = [
                r for r in pristine if r["dataset"] == "commercial" and r["op"] == "fullpage_passthrough"
            ]
            if comm_pass:
                groups.append(("pool", "commercial_passthrough", comm_pass))

            for group, value, selected in groups:
                forged = [r for r in selected if r["label"]]
                localized = [r for r in forged if r["pixel_f1"] is not None]
                controls = _select_controls_for_group(
                    group, value, selected, forged, pristine, allow_unbound_controls
                )
                n_rows = len(controls)
                controls = _deduplicate(controls)
                pool = forged + controls
                auc = (
                    float(_roc_auc_score([r["label"] for r in pool], [r["image_score"] for r in pool]))
                    if forged and controls
                    else None
                )
                output.append(
                    dict(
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
                        image_tpr=(
                            float(np.mean([r["image_score"] >= thr for r in forged]))
                            if forged
                            else None
                        ),
                        image_fpr=(
                            float(np.mean([r["image_score"] >= thr for r in controls]))
                            if controls
                            else None
                        ),
                    )
                )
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
        "--image-thresholds-json",
        type=Path,
        default=None,
        help="Optional per-model JSON thresholds (flat dict or calibrate_val_thresholds.py output)",
    )
    parser.add_argument(
        "--threshold-criterion",
        type=str,
        default="youden_j",
        help="Criterion key when --image-thresholds-json is structured calibration output",
    )
    parser.add_argument(
        "--allow-unbound-controls",
        action="store_true",
        help="Allow sharing unbound paired_crop controls when control_for is absent",
    )
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output directory must be new")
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
        model_thresholds = (
            load_model_thresholds(args.image_thresholds_json, args.threshold_criterion)
            if args.image_thresholds_json is not None
            else None
        )
        summaries = summarize(
            rows,
            args.image_threshold,
            allow_unbound_controls=args.allow_unbound_controls,
            model_thresholds=model_thresholds,
        )
    except (OSError, ValueError, KeyError, csv.Error, json.JSONDecodeError) as error:
        parser.error(str(error))

    args.out.mkdir(parents=True)
    for name, data in (("per_image.csv", rows), ("summary.csv", summaries)):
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
        model_image_thresholds=model_thresholds,
        threshold_criterion=args.threshold_criterion if args.image_thresholds_json is not None else None,
        allow_unbound_controls=bool(args.allow_unbound_controls),
        threshold_selection="explicit; select on validation, not test",
        clean_control_identity="source_id + control_id within condition",
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        sklearn_version=sklearn_version,
    )
    (args.out / "run.json").write_text(json.dumps(run, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
