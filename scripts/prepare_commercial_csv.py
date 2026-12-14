#!/usr/bin/env python3
"""Convert Mỹ's commercial-test-v2 JSONL bundle into a validated benchmark CSV.

The output CSV works identically in two workflows:
  1. Standalone Test Set 4 inference & scoring via `run_benchmark_infer.py` + `eval_metrics.py`.
  2. Combined multi-test-set manifest generation via `build_benchmark_manifest.py --commercial-csv`.

Carefully separates:
  - 15 local edited 512x512 crops (`localization=1`, with 15 paired `paired_crop` pristine controls)
  - 15 full-page edited receipts (`localization=0`, with 15 paired `control_population=unspecified`
    pristine full-receipt controls so they never pollute the 183-receipt `FPR-183` pool)
  - Optional 3 full-page AI pass-through controls (`operation=none`, `label=0`, `op=fullpage_passthrough`)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_metrics import read_records  # noqa: E402

FIELDNAMES = [
    "id",
    "source_id",
    "image",
    "mask",
    "label",
    "dataset",
    "subset",
    "split",
    "condition",
    "localization",
    "op",
    "pair_id",
    "control_for",
    "control_id",
    "control_population",
    "ocr",
    "qa_flag",
]


def _resolve_data_synth(commercial_root: Path) -> Path:
    root = commercial_root.resolve()
    if (root / "manifest_commercial.jsonl").is_file():
        return root
    if (root / "data_synth" / "manifest_commercial.jsonl").is_file():
        return root / "data_synth"
    raise FileNotFoundError(
        f"manifest_commercial.jsonl not found under {root} or {root / 'data_synth'}"
    )


def _load_qa_flags(data_synth: Path) -> dict[str, str]:
    qa_csv = data_synth / "commercial" / "qa" / "commercial_import_report.csv"
    if not qa_csv.is_file():
        return {}
    flags: dict[str, str] = {}
    with qa_csv.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            cid = (row.get("case_id") or "").strip()
            flg = (row.get("flags") or "").strip()
            if cid and flg:
                flags[cid] = flg
    return flags


def _resolve_ocr(ocr_root: Path | None, stem: str, subdir: str = "images") -> Path | None:
    if ocr_root is None:
        return None
    ocr_root = ocr_root.resolve()
    if subdir == "pristine":
        cands = (
            ocr_root / "commercial" / "pristine" / f"{stem}.png",
            ocr_root / "commercial" / "test" / "pristine" / f"{stem}.png",
            ocr_root / "commercial" / f"ctrl_{stem}.png",
            ocr_root / "commercial" / "test" / f"ctrl_{stem}.png",
        )
    else:
        cands = (
            ocr_root / "commercial" / "images" / f"{stem}.png",
            ocr_root / "commercial" / "test" / "images" / f"{stem}.png",
            ocr_root / "commercial" / f"{stem}.png",
            ocr_root / "commercial" / "test" / f"{stem}.png",
            ocr_root / f"{stem}.png",
        )
    for cand in cands:
        if cand.is_file():
            return cand
    return None


def _relpath(target: Path | None, base_dir: Path) -> str:
    if target is None:
        return ""
    return Path(os.path.relpath(target.resolve(), base_dir.resolve())).as_posix()


def build_commercial_csv(
    *,
    commercial_root: Path,
    out_csv: Path,
    ocr_root: Path | None = None,
    include_passthrough: bool = True,
) -> tuple[list[dict[str, str]], dict]:
    data_synth = _resolve_data_synth(commercial_root)
    qa_flags = _load_qa_flags(data_synth)
    manifest_jsonl = data_synth / "manifest_commercial.jsonl"

    out_csv = out_csv.resolve()
    out_dir = out_csv.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_rows = [
        json.loads(line)
        for line in manifest_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not jsonl_rows:
        raise RuntimeError(f"Empty manifest: {manifest_jsonl}")

    rows: list[dict[str, str]] = []
    for item in jsonl_rows:
        cid = str(item["case_id"]).strip()
        rid = str(item["receipt_id"]).strip()
        scen = str(item["scenario"]).strip()
        tool = str(item["tool"]).strip()
        lbl = int(item["label"])
        operation = str(item.get("operation") or "").strip()

        case_dir = data_synth / "commercial" / scen / tool / "test"
        img_p = case_dir / "images" / f"{cid}.png"
        pri_p = case_dir / "pristine" / f"{cid}.png"
        msk_p = (case_dir / "masks" / f"{cid}.png") if scen == "local" else None

        if not img_p.is_file():
            raise FileNotFoundError(f"Missing commercial image: {img_p}")
        if not pri_p.is_file():
            raise FileNotFoundError(f"Missing commercial pristine control: {pri_p}")
        if msk_p is not None and not msk_p.is_file():
            raise FileNotFoundError(f"Missing commercial local mask: {msk_p}")

        if scen == "fullpage" and lbl == 0:
            if not include_passthrough:
                continue
            rows.append(
                {
                    "id": cid,
                    "source_id": rid,
                    "image": _relpath(img_p, out_dir),
                    "mask": "",
                    "label": "0",
                    "dataset": "commercial",
                    "subset": "pristine",
                    "split": "test",
                    "condition": "original",
                    "localization": "0",
                    "op": "fullpage_passthrough",
                    "pair_id": cid,
                    "control_for": "",
                    "control_id": f"original:comm_passthrough:{cid}",
                    "control_population": "unspecified",
                    "ocr": _relpath(_resolve_ocr(ocr_root, cid, subdir="pristine"), out_dir),
                    "qa_flag": "ai_passthrough_control",
                }
            )
            continue

        if lbl != 1 or scen not in ("local", "fullpage"):
            raise ValueError(f"Unexpected commercial case in {cid}: scenario={scen}, label={lbl}, op={operation}")

        op = f"{scen}_{tool}"
        loc = 1 if scen == "local" else 0
        ctrl_pop = "paired_crop" if scen == "local" else "unspecified"
        ctrl_id_prefix = "comm_local" if scen == "local" else "comm_fullpage"

        rows.append(
            {
                "id": cid,
                "source_id": rid,
                "image": _relpath(img_p, out_dir),
                "mask": _relpath(msk_p, out_dir),
                "label": "1",
                "dataset": "commercial",
                "subset": "commercial",
                "split": "test",
                "condition": "original",
                "localization": str(loc),
                "op": op,
                "pair_id": cid,
                "control_for": "",
                "control_id": "",
                "control_population": "unspecified",
                "ocr": _relpath(_resolve_ocr(ocr_root, cid), out_dir),
                "qa_flag": qa_flags.get(cid, ""),
            }
        )
        rows.append(
            {
                "id": f"ctrl_{cid}",
                "source_id": rid,
                "image": _relpath(pri_p, out_dir),
                "mask": "",
                "label": "0",
                "dataset": "commercial",
                "subset": "pristine",
                "split": "test",
                "condition": "original",
                "localization": "0",
                "op": op,
                "pair_id": cid,
                "control_for": cid,
                "control_id": f"original:{ctrl_id_prefix}:{cid}",
                "control_population": ctrl_pop,
                "ocr": _relpath(_resolve_ocr(ocr_root, cid, subdir="pristine"), out_dir),
                "qa_flag": "",
            }
        )

    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    validated = read_records(out_csv)
    stats = {
        "total_rows": len(validated),
        "unique_source_ids": len({r["source_id"].casefold() for r in validated}),
        "by_op_label": dict(Counter((r["op"], r["label"], r["localization"]) for r in validated)),
        "by_control_population": dict(
            Counter(r["control_population"] for r in validated if r["label"] == 0)
        ),
    }
    return rows, stats


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--commercial-root",
        type=Path,
        required=True,
        help="Path to commercial-test-v2/ or commercial-test-v2/data_synth/",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output CSV path")
    ap.add_argument("--ocr-root", type=Path, default=None, help="Optional ocr_mask/ directory")
    ap.add_argument(
        "--include-passthrough",
        dest="include_passthrough",
        action="store_true",
        default=True,
        help="Include label=0 fullpage AI pass-through controls (default: True)",
    )
    ap.add_argument(
        "--no-passthrough",
        dest="include_passthrough",
        action="store_false",
        help="Exclude label=0 fullpage AI pass-through controls",
    )
    return ap.parse_args()


def main():
    args = parse_args()
    _, stats = build_commercial_csv(
        commercial_root=args.commercial_root,
        out_csv=args.out,
        ocr_root=args.ocr_root,
        include_passthrough=args.include_passthrough,
    )
    print(
        f"[OK] Wrote {stats['total_rows']} rows ({stats['unique_source_ids']} source receipts) -> {args.out}"
    )
    print(f"  by (op, label, loc): {stats['by_op_label']}")
    print(f"  pristine control_population: {stats['by_control_population']}")


if __name__ == "__main__":
    main()
