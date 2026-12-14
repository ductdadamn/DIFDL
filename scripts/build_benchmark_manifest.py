#!/usr/bin/env python3
"""Build a verified benchmark CSV manifest from difdl-synth-v2, findit2, OCR masks, and commercial edits.

Produces a manifest compatible with `scripts/eval_metrics.py` covering:
  - Seen AI       : T-SROIE (326 test), LaMa (200 test), SD-1.5 Removal (200 test, paired with LaMa)
  - Unseen AI     : AnyText (250 test), TextDiffuser-2 (249 test, paired with AnyText)
  - Clean control : 183 full clean findit2/test receipts (dedicated FPR-183 population)
                    + paired 512x512 pristine crops for LaMa/SD-1.5/AnyText/TextDiffuser
  - Stress test   : data_synth_stress/<gen>/test_qf{70,50} (.jpg images + .jpg pristine + .png masks)
  - Commercial AI : optional Test Set 4 inventory (local masks + whole-page localization=0 cases)

Also validates RELEASE.json / SHA256SUMS (optional), zero receipt-ID leakage across train/val/test,
and writes `<out>.meta.json` with exact sample counts, unique source_id counts, and provenance hashes.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

from data_checksums import verify as verify_checksums
from eval_metrics import read_records, sha256_file
from synth_common import BAD_ROWS, read_findit2_clean, read_jsonl, receipt_id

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

GEN_SUBSET = {
    "tsroie": "seen",
    "lama": "seen",
    "sd15": "seen",
    "anytext": "unseen",
    "textdiffuser": "unseen",
}


def _relpath(target: Path | None, base_dir: Path) -> str:
    if target is None:
        return ""
    return Path(os.path.relpath(target.resolve(), base_dir.resolve())).as_posix()


def _infer_op(stem: str, default: str = "unspecified") -> str:
    if "_rem_" in stem:
        return "removal"
    if "_rep_" in stem:
        return "replacement"
    if "_ins_" in stem:
        return "insertion"
    return default


def _extract_receipt_id(name: str) -> str:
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
    return receipt_id(stem)


def _resolve_roots(release_root: Path, data_synth_arg: Path | None, stress_arg: Path | None):
    release_root = release_root.resolve()
    if data_synth_arg is not None:
        data_synth = data_synth_arg.resolve()
    elif (release_root / "data_synth").is_dir():
        data_synth = release_root / "data_synth"
    else:
        data_synth = release_root

    if stress_arg is not None:
        stress_root = stress_arg.resolve()
    elif (release_root / "data_synth_stress").is_dir():
        stress_root = release_root / "data_synth_stress"
    elif (data_synth.parent / "data_synth_stress").is_dir():
        stress_root = data_synth.parent / "data_synth_stress"
    else:
        stress_root = None

    return release_root, data_synth, stress_root


def _resolve_ocr(
    ocr_root: Path | None,
    dataset: str,
    split: str,
    condition: str,
    stem: str,
    require_ocr: bool,
    subdir: str = "images",
) -> Path | None:
    if ocr_root is None:
        return None
    ocr_root = ocr_root.resolve()
    candidates = []
    if condition != "original":
        candidates.extend(
            [
                ocr_root / "stress" / dataset / f"{split}_{condition}" / subdir / f"{stem}.png",
                ocr_root / "data_synth_stress" / dataset / f"{split}_{condition}" / subdir / f"{stem}.png",
            ]
        )
        if subdir == "images":
            candidates.append(ocr_root / "stress" / dataset / f"{split}_{condition}" / f"{stem}.png")
    elif dataset == "tsroie":
        candidates.extend(
            [
                ocr_root / "tsroie" / split / subdir / f"{stem}.png",
                ocr_root / "tsroie" / split / f"{stem}.png",
                ocr_root / "T-SROIE_test" / f"{stem}.png",
            ]
        )
    elif dataset == "findit2_clean":
        candidates.extend(
            [
                ocr_root / "findit2" / split / f"{stem}.png",
                ocr_root / "findit2_clean" / split / f"{stem}.png",
                ocr_root / "pristine" / split / f"{stem}.png",
            ]
        )
        if split == "test":
            candidates.insert(0, ocr_root / "findit2_clean_test" / f"{stem}.png")
    elif dataset == "commercial":
        candidates.extend(
            [
                ocr_root / "commercial" / f"{stem}.png",
                ocr_root / "commercial" / split / f"{stem}.png",
            ]
        )
    else:
        candidates.append(ocr_root / dataset / split / subdir / f"{stem}.png")
        if subdir == "images":
            candidates.extend(
                [
                    ocr_root / dataset / split / f"{stem}.png",
                    ocr_root / dataset / f"{stem}.png",
                ]
            )

    for cand in candidates:
        if cand.is_file():
            return cand
    if require_ocr:
        checked = ", ".join(str(c) for c in candidates[:3])
        raise FileNotFoundError(
            f"Missing OCR mask for {dataset}/{split}/{condition}/{subdir}/{stem} (checked {checked})"
        )
    return None


def _load_gen_meta(data_synth: Path, gen: str) -> dict[str, dict]:
    manifest = data_synth / f"manifest_{gen}.jsonl"
    if not manifest.is_file():
        return {}
    return {row["id"]: row for row in read_jsonl(manifest)}


def _load_sd15_ink_flags(data_synth: Path) -> set[str]:
    qa_path = data_synth / "qa" / "sd15_ink.jsonl"
    if not qa_path.is_file():
        return set()
    return {row["id"] for row in read_jsonl(qa_path) if row.get("flag")}


def _load_train_ids(data_synth: Path, findit2_root: Path | None) -> set[str]:
    train_ids: set[str] = set()
    splits_dir = data_synth / "splits"
    for fn in ("findit2_clean_train.txt", "tsroie_train.txt"):
        p = splits_dir / fn
        if p.is_file():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    train_ids.add(receipt_id(ln.strip()))
    if not train_ids and findit2_root is not None and (findit2_root / "train.txt").is_file():
        names, _ = read_findit2_clean(findit2_root, "train")
        train_ids.update(receipt_id(n) for n in names)
    return {x.casefold() for x in train_ids}


def _findit2_clean_names(data_synth: Path, findit2_root: Path, splits: list[str]) -> dict[str, list[str]]:
    splits_dir = data_synth / "splits"
    out: dict[str, list[str]] = {}
    if all((splits_dir / f"findit2_clean_{s}.txt").is_file() for s in splits):
        for s in splits:
            p = splits_dir / f"findit2_clean_{s}.txt"
            out[s] = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return out

    # Fallback: resolve earliest-split duplicates just like split_findit2_ids.py
    seen_ids: set[str] = set()
    for s in ("train", "val", "test"):
        txt = findit2_root / f"{s}.txt"
        if not txt.is_file():
            continue
        names, _ = read_findit2_clean(findit2_root, s)
        kept = []
        for n in names:
            rid = receipt_id(n).casefold()
            if n in BAD_ROWS or rid in seen_ids:
                continue
            seen_ids.add(rid)
            kept.append(n)
        if s in splits:
            out[s] = kept
    return out


def _assert_same_bytes(path_a: Path, path_b: Path, label: str):
    if path_a.read_bytes() != path_b.read_bytes():
        raise ValueError(f"Paired pristine byte mismatch ({label}): {path_a} != {path_b}")


def _make_row(
    *,
    sid: str,
    source_id: str,
    image: Path,
    mask: Path | None,
    label: int,
    dataset: str,
    subset: str,
    split: str,
    condition: str,
    localization: int,
    op: str,
    pair_id: str,
    control_for: str,
    control_id: str,
    control_population: str,
    ocr: Path | None,
    qa_flag: str,
    manifest_dir: Path,
) -> dict[str, str]:
    return {
        "id": sid,
        "source_id": source_id,
        "image": _relpath(image, manifest_dir),
        "mask": _relpath(mask, manifest_dir),
        "label": str(label),
        "dataset": dataset,
        "subset": subset,
        "split": split,
        "condition": condition,
        "localization": str(localization),
        "op": op,
        "pair_id": pair_id,
        "control_for": control_for,
        "control_id": control_id,
        "control_population": control_population,
        "ocr": _relpath(ocr, manifest_dir),
        "qa_flag": qa_flag,
    }


def _canonicalize_paired_control_ocr(rows: list[dict[str, str]], manifest_dir: Path) -> dict[str, int]:
    """Give aliases of one pristine crop the same OCR side input for fair paired scoring."""
    controls: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["label"] != "0" or row["control_population"] != "paired_crop" or not row["control_id"]:
            continue
        key = (row["source_id"].casefold(), row["condition"].casefold(), row["control_id"].casefold())
        controls[key].append(row)

    canonicalized = changed_aliases = 0
    for key, aliases in controls.items():
        if len(aliases) < 2:
            continue
        image_hashes = {
            sha256_file((manifest_dir / row["image"]).resolve())
            for row in aliases
        }
        if len(image_hashes) != 1:
            raise ValueError(f"Shared pristine control has different image bytes: {key}")

        # Prefer the primary member of each published pair when present.
        preferred = "lama" if any(r["dataset"] == "lama" for r in aliases) else (
            "anytext" if any(r["dataset"] == "anytext" for r in aliases) else None
        )
        canonical = next((r for r in aliases if r["dataset"] == preferred), aliases[0])
        canonical_ocr = canonical["ocr"]
        canonicalized += 1
        for row in aliases:
            if row["ocr"] != canonical_ocr:
                row["ocr"] = canonical_ocr
                changed_aliases += 1

    return {"groups": canonicalized, "aliases_rewritten": changed_aliases}


def build_manifest(
    *,
    release_root: Path,
    out_csv: Path,
    data_synth_root: Path | None = None,
    stress_root: Path | None = None,
    findit2_root: Path | None = None,
    tsroie_root: Path | None = None,
    ocr_root: Path | None = None,
    commercial_csv: Path | None = None,
    splits: list[str] | None = None,
    include_stress: bool = True,
    verify_release_sums: bool = False,
    verify_pair_bytes: bool = False,
    require_ocr: bool = False,
) -> dict:
    splits = splits or ["test"]
    release_root, data_synth, stress_dir = _resolve_roots(release_root, data_synth_root, stress_root)
    if not data_synth.is_dir():
        raise FileNotFoundError(f"data_synth directory not found: {data_synth}")

    if verify_release_sums:
        if verify_checksums(release_root, workers=8) != 0:
            raise RuntimeError(f"SHA256SUMS verification failed under {release_root}")

    out_csv = out_csv.resolve()
    manifest_dir = out_csv.parent
    manifest_dir.mkdir(parents=True, exist_ok=True)

    train_ids = _load_train_ids(data_synth, findit2_root)
    sd15_ink_flags = _load_sd15_ink_flags(data_synth)
    gen_meta = {
        g: _load_gen_meta(data_synth, g) for g in ("lama", "sd15", "anytext", "textdiffuser")
    }

    rows: list[dict[str, str]] = []
    skipped_missing = defaultdict(list)
    pair_pristine_map: dict[tuple[str, str], Path] = {}

    # 1. Original synthesis & T-SROIE populations
    for split in splits:
        # 1a. T-SROIE (no pristine controls)
        ts_dir = data_synth / "tsroie" / split
        ts_pairs: list[tuple[str, Path, Path]] = []
        if (ts_dir / "images").is_dir():
            for img_p in sorted((ts_dir / "images").glob("*")):
                if img_p.suffix.lower() not in (".jpg", ".jpeg", ".png"):
                    continue
                msk_p = ts_dir / "masks" / f"{img_p.stem}.png"
                if not msk_p.is_file():
                    raise FileNotFoundError(f"Missing T-SROIE mask: {msk_p}")
                ts_pairs.append((img_p.stem, img_p, msk_p))
        elif tsroie_root is not None and (data_synth / "splits" / f"tsroie_{split}.txt").is_file():
            split_txt = data_synth / "splits" / f"tsroie_{split}.txt"
            for fname in split_txt.read_text(encoding="utf-8").splitlines():
                fname = fname.strip()
                if not fname:
                    continue
                stem = Path(fname).stem
                img_p = tsroie_root / "images" / fname
                msk_p = tsroie_root / "masks" / f"{stem}.png"
                if not img_p.is_file() or not msk_p.is_file():
                    raise FileNotFoundError(f"Missing T-SROIE pair: {img_p} / {msk_p}")
                ts_pairs.append((stem, img_p, msk_p))

        for stem, img_p, msk_p in ts_pairs:
            src_id = receipt_id(stem)
            if src_id.casefold() in train_ids:
                raise ValueError(f"Leakage: T-SROIE {split} receipt {src_id} is in train_ids")
            ocr_p = _resolve_ocr(ocr_root, "tsroie", split, "original", stem, require_ocr)
            rows.append(
                _make_row(
                    sid=f"tsroie_{split}_{stem}",
                    source_id=src_id,
                    image=img_p,
                    mask=msk_p,
                    label=1,
                    dataset="tsroie",
                    subset="seen",
                    split=split,
                    condition="original",
                    localization=1,
                    op="replacement",
                    pair_id="",
                    control_for="",
                    control_id="",
                    control_population="unspecified",
                    ocr=ocr_p,
                    qa_flag="",
                    manifest_dir=manifest_dir,
                )
            )

        # 1b. LaMa, SD-1.5, AnyText, TextDiffuser
        gens_for_split = ("lama", "sd15") if split == "val" else ("lama", "sd15", "anytext", "textdiffuser")
        for gen in gens_for_split:
            gdir = data_synth / gen / split
            if not (gdir / "images").is_dir():
                continue
            meta_map = gen_meta[gen]
            if meta_map:
                items = [
                    (eid, info)
                    for eid, info in sorted(meta_map.items())
                    if info.get("split") == split
                ]
            else:
                items = [
                    (p.stem, {"id": p.stem, "split": split, "op": _infer_op(p.stem)})
                    for p in sorted((gdir / "images").glob("*.png"))
                ]

            for eid, info in items:
                img_p = gdir / "images" / f"{eid}.png"
                msk_p = gdir / "masks" / f"{eid}.png"
                pri_p = gdir / "pristine" / f"{eid}.png"
                if not img_p.is_file() or not msk_p.is_file():
                    skipped_missing[f"{gen}/{split}"].append(eid)
                    continue

                src_name = Path(info["src"]).name if info.get("src") else eid
                src_id = _extract_receipt_id(src_name)
                if src_id.casefold() in train_ids:
                    raise ValueError(f"Leakage: {gen} {split} receipt {src_id} ({eid}) is in train_ids")

                op = info.get("op") or _infer_op(eid)
                pair_id = info.get("pair_id", "")
                qa_flag = "sd15_ink" if (gen == "sd15" and eid in sd15_ink_flags) else ""
                ocr_p = _resolve_ocr(ocr_root, gen, split, "original", eid, require_ocr)

                rows.append(
                    _make_row(
                        sid=eid,
                        source_id=src_id,
                        image=img_p,
                        mask=msk_p,
                        label=1,
                        dataset=gen,
                        subset=GEN_SUBSET[gen],
                        split=split,
                        condition="original",
                        localization=1,
                        op=op,
                        pair_id=pair_id,
                        control_for="",
                        control_id="",
                        control_population="unspecified",
                        ocr=ocr_p,
                        qa_flag=qa_flag,
                        manifest_dir=manifest_dir,
                    )
                )

                if pri_p.is_file():
                    shared_base = pair_id or eid
                    if verify_pair_bytes:
                        key = ("original", shared_base)
                        if key in pair_pristine_map:
                            _assert_same_bytes(pair_pristine_map[key], pri_p, f"original:{eid}<->{shared_base}")
                        else:
                            pair_pristine_map[key] = pri_p
                    pri_ocr = _resolve_ocr(ocr_root, gen, split, "original", eid, require_ocr, subdir="pristine")
                    rows.append(
                        _make_row(
                            sid=f"ctrl_{eid}",
                            source_id=src_id,
                            image=pri_p,
                            mask=None,
                            label=0,
                            dataset=gen,
                            subset="pristine",
                            split=split,
                            condition="original",
                            localization=0,
                            op=op,
                            pair_id=pair_id,
                            control_for=eid,
                            control_id=f"original:crop:{shared_base}",
                            control_population="paired_crop",
                            ocr=pri_ocr,
                            qa_flag="",
                            manifest_dir=manifest_dir,
                        )
                    )

    # 2. Full clean findit2 receipts (dedicated FPR-183 population)
    if findit2_root is not None:
        findit2_root = findit2_root.resolve()
        clean_lists = _findit2_clean_names(data_synth, findit2_root, splits)
        for split, names in clean_lists.items():
            for name in names:
                img_p = findit2_root / split / name
                if not img_p.is_file():
                    raise FileNotFoundError(f"Missing findit2 clean image: {img_p}")
                src_id = receipt_id(name)
                if src_id.casefold() in train_ids:
                    raise ValueError(f"Leakage: findit2 clean {split} receipt {src_id} is in train_ids")
                stem = Path(name).stem
                ocr_p = _resolve_ocr(ocr_root, "findit2_clean", split, "original", stem, require_ocr)
                rows.append(
                    _make_row(
                        sid=f"clean_full_{split}_{stem}",
                        source_id=src_id,
                        image=img_p,
                        mask=None,
                        label=0,
                        dataset="findit2_clean",
                        subset="pristine",
                        split=split,
                        condition="original",
                        localization=0,
                        op="unspecified",
                        pair_id="",
                        control_for="",
                        control_id=f"original:full:{src_id}",
                        control_population="full_receipt",
                        ocr=ocr_p,
                        qa_flag="",
                        manifest_dir=manifest_dir,
                    )
                )

    # 3. JPEG stress sets (QF70 / QF50 on test split)
    if include_stress and stress_dir is not None and stress_dir.is_dir() and "test" in splits:
        for gen in ("tsroie", "lama", "sd15", "anytext", "textdiffuser"):
            for qf_dir in sorted((stress_dir / gen).glob("test_qf*")) if (stress_dir / gen).is_dir() else []:
                cond = qf_dir.name.removeprefix("test_")
                img_dir = qf_dir / "images"
                msk_dir = qf_dir / "masks"
                pri_dir = qf_dir / "pristine"
                if not img_dir.is_dir() or not msk_dir.is_dir():
                    continue
                meta_map = gen_meta.get(gen, {})
                for img_p in sorted(img_dir.glob("*.jpg")):
                    stem = img_p.stem
                    msk_p = msk_dir / f"{stem}.png"
                    if not msk_p.is_file():
                        raise FileNotFoundError(f"Missing stress mask: {msk_p}")
                    info = meta_map.get(stem, {})
                    src_name = Path(info["src"]).name if info.get("src") else stem
                    src_id = _extract_receipt_id(src_name)
                    if src_id.casefold() in train_ids:
                        raise ValueError(f"Leakage: stress {gen} {cond} receipt {src_id} is in train_ids")

                    op = "replacement" if gen == "tsroie" else (info.get("op") or _infer_op(stem))
                    pair_id = info.get("pair_id", "")
                    qa_flag = "sd15_ink" if (gen == "sd15" and stem in sd15_ink_flags) else ""
                    forged_id = f"{cond}_{stem}"
                    ocr_p = _resolve_ocr(ocr_root, gen, "test", cond, stem, False)
                    if ocr_p is None and require_ocr:
                        ocr_p = _resolve_ocr(ocr_root, gen, "test", "original", stem, True)

                    rows.append(
                        _make_row(
                            sid=forged_id,
                            source_id=src_id,
                            image=img_p,
                            mask=msk_p,
                            label=1,
                            dataset=gen,
                            subset=GEN_SUBSET[gen],
                            split="test",
                            condition=cond,
                            localization=1,
                            op=op,
                            pair_id=f"{cond}_{pair_id}" if pair_id else "",
                            control_for="",
                            control_id="",
                            control_population="unspecified",
                            ocr=ocr_p,
                            qa_flag=qa_flag,
                            manifest_dir=manifest_dir,
                        )
                    )

                    pri_p = pri_dir / f"{stem}.jpg"
                    if pri_p.is_file():
                        shared_base = pair_id or stem
                        if verify_pair_bytes:
                            key = (cond, shared_base)
                            if key in pair_pristine_map:
                                _assert_same_bytes(pair_pristine_map[key], pri_p, f"{cond}:{stem}<->{shared_base}")
                            else:
                                pair_pristine_map[key] = pri_p
                        pri_ocr = _resolve_ocr(ocr_root, gen, "test", cond, stem, False, subdir="pristine")
                        if pri_ocr is None and require_ocr:
                            pri_ocr = _resolve_ocr(ocr_root, gen, "test", "original", stem, True, subdir="pristine")
                        rows.append(
                            _make_row(
                                sid=f"ctrl_{forged_id}",
                                source_id=src_id,
                                image=pri_p,
                                mask=None,
                                label=0,
                                dataset=gen,
                                subset="pristine",
                                split="test",
                                condition=cond,
                                localization=0,
                                op=op,
                                pair_id=f"{cond}_{pair_id}" if pair_id else "",
                                control_for=forged_id,
                                control_id=f"{cond}:crop:{shared_base}",
                                control_population="paired_crop",
                                ocr=pri_ocr,
                                qa_flag="",
                                manifest_dir=manifest_dir,
                            )
                        )

    # 4. Optional Commercial AI Case Study (Test Set 4)
    if commercial_csv is not None and "test" in splits:
        comm_path = commercial_csv.resolve()
        with comm_path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, strict=True):
                sid = row["id"].strip()
                src_id = row["source_id"].strip()
                if src_id.casefold() in train_ids:
                    raise ValueError(f"Leakage: commercial receipt {src_id} is in train_ids")
                img_p = (comm_path.parent / row["image"].strip()).resolve()
                if not img_p.is_file():
                    raise FileNotFoundError(f"Missing commercial image: {img_p}")
                msk_str = (row.get("mask") or "").strip()
                msk_p = (comm_path.parent / msk_str).resolve() if msk_str else None
                if msk_p is not None and not msk_p.is_file():
                    raise FileNotFoundError(f"Missing commercial mask: {msk_p}")
                lbl = int(row.get("label", "1").strip() or "1")
                loc = int(row.get("localization", str(lbl if msk_p else 0)).strip())
                cond = (row.get("condition") or "original").strip()
                op = (row.get("op") or ("local_edit" if loc else "whole_page")).strip()
                ocr_str = (row.get("ocr") or "").strip()
                ocr_p = (comm_path.parent / ocr_str).resolve() if ocr_str else _resolve_ocr(
                    ocr_root, "commercial", "test", cond, img_p.stem, False
                )
                rows.append(
                    _make_row(
                        sid=sid,
                        source_id=src_id,
                        image=img_p,
                        mask=msk_p,
                        label=lbl,
                        dataset="commercial",
                        subset="commercial" if lbl else "pristine",
                        split="test",
                        condition=cond,
                        localization=loc,
                        op=op,
                        pair_id=row.get("pair_id", "").strip(),
                        control_for=row.get("control_for", "").strip(),
                        control_id=row.get("control_id", "").strip(),
                        control_population=(
                            row.get("control_population", "").strip() or ("unspecified" if lbl else "full_receipt")
                        ),
                        ocr=ocr_p,
                        qa_flag=row.get("qa_flag", "").strip(),
                        manifest_dir=manifest_dir,
                    )
                )

    if not rows:
        raise RuntimeError(f"No benchmark rows found under {data_synth} for splits={splits}")

    control_ocr = _canonicalize_paired_control_ocr(rows, manifest_dir)

    with out_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)

    # Validate output manifest with eval_metrics.read_records
    validated = read_records(out_csv)

    counts = Counter((r["condition"], r["split"], r["subset"], r["dataset"], r["op"], r["label"]) for r in rows)
    release_json = release_root / "RELEASE.json"
    stress_manifest = stress_dir / "stress_manifest.json" if stress_dir else None
    meta = {
        "manifest_csv": str(out_csv),
        "manifest_sha256": sha256_file(out_csv),
        "release_root": str(release_root),
        "release_json_sha256": sha256_file(release_json) if release_json.is_file() else None,
        "stress_manifest_sha256": sha256_file(stress_manifest) if stress_manifest and stress_manifest.is_file() else None,
        "total_rows": len(validated),
        "unique_source_ids": len({r["source_id"].casefold() for r in validated}),
        "paired_control_ocr_canonicalization": control_ocr,
        "skipped_missing": dict(skipped_missing),
        "counts": [
            {
                "condition": k[0],
                "split": k[1],
                "subset": k[2],
                "dataset": k[3],
                "op": k[4],
                "label": int(k[5]),
                "rows": v,
            }
            for k, v in sorted(counts.items())
        ],
    }
    meta_path = out_csv.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--release-root", type=Path, required=True, help="Root of difdl-synth-v2 or data_synth/")
    ap.add_argument("--data-synth-root", type=Path, default=None, help="Explicit data_synth/ path if non-standard")
    ap.add_argument("--stress-root", type=Path, default=None, help="Explicit data_synth_stress/ path")
    ap.add_argument("--findit2-root", type=Path, default=None, help="findit2/ root for 183 full clean receipts")
    ap.add_argument("--tsroie-root", type=Path, default=None, help="Optional T-SROIE_test/ fallback")
    ap.add_argument("--ocr-root", type=Path, default=None, help="Optional ocr_mask/ directory from Zang")
    ap.add_argument("--commercial-csv", type=Path, default=None, help="Optional Test Set 4 commercial AI CSV")
    ap.add_argument("--splits", nargs="+", choices=("val", "test"), default=["test"])
    ap.add_argument("--no-stress", action="store_true", help="Exclude QF70/QF50 stress rows")
    ap.add_argument("--verify-checksums", action="store_true", help="Verify SHA256SUMS before building manifest")
    ap.add_argument("--verify-pair-bytes", action="store_true", help="Assert paired pristine crops are byte-identical")
    ap.add_argument("--require-ocr", action="store_true", help="Fail if any image lacks an aligned OCR mask")
    ap.add_argument("--out", type=Path, required=True, help="Output manifest CSV path")
    return ap.parse_args()


def main():
    args = parse_args()
    meta = build_manifest(
        release_root=args.release_root,
        out_csv=args.out,
        data_synth_root=args.data_synth_root,
        stress_root=args.stress_root,
        findit2_root=args.findit2_root,
        tsroie_root=args.tsroie_root,
        ocr_root=args.ocr_root,
        commercial_csv=args.commercial_csv,
        splits=args.splits,
        include_stress=not args.no_stress,
        verify_release_sums=args.verify_checksums,
        verify_pair_bytes=args.verify_pair_bytes,
        require_ocr=args.require_ocr,
    )
    print(f"[OK] Built manifest ({meta['total_rows']} rows, {meta['unique_source_ids']} source receipts) -> {args.out}")


if __name__ == "__main__":
    main()
