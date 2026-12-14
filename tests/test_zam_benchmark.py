"""CPU regression suite for Zam's DIFDL benchmark pipeline.

Covers:
  - scripts/build_benchmark_manifest.py (difdl-synth-v2 + stress + findit2 + OCR + commercial)
  - scripts/eval_metrics.py (F1/IoU, >127 T-SROIE mask binarization, AUC, FPR-183, paired dedup,
    full_receipt isolation, dataset_op, sd15_clean_qa, commercial localization=0, error checks)
  - scripts/summarize_benchmark.py (multi-model Master Plan table + error cases)
  - scripts/run_benchmark_infer.py (non-torch helpers: QT lookup, OCR loading, adapter loading)
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import build_benchmark_manifest as bbm  # noqa: E402
import data_checksums  # noqa: E402
import eval_metrics as em  # noqa: E402
import run_benchmark_infer as rbi  # noqa: E402
import summarize_benchmark as sb  # noqa: E402


def _save_rgb(path: Path, arr: np.ndarray, fmt: str = "PNG", quality: int = 95):
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if fmt == "JPEG":
        im.save(path, format="JPEG", quality=quality, subsampling=2, optimize=False, progressive=False)
    else:
        im.save(path, format=fmt)


def _save_mask(path: Path, arr: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path, format="PNG")


def _build_fixture_tree(tmp_path: Path) -> dict[str, Path]:
    rel = tmp_path / "difdl-synth-v2"
    ds = rel / "data_synth"
    stress = rel / "data_synth_stress"
    findit2 = tmp_path / "findit2"
    ocr_root = tmp_path / "ocr_mask"
    comm_dir = tmp_path / "commercial"

    h = w = 32
    base_rgb = np.full((h, w, 3), 240, dtype=np.uint8)
    forged_rgb = base_rgb.copy()
    forged_rgb[8:16, 8:16] = 40

    gt_8x8 = np.zeros((h, w), dtype=np.uint8)
    gt_8x8[8:16, 8:16] = 255

    # Anti-aliased T-SROIE mask: values <=127 outside true box must be ignored by >127 threshold
    ts_mask = np.zeros((h, w), dtype=np.uint8)
    ts_mask[8:16, 8:16] = 255
    ts_mask[7, 8:16] = 100

    ocr_img = np.zeros((h, w), dtype=np.uint8)
    ocr_img[2:6, 2:12] = 255

    ocr_pri = np.zeros((h, w), dtype=np.uint8)
    ocr_pri[16:22, 10:20] = 255

    # Splits (no overlap between train R_TRAIN and test R001..R004)
    (ds / "splits").mkdir(parents=True, exist_ok=True)
    (ds / "splits" / "findit2_clean_train.txt").write_text("R_TRAIN.png\n", encoding="utf-8")
    (ds / "splits" / "tsroie_train.txt").write_text("R_TRAIN_0_0.jpg\n", encoding="utf-8")
    (ds / "splits" / "findit2_clean_test.txt").write_text("R001.png\nR004.png\n", encoding="utf-8")

    # findit2 full clean receipts (2 test receipts with full resolution 40x48)
    full_rgb_1 = np.full((40, 48, 3), 235, dtype=np.uint8)
    full_rgb_2 = np.full((40, 48, 3), 230, dtype=np.uint8)
    _save_rgb(findit2 / "test" / "R001.png", full_rgb_1)
    _save_rgb(findit2 / "test" / "R004.png", full_rgb_2)
    _save_mask(ocr_root / "findit2" / "test" / "R001.png", np.zeros((40, 48), dtype=np.uint8))
    _save_mask(ocr_root / "findit2" / "test" / "R004.png", np.zeros((40, 48), dtype=np.uint8))

    # T-SROIE test (1 sample, JPEG QF95)
    _save_rgb(ds / "tsroie" / "test" / "images" / "R001_0_0.jpg", forged_rgb, fmt="JPEG", quality=95)
    _save_mask(ds / "tsroie" / "test" / "masks" / "R001_0_0.png", ts_mask)
    _save_mask(ocr_root / "tsroie" / "test" / "images" / "R001_0_0.png", ocr_img)

    # LaMa test (1 sample) + SD-1.5 test (2 samples: 1 paired with LaMa, 1 ink-flagged)
    lama_id = "lama_rem_test_R002_01"
    sd_id_ok = "sd15_rem_test_R002_01"
    sd_id_flag = "sd15_rem_test_R003_01"

    _save_rgb(ds / "lama" / "test" / "images" / f"{lama_id}.png", forged_rgb)
    _save_mask(ds / "lama" / "test" / "masks" / f"{lama_id}.png", gt_8x8)
    _save_rgb(ds / "lama" / "test" / "pristine" / f"{lama_id}.png", base_rgb)
    _save_mask(ocr_root / "lama" / "test" / "images" / f"{lama_id}.png", ocr_img)
    _save_mask(ocr_root / "lama" / "test" / "pristine" / f"{lama_id}.png", ocr_pri)

    _save_rgb(ds / "sd15" / "test" / "images" / f"{sd_id_ok}.png", forged_rgb)
    _save_mask(ds / "sd15" / "test" / "masks" / f"{sd_id_ok}.png", gt_8x8)
    _save_rgb(ds / "sd15" / "test" / "pristine" / f"{sd_id_ok}.png", base_rgb)
    _save_mask(ocr_root / "sd15" / "test" / "images" / f"{sd_id_ok}.png", ocr_img)
    _save_mask(ocr_root / "sd15" / "test" / "pristine" / f"{sd_id_ok}.png", ocr_pri)

    _save_rgb(ds / "sd15" / "test" / "images" / f"{sd_id_flag}.png", forged_rgb)
    _save_mask(ds / "sd15" / "test" / "masks" / f"{sd_id_flag}.png", gt_8x8)
    _save_rgb(ds / "sd15" / "test" / "pristine" / f"{sd_id_flag}.png", base_rgb)
    _save_mask(ocr_root / "sd15" / "test" / "images" / f"{sd_id_flag}.png", ocr_img)
    _save_mask(ocr_root / "sd15" / "test" / "pristine" / f"{sd_id_flag}.png", ocr_pri)

    # AnyText (2 samples: 1 replacement, 1 insertion) + TextDiffuser (1 paired replacement)
    any_rep = "anytext_rep_test_R002_02"
    any_ins = "anytext_ins_test_R003_02"
    td2_rep = "td2_rep_test_R002_02"
    for gid, gen in ((any_rep, "anytext"), (any_ins, "anytext"), (td2_rep, "textdiffuser")):
        _save_rgb(ds / gen / "test" / "images" / f"{gid}.png", forged_rgb)
        _save_mask(ds / gen / "test" / "masks" / f"{gid}.png", gt_8x8)
        _save_rgb(ds / gen / "test" / "pristine" / f"{gid}.png", base_rgb)
        _save_mask(ocr_root / gen / "test" / "images" / f"{gid}.png", ocr_img)
        _save_mask(ocr_root / gen / "test" / "pristine" / f"{gid}.png", ocr_pri)

    # JSONL metadata
    (ds / "manifest_lama.jsonl").write_text(
        json.dumps({"id": lama_id, "gen": "lama", "split": "test", "op": "removal", "src": "test/R002.png"}) + "\n",
        encoding="utf-8",
    )
    (ds / "manifest_sd15.jsonl").write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "id": sd_id_ok,
                        "gen": "sd15",
                        "split": "test",
                        "op": "removal",
                        "pair_id": lama_id,
                        "src": "test/R002.png",
                    }
                ),
                json.dumps(
                    {
                        "id": sd_id_flag,
                        "gen": "sd15",
                        "split": "test",
                        "op": "removal",
                        "src": "test/R003.png",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (ds / "qa").mkdir(parents=True, exist_ok=True)
    (ds / "qa" / "sd15_ink.jsonl").write_text(
        json.dumps({"id": sd_id_flag, "flag": True, "attempts": 3}) + "\n", encoding="utf-8"
    )
    (ds / "manifest_anytext.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": any_rep, "gen": "anytext", "split": "test", "op": "replacement", "src": "test/R002.png"}),
                json.dumps({"id": any_ins, "gen": "anytext", "split": "test", "op": "insertion", "src": "test/R003.png"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (ds / "manifest_textdiffuser.jsonl").write_text(
        json.dumps(
            {
                "id": td2_rep,
                "gen": "textdiffuser",
                "split": "test",
                "op": "replacement",
                "pair_id": any_rep,
                "src": "test/R002.png",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # JPEG stress (QF70 and QF50)
    for q in (70, 50):
        _save_rgb(stress / "tsroie" / f"test_qf{q}" / "images" / "R001_0_0.jpg", forged_rgb, fmt="JPEG", quality=q)
        _save_mask(stress / "tsroie" / f"test_qf{q}" / "masks" / "R001_0_0.png", ts_mask)
        for gen, gid in (("lama", lama_id), ("sd15", sd_id_ok), ("anytext", any_rep), ("textdiffuser", td2_rep)):
            _save_rgb(stress / gen / f"test_qf{q}" / "images" / f"{gid}.jpg", forged_rgb, fmt="JPEG", quality=q)
            _save_rgb(stress / gen / f"test_qf{q}" / "pristine" / f"{gid}.jpg", base_rgb, fmt="JPEG", quality=q)
            _save_mask(stress / gen / f"test_qf{q}" / "masks" / f"{gid}.png", gt_8x8)

    (rel / "RELEASE.json").write_text(json.dumps({"name": "difdl-synth-v2"}), encoding="utf-8")
    data_checksums.make(rel, workers=2)

    # Commercial Test Set 4: 1 local-mask case + 1 whole-page detection-only case (localization=0)
    _save_rgb(comm_dir / "gpt_local.png", forged_rgb)
    _save_mask(comm_dir / "gpt_local_mask.png", gt_8x8)
    _save_rgb(comm_dir / "gemini_whole.png", full_rgb_1)
    comm_csv = comm_dir / "commercial.csv"
    with comm_csv.open("w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(
            f, fieldnames=["id", "source_id", "image", "mask", "label", "localization", "op"]
        )
        wtr.writeheader()
        wtr.writerow(
            {
                "id": "comm_gpt_01",
                "source_id": "R004",
                "image": "gpt_local.png",
                "mask": "gpt_local_mask.png",
                "label": "1",
                "localization": "1",
                "op": "local_edit",
            }
        )
        wtr.writerow(
            {
                "id": "comm_gem_02",
                "source_id": "R004",
                "image": "gemini_whole.png",
                "mask": "",
                "label": "1",
                "localization": "0",
                "op": "whole_page",
            }
        )

    return {
        "release_root": rel,
        "findit2_root": findit2,
        "ocr_root": ocr_root,
        "commercial_csv": comm_csv,
    }


def _write_pred_maps(records: list[dict], pred_dir: Path, *, good_scale: float = 0.9, fp_clean: bool = False):
    pred_dir.mkdir(parents=True, exist_ok=True)
    for rec in records:
        with Image.open(rec["image"]) as im:
            w, h = im.size
        arr = np.full((h, w), 0.05, dtype=np.float32)
        if rec["label"]:
            if rec["localization"]:
                gt = em.load_binary_mask(rec["mask"])
                arr[gt] = good_scale
                # For flagged sd15 sample, simulate a miss to test sd15_clean_qa difference
                if rec["qa_flag"] == "sd15_ink":
                    arr[gt] = 0.1
            else:
                arr[0:4, 0:4] = 0.85
        elif fp_clean and rec["control_population"] == "full_receipt":
            # Give R001 a false alarm (>= 0.5), keep R004 low (0.05) -> FPR = 0.5
            if rec["source_id"] == "R001":
                arr[0, 0] = 0.75
        np.save(pred_dir / f"{rec['id']}.npy", arr)


def test_manifest_eval_and_summary_end_to_end(tmp_path: Path):
    paths = _build_fixture_tree(tmp_path)
    manifest_csv = tmp_path / "manifests" / "bench_test.csv"

    meta = bbm.build_manifest(
        release_root=paths["release_root"],
        out_csv=manifest_csv,
        findit2_root=paths["findit2_root"],
        ocr_root=paths["ocr_root"],
        commercial_csv=paths["commercial_csv"],
        splits=["test"],
        verify_release_sums=True,
        verify_pair_bytes=True,
        require_ocr=True,
    )
    assert meta["total_rows"] > 0
    assert meta["release_json_sha256"] is not None

    records = em.read_records(manifest_csv)
    pred_m1 = tmp_path / "preds" / "moc1"
    pred_m2 = tmp_path / "preds" / "moc2b_bgsrm"
    _write_pred_maps(records, pred_m1, good_scale=0.80, fp_clean=True)
    _write_pred_maps(records, pred_m2, good_scale=0.95, fp_clean=False)

    eval_out = tmp_path / "eval_out"
    subprocess.run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "eval_metrics.py"),
            "--manifest",
            str(manifest_csv),
            "--pred",
            f"moc1={pred_m1}",
            "--pred",
            f"moc2b_bgsrm={pred_m2}",
            "--out",
            str(eval_out),
        ],
        check=True,
    )

    with (eval_out / "summary.csv").open(encoding="utf-8", newline="") as f:
        sum_rows = list(csv.DictReader(f))
    by_k = {(r["model"], r["condition"], r["group"], r["value"]): r for r in sum_rows}

    # 1. T-SROIE must NOT pull in full_receipt clean controls; >127 mask binarization gives exact F1=1.0
    ts_r = by_k[("moc2b_bgsrm", "original", "dataset", "tsroie")]
    assert ts_r["n_pristine"] == "0"
    assert ts_r["image_auc"] == ""
    assert ts_r["image_fpr"] == ""
    assert float(ts_r["pixel_f1"]) == pytest.approx(1.0)
    assert float(ts_r["pixel_iou"]) == pytest.approx(1.0)

    # 2. Paired LaMa + SD-1.5 deduplicates the shared pristine crop (R002)
    lsd = by_k[("moc2b_bgsrm", "original", "pool", "lama+sd15")]
    assert lsd["n_forged"] == "3"  # 1 lama + 2 sd15
    assert lsd["n_pristine_rows"] == "3"
    assert lsd["n_pristine"] == "2"  # R002 shared crop counted once + R003 crop once

    # 3. SD-1.5 ink QA sensitivity excludes the flagged sample (whose simulated F1=0.0)
    sd_all = by_k[("moc2b_bgsrm", "original", "dataset", "sd15")]
    sd_clean = by_k[("moc2b_bgsrm", "original", "pool", "sd15_clean_qa")]
    assert float(sd_all["pixel_f1"]) == pytest.approx(0.5)
    assert float(sd_clean["pixel_f1"]) == pytest.approx(1.0)

    # 4. Unseen dataset_op breakdown
    assert ("moc2b_bgsrm", "original", "dataset_op", "anytext:replacement") in by_k
    assert ("moc2b_bgsrm", "original", "dataset_op", "anytext:insertion") in by_k
    assert ("moc2b_bgsrm", "original", "dataset_op", "textdiffuser:replacement") in by_k

    # 5. Dedicated 183-style full_receipt FPR population kept separate
    fpr_m1 = by_k[("moc1", "original", "control_population", "full_receipt")]
    fpr_m2 = by_k[("moc2b_bgsrm", "original", "control_population", "full_receipt")]
    assert fpr_m1["n_pristine"] == "2"
    assert float(fpr_m1["image_fpr"]) == pytest.approx(0.5)
    assert float(fpr_m2["image_fpr"]) == pytest.approx(0.0)

    # 6. Commercial localization=0 excluded from localization count, included in AUC vs full_receipt
    comm = by_k[("moc2b_bgsrm", "original", "dataset", "commercial")]
    assert comm["n_forged"] == "2"
    assert comm["n_localization"] == "1"
    assert float(comm["pixel_f1"]) == pytest.approx(1.0)
    comm_auc = by_k[("moc2b_bgsrm", "original", "pool", "commercial_vs_full_receipt")]
    assert float(comm_auc["image_auc"]) == pytest.approx(1.0)

    # 7. Stress QF70/QF50 separates single-pass seen from T-SROIE 2nd-pass
    assert ("moc2b_bgsrm", "qf70", "pool", "seen_single_pass") in by_k
    assert ("moc2b_bgsrm", "qf50", "dataset", "tsroie") in by_k

    # 8. Summarize into Master Plan table + error cases
    comp_dir = tmp_path / "comparison"
    comp_csv, comp_md, err_csv = sb.summarize_dirs(
        [eval_out], comp_dir, model_order=["moc1", "moc2b_bgsrm"], top_k=5
    )
    assert comp_csv.is_file() and comp_md.is_file() and err_csv.is_file()
    md_txt = comp_md.read_text(encoding="utf-8")
    assert "moc1" in md_txt and "moc2b_bgsrm" in md_txt
    assert "0.5000 (n=2)" in md_txt


def test_eval_metrics_rejects_conflicting_shared_controls_and_topk(tmp_path: Path):
    img = np.full((16, 16, 3), 200, dtype=np.uint8)
    msk = np.zeros((16, 16), dtype=np.uint8)
    msk[4:8, 4:8] = 255
    _save_rgb(tmp_path / "f1.png", img)
    _save_rgb(tmp_path / "f2.png", img)
    _save_rgb(tmp_path / "p1.png", img)
    _save_mask(tmp_path / "m.png", msk)

    manifest = tmp_path / "m.csv"
    with manifest.open("w", newline="", encoding="utf-8") as f:
        wtr = csv.DictWriter(f, fieldnames=bbm.FIELDNAMES)
        wtr.writeheader()
        for idx, ds in ((1, "lama"), (2, "sd15")):
            fid = f"{ds}_1"
            wtr.writerow(
                {
                    "id": fid,
                    "source_id": "R100",
                    "image": f"f{idx}.png",
                    "mask": "m.png",
                    "label": "1",
                    "dataset": ds,
                    "subset": "seen",
                    "split": "test",
                    "condition": "original",
                    "localization": "1",
                    "op": "removal",
                    "pair_id": "lama_1" if ds == "sd15" else "",
                    "control_for": "",
                    "control_id": "",
                    "control_population": "unspecified",
                    "ocr": "",
                    "qa_flag": "",
                }
            )
            wtr.writerow(
                {
                    "id": f"ctrl_{fid}",
                    "source_id": "R100",
                    "image": "p1.png",
                    "mask": "",
                    "label": "0",
                    "dataset": ds,
                    "subset": "pristine",
                    "split": "test",
                    "condition": "original",
                    "localization": "0",
                    "op": "removal",
                    "pair_id": "",
                    "control_for": fid,
                    "control_id": "crop:shared",
                    "control_population": "paired_crop",
                    "ocr": "",
                    "qa_flag": "",
                }
            )

    pdir = tmp_path / "preds"
    pdir.mkdir()
    for name, val in (("lama_1", 0.9), ("sd15_1", 0.9), ("ctrl_lama_1", 0.1), ("ctrl_sd15_1", 0.6)):
        arr = np.full((16, 16), 0.05, dtype=np.float32)
        arr[4:8, 4:8] = val
        np.save(pdir / f"{name}.npy", arr)

    recs = em.read_records(manifest)
    scored = em.score_records(recs, pdir, "m", 0.5, "topk", 25.0)
    # 25% of 256 = 64 pixels; ctrl_sd15_1 has 16 pixels at 0.6 and 48 at 0.05 -> mean 0.1875
    ctrl_sd = next(r for r in scored if r["id"] == "ctrl_sd15_1")
    assert ctrl_sd["image_score"] == pytest.approx((16 * 0.6 + 48 * 0.05) / 64.0, rel=1e-4)

    with pytest.raises(ValueError, match="Conflicting shared pristine control"):
        em.summarize(scored, 0.5)


def test_manifest_rejects_train_test_leakage(tmp_path: Path):
    paths = _build_fixture_tree(tmp_path)
    # Inject R001 into training split to verify leakage blocker
    (paths["release_root"] / "data_synth" / "splits" / "findit2_clean_train.txt").write_text(
        "R_TRAIN.png\nR001.png\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Leakage"):
        bbm.build_manifest(
            release_root=paths["release_root"],
            out_csv=tmp_path / "leaked.csv",
            findit2_root=paths["findit2_root"],
        )


def test_infer_helpers_qt_and_ocr(tmp_path: Path):
    qts = rbi.build_qt_dict(qt_path=None, min_qf=50)
    assert set(range(50, 101)).issubset(qts.keys())
    assert qts[50].shape == (8, 8)
    assert int(qts[100].min()) >= 0 and int(qts[50].max()) <= 63

    rgb = np.full((128, 128, 3), 255, dtype=np.uint8)
    for x in range(24, 72, 6):
        rgb[40:54, x : x + 3] = 20
    rec = {"id": "sample1", "ocr": None}
    m_morph, src = rbi.load_ocr_mask(rec, (128, 128), "auto", rgb)
    assert src == "fallback_morph" and m_morph.shape == (128, 128) and m_morph.sum() > 0

    m_zero, src_z = rbi.load_ocr_mask(rec, (128, 128), "zeros", rgb)
    assert src_z == "zeros" and m_zero.sum() == 0

    with pytest.raises(FileNotFoundError):
        rbi.load_ocr_mask(rec, (128, 128), "manifest", rgb)

    res = subprocess.run(
        [sys.executable, str(SCRIPTS_DIR / "run_benchmark_infer.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--dct-mode" in res.stdout and "--export-forensic-maps" in res.stdout
    assert "--srm-sat-guard" in res.stdout and "--srm-sat-low" in res.stdout and "--srm-sat-high" in res.stdout


def test_resize_helper_caps_every_model_input_and_keeps_aspect_ratio():
    rgb = np.zeros((1600, 800, 3), dtype=np.uint8)

    resized, did_resize = rbi.resize_for_inference(rgb, max_size=512)
    unchanged, unchanged_flag = rbi.resize_for_inference(rgb, max_size=0)

    assert did_resize and resized.shape == (512, 256, 3)
    assert not unchanged_flag and unchanged is rgb


def test_manifest_resolves_betatest_full_receipt_ocr_masks(tmp_path: Path):
    ocr_root = tmp_path / "ocr_mask"
    expected = ocr_root / "findit2_clean_test" / "R001.png"
    expected.parent.mkdir(parents=True)
    expected.write_bytes(b"mask")

    assert bbm._resolve_ocr(ocr_root, "findit2_clean", "test", "original", "R001", False) == expected


def test_load_bgsrm_restores_sat_guard_flags_from_ckpt(tmp_path: Path, monkeypatch):
    import types
    import torch

    rbi._ensure_src_on_path()
    import cfg
    from model.model import ADCDNet, ADCDNetWithBGSRM

    monkeypatch.setattr(cfg, "docres_ckpt_path", str(tmp_path / "missing_docres.pkl"))
    monkeypatch.setattr(ADCDNet, "load_docres", lambda self: None)

    base = ADCDNetWithBGSRM(srm_mode="bgsrm")
    state = base.state_dict()

    cases = [
        ("v1_legacy", {"model": state, "srm_mode": "bgsrm"}, False, 1.0, 254.5),
        (
            "moc2c_satguard",
            {"model": state, "srm_mode": "bgsrm", "srm_sat_guard": True, "srm_sat_low": 1.0, "srm_sat_high": 254.5},
            True,
            1.0,
            254.5,
        ),
        (
            "moc2d_sat253",
            {"model": state, "srm_mode": "bgsrm", "srm_sat_guard": True, "srm_sat_low": 2.0, "srm_sat_high": 253.0},
            True,
            2.0,
            253.0,
        ),
    ]
    for name, ckpt_payload, exp_guard, exp_low, exp_high in cases:
        ckpt_path = tmp_path / f"{name}.pth"
        torch.save(ckpt_payload, ckpt_path)
        args = types.SimpleNamespace(
            model_type="bgsrm",
            ckpt=ckpt_path,
            docres_ckpt=None,
            srm_mode=None,
            srm_trunc=None,
            srm_win=None,
            srm_hidden=16,
            srm_sat_guard=None,
            srm_sat_low=None,
            srm_sat_high=None,
        )
        model, meta = rbi._load_adcd_or_bgsrm(args, torch.device("cpu"))
        assert model.sat_guard is exp_guard
        assert model.srm_branch.sat_guard is exp_guard
        assert model.srm_branch.sat_low == pytest.approx(exp_low)
        assert model.srm_branch.sat_high == pytest.approx(exp_high)
        assert meta["srm_sat_guard"] is exp_guard
        assert meta["srm_sat_low"] == pytest.approx(exp_low)
        assert meta["srm_sat_high"] == pytest.approx(exp_high)


def test_pristine_ocr_never_uses_forged_images_dir(tmp_path: Path):
    ocr_root = tmp_path / "ocr_mask"
    forged_ocr = ocr_root / "lama" / "test" / "images" / "lama_rem_test_R001_01.png"
    forged_ocr.parent.mkdir(parents=True)
    forged_ocr.write_bytes(b"forged")

    assert bbm._resolve_ocr(ocr_root, "lama", "test", "original", "lama_rem_test_R001_01", False, subdir="images") == forged_ocr
    assert bbm._resolve_ocr(ocr_root, "lama", "test", "original", "lama_rem_test_R001_01", False, subdir="pristine") is None
    assert bbm._resolve_ocr(ocr_root, "lama", "test", "qf70", "lama_rem_test_R001_01", False, subdir="pristine") is None


def test_eval_metrics_recall_and_clustered_bootstrap():
    rows = [
        {"model": "m", "condition": "original", "group": "x", "id": "f1", "source_id": "S1", "dataset": "lama", "subset": "seen", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 1, "localization": 1, "control_for": "", "control_id": "", "control_population": "unspecified", "image_score": 0.9, "pixel_f1": 0.8, "pixel_iou": 0.7, "image_path": "f1.png", "image_sha256": ""},
        {"model": "m", "condition": "original", "group": "x", "id": "c1", "source_id": "S1", "dataset": "lama", "subset": "pristine", "split": "test", "op": "removal", "pair_id": "", "control_for": "f1", "control_id": "c1", "control_population": "paired_crop", "image_score": 0.1, "pixel_f1": None, "pixel_iou": None, "image_path": "c1.png", "image_sha256": "h1"},
        {"model": "m", "condition": "original", "group": "x", "id": "f2", "source_id": "S2", "dataset": "lama", "subset": "seen", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 1, "localization": 1, "control_for": "", "control_id": "", "control_population": "unspecified", "image_score": 0.3, "pixel_f1": 0.6, "pixel_iou": 0.5, "image_path": "f2.png", "image_sha256": ""},
        {"model": "m", "condition": "original", "group": "x", "id": "c2", "source_id": "S2", "dataset": "lama", "subset": "pristine", "split": "test", "op": "removal", "pair_id": "", "control_for": "f2", "control_id": "c2", "control_population": "paired_crop", "image_score": 0.6, "pixel_f1": None, "pixel_iou": None, "image_path": "c2.png", "image_sha256": "h2"},
    ]
    res = em.summarize(rows, image_threshold=0.5, bootstrap_iters=30, bootstrap_seed=7)
    all_row = next(r for r in res if r["group"] == "all")
    assert all_row["image_recall"] == pytest.approx(0.5)
    assert all_row["image_fpr"] == pytest.approx(0.5)
    assert all_row["pixel_f1_ci_low"] <= all_row["pixel_f1_ci_high"]
    assert all_row["image_recall_ci_low"] <= all_row["image_recall_ci_high"]


def test_resume_guard_rejects_mismatched_metadata(tmp_path: Path):
    meta = {
        "model_type": "bgsrm",
        "model_meta": {"arch": "ADCDNetWithBGSRM", "srm_mode": "bgsrm", "srm_sat_guard": False},
        "ckpt_sha256": "aaa",
        "manifest_sha256": "bbb",
        "max_size": 512,
        "dct_mode_requested": "native_jpeg",
        "ocr_mode_requested": "auto",
    }
    (tmp_path / "infer_run.json").write_text(json.dumps(meta), encoding="utf-8")
    rbi._validate_resume_metadata(tmp_path, meta, force_resume=False)
    changed = {**meta, "ckpt_sha256": "ccc"}
    with pytest.raises(RuntimeError, match="ckpt_sha256"):
        rbi._validate_resume_metadata(tmp_path, changed, force_resume=False)
    rbi._validate_resume_metadata(tmp_path, changed, force_resume=True)

    orphan = tmp_path / "orphan"
    orphan.mkdir()
    np.save(orphan / "x.npy", np.zeros((4, 4), dtype=np.float32))
    with pytest.raises(RuntimeError, match="without infer_run.json"):
        rbi._validate_resume_metadata(orphan, meta, force_resume=False)


def test_commercial_pristine_ocr_never_falls_back_to_forged(tmp_path: Path):
    import prepare_commercial_csv as pcc

    ocr_root = tmp_path / "ocr"
    forged_ocr = ocr_root / "commercial" / "c1.png"
    forged_ocr.parent.mkdir(parents=True)
    forged_ocr.write_bytes(b"forged")

    assert pcc._resolve_ocr(ocr_root, "c1", subdir="images") == forged_ocr
    assert pcc._resolve_ocr(ocr_root, "c1", subdir="pristine") is None

    pri_ocr = ocr_root / "commercial" / "pristine" / "c1.png"
    pri_ocr.parent.mkdir(parents=True)
    pri_ocr.write_bytes(b"pristine")
    assert pcc._resolve_ocr(ocr_root, "c1", subdir="pristine") == pri_ocr


def test_eval_metrics_pr_auc_size_bins_and_paired_diffs():
    assert em._average_precision_score([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(5.0 / 6.0)
    assert em._average_precision_score([0, 1], [0.5, 0.5]) == pytest.approx(0.5)

    rows = [
        {"model": "a", "condition": "original", "id": "f1", "source_id": "S1", "dataset": "lama", "subset": "seen", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 1, "localization": 1, "control_for": "", "control_id": "", "control_population": "unspecified", "mask_area_pct": 0.1, "image_score": 0.9, "pixel_f1": 0.8, "pixel_iou": 0.7, "image_path": "f1.png", "image_sha256": ""},
        {"model": "a", "condition": "original", "id": "c1", "source_id": "S1", "dataset": "lama", "subset": "pristine", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 0, "localization": 0, "control_for": "f1", "control_id": "c1", "control_population": "paired_crop", "mask_area_pct": None, "image_score": 0.1, "pixel_f1": None, "pixel_iou": None, "image_path": "c1.png", "image_sha256": "h1"},
        {"model": "a", "condition": "original", "id": "f2", "source_id": "S2", "dataset": "lama", "subset": "seen", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 1, "localization": 1, "control_for": "", "control_id": "", "control_population": "unspecified", "mask_area_pct": 2.5, "image_score": 0.7, "pixel_f1": 0.9, "pixel_iou": 0.8, "image_path": "f2.png", "image_sha256": ""},
        {"model": "a", "condition": "original", "id": "c2", "source_id": "S2", "dataset": "lama", "subset": "pristine", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 0, "localization": 0, "control_for": "f2", "control_id": "c2", "control_population": "paired_crop", "mask_area_pct": None, "image_score": 0.2, "pixel_f1": None, "pixel_iou": None, "image_path": "c2.png", "image_sha256": "h2"},
        {"model": "b", "condition": "original", "id": "f1", "source_id": "S1", "dataset": "lama", "subset": "seen", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 1, "localization": 1, "control_for": "", "control_id": "", "control_population": "unspecified", "mask_area_pct": 0.1, "image_score": 0.8, "pixel_f1": 0.6, "pixel_iou": 0.5, "image_path": "f1.png", "image_sha256": ""},
        {"model": "b", "condition": "original", "id": "c1", "source_id": "S1", "dataset": "lama", "subset": "pristine", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 0, "localization": 0, "control_for": "f1", "control_id": "c1", "control_population": "paired_crop", "mask_area_pct": None, "image_score": 0.6, "pixel_f1": None, "pixel_iou": None, "image_path": "c1.png", "image_sha256": "h1"},
        {"model": "b", "condition": "original", "id": "f2", "source_id": "S2", "dataset": "lama", "subset": "seen", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 1, "localization": 1, "control_for": "", "control_id": "", "control_population": "unspecified", "mask_area_pct": 2.5, "image_score": 0.4, "pixel_f1": 0.8, "pixel_iou": 0.7, "image_path": "f2.png", "image_sha256": ""},
        {"model": "b", "condition": "original", "id": "c2", "source_id": "S2", "dataset": "lama", "subset": "pristine", "split": "test", "op": "removal", "pair_id": "", "qa_flag": "", "label": 0, "localization": 0, "control_for": "f2", "control_id": "c2", "control_population": "paired_crop", "mask_area_pct": None, "image_score": 0.3, "pixel_f1": None, "pixel_iou": None, "image_path": "c2.png", "image_sha256": "h2"},
    ]
    sums = em.summarize([r for r in rows if r["model"] == "a"], image_threshold=0.5)
    by_gv = {(s["group"], s["value"]): s for s in sums}
    assert by_gv[("all", "ALL")]["image_pr_auc"] == pytest.approx(1.0)
    assert by_gv[("size_bin", "tiny_lt_0.2pct")]["pixel_f1"] == pytest.approx(0.8)
    assert by_gv[("size_bin", "medium_ge_1pct")]["pixel_f1"] == pytest.approx(0.9)

    diffs = em.summarize_paired_diffs(rows, [("a", "b")], image_threshold=0.5, bootstrap_iters=40, bootstrap_seed=42)
    d_all = next(d for d in diffs if d["group"] == "all")
    assert d_all["delta_pixel_f1"] == pytest.approx(0.15)
    assert d_all["delta_image_fpr"] == pytest.approx(-0.5)
    assert d_all["delta_pixel_f1_ci_low"] <= d_all["delta_pixel_f1_ci_high"]
