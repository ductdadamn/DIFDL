"""Unit & integration tests for the Zang Code Freeze (20/12) pipeline.

Uses Python stdlib `unittest` so it runs cleanly in both local `.venv` and server Conda `difdl`
without requiring external test runners.
"""

from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
SRC_DIR = REPO_ROOT / "src"
for p in (str(SCRIPTS_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import calibrate_val_thresholds as cvt  # noqa: E402
import eval_metrics as em  # noqa: E402
import export_forensic_bundle as efb  # noqa: E402
import prepare_commercial_csv as pcc  # noqa: E402
import seg_char  # noqa: E402
import summarize_benchmark as sb  # noqa: E402


def _save_rgb(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="RGB").save(path, format="PNG")


def _save_gray(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8), mode="L").save(path, format="PNG")


def _build_commercial_v2_tree(root: Path) -> Path:
    ds = root / "data_synth"
    h = w = 32
    clean_rgb = np.full((h, w, 3), 235, dtype=np.uint8)
    forged_rgb = clean_rgb.copy()
    forged_rgb[8:16, 8:16] = 30
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[8:16, 8:16] = 255

    entries = [
        {"case_id": "comm_loc_gpt_01", "receipt_id": "R101", "scenario": "local", "tool": "chatgpt", "label": 1, "operation": "replacement"},
        {"case_id": "comm_loc_gem_01", "receipt_id": "R102", "scenario": "local", "tool": "gemini", "label": 1, "operation": "insertion"},
        {"case_id": "comm_full_gpt_01", "receipt_id": "R103", "scenario": "fullpage", "tool": "chatgpt", "label": 1, "operation": "fullpage_regen"},
        {"case_id": "comm_full_cnv_01", "receipt_id": "R104", "scenario": "fullpage", "tool": "canva", "label": 1, "operation": "fullpage_regen"},
        {"case_id": "comm_pass_gem_01", "receipt_id": "R105", "scenario": "fullpage", "tool": "gemini", "label": 0, "operation": "none"},
    ]
    for e in entries:
        tdir = ds / "commercial" / e["scenario"] / e["tool"] / "test"
        _save_rgb(tdir / "images" / f"{e['case_id']}.png", forged_rgb if e["label"] else clean_rgb)
        _save_rgb(tdir / "pristine" / f"{e['case_id']}.png", clean_rgb)
        if e["scenario"] == "local":
            _save_gray(tdir / "masks" / f"{e['case_id']}.png", mask)

    (ds / "manifest_commercial.jsonl").write_text(
        "\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8"
    )
    return root


class FreezePipelineTests(unittest.TestCase):
    def test_commercial_separation_and_fpr183_isolation_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            comm_root = _build_commercial_v2_tree(tmp / "commercial-test-v2")
            ocr_root = tmp / "ocr_mask"

            # Verify seg_char commercial-v2 target path mapping matches prepare_commercial_csv
            pairs = seg_char.collect_commercial_v2_pairs(comm_root, ocr_root, include_pristine=True)
            # 5 images + 4 pristine controls (passthrough has label=0) = 9 pairs
            self.assertEqual(len(pairs), 9)
            ocr_arr = np.zeros((32, 32), dtype=np.uint8)
            for _, dst in pairs:
                _save_gray(dst, ocr_arr)

            comm_csv = tmp / "comm.csv"
            _, stats = pcc.build_commercial_csv(
                commercial_root=comm_root, out_csv=comm_csv, ocr_root=ocr_root
            )
            self.assertEqual(stats["total_rows"], 9)

            # Append 2 dedicated full_receipt rows (simulating 183 pristine pool)
            full_clean_dir = tmp / "clean183"
            for rid in ("R901", "R902"):
                _save_rgb(full_clean_dir / f"{rid}.png", np.full((32, 32, 3), 240, dtype=np.uint8))

            with comm_csv.open("r", encoding="utf-8", newline="") as f:
                rows = list(csv.DictReader(f))
            for rid in ("R901", "R902"):
                rows.append(
                    {
                        "id": f"clean_full_test_{rid}",
                        "source_id": rid,
                        "image": f"clean183/{rid}.png",
                        "mask": "",
                        "label": "0",
                        "dataset": "findit2_clean",
                        "subset": "pristine",
                        "split": "test",
                        "condition": "original",
                        "localization": "0",
                        "op": "unspecified",
                        "pair_id": "",
                        "control_for": "",
                        "control_id": f"original:full:{rid}",
                        "control_population": "full_receipt",
                        "ocr": "",
                        "qa_flag": "",
                    }
                )
            with comm_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=pcc.FIELDNAMES)
                w.writeheader()
                w.writerows(rows)

            records = em.read_records(comm_csv)
            pred_b = tmp / "preds" / "moc2b_bgsrm"
            pred_b.mkdir(parents=True)
            for r in records:
                arr = np.full((32, 32), 0.05, dtype=np.float32)
                if r["label"] == 1:
                    if r["localization"] == 1:
                        arr[8:16, 8:16] = 0.90
                    else:
                        arr[0:4, 0:4] = 0.85
                elif r["control_population"] == "full_receipt" and r["source_id"] == "R901":
                    arr[0, 0] = 0.70  # 1/2 full_receipt FP -> FPR=0.5
                elif r["control_population"] == "paired_crop" and r["source_id"] == "R101":
                    arr[0, 0] = 0.60  # local paired FP -> FPR=0.5 (fullpage stays 0.0)
                np.save(pred_b / f"{r['id']}.npy", arr)

            eval_out = tmp / "eval_out"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "eval_metrics.py"),
                    "--manifest",
                    str(comm_csv),
                    "--pred",
                    f"moc2b_bgsrm={pred_b}",
                    "--out",
                    str(eval_out),
                ],
                check=True,
            )
            with (eval_out / "summary.csv").open(encoding="utf-8", newline="") as f:
                by_k = {(r["model"], r["condition"], r["group"], r["value"]): r for r in csv.DictReader(f)}

            loc = by_k[("moc2b_bgsrm", "original", "pool", "commercial_local")]
            full = by_k[("moc2b_bgsrm", "original", "pool", "commercial_fullpage")]
            pt = by_k[("moc2b_bgsrm", "original", "pool", "commercial_passthrough")]
            f183 = by_k[("moc2b_bgsrm", "original", "control_population", "full_receipt")]

            self.assertEqual(loc["n_forged"], "2")
            self.assertEqual(loc["n_pristine"], "2")
            self.assertAlmostEqual(float(loc["pixel_f1"]), 1.0)
            self.assertAlmostEqual(float(loc["image_fpr"]), 0.5)

            self.assertEqual(full["n_forged"], "2")
            self.assertEqual(full["n_pristine"], "2")
            self.assertAlmostEqual(float(full["image_auc"]), 1.0)
            self.assertAlmostEqual(float(full["image_tpr"]), 1.0)
            self.assertAlmostEqual(float(full["image_fpr"]), 0.0)

            self.assertEqual(pt["n_pristine"], "1")
            self.assertAlmostEqual(float(pt["image_fpr"]), 0.0)

            # FPR-183 must remain strictly 2 controls (no commercial controls mixed in)
            self.assertEqual(f183["n_pristine"], "2")
            self.assertAlmostEqual(float(f183["image_fpr"]), 0.5)

            comp_dir = tmp / "comp"
            sb.summarize_dirs([eval_out], comp_dir, model_order=["moc2b_bgsrm"])
            comm_md = comp_dir / "commercial_table.md"
            self.assertTrue(comm_md.is_file())
            txt = comm_md.read_text(encoding="utf-8")
            self.assertIn("moc2b_bgsrm", txt)
            self.assertIn("1.0000 / 1.0000 (n=2)", txt)

    def test_val_calibration_rejects_test_split_and_integrates_with_eval(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = np.full((32, 32, 3), 240, dtype=np.uint8)
            msk = np.zeros((32, 32), dtype=np.uint8)
            msk[8:16, 8:16] = 255
            for name in ("v_f1.png", "v_f2.png", "v_c1.png", "v_c2.png", "t_f1.png"):
                _save_rgb(tmp / name, img)
            _save_gray(tmp / "m.png", msk)

            val_csv = tmp / "val.csv"
            val_rows = [
                {"id": "vf1", "source_id": "V1", "image": "v_f1.png", "mask": "m.png", "label": "1", "dataset": "lama", "subset": "seen", "split": "val", "condition": "original", "localization": "1", "op": "removal", "pair_id": "", "control_for": "", "control_id": "", "control_population": "unspecified", "ocr": "", "qa_flag": ""},
                {"id": "vf2", "source_id": "V2", "image": "v_f2.png", "mask": "m.png", "label": "1", "dataset": "sd15", "subset": "seen", "split": "val", "condition": "original", "localization": "1", "op": "removal", "pair_id": "", "control_for": "", "control_id": "", "control_population": "unspecified", "ocr": "", "qa_flag": ""},
                {"id": "vc1", "source_id": "V3", "image": "v_c1.png", "mask": "", "label": "0", "dataset": "findit2_clean", "subset": "pristine", "split": "val", "condition": "original", "localization": "0", "op": "unspecified", "pair_id": "", "control_for": "", "control_id": "val:full:V3", "control_population": "full_receipt", "ocr": "", "qa_flag": ""},
                {"id": "vc2", "source_id": "V4", "image": "v_c2.png", "mask": "", "label": "0", "dataset": "findit2_clean", "subset": "pristine", "split": "val", "condition": "original", "localization": "0", "op": "unspecified", "pair_id": "", "control_for": "", "control_id": "val:full:V4", "control_population": "full_receipt", "ocr": "", "qa_flag": ""},
            ]
            with val_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=pcc.FIELDNAMES)
                w.writeheader()
                w.writerows(val_rows)

            leaked_csv = tmp / "leaked.csv"
            with leaked_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=pcc.FIELDNAMES)
                w.writeheader()
                w.writerows(
                    val_rows
                    + [{"id": "tf1", "source_id": "T1", "image": "t_f1.png", "mask": "m.png", "label": "1", "dataset": "lama", "subset": "seen", "split": "test", "condition": "original", "localization": "1", "op": "removal", "pair_id": "", "control_for": "", "control_id": "", "control_population": "unspecified", "ocr": "", "qa_flag": ""}]
                )

            pdir = tmp / "pred_val"
            pdir.mkdir()
            for sid, score in (("vf1", 0.75), ("vf2", 0.80), ("vc1", 0.25), ("vc2", 0.30)):
                arr = np.full((32, 32), 0.05, dtype=np.float32)
                arr[8:12, 8:12] = score
                np.save(pdir / f"{sid}.npy", arr)

            # Must refuse any manifest containing test split rows
            with self.assertRaisesRegex(ValueError, "Anti-leakage"):
                cvt.run_calibration(
                    manifest=leaked_csv,
                    preds={"m1": pdir},
                    out_dir=tmp / "cal_bad",
                    aggregations=["topk:0.1"],
                )

            cal_dir = tmp / "cal_ok"
            jsons, report_md = cvt.run_calibration(
                manifest=val_csv,
                preds={"m1": pdir},
                out_dir=cal_dir,
                aggregations=["max", "topk:0.1"],
            )
            self.assertTrue(report_md.is_file())
            self.assertEqual(len(jsons), 2)

            # Plug calibrated JSON directly into eval_metrics.py --image-thresholds-json
            eval_dir = tmp / "eval_cal"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPTS_DIR / "eval_metrics.py"),
                    "--manifest",
                    str(val_csv),
                    "--split",
                    "val",
                    "--pred",
                    f"m1={pdir}",
                    "--aggregation",
                    "topk",
                    "--top-percent",
                    "0.1",
                    "--image-thresholds-json",
                    str(cal_dir / "val_thresholds_topk_0p1.json"),
                    "--threshold-criterion",
                    "youden_j",
                    "--out",
                    str(eval_dir),
                ],
                check=True,
            )
            run_meta = json.loads((eval_dir / "run.json").read_text(encoding="utf-8"))
            self.assertIn("m1", run_meta["model_image_thresholds"])
            self.assertGreater(run_meta["model_image_thresholds"]["m1"], 0.30)
            self.assertLessEqual(run_meta["model_image_thresholds"]["m1"], 0.75)

    def test_export_forensic_bundle_select_and_plot(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            img = np.full((32, 32, 3), 230, dtype=np.uint8)
            msk = np.zeros((32, 32), dtype=np.uint8)
            msk[8:16, 8:16] = 255
            ocr = np.zeros((32, 32), dtype=np.uint8)
            ocr[2:6, 2:12] = 255

            sample_specs = [
                ("ts1", "R1", "tsroie", "seen", "replacement", 1),
                ("lm1", "R2", "lama", "seen", "removal", 1),
                ("sd1", "R3", "sd15", "seen", "removal", 1),
                ("at_rep", "R4", "anytext", "unseen", "replacement", 1),
                ("at_ins", "R5", "anytext", "unseen", "insertion", 1),
                ("td_rep", "R6", "textdiffuser", "unseen", "replacement", 1),
                ("cln1", "R7", "findit2_clean", "pristine", "unspecified", 0),
                ("cln2", "R8", "findit2_clean", "pristine", "unspecified", 0),
            ]
            manifest = tmp / "m.csv"
            rows = []
            for sid, rid, ds, sub, op, lbl in sample_specs:
                _save_rgb(tmp / "imgs" / f"{sid}.png", img)
                _save_gray(tmp / "ocrs" / f"{sid}.png", ocr)
                if lbl == 1:
                    _save_gray(tmp / "msks" / f"{sid}.png", msk)
                rows.append(
                    {
                        "id": sid,
                        "source_id": rid,
                        "image": f"imgs/{sid}.png",
                        "mask": f"msks/{sid}.png" if lbl else "",
                        "label": str(lbl),
                        "dataset": ds,
                        "subset": sub,
                        "split": "test",
                        "condition": "original",
                        "localization": str(lbl),
                        "op": op,
                        "pair_id": "",
                        "control_for": "",
                        "control_id": f"original:full:{rid}" if not lbl else "",
                        "control_population": "full_receipt" if not lbl else "unspecified",
                        "ocr": f"ocrs/{sid}.png",
                        "qa_flag": "",
                    }
                )
            with manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=pcc.FIELDNAMES)
                w.writeheader()
                w.writerows(rows)

            err_csv = tmp / "error_cases.csv"
            with err_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["category", "model", "condition", "dataset", "op", "rank", "id", "source_id", "pixel_f1", "pixel_iou", "image_score", "qa_flag", "image_path"],
                )
                w.writeheader()
                w.writerow({"category": "false_alarm_full_receipt", "model": "moc2a_vanilla", "condition": "original", "dataset": "findit2_clean", "op": "unspecified", "rank": "1", "id": "cln2", "source_id": "R8", "pixel_f1": "", "pixel_iou": "", "image_score": "0.95", "qa_flag": "", "image_path": "imgs/cln2.png"})

            out_ids = tmp / "ids.txt"
            meta_rows = efb.select_representative_cases(
                manifest=manifest,
                out_ids=out_ids,
                error_cases_csv=err_csv,
                per_group=2,
                clean_contrast=1,
            )
            picked = [r["id"] for r in meta_rows]
            self.assertIn("cln2", picked)
            self.assertIn("ts1", picked)
            self.assertIn("at_rep", picked)
            self.assertIn("at_ins", picked)

            fdir = tmp / "npz"
            vdir = tmp / "vanilla_npy"
            fdir.mkdir()
            vdir.mkdir()
            for sid in picked:
                np.savez_compressed(
                    fdir / f"{sid}.npz",
                    prob=np.full((32, 32), 0.1, dtype=np.float32),
                    pp_maps=np.random.rand(4, 32, 32).astype(np.float32),
                    srm_residuals=np.random.randn(3, 32, 32).astype(np.float32),
                    bg_dev=np.random.randn(3, 32, 32).astype(np.float32),
                    srm_map=np.random.rand(8, 32, 32).astype(np.float32),
                )
                np.save(vdir / f"{sid}.npy", np.full((32, 32), 0.8 if sid == "cln2" else 0.2, dtype=np.float32))

            fig_out = tmp / "figs"
            res = efb.render_forensic_plots(
                manifest=manifest,
                id_list=out_ids,
                forensic_dir=fdir,
                out_dir=fig_out,
                vanilla_maps_dir=vdir,
                dpi=100,
            )
            self.assertEqual(len(res["rendered"]), len(picked))
            self.assertTrue((fig_out / "cases" / "cln2.png").is_file())
            self.assertTrue((fig_out / "vanilla_vs_bgsrm" / "cln2_vanilla_vs_bgsrm.png").is_file())
            self.assertTrue((fig_out / "forensic_contact_sheet.png").is_file())
            self.assertTrue((fig_out / "README_FOR_MY.md").is_file())

    def test_run_benchmark_infer_id_list_and_resume_forensic_guard(self):
        import types
        import torch
        import run_benchmark_infer as rbi

        rbi._ensure_src_on_path()
        import cfg
        from model.model import ADCDNet, ADCDNetWithBGSRM

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            ckpt_path = tmp / "bgsrm.pth"
            with mock.patch.object(cfg, "docres_ckpt_path", str(tmp / "missing_docres.pkl")), mock.patch.object(
                ADCDNet, "load_docres", lambda self: None
            ):
                m = ADCDNetWithBGSRM(srm_mode="bgsrm", sat_guard=True, sat_low=1.0, sat_high=254.5)
                torch.save(
                    {
                        "model": m.state_dict(),
                        "srm_mode": "bgsrm",
                        "srm_sat_guard": True,
                        "srm_sat_low": 1.0,
                        "srm_sat_high": 254.5,
                    },
                    ckpt_path,
                )

            img = np.full((32, 32, 3), 240, dtype=np.uint8)
            for name in ("s1", "s2", "s3"):
                _save_rgb(tmp / f"{name}.png", img)

            manifest = tmp / "m.csv"
            with manifest.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=pcc.FIELDNAMES)
                w.writeheader()
                for sid in ("s1", "s2", "s3"):
                    w.writerow(
                        {
                            "id": sid,
                            "source_id": sid,
                            "image": f"{sid}.png",
                            "mask": "",
                            "label": "0",
                            "dataset": "findit2_clean",
                            "subset": "pristine",
                            "split": "test",
                            "condition": "original",
                            "localization": "0",
                            "op": "unspecified",
                            "pair_id": "",
                            "control_for": "",
                            "control_id": f"original:full:{sid}",
                            "control_population": "full_receipt",
                            "ocr": "",
                            "qa_flag": "",
                        }
                    )

            out_dir = tmp / "out_maps"
            out_dir.mkdir()
            # Pre-seed s1.npy WITHOUT s1.npz; --resume + --export-forensic-maps MUST still export s1.npz!
            np.save(out_dir / "s1.npy", np.zeros((32, 32), dtype=np.float32))
            f_dir = tmp / "f_npz"
            id_list = tmp / "ids.txt"
            id_list.write_text("# comment\ns1\ns3\n", encoding="utf-8")

            args = types.SimpleNamespace(
                manifest=manifest,
                model_type="bgsrm",
                ckpt=ckpt_path,
                docres_ckpt=tmp / "missing_docres.pkl",
                qt_path=tmp / "missing_qt.pk",
                out_dir=out_dir,
                split="test",
                condition=None,
                dataset=None,
                id_list=id_list,
                max_size=512,
                dct_mode="reencode_qf100",
                ocr_mode="zeros",
                srm_mode=None,
                srm_trunc=None,
                srm_win=None,
                srm_hidden=16,
                srm_sat_guard=None,
                srm_sat_low=None,
                srm_sat_high=None,
                external_repo=None,
                adapter=None,
                export_forensic_maps=f_dir,
                forensic_max=0,
                device="cpu",
                amp=False,
                resume=True,
                limit=0,
            )
            with mock.patch.object(cfg, "docres_ckpt_path", str(tmp / "missing_docres.pkl")):
                meta = rbi.run_inference(args)

            self.assertEqual(meta["n_records"], 2)
            self.assertEqual(meta["skipped_existing"], 0)
            self.assertEqual(meta["forensic_maps_exported"], 2)
            self.assertTrue((out_dir / "s1.npy").is_file())
            self.assertTrue((out_dir / "s3.npy").is_file())
            self.assertFalse((out_dir / "s2.npy").exists())
            self.assertTrue((f_dir / "s1.npz").is_file())
            self.assertTrue((f_dir / "s3.npz").is_file())
            with np.load(f_dir / "s1.npz") as z:
                self.assertIn("prob", z)
                self.assertIn("pp_maps", z)
                self.assertIn("bg_dev", z)


if __name__ == "__main__":
    unittest.main()
