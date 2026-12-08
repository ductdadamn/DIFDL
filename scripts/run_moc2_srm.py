#!/usr/bin/env python3
"""Milestone 2 (Moc 2): ADCDNetWithBGSRM & Vanilla SRM Ablation (60/40 Multi-Generator).

Trains ADCDNetWithBGSRM (initialized from `weights/ADCDNet.pth` with zero-init SRM modulation)
under the exact same dataset, loss fixes (`LovaszLoss.movedim(1, -1)` & focal `.clamp_min(1)`),
and backbone hyperparameters as Milestone 1 so comparisons between:
  - Moc 1 (ADCD-Net baseline)
  - Moc 2a (--srm-mode vanilla : truncated SRM without background paper normalization)
  - Moc 2b (--srm-mode bgsrm   : BG-SRM with truncation + ocr_mask==0 paper noise normalization)
are strictly controlled and fair.

Usage examples:
  # 1. Pre-flight check (0 GPU memory used):
  python scripts/run_moc2_srm.py --check-only --srm-mode bgsrm

  # 2. Full Moc 2b (BG-SRM) on Server RTX 5060 Ti 16GB:
  TMPDIR=/dev/shm python scripts/run_moc2_srm.py --srm-mode bgsrm --gpus 0 --train-bs 8 --accum-step 4 --workers 6 --epochs 25

  # 3. Full Moc 2a (Vanilla SRM ablation) on Server RTX 5060 Ti 16GB:
  TMPDIR=/dev/shm python scripts/run_moc2_srm.py --srm-mode vanilla --gpus 0 --train-bs 8 --accum-step 4 --workers 6 --epochs 25
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import socket
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np


def parse_args():
    repo_root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description="Moc 2: ADCDNetWithBGSRM & Vanilla SRM Ablation (60/40)")
    ap.add_argument("--gpus", type=str, default="0", help="Comma-separated GPU IDs, e.g. '0' or '0,1'")
    ap.add_argument("--srm-mode", type=str, choices=["bgsrm", "vanilla"], default="bgsrm")
    ap.add_argument("--srm-lr", type=float, default=1e-4, help="Learning rate for srm_branch.* only")
    ap.add_argument("--srm-trunc", type=float, default=3.0, help="SRM clamping threshold in [0,255] luma units")
    ap.add_argument("--srm-win", type=int, default=9, help="Odd local window size for BG-SRM variance")
    ap.add_argument("--srm-sat-guard", action="store_true", help="Enable BG-SRM Saturation Guard (excludes clipped ink/paper)")
    ap.add_argument("--srm-sat-low", type=float, default=1.0, help="Lower luma saturation bound when --srm-sat-guard is set")
    ap.add_argument("--srm-sat-high", type=float, default=254.5, help="Upper luma saturation bound when --srm-sat-guard is set")
    ap.add_argument("--data-synth-root", type=Path, default=None, help="Path to data_synth/ (auto-detected if omitted)")
    ap.add_argument("--ocr-root", type=Path, default=None, help="Path to ocr_mask/ (auto-detected if omitted)")
    ap.add_argument("--tsroie-root", type=Path, default=None, help="Path to T-SROIE_test/ or data_synth/tsroie/")
    ap.add_argument("--doctamper-root", type=Path, default=repo_root / "doctamper_root")
    ap.add_argument("--ckpt", type=Path, default=repo_root / "weights" / "ADCDNet.pth")
    ap.add_argument("--docres-ckpt", type=Path, default=repo_root / "weights" / "docres.pkl")
    ap.add_argument("--out-dir", type=Path, default=None, help="Defaults to exp_out/moc2_{srm_mode}_6040")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--train-bs", type=int, default=8, help="Batch size per GPU (must be >= 2)")
    ap.add_argument("--accum-step", type=int, default=4, help="Gradient accumulation steps (bs*accum=32)")
    ap.add_argument("--val-bs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-5, help="Backbone + out_head learning rate (same as Moc 1)")
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--min-qf", type=int, default=65, help="Minimum JPEG quality factor from Epoch 1")
    ap.add_argument("--doctamper-per-epoch", type=int, default=1800)
    ap.add_argument("--doctamper-val-samples", type=int, default=100)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--print-freq", type=int, default=50)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--master-port", type=int, default=0)
    ap.add_argument("--check-only", action="store_true", help="Verify datasets, model params, and zero leakage only")
    ap.add_argument("--max-steps", type=int, default=0, help="Stop each epoch after N steps (for smoke test)")
    ap.add_argument("--val-limit", type=int, default=0, help="Cap receipt val samples per set (for smoke test)")
    ap.add_argument("--skip-epoch0-eval", action="store_true", help="Skip Epoch 0 zero-init baseline evaluation")
    args = ap.parse_args()
    if args.srm_mode == "vanilla" and args.srm_sat_guard:
        raise ValueError("--srm-sat-guard only applies to --srm-mode bgsrm (vanilla SRM does not compute bg_dev).")
    if args.out_dir is None:
        if args.srm_mode == "bgsrm" and args.srm_sat_guard:
            if args.srm_sat_low == 1.0 and args.srm_sat_high == 254.5:
                tag = "moc2_bgsrm_satguard_6040"
            else:
                tag = f"moc2_bgsrm_sat{int(round(args.srm_sat_high))}_6040"
        else:
            tag = f"moc2_{args.srm_mode}_6040"
        args.out_dir = repo_root / "exp_out" / tag
    return args


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def configure_src_paths(args):
    repo_root = Path(__file__).resolve().parents[1]
    src_dir = repo_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    import cfg

    cfg.root = str(args.doctamper_root)
    cfg.data_root = os.path.join(cfg.root, "DocTamperV1")
    cfg.ocr_root = os.path.join(cfg.root, "DocTamperData")
    cfg.qt_path = os.path.join(cfg.root, "exp_data", "qt_table.pk")
    cfg.jpeg_record_dir = os.path.join(cfg.root, "exp_data", "pks")
    cfg.docres_ckpt_path = str(args.docres_ckpt)
    cfg.ckpt = str(args.ckpt)
    return repo_root, cfg


def split_param_groups(model, backbone_lr: float, srm_lr: float):
    """Separate srm_branch.* trainable params (higher LR) from all pretrained ADCDNet params (Moc 1 LR)."""
    backbone_params, srm_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("srm_branch.", "module.srm_branch.")):
            srm_params.append(p)
        else:
            backbone_params.append(p)
    assert srm_params, "Expected non-empty srm_branch trainable parameters"
    return [
        {"params": backbone_params, "lr": backbone_lr, "name": "backbone"},
        {"params": srm_params, "lr": srm_lr, "name": "srm_branch"},
    ], backbone_params, srm_params


def preflight_check(args):
    repo_root, _ = configure_src_paths(args)

    import lmdb
    from ds_hybrid import collect_receipt_records, resolve_data_roots, verify_zero_leakage
    from model.model import ADCDNetWithBGSRM

    if args.train_bs < 2:
        raise ValueError(f"--train-bs must be >= 2 (BatchNorm1d in dct_align_head), got {args.train_bs}")

    data_synth_root, ocr_root, tsroie_root = resolve_data_roots(
        repo_root, args.data_synth_root, args.ocr_root, args.tsroie_root
    )
    dt_root = Path(args.doctamper_root)
    lmdb_train = dt_root / "DocTamperV1" / "DocTamperV1-TrainingSet"
    lmdb_test = dt_root / "DocTamperV1" / "DocTamperV1-TestingSet"
    qt_path = dt_root / "exp_data" / "qt_table.pk"

    for label, p in [
        ("ADCDNet.pth", Path(args.ckpt)),
        ("docres.pkl", Path(args.docres_ckpt)),
        ("DocTamperV1-TrainingSet", lmdb_train),
        ("DocTamperV1-TestingSet", lmdb_test),
        ("qt_table.pk", qt_path),
    ]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required {label}: {p}")

    train_records = collect_receipt_records("train", data_synth_root, ocr_root, tsroie_root)
    val_records = collect_receipt_records("val", data_synth_root, ocr_root, tsroie_root)
    leak_stats = verify_zero_leakage(train_records, val_records, data_synth_root / "splits")

    env = lmdb.open(str(lmdb_train), max_readers=8, readonly=True, lock=False, readahead=False, meminit=False)
    with env.begin(write=False) as txn:
        dt_total = int(txn.get(b"num-samples"))
    env.close()

    # Count parameters cleanly on CPU without keeping GPU memory allocated
    probe_model = ADCDNetWithBGSRM(
        srm_mode=args.srm_mode,
        trunc_threshold=args.srm_trunc,
        local_win=args.srm_win,
        sat_guard=args.srm_sat_guard,
        sat_low=args.srm_sat_low,
        sat_high=args.srm_sat_high,
    )
    _, backbone_params, srm_params = split_param_groups(probe_model, args.lr, args.srm_lr)
    n_backbone = sum(p.numel() for p in backbone_params)
    n_srm = sum(p.numel() for p in srm_params)
    del probe_model

    tr_cnt = Counter(r["source"] for r in train_records)
    va_cnt = Counter(r["source"] for r in val_records)
    dt_ep = min(args.doctamper_per_epoch, dt_total)
    total_ep = len(train_records) + dt_ep

    print("=" * 78)
    print(f"MOC 2 ({args.srm_mode.upper()}) PRE-FLIGHT CHECK PASSED")
    print(f"  data_synth_root     : {data_synth_root}")
    print(f"  ocr_root            : {ocr_root}")
    print(f"  tsroie_root         : {tsroie_root}")
    print(
        f"  Train per epoch     : {total_ep:,} (T-SROIE={tr_cnt['tsroie']}, LaMa={tr_cnt['lama']}, "
        f"SD-1.5={tr_cnt['sd15']}, DocTamper={dt_ep})"
    )
    print(
        f"  Val sets            : {len(val_records):,} receipt (T-SROIE={va_cnt['tsroie']}, "
        f"LaMa={va_cnt['lama']}, SD-1.5={va_cnt['sd15']}) + {args.doctamper_val_samples} DocTamper"
    )
    print(f"  Zero-leakage IDs    : {leak_stats}")
    print(f"  Model & Params      : total={n_backbone + n_srm:,} (pretrained={n_backbone:,}, srm_branch={n_srm:,})")
    print(
        f"  SRM config          : mode={args.srm_mode}, trunc=+/-{args.srm_trunc}, local_win={args.srm_win}, "
        f"sat_guard={args.srm_sat_guard}"
        + (f" [{args.srm_sat_low}, {args.srm_sat_high}]" if args.srm_sat_guard else "")
    )
    print(
        f"  Differential LR     : backbone/out_head={args.lr}, srm_branch={args.srm_lr}, "
        f"min_lr={args.min_lr}, wd={args.weight_decay}"
    )
    print(
        f"  Train schedule      : epochs={args.epochs}, bs={args.train_bs}, accum={args.accum_step}, "
        f"min_qf={args.min_qf}, workers={args.workers}, seed={args.seed}"
    )
    print(f"  Output directory    : {args.out_dir}")
    print("=" * 78)

    return data_synth_root, ocr_root, tsroie_root, train_records, val_records


def maybe_plot_curves(history_rows, out_png: Path, srm_mode: str):
    if not history_rows:
        return
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    ep = [int(r["epoch"]) for r in history_rows]
    tr_rows = [r for r in history_rows if int(r["epoch"]) > 0]
    ep_tr = [int(r["epoch"]) for r in tr_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), dpi=300)
    if ep_tr:
        ax1.plot(ep_tr, [float(r["loss_total"]) for r in tr_rows], "o-", lw=2.0, label="Total Loss")
        ax1.plot(ep_tr, [float(r["loss_ce"]) for r in tr_rows], "s--", lw=1.4, label="SoftCE (x3)")
        ax1.plot(ep_tr, [float(r["loss_iou"]) for r in tr_rows], "^--", lw=1.4, label="Lovasz IoU")
        ax1.plot(ep_tr, [float(r["loss_rec"]) for r in tr_rows], "d--", lw=1.4, label="Rec L1")
    ax1.set_title(f"Moc 2 ({srm_mode.upper()}): Training Losses (60/40)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    if ep_tr:
        ax1.legend(frameon=True, fontsize=9)

    ax2.plot(
        ep,
        [float(r["val_f1_receipt_mean"]) for r in history_rows],
        "o-",
        lw=2.4,
        color="#d62728",
        label="Receipt Mean Val F1",
    )
    ax2.plot(ep, [float(r["val_f1_tsroie"]) for r in history_rows], "s--", lw=1.4, label="T-SROIE Val")
    ax2.plot(ep, [float(r["val_f1_lama"]) for r in history_rows], "^--", lw=1.4, label="LaMa Val")
    ax2.plot(ep, [float(r["val_f1_sd15"]) for r in history_rows], "d--", lw=1.4, label="SD-1.5 Val")
    ax2.plot(
        ep,
        [float(r["val_f1_doctamper"]) for r in history_rows],
        ":o",
        lw=1.5,
        color="#555555",
        label="DocTamper Retention",
    )
    ax2.set_title(f"Moc 2 ({srm_mode.upper()}): Validation Pixel-F1")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Pixel-F1")
    ax2.grid(True, alpha=0.3)
    ax2.legend(frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(out_png, dpi=300)
    plt.close(fig)


def seed_everything(seed: int):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_main(
    rank: int,
    world_size: int,
    args,
    data_synth_root: Path,
    ocr_root: Path,
    tsroie_root: Path | None,
    train_records,
    val_records,
    master_port: int,
):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    cv2.setNumThreads(0)

    _, cfg = configure_src_paths(args)

    import torch
    import torch.distributed as dist
    from torch import nn
    from torch.amp import GradScaler, autocast
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.optim import AdamW
    from torch.optim.lr_scheduler import CosineAnnealingLR
    from torch.utils.data import DataLoader, DistributedSampler

    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        SummaryWriter = None
    from tqdm import tqdm

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    is_distributed = world_size > 1

    if is_distributed:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)

    seed_everything(args.seed + rank)

    cfg.gpus = args.gpus
    cfg.device_n = world_size
    cfg.mode = "train"
    cfg.train_bs = args.train_bs
    cfg.val_bs = args.val_bs
    cfg.accum_step = args.accum_step
    cfg.epochs = args.epochs
    cfg.lr = args.lr
    cfg.min_lr = args.min_lr
    cfg.weight_decay = args.weight_decay
    cfg.dl_workers = args.workers
    cfg.min_qf = 75  # DtdValDs reads official exp_data/pks/DocTamperV1-TestingSet_75.pk; train uses args.min_qf
    cfg.val_sample_n = args.doctamper_val_samples

    from ds import DtdValDs, pad_collate
    from ds_hybrid import HybridReceiptTrainDs, ReceiptValDs, build_qt_lookup
    from loss.lovasz_loss import LovaszLoss
    from loss.soft_ce_loss import SoftCrossEntropyLoss
    from model.model import ADCDNetWithBGSRM, enable_grad_checkpointing
    from utils import AverageMeter

    logging.basicConfig(
        level=logging.INFO if rank == 0 else logging.WARNING,
        format="%(levelname)s %(asctime)s] %(message)s",
        datefmt="%m-%d %H:%M:%S",
    )

    qt_lookup = build_qt_lookup(cfg.qt_path, min_qf=min(args.min_qf, 50))

    train_ds = HybridReceiptTrainDs(
        receipt_records=train_records,
        doctamper_root=Path(args.doctamper_root),
        qt_lookup=qt_lookup,
        doctamper_per_epoch=args.doctamper_per_epoch,
        min_qf=args.min_qf,
        img_size=cfg.img_size,
        seed=args.seed,
    )
    train_sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, drop_last=True)
        if is_distributed
        else None
    )
    train_dl = DataLoader(
        train_ds,
        batch_size=args.train_bs,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
    )

    val_dls = {}
    for src_name in ("tsroie", "lama", "sd15"):
        sub_recs = [r for r in val_records if r["source"] == src_name]
        v_ds = ReceiptValDs(sub_recs, qt_lookup=qt_lookup, val_max_size=cfg.val_max_size, limit=args.val_limit)
        v_sampler = (
            DistributedSampler(v_ds, num_replicas=world_size, rank=rank, shuffle=False)
            if is_distributed
            else None
        )
        val_dls[src_name] = DataLoader(
            v_ds,
            batch_size=args.val_bs,
            shuffle=False,
            sampler=v_sampler,
            num_workers=max(1, args.workers // 2) if args.workers > 0 else 0,
            pin_memory=True,
            collate_fn=pad_collate,
        )

    dt_val_ds = DtdValDs("TestingSet", is_sample=True)
    dt_val_sampler = (
        DistributedSampler(dt_val_ds, num_replicas=world_size, rank=rank, shuffle=False)
        if is_distributed
        else None
    )
    val_dls["doctamper"] = DataLoader(
        dt_val_ds,
        batch_size=args.val_bs,
        shuffle=False,
        sampler=dt_val_sampler,
        num_workers=max(1, args.workers // 2) if args.workers > 0 else 0,
        pin_memory=True,
        collate_fn=pad_collate,
    )

    raw_model = ADCDNetWithBGSRM(
        srm_mode=args.srm_mode,
        trunc_threshold=args.srm_trunc,
        local_win=args.srm_win,
        sat_guard=args.srm_sat_guard,
        sat_low=args.srm_sat_low,
        sat_high=args.srm_sat_high,
    )
    missing_srm, _ = raw_model.load_pretrained_adcdnet(str(args.ckpt))
    if rank == 0:
        logging.info(
            f"Loaded pretrained ADCDNet from {args.ckpt} | "
            f"Initialized {len(missing_srm)} SRM ({args.srm_mode}) tensors with zero-init modulation."
        )

    if not args.no_grad_ckpt:
        enable_grad_checkpointing(raw_model)
        if rank == 0:
            logging.info("Enabled Restormer activation checkpointing.")

    raw_model = raw_model.to(device)
    model = DDP(raw_model, device_ids=[rank], find_unused_parameters=True) if is_distributed else raw_model

    steps_in_epoch = len(train_dl) if args.max_steps <= 0 else min(len(train_dl), args.max_steps)
    opt_steps_per_epoch = max(1, math.ceil(steps_in_epoch / args.accum_step))
    total_opt_steps = max(1, opt_steps_per_epoch * args.epochs)

    param_groups, _, _ = split_param_groups(model, args.lr, args.srm_lr)
    optimizer = AdamW(param_groups, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_opt_steps, eta_min=args.min_lr)
    scaler = GradScaler("cuda")

    loc_ce = SoftCrossEntropyLoss(smooth_factor=0.1, reduction="mean", ignore_index=None)
    loc_lovasz = LovaszLoss(mode="multiclass", per_image=True)
    rec_l1 = nn.L1Loss()
    align_ce = nn.CrossEntropyLoss()
    eps = 1e-8

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "ckpt"
    tb_dir = out_dir / "tb_log"
    csv_path = out_dir / "metrics_epoch.csv"
    plot_tag = f"{args.srm_mode}_satguard" if (args.srm_mode == "bgsrm" and args.srm_sat_guard) else args.srm_mode
    png_path = out_dir / f"moc2_{plot_tag}_curves.png"

    tb_writer = None
    if rank == 0:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        if SummaryWriter is not None:
            tb_dir.mkdir(parents=True, exist_ok=True)
            tb_writer = SummaryWriter(str(tb_dir))
        cfg_dump = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        (out_dir / "run_config.json").write_text(json.dumps(cfg_dump, indent=2), encoding="utf-8")

    start_epoch = 1
    global_step = 0
    best_f1 = -1.0
    history_rows = []

    latest_ckpt = ckpt_dir / "latest.pth"
    if not args.no_resume and latest_ckpt.exists():
        cp = torch.load(latest_ckpt, map_location="cpu", weights_only=False)
        target_mod = model.module if is_distributed else model
        target_mod.load_state_dict(cp["model"], strict=True)
        optimizer.load_state_dict(cp["optimizer"])
        scheduler.load_state_dict(cp["scheduler"])
        scheduler.T_max = total_opt_steps
        scaler.load_state_dict(cp["scaler"])
        start_epoch = int(cp["epoch"]) + 1
        global_step = int(cp["global_step"])
        best_f1 = float(cp.get("best_f1", -1.0))
        if rank == 0 and csv_path.exists():
            with open(csv_path, newline="", encoding="utf-8") as f:
                history_rows = list(csv.DictReader(f))
        if rank == 0:
            logging.info(f"Resumed from {latest_ckpt} at epoch {start_epoch} (best_receipt_f1={best_f1:.4f})")

    @torch.no_grad()
    def compute_f1_iou(logit, y):
        pred = logit.argmax(1)
        y_ = y.squeeze(1)
        matched = (pred * y_).sum((1, 2)).float()
        pred_sum = pred.sum((1, 2)).float()
        y_sum = y_.sum((1, 2)).float()
        p = (matched / (pred_sum + eps)).mean().item()
        r = (matched / (y_sum + eps)).mean().item()
        f1 = 2 * p * r / (p + r + eps)
        union = pred_sum + y_sum - matched
        iou = (matched / (union + eps)).mean().item()
        return f1, iou

    @torch.no_grad()
    def evaluate():
        torch.cuda.empty_cache()
        model.eval()
        scores = {}
        for val_name, dl in val_dls.items():
            sum_f1 = torch.zeros(1, device=device)
            sum_iou = torch.zeros(1, device=device)
            num_images = torch.zeros(1, device=device)
            for items in dl:
                img = items[0].to(device, non_blocking=True)
                dct = items[1].to(device, non_blocking=True)
                qt = items[2].to(device, non_blocking=True)
                mask = items[3].to(device, non_blocking=True)
                ocr_mask = items[4].to(device, non_blocking=True)
                img_names = items[5]
                sizes = items[6]

                with autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(img, dct, qt, mask, ocr_mask, is_train=False)[0]

                for logit, each_y, (h, w), name in zip(logits, mask, sizes, img_names):
                    if name != "padding":
                        crop_logit = logit[..., :h, :w].unsqueeze(0)
                        crop_y = each_y[..., :h, :w].unsqueeze(0)
                        f1_v, iou_v = compute_f1_iou(crop_logit, crop_y)
                        sum_f1 += f1_v
                        sum_iou += iou_v
                        num_images += 1.0

            if is_distributed:
                dist.all_reduce(sum_f1, op=dist.ReduceOp.SUM)
                dist.all_reduce(sum_iou, op=dist.ReduceOp.SUM)
                dist.all_reduce(num_images, op=dist.ReduceOp.SUM)
            denom = max(1.0, num_images.item())
            scores[f"f1_{val_name}"] = sum_f1.item() / denom
            scores[f"iou_{val_name}"] = sum_iou.item() / denom

        model.train()
        scores["f1_receipt_mean"] = float(np.mean([scores["f1_tsroie"], scores["f1_lama"], scores["f1_sd15"]]))
        scores["iou_receipt_mean"] = float(np.mean([scores["iou_tsroie"], scores["iou_lama"], scores["iou_sd15"]]))
        return scores

    def log_and_record_epoch(
        epoch_num: int, meters, val_scores: dict, ep_sec: float, backbone_lr: float, srm_lr: float
    ):
        nonlocal best_f1, history_rows
        if rank != 0:
            return
        target_mod = model.module if is_distributed else model
        srm_scale_abs, srm_bias_abs = target_mod.srm_branch.modulation_stats()
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        logging.info(
            f"[Epoch {epoch_num:02d}/{args.epochs:02d}] {ep_sec/60:.1f}m | PeakVRAM={peak_gb:.2f}GB | "
            f"Loss={meters['total'].avg:.4f} (CE={meters['ce'].avg:.4f}, IoU={meters['iou'].avg:.4f}) | "
            f"SRM(|w_s|={srm_scale_abs:.4e}, |w_b|={srm_bias_abs:.4e}) | "
            f"Receipt Mean F1={val_scores['f1_receipt_mean']:.4f} "
            f"(T-SROIE={val_scores['f1_tsroie']:.4f}, LaMa={val_scores['f1_lama']:.4f}, "
            f"SD15={val_scores['f1_sd15']:.4f}) | DocTamper={val_scores['f1_doctamper']:.4f}"
        )

        if tb_writer is not None:
            if epoch_num > 0:
                for k, m in meters.items():
                    tb_writer.add_scalar(f"epoch_losses/{k}", m.avg, epoch_num)
            for k, v in val_scores.items():
                tb_writer.add_scalar(f"val/{k}", v, epoch_num)
            tb_writer.add_scalar("srm/scale_weight_abs", srm_scale_abs, epoch_num)
            tb_writer.add_scalar("srm/bias_weight_abs", srm_bias_abs, epoch_num)
            tb_writer.flush()

        row = {
            "epoch": epoch_num,
            "global_step": global_step,
            "lr": f"{backbone_lr:.6e}",
            "srm_lr": f"{srm_lr:.6e}",
            "min_qf": args.min_qf,
            "loss_total": f"{meters['total'].avg:.6f}",
            "loss_ce": f"{meters['ce'].avg:.6f}",
            "loss_iou": f"{meters['iou'].avg:.6f}",
            "loss_rec": f"{meters['rec'].avg:.6f}",
            "loss_align": f"{meters['align_ce'].avg:.6f}",
            "loss_focal": f"{meters['focal'].avg:.6f}",
            "loss_norm": f"{meters['norm'].avg:.6f}",
            "train_f1": f"{meters['train_f1'].avg:.6f}",
            "srm_scale_abs": f"{srm_scale_abs:.6e}",
            "srm_bias_abs": f"{srm_bias_abs:.6e}",
            "val_f1_tsroie": f"{val_scores['f1_tsroie']:.6f}",
            "val_iou_tsroie": f"{val_scores['iou_tsroie']:.6f}",
            "val_f1_lama": f"{val_scores['f1_lama']:.6f}",
            "val_iou_lama": f"{val_scores['iou_lama']:.6f}",
            "val_f1_sd15": f"{val_scores['f1_sd15']:.6f}",
            "val_iou_sd15": f"{val_scores['iou_sd15']:.6f}",
            "val_f1_receipt_mean": f"{val_scores['f1_receipt_mean']:.6f}",
            "val_iou_receipt_mean": f"{val_scores['iou_receipt_mean']:.6f}",
            "val_f1_doctamper": f"{val_scores['f1_doctamper']:.6f}",
            "val_iou_doctamper": f"{val_scores['iou_doctamper']:.6f}",
            "epoch_sec": f"{ep_sec:.1f}",
            "peak_vram_gb": f"{peak_gb:.2f}",
        }
        history_rows = [r for r in history_rows if int(r["epoch"]) != epoch_num]
        history_rows.append(row)
        history_rows.sort(key=lambda r: int(r["epoch"]))

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(history_rows)

        maybe_plot_curves(history_rows, png_path, plot_tag)

        if epoch_num > 0:
            is_best = val_scores["f1_receipt_mean"] > best_f1
            if is_best:
                best_f1 = val_scores["f1_receipt_mean"]
            payload = {
                "epoch": epoch_num,
                "global_step": global_step,
                "best_f1": best_f1,
                "srm_mode": args.srm_mode,
                "srm_trunc": args.srm_trunc,
                "srm_win": args.srm_win,
                "srm_lr": args.srm_lr,
                "srm_sat_guard": args.srm_sat_guard,
                "srm_sat_low": args.srm_sat_low,
                "srm_sat_high": args.srm_sat_high,
                "val_scores": val_scores,
                "model": target_mod.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
            }
            torch.save(payload, latest_ckpt)
            if is_best:
                torch.save(payload, ckpt_dir / "best.pth")
                logging.info(f"  -> Saved new best checkpoint (Receipt Mean Val F1 = {best_f1:.4f})")

    if start_epoch == 1 and not args.skip_epoch0_eval:
        t0 = time.time()
        z_scores = evaluate()
        empty_meters = defaultdict(AverageMeter)
        log_and_record_epoch(0, empty_meters, z_scores, time.time() - t0, args.lr, args.srm_lr)

    if rank == 0:
        logging.info(
            f"Starting Moc 2 ({args.srm_mode.upper()}): epochs {start_epoch}..{args.epochs}, "
            f"steps/epoch={steps_in_epoch}, world_size={world_size}"
        )

    optimizer.zero_grad(set_to_none=True)

    for epoch in range(start_epoch, args.epochs + 1):
        ep_t0 = time.time()
        train_ds.set_epoch(epoch)
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)

        meters = defaultdict(AverageMeter)
        pbar = tqdm(
            train_dl, total=steps_in_epoch, desc=f"Ep {epoch:02d}/{args.epochs:02d} [{args.srm_mode}]", disable=(rank != 0)
        )

        for step_in_ep, items in enumerate(pbar, start=1):
            if args.max_steps > 0 and step_in_ep > args.max_steps:
                break
            global_step += 1
            img = items["img"].to(device, non_blocking=True)
            dct = items["dct"].to(device, non_blocking=True)
            qt = items["qt"].to(device, non_blocking=True)
            mask = items["mask"].to(device, non_blocking=True)
            ocr_mask = items["ocr_mask"].to(device, non_blocking=True)
            is_align = items["is_align"].to(device, non_blocking=True)

            with autocast(device_type="cuda", dtype=torch.float16):
                logits, norm_feats, align_logits, rec_items, focal_losses = model(
                    img, dct, qt, mask, ocr_mask, is_train=True
                )
                rec, norm_dct = rec_items
                rec_loss = cfg.rec_w * (rec_l1(rec[:, :3], img) + rec_l1(rec[:, -1], norm_dct))
                norm_loss = cfg.norm_w * torch.stack([ft.norm(dim=1).mean() for ft in norm_feats]).mean()
                align_loss = align_ce(align_logits, is_align.long())
                focal_terms = [cfg.focal_w * (fl.sum() / (fl != 0).sum().clamp_min(1)) for fl in focal_losses]
                focal_loss = torch.stack(focal_terms).sum()
                ce_loss = cfg.ce_w * loc_ce(logits.float(), mask)
                iou_loss = loc_lovasz(logits.float(), mask)
                total_loss = ce_loss + iou_loss + rec_loss + align_loss + focal_loss + norm_loss

            scaler.scale(total_loss / args.accum_step).backward()

            if step_in_ep % args.accum_step == 0 or step_in_ep == steps_in_epoch:
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scaler.get_scale() >= old_scale:
                    scheduler.step()

            with torch.no_grad():
                tr_f1, _ = compute_f1_iou(logits.detach(), mask)
                align_acc = (align_logits.detach().argmax(1) == is_align).float().mean().item()

            stat_dict = {
                "total": total_loss.item(),
                "ce": ce_loss.item(),
                "iou": iou_loss.item(),
                "rec": rec_loss.item(),
                "align_ce": align_loss.item(),
                "focal": focal_loss.item(),
                "norm": norm_loss.item(),
                "train_f1": tr_f1,
                "align_acc": align_acc,
            }
            for k, v in stat_dict.items():
                t_v = torch.tensor(v, device=device)
                if is_distributed:
                    dist.reduce(t_v, dst=0, op=dist.ReduceOp.SUM)
                if rank == 0:
                    meters[k].update(t_v.item() / world_size)

            if rank == 0 and (global_step % args.print_freq == 0 or step_in_ep == steps_in_epoch):
                cur_lr = optimizer.param_groups[0]["lr"]
                cur_srm_lr = optimizer.param_groups[1]["lr"]
                pbar.set_postfix(
                    loss=f"{meters['total'].avg:.3f}",
                    iou=f"{meters['iou'].avg:.3f}",
                    f1=f"{meters['train_f1'].avg:.3f}",
                    srm_lr=f"{cur_srm_lr:.1e}",
                )
                if tb_writer is not None:
                    for k, m in meters.items():
                        tb_writer.add_scalar(f"step_losses/{k}", m.val, global_step)
                    tb_writer.add_scalar("step_losses/lr_backbone", cur_lr, global_step)
                    tb_writer.add_scalar("step_losses/lr_srm", cur_srm_lr, global_step)

        del img, dct, qt, mask, ocr_mask, logits, norm_feats, align_logits, rec_items, focal_losses
        val_scores = evaluate()
        torch.cuda.empty_cache()
        log_and_record_epoch(
            epoch,
            meters,
            val_scores,
            time.time() - ep_t0,
            optimizer.param_groups[0]["lr"],
            optimizer.param_groups[1]["lr"],
        )

    if rank == 0 and tb_writer is not None:
        tb_writer.close()
        logging.info(f"Moc 2 ({args.srm_mode.upper()}) finished! Best Receipt Mean Val F1 = {best_f1:.4f}")

    if is_distributed:
        dist.destroy_process_group()


def main():
    args = parse_args()
    data_synth_root, ocr_root, tsroie_root, train_records, val_records = preflight_check(args)
    if args.check_only:
        return

    gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    world_size = len(gpu_list)
    master_port = args.master_port if args.master_port > 0 else find_free_port()

    if world_size == 1:
        worker_main(
            0, 1, args, data_synth_root, ocr_root, tsroie_root, train_records, val_records, master_port
        )
    else:
        import torch.multiprocessing as mp

        mp.spawn(
            worker_main,
            args=(world_size, args, data_synth_root, ocr_root, tsroie_root, train_records, val_records, master_port),
            nprocs=world_size,
            join=True,
        )


if __name__ == "__main__":
    main()
