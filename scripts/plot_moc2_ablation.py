"""Generate 300 DPI 4-panel 5-way ablation comparison chart for Milestone 2.

Compares Milestone 1 (Baseline) vs. Milestone 2a (Vanilla SRM), 2b (BG-SRM v1),
2c (BG-SRM + SatGuard 1.0/254.5), and 2d (BG-SRM + SatGuard 2.0/253.0)
using pure Pillow + NumPy with 2x supersampling (no matplotlib dependency).
Writes results_moc2/moc2_ablation_report.png by default.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MOC1 = ROOT / "results_moc1" / "metrics_epoch.csv"
DEFAULT_VANILLA = ROOT / "results_moc2" / "vanilla" / "metrics_epoch.csv"
DEFAULT_BGSRM = ROOT / "results_moc2" / "bgsrm" / "metrics_epoch.csv"
DEFAULT_SATGUARD = ROOT / "results_moc2" / "satguard" / "metrics_epoch.csv"
DEFAULT_SAT253 = ROOT / "results_moc2" / "sat253" / "metrics_epoch.csv"
DEFAULT_OUT = ROOT / "results_moc2" / "moc2_ablation_report.png"

FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# 2x supersampled canvas -> resized cleanly to 1800x1200 @ 300 DPI
S = 2
W, H = 1800 * S, 1200 * S


def load_metrics(csv_path: Path):
    """Load CSV columns as float64 numpy arrays."""
    cols = {}
    with open(csv_path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for name in reader.fieldnames:
            cols[name] = []
        for row in reader:
            for name in reader.fieldnames:
                cols[name].append(float(row[name]))
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def draw_dashed_line(draw: ImageDraw.ImageDraw, p0, p1, fill, width, dash=14, gap=10):
    x0, y0 = p0
    x1, y1 = p1
    dx, dy = x1 - x0, y1 - y0
    dist = float(np.hypot(dx, dy))
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(pos + dash, dist)
        draw.line(
            [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * end, y0 + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


def draw_polyline(draw: ImageDraw.ImageDraw, pts, fill, width, style="solid"):
    for i in range(len(pts) - 1):
        if style == "solid":
            draw.line([pts[i], pts[i + 1]], fill=fill, width=width)
        elif style == "dashed":
            draw_dashed_line(draw, pts[i], pts[i + 1], fill, width, dash=18, gap=12)
        elif style == "dotted":
            draw_dashed_line(draw, pts[i], pts[i + 1], fill, width, dash=6, gap=10)


def draw_marker(draw: ImageDraw.ImageDraw, x, y, shape, fill, r=8):
    if shape == "o":
        draw.ellipse([x - r, y - r, x + r, y + r], fill=fill, outline=(255, 255, 255), width=2)
    elif shape == "s":
        draw.rectangle([x - r, y - r, x + r, y + r], fill=fill, outline=(255, 255, 255), width=2)
    elif shape == "^":
        pts = [(x, y - r - 2), (x - r - 1, y + r), (x + r + 1, y + r)]
        draw.polygon(pts, fill=fill, outline=(255, 255, 255))
    elif shape == "d":
        pts = [(x, y - r - 2), (x + r + 1, y), (x, y + r + 2), (x - r - 1, y)]
        draw.polygon(pts, fill=fill, outline=(255, 255, 255))


def draw_text_centered(draw: ImageDraw.ImageDraw, x, y, text, font, fill=(30, 30, 30)):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x - tw / 2 - bbox[0], y - th / 2 - bbox[1]), text, font=font, fill=fill)


def draw_text_right(draw: ImageDraw.ImageDraw, x, y, text, font, fill=(50, 50, 50)):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((x - tw - bbox[0], y - th / 2 - bbox[1]), text, font=font, fill=fill)


def draw_text_left(draw: ImageDraw.ImageDraw, x, y, text, font, fill=(50, 50, 50)):
    bbox = draw.textbbox((0, 0), text, font=font)
    th = bbox[3] - bbox[1]
    draw.text((x - bbox[0], y - th / 2 - bbox[1]), text, font=font, fill=fill)


def draw_rotated_text(canvas: Image.Image, cx, cy, text, font, fill=(30, 30, 30), angle=90):
    dummy = Image.new("RGBA", (10, 10))
    d = ImageDraw.Draw(dummy)
    bbox = d.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0] + 16, bbox[3] - bbox[1] + 16
    txt_img = Image.new("RGBA", (tw, th), (255, 255, 255, 0))
    td = ImageDraw.Draw(txt_img)
    td.text((8 - bbox[0], 8 - bbox[1]), text, font=font, fill=(*fill, 255))
    rot = txt_img.rotate(angle, expand=True, resample=Image.Resampling.BICUBIC)
    px = int(cx - rot.width / 2)
    py = int(cy - rot.height / 2)
    canvas.paste(rot, (px, py), rot)


def map_pts(xs, ys, box, x_lim, y_lim):
    x0, y0, x1, y1 = box
    xmin, xmax = x_lim
    ymin, ymax = y_lim
    pts = []
    for xv, yv in zip(xs, ys):
        px = x0 + (xv - xmin) / (xmax - xmin) * (x1 - x0)
        py = y1 - (yv - ymin) / (ymax - ymin) * (y1 - y0)
        pts.append((px, py))
    return pts


def draw_axes(
    canvas,
    draw,
    box,
    title,
    x_label,
    y_label,
    x_lim,
    y_lim,
    x_ticks,
    y_ticks,
    y_fmt,
    fonts,
    x_tick_labels=None,
    y_label_color=(30, 30, 30),
    left_label_offset=125,
):
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(252, 253, 255), outline=(140, 145, 155), width=3)

    for idx, xv in enumerate(x_ticks):
        px = x0 + (xv - x_lim[0]) / (x_lim[1] - x_lim[0]) * (x1 - x0)
        draw.line([(px, y0), (px, y1)], fill=(230, 234, 240), width=2)
        draw.line([(px, y1), (px, y1 + 10)], fill=(90, 95, 105), width=3)
        lbl = x_tick_labels[idx] if x_tick_labels is not None else f"{int(xv)}"
        draw_text_centered(draw, px, y1 + 32, lbl, fonts["tick"], fill=(55, 60, 70))

    for yv in y_ticks:
        py = y1 - (yv - y_lim[0]) / (y_lim[1] - y_lim[0]) * (y1 - y0)
        draw.line([(x0, py), (x1, py)], fill=(230, 234, 240), width=2)
        draw.line([(x0 - 10, py), (x0, py)], fill=(90, 95, 105), width=3)
        draw_text_right(draw, x0 - 18, py, y_fmt(yv), fonts["tick"], fill=y_label_color)

    draw.rectangle([x0, y0, x1, y1], outline=(70, 75, 85), width=3)
    draw_text_centered(draw, (x0 + x1) / 2, y0 - 38, title, fonts["panel_title"], fill=(20, 25, 35))
    draw_text_centered(draw, (x0 + x1) / 2, y1 + 78, x_label, fonts["axis"], fill=(40, 45, 55))
    draw_rotated_text(
        canvas, x0 - left_label_offset, (y0 + y1) / 2, y_label, fonts["axis"], fill=y_label_color, angle=90
    )


def draw_legend(draw, anchor, items, fonts, loc="br", is_bar=False):
    line_h = 38
    pad_x, pad_y = 18, 12
    max_tw = 0
    for lbl, *_ in items:
        bb = draw.textbbox((0, 0), lbl, font=fonts["legend"])
        max_tw = max(max_tw, bb[2] - bb[0])
    swatch_w = 38 if is_bar else 52
    box_w = pad_x * 2 + swatch_w + 16 + max_tw
    box_h = pad_y * 2 + len(items) * line_h - 6

    ax, ay = anchor
    if loc == "br":
        lx0, ly0 = ax - box_w, ay - box_h
    elif loc == "tr":
        lx0, ly0 = ax - box_w, ay
    elif loc == "bl":
        lx0, ly0 = ax, ay - box_h
    else:
        lx0, ly0 = ax, ay
    lx1, ly1 = lx0 + box_w, ly0 + box_h

    draw.rounded_rectangle(
        [lx0, ly0, lx1, ly1],
        radius=14,
        fill=(255, 255, 255),
        outline=(180, 185, 195),
        width=2,
    )
    for idx, (lbl, color, style, shape, lw) in enumerate(items):
        cy = ly0 + pad_y + idx * line_h + 13
        sx0, sx1 = lx0 + pad_x, lx0 + pad_x + swatch_w
        if is_bar:
            draw.rectangle([sx0, cy - 10, sx1, cy + 10], fill=color, outline=(60, 65, 75), width=2)
        else:
            draw_polyline(draw, [(sx0, cy), (sx1, cy)], fill=color, width=lw, style=style)
            if shape:
                draw_marker(draw, (sx0 + sx1) / 2, cy, shape, color, r=6)
        draw_text_left(draw, sx1 + 14, cy, lbl, fonts["legend"], fill=(30, 35, 45))


def draw_callout(draw, xy, box_xy, text, font, border_col, text_col, bg_col=(255, 252, 240)):
    tx, ty = xy
    bx, by = box_xy
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = 16, 11
    rx0, ry0 = bx, by
    rx1, ry1 = bx + tw + 2 * px, by + th + 2 * py
    cx = min(max(tx, rx0 + 20), rx1 - 20)
    cy = ry1 if ty > ry1 else ry0
    draw.line([(tx, ty), (cx, cy)], fill=border_col, width=3)
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=10, fill=bg_col, outline=border_col, width=3)
    draw_text_left(draw, rx0 + px, (ry0 + ry1) / 2, text, font, fill=text_col)


def plot_ablation(
    moc1_csv: Path,
    vanilla_csv: Path,
    bgsrm_csv: Path,
    satguard_csv: Path,
    sat253_csv: Path,
    out_path: Path,
):
    m1 = load_metrics(moc1_csv)
    mv = load_metrics(vanilla_csv)
    mb = load_metrics(bgsrm_csv)
    msg = load_metrics(satguard_csv)
    ms2 = load_metrics(sat253_csv)

    ep = mb["epoch"]
    tr_mask = ep >= 1
    ep_tr = ep[tr_mask]

    fonts = {
        "banner": ImageFont.truetype(FONT_BOLD_PATH, 42),
        "subbanner": ImageFont.truetype(FONT_REG_PATH, 27),
        "panel_title": ImageFont.truetype(FONT_BOLD_PATH, 31),
        "axis": ImageFont.truetype(FONT_BOLD_PATH, 25),
        "tick": ImageFont.truetype(FONT_REG_PATH, 22),
        "legend": ImageFont.truetype(FONT_REG_PATH, 20),
        "annot": ImageFont.truetype(FONT_BOLD_PATH, 20),
        "bar_val": ImageFont.truetype(FONT_BOLD_PATH, 17),
    }

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    draw_text_centered(
        draw,
        W / 2,
        52,
        "Milestone 2 Ablation: Moc 1 vs. Vanilla SRM vs. BG-SRM & Saturation Guard",
        fonts["banner"],
        fill=(15, 23, 42),
    )
    draw_text_centered(
        draw,
        W / 2,
        104,
        "Same 60/40 Multi-Generator Data (4,298/ep), 25 Epochs, Seed=42 | RTX 5060 Ti 16GB (Peak 6.66-6.67 GB)",
        fonts["subbanner"],
        fill=(71, 85, 105),
    )

    left_x0, left_x1 = 195, 1615
    right_x0, right_x1 = 1995, 3415
    top_y0, top_y1 = 220, 1140
    bot_y0, bot_y1 = 1360, 2280

    c_blue = (31, 119, 180)
    c_orange = (230, 115, 0)
    c_red = (214, 39, 40)
    c_teal = (0, 145, 140)
    c_purple = (128, 70, 175)
    c_gray = (100, 110, 125)

    b1 = int(np.argmax(m1["val_f1_receipt_mean"]))
    bv = int(np.argmax(mv["val_f1_receipt_mean"]))
    bb = int(np.argmax(mb["val_f1_receipt_mean"]))
    bsg = int(np.argmax(msg["val_f1_receipt_mean"]))
    bs2 = int(np.argmax(ms2["val_f1_receipt_mean"]))

    # -------------------- Panel (a): Receipt Mean Val Pixel-F1 (Zoomed Ep 1-25) --------------------
    box_a = (left_x0, top_y0, left_x1, top_y1)
    x_lim_a = (0.5, 25.5)
    y_lim_a = (0.76, 0.948)
    draw_axes(
        canvas,
        draw,
        box_a,
        "(a) Receipt Mean Val Pixel-F1 (Ep 1-25, Zoomed)",
        "Epoch",
        "Receipt Mean Pixel-F1",
        x_lim_a,
        y_lim_a,
        [1, 5, 10, 15, 20, 25],
        [0.78, 0.82, 0.86, 0.90, 0.94],
        lambda v: f"{v:.2f}",
        fonts,
    )
    series_a = [
        (f"Moc 1 Baseline ({m1['val_f1_receipt_mean'][b1]:.4f} @ Ep {int(ep[b1])})", m1["val_f1_receipt_mean"][tr_mask], c_blue, "dashed", "s", 4),
        (f"Moc 2a Vanilla SRM ({mv['val_f1_receipt_mean'][bv]:.4f} @ Ep {int(ep[bv])})", mv["val_f1_receipt_mean"][tr_mask], c_orange, "dashed", "^", 4),
        (f"Moc 2b BG-SRM v1 ({mb['val_f1_receipt_mean'][bb]:.4f} @ Ep {int(ep[bb])})", mb["val_f1_receipt_mean"][tr_mask], c_red, "solid", "o", 6),
        (f"Moc 2c BG-SRM Sat 1/254.5 ({msg['val_f1_receipt_mean'][bsg]:.4f} @ Ep {int(ep[bsg])})", msg["val_f1_receipt_mean"][tr_mask], c_teal, "solid", "d", 5),
        (f"Moc 2d BG-SRM Sat 2/253.0 ({ms2['val_f1_receipt_mean'][bs2]:.4f} @ Ep {int(ep[bs2])})", ms2["val_f1_receipt_mean"][tr_mask], c_purple, "dotted", "o", 4),
    ]
    for _, yv, col, st, sh, lw in series_a:
        pts = map_pts(ep_tr, yv, box_a, x_lim_a, y_lim_a)
        draw_polyline(draw, pts, col, lw, st)
        for p in pts:
            draw_marker(draw, p[0], p[1], sh, col, r=6 if col in (c_red, c_teal) else 4)

    best_pt_a = map_pts([ep[bb]], [mb["val_f1_receipt_mean"][bb]], box_a, x_lim_a, y_lim_a)[0]
    draw_callout(
        draw,
        best_pt_a,
        (best_pt_a[0] - 680, best_pt_a[1] + 150),
        f"BG-SRM v1: {mb['val_f1_receipt_mean'][bb]:.4f} | Sat 1/254.5: {msg['val_f1_receipt_mean'][bsg]:.4f}",
        fonts["annot"],
        c_red,
        (165, 20, 25),
        bg_col=(255, 245, 245),
    )
    draw_text_left(
        draw,
        left_x0 + 115,
        top_y1 - 36,
        "Ep 0 Zero-shot: 0.3327 (bit-exact across all 5)",
        fonts["annot"],
        fill=(71, 85, 105),
    )
    draw_legend(
        draw,
        (left_x1 - 22, top_y1 - 22),
        [(lbl, col, st, sh, lw) for lbl, _, col, st, sh, lw in series_a],
        fonts,
        loc="br",
    )

    # -------------------- Panel (b): DocTamper Retention Val F1 --------------------
    box_b = (right_x0, top_y0, right_x1, top_y1)
    x_lim_b = (-0.5, 25.5)
    y_lim_b = (0.742, 0.790)
    draw_axes(
        canvas,
        draw,
        box_b,
        "(b) DocTamper Retention Val F1 (Anti-Forgetting)",
        "Epoch",
        "DocTamper Pixel-F1",
        x_lim_b,
        y_lim_b,
        [0, 5, 10, 15, 20, 25],
        [0.750, 0.760, 0.770, 0.780, 0.790],
        lambda v: f"{v:.3f}",
        fonts,
        left_label_offset=135,
    )
    zs_pts = map_pts([-0.5, 25.5], [0.7800, 0.7800], box_b, x_lim_b, y_lim_b)
    draw_polyline(draw, zs_pts, c_gray, 3, "dashed")
    draw_text_left(
        draw,
        right_x0 + 28,
        zs_pts[0][1] - 26,
        "Zero-shot Ep 0 reference (0.7800)",
        fonts["annot"],
        fill=(71, 85, 105),
    )

    series_b = [
        (f"Moc 1 ({m1['val_f1_doctamper'][b1]:.4f} @ Ep {int(ep[b1])})", m1["val_f1_doctamper"], c_blue, "dashed", "s", 4),
        (f"Vanilla SRM ({mv['val_f1_doctamper'][bv]:.4f} @ Ep {int(ep[bv])})", mv["val_f1_doctamper"], c_orange, "dashed", "^", 4),
        (f"BG-SRM v1 ({mb['val_f1_doctamper'][bb]:.4f} @ Ep {int(ep[bb])})", mb["val_f1_doctamper"], c_red, "solid", "o", 6),
        (f"BG-SRM Sat 1/254.5 ({msg['val_f1_doctamper'][bsg]:.4f} @ Ep {int(ep[bsg])})", msg["val_f1_doctamper"], c_teal, "solid", "d", 5),
        (f"BG-SRM Sat 2/253.0 ({ms2['val_f1_doctamper'][bs2]:.4f}, -0.38% vs Ep 0)", ms2["val_f1_doctamper"], c_purple, "dotted", "o", 5),
    ]
    for _, yv, col, st, sh, lw in series_b:
        pts = map_pts(ep, yv, box_b, x_lim_b, y_lim_b)
        draw_polyline(draw, pts, col, lw, st)
        for p in pts:
            draw_marker(draw, p[0], p[1], sh, col, r=6 if col in (c_red, c_purple) else 4)

    best_dt_pt = map_pts([ep[bs2]], [ms2["val_f1_doctamper"][bs2]], box_b, x_lim_b, y_lim_b)[0]
    draw_callout(
        draw,
        best_dt_pt,
        (right_x1 - 660, top_y0 + 34),
        f"Sat 2/253: {ms2['val_f1_doctamper'][bs2]:.4f} | BG-SRM v1: {mb['val_f1_doctamper'][bb]:.4f}",
        fonts["annot"],
        c_purple,
        (85, 35, 130),
        bg_col=(248, 245, 255),
    )
    draw_legend(
        draw,
        (right_x1 - 22, top_y1 - 22),
        [(lbl, col, st, sh, lw) for lbl, _, col, st, sh, lw in series_b],
        fonts,
        loc="br",
    )

    # -------------------- Panel (c): Best-Checkpoint Val F1 Breakdown (5 Models) --------------------
    box_c = (left_x0, bot_y0, left_x1, bot_y1)
    x_lim_c = (-0.6, 4.6)
    y_lim_c = (0.72, 1.02)
    subsets = [
        ("T-SROIE", "val_f1_tsroie"),
        ("LaMa", "val_f1_lama"),
        ("SD-1.5", "val_f1_sd15"),
        ("Receipt Mean", "val_f1_receipt_mean"),
        ("DocTamper", "val_f1_doctamper"),
    ]
    draw_axes(
        canvas,
        draw,
        box_c,
        "(c) Best-Checkpoint Val F1 Breakdown (5 Models)",
        "Validation Subset",
        "Pixel-F1 Score",
        x_lim_c,
        y_lim_c,
        [0, 1, 2, 3, 4],
        [0.75, 0.80, 0.85, 0.90, 0.95, 1.00],
        lambda v: f"{v:.2f}",
        fonts,
        x_tick_labels=[s[0] for s in subsets],
        left_label_offset=125,
    )

    bar_w = 34
    bar_gap = 4
    models_bar = [
        ("Moc 1 Baseline", m1, b1, c_blue),
        ("Moc 2a Vanilla SRM", mv, bv, c_orange),
        ("Moc 2b BG-SRM v1", mb, bb, c_red),
        ("Moc 2c Sat 1/254.5", msg, bsg, c_teal),
        ("Moc 2d Sat 2/253.0", ms2, bs2, c_purple),
    ]
    total_grp_w = len(models_bar) * bar_w + (len(models_bar) - 1) * bar_gap
    for g_idx, (_, col_key) in enumerate(subsets):
        gx = left_x0 + (g_idx - x_lim_c[0]) / (x_lim_c[1] - x_lim_c[0]) * (left_x1 - left_x0)
        start_x = gx - total_grp_w / 2.0
        for m_idx, (_, m_data, b_idx, b_col) in enumerate(models_bar):
            val = float(m_data[col_key][b_idx])
            bx0 = start_x + m_idx * (bar_w + bar_gap)
            bx1 = bx0 + bar_w
            by1 = bot_y1
            by0 = bot_y1 - (val - y_lim_c[0]) / (y_lim_c[1] - y_lim_c[0]) * (bot_y1 - bot_y0)
            draw.rectangle([bx0, by0, bx1, by1], fill=b_col, outline=(40, 45, 55), width=2)
            draw_rotated_text(
                canvas,
                (bx0 + bx1) / 2,
                by0 - 44,
                f"{val:.4f}",
                fonts["bar_val"],
                fill=(20, 25, 35),
                angle=90,
            )

    draw_legend(
        draw,
        (left_x1 - 22, bot_y0 + 22),
        [(lbl, col, "solid", None, 0) for lbl, _, _, col in models_bar],
        fonts,
        loc="tr",
        is_bar=True,
    )

    # -------------------- Panel (d): SRM Zero-Init Modulation Telemetry (|w_scale|) --------------------
    box_d = (right_x0, bot_y0, right_x1, bot_y1)
    y_lim_d = (-0.25, 6.4)
    draw_axes(
        canvas,
        draw,
        box_d,
        "(d) SRM Zero-Init Modulation Telemetry (|w_scale|)",
        "Epoch",
        "|w_scale| (x 1e-3)",
        x_lim_b,
        y_lim_d,
        [0, 5, 10, 15, 20, 25],
        [0.0, 1.5, 3.0, 4.5, 6.0],
        lambda v: f"{v:.1f}",
        fonts,
        y_label_color=(25, 35, 55),
        left_label_offset=125,
    )

    srm_runs = [
        ("Moc 2a Vanilla SRM (Ep 25: 4.43e-3)", mv["srm_scale_abs"] * 1e3, c_orange, "dashed", "^", 5),
        ("Moc 2b BG-SRM v1 (Ep 25: 3.65e-3)", mb["srm_scale_abs"] * 1e3, c_red, "solid", "o", 6),
        ("Moc 2d Sat 2/253.0 (Ep 25: 3.28e-3)", ms2["srm_scale_abs"] * 1e3, c_purple, "dotted", "o", 5),
        ("Moc 2c Sat 1/254.5 (Ep 25: 2.52e-3)", msg["srm_scale_abs"] * 1e3, c_teal, "solid", "d", 6),
    ]
    pts_by_name = {}
    for lbl, yv, col, st, sh, lw in srm_runs:
        pts = map_pts(ep, yv, box_d, x_lim_b, y_lim_d)
        pts_by_name[lbl] = pts
        draw_polyline(draw, pts, col, lw, st)
        for p in pts:
            draw_marker(draw, p[0], p[1], sh, col, r=6 if col in (c_red, c_teal) else 5)

    pts_sat = pts_by_name["Moc 2c Sat 1/254.5 (Ep 25: 2.52e-3)"]
    draw_callout(
        draw,
        pts_sat[-1],
        (right_x0 + 490, bot_y1 - 155),
        "All 4 SRM runs wake cleanly from 0.0 -> stable convergence",
        fonts["annot"],
        c_teal,
        (0, 100, 95),
        bg_col=(240, 253, 250),
    )
    draw_legend(
        draw,
        (right_x1 - 22, bot_y0 + 22),
        [(lbl, col, st, sh, lw) for lbl, _, col, st, sh, lw in srm_runs],
        fonts,
        loc="tr",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = canvas.resize((1800, 1200), resample=Image.Resampling.LANCZOS)
    out_img.save(out_path, format="PNG", dpi=(300, 300))
    print(f"Saved {out_path} ({out_img.size[0]}x{out_img.size[1]} px @ 300 DPI)")


def main():
    ap = argparse.ArgumentParser(description="Plot 300 DPI 4-panel 5-way Mốc 2 Ablation report.")
    ap.add_argument("--moc1", type=Path, default=DEFAULT_MOC1)
    ap.add_argument("--vanilla", type=Path, default=DEFAULT_VANILLA)
    ap.add_argument("--bgsrm", type=Path, default=DEFAULT_BGSRM)
    ap.add_argument("--satguard", type=Path, default=DEFAULT_SATGUARD)
    ap.add_argument("--sat253", type=Path, default=DEFAULT_SAT253)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    plot_ablation(args.moc1, args.vanilla, args.bgsrm, args.satguard, args.sat253, args.out)


if __name__ == "__main__":
    main()
