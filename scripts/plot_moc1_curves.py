"""Generate 300 DPI 4-panel training curves for Milestone 1 from metrics_epoch.csv.

Uses Pillow + NumPy with 2x supersampling so it works cleanly without matplotlib.
Keeps Zang's original results_moc1/moc1_curves.png untouched and writes
results_moc1/moc1_curves_report.png by default.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "results_moc1" / "metrics_epoch.csv"
DEFAULT_OUT = ROOT / "results_moc1" / "moc1_curves_report.png"

FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# 2x supersampled canvas -> resized cleanly to 1800x1200 @ 300 DPI (6 x 4 in)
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


def draw_rotated_y_label(canvas: Image.Image, cx, cy, text, font, fill=(30, 30, 30), angle=90):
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
    y_label_color=(30, 30, 30),
    left_label_offset=120,
    right_axis=None,
):
    x0, y0, x1, y1 = box
    draw.rectangle([x0, y0, x1, y1], fill=(252, 253, 255), outline=(140, 145, 155), width=3)

    for xv in x_ticks:
        px = x0 + (xv - x_lim[0]) / (x_lim[1] - x_lim[0]) * (x1 - x0)
        draw.line([(px, y0), (px, y1)], fill=(230, 234, 240), width=2)
        draw.line([(px, y1), (px, y1 + 10)], fill=(90, 95, 105), width=3)
        draw_text_centered(draw, px, y1 + 32, f"{int(xv)}", fonts["tick"], fill=(55, 60, 70))

    for yv in y_ticks:
        py = y1 - (yv - y_lim[0]) / (y_lim[1] - y_lim[0]) * (y1 - y0)
        draw.line([(x0, py), (x1, py)], fill=(230, 234, 240), width=2)
        draw.line([(x0 - 10, py), (x0, py)], fill=(90, 95, 105), width=3)
        draw_text_right(draw, x0 - 18, py, y_fmt(yv), fonts["tick"], fill=y_label_color)

    if right_axis is not None:
        ry_lim, ry_ticks, ry_fmt, ry_label, ry_color, r_label_offset = right_axis
        for yv in ry_ticks:
            py = y1 - (yv - ry_lim[0]) / (ry_lim[1] - ry_lim[0]) * (y1 - y0)
            draw.line([(x1, py), (x1 + 10, py)], fill=ry_color, width=3)
            draw_text_left(draw, x1 + 18, py, ry_fmt(yv), fonts["tick"], fill=ry_color)
        draw_rotated_y_label(
            canvas, x1 + r_label_offset, (y0 + y1) / 2, ry_label, fonts["axis"], fill=ry_color, angle=270
        )

    draw.rectangle([x0, y0, x1, y1], outline=(70, 75, 85), width=3)

    draw_text_centered(draw, (x0 + x1) / 2, y0 - 38, title, fonts["panel_title"], fill=(20, 25, 35))
    draw_text_centered(draw, (x0 + x1) / 2, y1 + 78, x_label, fonts["axis"], fill=(40, 45, 55))
    draw_rotated_y_label(
        canvas, x0 - left_label_offset, (y0 + y1) / 2, y_label, fonts["axis"], fill=y_label_color, angle=90
    )


def draw_legend(draw, anchor, items, fonts, loc="br"):
    line_h = 42
    pad_x, pad_y = 20, 14
    max_tw = 0
    for lbl, *_ in items:
        bb = draw.textbbox((0, 0), lbl, font=fonts["legend"])
        max_tw = max(max_tw, bb[2] - bb[0])
    box_w = pad_x * 2 + 76 + max_tw
    box_h = pad_y * 2 + len(items) * line_h - 8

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
        cy = ly0 + pad_y + idx * line_h + 14
        sx0, sx1 = lx0 + pad_x, lx0 + pad_x + 54
        draw_polyline(draw, [(sx0, cy), (sx1, cy)], fill=color, width=lw, style=style)
        if shape:
            draw_marker(draw, (sx0 + sx1) / 2, cy, shape, color, r=7)
        draw_text_left(draw, sx1 + 16, cy, lbl, fonts["legend"], fill=(30, 35, 45))


def draw_callout(draw, xy, box_xy, text, font, border_col, text_col, bg_col=(255, 252, 240)):
    tx, ty = xy
    bx, by = box_xy
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = 18, 12
    rx0, ry0 = bx, by
    rx1, ry1 = bx + tw + 2 * px, by + th + 2 * py
    cx = min(max(tx, rx0 + 20), rx1 - 20)
    cy = ry1 if ty > ry1 else ry0
    draw.line([(tx, ty), (cx, cy)], fill=border_col, width=3)
    draw.rounded_rectangle([rx0, ry0, rx1, ry1], radius=10, fill=bg_col, outline=border_col, width=3)
    draw_text_left(draw, rx0 + px, (ry0 + ry1) / 2, text, font, fill=text_col)


def plot_curves(csv_path: Path, out_path: Path):
    data = load_metrics(csv_path)
    ep = data["epoch"]
    train_mask = ep >= 1
    ep_tr = ep[train_mask]

    fonts = {
        "banner": ImageFont.truetype(FONT_BOLD_PATH, 44),
        "subbanner": ImageFont.truetype(FONT_REG_PATH, 28),
        "panel_title": ImageFont.truetype(FONT_BOLD_PATH, 32),
        "axis": ImageFont.truetype(FONT_BOLD_PATH, 26),
        "tick": ImageFont.truetype(FONT_REG_PATH, 23),
        "legend": ImageFont.truetype(FONT_REG_PATH, 22),
        "annot": ImageFont.truetype(FONT_BOLD_PATH, 22),
    }

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    draw_text_centered(
        draw,
        W / 2,
        52,
        "Milestone 1: ADCD-Net Data Adaptation Baseline (60/40 Multi-Generator)",
        fonts["banner"],
        fill=(15, 23, 42),
    )
    draw_text_centered(
        draw,
        W / 2,
        104,
        "4,298 samples/ep | 25 epochs | RTX 5060 Ti 16GB (Peak 6.66 GB, bs=8, accum=4, lr=1e-5, min_qf=65, seed=42)",
        fonts["subbanner"],
        fill=(71, 85, 105),
    )

    # 2x2 Grid boxes sized to accommodate dual Y-axes on Panels (c) and (d) without overlap
    left_x0, left_x1 = 190, 1580
    right_x0, right_x1 = 1980, 3370
    top_y0, top_y1 = 220, 1140
    bot_y0, bot_y1 = 1360, 2280

    c_red = (214, 39, 40)
    c_purple = (128, 70, 175)
    c_blue = (31, 119, 180)
    c_green = (44, 160, 44)
    c_gray = (105, 115, 128)
    c_orange = (230, 115, 0)
    c_navy = (25, 85, 165)

    x_lim_val = (-0.5, 25.5)
    x_ticks_val = [0, 5, 10, 15, 20, 25]
    best_idx = int(np.argmax(data["val_f1_receipt_mean"]))
    best_ep = int(ep[best_idx])

    # -------------------- Panel (a): Validation Pixel-F1 --------------------
    box_a = (left_x0, top_y0, left_x1, top_y1)
    y_lim_a = (0.10, 1.00)
    draw_axes(
        canvas,
        draw,
        box_a,
        "(a) Validation Pixel-F1 (Seen Receipts vs. DocTamper)",
        "Epoch",
        "Pixel-F1 Score",
        x_lim_val,
        y_lim_a,
        x_ticks_val,
        [0.2, 0.4, 0.6, 0.8, 1.0],
        lambda v: f"{v:.1f}",
        fonts,
    )
    series_a = [
        (f"SD-1.5 Val ({data['val_f1_sd15'][0]:.3f} -> {data['val_f1_sd15'][best_idx]:.3f})", data["val_f1_sd15"], c_green, "dashed", "d", 4),
        (f"LaMa Val ({data['val_f1_lama'][0]:.3f} -> {data['val_f1_lama'][best_idx]:.3f})", data["val_f1_lama"], c_orange, "dashed", "^", 4),
        (f"T-SROIE Val ({data['val_f1_tsroie'][0]:.3f} -> {data['val_f1_tsroie'][best_idx]:.3f})", data["val_f1_tsroie"], c_blue, "dashed", "s", 4),
        (f"DocTamper Retention ({data['val_f1_doctamper'][0]:.3f} -> {data['val_f1_doctamper'][best_idx]:.3f})", data["val_f1_doctamper"], c_gray, "dotted", "o", 4),
        (f"Receipt Mean F1 ({data['val_f1_receipt_mean'][0]:.3f} -> {data['val_f1_receipt_mean'][best_idx]:.3f})", data["val_f1_receipt_mean"], c_red, "solid", "o", 7),
    ]
    for _, yv, col, st, sh, lw in series_a:
        pts = map_pts(ep, yv, box_a, x_lim_val, y_lim_a)
        draw_polyline(draw, pts, col, lw, st)
        if sh:
            for p in pts:
                draw_marker(draw, p[0], p[1], sh, col, r=7 if col == c_red else 5)

    best_pt_a = map_pts([best_ep], [data["val_f1_receipt_mean"][best_idx]], box_a, x_lim_val, y_lim_a)[0]
    draw_callout(
        draw,
        best_pt_a,
        (best_pt_a[0] - 540, best_pt_a[1] + 220),
        f"Best Mean Val F1: {data['val_f1_receipt_mean'][best_idx]:.4f} @ Ep {best_ep}",
        fonts["annot"],
        c_red,
        (165, 20, 25),
        bg_col=(255, 245, 245),
    )
    draw_legend(
        draw,
        (left_x1 - 24, top_y1 - 24),
        [(lbl, col, st, sh, lw) for lbl, _, col, st, sh, lw in series_a],
        fonts,
        loc="br",
    )

    # -------------------- Panel (b): Validation Pixel-IoU & Train F1 --------------------
    box_b = (right_x0, top_y0, right_x1, top_y1)
    y_lim_b = (0.08, 0.98)
    draw_axes(
        canvas,
        draw,
        box_b,
        "(b) Validation Pixel-IoU & Train F1",
        "Epoch",
        "Score (IoU / Train F1)",
        x_lim_val,
        y_lim_b,
        x_ticks_val,
        [0.2, 0.4, 0.6, 0.8],
        lambda v: f"{v:.1f}",
        fonts,
    )
    series_b = [
        (f"SD-1.5 IoU (peak {data['val_iou_sd15'].max():.4f})", ep, data["val_iou_sd15"], c_green, "dashed", "d", 4),
        (f"LaMa IoU (peak {data['val_iou_lama'].max():.4f})", ep, data["val_iou_lama"], c_orange, "dashed", "^", 4),
        (f"T-SROIE IoU (peak {data['val_iou_tsroie'].max():.4f})", ep, data["val_iou_tsroie"], c_blue, "dashed", "s", 4),
        (f"DocTamper IoU ({data['val_iou_doctamper'][0]:.3f} -> {data['val_iou_doctamper'][best_idx]:.3f})", ep, data["val_iou_doctamper"], c_gray, "dotted", "o", 4),
        (f"Train F1 Ep 1-25 ({data['train_f1'][train_mask][0]:.3f} -> {data['train_f1'][train_mask].max():.3f})", ep_tr, data["train_f1"][train_mask], c_purple, "dotted", None, 5),
        (f"Receipt Mean IoU (peak {data['val_iou_receipt_mean'].max():.4f})", ep, data["val_iou_receipt_mean"], c_red, "solid", "o", 7),
    ]
    for _, xv, yv, col, st, sh, lw in series_b:
        pts = map_pts(xv, yv, box_b, x_lim_val, y_lim_b)
        draw_polyline(draw, pts, col, lw, st)
        if sh:
            for p in pts:
                draw_marker(draw, p[0], p[1], sh, col, r=7 if col == c_red else 5)

    best_pt_b = map_pts([best_ep], [data["val_iou_receipt_mean"][best_idx]], box_b, x_lim_val, y_lim_b)[0]
    draw_callout(
        draw,
        best_pt_b,
        (best_pt_b[0] - 540, best_pt_b[1] + 240),
        f"Best Mean Val IoU: {data['val_iou_receipt_mean'][best_idx]:.4f} @ Ep {best_ep}",
        fonts["annot"],
        c_red,
        (165, 20, 25),
        bg_col=(255, 245, 245),
    )
    draw_legend(
        draw,
        (right_x1 - 24, top_y1 - 24),
        [(lbl, col, st, sh, lw) for lbl, _, _, col, st, sh, lw in series_b],
        fonts,
        loc="br",
    )

    # -------------------- Panel (c): Localization Losses (Ep 1-25) --------------------
    box_c = (left_x0, bot_y0, left_x1, bot_y1)
    x_lim_tr = (0.5, 25.5)
    x_ticks_tr = [1, 5, 10, 15, 20, 25]
    y_lim_c = (0.68, 0.87)
    ry_lim_c = (0.17, 0.33)
    draw_axes(
        canvas,
        draw,
        box_c,
        "(c) Localization Losses (SoftCE & Patched Lovasz IoU)",
        "Epoch",
        "loss_ce (3 x SoftCE)",
        x_lim_tr,
        y_lim_c,
        x_ticks_tr,
        [0.70, 0.75, 0.80, 0.85],
        lambda v: f"{v:.2f}",
        fonts,
        y_label_color=c_orange,
        right_axis=(ry_lim_c, [0.18, 0.22, 0.26, 0.30], lambda v: f"{v:.2f}", "loss_iou (Lovasz)", c_green, 120),
    )
    ce_tr = data["loss_ce"][train_mask]
    iou_tr = data["loss_iou"][train_mask]
    pts_ce = map_pts(ep_tr, ce_tr, box_c, x_lim_tr, y_lim_c)
    pts_iou = map_pts(ep_tr, iou_tr, box_c, x_lim_tr, ry_lim_c)
    draw_polyline(draw, pts_ce, c_orange, 7, "solid")
    draw_polyline(draw, pts_iou, c_green, 7, "dashed")
    for p in pts_ce:
        draw_marker(draw, p[0], p[1], "s", c_orange, r=6)
    for p in pts_iou:
        draw_marker(draw, p[0], p[1], "^", c_green, r=7)

    best_tr_idx = best_idx - 1
    draw_callout(
        draw,
        pts_ce[best_tr_idx],
        (left_x0 + 300, bot_y0 + 360),
        f"loss_ce: {ce_tr[0]:.3f} -> {ce_tr[best_tr_idx]:.3f} (Ep {best_ep})",
        fonts["annot"],
        c_orange,
        (165, 75, 0),
        bg_col=(255, 250, 240),
    )
    draw_callout(
        draw,
        pts_iou[best_tr_idx],
        (left_x0 + 300, bot_y0 + 470),
        f"Patched Lovasz: {iou_tr[0]:.3f} -> {iou_tr[best_tr_idx]:.3f} (Ep {best_ep})",
        fonts["annot"],
        c_green,
        (20, 110, 25),
        bg_col=(242, 253, 242),
    )
    draw_legend(
        draw,
        (left_x1 - 24, bot_y0 + 24),
        [
            ("loss_ce (left axis)", c_orange, "solid", "s", 6),
            ("loss_iou (right axis, patched)", c_green, "dashed", "^", 6),
        ],
        fonts,
        loc="tr",
    )

    # -------------------- Panel (d): Auxiliary Losses (Ep 1-25) --------------------
    box_d = (right_x0, bot_y0, right_x1, bot_y1)
    y_lim_d = (0.42, 0.63)
    ry_lim_d = (0.0118, 0.0144)
    draw_axes(
        canvas,
        draw,
        box_d,
        "(d) Auxiliary Losses (DCT Align & Reconstruction L1)",
        "Epoch",
        "loss_align (DCT CE)",
        x_lim_tr,
        y_lim_d,
        x_ticks_tr,
        [0.45, 0.50, 0.55, 0.60],
        lambda v: f"{v:.2f}",
        fonts,
        y_label_color=c_navy,
        left_label_offset=125,
        right_axis=(ry_lim_d, [0.0120, 0.0125, 0.0130, 0.0135, 0.0140], lambda v: f"{v:.4f}", "loss_rec (RGB+DCT L1)", c_red, 145),
    )
    align_tr = data["loss_align"][train_mask]
    rec_tr = data["loss_rec"][train_mask]
    pts_align = map_pts(ep_tr, align_tr, box_d, x_lim_tr, y_lim_d)
    pts_rec = map_pts(ep_tr, rec_tr, box_d, x_lim_tr, ry_lim_d)
    draw_polyline(draw, pts_align, c_navy, 7, "solid")
    draw_polyline(draw, pts_rec, c_red, 6, "dashed")
    for p in pts_align:
        draw_marker(draw, p[0], p[1], "o", c_navy, r=6)
    for p in pts_rec:
        draw_marker(draw, p[0], p[1], "d", c_red, r=6)

    align_drop = (1.0 - align_tr[best_tr_idx] / align_tr[0]) * 100.0
    draw_callout(
        draw,
        pts_align[best_tr_idx],
        (right_x0 + 260, bot_y0 + 360),
        f"Align: {align_tr[0]:.3f} -> {align_tr[best_tr_idx]:.3f} (-{align_drop:.1f}%)",
        fonts["annot"],
        c_navy,
        (15, 55, 120),
        bg_col=(242, 248, 255),
    )
    draw_callout(
        draw,
        pts_rec[best_tr_idx],
        (right_x0 + 260, bot_y0 + 470),
        f"Rec L1: {rec_tr[0]:.4f} -> {rec_tr[best_tr_idx]:.4f} (Ep {best_ep})",
        fonts["annot"],
        c_red,
        (165, 20, 25),
        bg_col=(255, 245, 245),
    )
    draw_legend(
        draw,
        (right_x1 - 24, bot_y0 + 24),
        [
            ("loss_align (left axis)", c_navy, "solid", "o", 6),
            ("loss_rec (right axis)", c_red, "dashed", "d", 6),
        ],
        fonts,
        loc="tr",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img = canvas.resize((1800, 1200), resample=Image.Resampling.LANCZOS)
    out_img.save(out_path, format="PNG", dpi=(300, 300))
    print(f"Saved {out_path} ({out_img.size[0]}x{out_img.size[1]} px @ 300 DPI)")


def main():
    parser = argparse.ArgumentParser(description="Plot 300 DPI 4-panel Mốc 1 curves.")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Path to metrics_epoch.csv")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output PNG path")
    args = parser.parse_args()
    plot_curves(args.csv, args.out)


if __name__ == "__main__":
    main()
