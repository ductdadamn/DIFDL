"""Generate 300 DPI multi-panel training curves for Milestone 0 from metrics_epoch.csv.

Uses Pillow + NumPy with 2x supersampling so it works cleanly without matplotlib.
Keeps Zang's original reproduce_adcd/moc0_curves.png untouched and writes
reproduce_adcd/moc0_curves_report.png.
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "reproduce_adcd" / "metrics_epoch.csv"
OUT_PATH = ROOT / "reproduce_adcd" / "moc0_curves_report.png"

FONT_REG_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# 2x supersampled canvas -> resized cleanly to 1800x1200 @ 300 DPI (6 x 4 in)
S = 2
W, H = 1800 * S, 1200 * S


def load_metrics(csv_path: Path):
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
    right_axis=None,
):
    x0, y0, x1, y1 = box
    # Plot background
    draw.rectangle([x0, y0, x1, y1], fill=(252, 253, 255), outline=(140, 145, 155), width=3)

    # Grid & X ticks
    for xv in x_ticks:
        px = x0 + (xv - x_lim[0]) / (x_lim[1] - x_lim[0]) * (x1 - x0)
        draw.line([(px, y0), (px, y1)], fill=(230, 234, 240), width=2)
        draw.line([(px, y1), (px, y1 + 10)], fill=(90, 95, 105), width=3)
        draw_text_centered(draw, px, y1 + 32, f"{int(xv)}", fonts["tick"], fill=(55, 60, 70))

    # Grid & Left Y ticks
    for yv in y_ticks:
        py = y1 - (yv - y_lim[0]) / (y_lim[1] - y_lim[0]) * (y1 - y0)
        draw.line([(x0, py), (x1, py)], fill=(230, 234, 240), width=2)
        draw.line([(x0 - 10, py), (x0, py)], fill=(90, 95, 105), width=3)
        draw_text_right(draw, x0 - 18, py, y_fmt(yv), fonts["tick"], fill=y_label_color)

    # Right Y axis if dual axis
    if right_axis is not None:
        ry_lim, ry_ticks, ry_fmt, ry_label, ry_color = right_axis
        for yv in ry_ticks:
            py = y1 - (yv - ry_lim[0]) / (ry_lim[1] - ry_lim[0]) * (y1 - y0)
            draw.line([(x1, py), (x1 + 10, py)], fill=ry_color, width=3)
            draw_text_left(draw, x1 + 18, py, ry_fmt(yv), fonts["tick"], fill=ry_color)
        draw_rotated_y_label(canvas, x1 + 110, (y0 + y1) / 2, ry_label, fonts["axis"], fill=ry_color, angle=270)

    # Border redraw crisp
    draw.rectangle([x0, y0, x1, y1], outline=(70, 75, 85), width=3)

    # Titles & axis labels
    draw_text_centered(draw, (x0 + x1) / 2, y0 - 38, title, fonts["panel_title"], fill=(20, 25, 35))
    draw_text_centered(draw, (x0 + x1) / 2, y1 + 78, x_label, fonts["axis"], fill=(40, 45, 55))
    draw_rotated_y_label(canvas, x0 - 125, (y0 + y1) / 2, y_label, fonts["axis"], fill=y_label_color, angle=90)


def draw_legend(draw, anchor, items, fonts, loc="br"):
    # items: list of (label, color, style, shape, width)
    line_h = 44
    pad_x, pad_y = 22, 16
    max_tw = 0
    for lbl, *_ in items:
        bb = draw.textbbox((0, 0), lbl, font=fonts["legend"])
        max_tw = max(max_tw, bb[2] - bb[0])
    box_w = pad_x * 2 + 78 + max_tw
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
        sx0, sx1 = lx0 + pad_x, lx0 + pad_x + 56
        draw_polyline(draw, [(sx0, cy), (sx1, cy)], fill=color, width=lw, style=style)
        if shape:
            draw_marker(draw, (sx0 + sx1) / 2, cy, shape, color, r=7)
        draw_text_left(draw, sx1 + 18, cy, lbl, fonts["legend"], fill=(30, 35, 45))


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


def main():
    data = load_metrics(CSV_PATH)
    ep = data["epoch"]

    fonts = {
        "banner": ImageFont.truetype(FONT_BOLD_PATH, 46),
        "subbanner": ImageFont.truetype(FONT_REG_PATH, 30),
        "panel_title": ImageFont.truetype(FONT_BOLD_PATH, 34),
        "axis": ImageFont.truetype(FONT_BOLD_PATH, 28),
        "tick": ImageFont.truetype(FONT_REG_PATH, 24),
        "legend": ImageFont.truetype(FONT_REG_PATH, 24),
        "annot": ImageFont.truetype(FONT_BOLD_PATH, 23),
    }

    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    # Top banner
    draw_text_centered(
        draw,
        W / 2,
        54,
        "Milestone 0: ADCD-Net Sanity-Check Reproduction (20% DocTamperV1)",
        fonts["banner"],
        fill=(15, 23, 42),
    )
    draw_text_centered(
        draw,
        W / 2,
        106,
        "24,000 samples | 20 epochs | RTX 5060 Ti 16GB (Peak 6.66 GB, bs=8, accum=2, seed=42)",
        fonts["subbanner"],
        fill=(71, 85, 105),
    )

    # 2x2 Panel grid boxes
    left_x0, left_x1 = 210, 1650
    right_x0, right_x1 = 1970, 3410
    top_y0, top_y1 = 220, 1140
    bot_y0, bot_y1 = 1360, 2280

    x_lim = (0.5, 20.5)
    x_ticks = [1, 5, 10, 15, 20]

    # Colors
    c_red = (214, 39, 40)
    c_purple = (128, 70, 175)
    c_blue = (31, 119, 180)
    c_green = (44, 160, 44)
    c_gray = (110, 118, 129)
    c_orange = (230, 115, 0)
    c_teal = (0, 145, 140)
    c_navy = (25, 85, 165)

    # -------------------- Panel (a): Validation & Train Pixel-F1 --------------------
    box_a = (left_x0, top_y0, left_x1, top_y1)
    y_lim_a = (0.12, 0.72)
    draw_axes(
        canvas,
        draw,
        box_a,
        "(a) Pixel-F1 Convergence (Train vs. Validation)",
        "Epoch",
        "Pixel-F1 Score",
        x_lim,
        y_lim_a,
        x_ticks,
        [0.2, 0.3, 0.4, 0.5, 0.6, 0.7],
        lambda v: f"{v:.1f}",
        fonts,
    )
    series_a = [
        ("TestingSet (val, peak 0.6586)", data["val_f1_TestingSet"], c_purple, "dashed", "d", 4),
        ("FCD (val, peak 0.6208)", data["val_f1_FCD"], c_blue, "dashed", "s", 4),
        ("SCD (val, peak 0.5877)", data["val_f1_SCD"], c_green, "dashed", "^", 4),
        ("Train F1 (20% subset)", data["train_f1"], c_gray, "dotted", None, 4),
        ("Mean Val F1 (peak 0.6130)", data["val_f1_mean"], c_red, "solid", "o", 7),
    ]
    for lbl, yv, col, st, sh, lw in series_a:
        pts = map_pts(ep, yv, box_a, x_lim, y_lim_a)
        draw_polyline(draw, pts, col, lw, st)
        if sh:
            for p in pts:
                draw_marker(draw, p[0], p[1], sh, col, r=8 if col == c_red else 6)

    best_idx = int(np.argmax(data["val_f1_mean"]))
    best_pt = map_pts([ep[best_idx]], [data["val_f1_mean"][best_idx]], box_a, x_lim, y_lim_a)[0]
    draw_callout(
        draw,
        best_pt,
        (best_pt[0] - 460, best_pt[1] - 135),
        f"Best Mean Val F1: {data['val_f1_mean'][best_idx]:.4f} @ Ep {int(ep[best_idx])}",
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

    # -------------------- Panel (b): Localization SoftCE Loss --------------------
    box_b = (right_x0, top_y0, right_x1, top_y1)
    y_lim_b = (0.57, 0.82)
    draw_axes(
        canvas,
        draw,
        box_b,
        "(b) Localization Loss (3 x SoftCrossEntropy, smooth=0.1)",
        "Epoch",
        "Loss Value",
        x_lim,
        y_lim_b,
        x_ticks,
        [0.60, 0.65, 0.70, 0.75, 0.80],
        lambda v: f"{v:.2f}",
        fonts,
    )
    floor_y = 0.5955
    f_pts = map_pts([0.5, 20.5], [floor_y, floor_y], box_b, x_lim, y_lim_b)
    draw_polyline(draw, f_pts, (100, 116, 139), 4, "dashed")

    pts_ce = map_pts(ep, data["loss_ce"], box_b, x_lim, y_lim_b)
    draw_polyline(draw, pts_ce, c_orange, 7, "solid")
    for p in pts_ce:
        draw_marker(draw, p[0], p[1], "s", c_orange, r=7)

    draw_callout(
        draw,
        pts_ce[-1],
        (pts_ce[-1][0] - 490, pts_ce[-1][1] - 115),
        f"loss_ce: {data['loss_ce'][0]:.3f} -> {data['loss_ce'][-1]:.3f}",
        fonts["annot"],
        c_orange,
        (165, 75, 0),
    )
    draw_text_left(
        draw,
        right_x0 + 28,
        f_pts[0][1] - 26,
        "Theoretical minimum floor (label smoothing 0.1): 0.5955",
        fonts["annot"],
        fill=(71, 85, 105),
    )
    draw_legend(
        draw,
        (right_x1 - 24, top_y0 + 24),
        [
            ("loss_ce (3 x SoftCE)", c_orange, "solid", "s", 6),
            ("Label-smoothing floor (0.5955)", (100, 116, 139), "dashed", None, 4),
        ],
        fonts,
        loc="tr",
    )

    # -------------------- Panel (c): Reconstruction & Norm Losses --------------------
    box_c = (left_x0, bot_y0, left_x1, bot_y1)
    y_lim_c = (0.00, 0.165)
    draw_axes(
        canvas,
        draw,
        box_c,
        "(c) Auxiliary Losses (Reconstruction L1 & Feature Norm)",
        "Epoch",
        "Loss Value",
        x_lim,
        y_lim_c,
        x_ticks,
        [0.00, 0.04, 0.08, 0.12, 0.16],
        lambda v: f"{v:.2f}",
        fonts,
    )
    pts_rec = map_pts(ep, data["loss_rec"], box_c, x_lim, y_lim_c)
    pts_norm = map_pts(ep, data["loss_norm"], box_c, x_lim, y_lim_c)
    draw_polyline(draw, pts_rec, c_red, 7, "solid")
    draw_polyline(draw, pts_norm, c_teal, 7, "solid")
    for p in pts_rec:
        draw_marker(draw, p[0], p[1], "d", c_red, r=7)
    for p in pts_norm:
        draw_marker(draw, p[0], p[1], "o", c_teal, r=7)

    rec_drop = (1.0 - data["loss_rec"][-1] / data["loss_rec"][0]) * 100.0
    norm_drop = (1.0 - data["loss_norm"][-1] / data["loss_norm"][0]) * 100.0
    draw_callout(
        draw,
        pts_rec[-1],
        (pts_rec[-1][0] - 540, pts_rec[-1][1] - 130),
        f"Rec L1: {data['loss_rec'][0]:.4f} -> {data['loss_rec'][-1]:.4f} (-{rec_drop:.1f}%)",
        fonts["annot"],
        c_red,
        (165, 20, 25),
        bg_col=(255, 245, 245),
    )
    draw_callout(
        draw,
        pts_norm[-1],
        (pts_norm[-1][0] - 560, pts_norm[-1][1] - 90),
        f"Norm: {data['loss_norm'][0]:.4f} -> {data['loss_norm'][-1]:.4f} (-{norm_drop:.1f}%)",
        fonts["annot"],
        c_teal,
        (0, 105, 100),
        bg_col=(240, 253, 250),
    )
    draw_legend(
        draw,
        (left_x1 - 24, bot_y0 + 24),
        [
            ("loss_rec (RGB + DCT L1)", c_red, "solid", "d", 6),
            ("loss_norm (Feature Norm)", c_teal, "solid", "o", 6),
        ],
        fonts,
        loc="tr",
    )

    # -------------------- Panel (d): DCT Align Loss vs. min_qf --------------------
    box_d = (right_x0, bot_y0, right_x1, bot_y1)
    y_lim_d = (0.14, 0.46)
    ry_lim_d = (78.0, 102.0)
    draw_axes(
        canvas,
        draw,
        box_d,
        "(d) DCT Alignment Loss vs. JPEG Curriculum (min_qf)",
        "Epoch",
        "loss_align (CE)",
        x_lim,
        y_lim_d,
        x_ticks,
        [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45],
        lambda v: f"{v:.2f}",
        fonts,
        y_label_color=c_navy,
        right_axis=(ry_lim_d, [80, 85, 90, 95, 100], lambda v: f"{int(v)}", "min_qf (JPEG Quality)", c_orange),
    )

    # Epoch 6 vertical marker
    ep6_x = map_pts([6.0, 6.0], [0.14, 0.46], box_d, x_lim, y_lim_d)
    draw_polyline(draw, ep6_x, (100, 116, 139), 3, "dashed")

    pts_align = map_pts(ep, data["loss_align"], box_d, x_lim, y_lim_d)
    pts_qf = map_pts(ep, data["min_qf"], box_d, x_lim, ry_lim_d)
    draw_polyline(draw, pts_qf, c_orange, 5, "dashed")
    draw_polyline(draw, pts_align, c_navy, 7, "solid")
    for p in pts_qf:
        draw_marker(draw, p[0], p[1], "^", c_orange, r=6)
    for p in pts_align:
        draw_marker(draw, p[0], p[1], "o", c_navy, r=7)

    draw_callout(
        draw,
        pts_align[5],
        (pts_align[5][0] + 45, pts_align[5][1] + 225),
        "Ep 6: min_qf <= 95 (harder JPEG)",
        fonts["annot"],
        (71, 85, 105),
        (30, 41, 59),
        bg_col=(248, 250, 252),
    )
    draw_legend(
        draw,
        (right_x0 + 420, bot_y1 - 24),
        [
            ("loss_align (left axis)", c_navy, "solid", "o", 6),
            ("min_qf curriculum (right axis)", c_orange, "dashed", "^", 5),
        ],
        fonts,
        loc="bl",
    )

    out_img = canvas.resize((1800, 1200), resample=Image.Resampling.LANCZOS)
    out_img.save(OUT_PATH, format="PNG", dpi=(300, 300))
    print(f"Saved {OUT_PATH} ({out_img.size[0]}x{out_img.size[1]} px @ 300 DPI)")


if __name__ == "__main__":
    main()
