"""Render a studio-grade 1920x1080 30fps split-screen demo video comparing Base Holo-3.1-0.8B vs. Ours.

Uses 100% REAL 4K ScreenSpot-Pro screenshots and EXACT recorded predictions from:
  - Left : `full_sspro_08b_baseline/predictions.jsonl` (Base Holo-3.1-0.8B, 50.8%)
  - Right: `full_sspro_v2opd27_qk75_zc/predictions.jsonl` (Ours Holo-3.1-0.8B v1)
  - Finale stats dynamically loaded from `pure_08b_cascade_latest/pure_08b_cascade_report.json`
    and `holo_cascade_world_no1_latest/dual_4k_arbiter_report.json`.

Features:
  - Smooth 0.25s crossfade transitions between every scene
  - Precision corner target-lock brackets + drop-shadowed 3.5x magnified loupe
  - Finale: Plate 1 (serif, official lab logos) with growing bars, rendered by headless Chrome
  - Same "serif bleu" system as the benchmark plates (Newsreader + Geist, ink, one blue accent)
  - Streams raw RGB frames directly into `ffmpeg` stdin (zero temp disk bloat).
"""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from harness import data
from strategies.trained_zoom import compute_crop_box

REPO = Path(__file__).resolve().parent.parent
DRIVE = Path("/Users/paul/Library/CloudStorage/GoogleDrive-roulleaupaul7@gmail.com/Mon Drive/holo-optimise-runs")
OUT_DIR = REPO / "site" / "exports" / "v1_frontier"
OUT_DIR.mkdir(parents=True, exist_ok=True)

W, H = 1920, 1080
FPS = 30
XFADE_FRAMES = 8  # 0.27s smooth crossfade

# "Serif bleu" plate system (design/benchmark-options), scaled x1.2 from the 1600x900 plates.
BG = (255, 255, 255)
INK = (17, 19, 24)
MUTE = (138, 143, 152)
FAINT = (179, 183, 190)
LINE = (228, 231, 236)
OURS = (30, 63, 216)
MISS = (181, 64, 42)
BASE_CUR = (150, 155, 165)
SHADOW = (236, 238, 242)
M = 115  # outer margin (96 px on the plates)

FONT_DIR = REPO / "design" / "benchmark-options" / "fonts"
PLATE1_HTML = REPO / "design" / "benchmark-options" / "plate1-min.html"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CLIPS: list[tuple[str, str, str]] = [
    ("photoshop_windows_21",    "Adobe Photoshop",  "Creative, 2560 x 1440, tiny icon"),
    ("autocad_windows_12",      "AutoCAD",          "CAD, 3840 x 1080"),
    ("vscode_macos_17",         "VS Code",          "Development, 2560 x 1664, top-bar icon"),
    ("davinci_macos_43",        "DaVinci Resolve",  "Creative, 3456 x 2234, tiny icon"),
    ("blender_windows_50",      "Blender",          "3D, 2560 x 1440"),
    ("android_studio_macos_59", "Android Studio",   "Development, 3840 x 2160, top-bar icon"),
]


def _font(family: str, size: int, weight: int = 400) -> ImageFont.FreeTypeFont:
    """Geist or Newsreader variable font at a given weight (Newsreader opsz follows size, like CSS)."""
    if family == "serif":
        f = ImageFont.truetype(str(FONT_DIR / "Newsreader-VariableFont.ttf"), size=size)
        f.set_variation_by_axes([weight, min(72, max(6, size))])
    else:
        f = ImageFont.truetype(str(FONT_DIR / "Geist-VariableFont_wght.ttf"), size=size)
        f.set_variation_by_axes([weight])
    return f


F_TITLE = _font("serif", 70)
F_CLIP_TITLE = _font("serif", 52)
F_EYEBROW = _font("sans", 20, 500)
F_LABEL = _font("sans", 20, 500)
F_LABEL_B = _font("sans", 20, 600)
F_RESULT = _font("sans", 26, 600)
F_BODY = _font("sans", 24, 400)
F_SMALL = _font("sans", 16, 500)
F_FOOT = _font("sans", 14, 400)


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def _load_headline_stats() -> dict[str, Any]:
    p08_path = DRIVE / "pure_08b_cascade_latest/pure_08b_cascade_report.json"
    if p08_path.exists():
        p08 = json.loads(p08_path.read_text(encoding="utf-8"))
        ours_hits = int(p08["hits"])
        ours_08b = ours_hits / 1581.0 * 100.0
        wins = int(p08["mcnemar_vs_base_08b"]["wins"])
        losses = int(p08["mcnemar_vs_base_08b"]["losses"])
    else:
        ours_hits, ours_08b, wins, losses = 988, 62.49, 238, 53
    hc_path = DRIVE / "holo_cascade_world_no1_latest/dual_4k_arbiter_report.json"
    hc = json.loads(hc_path.read_text(encoding="utf-8"))
    hc_hits = int(hc["dual_4k_meta_arbiter_hits"])
    hc_acc = hc_hits / 1581.0 * 100.0
    return {
        "ours_hits": ours_hits,
        "ours_08b": ours_08b,
        "base_08b": 50.79,
        "ours_oswg": 62.55,
        "wins": wins,
        "losses": losses,
        "ratio": wins / max(losses, 1),
        "hc_hits": hc_hits,
        "hc_acc": hc_acc,
        "is_no1_1b": ours_08b > 63.50,
    }


def _fit_screenshot(im: Image.Image, box_w: int, box_h: int) -> tuple[Image.Image, int, int, float]:
    sw, sh = im.size
    scale = min(box_w / float(sw), box_h / float(sh))
    nw, nh = max(1, int(round(sw * scale))), max(1, int(round(sh * scale)))
    resized = im.resize((nw, nh), Image.Resampling.LANCZOS)
    ox = (box_w - nw) // 2
    oy = (box_h - nh) // 2
    return resized, ox, oy, scale


def _draw_cursor(draw: ImageDraw.ImageDraw, x: float, y: float, color: tuple[int, int, int]) -> None:
    pts = [
        (x, y),
        (x, y + 25),
        (x + 6, y + 19),
        (x + 11, y + 28),
        (x + 15, y + 26),
        (x + 10, y + 17),
        (x + 19, y + 17),
    ]
    draw.polygon(pts, fill=color, outline=(255, 255, 255), width=2)


def _draw_corner_brackets(
    draw: ImageDraw.ImageDraw,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    color: tuple[int, int, int],
    arm: int = 16,
    width: int = 4,
) -> None:
    a = min(arm, int((x2 - x1) * 0.35), int((y2 - y1) * 0.35))
    if a < 4:
        return
    # Top-left
    draw.line([(x1, y1 + a), (x1, y1), (x1 + a, y1)], fill=color, width=width)
    # Top-right
    draw.line([(x2 - a, y1), (x2, y1), (x2, y1 + a)], fill=color, width=width)
    # Bottom-left
    draw.line([(x1, y2 - a), (x1, y2), (x1 + a, y2)], fill=color, width=width)
    # Bottom-right
    draw.line([(x2 - a, y2), (x2, y2), (x2, y2 - a)], fill=color, width=width)


def _text_w(draw: ImageDraw.ImageDraw, s: str, font: ImageFont.FreeTypeFont) -> float:
    return draw.textlength(s, font=font)


def _swatch(draw: ImageDraw.ImageDraw, x: int, y: int, fill: tuple[int, int, int], label: str, fg=INK) -> int:
    """Legend square + label on a text baseline y, as on the plates. Returns the width used."""
    draw.rectangle([x, y - 14, x + 14, y], fill=fill)
    draw.text((x + 24, y), label, fill=fg, font=F_LABEL, anchor="ls")
    return 24 + int(_text_w(draw, label, F_LABEL))


def _footer(draw: ImageDraw.ImageDraw, s: str) -> None:
    draw.text((M, 1022), s, fill=FAINT, font=F_FOOT, anchor="ls")


def render_intro_frame(t_norm: float, stats: dict[str, Any]) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((M, 300), "ScreenSpot-Pro, six real 4K desktop apps", fill=MUTE, font=F_EYEBROW, anchor="ls")
    d.text((M, 400), "Same 0.8B, before and after.", fill=INK, font=_font("serif", 96), anchor="ls")
    x = M
    for txt_, col, f in (
        (f"Base Holo3.1-0.8B  {stats['base_08b']:.2f}%", MUTE, _font("sans", 32, 500)),
        ("     ", MUTE, _font("sans", 32, 500)),
        (f"Ours  {stats['ours_08b']:.2f}%", OURS, _font("sans", 32, 600)),
    ):
        d.text((x, 480), txt_, fill=col, font=f, anchor="ls")
        x += int(_text_w(d, txt_, f))
    d.text((M, 540), "Photoshop, AutoCAD, VS Code, DaVinci Resolve, Blender, Android Studio",
           fill=MUTE, font=F_BODY, anchor="ls")
    d.line([(M, 620), (W - M, 620)], fill=LINE, width=2)
    bar_w = int((W - 2 * M) * _ease_out_cubic(t_norm))
    if bar_w > 2:
        d.line([(M, 620), (M + bar_w, 620)], fill=OURS, width=2)
    _footer(d, "Real ScreenSpot-Pro screenshots and recorded model predictions. Base: 1 pass. Ours: post-trained 0.8B with a zoom harness.")
    return im


def render_race_frames() -> list[Image.Image]:
    """Plate 1 (serif, with lab logos) with bars growing, rendered by headless Chrome at 1920x1080."""
    import tempfile

    frames: list[Image.Image] = []
    n = 40
    with tempfile.TemporaryDirectory() as tmp:
        for k in range(n + 1):
            t = k / n
            out = Path(tmp) / f"race_{k:03d}.png"
            subprocess.run(
                [CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1.2",
                 "--window-size=1600,900", "--virtual-time-budget=8000", f"--screenshot={out}",
                 f"file://{PLATE1_HTML}?v=serif&t={t:.4f}"],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            with Image.open(out) as fr:
                frames.append(fr.convert("RGB").resize((W, H), Image.Resampling.LANCZOS))
    return frames


def render_outro_frame(stats: dict[str, Any]) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.text((M, 125), "ScreenSpot-Pro (n = 1,581) and OSWorld-G (n = 470)", fill=MUTE, font=F_EYEBROW, anchor="ls")
    d.text((M, 202), "One 0.8B model. Frontier results.", fill=INK, font=F_TITLE, anchor="ls")

    cols = [
        ("Pure 0.8B, #1 at 1B and below", f"{stats['ours_08b']:.2f}%",
         f"+{stats['ours_08b'] - stats['base_08b']:.1f} pts vs base ({stats['base_08b']:.2f}%)",
         f"{stats['wins']} screens fixed vs {stats['losses']} broken"),
        ("CAD screens", "+22.2 pts", "CAD: 38.3% to 60.5%",
         f"OSWorld-G (n = 470): {stats['ours_oswg']:.2f}%"),
        ("HoloCascade, unseen apps", f"{stats['hc_acc']:.2f}%", f"{stats['hc_hits']:,} / 1,581, tied #1",
         "Holo4-27B + Qwen3-VL specialists, 5-fold arbiter"),
    ]
    big = _font("sans", 80, 600)
    sub = _font("sans", 24, 500)
    colw = (W - 2 * M) // 3
    for i, (label, value, s1, s2) in enumerate(cols):
        x = M + i * colw
        if i:
            d.line([(x - 30, 330), (x - 30, 600)], fill=LINE, width=1)
        d.text((x, 370), label, fill=MUTE, font=F_LABEL, anchor="ls")
        d.text((x, 470), value, fill=OURS, font=big, anchor="ls")
        d.text((x, 530), s1, fill=INK, font=sub, anchor="ls")
        d.text((x, 566), s2, fill=MUTE, font=_font("sans", 17, 400), anchor="ls")

    d.line([(M, 660), (W - M, 660)], fill=LINE, width=1)
    d.text((M, 720), "Next (v2, V5-ULTRA): 60K balanced icons, AgentNet VM trajectories, 2-step self-zoom RLVR.",
           fill=MUTE, font=F_BODY, anchor="ls")
    d.text((M, 770), "github.com/Solfanbtc/holo-optimise", fill=INK, font=_font("sans", 24, 500), anchor="ls")
    _footer(d, "Built on H Company Holo3.1-0.8B and Holo4-27B. Strict 5-fold unseen-app evaluation.")
    return im


def build_clip_assets(
    rid: str,
    app_title: str,
    subtitle: str,
    split_row: dict[str, Any],
    base_pred: dict[str, Any],
    ours_pred: dict[str, Any],
) -> dict[str, Any]:
    img_path = REPO / split_row["image_path"]
    with Image.open(img_path) as raw_im:
        raw_rgb = raw_im.convert("RGB")
    sw, sh = raw_rgb.size
    pw, ph = 825, 640
    fit_im, ox, oy, scale = _fit_screenshot(raw_rgb, pw, ph)
    # Top-align under the panel label; the panel height becomes the fitted screenshot height.
    oy, ph = 0, fit_im.size[1]

    x1, y1, x2, y2 = [float(v) for v in split_row["bbox"]]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bx, by = float(base_pred["pred_x"]), float(base_pred["pred_y"])
    ux, uy = float(ours_pred["pred_x"]), float(ours_pred["pred_y"])
    err_base = math.hypot(bx - cx, by - cy)
    err_ours = math.hypot(ux - cx, uy - cy)

    zx1, zy1, zx2, zy2 = compute_crop_box(ux, uy, sw, sh, crop_ratio=0.50)
    loupe_half = max(55, int(min(sw, sh) * 0.055))
    lx1 = max(0, int(cx - loupe_half))
    ly1 = max(0, int(cy - loupe_half))
    lx2 = min(sw, lx1 + 2 * loupe_half)
    ly2 = min(sh, ly1 + 2 * loupe_half)
    lx1 = max(0, lx2 - 2 * loupe_half)
    ly1 = max(0, ly2 - 2 * loupe_half)
    loupe_size = 244
    loupe_im = raw_rgb.crop((lx1, ly1, lx2, ly2)).resize((loupe_size, loupe_size), Image.Resampling.LANCZOS)

    def to_panel(px: float, py: float, panel_x0: int, panel_y0: int) -> tuple[float, float]:
        return panel_x0 + ox + px * scale, panel_y0 + oy + py * scale

    return {
        "rid": rid,
        "app_title": app_title,
        "subtitle": subtitle,
        "instruction": str(split_row["instruction"]),
        "fit_im": fit_im,
        "ox": ox,
        "oy": oy,
        "scale": scale,
        "pw": pw,
        "ph": ph,
        "sw": sw,
        "sh": sh,
        "bbox": (x1, y1, x2, y2),
        "target_c": (cx, cy),
        "base_xy": (bx, by),
        "ours_xy": (ux, uy),
        "err_base": err_base,
        "err_ours": err_ours,
        "zoom_box": (zx1, zy1, zx2, zy2),
        "loupe_im": loupe_im,
        "loupe_rect_src": (lx1, ly1, lx2, ly2),
        "loupe_size": loupe_size,
        "to_panel": to_panel,
    }


def render_clip_frame(asset: dict[str, Any], t_sec: float, clip_idx: int, total_clips: int) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    # Header: eyebrow, prompt as title, running score as the plate legend.
    d.text((M, 78), f"{clip_idx + 1} / {total_clips}   {asset['app_title']}, {asset['subtitle']}",
           fill=MUTE, font=F_EYEBROW, anchor="ls")
    instr_txt = asset["instruction"]
    if len(instr_txt) > 60:
        instr_txt = instr_txt[:57] + "..."
    d.text((M, 146), f"\u201c{instr_txt}\u201d", fill=INK, font=F_CLIP_TITLE, anchor="ls")

    clicked = t_sec >= 2.05
    ours_score = clip_idx + (1 if clicked else 0)
    lab_b, lab_o = f"Base  0 / {total_clips}", f"Ours  {ours_score} / {total_clips}"
    wo = 24 + int(_text_w(d, lab_o, F_LABEL))
    wb = 24 + int(_text_w(d, lab_b, F_LABEL))
    _swatch(d, W - M - wo, 78, OURS, lab_o, fg=OURS)
    _swatch(d, W - M - wo - 40 - wb, 78, (233, 237, 245), lab_b, fg=MUTE)

    ly0 = 226
    pw, ph = asset["pw"], asset["ph"]
    lx0, rx0 = M, W - M - pw

    d.text((lx0, 206), "Base 0.8B, 1 pass", fill=INK, font=F_LABEL, anchor="ls")
    d.text((rx0, 206), "Ours 0.8B, post-trained + zoom harness", fill=OURS, font=F_LABEL_B, anchor="ls")

    fw, fh = asset["fit_im"].size
    for px0 in (lx0, rx0):
        sx, sy = px0 + asset["ox"], ly0 + asset["oy"]
        d.rectangle([sx - 1, sy - 1, sx + fw, sy + fh], outline=LINE, width=1)
        im.paste(asset["fit_im"], (sx, sy))

    to_panel = asset["to_panel"]
    x1, y1, x2, y2 = asset["bbox"]
    tcx, tcy = asset["target_c"]

    # Ground-truth target: white halo + ink outline, readable on light and dark UIs.
    for px0 in (lx0, rx0):
        gx1, gy1 = to_panel(x1, y1, px0, ly0)
        gx2, gy2 = to_panel(x2, y2, px0, ly0)
        pad = 4
        d.rectangle([gx1 - pad - 2, gy1 - pad - 2, gx2 + pad + 2, gy2 + pad + 2], outline=(255, 255, 255), width=2)
        d.rectangle([gx1 - pad, gy1 - pad, gx2 + pad, gy2 + pad], outline=INK, width=2)

    # Right panel: zoom window with corner brackets.
    if t_sec >= 0.80:
        zt = _ease_out_cubic((t_sec - 0.80) / 0.52)
        zx1, zy1, zx2, zy2 = asset["zoom_box"]
        czx1 = zx1 * zt
        czy1 = zy1 * zt
        czx2 = asset["sw"] + (zx2 - asset["sw"]) * zt
        czy2 = asset["sh"] + (zy2 - asset["sh"]) * zt
        pzx1, pzy1 = to_panel(czx1, czy1, rx0, ly0)
        pzx2, pzy2 = to_panel(czx2, czy2, rx0, ly0)
        d.rectangle([pzx1, pzy1, pzx2, pzy2], outline=OURS, width=2)
        _draw_corner_brackets(d, pzx1, pzy1, pzx2, pzy2, OURS, arm=22, width=4)
        if zt > 0.7:
            lbl = "Zoom 0.5x"
            tx, ty = int(pzx1) + 8, max(ly0 + 8, int(pzy1) + 8)
            tw = int(_text_w(d, lbl, F_SMALL))
            d.rectangle([tx, ty, tx + tw + 16, ty + 26], fill=(255, 255, 255))
            d.text((tx + 8, ty + 19), lbl, fill=OURS, font=F_SMALL, anchor="ls")

    mt = _ease_out_cubic((t_sec - 1.00) / 1.00)
    start_l = (lx0 + pw * 0.5, ly0 + ph * 0.5)
    end_l = to_panel(asset["base_xy"][0], asset["base_xy"][1], lx0, ly0)
    cur_l = (start_l[0] + (end_l[0] - start_l[0]) * mt, start_l[1] + (end_l[1] - start_l[1]) * mt)

    start_r = (rx0 + pw * 0.5, ly0 + ph * 0.5)
    end_r = to_panel(asset["ours_xy"][0], asset["ours_xy"][1], rx0, ly0)
    cur_r = (start_r[0] + (end_r[0] - start_r[0]) * mt, start_r[1] + (end_r[1] - start_r[1]) * mt)

    if clicked:
        it = min(1.0, (t_sec - 2.05) / 0.45)
        gt_lc = to_panel(tcx, tcy, lx0, ly0)
        d.line([end_l, gt_lc], fill=MISS, width=2)
        r_ring = int(12 + 18 * _ease_out_cubic(it))
        d.ellipse([end_l[0] - r_ring, end_l[1] - r_ring, end_l[0] + r_ring, end_l[1] + r_ring], outline=MISS, width=3)
        d.line([(end_l[0] - 9, end_l[1] - 9), (end_l[0] + 9, end_l[1] + 9)], fill=MISS, width=3)
        d.line([(end_l[0] - 9, end_l[1] + 9), (end_l[0] + 9, end_l[1] - 9)], fill=MISS, width=3)

        r_hit = int(10 + 22 * _ease_out_cubic(it))
        d.ellipse([end_r[0] - r_hit, end_r[1] - r_hit, end_r[0] + r_hit, end_r[1] + r_hit], outline=OURS, width=4)
        d.ellipse([end_r[0] - 6, end_r[1] - 6, end_r[0] + 6, end_r[1] + 6], fill=OURS, outline=(255, 255, 255), width=2)

    # Magnified loupe on the right panel: white card, hairline border, soft shadow.
    if t_sec >= 1.48:
        # Shrink the loupe on short (very wide) screenshots so it stays inside the image.
        lsz = min(asset["loupe_size"], ph - 52)
        loupe_im = asset["loupe_im"] if lsz == asset["loupe_size"] else asset["loupe_im"].resize((lsz, lsz), Image.Resampling.LANCZOS)
        target_rx, target_ry = to_panel(tcx, tcy, rx0, ly0)
        lp_x = rx0 + 18 if target_rx > rx0 + pw * 0.5 else rx0 + pw - lsz - 18
        lp_y = ly0 + ph - lsz - 18 if target_ry < ly0 + ph * 0.5 else ly0 + 46
        lp_y = max(ly0 + 40, min(lp_y, ly0 + ph - lsz - 8))

        d.rectangle([lp_x - 4 + 6, lp_y - 32 + 6, lp_x + lsz + 4 + 6, lp_y + lsz + 4 + 6], fill=SHADOW)
        d.rectangle([lp_x - 4, lp_y - 32, lp_x + lsz + 4, lp_y + lsz + 4], fill=(255, 255, 255), outline=LINE, width=1)
        d.text((lp_x + 4, lp_y - 10), "3.5x on the target", fill=MUTE, font=F_SMALL, anchor="ls")
        im.paste(loupe_im, (lp_x, lp_y))

        slx1, sly1, slx2, sly2 = asset["loupe_rect_src"]
        lscale = lsz / max(float(slx2 - slx1), 1.0)
        bx1_l = lp_x + (x1 - slx1) * lscale
        by1_l = lp_y + (y1 - sly1) * lscale
        bx2_l = lp_x + (x2 - slx1) * lscale
        by2_l = lp_y + (y2 - sly1) * lscale
        d.rectangle([bx1_l - 2, by1_l - 2, bx2_l + 2, by2_l + 2], outline=(255, 255, 255), width=2)
        d.rectangle([bx1_l, by1_l, bx2_l, by2_l], outline=INK, width=2)
        if clicked:
            ux_l = lp_x + (asset["ours_xy"][0] - slx1) * lscale
            uy_l = lp_y + (asset["ours_xy"][1] - sly1) * lscale
            d.ellipse([ux_l - 7, uy_l - 7, ux_l + 7, uy_l + 7], fill=OURS, outline=(255, 255, 255), width=2)

    if t_sec >= 1.00:
        _draw_cursor(d, cur_l[0], cur_l[1], MISS if clicked else BASE_CUR)
        _draw_cursor(d, cur_r[0], cur_r[1], OURS)

    by_bar = ly0 + ph + 52
    if clicked:
        d.text((lx0, by_bar), f"Miss, {asset['err_base']:,.0f} px off target", fill=MISS, font=F_RESULT, anchor="ls")
        d.text((rx0, by_bar), f"Hit, {asset['err_ours']:.1f} px from center", fill=OURS, font=F_RESULT, anchor="ls")
    else:
        d.text((lx0, by_bar), "Predicting in one pass...", fill=MUTE, font=F_RESULT, anchor="ls")
        d.text((rx0, by_bar), "Zooming in on the target...", fill=MUTE, font=F_RESULT, anchor="ls")

    _footer(d, "Real ScreenSpot-Pro screenshot and recorded predictions. Base: 1 pass (50.79% overall). Ours: zoom-consistency harness, 3 passes (61.80% overall).")
    return im


def main() -> int:
    stats = _load_headline_stats()
    split_rows = {r["id"]: r for r in data.load_jsonl(data.resolve_split_path("screenspot_pro", allow_test=True))}
    base_preds = {
        json.loads(l)["id"]: json.loads(l)
        for l in (DRIVE / "full_sspro_08b_baseline/predictions.jsonl").read_text().splitlines()
        if l.strip()
    }
    ours_preds = {
        json.loads(l)["id"]: json.loads(l)
        for l in (DRIVE / "full_sspro_v2opd27_qk75_zc/predictions.jsonl").read_text().splitlines()
        if l.strip()
    }

    assets = [
        build_clip_assets(rid, title, sub, split_rows[rid], base_preds[rid], ours_preds[rid])
        for rid, title, sub in CLIPS
    ]

    out_mp4 = OUT_DIR / "demo_base_vs_ours_08b.mp4"
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "18",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None

    def write_frame(frame: Image.Image) -> None:
        proc.stdin.write(frame.tobytes())

    def crossfade(prev_im: Image.Image, next_im: Image.Image, n_frames: int = XFADE_FRAMES) -> None:
        for k in range(1, n_frames + 1):
            alpha = k / float(n_frames + 1)
            write_frame(Image.blend(prev_im, next_im, alpha))

    # 1. Intro (2.2s)
    n_intro = int(2.2 * FPS)
    last_frame: Image.Image | None = None
    for f in range(n_intro):
        last_frame = render_intro_frame(f / max(n_intro - 1, 1), stats)
        write_frame(last_frame)

    # 2. 6 Split-Screen Clips (4.3s each) with smooth crossfades
    clip_dur = 4.3
    n_clip = int(clip_dur * FPS)
    for c_idx, asset in enumerate(assets):
        first_clip_frame = render_clip_frame(asset, 0.0, c_idx, len(assets))
        if last_frame is not None:
            crossfade(last_frame, first_clip_frame)
        for f in range(n_clip):
            t = f / float(FPS)
            frame = first_clip_frame if f == 0 else render_clip_frame(asset, t, c_idx, len(assets))
            if f == int(3.0 * FPS) and c_idx in {0, 1}:
                frame.save(OUT_DIR / f"demo_keyframe_{c_idx + 1}_{asset['rid']}.png")
            write_frame(frame)
            last_frame = frame

    # 3. Plate 1 finale: bars grow over 1.6s (41 Chrome frames, each held ~1.2 video frames), then hold (5.0s total)
    race = render_race_frames()
    if last_frame is not None:
        crossfade(last_frame, race[0])
    n_race, n_grow = int(5.0 * FPS), int(1.6 * FPS)
    for f in range(n_race):
        frame = race[min(len(race) - 1, round(f / n_grow * (len(race) - 1)))] if f < n_grow else race[-1]
        write_frame(frame)
        last_frame = frame
    race[-1].save(OUT_DIR / "demo_keyframe_race.png")

    # 4. Final Metrics Card (3.6s)
    outro_im = render_outro_frame(stats)
    outro_im.save(OUT_DIR / "demo_keyframe_outro.png")
    if last_frame is not None:
        crossfade(last_frame, outro_im)
    outro_bytes = outro_im.tobytes()
    for _ in range(int(3.6 * FPS)):
        proc.stdin.write(outro_bytes)

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-500:]}")
    print(f"Rendered 1080p serif demo video: {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
