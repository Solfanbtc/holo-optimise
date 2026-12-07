"""Render a studio-grade 1920x1080 30fps split-screen demo video comparing Base Holo-3.1-0.8B vs. Ours.

Uses 100% REAL 4K ScreenSpot-Pro screenshots and EXACT recorded predictions from:
  - Left : `full_sspro_08b_baseline/predictions.jsonl` (Base Holo-3.1-0.8B, 50.8%)
  - Right: `full_sspro_v2opd27_qk75_zc/predictions.jsonl` (Ours Holo-3.1-0.8B v1)

Layout: the two screenshots edge to edge (base left, ours right), one caption line under each half,
hard cuts between the 6 clips. Same palette and fonts as the serif benchmark plates.
Streams raw RGB frames directly into `ffmpeg` stdin (zero temp disk bloat).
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

# "Serif bleu" plate system (design/benchmark-options).
BG = (255, 255, 255)
INK = (17, 19, 24)
MUTE = (138, 143, 152)
FAINT = (179, 183, 190)
OURS = (30, 63, 216)
MISS = (181, 64, 42)
BASE_CUR = (150, 155, 165)
GAP = 2  # white gutter between the two screenshots
HALF_W = (W - GAP) // 2

FONT_DIR = REPO / "design" / "benchmark-options" / "fonts"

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


F_CAPTION = _font("sans", 22, 500)
F_CAPTION_B = _font("sans", 22, 600)
F_PROMPT = _font("sans", 20, 400)
F_FOOT = _font("sans", 14, 400)


def _ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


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
    pw, ph = HALF_W, 760
    fit_im, ox, oy, scale = _fit_screenshot(raw_rgb, pw, ph)
    # The panel is the fitted screenshot itself (edge to edge horizontally).
    oy, ph = 0, fit_im.size[1]

    x1, y1, x2, y2 = [float(v) for v in split_row["bbox"]]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bx, by = float(base_pred["pred_x"]), float(base_pred["pred_y"])
    ux, uy = float(ours_pred["pred_x"]), float(ours_pred["pred_y"])
    err_base = math.hypot(bx - cx, by - cy)
    err_ours = math.hypot(ux - cx, uy - cy)

    zx1, zy1, zx2, zy2 = compute_crop_box(ux, uy, sw, sh, crop_ratio=0.50)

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
        "to_panel": to_panel,
    }


def render_clip_frame(asset: dict[str, Any], t_sec: float) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)

    pw, ph = asset["pw"], asset["ph"]
    cap_h = 96
    ly0 = (H - ph - cap_h) // 2
    lx0, rx0 = 0, HALF_W + GAP
    for px0 in (lx0, rx0):
        im.paste(asset["fit_im"], (px0 + asset["ox"], ly0))

    to_panel = asset["to_panel"]
    x1, y1, x2, y2 = asset["bbox"]
    tcx, tcy = asset["target_c"]
    clicked = t_sec >= 2.05

    # Ground-truth target: white halo + ink outline, readable on light and dark UIs.
    for px0 in (lx0, rx0):
        gx1, gy1 = to_panel(x1, y1, px0, ly0)
        gx2, gy2 = to_panel(x2, y2, px0, ly0)
        d.rectangle([gx1 - 6, gy1 - 6, gx2 + 6, gy2 + 6], outline=(255, 255, 255), width=2)
        d.rectangle([gx1 - 4, gy1 - 4, gx2 + 4, gy2 + 4], outline=INK, width=2)

    # Right half: the zoom window closing in, drawn as corner brackets only.
    if t_sec >= 0.80:
        zt = _ease_out_cubic((t_sec - 0.80) / 0.52)
        zx1, zy1, zx2, zy2 = asset["zoom_box"]
        pzx1, pzy1 = to_panel(zx1 * zt, zy1 * zt, rx0, ly0)
        pzx2, pzy2 = to_panel(asset["sw"] + (zx2 - asset["sw"]) * zt, asset["sh"] + (zy2 - asset["sh"]) * zt, rx0, ly0)
        _draw_corner_brackets(d, pzx1, pzy1, pzx2, pzy2, OURS, arm=26, width=4)

    mt = _ease_out_cubic((t_sec - 1.00) / 1.00)
    start_l = (lx0 + pw * 0.5, ly0 + ph * 0.5)
    end_l = to_panel(asset["base_xy"][0], asset["base_xy"][1], lx0, ly0)
    cur_l = (start_l[0] + (end_l[0] - start_l[0]) * mt, start_l[1] + (end_l[1] - start_l[1]) * mt)
    start_r = (rx0 + pw * 0.5, ly0 + ph * 0.5)
    end_r = to_panel(asset["ours_xy"][0], asset["ours_xy"][1], rx0, ly0)
    cur_r = (start_r[0] + (end_r[0] - start_r[0]) * mt, start_r[1] + (end_r[1] - start_r[1]) * mt)

    if clicked:
        it = _ease_out_cubic((t_sec - 2.05) / 0.45)
        d.line([end_l, to_panel(tcx, tcy, lx0, ly0)], fill=MISS, width=2)
        r = int(12 + 16 * it)
        d.ellipse([end_l[0] - r, end_l[1] - r, end_l[0] + r, end_l[1] + r], outline=MISS, width=3)
        r = int(10 + 20 * it)
        d.ellipse([end_r[0] - r, end_r[1] - r, end_r[0] + r, end_r[1] + r], outline=OURS, width=4)

    if t_sec >= 1.00:
        _draw_cursor(d, cur_l[0], cur_l[1], MISS if clicked else BASE_CUR)
        _draw_cursor(d, cur_r[0], cur_r[1], OURS)

    # One caption line under each half, then the prompt.
    cy = ly0 + ph + 46
    for x0, name, col, f, res in (
        (lx0 + 32, "Base 0.8B", INK, F_CAPTION, f"Miss, {asset['err_base']:,.0f} px off" if clicked else ""),
        (rx0 + 32, "Ours 0.8B", OURS, F_CAPTION_B, f"Hit, {asset['err_ours']:.1f} px" if clicked else ""),
    ):
        d.text((x0, cy), name, fill=col, font=f, anchor="ls")
        if res:
            d.text((x0 + _text_w(d, name, f) + 18, cy), res, fill=MISS if col == INK else OURS, font=F_CAPTION, anchor="ls")
    d.text((lx0 + 32, cy + 36), f"{asset['app_title']}   \u201c{asset['instruction']}\u201d", fill=MUTE, font=F_PROMPT, anchor="ls")
    d.text((lx0 + 32, H - 28), "ScreenSpot-Pro, recorded predictions. Base: 1 pass. Ours: post-trained, zoom harness, 3 passes.",
           fill=FAINT, font=F_FOOT, anchor="ls")
    return im


def main() -> int:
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

    # 6 clips of 4.3s, hard cuts.
    n_clip = int(4.3 * FPS)
    for c_idx, asset in enumerate(assets):
        for f in range(n_clip):
            frame = render_clip_frame(asset, f / float(FPS))
            if f == int(3.0 * FPS) and c_idx in {0, 1}:
                frame.save(OUT_DIR / f"demo_keyframe_{c_idx + 1}_{asset['rid']}.png")
            proc.stdin.write(frame.tobytes())

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-500:]}")
    print(f"Rendered 1080p side-by-side demo video: {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
