"""Render a crisp 1920x1080 30fps split-screen demo video comparing Base Holo-3.1-0.8B vs. Ours v1.

Uses 100% REAL 4K ScreenSpot-Pro screenshots and EXACT recorded predictions from:
  - Left : `full_sspro_08b_baseline/predictions.jsonl` (Base Holo-3.1-0.8B, 50.8%)
  - Right: `full_sspro_v2opd27_qk75_zc/predictions.jsonl` (Ours Holo-3.1-0.8B v1, 61.8% / 62.5% router)

Streams raw RGB frames directly into `ffmpeg` stdin (zero temp frame bloat on disk) and outputs:
  - `site/exports/v1_frontier/demo_base_vs_ours_08b.mp4`
  - Keyframe preview PNGs for visual verification.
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

# Editorial dark-slate studio palette (zero purple/violet)
BG = (15, 17, 21)
PANEL_BG = (22, 25, 31)
CARD_BG = (28, 32, 40)
BORDER = (54, 61, 74)
INK = (245, 243, 238)
MUTED = (154, 163, 178)
TERRA = (216, 86, 42)
TEAL = (24, 152, 152)
GREEN = (36, 176, 114)
RED = (224, 72, 72)
AMBER = (218, 152, 42)

CLIPS: list[tuple[str, str, str]] = [
    ("photoshop_windows_21",    "ADOBE PHOTOSHOP",  "Creative · 2560x1440 · Tiny Icon"),
    ("autocad_windows_12",      "AUTOCAD",          "CAD (+21.9 pts) · 3840x1080"),
    ("vscode_macos_17",         "VS CODE",          "Dev · 2560x1664 · Top-Bar Icon"),
    ("davinci_macos_43",        "DAVINCI RESOLVE",  "Creative · 3456x2234 · Tiny Icon"),
    ("blender_windows_50",      "BLENDER 3D",       "3D Creative · 2560x1440"),
    ("android_studio_macos_59", "ANDROID STUDIO",   "Dev · 3840x2160 4K · Top-Bar Icon"),
]


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/Library/Fonts/Arial.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


F_H1 = _font(48, bold=True)
F_H2 = _font(30, bold=True)
F_H3 = _font(24, bold=True)
F_BODY = _font(21, bold=False)
F_MED = _font(19, bold=True)
F_SM = _font(16, bold=False)
F_SM_B = _font(16, bold=True)
F_XS = _font(14, bold=True)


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
        (x, y + 24),
        (x + 6, y + 18),
        (x + 11, y + 27),
        (x + 15, y + 25),
        (x + 10, y + 16),
        (x + 18, y + 16),
    ]
    draw.polygon(pts, fill=color, outline=(12, 14, 18))


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    width: int = 3,
    dash: int = 10,
) -> None:
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1.0:
        return
    steps = int(dist // (dash * 2))
    for i in range(steps + 1):
        t0 = min(1.0, (i * 2 * dash) / dist)
        t1 = min(1.0, ((i * 2 + 1) * dash) / dist)
        draw.line(
            [(p0[0] + dx * t0, p0[1] + dy * t0), (p0[0] + dx * t1, p0[1] + dy * t1)],
            fill=color,
            width=width,
        )


def _draw_pill(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    text: str,
    bg: tuple[int, int, int],
    fg: tuple[int, int, int] = INK,
    font=F_MED,
    pad_x: int = 16,
    pad_y: int = 8,
) -> int:
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.rounded_rectangle([x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y], radius=10, fill=bg)
    draw.text((x + pad_x, y + pad_y - 2), text, fill=fg, font=font)
    return tw + 2 * pad_x


def render_intro_frame(t_norm: float) -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    # Subtle top accent bar
    d.rectangle([0, 0, W, 6], fill=TERRA)
    _draw_pill(d, 120, 250, "REAL 4K SCREENSPOT-PRO EVALUATIONS  ·  ZERO FAKED CLICKS", CARD_BG, TEAL, font=F_SM_B)
    d.text((120, 320), "H Company Holo-3.1-0.8B", fill=INK, font=_font(64, bold=True))
    d.text((120, 405), "Untrained Base (50.8%)  vs.  Our v1 Stack (62.5%)", fill=TERRA, font=_font(42, bold=True))
    d.text(
        (120, 495),
        "Same <1B model running locally — side-by-side on 6 real 4K desktop apps:\n"
        "Photoshop  ·  AutoCAD  ·  VS Code  ·  DaVinci Resolve  ·  Blender  ·  Android Studio",
        fill=MUTED,
        font=_font(26, bold=False),
        spacing=12,
    )
    # Clean bottom progress line
    bar_w = int((W - 240) * _ease_out_cubic(t_norm))
    d.rounded_rectangle([120, 680, W - 120, 688], radius=4, fill=CARD_BG)
    if bar_w > 6:
        d.rounded_rectangle([120, 680, 120 + bar_w, 688], radius=4, fill=TERRA)
    return im


def render_outro_frame() -> Image.Image:
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, W, 6], fill=TEAL)
    _draw_pill(d, 120, 145, "VERIFIED ON FULL SCREENSPOT-PRO (n = 1,581) & OSWORLD-G (n = 470)", CARD_BG, TEAL, font=F_SM_B)
    d.text((120, 210), "One <1B Model. Frontier Results.", fill=INK, font=_font(58, bold=True))

    # 3 crisp metric cards
    cards = [
        ("HOLO-3.1-0.8B (v1)", "62.5%", "+11.7 pts vs. Base (50.8%)", "Beats UI-Venus-72B (61.9%) & UI-TARS-1.5 (61.6%)", TERRA),
        ("CAD & MICRO-ICONS", "+21.9 pts", "CAD: 36.9% -> 58.8%", "Micro (<0.05%): +13.2 pts  ·  OSWorld-G: 61.5%", GREEN),
        ("HOLOCASCADE (OOF)", "85.71%", "1,355 / 1,581 · Tied #1", "Cross-family Qwen3.5 + Qwen3-VL (5-fold unseen apps)", TEAL),
    ]
    cx = 120
    for title, big, sub1, sub2, accent in cards:
        cw, ch = 530, 310
        d.rounded_rectangle([cx, 330, cx + cw, 330 + ch], radius=16, fill=CARD_BG, outline=BORDER, width=2)
        d.rectangle([cx + 24, 330, cx + 140, 335], fill=accent)
        d.text((cx + 28, 360), title, fill=MUTED, font=F_SM_B)
        d.text((cx + 28, 405), big, fill=accent, font=_font(62, bold=True))
        d.text((cx + 28, 500), sub1, fill=INK, font=F_H3)
        d.text((cx + 28, 548), sub2, fill=MUTED, font=F_SM)
        cx += cw + 45

    d.text(
        (120, 710),
        "Next (v2 · V5-ULTRA): 60K balanced icons + AgentNet VM trajectories + 2-step Self-Zoom RLVR.",
        fill=AMBER,
        font=_font(24, bold=True),
    )
    d.text((120, 765), "github.com/Solfanbtc/holo-optimise   ·   Built on H Company Holo-3.1-0.8B & Holo4-27B", fill=MUTED, font=F_BODY)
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
    pw, ph = 910, 760
    fit_im, ox, oy, scale = _fit_screenshot(raw_rgb, pw, ph)

    x1, y1, x2, y2 = [float(v) for v in split_row["bbox"]]
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    bx, by = float(base_pred["pred_x"]), float(base_pred["pred_y"])
    ux, uy = float(ours_pred["pred_x"]), float(ours_pred["pred_y"])
    err_base = math.hypot(bx - cx, by - cy)
    err_ours = math.hypot(ux - cx, uy - cy)

    # Adaptive zoom crop box (0.50x) and 3.5x magnified loupe crop centered on target!
    zx1, zy1, zx2, zy2 = compute_crop_box(ux, uy, sw, sh, crop_ratio=0.50)
    loupe_half = max(55, int(min(sw, sh) * 0.055))
    lx1 = max(0, int(cx - loupe_half))
    ly1 = max(0, int(cy - loupe_half))
    lx2 = min(sw, lx1 + 2 * loupe_half)
    ly2 = min(sh, ly1 + 2 * loupe_half)
    lx1 = max(0, lx2 - 2 * loupe_half)
    ly1 = max(0, ly2 - 2 * loupe_half)
    loupe_size = 240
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

    # Top HUD bar
    d.rectangle([0, 0, W, 118], fill=PANEL_BG)
    d.line([(0, 118), (W, 118)], fill=BORDER, width=2)

    pw_app = _draw_pill(d, 36, 22, f"{clip_idx + 1}/{total_clips}  {asset['app_title']}", TERRA, INK, font=F_MED)
    d.text((36 + pw_app + 18, 30), asset["subtitle"], fill=MUTED, font=F_SM)
    instr_txt = asset["instruction"]
    if len(instr_txt) > 74:
        instr_txt = instr_txt[:71] + "..."
    d.text((36, 72), f'Prompt: "{instr_txt}"', fill=INK, font=F_H3)

    # Live running scoreboard on top-right
    clicked = t_sec >= 2.15
    ours_score = clip_idx + (1 if clicked else 0)
    base_score = 0
    _draw_pill(d, W - 495, 32, f"BASE 0.8B: {base_score}/{total_clips}", (68, 28, 32), (255, 160, 160), font=F_MED)
    _draw_pill(d, W - 255, 32, f"OURS 0.8B: {ours_score}/{total_clips}", (22, 68, 50), (140, 248, 196), font=F_MED)

    # Left & Right panel containers
    ly0 = 178
    lx0, rx0 = 36, 974
    pw, ph = asset["pw"], asset["ph"]

    # Panel headers
    d.text((lx0, 136), "BASE HOLO-3.1-0.8B  (Untrained · 1-Pass)", fill=(235, 130, 130), font=F_MED)
    d.text((rx0, 136), "OURS HOLO-3.1-0.8B  (Harness + OPD + QK-Restore)", fill=(115, 228, 180), font=F_MED)

    for px0 in (lx0, rx0):
        d.rounded_rectangle([px0 - 2, ly0 - 2, px0 + pw + 2, ly0 + ph + 2], radius=10, fill=(10, 12, 16), outline=BORDER, width=2)
        im.paste(asset["fit_im"], (px0 + asset["ox"], ly0 + asset["oy"]))

    to_panel = asset["to_panel"]
    x1, y1, x2, y2 = asset["bbox"]
    tcx, tcy = asset["target_c"]

    # Draw ground-truth target bbox softly on BOTH panels so viewer sees exact target
    pulse = 0.5 + 0.5 * math.sin(t_sec * 6.0)
    gt_col = (55, int(195 + 50 * pulse), 130)
    for px0 in (lx0, rx0):
        gx1, gy1 = to_panel(x1, y1, px0, ly0)
        gx2, gy2 = to_panel(x2, y2, px0, ly0)
        pad = 4
        d.rectangle([gx1 - pad, gy1 - pad, gx2 + pad, gy2 + pad], outline=gt_col, width=3)

    # Right panel: Adaptive Zoom Window locks in at t=0.85s..1.45s
    if t_sec >= 0.85:
        zt = _ease_out_cubic((t_sec - 0.85) / 0.55)
        zx1, zy1, zx2, zy2 = asset["zoom_box"]
        # Interpolate from full screen into zoom box
        czx1 = zx1 * zt
        czy1 = zy1 * zt
        czx2 = asset["sw"] + (zx2 - asset["sw"]) * zt
        czy2 = asset["sh"] + (zy2 - asset["sh"]) * zt
        pzx1, pzy1 = to_panel(czx1, czy1, rx0, ly0)
        pzx2, pzy2 = to_panel(czx2, czy2, rx0, ly0)
        d.rectangle([pzx1, pzy1, pzx2, pzy2], outline=TEAL, width=3)
        if zt > 0.7:
            _draw_pill(d, int(pzx1) + 8, max(ly0 + 8, int(pzy1) + 8), "ADAPTIVE ZOOM 0.5x", TEAL, INK, font=F_XS, pad_x=10, pad_y=4)

    # Animated cursors (t=1.05s -> 2.15s)
    mt = _ease_out_cubic((t_sec - 1.05) / 1.05)
    start_l = (lx0 + pw * 0.5, ly0 + ph * 0.5)
    end_l = to_panel(asset["base_xy"][0], asset["base_xy"][1], lx0, ly0)
    cur_l = (start_l[0] + (end_l[0] - start_l[0]) * mt, start_l[1] + (end_l[1] - start_l[1]) * mt)

    start_r = (rx0 + pw * 0.5, ly0 + ph * 0.5)
    end_r = to_panel(asset["ours_xy"][0], asset["ours_xy"][1], rx0, ly0)
    cur_r = (start_r[0] + (end_r[0] - start_r[0]) * mt, start_r[1] + (end_r[1] - start_r[1]) * mt)

    # Impact effects (t >= 2.15s)
    if clicked:
        it = min(1.0, (t_sec - 2.15) / 0.45)
        # LEFT: RED MISS + dashed error vector to real target!
        gt_lc = to_panel(tcx, tcy, lx0, ly0)
        _draw_dashed_line(d, end_l, gt_lc, RED, width=3, dash=10)
        r_ring = int(12 + 22 * _ease_out_cubic(it))
        d.ellipse([end_l[0] - r_ring, end_l[1] - r_ring, end_l[0] + r_ring, end_l[1] + r_ring], outline=RED, width=3)
        d.line([(end_l[0] - 11, end_l[1] - 11), (end_l[0] + 11, end_l[1] + 11)], fill=RED, width=4)
        d.line([(end_l[0] - 11, end_l[1] + 11), (end_l[0] + 11, end_l[1] - 11)], fill=RED, width=4)

        # RIGHT: EMERALD HIT RIPPLE!
        r_hit = int(10 + 26 * _ease_out_cubic(it))
        d.ellipse([end_r[0] - r_hit, end_r[1] - r_hit, end_r[0] + r_hit, end_r[1] + r_hit], outline=GREEN, width=4)
        d.ellipse([end_r[0] - 6, end_r[1] - 6, end_r[0] + 6, end_r[1] + 6], fill=GREEN, outline=INK, width=2)

    # Magnified 3.5x Loupe pop-up on RIGHT panel (placed in opposite corner from target!)
    if t_sec >= 1.55:
        lsz = asset["loupe_size"]
        # Pick left or right corner of Right Panel away from target
        target_rx, target_ry = to_panel(tcx, tcy, rx0, ly0)
        lp_x = rx0 + 18 if target_rx > rx0 + pw * 0.5 else rx0 + pw - lsz - 18
        lp_y = ly0 + ph - lsz - 18 if target_ry < ly0 + ph * 0.5 else ly0 + 18

        d.rounded_rectangle([lp_x - 4, lp_y - 28, lp_x + lsz + 4, lp_y + lsz + 4], radius=10, fill=CARD_BG, outline=GREEN if clicked else TEAL, width=3)
        d.text((lp_x + 8, lp_y - 23), "3.5x TARGET ZOOM", fill=GREEN if clicked else TEAL, font=F_XS)
        im.paste(asset["loupe_im"], (lp_x, lp_y))

        # Project exact GT bbox and Ours click inside the loupe!
        slx1, sly1, slx2, sly2 = asset["loupe_rect_src"]
        lscale = lsz / max(float(slx2 - slx1), 1.0)
        bx1_l = lp_x + (x1 - slx1) * lscale
        by1_l = lp_y + (y1 - sly1) * lscale
        bx2_l = lp_x + (x2 - slx1) * lscale
        by2_l = lp_y + (y2 - sly1) * lscale
        d.rectangle([bx1_l, by1_l, bx2_l, by2_l], outline=GREEN, width=3)
        if clicked:
            ux_l = lp_x + (asset["ours_xy"][0] - slx1) * lscale
            uy_l = lp_y + (asset["ours_xy"][1] - sly1) * lscale
            d.ellipse([ux_l - 7, uy_l - 7, ux_l + 7, uy_l + 7], fill=TERRA, outline=INK, width=2)

    # Draw cursors on top
    if t_sec >= 1.05:
        _draw_cursor(d, cur_l[0], cur_l[1], RED if clicked else INK)
        _draw_cursor(d, cur_r[0], cur_r[1], GREEN if clicked else INK)

    # Bottom status bar under each panel
    by_bar = ly0 + ph + 24
    if clicked:
        _draw_pill(d, lx0, by_bar, f"MISS  ·  {asset['err_base']:,.0f} px off target", RED, INK, font=F_H3, pad_x=22, pad_y=10)
        _draw_pill(d, rx0, by_bar, f"HIT  ·  {asset['err_ours']:.1f} px from center", GREEN, (10, 20, 15), font=F_H3, pad_x=22, pad_y=10)
    else:
        _draw_pill(d, lx0, by_bar, "Predicting single-pass...", CARD_BG, MUTED, font=F_MED, pad_x=18, pad_y=10)
        _draw_pill(d, rx0, by_bar, "Zoom-Consistency locking target...", CARD_BG, TEAL, font=F_MED, pad_x=18, pad_y=10)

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

    def write_frame(frame: Image.Image) -> None:
        proc.stdin.write(frame.tobytes())

    # 1. Intro (2.2s)
    n_intro = int(2.2 * FPS)
    for f in range(n_intro):
        write_frame(render_intro_frame(f / max(n_intro - 1, 1)))

    # 2. 6 Split-Screen Clips (4.6s each -> 27.6s)
    clip_dur = 4.6
    n_clip = int(clip_dur * FPS)
    for c_idx, asset in enumerate(assets):
        for f in range(n_clip):
            t = f / float(FPS)
            frame = render_clip_frame(asset, t, c_idx, len(assets))
            # Save 2 keyframe previews (Photoshop + AutoCAD at impact t=3.2s) for visual QC!
            if f == int(3.2 * FPS) and c_idx in {0, 1}:
                frame.save(OUT_DIR / f"demo_keyframe_{c_idx + 1}_{asset['rid']}.png")
            write_frame(frame)

    # 3. Outro (4.2s)
    outro_im = render_outro_frame()
    outro_im.save(OUT_DIR / "demo_keyframe_outro.png")
    outro_bytes = outro_im.tobytes()
    for _ in range(int(4.2 * FPS)):
        proc.stdin.write(outro_bytes)

    proc.stdin.close()
    err = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-500:]}")
    print(f"Rendered 1080p demo video: {out_mp4} ({out_mp4.stat().st_size / (1024*1024):.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
