#!/usr/bin/env python3
"""Try H Company's Holo-3.1-0.8B Base vs. Our Zero-Retrain Harness on YOUR OWN screenshot in 30 seconds.

Runs locally on Apple Silicon (MPS), NVIDIA GPU (CUDA), or CPU — using the official public
`Hcompany/Holo-3.1-0.8B` weights from HuggingFace (zero private checkpoints required).

Outputs:
  - Exact pixel coordinates & latency for both Base (1-pass) and Zero-Retrain Harness
    (Fast-Adaptive Zoom + Soft-Digit Expected-Value Decoding + Cyclic Top-Bar Roll)
  - A clean side-by-side comparison PNG showing both clicks on your screenshot.

Usage:
    python3 scripts/try_on_screenshot.py \
        --image path/to/screenshot.png \
        --prompt "Click the Export to PDF icon" \
        --out comparison.png
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from harness import models
from harness.eval_fast import _batched_generate, _make_upscaled_crop
from strategies.fast_adaptive import should_zoom_pass2


def _roll_vertical(im: Image.Image, shift_frac: float = 0.5) -> Image.Image:
    """Cyclic vertical roll to move top-12% toolbar icons into GatedDeltaNet's mid-screen sweet spot."""
    w, h = im.size
    dy = int(round(h * shift_frac)) % h
    if dy == 0:
        return im
    out = Image.new("RGB", (w, h))
    out.paste(im.crop((0, h - dy, w, h)), (0, 0))
    out.paste(im.crop((0, 0, w, h - dy)), (0, dy))
    return out


def _draw_crosshair(draw: ImageDraw.ImageDraw, x: float, y: float, color: tuple[int, int, int], label: str) -> None:
    r = 16
    draw.ellipse([x - r, y - r, x + r, y + r], outline=color, width=4)
    draw.ellipse([x - 4, y - 4, x + 4, y + 4], fill=color)
    draw.line([(x - r - 8, y), (x - r + 4, y)], fill=color, width=3)
    draw.line([(x + r - 4, y), (x + r + 8, y)], fill=color, width=3)
    draw.line([(x, y - r - 8), (x, y - r + 4)], fill=color, width=3)
    draw.line([(x, y + r - 4), (x, y + r + 8)], fill=color, width=3)
    draw.rounded_rectangle([x + 20, y - 16, x + 20 + len(label) * 9 + 18, y + 14], radius=6, fill=color)
    draw.text((x + 29, y - 8), label, fill=(255, 255, 255))


def run_comparison(
    image_path: Path,
    prompt: str,
    model_id: str,
    out_path: Path,
    enable_roll: bool = True,
) -> dict:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (device == "mps" or (device == "cuda" and torch.cuda.is_bf16_supported()))
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    print(f"Loading {model_id} on {device} ({dtype})...")
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        use_kernels=False,
    )
    if device == "mps":
        model = model.to(device)
    model.eval()

    with Image.open(image_path) as raw:
        im = raw.convert("RGB")
    w, h = im.size

    # 1. Base 1-pass (standard greedy decoding)
    t0 = time.perf_counter()
    t_base, lp_base, _, _, _ = _batched_generate(model, processor, [im], [prompt], device, soft_digit=False)
    bx, by = models.parse_coordinates(t_base[0], w, h)
    bx = bx if bx is not None else w * 0.5
    by = by if by is not None else h * 0.5
    base_ms = (time.perf_counter() - t0) * 1000.0

    # 2. Zero-Retrain Harness (Soft-Digit + Fast-Adaptive Zoom + Cyclic Top-Bar Roll)
    t1 = time.perf_counter()
    t_p1, lp_p1, _, _, _ = _batched_generate(model, processor, [im], [prompt], device, soft_digit=True)
    px, py = models.parse_coordinates(t_p1[0], w, h)
    px = px if px is not None else w * 0.5
    py = py if py is not None else h * 0.5
    best_lp = lp_p1[0]
    passes = 1

    # Optional cyclic vertical roll if Pass 1 lands in GatedDeltaNet's top-12% blindspot or has low confidence
    if enable_roll and (py / max(h, 1) < 0.14 or should_zoom_pass2(best_lp)):
        rolled = _roll_vertical(im, 0.5)
        t_roll, lp_roll, _, _, _ = _batched_generate(model, processor, [rolled], [prompt], device, soft_digit=True)
        rx, ry = models.parse_coordinates(t_roll[0], w, h)
        passes += 1
        if rx is not None and ry is not None and lp_roll[0] > best_lp:
            px = rx
            py = (ry - int(round(h * 0.5))) % h
            best_lp = lp_roll[0]

    # Adaptive 0.5x zoom refinement when Pass 1 confidence isn't saturated
    zoom_box = None
    if should_zoom_pass2(best_lp):
        crop_im, box = _make_upscaled_crop(im, px, py, crop_ratio=0.50, resize_to_origin=False)
        t_z, _, _, _, _ = _batched_generate(model, processor, [crop_im], [prompt], device, soft_digit=True)
        cw, ch = crop_im.size
        zx, zy = models.parse_coordinates(t_z[0], cw, ch)
        passes += 1
        if zx is not None and zy is not None:
            x1, y1, x2, y2 = box
            px = x1 + (zx / max(cw, 1.0)) * (x2 - x1)
            py = y1 + (zy / max(ch, 1.0)) * (y2 - y1)
            zoom_box = box
    harness_ms = (time.perf_counter() - t1) * 1000.0

    # Render clean white-background side-by-side comparison PNG
    left = im.copy()
    right = im.copy()
    dl = ImageDraw.Draw(left)
    dr = ImageDraw.Draw(right)
    _draw_crosshair(dl, bx, by, (185, 28, 28), f"BASE ({int(bx)}, {int(by)})")
    if zoom_box is not None:
        dr.rectangle(zoom_box, outline=(14, 107, 99), width=4)
    _draw_crosshair(dr, px, py, (200, 75, 36), f"HARNESS ({int(px)}, {int(py)})")

    # Fit cleanly to max width 1920 side-by-side
    panel_w = min(920, w)
    scale = panel_w / float(w)
    panel_h = int(round(h * scale))
    left_s = left.resize((panel_w, panel_h), Image.Resampling.LANCZOS)
    right_s = right.resize((panel_w, panel_h), Image.Resampling.LANCZOS)

    pad = 24
    header_h = 72
    canvas = Image.new("RGB", (panel_w * 2 + pad * 3, panel_h + header_h + pad * 2), (255, 255, 255))
    dc = ImageDraw.Draw(canvas)
    dc.text((pad, 16), f'Prompt: "{prompt}"  |  Model: {model_id}', fill=(17, 19, 24))
    dc.text((pad, 44), f"Base 1-pass: ({bx:.1f}, {by:.1f}) · {base_ms:.0f} ms", fill=(185, 28, 28))
    dc.text((panel_w + pad * 2, 44), f"Zero-Retrain Harness ({passes} passes): ({px:.1f}, {py:.1f}) · {harness_ms:.0f} ms", fill=(200, 75, 36))
    canvas.paste(left_s, (pad, header_h))
    canvas.paste(right_s, (panel_w + pad * 2, header_h))
    canvas.save(out_path)

    res = {
        "image": str(image_path),
        "size": [w, h],
        "prompt": prompt,
        "base": {"x": round(bx, 1), "y": round(by, 1), "latency_ms": round(base_ms, 1)},
        "harness": {"x": round(px, 1), "y": round(py, 1), "passes": passes, "latency_ms": round(harness_ms, 1)},
        "saved_comparison": str(out_path),
    }
    print(f"Base 1-pass     : ({bx:.1f}, {by:.1f}) in {base_ms:.0f} ms")
    print(f"Harness ({passes} pass): ({px:.1f}, {py:.1f}) in {harness_ms:.0f} ms")
    print(f"Saved visual    : {out_path}")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare Base Holo-3.1-0.8B vs. Zero-Retrain Harness on any screenshot.")
    ap.add_argument("--image", type=Path, required=True, help="Path to any PNG/JPG screenshot")
    ap.add_argument("--prompt", type=str, required=True, help='UI target instruction, e.g. "add new layer"')
    ap.add_argument("--model", type=str, default="Hcompany/Holo-3.1-0.8B", help="HuggingFace model ID or local checkpoint")
    ap.add_argument("--out", type=Path, default=Path("holo_base_vs_harness.png"), help="Output comparison PNG path")
    ap.add_argument("--no-roll", action="store_true", help="Disable cyclic vertical roll")
    args = ap.parse_args()
    run_comparison(args.image, args.prompt, args.model, args.out, enable_roll=not args.no_roll)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
