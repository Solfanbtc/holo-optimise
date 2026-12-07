"""Visual proof generator for GUI grounding runs.

Two modes:

* ``cards`` (default, legacy CLI): one annotated screenshot per example, GT bbox, baseline
  click and optional candidate click.
* ``gallery``: 4K triptych cards "Image -> Crop 2x -> Snap 0.25x" for publication. The full
  screenshot, a 2x crop (window = 1/2 of the screen side) and a snap (window = 1/4 of the
  screen side) centred on the target, with GT (green box), baseline click (red) and our click
  (teal), plus the Zoom Consistency score of our run. Writes 4K PNGs, web JPEGs and an
  index.json consumed by site/gallery.html.

    uv run python -m analysis.visualize gallery \\
        --baseline <drive>/full_sspro_08b_baseline/predictions.jsonl \\
        --candidate <drive>/full_sspro_v2opd27_qk75_zc/predictions.jsonl \\
        --split screenspot_pro --allow-test --limit 12
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from harness import data

REPO = Path(__file__).resolve().parent.parent

# Palette shared with site/screenshots.html (no purple).
GT_GREEN = (22, 163, 74)
BASE_RED = (220, 38, 38)
OURS_TEAL = (15, 118, 110)
VERMILION = (217, 78, 31)
INK = (17, 24, 39)
MUTED = (107, 114, 128)
RULE = (229, 231, 235)
WHITE = (255, 255, 255)

FONT_DIRS = [Path.home() / "Library" / "Fonts", Path("/Library/Fonts"), Path("/usr/share/fonts/truetype/inter")]


def _font(weight: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for d in FONT_DIRS:
        p = d / f"Inter-{weight}.ttf"
        if p.exists():
            return ImageFont.truetype(str(p), size)
    for fallback in ("/System/Library/Fonts/HelveticaNeue.ttc", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(fallback).exists():
            return ImageFont.truetype(fallback, size)
    return ImageFont.load_default(size)


def _mono(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("/System/Library/Fonts/Menlo.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default(size)


def _has_click(pred: dict[str, Any] | None) -> bool:
    return bool(pred) and pred.get("pred_x") is not None and pred.get("pred_y") is not None


def _draw_crosshair(draw: ImageDraw.ImageDraw, x: float, y: float, color: tuple[int, int, int], size: int = 18, width: int = 3) -> None:
    ix, iy = int(round(x)), int(round(y))
    r = max(4, size // 2)
    draw.ellipse((ix - r, iy - r, ix + r, iy + r), outline=WHITE, width=width + 4)
    draw.ellipse((ix - r, iy - r, ix + r, iy + r), outline=color, width=width)
    draw.line((ix - size, iy, ix + size, iy), fill=color, width=width)
    draw.line((ix, iy - size, ix, iy + size), fill=color, width=width)


# ---------------------------------------------------------------------------------------------
# Legacy mode: one annotated card per example
# ---------------------------------------------------------------------------------------------
def render_comparison_card(
    image: Image.Image,
    bbox: list[int],
    instruction: str,
    base_pred: dict[str, Any],
    cand_pred: dict[str, Any] | None = None,
    max_width: int = 1600,
) -> Image.Image:
    """Annotate one screenshot with GT bbox (green), baseline click (red), candidate click (teal)."""
    im = image.convert("RGB").copy()
    w, h = im.size
    scale = min(1.0, max_width / float(w))
    if scale < 1.0:
        im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)

    banner_h = 44
    canvas = Image.new("RGB", (im.size[0], im.size[1] + banner_h), WHITE)
    canvas.paste(im, (0, banner_h))
    draw = ImageDraw.Draw(canvas)

    x1, y1, x2, y2 = [int(round(v * scale)) for v in bbox]
    draw.rectangle((x1, y1 + banner_h, x2, y2 + banner_h), outline=GT_GREEN, width=4)

    if _has_click(base_pred):
        _draw_crosshair(draw, base_pred["pred_x"] * scale, base_pred["pred_y"] * scale + banner_h, BASE_RED)

    label = f"GT green | Base {'HIT' if base_pred['hit'] else 'MISS'} (red)"
    if cand_pred is not None:
        if _has_click(cand_pred):
            _draw_crosshair(draw, cand_pred["pred_x"] * scale, cand_pred["pred_y"] * scale + banner_h, OURS_TEAL)
        label += f" | Ours {'HIT' if cand_pred['hit'] else 'MISS'} (teal)"

    draw.text((12, 12), f"{label}  |  {instruction[:110]}", fill=INK, font=_font("Medium", 16))
    return canvas


# ---------------------------------------------------------------------------------------------
# Gallery mode: 4K triptych "Image -> Crop 2x -> Snap 0.25x"
# ---------------------------------------------------------------------------------------------
def _window(cx: float, cy: float, img_w: int, img_h: int, frac: float) -> tuple[float, float, float, float]:
    """Window of `frac` x the screen side centred on (cx, cy), clamped inside the image."""
    ww, wh = img_w * frac, img_h * frac
    x0 = min(max(cx - ww / 2, 0.0), img_w - ww)
    y0 = min(max(cy - wh / 2, 0.0), img_h - wh)
    return x0, y0, x0 + ww, y0 + wh


def _panel(
    im: Image.Image,
    win: tuple[float, float, float, float],
    size: tuple[int, int],
    bbox: list[int],
    base: dict[str, Any] | None,
    ours: dict[str, Any] | None,
    inner: tuple[float, float, float, float] | None,
) -> Image.Image:
    x0, y0, x1, y1 = win
    crop = im.crop((int(x0), int(y0), int(round(x1)), int(round(y1)))).resize(size, Image.Resampling.LANCZOS)
    s = size[0] / (x1 - x0)
    d = ImageDraw.Draw(crop)

    def to(x: float, y: float) -> tuple[float, float]:
        return (x - x0) * s, (y - y0) * s

    if inner is not None:
        a, b = to(inner[0], inner[1])
        c, e = to(inner[2], inner[3])
        d.rectangle((a, b, c, e), outline=INK, width=3)
    bx1, by1 = to(bbox[0], bbox[1])
    bx2, by2 = to(bbox[2], bbox[3])
    pad = max(4, int(size[0] * 0.008))  # keeps a 12 px icon's box readable at every zoom
    d.rectangle((bx1 - pad, by1 - pad, bx2 + pad, by2 + pad), outline=WHITE, width=9)
    d.rectangle((bx1 - pad, by1 - pad, bx2 + pad, by2 + pad), outline=GT_GREEN, width=5)
    cross = max(14, int(size[0] * 0.012))
    for pred, col in ((base, BASE_RED), (ours, OURS_TEAL)):
        if _has_click(pred):
            px, py = to(pred["pred_x"], pred["pred_y"])
            if -cross <= px <= size[0] + cross and -cross <= py <= size[1] + cross:
                _draw_crosshair(d, px, py, col, size=cross, width=5)
    return crop


def _bbox_area_pct(row: dict[str, Any]) -> float:
    w, h = row["img_size"]
    x1, y1, x2, y2 = row["bbox"]
    return max(0.0, (x2 - x1) * (y2 - y1)) / float(w * h) * 100.0


def render_gallery_card(
    image: Image.Image,
    src: dict[str, Any],
    base: dict[str, Any],
    ours: dict[str, Any],
    width: int = 3840,
    base_label: str = "Holo3.1-0.8B",
    ours_label: str = "Holo-0.8B (ours)",
) -> Image.Image:
    im = image.convert("RGB")
    img_w, img_h = im.size
    bbox = src["bbox"]
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2

    margin, gap = 96, 56
    pw = (width - 2 * margin - 2 * gap) // 3
    ph = int(round(pw * img_h / img_w))
    head_h, label_h, foot_h = 300, 96, 150
    height = head_h + label_h + ph + foot_h
    card = Image.new("RGB", (width, height), WHITE)
    d = ImageDraw.Draw(card)

    full = (0.0, 0.0, float(img_w), float(img_h))
    crop2 = _window(cx, cy, img_w, img_h, 0.5)
    snap = _window(cx, cy, img_w, img_h, 0.25)
    panels = [
        ("Image", "full screen, 1x", full, crop2),
        ("Crop 2x", "window = 1/2 of the screen side", crop2, snap),
        ("Snap 0.25x", "window = 1/4 of the screen side", snap, None),
    ]

    # Header: instruction + verdicts.
    f_inst, f_meta, f_badge = _font("SemiBold", 64), _font("Regular", 40), _font("SemiBold", 42)
    inst = src["instruction"].strip()
    if len(inst) > 80:
        inst = inst[:79].rstrip() + "..."
    d.text((margin, 72), f"“{inst}”", fill=INK, font=f_inst)
    meta = (f"ScreenSpot-Pro  ·  {src.get('application', '').replace('_', ' ')}  ·  {src.get('platform', '')}  ·  "
            f"{src.get('ui_type', '')} target  ·  {_bbox_area_pct(src):.3f}% of the screen  ·  {img_w} x {img_h}")
    d.text((margin, 172), meta, fill=MUTED, font=f_meta)

    badges = [
        (f"{base_label}  {'HIT' if base['hit'] else 'MISS'}", BASE_RED),
        (f"{ours_label}  {'HIT' if ours['hit'] else 'MISS'}", OURS_TEAL),
    ]
    zc = ours.get("zoom_consistency")
    if zc is not None:
        badges.append((f"zc {float(zc):.2f}", OURS_TEAL if float(zc) >= 0.85 else VERMILION))
    x = width - margin
    for text, col in reversed(badges):
        tw = d.textlength(text, font=f_badge)
        bw = int(tw) + 56
        d.rounded_rectangle((x - bw, 160, x, 232), radius=10, outline=col, width=4)
        d.text((x - bw + 28, 174), text, fill=col, font=f_badge)
        x -= bw + 24

    d.line((margin, head_h - 30, width - margin, head_h - 30), fill=RULE, width=3)

    # Panels with labels and arrows between them.
    f_pl, f_ps = _font("SemiBold", 44), _font("Regular", 34)
    for i, (title, sub, win, inner) in enumerate(panels):
        px = margin + i * (pw + gap)
        d.text((px, head_h), title, fill=INK, font=f_pl)
        d.text((px + d.textlength(title, font=f_pl) + 24, head_h + 9), sub, fill=MUTED, font=f_ps)
        panel = _panel(im, win, (pw, ph), bbox, base, ours, inner)
        card.paste(panel, (px, head_h + label_h))
        d.rectangle((px - 1, head_h + label_h - 1, px + pw, head_h + label_h + ph), outline=RULE, width=2)
        if i < 2:
            ax, ay = px + pw + gap // 2, head_h + label_h + ph // 2
            d.line((ax - 18, ay, ax + 14, ay), fill=INK, width=4)
            d.polygon([(ax + 18, ay), (ax + 4, ay - 10), (ax + 4, ay + 10)], fill=INK)

    # Footer legend.
    fy = head_h + label_h + ph + 52
    f_leg, f_id = _font("Medium", 36), _mono(30)
    lx = margin
    d.rectangle((lx, fy + 6, lx + 44, fy + 40), outline=GT_GREEN, width=5)
    d.text((lx + 62, fy), "Ground truth", fill=INK, font=f_leg)
    lx += 62 + int(d.textlength("Ground truth", font=f_leg)) + 64
    for label, col in ((f"{base_label} click", BASE_RED), (f"{ours_label} click", OURS_TEAL)):
        _draw_crosshair(d, lx + 22, fy + 23, col, size=20, width=5)
        d.text((lx + 62, fy), label, fill=INK, font=f_leg)
        lx += 62 + int(d.textlength(label, font=f_leg)) + 64
    d.text((lx, fy), "Black frame: next window", fill=MUTED, font=f_leg)
    rid = f"id {src['id']}"
    d.text((width - margin - d.textlength(rid, font=f_id), fy + 4), rid, fill=MUTED, font=f_id)
    return card


def select_gallery(
    base_rows: list[dict[str, Any]],
    cand_map: dict[str, dict[str, Any]],
    split_rows: dict[str, dict[str, Any]],
    mode: str,
    limit: int,
    min_area_pct: float = 0.005,
) -> list[str]:
    """Pick improved (or regressed) items, smallest visible targets first, at most one per application."""
    picks: list[tuple[float, str, str]] = []
    for b in base_rows:
        c = cand_map.get(b["id"])
        src = split_rows.get(b["id"])
        if not c or not src:
            continue
        if mode == "improved" and not ((not b["hit"]) and c["hit"]):
            continue
        if mode == "regressed" and not (b["hit"] and (not c["hit"])):
            continue
        if not (_has_click(b) and _has_click(c)) or _bbox_area_pct(src) < min_area_pct:
            continue
        picks.append((_bbox_area_pct(src), src.get("application", ""), b["id"]))
    picks.sort()
    out: list[str] = []
    seen_apps: set[str] = set()
    for _, app, rid in picks:
        if app in seen_apps:
            continue
        seen_apps.add(app)
        out.append(rid)
        if len(out) >= limit:
            break
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=["cards", "gallery"], default="cards")
    parser.add_argument("--baseline", type=Path, required=True, help="baseline predictions.jsonl")
    parser.add_argument("--candidate", type=Path, default=None, help="candidate predictions.jsonl (required for gallery)")
    parser.add_argument("--split", default="screenspot_pro", help="split name to resolve image paths")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--filter", choices=["all", "misses", "improved", "regressed"], default=None,
                        help="cards: default misses; gallery: default improved")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--width", type=int, default=3840, help="gallery card width in px")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--web-dir", type=Path, default=REPO / "site" / "gallery", help="gallery: web JPEGs + index json")
    args = parser.parse_args(argv)

    split_rows = {r["id"]: r for r in data.load_jsonl(data.resolve_split_path(args.split, allow_test=args.allow_test))}
    base_rows = data.load_jsonl(args.baseline)
    cand_map = {r["id"]: r for r in data.load_jsonl(args.candidate)} if args.candidate else {}

    if args.mode == "gallery":
        if not cand_map:
            parser.error("gallery mode needs --candidate")
        flt = args.filter or "improved"
        if flt not in ("improved", "regressed"):
            parser.error("gallery mode supports --filter improved or regressed")
        out_dir = args.out_dir or REPO / "runs" / "visuals" / "gallery_4k"
        out_dir.mkdir(parents=True, exist_ok=True)
        args.web_dir.mkdir(parents=True, exist_ok=True)
        ids = select_gallery(base_rows, cand_map, split_rows, flt, args.limit)
        base_map = {r["id"]: r for r in base_rows}
        index = []
        for k, rid in enumerate(ids):
            src = split_rows[rid]
            with Image.open(REPO / src["image_path"]) as im:
                card = render_gallery_card(im, src, base_map[rid], cand_map[rid], width=args.width)
            stem = f"{k:02d}_{flt}_{rid}"
            card.save(out_dir / f"{stem}.png", optimize=True)
            web = card.copy()
            web.thumbnail((2560, 2560), Image.Resampling.LANCZOS)
            web.save(args.web_dir / f"{stem}.jpg", quality=88, optimize=True, progressive=True)
            c = cand_map[rid]
            index.append({
                "file": f"{stem}.jpg", "id": rid, "filter": flt, "instruction": src["instruction"],
                "application": src.get("application"), "ui_type": src.get("ui_type"),
                "target_area_pct": round(_bbox_area_pct(src), 4),
                "base_hit": bool(base_map[rid]["hit"]), "ours_hit": bool(c["hit"]),
                "zoom_consistency": c.get("zoom_consistency"),
                "baseline_run": args.baseline.parent.name, "candidate_run": args.candidate.parent.name,
            })
        idx_path = args.web_dir / f"index_{flt}.json"
        idx_path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Saved {len(ids)} 4K cards to {out_dir} and web JPEGs + {idx_path.name} to {args.web_dir}")
        return 0

    flt = args.filter or "misses"
    out_dir = args.out_dir or REPO / "runs" / "visuals"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for b in base_rows:
        c = cand_map.get(b["id"])
        if flt == "misses" and b["hit"]:
            continue
        if flt == "improved" and not (c and (not b["hit"]) and c["hit"]):
            continue
        if flt == "regressed" and not (c and b["hit"] and (not c["hit"])):
            continue
        src = split_rows.get(b["id"])
        if not src:
            continue
        img_path = REPO / src["image_path"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            card = render_comparison_card(im, b["bbox"], b["instruction"], b, c)
        card.save(out_dir / f"{saved:02d}_{b['id']}.png")
        saved += 1
        if saved >= args.limit:
            break

    print(f"Saved {saved} visual proof images to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
