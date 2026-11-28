"""Visual proof generator: draw ground-truth bbox (green), baseline click (red) and candidate click (blue)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from harness import data

REPO = Path(__file__).resolve().parent.parent


def _draw_crosshair(draw: ImageDraw.ImageDraw, x: float, y: float, color: tuple[int, int, int], size: int = 18) -> None:
    ix, iy = int(round(x)), int(round(y))
    draw.ellipse((ix - 7, iy - 7, ix + 7, iy + 7), outline=color, width=3)
    draw.line((ix - size, iy, ix + size, iy), fill=color, width=3)
    draw.line((ix, iy - size, ix, iy + size), fill=color, width=3)


def render_comparison_card(
    image: Image.Image,
    bbox: list[int],
    instruction: str,
    base_pred: dict[str, Any],
    cand_pred: dict[str, Any] | None = None,
    max_width: int = 1600,
) -> Image.Image:
    """Annotate one screenshot with GT bbox (green), baseline click (red), candidate click (blue)."""
    im = image.convert("RGB").copy()
    w, h = im.size
    scale = min(1.0, max_width / float(w))
    if scale < 1.0:
        im = im.resize((int(round(w * scale)), int(round(h * scale))), Image.Resampling.LANCZOS)

    banner_h = 44
    canvas = Image.new("RGB", (im.size[0], im.size[1] + banner_h), (24, 24, 28))
    canvas.paste(im, (0, banner_h))
    draw = ImageDraw.Draw(canvas)

    x1, y1, x2, y2 = [int(round(v * scale)) for v in bbox]
    draw.rectangle((x1, y1 + banner_h, x2, y2 + banner_h), outline=(34, 197, 94), width=4)

    if base_pred.get("pred_x") is not None and base_pred.get("pred_y") is not None:
        _draw_crosshair(draw, base_pred["pred_x"] * scale, base_pred["pred_y"] * scale + banner_h, (239, 68, 68))

    label = f"GT=green | Base={'HIT' if base_pred['hit'] else 'MISS'} (red)"
    if cand_pred is not None:
        if cand_pred.get("pred_x") is not None and cand_pred.get("pred_y") is not None:
            _draw_crosshair(draw, cand_pred["pred_x"] * scale, cand_pred["pred_y"] * scale + banner_h, (59, 130, 246))
        label += f" | Cand={'HIT' if cand_pred['hit'] else 'MISS'} (blue)"

    draw.text((12, 6), f"{label}  |  {instruction[:110]}", fill=(245, 245, 245))
    return canvas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="baseline predictions.jsonl")
    parser.add_argument("--candidate", type=Path, default=None, help="optional candidate predictions.jsonl")
    parser.add_argument("--split", default="screenspot_pro", help="split name to resolve image paths")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--filter", choices=["all", "misses", "improved", "regressed"], default="misses")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--out-dir", type=Path, default=REPO / "runs" / "visuals")
    args = parser.parse_args(argv)

    split_rows = {r["id"]: r for r in data.load_jsonl(data.resolve_split_path(args.split, allow_test=args.allow_test))}
    base_rows = data.load_jsonl(args.baseline)
    cand_map = {r["id"]: r for r in data.load_jsonl(args.candidate)} if args.candidate else {}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for b in base_rows:
        c = cand_map.get(b["id"])
        if args.filter == "misses" and b["hit"]:
            continue
        if args.filter == "improved" and not (c and (not b["hit"]) and c["hit"]):
            continue
        if args.filter == "regressed" and not (c and b["hit"] and (not c["hit"])):
            continue
        src = split_rows.get(b["id"])
        if not src:
            continue
        img_path = REPO / src["image_path"]
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            card = render_comparison_card(im, b["bbox"], b["instruction"], b, c)
        out_path = args.out_dir / f"{saved:02d}_{b['id']}.png"
        card.save(out_path)
        saved += 1
        if saved >= args.limit:
            break

    print(f"Saved {saved} visual proof images to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
