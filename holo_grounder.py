"""Plug-and-Play Real-World GUI Grounding SDK & CLI for Holo-3.1-0.8B-Ultra.

Zero benchmark hacks — works out of the box on ANY real desktop, browser, macOS, Windows,
Linux, or mobile screenshot (1080p, Retina, 4K):

    from holo_grounder import HoloGrounder
    grounder = HoloGrounder("Solfanbtc/Holo-3.1-0.8B-Ultra")
    x, y = grounder.click("screenshot.png", "Click the Settings gear icon")

CLI usage (test on your own desktop screenshot in 10 seconds!):
    python holo_grounder.py --model Hcompany/Holo-3.1-0.8B \\
        --image my_desktop.png --instruction "Click the search bar" --save-preview out.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from harness import models
from strategies.baseline import SYSTEM_PROMPT
from strategies.deltanet_scan_reversal import roll_for_deltanet_recency
from strategies.ocr_contour_snap import snap_to_local_icon_centroid
from strategies.soft_digit_decoding import refine_digit_run_expected_value
from strategies.toolbar_carving import carve_for_toolbars
from strategies.trained_zoom import compute_crop_box
from strategies.zoom_consistency import compute_zoom_consistency


class HoloGrounder:
    """Drop-in real-world GUI click localizer wrapping any standard HuggingFace Holo3.1 / Qwen3.5 VLM."""

    def __init__(
        self,
        model_id: str = "Hcompany/Holo-3.1-0.8B",
        *,
        device: str | None = None,
        toolbar_carving: bool = True,
        soft_digit: bool = True,
        deltanet_roll: bool = True,
        edge_snap: bool = True,
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.toolbar_carving = toolbar_carving
        self.soft_digit = soft_digit
        self.deltanet_roll = deltanet_roll
        self.edge_snap = edge_snap

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=self.dtype,
            device_map="auto" if self.device == "cuda" else None,
        )
        if self.device != "cuda":
            self.model.to(self.device)
        self.model.eval()

        tok = getattr(self.processor, "tokenizer", None)
        self._digit_ids: list[int] | None = None
        self._digit_map: dict[int, int] = {}
        if tok is not None:
            ids = [tok.encode(str(d), add_special_tokens=False) for d in range(10)]
            if all(len(e) == 1 for e in ids):
                self._digit_ids = [int(e[0]) for e in ids]
                self._digit_map = {tid: d for d, tid in enumerate(self._digit_ids)}

    def _infer_one(self, image: Image.Image, instruction: str) -> tuple[float | None, float | None, float]:
        import torch

        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": f"Locate the UI element for: {instruction}"},
                ],
            },
        ]
        try:
            inp = self.processor.apply_chat_template(
                msgs, enable_thinking=False, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
        except TypeError:
            inp = self.processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
        inp = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inp.items()}
        plen = int(inp["input_ids"].shape[-1])
        with torch.inference_mode():
            gen = self.model.generate(
                **inp,
                max_new_tokens=18,
                do_sample=False,
                return_dict_in_generate=True,
                output_scores=True,
                stop_strings=["}"],
                tokenizer=self.processor.tokenizer,
            )
        seq = gen.sequences[0, plen:]
        raw = self.processor.decode(seq, skip_special_tokens=True).strip()
        w, h = image.size
        px, py = models.parse_coordinates(raw, w, h)

        # Confidence + optional zero-latency Soft-Digit Expected-Value refinement
        lp = -0.5
        scores = getattr(gen, "scores", None)
        if scores:
            vals = []
            runs: list[list[list[float]]] = []
            cur: list[list[float]] = []
            d_t = torch.tensor(self._digit_ids, device=scores[0].device, dtype=torch.long) if self._digit_ids else None
            for t_idx, sc in enumerate(scores):
                if t_idx >= seq.numel():
                    break
                tid = int(seq[t_idx].item())
                vals.append(float(torch.log_softmax(sc[0].float(), dim=-1)[tid].item()))
                if self.soft_digit and d_t is not None:
                    if tid in self._digit_map:
                        cur.append(torch.softmax(sc[0, d_t].float(), dim=-1).tolist())
                    elif cur:
                        runs.append(cur)
                        cur = []
            if cur:
                runs.append(cur)
            lp = sum(vals) / len(vals) if vals else -0.5
            if self.soft_digit and px is not None and py is not None and len(runs) >= 2:
                nx, _ = refine_digit_run_expected_value(runs[0])
                ny, _ = refine_digit_run_expected_value(runs[1])
                orig_nx, orig_ny = (px / max(w, 1)) * 1000.0, (py / max(h, 1)) * 1000.0
                if abs(nx - orig_nx) <= 15.0 and abs(ny - orig_ny) <= 15.0:
                    px, py = (nx / 1000.0) * w, (ny / 1000.0) * h
        return px, py, lp

    def click(
        self,
        image: Image.Image | str | Path,
        instruction: str,
        *,
        fast_1pass: bool = False,
    ) -> tuple[float | None, float | None]:
        """Locate `(x, y)` in original pixel coordinates for `instruction` on any real screenshot."""
        im = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
        w, h = im.size

        # Pass 1 (+ optional 4K Toolbar Carving)
        if not fast_1pass and self.toolbar_carving and max(w, h) >= 1600:
            p1_im, cmap = carve_for_toolbars(im, target_max_edge=1280)
            cx, cy, lp1 = self._infer_one(p1_im, instruction)
            px, py = cmap.to_original(cx, cy) if (cx is not None and cy is not None) else (None, None)
        else:
            px, py, lp1 = self._infer_one(im, instruction)

        if fast_1pass or px is None or py is None or lp1 >= -0.04:
            return px, py

        # Pass 2: 0.50x native zoom crop
        bx1, by1, bx2, by2 = compute_crop_box(px, py, w, h, crop_ratio=0.50)
        crop2 = im.crop((bx1, by1, bx2, by2))
        cw2, ch2 = crop2.size
        up2 = crop2.resize((min(3456, int(cw2 * 2)), min(3456, int(ch2 * 2))), Image.Resampling.LANCZOS)
        lx, ly, lp2 = self._infer_one(up2, instruction)
        zc12 = 0.0
        if lx is not None and ly is not None:
            lx_o = lx * (cw2 / max(up2.size[0], 1))
            ly_o = ly * (ch2 / max(up2.size[1], 1))
            if 0.04 * cw2 <= lx_o <= 0.96 * cw2 and 0.04 * ch2 <= ly_o <= 0.96 * ch2 and lp2 >= lp1 - 0.35:
                fx2, fy2 = bx1 + lx_o, by1 + ly_o
                zc12 = compute_zoom_consistency((px, py), (fx2, fy2), (bx1, by1, bx2, by2))
                px, py, lp1 = fx2, fy2, lp2

        # ScaleDiag anti-overzoom: Pass 3 tight 0.25x ONLY on >=2200px screens or uncertain Pass 2!
        if max(w, h) >= 2200 or zc12 < 0.78:
            bx1, by1, bx2, by2 = compute_crop_box(px, py, w, h, crop_ratio=0.25)
            crop3 = im.crop((bx1, by1, bx2, by2))
            cw3, ch3 = crop3.size
            up3 = crop3.resize((min(3456, int(cw3 * 2.5)), min(3456, int(ch3 * 2.5))), Image.Resampling.LANCZOS)
            lx3, ly3, lp3 = self._infer_one(up3, instruction)
            if lx3 is not None and ly3 is not None:
                lx3_o = lx3 * (cw3 / max(up3.size[0], 1))
                ly3_o = ly3 * (ch3 / max(up3.size[1], 1))
                if 0.04 * cw3 <= lx3_o <= 0.96 * cw3 and 0.04 * ch3 <= ly3_o <= 0.96 * ch3 and lp3 >= lp1 - 0.35:
                    px, py, lp1 = bx1 + lx3_o, by1 + ly3_o, lp3

        # GatedDeltaNet top-toolbar rescue on uncertain clicks
        if self.deltanet_roll and zc12 < 0.75:
            rim, rmap = roll_for_deltanet_recency(im, shift_frac=0.78)
            rx, ry, lpr = self._infer_one(rim, instruction)
            if rx is not None and ry is not None and lpr > lp1 + 0.08:
                ox, oy = rmap.to_original(rx, ry)
                bx1, by1, bx2, by2 = compute_crop_box(ox, oy, w, h, crop_ratio=0.40)
                crop_r = im.crop((bx1, by1, bx2, by2))
                cwr, chr_ = crop_r.size
                lxr, lyr, lpr2 = self._infer_one(crop_r, instruction)
                if lxr is not None and lyr is not None:
                    fxr, fyr = bx1 + lxr, by1 + lyr
                    if compute_zoom_consistency((ox, oy), (fxr, fyr), (bx1, by1, bx2, by2)) > zc12 + 0.08:
                        px, py = fxr, fyr

        if self.edge_snap and px is not None and py is not None:
            (px, py), _ = snap_to_local_icon_centroid(im, (px, py))
        return px, py


def save_click_preview(image_path: Path, x: float, y: float, out_path: Path) -> None:
    """Draw a clean crosshair preview so any engineer can visually verify the click on their screenshot."""
    with Image.open(image_path) as im:
        vis = im.convert("RGB")
    draw = ImageDraw.Draw(vis)
    r = max(10, int(min(vis.size) * 0.012))
    draw.ellipse((x - r, y - r, x + r, y + r), outline=(220, 38, 38), width=3)
    draw.line((x - r * 1.8, y, x + r * 1.8, y), fill=(220, 38, 38), width=2)
    draw.line((x, y - r * 1.8, x, y + r * 1.8), fill=(220, 38, 38), width=2)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vis.save(out_path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--fast-1pass", action="store_true")
    parser.add_argument("--save-preview", type=Path, default=None)
    args = parser.parse_args(argv)

    grounder = HoloGrounder(args.model)
    x, y = grounder.click(args.image, args.instruction, fast_1pass=args.fast_1pass)
    print(json.dumps({"model": args.model, "image": str(args.image), "instruction": args.instruction, "x": x, "y": y}, indent=2))
    if args.save_preview and x is not None and y is not None:
        save_click_preview(args.image, x, y, args.save_preview)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
