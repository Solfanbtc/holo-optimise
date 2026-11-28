"""Adaptive coarse-to-fine zoom: low-res global pass + native-res local crop.

Designed from the ScreenSpot-Pro Error Atlas:
- Baseline uses ~5,739 input tokens on 4K screens and fails on tiny icons (32.4%) & near-misses (33%).
- Pass 1 downscales the full screen to max_coarse_edge (1280px) -> ~900 tokens to locate the region.
- Pass 2 crops a tight native-resolution patch around Pass 1 -> ~900 tokens at full pixel detail.
- Result: ~3x fewer visual tokens than baseline AND sharper localization on micro-icons.
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from harness.models import parse_coordinates
from strategies.base import Prediction, Strategy
from strategies.baseline import SYSTEM_PROMPT


def _downscale(image: Image.Image, max_edge: int) -> Image.Image:
    w, h = image.size
    longest = max(w, h)
    if longest <= max_edge:
        return image
    scale = max_edge / float(longest)
    return image.resize((max(1, int(round(w * scale))), max(1, int(round(h * scale)))), Image.Resampling.LANCZOS)


class AdaptiveZoomStrategy(Strategy):
    name = "adaptive_zoom"

    def __init__(
        self,
        max_coarse_edge: int = 1280,
        crop_fraction: float = 0.30,
        min_crop_px: int = 448,
        max_crop_px: int = 1280,
    ):
        self.max_coarse_edge = max_coarse_edge
        self.crop_fraction = crop_fraction
        self.min_crop_px = min_crop_px
        self.max_crop_px = max_crop_px

    def _compute_crop_box(self, cx: float, cy: float, w: int, h: int) -> tuple[int, int, int, int]:
        cw = max(self.min_crop_px, min(self.max_crop_px, int(round(w * self.crop_fraction))))
        ch = max(self.min_crop_px, min(self.max_crop_px, int(round(h * self.crop_fraction))))
        cw = min(cw, w)
        ch = min(ch, h)
        x1 = max(0, min(w - cw, int(round(cx - cw / 2.0))))
        y1 = max(0, min(h - ch, int(round(cy - ch / 2.0))))
        return x1, y1, x1 + cw, y1 + ch

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        w, h = image.size
        prompt = f"Locate the UI element for: {instruction}"

        # Pass 1: downscaled global localization (~6x fewer visual tokens on 4K).
        coarse_img = _downscale(image, self.max_coarse_edge)
        out1 = model.generate(
            image=coarse_img,
            user_prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
        )
        # parse_coordinates normalizes [0, 1000] directly into original (w, h) pixel coordinates.
        x1_pred, y1_pred = parse_coordinates(out1.text, w, h)
        if x1_pred is None or y1_pred is None:
            return Prediction(
                x=None,
                y=None,
                confidence=0.0,
                raw_output=out1.text,
                input_tokens=out1.input_tokens,
                output_tokens=out1.output_tokens,
                passes=1,
                meta={"latency_ms": out1.latency_ms, "fallback": "pass1_parse_failed"},
            )

        # Pass 2: native-resolution crop around Pass 1.
        bx1, by1, bx2, by2 = self._compute_crop_box(x1_pred, y1_pred, w, h)
        crop = image.crop((bx1, by1, bx2, by2))
        out2 = model.generate(
            image=crop,
            user_prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
        )
        lx, ly = parse_coordinates(out2.text, crop.size[0], crop.size[1])
        if lx is None or ly is None:
            fx, fy = x1_pred, y1_pred
            conf = 0.4
        else:
            fx, fy = bx1 + lx, by1 + ly
            # Agreement between coarse and fine pass is a natural confidence signal for cascades.
            dist_norm = (((fx - x1_pred) / max(w, 1)) ** 2 + ((fy - y1_pred) / max(h, 1)) ** 2) ** 0.5
            conf = float(1.0 / (1.0 + 10.0 * dist_norm))

        return Prediction(
            x=fx,
            y=fy,
            confidence=conf,
            raw_output=f"coarse={out1.text} | fine={out2.text}",
            input_tokens=out1.input_tokens + out2.input_tokens,
            output_tokens=out1.output_tokens + out2.output_tokens,
            passes=2,
            meta={
                "latency_ms": out1.latency_ms + out2.latency_ms,
                "coarse_size": list(coarse_img.size),
                "crop_box": [bx1, by1, bx2, by2],
                "pass1_xy": [x1_pred, y1_pred],
            },
        )
