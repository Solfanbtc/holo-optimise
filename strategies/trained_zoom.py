"""Trained 2-Pass Adaptive Zoom-In Strategy (HuzzleWorld-style) for fine-tuned Holo-3.1-0.8B.

Why this differs from zero-shot zoom:
- Designed specifically for checkpoints trained with `train/augment.py:synthetic_zoom_crop`
  (off-center 0.35x-0.58x magnified crops).
- Single-image Pass 2 (never dual-image, which breaks Holo-3.1-0.8B).
- Confidence-gated: easy text clicks exit in 1 pass (fast); uncertain micro-icons
  get a 0.45x magnified Pass 2 centered on Pass 1's coarse prediction.
"""

from __future__ import annotations

import math
from typing import Any

from PIL import Image

from harness.models import parse_coordinates
from strategies.base import Prediction, Strategy
from strategies.baseline import SYSTEM_PROMPT


def compute_crop_box(
    cx: float,
    cy: float,
    w: int,
    h: int,
    crop_ratio: float = 0.45,
    min_crop_px: int = 384,
) -> tuple[int, int, int, int]:
    """Compute a clamped (x1, y1, x2, y2) crop window centered on (cx, cy)."""
    cw = min(w, max(min_crop_px, int(round(w * crop_ratio))))
    ch = min(h, max(min_crop_px, int(round(h * crop_ratio))))
    x1 = int(round(cx - cw / 2.0))
    y1 = int(round(cy - ch / 2.0))
    x1 = max(0, min(w - cw, x1))
    y1 = max(0, min(h - ch, y1))
    return x1, y1, x1 + cw, y1 + ch


class TrainedZoomStrategy(Strategy):
    """Confidence-gated single-image 2-pass zoom for zoom-trained Holo-3.1-0.8B checkpoints."""

    name = "trained_zoom"

    def __init__(
        self,
        confidence_threshold: float = -0.22,
        crop_ratio: float = 0.45,
        always_zoom: bool = False,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.crop_ratio = crop_ratio
        self.always_zoom = always_zoom

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        w, h = image.size
        out1 = model.generate(
            image=image,
            user_prompt=f"Locate the UI element for: {instruction}",
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
            return_confidence=True,
        )
        x1, y1 = parse_coordinates(out1.text, w, h)
        lp1 = out1.mean_logprob if out1.mean_logprob is not None else -0.5
        conf1 = math.exp(max(-8.0, min(0.0, lp1)))

        if x1 is None or y1 is None:
            return Prediction(
                x=None,
                y=None,
                confidence=0.0,
                raw_output=out1.text,
                input_tokens=out1.input_tokens,
                output_tokens=out1.output_tokens,
                passes=1,
                meta={"latency_ms": out1.latency_ms, "zoomed": False},
            )

        if not self.always_zoom and lp1 >= self.confidence_threshold:
            return Prediction(
                x=x1,
                y=y1,
                confidence=conf1,
                raw_output=out1.text,
                input_tokens=out1.input_tokens,
                output_tokens=out1.output_tokens,
                passes=1,
                meta={"latency_ms": out1.latency_ms, "zoomed": False, "lp1": lp1},
            )

        bx1, by1, bx2, by2 = compute_crop_box(x1, y1, w, h, crop_ratio=self.crop_ratio)
        crop = image.crop((bx1, by1, bx2, by2))
        cw, ch = crop.size
        out2 = model.generate(
            image=crop,
            user_prompt=f"Locate the UI element for: {instruction}",
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
            return_confidence=True,
        )
        lx, ly = parse_coordinates(out2.text, cw, ch)
        lp2 = out2.mean_logprob if out2.mean_logprob is not None else -0.5

        total_in = out1.input_tokens + out2.input_tokens
        total_out = out1.output_tokens + out2.output_tokens
        total_ms = out1.latency_ms + out2.latency_ms

        # Guard: if Pass 2 fails parsing or hits extreme 2% border, fall back to Pass 1.
        if lx is None or ly is None:
            return Prediction(
                x=x1, y=y1, confidence=conf1, raw_output=f"{out1.text} | {out2.text}",
                input_tokens=total_in, output_tokens=total_out, passes=2,
                meta={"latency_ms": total_ms, "zoomed": True, "fallback_p1": True},
            )
        margin_x = 0.02 * cw
        margin_y = 0.02 * ch
        if lx < margin_x or lx > (cw - margin_x) or ly < margin_y or ly > (ch - margin_y):
            return Prediction(
                x=x1, y=y1, confidence=conf1, raw_output=f"{out1.text} | {out2.text}",
                input_tokens=total_in, output_tokens=total_out, passes=2,
                meta={"latency_ms": total_ms, "zoomed": True, "fallback_p1_border": True},
            )

        fx = max(0.0, min(float(w - 1), bx1 + lx))
        fy = max(0.0, min(float(h - 1), by1 + ly))
        conf2 = math.exp(max(-8.0, min(0.0, lp2)))
        return Prediction(
            x=fx,
            y=fy,
            confidence=conf2,
            raw_output=f"{out1.text} | {out2.text}",
            input_tokens=total_in,
            output_tokens=total_out,
            passes=2,
            meta={"latency_ms": total_ms, "zoomed": True, "lp1": lp1, "lp2": lp2},
        )
