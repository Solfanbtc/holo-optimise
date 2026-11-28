"""Two-pass coarse-to-fine zoom strategy: locate globally, crop around click, refine locally."""

from __future__ import annotations

from typing import Any

from PIL import Image

from harness.models import parse_coordinates
from strategies.base import Prediction, Strategy
from strategies.baseline import SYSTEM_PROMPT


class TwoPassZoomStrategy(Strategy):
    name = "two_pass_zoom"

    def __init__(self, crop_fraction: float = 0.35, min_crop_px: int = 384):
        self.crop_fraction = crop_fraction
        self.min_crop_px = min_crop_px

    def _compute_crop_box(self, cx: float, cy: float, w: int, h: int) -> tuple[int, int, int, int]:
        cw = max(self.min_crop_px, int(round(w * self.crop_fraction)))
        ch = max(self.min_crop_px, int(round(h * self.crop_fraction)))
        cw = min(cw, w)
        ch = min(ch, h)
        x1 = int(round(cx - cw / 2.0))
        y1 = int(round(cy - ch / 2.0))
        x1 = max(0, min(w - cw, x1))
        y1 = max(0, min(h - ch, y1))
        return x1, y1, x1 + cw, y1 + ch

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        w, h = image.size
        prompt = f"Locate the UI element for: {instruction}"
        out1 = model.generate(
            image=image,
            user_prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
        )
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
            conf = 0.5
        else:
            fx, fy = bx1 + lx, by1 + ly
            conf = 1.0

        return Prediction(
            x=fx,
            y=fy,
            confidence=conf,
            raw_output=f"pass1={out1.text} | pass2={out2.text}",
            input_tokens=out1.input_tokens + out2.input_tokens,
            output_tokens=out1.output_tokens + out2.output_tokens,
            passes=2,
            meta={
                "latency_ms": out1.latency_ms + out2.latency_ms,
                "crop_box": [bx1, by1, bx2, by2],
                "pass1_xy": [x1_pred, y1_pred],
            },
        )
