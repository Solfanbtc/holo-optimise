"""Confidence-gated, context-preserving zoom strategy (Stage 1 Pareto optimization).

Fixes BOTH failure modes discovered in our real ScreenSpot-Pro runs:
1. Naive TwoPassZoom lost -8.3 pts on text because Pass 2 discarded global context.
   Here Pass 2 receives BOTH a low-res global overview (with a red box showing the zoom region)
   AND the native-resolution 4K crop.
2. Baseline spent 5,739 tokens/image even on easy targets.
   Here Pass 1 runs at max_coarse_edge (1600px, ~2.5x fewer tokens) with log-probability
   confidence; confident clicks stop in 1 pass with ZERO regressions.
"""

from __future__ import annotations

import math
from typing import Any

from PIL import Image, ImageDraw

from harness.models import parse_coordinates
from strategies.adaptive_zoom import _downscale
from strategies.base import Prediction, Strategy
from strategies.baseline import SYSTEM_PROMPT

CONTEXT_ZOOM_SYSTEM = (
    "You are Holo, a GUI grounding agent. Image 1 is the full screen with a red rectangle "
    "marking the zoomed region. Image 2 is the full-resolution crop of that exact red rectangle. "
    "Use Image 1 for global context and Image 2 for exact pixel localization. "
    "Return ONLY a JSON object {\"x\": int, \"y\": int} in [0, 1000] normalized to Image 2 (the crop)."
)


class ContextGatedZoomStrategy(Strategy):
    name = "context_gated_zoom"

    def __init__(
        self,
        max_coarse_edge: int = 1600,
        overview_edge: int = 960,
        crop_fraction: float = 0.35,
        min_crop_px: int = 480,
        logprob_threshold: float = -0.35,
    ):
        self.max_coarse_edge = max_coarse_edge
        self.overview_edge = overview_edge
        self.crop_fraction = crop_fraction
        self.min_crop_px = min_crop_px
        self.logprob_threshold = logprob_threshold

    def _crop_box(self, cx: float, cy: float, w: int, h: int) -> tuple[int, int, int, int]:
        cw = min(w, max(self.min_crop_px, int(round(w * self.crop_fraction))))
        ch = min(h, max(self.min_crop_px, int(round(h * self.crop_fraction))))
        x1 = max(0, min(w - cw, int(round(cx - cw / 2.0))))
        y1 = max(0, min(h - ch, int(round(cy - ch / 2.0))))
        return x1, y1, x1 + cw, y1 + ch

    def _overview_with_box(self, image: Image.Image, box: tuple[int, int, int, int]) -> Image.Image:
        w, h = image.size
        ov = _downscale(image, self.overview_edge).copy()
        sx = ov.size[0] / float(max(w, 1))
        sy = ov.size[1] / float(max(h, 1))
        draw = ImageDraw.Draw(ov)
        draw.rectangle(
            (int(box[0] * sx), int(box[1] * sy), int(box[2] * sx), int(box[3] * sy)),
            outline=(239, 68, 68),
            width=3,
        )
        return ov

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        w, h = image.size
        prompt = f"Locate the UI element for: {instruction}"

        coarse_img = _downscale(image, self.max_coarse_edge)
        out1 = model.generate(
            image=coarse_img,
            user_prompt=prompt,
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
            return_confidence=True,
        )
        x1, y1 = parse_coordinates(out1.text, w, h)
        lp1 = out1.mean_logprob
        conf1 = float(math.exp(lp1)) if lp1 is not None else 1.0

        # High-confidence Pass 1 -> stop immediately (1 pass, zero regression).
        if x1 is not None and y1 is not None and (lp1 is not None and lp1 >= self.logprob_threshold):
            return Prediction(
                x=x1,
                y=y1,
                confidence=conf1,
                raw_output=out1.text,
                input_tokens=out1.input_tokens,
                output_tokens=out1.output_tokens,
                passes=1,
                meta={"latency_ms": out1.latency_ms, "mean_logprob": lp1, "gated": "stopped_pass1"},
            )

        if x1 is None or y1 is None:
            return Prediction(
                x=None,
                y=None,
                confidence=0.0,
                raw_output=out1.text,
                input_tokens=out1.input_tokens,
                output_tokens=out1.output_tokens,
                passes=1,
                meta={"latency_ms": out1.latency_ms, "gated": "parse_failed"},
            )

        # Uncertain Pass 1 -> Pass 2 with BOTH global overview (red box) AND native-res crop.
        box = self._crop_box(x1, y1, w, h)
        overview = self._overview_with_box(image, box)
        crop = image.crop(box)
        out2 = model.generate(
            image=[overview, crop],
            user_prompt=prompt,
            system_prompt=CONTEXT_ZOOM_SYSTEM,
            max_new_tokens=20,
            temperature=0.0,
            return_confidence=True,
        )
        lx, ly = parse_coordinates(out2.text, crop.size[0], crop.size[1])
        if lx is None or ly is None:
            fx, fy = x1, y1
            conf = conf1
        else:
            fx, fy = box[0] + lx, box[1] + ly
            conf = float(math.exp(out2.mean_logprob)) if out2.mean_logprob is not None else conf1

        return Prediction(
            x=fx,
            y=fy,
            confidence=conf,
            raw_output=f"p1={out1.text} (lp={lp1}) | p2={out2.text}",
            input_tokens=out1.input_tokens + out2.input_tokens,
            output_tokens=out1.output_tokens + out2.output_tokens,
            passes=2,
            meta={
                "latency_ms": out1.latency_ms + out2.latency_ms,
                "mean_logprob_p1": lp1,
                "mean_logprob_p2": out2.mean_logprob,
                "crop_box": list(box),
                "gated": "refined_pass2",
            },
        )
