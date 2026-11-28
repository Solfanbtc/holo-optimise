"""Multi-scale coarse + dual-crop consensus strategy with calibrated confidence for cascades."""

from __future__ import annotations

from typing import Any

from PIL import Image

from harness.models import parse_coordinates
from strategies.adaptive_zoom import _downscale
from strategies.base import Prediction, Strategy
from strategies.baseline import SYSTEM_PROMPT


class MultiScaleVoteZoomStrategy(Strategy):
    name = "multiscale_vote_zoom"

    def __init__(
        self,
        max_coarse_edge: int = 1280,
        wide_fraction: float = 0.42,
        tight_fraction: float = 0.22,
        min_crop_px: int = 384,
    ):
        self.max_coarse_edge = max_coarse_edge
        self.wide_fraction = wide_fraction
        self.tight_fraction = tight_fraction
        self.min_crop_px = min_crop_px

    def _crop_box(self, cx: float, cy: float, w: int, h: int, frac: float) -> tuple[int, int, int, int]:
        cw = min(w, max(self.min_crop_px, int(round(w * frac))))
        ch = min(h, max(self.min_crop_px, int(round(h * frac))))
        x1 = max(0, min(w - cw, int(round(cx - cw / 2.0))))
        y1 = max(0, min(h - ch, int(round(cy - ch / 2.0))))
        return x1, y1, x1 + cw, y1 + ch

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        w, h = image.size
        prompt = f"Locate the UI element for: {instruction}"

        coarse_img = _downscale(image, self.max_coarse_edge)
        out1 = model.generate(
            image=coarse_img, user_prompt=prompt, system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20, temperature=0.0,
        )
        x1, y1 = parse_coordinates(out1.text, w, h)
        if x1 is None or y1 is None:
            return Prediction(
                x=None, y=None, confidence=0.0, raw_output=out1.text,
                input_tokens=out1.input_tokens, output_tokens=out1.output_tokens,
                passes=1, meta={"latency_ms": out1.latency_ms},
            )

        # Wide native-res crop centered on Pass 1.
        wb = self._crop_box(x1, y1, w, h, self.wide_fraction)
        wcrop = image.crop(wb)
        out2 = model.generate(
            image=wcrop, user_prompt=prompt, system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20, temperature=0.0,
        )
        wx, wy = parse_coordinates(out2.text, wcrop.size[0], wcrop.size[1])
        x2 = wb[0] + wx if wx is not None else x1
        y2 = wb[1] + wy if wy is not None else y1

        # Tight native-res crop centered on Pass 2.
        tb = self._crop_box(x2, y2, w, h, self.tight_fraction)
        tcrop = image.crop(tb)
        out3 = model.generate(
            image=tcrop, user_prompt=prompt, system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20, temperature=0.0,
        )
        tx, ty = parse_coordinates(out3.text, tcrop.size[0], tcrop.size[1])
        if tx is not None and ty is not None:
            x3, y3 = tb[0] + tx, tb[1] + ty
            # Weighted consensus favoring the tightest native-res view.
            fx = 0.35 * x2 + 0.65 * x3
            fy = 0.35 * y2 + 0.65 * y3
            dist_norm = (((x3 - x2) / max(w, 1)) ** 2 + ((y3 - y2) / max(h, 1)) ** 2) ** 0.5
            conf = float(1.0 / (1.0 + 15.0 * dist_norm))
        else:
            fx, fy = x2, y2
            conf = 0.4

        return Prediction(
            x=fx,
            y=fy,
            confidence=conf,
            raw_output=f"p1={out1.text} | p2={out2.text} | p3={out3.text}",
            input_tokens=out1.input_tokens + out2.input_tokens + out3.input_tokens,
            output_tokens=out1.output_tokens + out2.output_tokens + out3.output_tokens,
            passes=3,
            meta={
                "latency_ms": out1.latency_ms + out2.latency_ms + out3.latency_ms,
                "wide_box": list(wb),
                "tight_box": list(tb),
            },
        )
