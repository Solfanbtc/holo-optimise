"""2x-Upscaled Confidence-Gated Zoom Strategy (breaks Holo-3.1-0.8B's 32x32 ViT patch limit).

Physics insight:
- Holo-3.1-0.8B ViT uses patch_size=16, merge_size=2 -> 1 visual token = 32x32 px.
- A 20x20 px 4K icon occupies <0.4 visual tokens; cropping WITHOUT upscaling still leaves it
  20x20 px (<0.4 tokens)!
- Cropping a 0.45x window around Pass 1 and upscaling 2.0x with LANCZOS turns a 20x20 px
  micro-icon into 40x40 px (4 full visual tokens!) — the exact scale where Holo-3.1-0.8B
  already achieves 88.9% accuracy on ScreenSpot-v2.
- Confidence gating keeps easy text clicks at 1 pass (fast, zero regression on text).
"""

from __future__ import annotations

import math
from typing import Any

from PIL import Image

from harness.models import parse_coordinates
from strategies.base import Prediction, Strategy
from strategies.baseline import SYSTEM_PROMPT
from strategies.trained_zoom import compute_crop_box


class UpscaledZoomStrategy(Strategy):
    """Confidence-gated 0.45x crop + 2.0x Lanczos upscale for micro-icon super-resolution."""

    name = "upscaled_zoom"

    def __init__(
        self,
        confidence_threshold: float = -0.15,
        crop_ratio: float = 0.45,
        upscale_factor: float = 2.0,
        max_upscaled_edge: int = 3456,
        always_zoom: bool = False,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.crop_ratio = crop_ratio
        self.upscale_factor = upscale_factor
        self.max_upscaled_edge = max_upscaled_edge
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
                x=None, y=None, confidence=0.0, raw_output=out1.text,
                input_tokens=out1.input_tokens, output_tokens=out1.output_tokens,
                passes=1, meta={"latency_ms": out1.latency_ms, "zoomed": False},
            )

        if not self.always_zoom and lp1 >= self.confidence_threshold:
            return Prediction(
                x=x1, y=y1, confidence=conf1, raw_output=out1.text,
                input_tokens=out1.input_tokens, output_tokens=out1.output_tokens,
                passes=1, meta={"latency_ms": out1.latency_ms, "zoomed": False, "lp1": lp1},
            )

        bx1, by1, bx2, by2 = compute_crop_box(x1, y1, w, h, crop_ratio=self.crop_ratio)
        crop = image.crop((bx1, by1, bx2, by2))
        cw, ch = crop.size

        # Super-resolve crop 2.0x (capped at max_upscaled_edge) so tiny icons get 4x more ViT tokens.
        scale = min(self.upscale_factor, self.max_upscaled_edge / max(cw, ch, 1))
        if scale > 1.05:
            up_w = max(32, int(round(cw * scale)))
            up_h = max(32, int(round(ch * scale)))
            up_crop = crop.resize((up_w, up_h), Image.Resampling.LANCZOS)
        else:
            up_crop = crop

        out2 = model.generate(
            image=up_crop,
            user_prompt=f"Locate the UI element for: {instruction}",
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
            return_confidence=True,
        )
        # parse_coordinates normalizes [0, 1000] directly into crop dimensions (cw, ch)!
        lx, ly = parse_coordinates(out2.text, cw, ch)
        lp2 = out2.mean_logprob if out2.mean_logprob is not None else -0.5

        total_in = out1.input_tokens + out2.input_tokens
        total_out = out1.output_tokens + out2.output_tokens
        total_ms = out1.latency_ms + out2.latency_ms

        if lx is None or ly is None:
            return Prediction(
                x=x1, y=y1, confidence=conf1, raw_output=f"{out1.text} | {out2.text}",
                input_tokens=total_in, output_tokens=total_out, passes=2,
                meta={"latency_ms": total_ms, "zoomed": True, "fallback_p1": True},
            )

        # Border guard + confidence guard: reject Pass 2 if it hugs the crop border or is much less confident.
        if (
            lx < 0.03 * cw or lx > 0.97 * cw or ly < 0.03 * ch or ly > 0.97 * ch
            or (lp2 < lp1 - 0.35)
        ):
            return Prediction(
                x=x1, y=y1, confidence=conf1, raw_output=f"{out1.text} | {out2.text}",
                input_tokens=total_in, output_tokens=total_out, passes=2,
                meta={"latency_ms": total_ms, "zoomed": True, "fallback_p1_guard": True, "lp1": lp1, "lp2": lp2},
            )

        fx = max(0.0, min(float(w - 1), bx1 + lx))
        fy = max(0.0, min(float(h - 1), by1 + ly))
        conf2 = math.exp(max(-8.0, min(0.0, lp2)))
        return Prediction(
            x=fx, y=fy, confidence=conf2, raw_output=f"{out1.text} | {out2.text}",
            input_tokens=total_in, output_tokens=total_out, passes=2,
            meta={"latency_ms": total_ms, "zoomed": True, "lp1": lp1, "lp2": lp2, "scale": round(scale, 2)},
        )


class UpscaledZoomAlwaysStrategy(UpscaledZoomStrategy):
    """Always runs 2x-upscaled 0.45x Pass 2 (for ablation vs confidence-gated fast path)."""

    name = "upscaled_zoom_always"

    def __init__(self) -> None:
        super().__init__(always_zoom=True)


class RecursiveUpscaledZoomStrategy(Strategy):
    """3-stage coarse-to-fine super-resolution zoom (1.0x -> 0.50x@2x -> 0.25x@2.5x).

    Confidence-gated at every stage:
    - Confident pass 1 exits immediately (1 pass, fast).
    - Uncertain pass 1 zooms to 0.50x crop (85%+ oracle containment!) upscaled 2.0x.
    - If pass 2 is STILL uncertain, zooms to 0.25x tight crop upscaled 2.5x.
    """

    name = "recursive_upscaled_zoom"

    def __init__(
        self,
        p1_threshold: float = -0.15,
        p2_threshold: float = -0.12,
        max_upscaled_edge: int = 3456,
    ) -> None:
        self.p1_threshold = p1_threshold
        self.p2_threshold = p2_threshold
        self.max_upscaled_edge = max_upscaled_edge

    def _zoom_pass(
        self,
        image: Image.Image,
        cx: float,
        cy: float,
        crop_ratio: float,
        upscale_factor: float,
        instruction: str,
        model: Any,
    ) -> tuple[float | None, float | None, float, Any, tuple[int, int, int, int]]:
        w, h = image.size
        bx1, by1, bx2, by2 = compute_crop_box(cx, cy, w, h, crop_ratio=crop_ratio)
        crop = image.crop((bx1, by1, bx2, by2))
        cw, ch = crop.size
        scale = min(upscale_factor, self.max_upscaled_edge / max(cw, ch, 1))
        up_crop = (
            crop.resize((max(32, int(round(cw * scale))), max(32, int(round(ch * scale)))), Image.Resampling.LANCZOS)
            if scale > 1.05
            else crop
        )
        out = model.generate(
            image=up_crop,
            user_prompt=f"Locate the UI element for: {instruction}",
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
            return_confidence=True,
        )
        lx, ly = parse_coordinates(out.text, cw, ch)
        lp = out.mean_logprob if out.mean_logprob is not None else -0.5
        if lx is None or ly is None or lx < 0.04 * cw or lx > 0.96 * cw or ly < 0.04 * ch or ly > 0.96 * ch:
            return None, None, lp, out, (bx1, by1, bx2, by2)
        return max(0.0, min(float(w - 1), bx1 + lx)), max(0.0, min(float(h - 1), by1 + ly)), lp, out, (bx1, by1, bx2, by2)

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        w, h = image.size
        diag = max(math.hypot(w, h), 1.0)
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
        tot_in, tot_out, tot_ms = out1.input_tokens, out1.output_tokens, out1.latency_ms
        raws = [out1.text]

        if x1 is None or y1 is None or lp1 >= self.p1_threshold:
            return Prediction(
                x=x1, y=y1, confidence=math.exp(max(-8.0, min(0.0, lp1))) if x1 is not None else 0.0,
                raw_output=out1.text, input_tokens=tot_in, output_tokens=tot_out,
                passes=1, meta={"latency_ms": tot_ms, "stage": 1, "lp1": lp1},
            )

        x2, y2, lp2, out2, _ = self._zoom_pass(image, x1, y1, 0.50, 2.0, instruction, model)
        tot_in += out2.input_tokens
        tot_out += out2.output_tokens
        tot_ms += out2.latency_ms
        raws.append(out2.text)

        cur_x, cur_y, cur_lp = (x2, y2, lp2) if (x2 is not None and lp2 >= lp1 - 0.35) else (x1, y1, lp1)
        # Convergence early-stop: if Pass 1 and Pass 2 already agree tightly (<1.2% of diag), stop in 2 passes!
        p12_dist = math.hypot(cur_x - x1, cur_y - y1) if x2 is not None else diag
        if cur_lp >= self.p2_threshold or (x2 is not None and p12_dist <= 0.012 * diag):
            return Prediction(
                x=cur_x, y=cur_y, confidence=math.exp(max(-8.0, min(0.0, cur_lp))),
                raw_output=" | ".join(raws), input_tokens=tot_in, output_tokens=tot_out,
                passes=2, meta={"latency_ms": tot_ms, "stage": 2, "lp1": lp1, "lp2": lp2, "p12_dist": round(p12_dist, 1)},
            )

        x3, y3, lp3, out3, _ = self._zoom_pass(image, cur_x, cur_y, 0.25, 2.5, instruction, model)
        tot_in += out3.input_tokens
        tot_out += out3.output_tokens
        tot_ms += out3.latency_ms
        raws.append(out3.text)

        final_x, final_y, final_lp = (x3, y3, lp3) if (x3 is not None and lp3 >= cur_lp - 0.35) else (cur_x, cur_y, cur_lp)
        return Prediction(
            x=final_x, y=final_y, confidence=math.exp(max(-8.0, min(0.0, final_lp))),
            raw_output=" | ".join(raws), input_tokens=tot_in, output_tokens=tot_out,
            passes=3, meta={"latency_ms": tot_ms, "stage": 3, "lp1": lp1, "lp2": lp2, "lp3": lp3},
        )
