"""Sub-Patch Shift Ensemble strategy to break Holo-3.1-0.8B's 32x32 ViT patch grid.

Why this works on Holo-3.1-0.8B:
- Qwen3.5 ViT uses patch_size=16, merge_size=2 -> 1 visual token = 32x32 px.
- A 20x20 px 4K icon straddling a 32x32 boundary gets split across 2-4 tokens.
- Padding top/left by (+16px, 0) and (0, +16px) shifts every boundary by half a patch,
  placing split micro-icons cleanly inside a single visual token.
- Confidence gating keeps easy text clicks at 1 pass (fast) and only triggers the
  2 extra half-patch views on uncertain micro-targets.
"""

from __future__ import annotations

import math
from typing import Any

from PIL import Image, ImageOps

from harness.models import parse_coordinates
from strategies.base import Prediction, Strategy
from strategies.baseline import SYSTEM_PROMPT

DEFAULT_SHIFTS: tuple[tuple[int, int], ...] = ((0, 0), (16, 0), (0, 16))


def consensus_point(
    points: list[tuple[float, float, float]],
    cluster_radius_px: float = 28.0,
) -> tuple[float, float] | tuple[None, None]:
    """Outlier-resistant confidence-weighted consensus across shifted views.

    Each element is (x, y, weight). If a tight pair/cluster agrees within
    cluster_radius_px, return the weighted mean of the highest-weight cluster;
    otherwise fall back to the highest-weight view.
    """
    if not points:
        return None, None
    if len(points) == 1:
        return points[0][0], points[0][1]

    best_cluster: list[tuple[float, float, float]] = []
    best_score = -1.0
    for i, (xi, yi, _) in enumerate(points):
        cluster = [
            p for p in points
            if math.hypot(p[0] - xi, p[1] - yi) <= cluster_radius_px
        ]
        score = len(cluster) * 10.0 + sum(p[2] for p in cluster)
        if score > best_score:
            best_score = score
            best_cluster = cluster

    if len(best_cluster) >= 2:
        w_sum = sum(p[2] for p in best_cluster)
        if w_sum <= 0:
            return best_cluster[0][0], best_cluster[0][1]
        cx = sum(p[0] * p[2] for p in best_cluster) / w_sum
        cy = sum(p[1] * p[2] for p in best_cluster) / w_sum
        return cx, cy

    top = max(points, key=lambda p: p[2])
    return top[0], top[1]


class SubPatchShiftStrategy(Strategy):
    """Adaptive half-patch shift ensemble (0,0), (+16,0), (0,+16) with confidence gating."""

    name = "subpatch_shift"

    def __init__(
        self,
        confidence_threshold: float = -0.18,
        shifts: tuple[tuple[int, int], ...] = DEFAULT_SHIFTS,
        cluster_radius_px: float = 28.0,
        always_ensemble: bool = False,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.shifts = shifts
        self.cluster_radius_px = cluster_radius_px
        self.always_ensemble = always_ensemble

    def _run_view(
        self,
        image: Image.Image,
        instruction: str,
        model: Any,
        dx: int,
        dy: int,
    ) -> tuple[float | None, float | None, float, Any]:
        view = (
            ImageOps.expand(image, border=(dx, dy, 0, 0), fill=(24, 24, 28))
            if (dx > 0 or dy > 0)
            else image
        )
        out = model.generate(
            image=view,
            user_prompt=f"Locate the UI element for: {instruction}",
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
            return_confidence=True,
        )
        vw, vh = view.size
        px, py = parse_coordinates(out.text, vw, vh)
        if px is None or py is None:
            return None, None, -10.0, out
        w, h = image.size
        ux = max(0.0, min(float(w - 1), px - dx))
        uy = max(0.0, min(float(h - 1), py - dy))
        lp = out.mean_logprob if out.mean_logprob is not None else -0.5
        return ux, uy, float(lp), out

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        total_in = 0
        total_out = 0
        total_ms = 0.0
        passes = 0
        candidates: list[tuple[float, float, float]] = []
        raw_outputs: list[str] = []

        for idx, (dx, dy) in enumerate(self.shifts):
            ux, uy, lp, out = self._run_view(image, instruction, model, dx, dy)
            passes += 1
            total_in += out.input_tokens
            total_out += out.output_tokens
            total_ms += out.latency_ms
            raw_outputs.append(out.text)

            if ux is not None and uy is not None:
                weight = math.exp(max(-8.0, min(0.0, lp)))
                candidates.append((ux, uy, weight))

            # Fast path: high-confidence view 0 skips extra views to preserve low latency.
            if idx == 0 and not self.always_ensemble and ux is not None and lp >= self.confidence_threshold:
                return Prediction(
                    x=ux,
                    y=uy,
                    confidence=math.exp(max(-8.0, min(0.0, lp))),
                    raw_output=out.text,
                    input_tokens=total_in,
                    output_tokens=total_out,
                    passes=1,
                    meta={"latency_ms": total_ms, "fast_path": True, "mean_logprob": lp},
                )

        cx, cy = consensus_point(candidates, cluster_radius_px=self.cluster_radius_px)
        conf = max((c[2] for c in candidates), default=0.0)
        return Prediction(
            x=cx,
            y=cy,
            confidence=conf,
            raw_output=" | ".join(raw_outputs),
            input_tokens=total_in,
            output_tokens=total_out,
            passes=passes,
            meta={
                "latency_ms": total_ms,
                "fast_path": False,
                "num_valid_views": len(candidates),
            },
        )
