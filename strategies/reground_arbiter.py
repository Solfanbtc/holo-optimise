"""In-Distribution Self-Consistency Re-Grounding Arbiter for Multi-Scale GUI Zoom.

Forensic autopsy of zero-shot Yes/No verification on Holo-3.1-0.8B (OSWorld-G n=470)
revealed two concrete issues:
  1. Unweighted majority voting allowed blurry Pass 1 (1.0x) + Pass 2 (0.50x) to
     outvote sharp Pass 3 (0.25x @ 2.5x) on tiny micro-icons (-1.46 pts on icons).
  2. Holo-3.1-0.8B is trained strictly for {"x": ..., "y": ...} grounding, NOT "Yes/No"
     binary VQA, making zero-shot P(Yes)/P(No) under-calibrated.

Fix (100% in-distribution):
  - Weight multi-scale candidate clusters by effective pixel magnification
    (Pass 1 = 1.0, Pass 2 = 2.0, Pass 3 mid = 2.4, Pass 3 tight = 2.8).
  - When clusters disagree, extract a local 384x384 crop upscaled 1.5x (576x576, matching
    ScreenSpot-v2's ~89% native scale) around each candidate centroid and ask Holo-3.1-0.8B
    its OWN native grounding task in one batched call.
  - A true target re-grounds dead-center near (500, 500) with high coordinate logprob,
    AND provides free sub-pixel micro-refinement when the re-click stays within 8% of center!
"""

from __future__ import annotations

import math
from typing import Any

from PIL import Image

from harness import models

STAGE_MAG_WEIGHTS = (1.0, 2.0, 2.4, 2.8)


def stage_magnification_weight(stage_idx: int) -> float:
    """Return effective magnification weight for candidate stage index (0=P1, 1=P2, 2=P3_mid, 3=P3_tight)."""
    if stage_idx < 0:
        return STAGE_MAG_WEIGHTS[0]
    if stage_idx >= len(STAGE_MAG_WEIGHTS):
        return STAGE_MAG_WEIGHTS[-1]
    return STAGE_MAG_WEIGHTS[stage_idx]


def cluster_candidates_weighted(
    candidates: list[tuple[float, float, int]],
    img_size: tuple[int, int],
    *,
    radius_frac: float = 0.015,
) -> list[tuple[tuple[float, float], float, int]]:
    """Cluster `(x, y, stage_idx)` candidates with magnification-weighted centroids & total weight.

    Returns `[(centroid_xy, total_mag_weight, max_stage_idx), ...]` sorted by `max_stage_idx`.
    """
    diag = max(math.hypot(img_size[0], img_size[1]), 1.0)
    radius = radius_frac * diag
    clusters: list[list[tuple[float, float, int, float]]] = []

    for cx, cy, stage_idx in candidates:
        w = stage_magnification_weight(stage_idx)
        placed = False
        for cl in clusters:
            w_sum = sum(p[3] for p in cl)
            mx = sum(p[0] * p[3] for p in cl) / w_sum
            my = sum(p[1] * p[3] for p in cl) / w_sum
            if math.hypot(cx - mx, cy - my) <= radius:
                cl.append((cx, cy, stage_idx, w))
                placed = True
                break
        if not placed:
            clusters.append([(cx, cy, stage_idx, w)])

    out: list[tuple[tuple[float, float], float, int]] = []
    for cl in clusters:
        w_sum = sum(p[3] for p in cl)
        mx = sum(p[0] * p[3] for p in cl) / w_sum
        my = sum(p[1] * p[3] for p in cl) / w_sum
        out.append(((mx, my), w_sum, max(p[2] for p in cl)))
    out.sort(key=lambda item: item[2])
    return out


def make_reground_patch(
    image: Image.Image,
    cx: float,
    cy: float,
    *,
    patch_size: int = 384,
    upscale: float = 1.5,
) -> tuple[Image.Image, tuple[int, int, int, int], float, float]:
    """Extract a clean local patch around `(cx, cy)` and upscale for native re-grounding.

    Returns `(upscaled_patch, (bx1, by1, bx2, by2), expected_rel_x, expected_rel_y)` where
    `expected_rel_x/y` in `[0, 1]` is the exact location of `(cx, cy)` inside the patch
    (normally `0.5, 0.5`, shifted cleanly if clamped at a screen edge).
    """
    w, h = image.size
    pw = min(patch_size, w)
    ph = min(patch_size, h)
    bx1 = max(0, min(w - pw, int(round(cx)) - pw // 2))
    by1 = max(0, min(h - ph, int(round(cy)) - ph // 2))
    bx2 = bx1 + pw
    by2 = by1 + ph

    patch = image.crop((bx1, by1, bx2, by2)).convert("RGB")
    if upscale > 1.05:
        up = patch.resize(
            (max(32, int(round(pw * upscale))), max(32, int(round(ph * upscale)))),
            Image.Resampling.LANCZOS,
        )
    else:
        up = patch
    exp_rx = max(0.0, min(1.0, (cx - bx1) / max(pw, 1)))
    exp_ry = max(0.0, min(1.0, (cy - by1) / max(ph, 1)))
    return up, (bx1, by1, bx2, by2), exp_rx, exp_ry


def score_reground_candidate(
    raw_text: str,
    logprob: float,
    box: tuple[int, int, int, int],
    exp_rx: float,
    exp_ry: float,
    mag_weight: float,
    *,
    sigma: float = 0.14,
    lp_weight: float = 0.60,
    mag_bonus: float = 0.12,
    refine_max_shift: float = 0.08,
) -> tuple[float, tuple[float, float]]:
    """Compute native self-consistency score and optional sub-pixel refined `(x, y)`.

    If the model re-clicks close to `(exp_rx, exp_ry)` inside the candidate patch with
    strong coordinate log-probability, the candidate receives a high consistency score
    (up to ~1.0 + mag_bonus) AND blends 50/50 with the re-clicked point for micro-centering.
    """
    bx1, by1, bx2, by2 = box
    cw = max(bx2 - bx1, 1)
    ch = max(by2 - by1, 1)
    orig_x = bx1 + exp_rx * cw
    orig_y = by1 + exp_ry * ch

    lx, ly = models.parse_coordinates(raw_text, cw, ch)
    if lx is None or ly is None:
        return -10.0, (orig_x, orig_y)

    rx = lx / cw
    ry = ly / ch
    dist = math.hypot(rx - exp_rx, ry - exp_ry)
    consistency = math.exp(-0.5 * (dist / max(sigma, 1e-4)) ** 2)
    clamped_lp = max(-3.0, min(0.0, float(logprob)))
    score = consistency + lp_weight * clamped_lp + mag_bonus * math.log1p(max(mag_weight, 0.0))

    # Micro-refine when re-grounding tightly confirms the same element (< 8% of patch size)
    if dist <= refine_max_shift:
        refined_x = 0.5 * orig_x + 0.5 * (bx1 + lx)
        refined_y = 0.5 * orig_y + 0.5 * (by1 + ly)
    else:
        refined_x, refined_y = orig_x, orig_y
    return float(score), (float(refined_x), float(refined_y))
