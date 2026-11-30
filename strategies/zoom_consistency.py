"""Om Labs Zoom Consistency Confidence Signal & Multi-Specialist Router.

Reference:
  - Om Labs (2026), "Zoom Consistency: A Free Confidence Signal in Multi-Step
    Visual Grounding Pipelines" (80.9% ScreenSpot-Pro).
  - DiMo-GUI (EMNLP 2025, arXiv:2507.00008), progressive multi-scale recovery.

Core insight:
  In any coarse-to-fine grounding pipeline (Pass 1 -> crop -> Pass 2 -> crop -> Pass 3),
  the normalized geometric distance between Pass t's refined click and Pass (t-1)'s
  crop center is a FREE, calibration-independent confidence signal:
      drift = ||p_t - clamp(p_{t-1}, box_t)||_2 / diag(box_t)
      zc    = max(0.0, 1.0 - 2.0 * drift)

  Because `zc` is purely geometric, it enables:
    1. Single-model uncertainty recovery: when `zc_12 < tau_recover`, re-center a
       wider recovery crop (0.60x @ 1.8x) on `p2` before the final 0.25x @ 2.5x snap.
    2. Calibration-free Multi-Specialist Routing across distinct 0.8B LoRA/checkpoints
       (e.g. V2-OPD-Holo4-27B Dense + V2-OPD-Holo4-35B-A3B MoE + Base/RLOO), skipping
       secondary specialists whenever the primary achieves high `zc`.
    3. Exact-pixel selection (never averaging clicks across adjacent micro-icons).
"""

from __future__ import annotations

import math
from typing import Any


def compute_zoom_consistency(
    prev_xy: tuple[float, float] | None,
    curr_xy: tuple[float, float] | None,
    crop_box: tuple[int, int, int, int] | None,
) -> float:
    """Compute geometric Zoom Consistency in [0.0, 1.0] for one zoom transition.

    Returns 0.0 if either prediction is missing or invalid.
    """
    if prev_xy is None or curr_xy is None or crop_box is None:
        return 0.0
    px0, py0 = prev_xy
    px1, py1 = curr_xy
    if px0 is None or py0 is None or px1 is None or py1 is None:
        return 0.0
    bx1, by1, bx2, by2 = crop_box
    cw = max(float(bx2 - bx1), 1.0)
    ch = max(float(by2 - by1), 1.0)
    crop_diag = max(math.hypot(cw, ch), 1.0)

    # Expected anchor of previous click inside this crop (clamped at image borders).
    anchor_x = max(float(bx1), min(float(bx2), float(px0)))
    anchor_y = max(float(by1), min(float(by2), float(py0)))
    drift = math.hypot(float(px1) - anchor_x, float(py1) - anchor_y) / crop_diag
    return max(0.0, min(1.0, 1.0 - 2.0 * drift))


def aggregate_zoom_consistency(
    zc_12: float | None,
    zc_23: float | None = None,
    *,
    w12: float = 0.45,
    w23: float = 0.55,
) -> float:
    """Combine coarse (P1->P2) and fine (P2->P3) zoom consistency scores into [0, 1]."""
    if zc_12 is None and zc_23 is None:
        return 0.0
    if zc_23 is None:
        return max(0.0, min(1.0, float(zc_12 or 0.0)))
    if zc_12 is None:
        return max(0.0, min(1.0, float(zc_23)))
    return max(0.0, min(1.0, w12 * float(zc_12) + w23 * float(zc_23)))


def needs_uncertainty_recovery(zc_12: float, *, tau_recover: float = 0.65) -> bool:
    """True when Pass 2 jumped far enough from Pass 1 to warrant a wider 0.60x recovery crop."""
    return float(zc_12) < tau_recover


def should_fast_accept(
    zc_score: float,
    confidence: float,
    *,
    tau_zc: float = 0.88,
    tau_conf: float = 0.85,
) -> bool:
    """True when primary specialist is geometrically locked-in and can skip secondary routing."""
    return float(zc_score) >= tau_zc and float(confidence) >= tau_conf


def make_four_quadrant_crops(
    image: Any,
    *,
    frac: float = 0.58,
    upscale: float = 1.8,
    max_edge: int = 1920,
) -> list[tuple[Any, tuple[int, int, int, int], int, int]]:
    """Generate 4 overlapping (TL, TR, BL, BR) upscaled quadrant crops for zc < 0.85 global recovery.

    Default `frac=0.58` gives a 16% overlap band across both centerlines so UI elements near
    midlines are never sliced in half.
    """
    from PIL import Image

    w, h = image.size
    cw = max(128, min(w, int(round(w * frac))))
    ch = max(128, min(h, int(round(h * frac))))
    boxes = [
        (0, 0, cw, ch),                  # Top-Left
        (w - cw, 0, w, ch),              # Top-Right
        (0, h - ch, cw, h),              # Bottom-Left
        (w - cw, h - ch, w, h),          # Bottom-Right
    ]
    out: list[tuple[Any, tuple[int, int, int, int], int, int]] = []
    for bx1, by1, bx2, by2 in boxes:
        crop = image.crop((bx1, by1, bx2, by2)).convert("RGB")
        bw, bh = crop.size
        eff = min(upscale, max_edge / max(bw, bh, 1))
        if eff > 1.05:
            up = crop.resize((max(32, int(round(bw * eff))), max(32, int(round(bh * eff)))), Image.Resampling.LANCZOS)
        else:
            up = crop
        out.append((up, (bx1, by1, bx2, by2), bw, bh))
    return out


def select_quadrant_winner(
    orig_xy: tuple[float, float] | None,
    orig_zc: float,
    orig_conf: float,
    quad_candidates: list[tuple[tuple[float, float], float, float]],
    *,
    w_zc: float = 0.70,
    w_conf: float = 0.30,
    orig_prior: float = 0.04,
) -> tuple[tuple[float, float] | None, float, float, bool]:
    """Compare original low-zc prediction against verified quadrant candidates `(xy, zc_q, conf_q)`.

    Returns `(best_xy, best_zc, best_conf, replaced_by_quad)`.
    """
    best_xy = orig_xy
    best_zc = float(orig_zc)
    best_conf = float(orig_conf)
    best_score = (w_zc * best_zc + w_conf * best_conf + orig_prior) if orig_xy is not None else -1e18
    replaced = False

    for q_xy, q_zc, q_conf in quad_candidates:
        if q_xy is None or q_xy[0] is None or q_xy[1] is None:
            continue
        sc = w_zc * float(q_zc) + w_conf * float(q_conf)
        if sc > best_score:
            best_score = sc
            best_xy = q_xy
            best_zc = float(q_zc)
            best_conf = float(q_conf)
            replaced = True
    return best_xy, best_zc, best_conf, replaced


def select_best_specialist(
    candidates: list[dict[str, Any]],
    img_size: tuple[int, int] | list[int],
    *,
    w_zc: float = 0.60,
    w_conf: float = 0.25,
    w_agree: float = 0.15,
    agree_radius_frac: float = 0.020,
    prior_bonuses: list[float] | None = None,
) -> tuple[int, dict[str, Any]]:
    """Select the best specialist prediction using calibration-free Zoom Consistency + consensus.

    Each candidate dict must have keys `pred_x`, `pred_y`, and optional `zoom_consistency`,
    `confidence`. Never averages clicks across distant micro-icons; returns the winning
    specialist's exact `(pred_x, pred_y)`.
    """
    if not candidates:
        raise ValueError("candidates must be non-empty")

    w, h = float(img_size[0]), float(img_size[1])
    diag = max(math.hypot(w, h), 1.0)
    agree_px = agree_radius_frac * diag

    valid_idx = [
        i for i, c in enumerate(candidates)
        if c.get("pred_x") is not None and c.get("pred_y") is not None
    ]
    if not valid_idx:
        return 0, candidates[0]
    if len(valid_idx) == 1:
        idx = valid_idx[0]
        return idx, candidates[idx]

    has_zc = any(c.get("zoom_consistency") is not None for c in candidates)
    eff_w_zc = w_zc if has_zc else 0.0
    eff_w_conf = w_conf if has_zc else (w_zc + w_conf)

    best_idx = valid_idx[0]
    best_score = -1e18
    for i in valid_idx:
        ci = candidates[i]
        xi, yi = float(ci["pred_x"]), float(ci["pred_y"])
        zc = float(ci.get("zoom_consistency") or 0.0)
        conf = float(ci.get("confidence") or 0.0)

        # Count how many other specialists spatially agree within `agree_px`.
        n_other = max(len(valid_idx) - 1, 1)
        agrees = 0
        for j in valid_idx:
            if j == i:
                continue
            cj = candidates[j]
            d = math.hypot(xi - float(cj["pred_x"]), yi - float(cj["pred_y"]))
            if d <= agree_px:
                agrees += 1
        agree_frac = agrees / n_other

        prior = float(prior_bonuses[i]) if (prior_bonuses and i < len(prior_bonuses)) else 0.0
        score = eff_w_zc * zc + eff_w_conf * conf + w_agree * agree_frac + prior
        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx, candidates[best_idx]
