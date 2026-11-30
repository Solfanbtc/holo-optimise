"""Adjacent-Mass-Gated Expected-Value Soft-Digit Coordinate Decoding (Zero-Latency Upgrade).

Why greedy argmax loses 0-25px border clicks:
  When a GUI grounder predicts `{"x":482,"y":315}`, greedy decoding picks a single discrete
  digit per position. If the tens digit has `p("8")=0.53` and `p("9")=0.47`, argmax snaps
  hard to `480` instead of the continuous posterior center `485` — shifting the click off a
  16px micro-icon border!

Safety rule (Adjacent-Mass Gate):
  Naive expectation over all 10 digits fails on bimodal uncertainty (e.g. `p("1")=0.55`,
  `p("8")=0.45` -> averages to `4.15` in empty space!). Therefore we apply continuous
  expected-value refinement ONLY when the top-2 digits are strictly ADJACENT (`|d1 - d2| == 1`)
  and combined mass >= `min_adj_mass` (default 0.85), never averaging distant modes.
"""

from __future__ import annotations

import math
from typing import Sequence


def refine_digit_run_expected_value(
    digit_probs_run: Sequence[Sequence[float]],
    *,
    min_adj_mass: float = 0.85,
    refine_from_right: int = 2,
) -> tuple[float, float]:
    """Compute continuous [0, 1000] value and uncertainty (std in [0, 1000] units) for one coordinate.

    Args:
        digit_probs_run: List of 10-way probability vectors (`p("0")..p("9")`) for each digit
            of a single coordinate (1 to 4 digits, left-to-right).
        min_adj_mass: Minimum combined mass of adjacent top-2 digits to enable soft refinement.
        refine_from_right: Only apply soft refinement to the rightmost `k` digits (tens & ones;
            hundreds digit stays crisp unless carry-adjacent).

    Returns:
        (refined_value_0_to_1000, uncertainty_std_0_to_1000)
    """
    L = len(digit_probs_run)
    if L == 0:
        return 0.0, 1000.0

    val = 0.0
    var_total = 0.0
    for idx, probs in enumerate(digit_probs_run):
        if len(probs) != 10:
            continue
        s = sum(max(0.0, float(p)) for p in probs)
        if s <= 0.0:
            continue
        norm = [max(0.0, float(p)) / s for p in probs]
        place = 10.0 ** (L - 1 - idx)
        pos_from_right = L - 1 - idx

        # Sort digits by probability descending
        order = sorted(range(10), key=lambda d: norm[d], reverse=True)
        d1, d2 = order[0], order[1]
        p1, p2 = norm[d1], norm[d2]

        # Compute variance at this place for free uncertainty estimation
        mean_all = sum(d * norm[d] for d in range(10))
        var_d = sum(norm[d] * ((d - mean_all) ** 2) for d in range(10))
        var_total += var_d * (place ** 2)

        # Adjacent-Mass Gate: refine smoothly ONLY when top-2 digits are adjacent (|d1-d2| == 1)
        # and explain >= min_adj_mass of probability mass (unimodal sub-pixel uncertainty!).
        if pos_from_right < refine_from_right and abs(d1 - d2) == 1 and (p1 + p2) >= min_adj_mass and p2 >= 0.12:
            d_eff = (d1 * p1 + d2 * p2) / (p1 + p2)
            # If tens digit is softly shifted toward d2, avoid double-counting ones noise
            val += d_eff * place
        else:
            val += float(d1) * place

    val = max(0.0, min(1000.0, val))
    return val, math.sqrt(max(0.0, var_total))


def decode_soft_xy_from_digit_probs(
    all_digit_probs: Sequence[Sequence[float]],
    raw_x_digits_len: int,
    raw_y_digits_len: int,
    img_w: int,
    img_h: int,
    *,
    min_adj_mass: float = 0.85,
) -> tuple[float | None, float | None, float, float]:
    """Decode refined pixel `(x, y)` and `(sigma_x_px, sigma_y_px)` from coordinate digit distributions."""
    need = raw_x_digits_len + raw_y_digits_len
    if raw_x_digits_len <= 0 or raw_y_digits_len <= 0 or len(all_digit_probs) < need:
        return None, None, 0.0, 0.0

    x_probs = all_digit_probs[:raw_x_digits_len]
    y_probs = all_digit_probs[raw_x_digits_len:need]
    nx, std_nx = refine_digit_run_expected_value(x_probs, min_adj_mass=min_adj_mass)
    ny, std_ny = refine_digit_run_expected_value(y_probs, min_adj_mass=min_adj_mass)

    px = (nx / 1000.0) * float(img_w)
    py = (ny / 1000.0) * float(img_h)
    sx = (std_nx / 1000.0) * float(img_w)
    sy = (std_ny / 1000.0) * float(img_h)
    return px, py, sx, sy
