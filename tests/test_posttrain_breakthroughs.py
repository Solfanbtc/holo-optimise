"""Unit tests for RLOO (Look Back), Red-Dot 1-Token Verifier, and Zoom Write-Back."""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image

from strategies.reddot_verifier import (
    candidates_disagree,
    draw_red_reticle,
    select_verified_candidate,
)
from train.grpo import compute_advantages, group_advantages, rloo_advantages
from train.zoom_writeback import make_surrogate_zoom_crop, trajectory_weight


def test_rloo_advantages_exact_unbiased_and_zero_sum() -> None:
    rewards = [1.0, 0.2, 0.4, 0.8]
    advs = rloo_advantages(rewards)
    # Exact formula: r_i - mean_{j != i}(r_j)
    # sum = 2.4 -> for r_0=1.0: 1.0 - 1.4/3 = 0.533333...
    assert math.isclose(advs[0], 1.0 - (2.4 - 1.0) / 3.0, abs_tol=1e-6)
    assert math.isclose(sum(advs), 0.0, abs_tol=1e-6)
    # Unlike GRPO, RLOO scales linearly with reward spread (no std-division explosion!)
    small_spread = [0.501, 0.500, 0.500, 0.500]
    adv_rloo = rloo_advantages(small_spread)
    adv_grpo = group_advantages(small_spread)
    assert max(abs(a) for a in adv_rloo) < 0.01
    assert max(abs(a) for a in adv_grpo) > 1.0


def test_rloo_zero_variance_returns_zeros() -> None:
    assert rloo_advantages([0.5, 0.5, 0.5, 0.5]) == [0.0, 0.0, 0.0, 0.0]
    assert rloo_advantages([0.9]) == [0.0]
    assert compute_advantages([1.0, 0.0], mode="rloo") == [1.0, -1.0]
    assert len(compute_advantages([1.0, 0.0], mode="grpo")) == 2


def test_draw_red_reticle_preserves_center_pixel_and_handles_corners() -> None:
    # Solid blue image with a bright green 3x3 micro-icon at corner (20, 25)
    im = Image.new("RGB", (1920, 1080), (20, 40, 80))
    im.putpixel((20, 25), (0, 255, 0))

    patch = draw_red_reticle(im, 20.0, 25.0, patch_size=384, ring_radius=12)
    assert patch.size == (384, 384)
    # Corner clamped to bx1=0, by1=0 -> exact center pixel (20, 25) must stay unoccluded green!
    assert patch.getpixel((20, 25)) == (0, 255, 0)
    # Ring at radius 12 should be red!
    r_px = patch.getpixel((32, 25))
    assert r_px[0] > 200 and r_px[1] < 80


def test_candidates_disagree_and_verified_selection() -> None:
    assert not candidates_disagree((500.0, 500.0), (505.0, 504.0), (1920, 1080), min_diag_frac=0.015)
    assert candidates_disagree((500.0, 500.0), (580.0, 500.0), (1920, 1080), min_diag_frac=0.015)
    assert not candidates_disagree((None, None), (500.0, 500.0), (1920, 1080))

    cands = [(100.0, 100.0), (250.0, 250.0)]
    # Near tie -> deeper zoom (idx=1) wins via zoom_prior=0.15
    assert select_verified_candidate(cands, [0.50, 0.45], zoom_prior=0.15) == 1
    # Clear verifier win for earlier pass -> overrides zoom drift regression!
    assert select_verified_candidate(cands, [1.80, -0.40], zoom_prior=0.15) == 0


def test_trajectory_weight_prioritizes_hard_zoom_corrections() -> None:
    hard = {"passes": 3, "zoom_shift_diag": 0.04, "p1_lp": -0.45, "deep_lp": -0.10}
    moderate = {"passes": 2, "zoom_shift_diag": 0.01, "p1_lp": -0.20, "deep_lp": -0.15}
    easy = {"passes": 1, "zoom_shift_diag": 0.0, "p1_lp": -0.05, "deep_lp": -0.05}
    assert trajectory_weight(hard) == 2.0
    assert trajectory_weight(moderate) == 1.25
    assert trajectory_weight(easy) == 0.65


def test_surrogate_zoom_crop_keeps_target_inside_and_normalized() -> None:
    im = Image.new("RGB", (2560, 1440), (30, 30, 30))
    rng = random.Random(123)
    for target, anchor in [
        ((1280.0, 720.0), (1200.0, 760.0)),
        ((40.0, 35.0), (120.0, 90.0)),
        ((2510.0, 1400.0), (2000.0, 1100.0)),
        ((900.0, 500.0), None),
    ]:
        up_crop, nx, ny = make_surrogate_zoom_crop(
            im, target, anchor, rng, min_scale=0.35, max_scale=0.55, upscale_factor=2.0, max_edge=1920
        )
        assert max(up_crop.size) <= 1920
        assert 0 <= nx <= 1000
        assert 0 <= ny <= 1000
        # Target must stay inside interior except right at extreme image corners
        if 200 < target[0] < 2360:
            assert 100 <= nx <= 900
        if 200 < target[1] < 1240:
            assert 100 <= ny <= 900
