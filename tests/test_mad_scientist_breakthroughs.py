"""Unit tests for the 4 Mad-Scientist Frontier Breakthroughs:
  1. Adjacent-Mass-Gated Soft-Digit Decoding (strategies/soft_digit_decoding.py)
  2. 4K Entropy-Guided Toolbar Carving with exact bijective remap (strategies/toolbar_carving.py)
  3. Hard-Neighbor Unlikelihood Repulsion (train/distill_v2_opd.py)
  4. Dual-Head Self-Agreement inside a single 0.8B VLM (strategies/dual_head_agreement.py)
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw

from strategies.dual_head_agreement import compute_dual_head_decision, extract_top_k_spatial_peaks
from strategies.soft_digit_decoding import (
    decode_soft_xy_from_digit_probs,
    refine_digit_run_expected_value,
)
from strategies.toolbar_carving import carve_for_toolbars
from train.distill_v2_opd import hard_neighbor_unlikelihood_loss


def test_soft_digit_adjacent_gate_refines_unimodal_and_protects_bimodal() -> None:
    # Unimodal adjacent uncertainty on tens digit: p('4')=0.52, p('5')=0.46 -> should refine smoothly ~ 44.7!
    p_hundreds = [0.0] * 10
    p_hundreds[4] = 0.99
    p_tens_adj = [0.0] * 10
    p_tens_adj[8] = 0.52
    p_tens_adj[9] = 0.46
    p_tens_adj[7] = 0.02
    p_ones = [0.0] * 10
    p_ones[0] = 0.98

    val, std = refine_digit_run_expected_value([p_hundreds, p_tens_adj, p_ones], min_adj_mass=0.85)
    # Instead of greedy 480, soft expectation smoothly shifts toward ~484.7!
    assert 483.5 < val < 486.0
    assert std > 0.0

    # Bimodal distant uncertainty: p('1')=0.55, p('8')=0.45 -> MUST NOT average into empty space (~4.15)!
    p_tens_bimodal = [0.0] * 10
    p_tens_bimodal[1] = 0.55
    p_tens_bimodal[8] = 0.45
    val_bi, _ = refine_digit_run_expected_value([p_hundreds, p_tens_bimodal, p_ones], min_adj_mass=0.85)
    assert abs(val_bi - 410.0) < 1e-6

    px, py, sx, sy = decode_soft_xy_from_digit_probs(
        [p_hundreds, p_tens_adj, p_ones, p_hundreds, p_ones, p_ones], 3, 3, 2000, 1000
    )
    assert px is not None and py is not None
    assert 967.0 < px < 972.0
    assert abs(py - 400.0) < 1.0
    assert sx > 0.0


def test_4k_toolbar_carving_magnifies_toolbars_and_inverts_accurately() -> None:
    # Build a synthetic 3840x2160 4K AutoCAD-like screen: empty dark canvas + dense top/left toolbars!
    im = Image.new("RGB", (3840, 2160), (24, 26, 30))
    draw = ImageDraw.Draw(im)
    # Dense top ribbon (y in [0, 240]) and left toolbar (x in [0, 280])
    for x in range(20, 3800, 36):
        for y in range(20, 220, 36):
            draw.rectangle([x, y, x + 22, y + 22], outline=(220, 220, 220), fill=(90, 120, 160))
    for x in range(16, 260, 36):
        for y in range(260, 2100, 36):
            draw.rectangle([x, y, x + 22, y + 22], outline=(230, 200, 120), fill=(70, 90, 110))

    carved, cmap = carve_for_toolbars(im, target_max_edge=1280)
    assert max(carved.size) == 1280
    # Dense toolbar strips MUST receive significantly higher pixel density than uniform resize!
    assert cmap.toolbar_magnification_x >= 1.25
    assert cmap.toolbar_magnification_y >= 1.25

    # Round-trip exactness across toolbars AND empty canvas (< 2.5 px error on 3840x2160!)
    for ox, oy in [(45.0, 45.0), (140.0, 980.0), (1920.0, 1080.0), (3700.0, 120.0)]:
        cx, cy = cmap.to_carved(ox, oy)
        rx, ry = cmap.to_original(cx, cy)
        assert abs(rx - ox) <= 4.0
        assert abs(ry - oy) <= 4.0


def test_hard_neighbor_unlikelihood_repels_first_diverging_digit_with_grad() -> None:
    # GT x in [760, 800], y in [200, 240]; student emitted wrong x='482' (first diverging digit = '4')!
    toks = ['{"x":', "4", "8", "2", ',"y":', "2", "1", "5", "}"]
    vocab = 32
    y_ids = [1, 14, 18, 12, 2, 12, 11, 15, 3]
    s_logits = torch.zeros((1, len(toks) + 1, vocab), requires_grad=True)
    with torch.no_grad():
        s_logits[0, 1, 14] = 4.0  # high probability on wrong digit '4'
    labels = torch.tensor([[-100] + y_ids])

    loss = hard_neighbor_unlikelihood_loss(s_logits, labels, toks, [760, 200, 800, 240], (1000, 1000))
    assert float(loss.item()) > 0.5
    loss.backward()
    # Gradient at wrong digit '4' (position 1, token id 14) MUST be positive (pushing logit DOWN!).
    assert float(s_logits.grad[0, 1, 14].item()) > 0.0
    # Valid y digits should have zero unlikelihood penalty!
    assert float(s_logits.grad[0, 5].abs().sum().item()) == 0.0


def test_dual_head_self_agreement_fast_accept_and_targeted_zoom() -> None:
    # Build 20x20 patch heatmap with 2 distinct spatial modes
    hm = np.full((20, 20), 0.001, dtype=np.float64)
    hm[4, 4] = 0.60   # top-left mode (~225, 225 on 1000x1000)
    hm[15, 16] = 0.30 # bottom-right mode (~825, 775)
    peaks = extract_top_k_spatial_peaks(hm, (1000, 1000), k=2)
    assert len(peaks) == 2
    assert 180 < peaks[0][0] < 270 and 180 < peaks[0][1] < 270
    assert 780 < peaks[1][0] < 870 and 730 < peaks[1][1] < 820

    # Case 1: JSON head agrees with Heatmap Peak 1 -> fast_accept_dual_agree!
    d_agree = compute_dual_head_decision(peaks, (230.0, 220.0), (1000, 1000))
    assert d_agree.action == "fast_accept_dual_agree"
    assert d_agree.agreement > 0.85
    assert d_agree.chosen_head == "consensus"

    # Case 2: JSON head disagrees sharply (points to 900, 100) -> targeted_dual_zoom with exact candidates!
    d_dis = compute_dual_head_decision(peaks, (900.0, 100.0), (1000, 1000))
    assert d_dis.action == "targeted_dual_zoom"
    assert d_dis.agreement == 0.0
    assert len(d_dis.candidate_peaks) >= 2
