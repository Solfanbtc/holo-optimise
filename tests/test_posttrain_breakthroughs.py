"""Unit tests for RLOO (Look Back), Red-Dot 1-Token Verifier, and Zoom Write-Back."""

from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image

from harness.eval_fast import bucket_rows_by_size
from strategies.reddot_verifier import (
    candidates_disagree,
    cluster_candidates,
    draw_red_reticle,
    select_verified_candidate,
)
from train.evolve_merge import classify_param_block, is_qk_projection, ties_merge_deltas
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


def test_cluster_candidates_merges_close_votes_and_separates_disagreements() -> None:
    # 3 points near (500, 500) + 1 outlier at (900, 500) on 1920x1080
    cands = [(500.0, 500.0), (508.0, 504.0), (900.0, 500.0), (504.0, 502.0)]
    clusters = cluster_candidates(cands, (1920, 1080), radius_frac=0.015)
    assert len(clusters) == 2
    votes = sorted([c[1] for c in clusters], reverse=True)
    assert votes == [3, 1]


def test_bucket_rows_by_size_groups_same_resolutions_and_preserves_all_items() -> None:
    rows = [
        {"id": "a", "img_size": [1920, 1080]},
        {"id": "b", "img_size": [2560, 1600]},
        {"id": "c", "img_size": [1920, 1080]},
        {"id": "d", "img_size": [2560, 1600]},
        {"id": "e", "img_size": [1920, 1080]},
    ]
    batches = bucket_rows_by_size(rows, batch_size=2)
    # Every batch must contain only a single resolution
    for batch in batches:
        sizes = {tuple(r["img_size"]) for _, r in batch}
        assert len(sizes) == 1
    seen = sorted(idx for batch in batches for idx, _ in batch)
    assert seen == [0, 1, 2, 3, 4]


def test_anatomical_block_classification_and_ties_merge() -> None:
    import torch

    assert classify_param_block("model.visual.blocks.5.attn.qkv.weight") == "vision_vit"
    assert classify_param_block("model.visual.merger.linear_fc1.weight") == "vision_merger"
    assert classify_param_block("model.language_model.layers.3.linear_attn.in_proj_qkv.weight") == "llm_early"
    assert classify_param_block("model.language_model.layers.19.mlp.down_proj.weight") == "llm_late"
    assert classify_param_block("lm_head.weight") == "lm_head"

    # Two models agree on +2.0 at index 0, one noisy model opposes with -0.5 -> TIES elects positive and ignores -0.5!
    d1 = torch.tensor([2.0, -0.01, -3.0, 0.02])
    d2 = torch.tensor([2.0, 0.01, -3.0, -0.01])
    d3 = torch.tensor([-0.5, 0.0, 0.2, 0.0])
    merged = ties_merge_deltas([d1, d2, d3], [1.0, 1.0, 1.0], density=0.5)
    assert math.isclose(float(merged[0]), 2.0, abs_tol=1e-5)
    assert math.isclose(float(merged[2]), -3.0, abs_tol=1e-5)
    assert float(merged[1]) == 0.0


def test_reground_arbiter_weighted_clusters_and_micro_refinement() -> None:
    from strategies.reground_arbiter import (
        cluster_candidates_weighted,
        make_reground_patch,
        score_reground_candidate,
    )

    # Pass 1 (w=1.0) + Pass 2 (w=2.0) at (200, 200) -> total 3.0; Pass 3 mid+tight (2.4+2.8=5.2) at (600, 600)
    scands = [(200.0, 200.0, 0), (205.0, 202.0, 1), (600.0, 600.0, 2), (604.0, 601.0, 3)]
    wclusters = cluster_candidates_weighted(scands, (1920, 1080), radius_frac=0.015)
    assert len(wclusters) == 2
    by_w = sorted(wclusters, key=lambda c: c[1], reverse=True)
    # Deeper magnified cluster (5.2) decisively outweighs blurry P1+P2 (3.0)!
    assert math.isclose(by_w[0][1], 5.2, abs_tol=1e-6)
    assert abs(by_w[0][0][0] - 602.0) < 5.0

    im = Image.new("RGB", (1920, 1080), (15, 15, 15))
    patch, box, erx, ery = make_reground_patch(im, 600.0, 400.0, patch_size=384, upscale=1.5)
    assert patch.size == (576, 576)
    assert math.isclose(erx, 0.5, abs_tol=1e-3)

    # Dead-center re-click with high logprob beats drifted low-logprob re-click AND refines sub-pixel
    sc_good, ref_good = score_reground_candidate('{"x": 520, "y": 490}', -0.05, box, erx, ery, 2.8)
    sc_bad, ref_bad = score_reground_candidate('{"x": 120, "y": 890}', -0.90, box, erx, ery, 2.8)
    assert sc_good > sc_bad + 0.8
    # Micro-refinement shifted slightly toward +2% of patch width (~+3.8 px)
    assert 601.0 < ref_good[0] < 608.0
    # Large drift (>8% patch) does NOT move orig_x
    assert math.isclose(ref_bad[0], 600.0, abs_tol=1e-3)


def test_dataspace_mle_merge_specialist_pools(tmp_path) -> None:
    from harness import data
    from train.dataspace_mle import merge_specialist_pools

    p1 = tmp_path / "holo27b.jsonl"
    p2 = tmp_path / "venus2.jsonl"
    data.write_jsonl(p1, [
        {"id": f"a{i}", "image_path": "img.png", "instruction": "click", "deep_xy": [10, 20], "deep_norm": [50, 100]}
        for i in range(10)
    ])
    data.write_jsonl(p2, [
        {"id": f"b{i}", "image_path": "img.png", "instruction": "click", "deep_xy": [30, 40], "deep_norm": [150, 200]}
        for i in range(8)
    ])
    out = tmp_path / "merged.jsonl"
    counts = merge_specialist_pools([f"holo27b={p1}:4", f"venus2={p2}:3"], out, seed=42)
    assert counts == {"holo27b": 4, "venus2": 3}
    merged = data.load_jsonl(out)
    assert len(merged) == 7
    assert {r["specialist"] for r in merged} == {"holo27b", "venus2"}


def test_loopres_identity_init_window_and_gradients() -> None:
    import torch
    import torch.nn as nn
    from train.loopres_qwen35 import LoopedLayerCore, LoopResMixer

    torch.manual_seed(0)
    mixer = LoopResMixer(hidden_size=16, num_loops=3, window_size=1)
    p = torch.randn(2, 5, 16)
    h1 = torch.randn(2, 5, 16)
    h2 = torch.randn(2, 5, 16)
    h3 = torch.randn(2, 5, 16)

    # Exact identity at initialization (mix_gates == 0)
    out0 = mixer([p, h1], loop_idx=0)
    assert torch.allclose(out0, h1, atol=1e-6)

    # Window W=1 attends to {prelude p, latest W=1 (h2), current (h3)} -> h1 is OUTSIDE window!
    with torch.no_grad():
        mixer.mix_gates.fill_(0.5)
        mixer.loop_queries.fill_(0.3)
    out_a = mixer([p, h1, h2, h3], loop_idx=2)
    out_b = mixer([p, h1 * 99.0 + 7.0, h2, h3], loop_idx=2)
    assert torch.allclose(out_a, out_b, atol=1e-6)

    # End-to-end LoopedLayerCore gradient flow to loop_keys, loop_queries, and mix_gates
    dummy_layers = [nn.Linear(16, 16), nn.SiLU()]
    core = LoopedLayerCore(dummy_layers, hidden_size=16, num_loops=3, window_size=1)
    with torch.no_grad():
        core.mixer.mix_gates.fill_(0.2)
        core.mixer.loop_queries.fill_(0.1)
    x = torch.randn(2, 4, 16, requires_grad=True)
    y, outs = core(x)
    assert len(outs) == 3 and y.shape == x.shape
    y.pow(2).mean().backward()
    assert core.mixer.mix_gates.grad is not None and core.mixer.mix_gates.grad.abs().sum() > 0
    assert core.mixer.loop_keys.grad is not None and core.mixer.loop_keys.grad.abs().sum() > 0
    assert core.mixer.loop_queries.grad is not None and core.mixer.loop_queries.grad.abs().sum() > 0


def test_holo4_qk_restore_detection() -> None:
    assert is_qk_projection("model.language_model.layers.3.self_attn.q_proj.weight")
    assert is_qk_projection("model.language_model.layers.3.self_attn.k_proj.weight")
    assert is_qk_projection("model.language_model.layers.2.linear_attn.in_proj_qkv.weight")
    assert not is_qk_projection("model.language_model.layers.3.self_attn.v_proj.weight")
    assert not is_qk_projection("model.language_model.layers.3.mlp.gate_proj.weight")
    assert not is_qk_projection("model.visual.merger.linear_fc1.weight")
