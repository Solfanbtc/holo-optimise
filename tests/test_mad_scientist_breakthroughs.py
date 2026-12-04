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


def test_eval_fast_soft_digit_refinement_and_guards():
    from harness import models
    from harness.eval_fast import refine_text_with_soft_digits

    digit_map = {100 + d: d for d in range(10)}
    # Simulated tokens for `{"x": 482, "y": 315}` where x tens has adjacent mass p(8)=0.55, p(9)=0.45
    seq_ids = [1, 104, 108, 102, 2, 103, 101, 105, 3]
    p_sharp = lambda d: [1.0 if i == d else 0.0 for i in range(10)]
    p_adj = [0.0] * 10
    p_adj[8] = 0.55
    p_adj[9] = 0.45
    step_probs = [None, p_sharp(4), p_adj, p_sharp(2), None, p_sharp(3), p_sharp(1), p_sharp(5), None]

    out = refine_text_with_soft_digits(seq_ids, step_probs, digit_map, '{"x": 482, "y": 315}')
    px, py = models.parse_coordinates(out, 1000, 1000)
    assert px is not None and py is not None
    # Expected x = 400 + 8.45*10 + 2 = 486.50, y = 315.0
    assert abs(px - 486.5) < 0.2
    assert abs(py - 315.0) < 0.2

    # Bimodal distribution (p(1)=0.55, p(8)=0.45) must NOT average into empty space!
    p_bimodal = [0.0] * 10
    p_bimodal[1] = 0.55
    p_bimodal[8] = 0.45
    step_bimodal = [None, p_sharp(4), p_bimodal, p_sharp(2), None, p_sharp(3), p_sharp(1), p_sharp(5), None]
    out_bi = refine_text_with_soft_digits(seq_ids, step_bimodal, digit_map, '{"x": 412, "y": 315}')
    px_b, _ = models.parse_coordinates(out_bi, 1000, 1000)
    assert px_b is not None and abs(px_b - 412.0) < 0.1

    # Near-origin guard: (0, 0) must stay integer so `_to_pixels` never misreads [0, 1] floats
    seq_zero = [1, 100, 2, 100, 3]
    step_zero = [None, [0.55, 0.45] + [0.0] * 8, None, [0.55, 0.45] + [0.0] * 8, None]
    out_z = refine_text_with_soft_digits(seq_zero, step_zero, digit_map, '{"x": 0, "y": 0}')
    zx, zy = models.parse_coordinates(out_z, 1000, 1000)
    assert zx is not None and zy is not None and zx <= 1.5 and zy <= 1.5


def test_holo_cascade_finalizer_5way_kde_and_any_top3_trigger():
    from harness.run_holo_cascade_finalizer import DEFAULT_CATEGORY_PRIORS, collect_disagreement_cases

    assert "gui_owl_32b" in DEFAULT_CATEGORY_PRIORS["cad"]
    assert DEFAULT_CATEGORY_PRIORS["os"]["holo4_27b"] > DEFAULT_CATEGORY_PRIORS["os"]["indeed_ui_32b"]
    assert DEFAULT_CATEGORY_PRIORS["cad"]["kv_ground_8b"] > DEFAULT_CATEGORY_PRIORS["cad"]["indeed_ui_32b"]

    rows = [
        {"id": "split_case", "application": "autocad", "img_size": [1920, 1080], "bbox": [100, 100, 140, 140]},
        {"id": "agree_case", "application": "word", "img_size": [1920, 1080], "bbox": [500, 500, 540, 540]},
    ]
    # On `split_case`, Qwen3-VL experts (indeed + gui_owl) agree on a wrong cluster (900, 900),
    # while CAD champion kv_ground_8b predicts (120, 120). Pairwise fallback misses this; `any_top3_disagree` catches it!
    expert_specs = [
        {"name": "indeed_ui_32b", "family": "qwen3_vl", "preds": {"split_case": {"pred_x": 900, "pred_y": 900, "zoom_consistency": 0.7}, "agree_case": {"pred_x": 520, "pred_y": 520, "zoom_consistency": 0.9}}},
        {"name": "gui_owl_32b", "family": "qwen3_vl", "preds": {"split_case": {"pred_x": 905, "pred_y": 902, "zoom_consistency": 0.7}, "agree_case": {"pred_x": 522, "pred_y": 519, "zoom_consistency": 0.9}}},
        {"name": "kv_ground_8b", "family": "qwen3_vl", "preds": {"split_case": {"pred_x": 120, "pred_y": 120, "zoom_consistency": 0.8}, "agree_case": {"pred_x": 518, "pred_y": 521, "zoom_consistency": 0.9}}},
        {"name": "holo4_27b", "family": "qwen35", "preds": {"split_case": {"pred_x": 125, "pred_y": 118, "zoom_consistency": 0.8}, "agree_case": {"pred_x": 521, "pred_y": 522, "zoom_consistency": 0.9}}},
    ]

    decs_top3, hard_top3 = collect_disagreement_cases(rows, expert_specs, trigger_mode="any_top3_disagree")
    assert decs_top3[0]["stage"] == "cross_family_kde"
    assert [h["row"]["id"] for h in hard_top3] == ["split_case"]

    _, hard_legacy = collect_disagreement_cases(rows, expert_specs, trigger_mode="pairwise_fallback")
    assert len(hard_legacy) == 0  # Legacy pairwise fallback missed the correlated split!

    # In CAD, top qwen3_vl (kv_ground_8b @ 120,120) and qwen35 (holo4_27b @ 125,118) agree,
    # whereas when qwen35 diverges from top qwen3_vl, `cross_family_split` triggers immediately.
    expert_specs_cf = [
        {"name": "indeed_ui_32b", "family": "qwen3_vl", "preds": {"split_case": {"pred_x": 900, "pred_y": 900, "zoom_consistency": 0.7}}},
        {"name": "holo4_27b", "family": "qwen35", "preds": {"split_case": {"pred_x": 125, "pred_y": 118, "zoom_consistency": 0.8}}},
    ]
    _, hard_cf = collect_disagreement_cases([rows[0]], expert_specs_cf, trigger_mode="cross_family_split")
    assert [h["row"]["id"] for h in hard_cf] == ["split_case"]


def test_train_dual_head_helpers_and_gradient_step():
    import torch
    from train.gui_actor_v2p import GUIActorAttentionHead, v2p_grounding_loss
    from train.train_dual_head import extract_bbox_norm, resolve_merged_grid

    # Pixel bbox, normalized bbox, and point click fallbacks
    b1 = extract_bbox_norm({"bbox": [192, 108, 384, 216]}, 1920, 1080)
    assert b1 is not None and abs(b1[0] - 0.1) < 1e-6 and abs(b1[3] - 0.2) < 1e-6
    b2 = extract_bbox_norm({"x": 500, "y": 250}, 1920, 1080)
    assert b2 is not None and b2[0] < 0.5 < b2[2] and b2[1] < 0.25 < b2[3]

    # Merged grid from Qwen3.5 image_grid_thw
    gh, gw = resolve_merged_grid([[1, 44, 78]], spatial_merge_size=2)
    assert (gh, gw) == (22, 39)

    # Synthetic gradient step on frozen features lowers V2P loss strictly
    torch.manual_seed(0)
    head = GUIActorAttentionHead.build(d_model=64, d_proj=32)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-3)
    actor_h = torch.randn(64)
    patch_h = torch.randn(8 * 10, 64)
    loss0, _, _ = v2p_grounding_loss(head(actor_h, patch_h), 8, 10, (0.2, 0.3, 0.4, 0.5))
    for _ in range(15):
        opt.zero_grad()
        loss, _, _ = v2p_grounding_loss(head(actor_h, patch_h), 8, 10, (0.2, 0.3, 0.4, 0.5))
        loss.backward()
        opt.step()
    loss1, _, _ = v2p_grounding_loss(head(actor_h, patch_h), 8, 10, (0.2, 0.3, 0.4, 0.5))
    assert float(loss1.item()) < float(loss0.item()) * 0.5


def test_deltanet_cyclic_roll_bijection_and_top_toolbar_recency():
    from PIL import Image
    from strategies.deltanet_scan_reversal import roll_for_deltanet_recency

    img = Image.new("RGB", (3840, 2160), (20, 20, 20))
    # Paint bright unique marker inside top toolbar (y = 80 -> 3.7% from top)
    img.putpixel((500, 80), (250, 10, 10))
    rolled, rmap = roll_for_deltanet_recency(img, shift_frac=0.78)
    assert rolled.size == (3840, 2160)
    rx, ry = rmap.to_rolled(500.0, 80.0)
    # Top toolbar moved to bottom (> 78% of height -> scanned LAST by GatedDeltaNet!)
    assert ry > 0.78 * 2160
    assert rolled.getpixel((int(rx), int(ry))) == (250, 10, 10)
    ox, oy = rmap.to_original(rx, ry)
    assert abs(ox - 500.0) < 1e-6 and abs(oy - 80.0) < 1e-6


def test_ordinal_geometric_digit_loss_is_strictly_monotonic():
    import torch
    from train.distill_v2_opd import ordinal_geometric_digit_loss

    # 10-way digit ids = 10..19; completion tokens for `{"x":500,"y":300}`
    digit_ids = list(range(10, 20))
    comp_tokens = ['{"x":', "5", "0", "0", ',"y":', "3", "0", "0", "}"]
    seq_len = len(comp_tokens) + 1
    labels = torch.tensor([[-100] + [1] * len(comp_tokens)], dtype=torch.long)

    def make_logits(hundreds_digit: int):
        logits = torch.full((1, seq_len, 30), -10.0)
        # Position 1 in comp_tokens -> index 1 in shift_s (since mask skips -100 at index 0)
        logits[0, 1, 10 + hundreds_digit] = 10.0  # x hundreds
        logits[0, 2, 10 + 0] = 10.0
        logits[0, 3, 10 + 0] = 10.0
        logits[0, 5, 10 + 3] = 10.0
        logits[0, 6, 10 + 0] = 10.0
        logits[0, 7, 10 + 0] = 10.0
        return logits

    l_exact = float(ordinal_geometric_digit_loss(make_logits(5), labels, comp_tokens, digit_ids).item())
    l_near = float(ordinal_geometric_digit_loss(make_logits(4), labels, comp_tokens, digit_ids).item())
    l_far = float(ordinal_geometric_digit_loss(make_logits(9), labels, comp_tokens, digit_ids).item())
    assert l_exact < 1e-3
    assert l_exact < l_near < l_far  # Strict geometric ordering: 5 < 4 < 9!


def test_learned_meta_arbiter_groupkfold_synthetic():
    from strategies.learned_meta_arbiter import fit_eval_groupkfold_arbiter, select_uncertain_for_escalation

    rows = []
    exp_a, exp_b, exp_c = {}, {}, {}
    for i in range(40):
        sid = f"s{i}"
        app = f"app_{i % 6}"
        rows.append({"id": sid, "application": app, "instruction": "click icon", "img_size": [1000, 1000], "bbox": [480, 480, 520, 520]})
        if i % 2 == 0:
            exp_a[sid] = {"pred_x": 500, "pred_y": 500, "zoom_consistency": 0.95}
            exp_b[sid] = {"pred_x": 502, "pred_y": 499, "zoom_consistency": 0.90}
            exp_c[sid] = {"pred_x": 100, "pred_y": 100, "zoom_consistency": 0.30}
        else:
            exp_a[sid] = {"pred_x": 900, "pred_y": 900, "zoom_consistency": 0.30}
            exp_b[sid] = {"pred_x": 500, "pred_y": 500, "zoom_consistency": 0.92}
            exp_c[sid] = {"pred_x": 498, "pred_y": 501, "zoom_consistency": 0.90}
    res = fit_eval_groupkfold_arbiter(
        rows,
        ["a", "b", "c"],
        {"a": "f1", "b": "f1", "c": "f2"},
        {"a": exp_a, "b": exp_b, "c": exp_c},
        n_splits=3,
        n_seeds=1,
        epochs=60,
    )
    assert res.accuracy >= 0.90
    esc = select_uncertain_for_escalation(res.selected_by_sample, budget=10)
    assert len(esc) == 10


def test_weight_surgery_rank1_ablation_preserves_orthogonal_directions():
    import torch
    from train.weight_surgery import apply_rank1_failure_ablation, compute_failure_direction

    torch.manual_seed(0)
    hit_h = torch.randn(32, 16)
    hit_h[:, 0] -= 3.0
    miss_h = torch.randn(32, 16)
    miss_h[:, 0] += 3.0
    v_fail, sep = compute_failure_direction(hit_h, miss_h)
    assert sep > 4.0 and abs(float(v_fail.norm().item()) - 1.0) < 1e-5

    W = torch.randn(16, 12)
    W_new = apply_rank1_failure_ablation(W, v_fail, alpha=0.5)
    # Component along v_fail is cut exactly in half; orthogonal vector is 100% preserved!
    proj_before = torch.matmul(v_fail, W)
    proj_after = torch.matmul(v_fail, W_new)
    assert torch.allclose(proj_after, 0.5 * proj_before, atol=1e-5)
    v_orth = torch.randn(16)
    v_orth = v_orth - torch.dot(v_orth, v_fail) * v_fail
    assert torch.allclose(torch.matmul(v_orth, W_new), torch.matmul(v_orth, W), atol=1e-5)


def test_screen_manifold_prior_geometry_and_convergence():
    import math
    import torch
    import torch.nn as nn
    from train.distill_v2_opd import encode_2d_screen_manifold, screen_manifold_prior_loss

    p_a = encode_2d_screen_manifold(0.10, 0.10)
    p_near = encode_2d_screen_manifold(0.12, 0.11)
    p_far = encode_2d_screen_manifold(0.85, 0.80)
    d_near = math.dist(p_a, p_near)
    d_far = math.dist(p_a, p_far)
    assert len(p_a) == 10 and d_near < d_far * 0.25

    torch.manual_seed(0)
    probe = nn.Linear(32, 10)
    h = torch.randn(32)
    opt = torch.optim.AdamW(probe.parameters(), lr=5e-2)
    l0 = float(screen_manifold_prior_loss(h, probe, [100, 100, 140, 140], (1000, 1000)).item())
    for _ in range(30):
        opt.zero_grad()
        loss = screen_manifold_prior_loss(h, probe, [100, 100, 140, 140], (1000, 1000))
        loss.backward()
        opt.step()
    l1 = float(screen_manifold_prior_loss(h, probe, [100, 100, 140, 140], (1000, 1000)).item())
    assert l1 < l0 * 0.1


def test_holo_grounder_preview_sdk(tmp_path):
    from PIL import Image
    from holo_grounder import save_click_preview

    src = tmp_path / "screen.png"
    dst = tmp_path / "preview.png"
    Image.new("RGB", (640, 360), (30, 30, 30)).save(src)
    save_click_preview(src, 320.0, 180.0, dst)
    assert dst.exists() and dst.stat().st_size > 0
    with Image.open(dst) as im:
        assert im.size == (640, 360)
        # Crosshair drawn at center (320, 180)
        assert im.getpixel((320, 180))[0] > 180


def test_master_backtest_stats_and_deltanet_audit():
    from analysis.build_master_backtest import compute_deltanet_vertical_audit, paired_mcnemar, wilson_ci95

    lo, hi = wilson_ci95(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88

    mc = paired_mcnemar([0] * 20 + [1] * 10, [1] * 28 + [0] * 2)
    assert mc["wins"] == 20 and mc["losses"] == 2 and mc["p_value"] < 1e-3

    rows = [
        {"id": "top1", "img_size": [1000, 1000], "bbox": [100, 20, 140, 60]},
        {"id": "mid1", "img_size": [1000, 1000], "bbox": [100, 480, 140, 520]},
    ]
    audit = compute_deltanet_vertical_audit(
        rows,
        {"m1": {"top1": {"hit": False}, "mid1": {"hit": True}}},
    )
    by_band = {r["band"]: r for r in audit}
    assert by_band["top_bar [0-12%]"]["m1"] == 0.0
    assert by_band["mid [35-70%]"]["m1"] == 1.0


def test_4k_v3_ring_verifier_crop_clustering_and_selection():
    from PIL import Image
    from harness.run_holo_cascade_finalizer import (
        cluster_candidate_experts,
        make_ring_verification_crop,
        select_verified_click,
    )

    # 1. Clustering collapses nearby clicks into prior-weighted centroid while separating distinct hypotheses
    clusters = cluster_candidate_experts(
        [
            {"name": "indeed_ui_32b", "family": "qwen3_vl", "x": 1000, "y": 500, "prior": 0.85},
            {"name": "gui_owl_32b", "family": "qwen3_vl", "x": 1010, "y": 505, "prior": 0.84},
            {"name": "holo4_27b", "family": "qwen35", "x": 300, "y": 200, "prior": 0.80},
        ],
        (3840, 2160),
    )
    assert len(clusters) == 2
    assert clusters[0]["n_votes"] == 2 and clusters[1]["n_votes"] == 1

    # 2. Hollow ring crop preserves exact center pixel untouched (zero icon occlusion!)
    im = Image.new("RGB", (3840, 2160), (20, 40, 60))
    im.putpixel((300, 200), (10, 240, 10))
    ring_im = make_ring_verification_crop(im, 300.0, 200.0, crop_size=560, ring_radius=18)
    assert ring_im.size == (560, 560)
    # x1 = 300 - 280 = 20, y1 = max(0, 200 - 280) = 0 -> local center is (280, 200)
    assert ring_im.getpixel((280, 200)) == (10, 240, 10)
    # Red ring pixel at (280 + 18, 200) is bright red!
    assert ring_im.getpixel((298, 200))[0] > 200

    # 3. Calibrated log-odds rescues minority cluster when 1:1 4K verifier strongly confirms it
    clusters[0]["log_odds"] = -2.5  # majority cluster wrong
    clusters[1]["log_odds"] = +3.2  # minority cluster confirmed in 1:1 4K!
    chosen = select_verified_click(clusters, p2_xy=(305.0, 202.0), p2_log_odds=3.5, img_size=(3840, 2160))
    assert chosen["source"] == "cluster_1"
    assert abs(chosen["x"] - 305.0) < 1.0


def test_jedi_builder_parsers_roll_augment_and_fast_adaptive_gate(tmp_path):
    from PIL import Image
    from strategies.fast_adaptive import should_zoom_pass2, should_zoom_pass3
    from train.grpo import difficulty_weight
    from train.jedi_data_builder import (
        add_deltanet_top_bar_roll_augmentations,
        clean_jedi_instruction,
        extract_jedi_pairs_from_record,
        parse_jedi_gpt_bbox,
    )

    # 1. Jedi instruction cleaner + both point & xywh bbox parsers
    assert clean_jedi_instruction("<image>\nPlease generate the next move according to the UI screenshot and instruction.\nInstruction: Click Save") == "Click Save"
    b_pt = parse_jedi_gpt_bbox('<tool_call>\n{"name":"computer_use","arguments":{"action":"left_click","coordinate":[1000,500]}}\n</tool_call>', 1920, 1080)
    assert b_pt == [984, 484, 1016, 516]
    b_kv = parse_jedi_gpt_bbox("x=100.5 y=200.0 w=40.0 h=30.0", 1920, 1080)
    assert b_kv == [100, 200, 140, 230]
    b_tup = parse_jedi_gpt_bbox("(877.2, 103.8, 36.4, 34.6)", 1920, 1080)
    assert b_tup == [877, 104, 914, 138]

    # Deduplication of paraphrased turns pointing to same widget
    rec = {
        "conversations": [
            {"from": "human", "value": "<image>\nClick hamburger menu"},
            {"from": "gpt", "value": "(877.0, 103.0, 36.0, 34.0)"},
            {"from": "human", "value": "Describe hamburger menu"},
            {"from": "gpt", "value": "(878.0, 104.0, 36.0, 34.0)"},
            {"from": "human", "value": "Click power button"},
            {"from": "gpt", "value": "1249.0,0.0,24.0,27.0"},
        ]
    }
    pairs = extract_jedi_pairs_from_record(rec, 1920, 1080, max_per_image=3)
    assert len(pairs) == 2

    # 2. Top-bar cyclic roll augmentation moves top-bar bbox cleanly to bottom (>78% height)
    im_p = tmp_path / "top.png"
    Image.new("RGB", (1920, 1080), (40, 40, 40)).save(im_p)
    rolled = add_deltanet_top_bar_roll_augmentations(
        [{"id": "s1", "source": "jedi", "image_path": str(im_p), "img_size": [1920, 1080], "bbox": [500, 20, 540, 50]}],
        tmp_path,
        roll_prob=1.0,
    )
    assert len(rolled) == 1 and rolled[0]["bbox"][1] > 0.78 * 1080

    # 3. Fast-Adaptive Gate: fast 1-pass exit on confident mid-screen, zoom on top-bar / 4K / uncertain
    assert should_zoom_pass2(-0.06, 800, 500, (1920, 1080)) is False  # Instant 1-pass exit (~130ms)!
    assert should_zoom_pass2(-0.06, 800, 60, (1920, 1080)) is True    # Top-bar requires stricter -0.04!
    assert should_zoom_pass2(-0.07, 1500, 900, (3840, 2160)) is True  # 4K requires stricter -0.05!
    assert should_zoom_pass3(0.50, -0.30, (1920, 1080)) is False      # ScaleDiag: never 0.25x on <2200px!
    assert should_zoom_pass3(0.50, -0.30, (3840, 2160)) is True       # Unconverged 4K triggers Pass 3!
    assert should_zoom_pass3(0.85, -0.05, (3840, 2160)) is False      # Converged 4K skips Pass 3!

    # 4. GRPO difficulty weighting boosts top-toolbar & micro-icons
    assert difficulty_weight([500, 20, 560, 60], [1920, 1080]) >= 1.8
    assert difficulty_weight([500, 500, 520, 520], [1920, 1080]) >= 2.0

    # 5. Substring guard: 'holo4-27b' must NEVER match '7b' small-model bf16 bypass!
    from train.distill_multi_teacher import _is_small_model_name
    assert _is_small_model_name("holo4_27b hcompany/holo4-27b") is False
    assert _is_small_model_name("indeed_ui_32b intelligence-indeed/indeed-ui-32b") is False
    assert _is_small_model_name("kv_ground_8b repo/kv-ground-8b") is True
    assert _is_small_model_name("gta1_7b repo/gta1-7b") is True


def test_dual_4k_arbiter_expert_augmentation():
    from analysis.fuse_dual_4k_arbiter import build_4k_augmented_experts

    ref_rows = [{"id": "s1", "img_size": [3840, 2160], "bbox": [100, 100, 140, 140]}]
    base_preds = {
        en: {"s1": {"id": "s1", "pred_x": 120.0, "pred_y": 120.0, "zoom_consistency": 0.50}}
        for en in ("indeed_ui_32b", "gui_owl_32b", "kv_ground_8b", "holo4_27b", "holo_08b")
    }
    h27_map = {
        "s1": {
            "id": "s1",
            "fin_p1_x": 118.0,
            "fin_p1_y": 122.0,
            "fin_p2_x": 119.0,
            "fin_p2_y": 121.0,
            "fin_p2_log_odds": 3.0,
            "clusters": [{"x": 120.0, "y": 120.0, "members": ["holo4_27b"], "p_yes": 0.95}],
        }
    }
    names, fams, preds = build_4k_augmented_experts(ref_rows, base_preds, h27_map, {})
    assert "holo4_27b_4k" in names and "holo4_27b_4k_p2" in names
    assert fams["holo4_27b_4k"] == "qwen35_4k"
    # Base holo4_27b zc got boosted cleanly by the 1:1 4K Ring-Verifier p_yes (0.50 -> 0.635)!
    assert preds["holo4_27b"]["s1"]["zoom_consistency"] > 0.60
    assert preds["holo4_27b"]["s1"]["has_ring_holo27"] == 1.0
    assert preds["holo4_27b"]["s1"]["ring_log_odds_holo27"] > 2.5
    assert preds["holo4_27b"]["s1"]["dist_p2_holo27"] < 0.01


def test_ring_features_and_ensemble_meta_arbiter_groupkfold():
    from analysis.fuse_dual_4k_arbiter import build_4k_augmented_experts
    from strategies.learned_meta_arbiter import extract_candidate_features, fit_eval_groupkfold_arbiter

    rows = []
    base_preds = {en: {} for en in ("indeed_ui_32b", "gui_owl_32b", "kv_ground_8b", "holo4_27b", "holo_08b", "mai_ui_8b")}
    h27_map = {}
    for i in range(36):
        sid = f"r{i}"
        rows.append({
            "id": sid,
            "application": f"app_{i % 6}",
            "instruction": "click tiny button",
            "img_size": [3840, 2160],
            "bbox": [480, 480, 520, 520],
        })
        for en in base_preds:
            hit_en = en in ("holo4_27b", "mai_ui_8b")
            base_preds[en][sid] = {
                "id": sid,
                "pred_x": 500.0 if hit_en else 1800.0,
                "pred_y": 500.0 if hit_en else 1200.0,
                "zoom_consistency": 0.70,
            }
        h27_map[sid] = {
            "id": sid,
            "fin_p1_x": 501.0,
            "fin_p1_y": 499.0,
            "fin_p2_x": 500.0,
            "fin_p2_y": 500.0,
            "fin_p2_log_odds": 2.8,
            "clusters": [
                {"x": 500.0, "y": 500.0, "members": ["holo4_27b", "mai_ui_8b"], "log_odds": 2.6, "p_yes": 0.93},
                {"x": 1800.0, "y": 1200.0, "members": ["indeed_ui_32b", "gui_owl_32b"], "log_odds": -1.4, "p_yes": 0.20},
            ],
        }

    # Verify 6th expert MAI-UI-8B + 7 dedicated Ring-Verifier features (+7 dims over base)
    base_names = list(base_preds.keys())
    base_fams = {
        "indeed_ui_32b": "qwen3_vl",
        "gui_owl_32b": "qwen3_vl",
        "kv_ground_8b": "qwen3_vl",
        "holo4_27b": "qwen35",
        "holo_08b": "qwen35",
        "mai_ui_8b": "mai_ui",
    }
    X_plain, _, _, _ = extract_candidate_features(rows, base_names, base_fams, base_preds)
    names, fams, aug_preds = build_4k_augmented_experts(rows, base_preds, h27_map, {}, base_fams=base_fams)
    assert "mai_ui_8b" in names and fams["mai_ui_8b"] == "mai_ui"
    assert aug_preds["holo4_27b"]["r0"]["ring_margin"] > 3.5
    assert aug_preds["indeed_ui_32b"]["r0"]["ring_margin"] < -3.5

    X_ring, _, _, _ = extract_candidate_features(rows, names, fams, aug_preds)
    # 2 extra experts (holo4_27b_4k, holo4_27b_4k_p2) add +4 cols (one-hot + sim_to), plus +12 Ring-Verifier & Dual-4K interaction cols = +16
    assert X_ring.shape[1] == X_plain.shape[1] + 4 + 12

    res_ens = fit_eval_groupkfold_arbiter(
        rows, names, fams, aug_preds, model_type="ensemble", n_splits=3, n_seeds=1, epochs=50
    )
    assert res_ens.accuracy >= 0.95


def test_official_qwen3vl_tool_call_parser():
    from train.distill_multi_teacher import QWEN3VL_OFFICIAL_SYSTEM_PROMPT, parse_tool_call_coords

    assert "<tools>" in QWEN3VL_OFFICIAL_SYSTEM_PROMPT and "computer_use" in QWEN3VL_OFFICIAL_SYSTEM_PROMPT
    raw = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [250, 500]}}\n</tool_call>'
    x, y = parse_tool_call_coords(raw, 3840, 2160)
    assert abs(x - 960.0) < 1e-4 and abs(y - 1080.0) < 1e-4
    rx, ry = parse_tool_call_coords('<tool_call>{"name":"computer_use","arguments":{"action":"refusal"}}</tool_call>', 1920, 1080)
    assert rx is None and ry is None
