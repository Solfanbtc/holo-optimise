"""Unit tests for Multi-Teacher Per-Category Zoom Distillation, HoloCascade Top-3, 6-Benchmark H Company Suite, and Computer-Use Agent."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from agent.computer_use_agent import (
    GroundingObservation,
    HoloComputerUseAgent,
    SemanticAction,
)
from harness import data, metrics
from strategies.holo_cascade import (
    ExpertPrediction,
    evaluate_offline_cascade,
    make_unmarked_joint_crop,
    select_cascade_click,
)
from train.distill_multi_teacher import (
    CATEGORIES,
    build_category_champion_matrix,
    fuse_multi_teacher_dataset,
    infer_domain_category,
)


def test_infer_domain_category_all_six() -> None:
    assert infer_domain_category({"application": "AutoCAD", "instruction": "extrude"}) == "cad"
    assert infer_domain_category({"application": "VSCode", "instruction": "open git panel"}) == "dev"
    assert infer_domain_category({"application": "Photoshop", "instruction": "brush tool"}) == "creative"
    assert infer_domain_category({"application": "Origin", "instruction": "plot line"}) == "scientific"
    assert infer_domain_category({"application": "Excel", "instruction": "insert pivot"}) == "office"
    assert infer_domain_category({"application": "Ubuntu", "instruction": "settings"}) == "os"
    assert infer_domain_category({"group": "Development", "application": "unknown"}) == "dev"


def test_per_category_champion_and_multi_scale_zoom_fusion(tmp_path: Path) -> None:
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (1000, 800), (40, 45, 55)).save(img_path)

    rows = [
        {"id": "r_cad", "application": "AutoCAD", "instruction": "line", "image_path": str(img_path), "img_size": [1000, 800], "bbox": [100, 100, 140, 140]},
        {"id": "r_dev", "application": "VSCode", "instruction": "run", "image_path": str(img_path), "img_size": [1000, 800], "bbox": [500, 300, 540, 340]},
        {"id": "r_noisy", "application": "Blender", "instruction": "bad label", "image_path": str(img_path), "img_size": [1000, 800], "bbox": [800, 700, 820, 720]},
    ]
    # Teacher A dominates CAD; Teacher B dominates Dev; neither hits the noisy label!
    teacher_preds = {
        "indeed_ui_32b": {"r_cad": (120.0, 120.0), "r_dev": (10.0, 10.0), "r_noisy": (5.0, 5.0)},
        "holo4_27b": {"r_cad": (10.0, 10.0), "r_dev": (520.0, 320.0), "r_noisy": (15.0, 15.0)},
    }

    matrix = build_category_champion_matrix(rows, teacher_preds)
    assert matrix["cad"]["champion"] == "indeed_ui_32b"
    assert matrix["dev"]["champion"] == "holo4_27b"

    out_dir = tmp_path / "fused"
    summary = fuse_multi_teacher_dataset(
        rows,
        teacher_preds,
        out_dir,
        min_agreeing_teachers=1,
        synthesize_zoom=True,
        zoom_scales=(0.50, 0.25),
        seed=7,
    )
    assert summary["verified_base_rows"] == 2
    assert summary["dropped_noisy_rows"] == 1
    assert summary["zoom_trajectory_rows"] == 4  # 2 base * 2 scales
    assert (out_dir / "super_distill.jsonl").exists()
    assert (out_dir / "by_category" / "cad.jsonl").exists()
    assert (out_dir / "by_category" / "dev.jsonl").exists()

    fused_rows = data.load_jsonl(out_dir / "super_distill.jsonl")
    assert len(fused_rows) == 6
    for fr in fused_rows:
        tx, ty = fr["teacher_click_xy"]
        assert metrics.point_in_bbox(tx, ty, fr["bbox"])
        assert Path(fr["image_path"]).exists()


def test_holo_cascade_three_stages_and_joint_crop() -> None:
    im = Image.new("RGB", (1000, 800), (20, 20, 20))
    crop, box = make_unmarked_joint_crop(im, [(200.0, 200.0), (400.0, 300.0)])
    assert box[0] <= 200 <= box[2] and box[0] <= 400 <= box[2]
    assert box[1] <= 200 <= box[3] and box[1] <= 300 <= box[3]
    assert crop.size == (box[2] - box[0], box[3] - box[1])

    # Stage 1: fast-accept skips heavy calls.
    e_fast = [
        ExpertPrediction("kv_ground_8b", "qwen3_vl", 0.80, 100.0, 100.0, zc=0.93),
        ExpertPrediction("indeed_ui_32b", "qwen3_vl", 0.83, 500.0, 500.0, zc=0.90),
    ]
    d1 = select_cascade_click(e_fast, (1000, 800), tau_fast=0.88)
    assert d1["stage"] == "fast_accept"
    assert d1["calls_used"] == 1

    # Stage 2: Cross-family consensus (`qwen3_vl` + `qwen35`) overrides low-zc primary.
    e_cross = [
        ExpertPrediction("kv_ground_8b", "qwen3_vl", 0.80, 50.0, 50.0, zc=0.40),
        ExpertPrediction("indeed_ui_32b", "qwen3_vl", 0.83, 600.0, 400.0, zc=0.85),
        ExpertPrediction("holo4_27b", "qwen35", 0.82, 608.0, 405.0, zc=0.86),
    ]
    d2 = select_cascade_click(e_cross, (1000, 800), tau_fast=0.88)
    assert d2["stage"] == "cross_family_consensus"
    assert d2["chosen"] in {"indeed_ui_32b", "holo4_27b"}

    # Stage 3: Joint-crop finalizer resolves total disagreement.
    e_disagree = [
        ExpertPrediction("kv_ground_8b", "qwen3_vl", 0.80, 50.0, 50.0, zc=0.35),
        ExpertPrediction("indeed_ui_32b", "qwen3_vl", 0.83, 600.0, 400.0, zc=0.45),
        ExpertPrediction("holo4_27b", "qwen35", 0.82, 900.0, 700.0, zc=0.45),
    ]
    d3 = select_cascade_click(e_disagree, (1000, 800), tau_fast=0.88, finalizer_xy=(605.0, 402.0))
    assert d3["stage"] == "joint_crop_finalizer"
    assert d3["x"] == 605.0

    # Offline evaluation summary check
    rows = [
        {"id": "s1", "application": "VSCode", "img_size": [1000, 800], "bbox": [90, 90, 110, 110]},
        {"id": "s2", "application": "AutoCAD", "img_size": [1000, 800], "bbox": [590, 390, 620, 420]},
    ]
    specs = [
        {"name": "kv_ground_8b", "family": "qwen3_vl", "prior_weight": 0.80, "preds": {
            "s1": {"pred_x": 100, "pred_y": 100, "zoom_consistency": 0.94},
            "s2": {"pred_x": 50, "pred_y": 50, "zoom_consistency": 0.35},
        }},
        {"name": "indeed_ui_32b", "family": "qwen3_vl", "prior_weight": 0.83, "preds": {
            "s1": {"pred_x": 100, "pred_y": 100, "zoom_consistency": 0.90},
            "s2": {"pred_x": 602, "pred_y": 402, "zoom_consistency": 0.85},
        }},
        {"name": "holo4_27b", "family": "qwen35", "prior_weight": 0.82, "preds": {
            "s1": {"pred_x": 100, "pred_y": 100, "zoom_consistency": 0.90},
            "s2": {"pred_x": 608, "pred_y": 406, "zoom_consistency": 0.86},
        }},
    ]
    res = evaluate_offline_cascade(rows, specs, tau_fast=0.88)
    assert res["accuracy"] == 1.0
    assert res["compute_savings_vs_full_ensemble"] > 0.3


def test_hcompany_six_benchmark_splits_and_manifest_guard() -> None:
    for sp in ("screenspot_pro", "osworld_g", "screenspot_v2_full", "webclick", "showdown", "groundui_1k"):
        with pytest.raises(PermissionError):
            data.resolve_split_path(sp, allow_test=False)
        p = data.resolve_split_path(sp, allow_test=True)
        assert p.name.endswith(".jsonl")
    assert data._is_expected_superset_pair("dev_confirm.jsonl", "test/screenspot_v2_full.jsonl")
    assert not data._is_expected_superset_pair("dev_confirm.jsonl", "test/webclick.jsonl")


def test_computer_use_agent_fast_abstention_and_escalation() -> None:
    im = Image.new("RGB", (1280, 720), (30, 30, 30))

    # 1. Fast confident 0.8B click (no escalation)
    agent = HoloComputerUseAgent(
        planner=lambda img, goal, hist, fb: SemanticAction("click", target_desc="Save button"),
        fast_grounder=lambda img, desc: GroundingObservation(x=120.4, y=80.6, zc=0.92, present=True),
        heavy_grounder=lambda img, desc: GroundingObservation(x=999.0, y=999.0, zc=0.99, present=True, source_model="indeed-32b"),
        tau_escalate=0.85,
    )
    a1 = agent.act(im, "Save file")
    assert a1.to_pyautogui_code() == "pyautogui.click(120, 81)"
    assert not a1.escalated
    assert agent.stats["fast_clicks"] == 1

    # 2. Abstention LoRA triggers Planner replan (scroll instead of blind click!)
    def replan_planner(img, goal, hist, fb):
        if fb and "abstention" in fb:
            return SemanticAction("scroll", scroll_dy=-300, reasoning="scroll to reveal export button")
        return SemanticAction("click", target_desc="Export PDF")

    agent_abs = HoloComputerUseAgent(
        planner=replan_planner,
        fast_grounder=lambda img, desc: GroundingObservation(x=None, y=None, zc=0.1, present=False),
    )
    a2 = agent_abs.act(im, "Export as PDF")
    assert a2.kind == "scroll"
    assert a2.to_pyautogui_code() == "pyautogui.scroll(-300)"
    assert agent_abs.stats["abstention_replans"] == 1

    # 3. Low-zc click escalates selectively to heavy grounder
    agent_esc = HoloComputerUseAgent(
        planner=lambda img, goal, hist, fb: SemanticAction("double_click", target_desc="CAD fillet icon"),
        fast_grounder=lambda img, desc: GroundingObservation(x=10.0, y=10.0, zc=0.42, present=True),
        heavy_grounder=lambda img, desc: GroundingObservation(x=412.0, y=220.0, zc=0.91, present=True, source_model="indeed-32b"),
        tau_escalate=0.85,
    )
    a3 = agent_esc.act(im, "Select fillet tool")
    assert a3.escalated
    assert a3.to_pyautogui_code() == "pyautogui.doubleClick(412, 220)"
    assert agent_esc.stats["escalated_clicks"] == 1


def test_quality_aware_prefix_gate_and_cross_tokenizer_soft_digit_kl() -> None:
    import torch
    from train.distill_v2_opd import cross_tokenizer_digit_soft_kl, quality_aware_prefix_gate
    from train.distill_multi_teacher import fuse_digit_probs

    # Target x in [760, 800], y in [200, 240] on 1000x1000 screen.
    # Student generated wrong x='482' (doomed after '4'!) and right y='215'.
    toks = ['{"x":', "4", "8", "2", ',"y":', "2", "1", "5", "}"]
    gate = quality_aware_prefix_gate(toks, [760, 200, 800, 240], (1000, 1000))
    # First diverging digit '4' MUST stay 1.0; doomed '8' and '2' MUST be gated to 0.0!
    assert gate[1] == 1.0
    assert gate[2] == 0.0
    assert gate[3] == 0.0
    # Valid y='215' stays 1.0 throughout!
    assert gate[5] == 1.0 and gate[6] == 1.0 and gate[7] == 1.0

    # Cross-tokenizer 10-way Soft-Digit KL produces valid gradients.
    vocab = 32
    digit_ids = list(range(10, 20))
    s_logits = torch.zeros((1, len(toks) + 1, vocab), requires_grad=True)
    labels = torch.tensor([[-100] + [1] * len(toks)])
    t_probs = [[0.05] * 10 for _ in range(6)]
    t_probs[0][7] = 0.55  # sharp peak on digit 7
    loss = cross_tokenizer_digit_soft_kl(s_logits, labels, toks, digit_ids, t_probs, temperature=1.5)
    assert float(loss.item()) > 0.0
    loss.backward()
    assert s_logits.grad is not None and float(s_logits.grad.abs().sum().item()) > 0.0

    # Multi-teacher soft digit fusion normalizes cleanly.
    fused = fuse_digit_probs(
        ["indeed_ui_32b", "kv_ground_8b"],
        {
            "indeed_ui_32b": {"s1": [[0.8] + [0.02] * 9]},
            "kv_ground_8b": {"s1": [[0.6] + [0.04] * 9]},
        },
        "s1",
        {"indeed_ui_32b": 0.85, "kv_ground_8b": 0.80},
    )
    assert fused is not None and len(fused) == 1
    assert abs(sum(fused[0]) - 1.0) < 1e-4
    assert fused[0][0] > 0.65


def test_icon_focal_weight_and_4k_finalizer_disagreement_collector() -> None:
    from harness.run_holo_cascade_finalizer import (
        collect_disagreement_cases,
        compute_category_aware_prior,
    )
    from train.distill_v2_opd import icon_focal_sample_weight

    # Tiny icon (< 0.15% screen) gets 2.5x focal boost vs large panel (1.0x).
    assert icon_focal_sample_weight([100, 100, 120, 120], (1920, 1080), "icon") == 2.5
    assert icon_focal_sample_weight([100, 100, 500, 300], (1920, 1080), "text") == 1.0

    # Category-aware prior matches empirically proven CAD vs Scientific champions.
    assert compute_category_aware_prior("kv_ground_8b", "cad") > compute_category_aware_prior("indeed_ui_32b", "cad")
    assert compute_category_aware_prior("indeed_ui_32b", "scientific") > compute_category_aware_prior("kv_ground_8b", "scientific")

    rows = [
        {"id": "easy", "application": "Excel", "img_size": [1000, 800], "bbox": [100, 100, 120, 120]},
        {"id": "hard", "application": "AutoCAD", "img_size": [1000, 800], "bbox": [500, 500, 520, 520]},
    ]
    specs = [
        {"name": "indeed_ui_32b", "family": "qwen3_vl", "preds": {
            "easy": {"pred_x": 110, "pred_y": 110, "zoom_consistency": 0.96},
            "hard": {"pred_x": 100, "pred_y": 100, "zoom_consistency": 0.40},
        }},
        {"name": "kv_ground_8b", "family": "qwen3_vl", "preds": {
            "easy": {"pred_x": 110, "pred_y": 110, "zoom_consistency": 0.95},
            "hard": {"pred_x": 510, "pred_y": 510, "zoom_consistency": 0.45},
        }},
    ]
    decisions, hard_cases = collect_disagreement_cases(rows, specs, tau_fast=0.90)
    assert len(decisions) == 2
    assert len(hard_cases) == 1
    assert hard_cases[0]["row"]["id"] == "hard"
