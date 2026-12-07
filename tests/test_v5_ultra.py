"""Unit tests for V5-ULTRA components: Mega-Corpus, Super-Teacher Denoiser, Multi-Step Zoom RLVR, RTO Zoom & SDK."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image

from harness.eval_fast import _make_upscaled_crop
from sdk.holo_grounder import GroundingResult
from train.cascade_super_labeler import (
    consensus_denoise_row,
    fuse_digit_prob_tables,
    mine_student_hard_examples,
)
from train.grpo import grpo_reward, is_hard_curriculum_row, zoom_capture_reward
from train.mega_corpus_builder import (
    make_resize_to_origin_zoom_pair,
    normalize_bbox_to_pixels,
    oversample_micro_icons,
)


def test_normalize_bbox_to_pixels_handles_norm_thousand_and_point() -> None:
    assert normalize_bbox_to_pixels([0.1, 0.2, 0.3, 0.4], 1000, 1000) == [100, 200, 300, 400]
    assert normalize_bbox_to_pixels([500, 500, 550, 550], 2000, 1000) == [1000, 500, 1100, 550]
    pt = normalize_bbox_to_pixels([0.5, 0.5], 1000, 1000, point_radius_px=10)
    assert pt == [490, 490, 510, 510]


def test_make_resize_to_origin_zoom_pair_preserves_target_inside_crop(tmp_path: Path) -> None:
    img_path = tmp_path / "screen.png"
    Image.new("RGB", (1920, 1080), color=(30, 30, 30)).save(img_path)
    row = {
        "id": "demo_01",
        "source": "jedi_figma400k",
        "image_path": str(img_path),
        "img_size": [1920, 1080],
        "bbox": [400, 200, 440, 240],
        "area_ratio": 0.00077,
    }
    zr = make_resize_to_origin_zoom_pair(row, tmp_path, random.Random(42), crop_ratio=0.50)
    assert zr is not None
    assert zr["is_zoom_crop"] is True
    assert zr["img_size"] == [1920, 1080]
    assert zr["bbox"][2] > zr["bbox"][0] and zr["bbox"][3] > zr["bbox"][1]
    assert Path(zr["image_path"]).exists()


def test_oversample_micro_icons_only_duplicates_tiny_targets() -> None:
    rows = [
        {"id": "tiny", "source": "s", "area_ratio": 0.0008},
        {"id": "large", "source": "s", "area_ratio": 0.02},
    ]
    boosted = oversample_micro_icons(rows, extra_copies=2)
    assert len(boosted) == 2
    assert all(r["id"].endswith("_tiny") for r in boosted)


def test_consensus_denoise_row_verifies_relabels_and_drops() -> None:
    base = {"id": "r1", "img_size": [1000, 1000], "bbox": [100, 100, 140, 140], "instruction": "Save"}
    # 1. Verified when >=1 teacher hits GT
    v = consensus_denoise_row(
        base,
        [
            {"pred_x": 120, "pred_y": 120, "teacher_digit_probs": [[0.0] * 10 for _ in range(4)]},
            {"pred_x": 122, "pred_y": 118},
        ],
    )
    assert v is not None and v["cascade_status"] == "gt_verified" and v["teacher_hits"] == 2

    # 2. Relabeled when >=2 orthogonal teachers tightly agree elsewhere (noisy GT!)
    rel = consensus_denoise_row(
        base,
        [{"pred_x": 800, "pred_y": 800}, {"pred_x": 805, "pred_y": 802}],
        consensus_radius_frac=0.025,
    )
    assert rel is not None and rel["cascade_status"] == "teacher_consensus_relabeled"
    assert 785 <= rel["bbox"][0] <= 805 and 795 <= rel["bbox"][2] <= 820

    # 3. Dropped when all teachers wildly disagree & miss GT
    dropped = consensus_denoise_row(base, [{"pred_x": 500, "pred_y": 500}, {"pred_x": 900, "pred_y": 100}])
    assert dropped is None


def test_fuse_digit_prob_tables_averages_distributions() -> None:
    t1 = [[0.8, 0.2] + [0.0] * 8]
    t2 = [[0.2, 0.8] + [0.0] * 8]
    fused = fuse_digit_prob_tables([t1, t2])
    assert len(fused) == 1
    assert abs(fused[0][0] - 0.5) < 1e-6 and abs(fused[0][1] - 0.5) < 1e-6


def test_mine_student_hard_examples_filters_misses_and_low_conf(tmp_path: Path) -> None:
    from harness import data

    corpus = tmp_path / "c.jsonl"
    preds = tmp_path / "p.jsonl"
    out = tmp_path / "hard.jsonl"
    data.write_jsonl(corpus, [{"id": "a"}, {"id": "b"}, {"id": "c"}])
    data.write_jsonl(
        preds,
        [
            {"id": "a", "hit": True, "confidence": 0.95},
            {"id": "b", "hit": False, "confidence": 0.85},
            {"id": "c", "hit": True, "confidence": 0.40},
        ],
    )
    res = mine_student_hard_examples(corpus, preds, out, include_low_conf_thresh=0.70)
    assert res["mined_hard"] == 2
    mined_ids = {r["id"] for r in data.load_jsonl(out)}
    assert mined_ids == {"b", "c"}


def test_grpo_v5_edge_safety_zoom_capture_and_curriculum() -> None:
    bbox = [400, 400, 440, 440]
    img_sz = [1000, 1000]
    r_center = grpo_reward('{"x": 420, "y": 420}', bbox, img_sz, edge_safety_bonus=0.20)
    r_edge = grpo_reward('{"x": 401, "y": 401}', bbox, img_sz, edge_safety_bonus=0.20)
    assert r_center > r_edge + 0.15

    r_cap = zoom_capture_reward('{"x": 460, "y": 460}', bbox, img_sz)
    r_miss = zoom_capture_reward('{"x": 950, "y": 950}', bbox, img_sz)
    assert r_cap > r_miss + 0.40

    assert is_hard_curriculum_row({"bbox": [10, 10, 20, 20], "img_size": [1920, 1080]}) is True
    assert is_hard_curriculum_row({"bbox": [400, 500, 600, 650], "img_size": [1920, 1080]}) is False


def test_eval_fast_resize_to_origin_upscales_to_full_canvas() -> None:
    im = Image.new("RGB", (2000, 1000))
    up, box, cw, ch = _make_upscaled_crop(im, 1000.0, 500.0, 0.50, 2.0, max_upscaled_edge=3840, resize_to_origin=True)
    assert up.size == (2000, 1000)
    assert (cw, ch) == (1000, 500)


def test_holo_grounder_osworld_pyautogui_format() -> None:
    res = GroundingResult(x=1234.6, y=87.2, x_norm=0.643, y_norm=0.08, confidence=0.92, passes=1, latency_ms=135.0)
    assert res.to_osworld_pyautogui() == "pyautogui.click(1235, 87)"
