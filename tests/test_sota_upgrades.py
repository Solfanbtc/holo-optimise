"""Unit tests for SOTA competitor upgrades: GUI-G2 Gaussian reward, HuzzleWorld zoom crop, SubPatchShift."""

from __future__ import annotations

import random

from PIL import Image

from harness.models import DummyHoloModel
from strategies.subpatch_shift import SubPatchShiftStrategy, consensus_point
from strategies.trained_zoom import TrainedZoomStrategy, compute_crop_box
from train.augment import augment_sample, synthetic_zoom_crop
from train.grpo import gaussian_point_reward, grpo_reward


def test_gaussian_point_reward_monotonic_and_adaptive():
    bbox = [100, 100, 120, 120]  # tiny 20x20 icon on 1920x1080
    img_size = [1920, 1080]
    r_center = gaussian_point_reward(110, 110, bbox, img_size)
    r_edge = gaussian_point_reward(101, 101, bbox, img_size)
    r_near = gaussian_point_reward(130, 110, bbox, img_size)
    r_far = gaussian_point_reward(600, 500, bbox, img_size)

    assert r_center > r_edge >= 1.0
    assert 0.0 < r_far < r_near < 1.0


def test_grpo_reward_gaussian_default_with_format_bonus():
    bbox = [500, 500, 540, 540]
    img_size = [1000, 1000]
    r_valid = grpo_reward('{"x":520,"y":520}', bbox, img_size)
    r_unparsed = grpo_reward("nonsense", bbox, img_size)
    assert r_valid > 1.2
    assert r_unparsed == 0.0


def test_synthetic_zoom_crop_preserves_target_inside_crop():
    im = Image.new("RGB", (1920, 1080), (30, 30, 35))
    bbox = [1500, 200, 1524, 224]
    rng = random.Random(7)
    for _ in range(25):
        cropped, new_bb = synthetic_zoom_crop(im, bbox, rng)
        cw, ch = cropped.size
        assert cw < 1920 and ch < 1080
        assert 0 <= new_bb[0] < new_bb[2] <= cw
        assert 0 <= new_bb[1] < new_bb[3] <= ch
        assert (new_bb[2] - new_bb[0]) == 24
        assert (new_bb[3] - new_bb[1]) == 24


def test_augment_sample_with_zoom_and_shift():
    im = Image.new("RGB", (1600, 900), (20, 20, 25))
    bbox = [400, 300, 430, 330]
    rng = random.Random(123)
    out_im, out_bb = augment_sample(im, bbox, rng, p_crop=0.0, p_zoom=1.0, p_shift=1.0)
    assert 0 <= out_bb[0] < out_bb[2] <= out_im.size[0]
    assert 0 <= out_bb[1] < out_bb[3] <= out_im.size[1]


def test_consensus_point_rejects_single_outlier():
    pts = [(100.0, 200.0, 0.8), (108.0, 204.0, 0.7), (800.0, 900.0, 0.9)]
    cx, cy = consensus_point(pts, cluster_radius_px=28.0)
    assert cx is not None and cy is not None
    assert 100.0 <= cx <= 108.0
    assert 200.0 <= cy <= 204.0


def test_subpatch_shift_strategy_runs_all_views_when_forced():
    im = Image.new("RGB", (1000, 1000), (0, 0, 0))
    model = DummyHoloModel()
    strat = SubPatchShiftStrategy(always_ensemble=True)
    pred = strat.predict(im, "click icon", model)
    assert pred.passes == 3
    assert pred.x is not None and pred.y is not None
    assert 480.0 <= pred.x <= 505.0
    assert 480.0 <= pred.y <= 505.0


def test_compute_crop_box_clamps_to_image_bounds():
    bx1, by1, bx2, by2 = compute_crop_box(10, 10, 1920, 1080, crop_ratio=0.45)
    assert bx1 == 0 and by1 == 0
    assert bx2 <= 1920 and by2 <= 1080
    assert (bx2 - bx1) >= 384 and (by2 - by1) >= 384


def test_trained_zoom_strategy_maps_pass2_coordinates_cleanly():
    im = Image.new("RGB", (2000, 1000), (10, 10, 10))
    model = DummyHoloModel()
    strat = TrainedZoomStrategy(always_zoom=True, crop_ratio=0.5)
    pred = strat.predict(im, "click tiny tool", model)
    assert pred.passes == 2
    assert pred.x is not None and pred.y is not None
    assert 980.0 <= pred.x <= 1020.0
    assert 480.0 <= pred.y <= 520.0


def test_normalize_raw_bbox_handles_showui_01_floats():
    from train.data_builder import normalize_raw_bbox

    # Real ShowUI-desktop normalized [0, 1] bbox on 3360x2100 Retina screenshot
    raw = [0.22976, 0.96, 0.94881, 0.98381]
    px = normalize_raw_bbox(raw, 3360, 2100)
    assert px == [772, 2016, 3188, 2066]
    # Already-pixel bbox stays untouched
    assert normalize_raw_bbox([100, 200, 140, 240], 1920, 1080) == [100, 200, 140, 240]


def test_upscaled_zoom_strategy_maps_2x_crop_coordinates():
    from strategies.upscaled_zoom import UpscaledZoomAlwaysStrategy

    im = Image.new("RGB", (2000, 1000), (15, 15, 20))
    model = DummyHoloModel()
    strat = UpscaledZoomAlwaysStrategy()
    pred = strat.predict(im, "click small tool icon", model)
    assert pred.passes == 2
    assert pred.x is not None and pred.y is not None
    assert 980.0 <= pred.x <= 1020.0
    assert 480.0 <= pred.y <= 520.0


def test_eval_fast_make_upscaled_crop_respects_bounds():
    from harness.eval_fast import _make_upscaled_crop

    im = Image.new("RGB", (3840, 2160), (20, 20, 25))
    up, box, cw, ch = _make_upscaled_crop(im, 500, 300, crop_ratio=0.50, upscale_factor=2.0, max_upscaled_edge=3456)
    assert box[0] == 0 and box[1] == 0
    assert cw == 1920 and ch == 1080
    assert max(up.size) <= 3456 and max(up.size) > 3000


def test_parse_teacher_forced_coords_handles_cross_family_prefix():
    from train.distill_online import parse_teacher_forced_coords

    # Cross-family teacher predicting '(' instead of '{' at token 0
    x, y = parse_teacher_forced_coords('("x":500,"y":250}', 1000, 1000)
    assert x == 500.0 and y == 250.0
    x2, y2 = parse_teacher_forced_coords('x: 209 y: 971', 3360, 2100)
    assert x2 is not None and abs(x2 - 702.24) < 1.0


def test_add_visual_spotlight_keeps_target_bright_and_dims_background():
    import numpy as np
    from train.distill_online import add_visual_spotlight

    im = Image.new("RGB", (400, 400), (200, 200, 200))
    spot = add_visual_spotlight(im, [180, 180, 220, 220], dim_factor=0.7)
    arr = np.asarray(spot)
    assert arr[200, 200, 0] > 195  # center of target stays bright
    assert arr[10, 10, 0] < 150    # distant background is dimmed


def test_eval_fast_uses_valid_compute_report():
    from harness import metrics

    rec = [{
        "id": "x1", "source": "screenspot_v2", "platform": "desktop", "ui_type": "icon",
        "application": "app", "instruction": "click", "img_size": [1000, 1000],
        "bbox": [400, 400, 600, 600], "pred_x": 500.0, "pred_y": 500.0,
        "confidence": 0.9, "hit": True, "reward": 1.0, "latency_ms": 100.0,
        "input_tokens": 500, "output_tokens": 12, "passes": 1, "raw_output": '{"x":500,"y":500}',
    }]
    rep = metrics.compute_report(rec, gpu_hourly_usd=0.45)
    assert rep["accuracy"] == 1.0
    assert rep["n"] == 1
