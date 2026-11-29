"""Unit tests for Stage 4 training pipeline (anti-contamination, target formatting, GRPO rewards)."""

from __future__ import annotations

import json
import random

import pytest
from PIL import Image

from harness import models
from strategies.native_tool import NativeToolStrategy
from train import augment, data_builder, distill_online, grpo


def test_gated_distill_loss_ignores_teacher_when_teacher_misses():
    import torch

    s_logits = torch.randn(1, 5, 16)
    t_logits = torch.randn(1, 5, 16)
    labels = torch.tensor([[-100, -100, 3, 7, 2]])
    loss_miss, ce_m, kl_m = distill_online.gated_distill_loss(s_logits, t_logits, labels, teacher_hit=False)
    loss_hit, ce_h, kl_h = distill_online.gated_distill_loss(s_logits, t_logits, labels, teacher_hit=True)
    assert kl_m == 0.0
    assert kl_h > 0.0
    assert ce_m == pytest.approx(ce_h, abs=1e-5)
    assert float(loss_miss.item()) == pytest.approx(ce_m, abs=1e-5)
    assert float(loss_hit.item()) != float(loss_miss.item())


def test_native_xml_tool_call_parsing_and_strategy():
    xml = "<tool_call>\n<function=click>\n<parameter=x>\n420\n</parameter>\n<parameter=y>\n180\n</parameter>\n</function>\n</tool_call>"
    assert models.parse_coordinates(xml, 1000, 1000) == (420.0, 180.0)
    img = Image.new("RGB", (1920, 1080), color="gray")
    pred = NativeToolStrategy().predict(img, "click save", models.DummyHoloModel(xml))
    assert pred.x == pytest.approx(420 / 1000 * 1920)
    assert pred.y == pytest.approx(180 / 1000 * 1080)


def test_anti_grid_augmentations_preserve_bbox_validity():
    img = Image.new("RGB", (1920, 1080), color="black")
    bbox = [900, 500, 940, 540]
    rng = random.Random(42)
    shifted, sb = augment.random_grid_shift(img, bbox, rng, max_shift=31)
    assert shifted.size[0] >= 1920 and shifted.size[1] >= 1080
    assert sb[2] - sb[0] == 40 and sb[3] - sb[1] == 40
    cropped, cb = augment.random_context_crop(img, bbox, rng)
    assert 0 <= cb[0] < cb[2] <= cropped.size[0]
    assert 0 <= cb[1] < cb[3] <= cropped.size[1]


def test_format_holo_target_is_valid_json_in_1000_space():
    target = data_builder.format_holo_target([400, 200, 600, 400], [1000, 1000])
    obj = json.loads(target)
    assert obj == {"x": 500, "y": 300}
    xml_target = data_builder.format_holo_target([400, 200, 600, 400], [1000, 1000], style="xml")
    assert models.parse_coordinates(xml_target, 1000, 1000) == (500.0, 300.0)


def test_anti_contamination_filter_removes_test_hashes():
    samples = [
        {"id": "1", "image_sha256": "aaa"},
        {"id": "2", "image_sha256": "secret_test_hash"},
        {"id": "3", "image_sha256": "bbb"},
    ]
    kept, removed = data_builder.filter_contaminated(samples, {"secret_test_hash"})
    assert removed == 1
    assert [s["id"] for s in kept] == ["1", "3"]


def test_grpo_reward_and_group_advantages():
    bbox = [450, 450, 550, 550]
    img_size = [1000, 1000]
    r_hit_center = grpo.grpo_reward('{"x":500,"y":500}', bbox, img_size)
    r_hit_edge = grpo.grpo_reward('{"x":455,"y":500}', bbox, img_size)
    r_hit_malformed = grpo.grpo_reward('{"x":500, 500}', bbox, img_size)
    r_miss_near = grpo.grpo_reward('{"x":580,"y":500}', bbox, img_size)
    r_garbage = grpo.grpo_reward("random text", bbox, img_size)

    assert r_hit_center == pytest.approx(1.25)
    assert r_hit_edge == pytest.approx(1.10)
    assert r_hit_malformed == pytest.approx(1.15)
    assert 0.1 < r_miss_near < 0.7
    assert r_garbage == 0.0
    assert grpo.difficulty_weight([0, 0, 20, 20], [1920, 1080]) == 2.0

    advs = grpo.group_advantages([1.25, 1.1, 0.2, 0.0])
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)
    assert advs[0] > 0 and advs[-1] < 0
    assert grpo.group_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
