"""Unit tests for Stage 4 training pipeline (anti-contamination, target formatting, GRPO rewards)."""

from __future__ import annotations

import json

import pytest

from train import data_builder, grpo


def test_format_holo_target_is_valid_json_in_1000_space():
    target = data_builder.format_holo_target([400, 200, 600, 400], [1000, 1000])
    obj = json.loads(target)
    assert obj == {"x": 500, "y": 300}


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
    r_hit_json = grpo.grpo_reward('{"x":500,"y":500}', bbox, img_size)
    r_hit_malformed = grpo.grpo_reward('{"x":500, 500}', bbox, img_size)
    r_miss_near = grpo.grpo_reward('{"x":580,"y":500}', bbox, img_size)
    r_garbage = grpo.grpo_reward("random text", bbox, img_size)

    assert r_hit_json == pytest.approx(1.1)
    assert r_hit_malformed == pytest.approx(1.0)
    assert 0.1 < r_miss_near < 0.7
    assert r_garbage == 0.0

    advs = grpo.group_advantages([1.1, 1.1, 0.2, 0.0])
    assert sum(advs) == pytest.approx(0.0, abs=1e-6)
    assert advs[0] > 0 and advs[-1] < 0
    assert grpo.group_advantages([1.0, 1.0, 1.0]) == [0.0, 0.0, 0.0]
