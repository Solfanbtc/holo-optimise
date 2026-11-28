"""Unit tests for the frozen arbiter (data, metrics, models, eval) and budget ledger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from harness import data, eval as arbiter, metrics, models
from infra import budget


def test_bbox_conversions():
    assert data.xywh_to_xyxy([10, 20, 30, 40], 100, 100) == [10, 20, 40, 60]
    assert data.clamp_xyxy([0.1, 0.2, 0.5, 0.6], 1000, 500) == [100, 100, 500, 300]
    assert data.clamp_xyxy([10, 20, 300, 400], 200, 300) == [10, 20, 200, 300]


def test_parse_coordinates_formats():
    assert models.parse_coordinates('{"x": 500, "y": 250}', 1000, 2000) == (500.0, 500.0)
    assert models.parse_coordinates('{"x":936, 494}\n\n<think>', 960, 540) == (936 / 1000 * 960, 494 / 1000 * 540)
    assert models.parse_coordinates('<tool_call>{"coordinate": [100, 500]}</tool_call>', 1000, 1000) == (100.0, 500.0)
    assert models.parse_coordinates("click(x=250, y=750)", 1000, 1000) == (250.0, 750.0)
    assert models.parse_coordinates("<point>500 500</point>", 800, 600) == (400.0, 300.0)
    assert models.parse_coordinates("no coordinates here", 800, 600) == (None, None)


def test_metrics_and_paired_comparison():
    assert metrics.point_in_bbox(50, 50, [0, 0, 100, 100])
    assert not metrics.point_in_bbox(150, 50, [0, 0, 100, 100])
    assert metrics.click_reward(50, 50, [0, 0, 100, 100], [1000, 1000]) == 1.0
    assert 0.0 < metrics.click_reward(150, 50, [0, 0, 100, 100], [1000, 1000]) < 0.5

    base = [0] * 40 + [1] * 10
    cand = [0] * 10 + [1] * 40
    comp = metrics.paired_comparison(base, cand, n_resamples=500)
    assert comp["delta"] == pytest.approx(0.6)
    assert comp["significant_gain"] is True
    assert comp["mcnemar_p"] < 0.001


def test_hidden_test_split_requires_flag():
    with pytest.raises(PermissionError):
        data.resolve_split_path("screenspot_pro", allow_test=False)
    with pytest.raises(PermissionError):
        data.resolve_split_path("osworld_g", allow_test=False)
    assert data.resolve_split_path("screenspot_pro", allow_test=True).name == "screenspot_pro.jsonl"


def test_budget_ledger_enforces_cap(tmp_path: Path):
    bpath = tmp_path / "budget.json"
    assert budget.check_can_spend(50.0, path=bpath) == 150.0
    budget.record_spend("run1", 180.0, path=bpath)
    with pytest.raises(budget.BudgetExceededError):
        budget.check_can_spend(25.0, path=bpath)
    assert budget.check_can_spend(10.0, path=bpath) == 10.0


def test_eval_end_to_end_with_dummy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    img_path = tmp_path / "sample.png"
    Image.new("RGB", (1000, 1000), color="white").save(img_path)

    split_path = tmp_path / "dev_search.jsonl"
    rows = [
        {
            "id": "s1",
            "source": "synthetic",
            "platform": "desktop",
            "ui_type": "icon",
            "application": "test",
            "instruction": "click center",
            "image_path": str(img_path),
            "img_size": [1000, 1000],
            "bbox": [450, 450, 550, 550],
            "image_sha256": "abc",
        }
    ]
    data.write_jsonl(split_path, rows)

    monkeypatch.setattr(arbiter, "REPO", Path("/"))
    monkeypatch.setattr(arbiter, "EVALS_DIR", tmp_path / "evals")
    monkeypatch.setattr(data, "resolve_split_path", lambda split, allow_test=False: split_path)

    rep = arbiter.evaluate(
        model_id="dummy",
        strategy_spec="strategies.baseline:BaselineStrategy",
        split="dev_search",
        skip_manifest_check=True,
        run_id="test_dummy_run",
        model_instance=models.DummyHoloModel('{"x": 500, "y": 500}'),
    )
    assert rep["accuracy"] == 1.0
    assert (tmp_path / "evals" / "test_dummy_run" / "report.json").exists()
    saved = json.loads((tmp_path / "evals" / "test_dummy_run" / "report.json").read_text())
    assert saved["n"] == 1
