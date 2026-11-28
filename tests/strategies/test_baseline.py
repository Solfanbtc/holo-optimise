"""Unit tests for inference strategies (editable by the implementer agent)."""

from __future__ import annotations

from PIL import Image

from harness.models import DummyHoloModel
from strategies.baseline import BaselineStrategy
from strategies.zoom import TwoPassZoomStrategy


def test_baseline_strategy_returns_pixels():
    img = Image.new("RGB", (1920, 1080), color="gray")
    pred = BaselineStrategy().predict(img, "click ok", DummyHoloModel('{"x": 500, "y": 500}'))
    assert pred.x == 960.0
    assert pred.y == 540.0
    assert pred.passes == 1


def test_two_pass_zoom_strategy_refines_inside_crop():
    img = Image.new("RGB", (2000, 1000), color="gray")
    pred = TwoPassZoomStrategy(crop_fraction=0.4).predict(
        img, "click small icon", DummyHoloModel('{"x": 500, "y": 500}')
    )
    assert pred.x == 1000.0
    assert pred.y == 500.0
    assert pred.passes == 2
    assert "crop_box" in pred.meta
