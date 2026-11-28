"""Unit tests for AdaptiveZoomStrategy and MultiScaleVoteZoomStrategy."""

from __future__ import annotations

from PIL import Image

from harness.models import DummyHoloModel
from strategies.adaptive_zoom import AdaptiveZoomStrategy
from strategies.vote_zoom import MultiScaleVoteZoomStrategy


def test_adaptive_zoom_downscales_pass1_and_refines_native_crop():
    img = Image.new("RGB", (3840, 2160), color="black")
    pred = AdaptiveZoomStrategy(max_coarse_edge=1280, crop_fraction=0.30).predict(
        img, "click small icon", DummyHoloModel('{"x": 500, "y": 500}')
    )
    assert pred.x == 1920.0
    assert pred.y == 1080.0
    assert pred.passes == 2
    assert pred.meta["coarse_size"] == [1280, 720]
    assert pred.confidence == 1.0


def test_multiscale_vote_zoom_three_passes_and_confidence():
    img = Image.new("RGB", (3840, 2160), color="black")
    pred = MultiScaleVoteZoomStrategy().predict(
        img, "click micro button", DummyHoloModel('{"x": 500, "y": 500}')
    )
    assert abs(pred.x - 1920.0) <= 1.0
    assert abs(pred.y - 1080.0) <= 1.0
    assert pred.passes == 3
    assert pred.confidence > 0.99
