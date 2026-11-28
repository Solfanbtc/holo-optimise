"""Unit tests for AdaptiveZoomStrategy and MultiScaleVoteZoomStrategy."""

from __future__ import annotations

from PIL import Image

from analysis.visualize import render_comparison_card
from harness.models import DummyHoloModel
from strategies.adaptive_zoom import AdaptiveZoomStrategy
from strategies.context_zoom import ContextGatedZoomStrategy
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


def test_context_gated_zoom_stops_on_high_confidence_and_refines_on_low():
    img = Image.new("RGB", (3840, 2160), color="black")
    # DummyHoloModel returns mean_logprob=-0.05 -> above -0.35 -> stops in 1 pass.
    p1 = ContextGatedZoomStrategy(logprob_threshold=-0.35).predict(
        img, "click text", DummyHoloModel('{"x": 500, "y": 500}')
    )
    assert p1.passes == 1
    assert p1.meta["gated"] == "stopped_pass1"
    # Threshold 0.0 forces Pass 2 (overview + native crop).
    p2 = ContextGatedZoomStrategy(logprob_threshold=0.0).predict(
        img, "click icon", DummyHoloModel('{"x": 500, "y": 500}')
    )
    assert p2.passes == 2
    assert p2.meta["gated"] == "refined_pass2"
    assert abs(p2.x - 1920.0) <= 1.0


def test_render_comparison_card():
    img = Image.new("RGB", (1920, 1080), color="white")
    card = render_comparison_card(
        img,
        [100, 100, 200, 200],
        "click ok",
        {"pred_x": 50, "pred_y": 50, "hit": False},
        {"pred_x": 150, "pred_y": 150, "hit": True},
    )
    assert card.size == (1600, 900 + 44)
