"""Unit tests for Om Labs Zoom Consistency & Multi-Specialist Router."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from harness.eval_router import route_predictions_offline
from strategies.zoom_consistency import (
    aggregate_zoom_consistency,
    compute_zoom_consistency,
    needs_uncertainty_recovery,
    select_best_specialist,
    should_fast_accept,
)


def test_zoom_consistency_dead_center_is_one() -> None:
    zc = compute_zoom_consistency((500.0, 400.0), (500.0, 400.0), (250, 200, 750, 600))
    assert zc == pytest.approx(1.0)


def test_zoom_consistency_decreases_monotonically_with_drift() -> None:
    box = (0, 0, 1000, 1000)
    zc_near = compute_zoom_consistency((500.0, 500.0), (520.0, 510.0), box)
    zc_mid = compute_zoom_consistency((500.0, 500.0), (700.0, 650.0), box)
    zc_edge = compute_zoom_consistency((500.0, 500.0), (1000.0, 1000.0), box)
    assert 0.90 < zc_near < 1.0
    assert 0.30 < zc_mid < zc_near
    assert zc_edge == pytest.approx(0.0)


def test_zoom_consistency_clamps_border_anchor() -> None:
    # Previous click at top-left corner; crop is clamped to [0, 500] x [0, 500]
    zc = compute_zoom_consistency((10.0, 10.0), (15.0, 12.0), (0, 0, 500, 500))
    assert zc > 0.95


def test_aggregate_and_thresholds() -> None:
    assert aggregate_zoom_consistency(0.8, 0.9) == pytest.approx(0.45 * 0.8 + 0.55 * 0.9)
    assert aggregate_zoom_consistency(0.7, None) == pytest.approx(0.7)
    assert needs_uncertainty_recovery(0.50) is True
    assert needs_uncertainty_recovery(0.85) is False
    assert should_fast_accept(0.92, 0.90) is True
    assert should_fast_accept(0.70, 0.95) is False


def test_select_best_specialist_prefers_high_zc_without_averaging() -> None:
    cands = [
        {"pred_x": 100.0, "pred_y": 100.0, "zoom_consistency": 0.40, "confidence": 0.92},
        {"pred_x": 450.0, "pred_y": 300.0, "zoom_consistency": 0.95, "confidence": 0.88},
    ]
    idx, chosen = select_best_specialist(cands, (1920, 1080))
    assert idx == 1
    assert chosen["pred_x"] == 450.0
    assert chosen["pred_y"] == 300.0


def test_select_best_specialist_consensus_tiebreak() -> None:
    # Two specialists agree near (600, 400); a third disagrees at (100, 100) with slightly higher conf.
    cands = [
        {"pred_x": 100.0, "pred_y": 100.0, "zoom_consistency": 0.80, "confidence": 0.86},
        {"pred_x": 600.0, "pred_y": 400.0, "zoom_consistency": 0.82, "confidence": 0.84},
        {"pred_x": 605.0, "pred_y": 402.0, "zoom_consistency": 0.78, "confidence": 0.80},
    ]
    idx, chosen = select_best_specialist(cands, (1920, 1080))
    assert idx == 1
    assert chosen["pred_x"] == 600.0


def test_offline_router_fast_accept_and_routing(tmp_path: Path) -> None:
    r1 = tmp_path / "m1"
    r2 = tmp_path / "m2"
    r1.mkdir()
    r2.mkdir()

    base_row = {
        "source": "sspro",
        "platform": "macos",
        "ui_type": "icon",
        "application": "vscode",
        "instruction": "toggle sidebar",
        "img_size": [1920, 1080],
        "bbox": [400, 300, 450, 350],
        "input_tokens": 1000,
        "output_tokens": 12,
        "passes": 2,
        "raw_output": "",
        "timestamp": "2026-11-30T00:00:00Z",
    }
    p1 = [
        {**base_row, "id": "s1", "pred_x": 420.0, "pred_y": 320.0, "hit": True, "reward": 1.0,
         "confidence": 0.95, "zoom_consistency": 0.95, "latency_ms": 200.0},
        {**base_row, "id": "s2", "pred_x": 50.0, "pred_y": 50.0, "hit": False, "reward": 0.0,
         "confidence": 0.70, "zoom_consistency": 0.30, "latency_ms": 250.0},
    ]
    p2 = [
        {**base_row, "id": "s1", "pred_x": 10.0, "pred_y": 10.0, "hit": False, "reward": 0.0,
         "confidence": 0.99, "zoom_consistency": 0.99, "latency_ms": 220.0},
        {**base_row, "id": "s2", "pred_x": 425.0, "pred_y": 325.0, "hit": True, "reward": 1.0,
         "confidence": 0.90, "zoom_consistency": 0.92, "latency_ms": 240.0},
    ]
    (r1 / "predictions.jsonl").write_text("\n".join(json.dumps(x) for x in p1) + "\n")
    (r2 / "predictions.jsonl").write_text("\n".join(json.dumps(x) for x in p2) + "\n")

    rep = route_predictions_offline(
        [r1, r2],
        run_id="test_route",
        out_root=tmp_path / "out",
        tau_fast_zc=0.90,
        tau_fast_conf=0.90,
    )
    assert rep["accuracy"] == pytest.approx(1.0)
    assert rep["fast_accept_rate"] == pytest.approx(0.5)
    assert rep["picked_counts"] == [1, 1]
