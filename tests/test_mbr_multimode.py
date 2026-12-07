"""Unit tests for Breakthrough #1: KV-Cached Multi-Mode Exploration & 2D Spatial MBR Decoding."""

from __future__ import annotations

import pytest

from strategies.mbr_multimode import extract_global_modes, mbr_spatial_mode


def test_extract_global_modes_unanimous_returns_single_mode() -> None:
    pts = [(500.0 + i, 300.0 + i) for i in range(8)]
    modes = extract_global_modes(pts, (1920, 1080))
    assert len(modes) == 1
    assert modes[0][1] == 8


def test_extract_global_modes_bimodal_captures_both_regions() -> None:
    # 5 samples in Region A (distractor), 3 samples in Region B (true target)
    pts = [
        (200.0, 200.0), (205.0, 198.0), (197.0, 204.0), (202.0, 201.0), (199.0, 195.0),
        (1600.0, 800.0), (1604.0, 796.0), (1598.0, 802.0),
    ]
    modes = extract_global_modes(pts, (1920, 1080), max_modes=2, min_secondary_frac=0.25)
    assert len(modes) == 2
    assert modes[0][1] == 5
    assert modes[1][1] == 3
    assert modes[1][0][0] > 1500.0


def test_extract_global_modes_ignores_single_outlier_noise() -> None:
    pts = [(500.0, 500.0)] * 7 + [(1800.0, 900.0)]
    modes = extract_global_modes(pts, (1920, 1080), max_modes=2, min_secondary_frac=0.25)
    assert len(modes) == 1


def test_mbr_spatial_mode_snaps_to_dense_center_and_ignores_outliers() -> None:
    # 5 tight clicks around (400, 300) + 2 far edge outliers -> KDE peak must pick the dense cluster!
    pts = [
        (400.0, 300.0), (402.0, 301.0), (399.0, 299.0), (401.0, 300.0), (400.0, 302.0),
        (480.0, 350.0), (320.0, 240.0),
    ]
    best = mbr_spatial_mode(pts, (500, 500))
    assert best is not None
    assert 399.0 <= best[0] <= 402.0
    assert 299.0 <= best[1] <= 302.0
    # Must be an actual sampled coordinate (never a synthetic average in empty space)
    assert best in pts
