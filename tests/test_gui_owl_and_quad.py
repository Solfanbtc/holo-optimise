"""Unit tests for 4-Quadrant zc<0.85 recovery & GUI-Owl-1.5-32B Data-Space Teacher."""

from __future__ import annotations

import pytest
from PIL import Image

from strategies.zoom_consistency import make_four_quadrant_crops, select_quadrant_winner
from train.distill_gui_owl_dataspace import parse_gui_owl_coords, prioritize_micro_icons


def test_make_four_quadrant_crops_covers_full_screen_with_overlap() -> None:
    im = Image.new("RGB", (2000, 1000), color=(30, 30, 30))
    quads = make_four_quadrant_crops(im, frac=0.58, upscale=1.8, max_edge=1920)
    assert len(quads) == 4
    boxes = [q[1] for q in quads]
    # Top-Left and Bottom-Right cover the exact corners
    assert boxes[0][:2] == (0, 0)
    assert boxes[3][2:] == (2000, 1000)
    # Center point (1000, 500) is covered by ALL 4 quadrants due to 0.58 overlap!
    for bx1, by1, bx2, by2 in boxes:
        assert bx1 < 1000 < bx2
        assert by1 < 500 < by2


def test_select_quadrant_winner_rescues_low_zc_and_preserves_high_zc() -> None:
    # Low original zc (0.30) rescued by high-zc quadrant (0.95)
    xy, zc, conf, replaced = select_quadrant_winner(
        (100.0, 100.0), 0.30, 0.75,
        [((1500.0, 800.0), 0.95, 0.90), ((200.0, 200.0), 0.50, 0.70)],
    )
    assert replaced is True
    assert xy == (1500.0, 800.0)
    assert zc == pytest.approx(0.95)

    # Slightly higher quadrant does not override orig within prior margin
    xy2, _, _, replaced2 = select_quadrant_winner(
        (500.0, 500.0), 0.80, 0.85,
        [((1200.0, 300.0), 0.81, 0.85)],
        orig_prior=0.04,
    )
    assert replaced2 is False
    assert xy2 == (500.0, 500.0)


def test_parse_gui_owl_coords_official_tool_call() -> None:
    raw = '<tool_call>\n{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [250, 500]}}\n</tool_call>'
    px, py = parse_gui_owl_coords(raw, 2000, 1000)
    assert px == pytest.approx(500.0)
    assert py == pytest.approx(500.0)

    # Fallback regex without closing tag
    raw2 = '{"name": "computer_use", "arguments": {"action": "left_click", "coordinate": [100, 900]}}'
    px2, py2 = parse_gui_owl_coords(raw2, 1000, 1000)
    assert px2 == pytest.approx(100.0)
    assert py2 == pytest.approx(900.0)

    assert parse_gui_owl_coords("no coords here", 1000, 1000) == (None, None)


def test_prioritize_micro_icons_orders_smallest_targets_first() -> None:
    rows = [
        {"id": "big", "img_size": [1000, 1000], "bbox": [0, 0, 200, 200]},       # area 0.04
        {"id": "micro", "img_size": [1000, 1000], "bbox": [10, 10, 20, 20]},     # area 0.0001
        {"id": "small", "img_size": [1000, 1000], "bbox": [10, 10, 40, 40]},     # area 0.0009
    ]
    out = prioritize_micro_icons(rows, max_rows=2, micro_area_thresh=0.0025)
    assert [r["id"] for r in out] == ["micro", "small"]
