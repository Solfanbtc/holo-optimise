"""Unit tests for Breakthrough #2 (Abstention LoRA) & Breakthrough #3 (Hybrid OCR + Contour Snap)."""

from __future__ import annotations

import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

from strategies.ocr_contour_snap import snap_to_local_icon_centroid, snap_to_ocr_text
from train.train_abstention_lora import make_hard_negative_crop, parse_presence_and_coords


def test_parse_presence_and_coords_positive_and_negative() -> None:
    present, px, py = parse_presence_and_coords('{"present":true,"x":500,"y":250}', 1000, 800)
    assert present is True
    assert px == pytest.approx(500.0)
    assert py == pytest.approx(200.0)

    present_f, px_f, py_f = parse_presence_and_coords('{"present":false}', 1000, 800)
    assert present_f is False
    assert px_f is None and py_f is None


def test_make_hard_negative_crop_strictly_disjoint_from_bbox() -> None:
    im = Image.new("RGB", (1920, 1080), color=(20, 20, 20))
    bbox = [100, 100, 140, 140]
    res = make_hard_negative_crop(im, bbox, random.Random(42), crop_frac=0.50)
    assert res is not None
    crop, (bx1, by1, bx2, by2) = res
    # Disjointness invariant: crop must NOT overlap bbox
    disjoint = (bx2 <= bbox[0]) or (bx1 >= bbox[2]) or (by2 <= bbox[1]) or (by1 >= bbox[3])
    assert disjoint is True
    assert crop.size[0] >= 128


def test_snap_to_ocr_text_snaps_matching_label_and_ignores_unrelated() -> None:
    ocr = [
        ((100.0, 200.0, 180.0, 224.0), "Export PDF", 0.96),
        ((105.0, 230.0, 175.0, 254.0), "Cancel", 0.98),
    ]
    # Click is 14 px above "Export PDF" -> must snap dead-center to (140, 212)!
    xy, snapped, txt = snap_to_ocr_text((135.0, 186.0), "Click 'Export PDF' in the menu", ocr)
    assert snapped is True
    assert txt == "Export PDF"
    assert xy == pytest.approx((140.0, 212.0))

    # Click near "Cancel" when instruction asks for an unrelated icon -> must NOT snap!
    xy2, snapped2, _ = snap_to_ocr_text((135.0, 240.0), "Toggle wireframe shading icon", ocr)
    assert snapped2 is False
    assert xy2 == pytest.approx((135.0, 240.0))


def test_snap_to_local_icon_centroid_nudges_border_miss_into_icon() -> None:
    # Draw a crisp bright 10x10 icon centered at (100, 100) on dark background
    im = Image.new("RGB", (200, 200), color=(10, 10, 10))
    draw = ImageDraw.Draw(im)
    draw.rectangle([95, 95, 105, 105], fill=(240, 240, 240))

    # Click sits 8 px to the left of the icon center on empty dark background -> should nudge right toward 100!
    xy, nudged = snap_to_local_icon_centroid(im, (91.0, 100.0), radius_px=14)
    assert nudged is True
    assert xy[0] > 95.0
    assert abs(xy[1] - 100.0) <= 2.0

    # Click already dead-center on icon -> should NOT move!
    xy_ok, nudged_ok = snap_to_local_icon_centroid(im, (100.0, 100.0), radius_px=14)
    assert nudged_ok is False
    assert xy_ok == pytest.approx((100.0, 100.0))
