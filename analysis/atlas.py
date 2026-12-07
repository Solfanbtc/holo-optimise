"""Error Atlas: categorize grounding failures and detect systematic coordinate/resolution biases."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from harness import data, metrics


def build_atlas(predictions_path: Path) -> dict[str, Any]:
    rows = data.load_jsonl(predictions_path)
    total = len(rows)
    misses = [r for r in rows if not r["hit"]]

    categories: Counter[str] = Counter()
    dx_list: list[float] = []
    dy_list: list[float] = []
    dist_list: list[float] = []
    worst: list[dict[str, Any]] = []

    for r in misses:
        w, h = r["img_size"]
        area_ratio = ((r["bbox"][2] - r["bbox"][0]) * (r["bbox"][3] - r["bbox"][1])) / max(w * h, 1)
        if r.get("pred_x") is None or r.get("pred_y") is None:
            categories["parse_failure"] += 1
            continue

        dx, dy, dist = metrics.normalized_error_vector(r["pred_x"], r["pred_y"], r["bbox"], r["img_size"])
        assert dx is not None and dy is not None and dist is not None
        dx_list.append(dx)
        dy_list.append(dy)
        dist_list.append(dist)

        if dist < 0.03:
            categories["near_miss (<3% img)"] += 1
        elif area_ratio < 0.001:
            categories["tiny_target (<0.1% area)"] += 1
        elif r.get("ui_type") == "icon":
            categories["icon_confusion"] += 1
        elif r.get("ui_type") == "text":
            categories["text_localization_miss"] += 1
        else:
            categories["other_miss"] += 1

        worst.append({
            "id": r["id"],
            "instruction": r["instruction"],
            "ui_type": r.get("ui_type"),
            "platform": r.get("platform"),
            "dist_norm": round(dist, 4),
            "dx_norm": round(dx, 4),
            "dy_norm": round(dy, 4),
        })

    worst.sort(key=lambda x: x["dist_norm"], reverse=True)
    return {
        "total": total,
        "misses": len(misses),
        "accuracy": (total - len(misses)) / max(total, 1),
        "failure_categories": dict(categories.most_common()),
        "systematic_bias": {
            "mean_dx_norm": float(np.mean(dx_list)) if dx_list else 0.0,
            "mean_dy_norm": float(np.mean(dy_list)) if dy_list else 0.0,
            "median_dist_norm": float(np.median(dist_list)) if dist_list else 0.0,
        },
        "top_10_worst": worst[:10],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, help="path to runs/evals/<run_id>/predictions.jsonl")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    atlas = build_atlas(args.predictions)
    rendered = json.dumps(atlas, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
