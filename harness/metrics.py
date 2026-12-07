"""Publication-grade metrics for GUI grounding: accuracy, bootstrap CIs, McNemar, efficiency, bias."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from scipy.stats import binomtest


def point_in_bbox(x: float | None, y: float | None, bbox: list[int | float]) -> bool:
    if x is None or y is None:
        return False
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def normalized_error_vector(
    x: float | None,
    y: float | None,
    bbox: list[int | float],
    img_size: list[int],
) -> tuple[float | None, float | None, float | None]:
    """Return (dx_norm, dy_norm, dist_norm) from bbox center, normalized by image width/height."""
    if x is None or y is None:
        return None, None, None
    w, h = img_size
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    dx = (x - cx) / max(w, 1)
    dy = (y - cy) / max(h, 1)
    return dx, dy, float(np.hypot(dx, dy))


def click_reward(
    x: float | None,
    y: float | None,
    bbox: list[int | float],
    img_size: list[int],
    decay: float = 0.15,
) -> float:
    """Continuous click reward for GRPO: 1.0 inside bbox, smooth exponential decay outside."""
    if x is None or y is None:
        return 0.0
    if point_in_bbox(x, y, bbox):
        return 1.0
    w, h = img_size
    x1, y1, x2, y2 = bbox
    dx = max(x1 - x, 0.0, x - x2) / max(w, 1)
    dy = max(y1 - y, 0.0, y - y2) / max(h, 1)
    dist = float(np.hypot(dx, dy))
    return float(0.5 * np.exp(-dist / max(decay, 1e-6)))


def bootstrap_ci(
    hits: list[int] | np.ndarray,
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    arr = np.asarray(hits, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return {"mean": float(arr.mean()), "ci_low": lo, "ci_high": hi}


def paired_comparison(
    hits_baseline: list[int],
    hits_candidate: list[int],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired bootstrap CI + exact McNemar test on the exact same examples."""
    a = np.asarray(hits_baseline, dtype=np.int64)
    b = np.asarray(hits_candidate, dtype=np.int64)
    if a.shape != b.shape or a.size == 0:
        raise ValueError("hits_baseline and hits_candidate must have identical non-empty shape")

    diff = (b - a).astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    deltas = diff[idx].mean(axis=1)
    ci_low = float(np.quantile(deltas, alpha / 2.0))
    ci_high = float(np.quantile(deltas, 1.0 - alpha / 2.0))

    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n_disc = n01 + n10
    p_value = float(binomtest(min(n01, n10), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0

    return {
        "baseline_acc": float(a.mean()),
        "candidate_acc": float(b.mean()),
        "delta": float(diff.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n01_improved": n01,
        "n10_regressed": n10,
        "mcnemar_p": p_value,
        "significant_gain": bool(ci_low > 0.0 and p_value < alpha),
    }


def _resolution_bucket(img_size: list[int]) -> str:
    pixels = img_size[0] * img_size[1]
    if pixels <= 1920 * 1080:
        return "<=1080p"
    if pixels <= 2560 * 1440:
        return "1080p-1440p"
    return ">1440p"


def _area_bucket(bbox: list[int | float], img_size: list[int]) -> str:
    area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
    ratio = area / max(img_size[0] * img_size[1], 1)
    if ratio < 0.001:
        return "tiny (<0.1%)"
    if ratio < 0.005:
        return "small (0.1-0.5%)"
    if ratio < 0.02:
        return "medium (0.5-2%)"
    return "large (>=2%)"


def compute_report(
    records: list[dict[str, Any]],
    gpu_hourly_usd: float = 0.45,
    seed: int = 42,
) -> dict[str, Any]:
    """Aggregate per-example evaluation records into a structured arbiter report."""
    hits = [1 if r["hit"] else 0 for r in records]
    overall = bootstrap_ci(hits, seed=seed)

    latencies = [float(r["latency_ms"]) for r in records]
    in_tokens = [int(r.get("input_tokens", 0)) for r in records]
    out_tokens = [int(r.get("output_tokens", 0)) for r in records]
    passes = [int(r.get("passes", 1)) for r in records]

    mean_lat_s = float(np.mean(latencies)) / 1000.0 if latencies else 0.0
    cost_per_1k_usd = (mean_lat_s * 1000.0 / 3600.0) * gpu_hourly_usd

    slices: dict[str, dict[str, list[int]]] = {
        "ui_type": defaultdict(list),
        "platform": defaultdict(list),
        "resolution": defaultdict(list),
        "bbox_area": defaultdict(list),
    }
    miss_dx: list[float] = []
    miss_dy: list[float] = []
    parse_failures = 0

    for r in records:
        h = 1 if r["hit"] else 0
        slices["ui_type"][str(r.get("ui_type", "unknown"))].append(h)
        slices["platform"][str(r.get("platform", "unknown"))].append(h)
        slices["resolution"][_resolution_bucket(r["img_size"])].append(h)
        slices["bbox_area"][_area_bucket(r["bbox"], r["img_size"])].append(h)
        if r.get("pred_x") is None or r.get("pred_y") is None:
            parse_failures += 1
        elif not r["hit"]:
            dx, dy, _ = normalized_error_vector(r["pred_x"], r["pred_y"], r["bbox"], r["img_size"])
            if dx is not None and dy is not None:
                miss_dx.append(dx)
                miss_dy.append(dy)

    breakdown = {
        axis: {
            k: {"n": len(v), "acc": float(np.mean(v))}
            for k, v in sorted(groups.items())
        }
        for axis, groups in slices.items()
    }

    return {
        "n": len(records),
        "accuracy": overall["mean"],
        "ci_low": overall["ci_low"],
        "ci_high": overall["ci_high"],
        "parse_failure_rate": parse_failures / max(len(records), 1),
        "efficiency": {
            "latency_median_ms": float(np.median(latencies)) if latencies else 0.0,
            "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else 0.0,
            "latency_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
            "mean_input_tokens": float(np.mean(in_tokens)) if in_tokens else 0.0,
            "mean_output_tokens": float(np.mean(out_tokens)) if out_tokens else 0.0,
            "mean_passes": float(np.mean(passes)) if passes else 0.0,
            "est_cost_per_1k_actions_usd": cost_per_1k_usd,
            "gpu_hourly_usd": gpu_hourly_usd,
        },
        "miss_bias": {
            "count": len(miss_dx),
            "mean_dx_norm": float(np.mean(miss_dx)) if miss_dx else 0.0,
            "mean_dy_norm": float(np.mean(miss_dy)) if miss_dy else 0.0,
        },
        "breakdown": breakdown,
    }
