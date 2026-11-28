"""Frozen evaluation arbiter: runs one (model, strategy) pair on a verified split."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib
import json
import random
import subprocess
import sys
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data, metrics, models

REPO = Path(__file__).resolve().parent.parent
EVALS_DIR = REPO / "runs" / "evals"


def load_strategy(spec: str):
    """Import a strategy from 'module.path:ClassName'."""
    if ":" not in spec:
        raise ValueError(f"Strategy must be 'module:ClassName', got '{spec}'")
    mod_name, cls_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    cls = getattr(mod, cls_name)
    return cls()


def _git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO, capture_output=True, text=True, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


def evaluate(
    model_id: str,
    strategy_spec: str,
    split: str,
    *,
    limit: int | None = None,
    seed: int = 42,
    device: str | None = None,
    gpu_hourly_usd: float = 0.45,
    allow_test: bool = False,
    skip_manifest_check: bool = False,
    run_id: str | None = None,
    model_instance: models.HoloModel | None = None,
) -> dict[str, Any]:
    if not skip_manifest_check:
        problems = data.verify_manifest()
        if problems:
            raise RuntimeError(f"Split manifest verification failed: {problems}")

    split_path = data.resolve_split_path(split, allow_test=allow_test)
    rows = data.load_jsonl(split_path)
    if limit is not None and limit < len(rows):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(rows)), limit))
        rows = [rows[i] for i in indices]

    strategy = load_strategy(strategy_spec)
    model = model_instance if model_instance is not None else models.load_model(model_id, device=device)

    records: list[dict[str, Any]] = []
    for row in rows:
        img_path = REPO / row["image_path"]
        with Image.open(img_path) as im:
            image = im.convert("RGB")
        t_start = dt.datetime.now(dt.timezone.utc)
        pred = strategy.predict(image, row["instruction"], model)
        hit = metrics.point_in_bbox(pred.x, pred.y, row["bbox"])
        reward = metrics.click_reward(pred.x, pred.y, row["bbox"], row["img_size"])
        records.append({
            "id": row["id"],
            "source": row["source"],
            "platform": row["platform"],
            "ui_type": row["ui_type"],
            "application": row.get("application", ""),
            "instruction": row["instruction"],
            "img_size": row["img_size"],
            "bbox": row["bbox"],
            "pred_x": pred.x,
            "pred_y": pred.y,
            "confidence": pred.confidence,
            "hit": hit,
            "reward": reward,
            "latency_ms": pred.meta.get("latency_ms", 0.0),
            "input_tokens": pred.input_tokens,
            "output_tokens": pred.output_tokens,
            "passes": pred.passes,
            "raw_output": pred.raw_output,
            "timestamp": t_start.isoformat(timespec="seconds"),
        })

    report = metrics.compute_report(records, gpu_hourly_usd=gpu_hourly_usd, seed=seed)
    stamp = run_id or f"{dt.datetime.now().strftime('%Y%m%d-%H%M%S')}_{strategy.name}_{split}"
    out_dir = EVALS_DIR / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    full_report = {
        "run_id": stamp,
        "git_sha": _git_sha(),
        "model_id": model_id,
        "strategy": strategy_spec,
        "strategy_name": strategy.name,
        "split": split,
        "limit": limit,
        "seed": seed,
        **report,
    }
    (out_dir / "report.json").write_text(json.dumps(full_report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    data.write_jsonl(out_dir / "predictions.jsonl", records)
    return full_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    parser.add_argument("--strategy", default="strategies.baseline:BaselineStrategy")
    parser.add_argument("--split", default="dev_search")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument("--gpu-hourly-usd", type=float, default=0.45)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args(argv)

    report = evaluate(
        model_id=args.model,
        strategy_spec=args.strategy,
        split=args.split,
        limit=args.limit,
        seed=args.seed,
        device=args.device,
        gpu_hourly_usd=args.gpu_hourly_usd,
        allow_test=args.allow_test,
        run_id=args.run_id,
    )
    print(json.dumps({
        "run_id": report["run_id"],
        "n": report["n"],
        "accuracy": round(report["accuracy"], 4),
        "ci_95": [round(report["ci_low"], 4), round(report["ci_high"], 4)],
        "latency_median_ms": round(report["efficiency"]["latency_median_ms"], 1),
        "cost_per_1k_usd": round(report["efficiency"]["est_cost_per_1k_actions_usd"], 4),
        "parse_failure_rate": round(report["parse_failure_rate"], 4),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
