"""Latency & throughput benchmark for Holo-3.1-0.8B across resolution & kernel settings.

Measures exact P50 / P90 latency (ms/click), clicks/sec, input/output tokens, and GPU VRAM
on dev_confirm screenshots so we can report honest speed vs accuracy Pareto points.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from harness import data, models
from strategies.adaptive_zoom import _downscale
from strategies.baseline import SYSTEM_PROMPT

REPO = Path(__file__).resolve().parent.parent


def bench_resolution(
    model: models.BaseHoloModel,
    rows: list[dict],
    max_edge: int,
    warmup: int = 3,
) -> dict:
    latencies: list[float] = []
    in_toks: list[int] = []
    out_toks: list[int] = []
    hits = 0

    for i, row in enumerate(rows):
        with Image.open(REPO / row["image_path"]) as im:
            raw = im.convert("RGB")
            orig_w, orig_h = raw.size
            img = _downscale(raw, max_edge) if max_edge > 0 else raw

        t0 = time.perf_counter()
        out = model.generate(
            image=img,
            user_prompt=f"Locate the UI element for: {row['instruction']}",
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        px, py = models.parse_coordinates(out.text, orig_w, orig_h)
        if i >= warmup:
            latencies.append(dt_ms)
            in_toks.append(out.input_tokens)
            out_toks.append(out.output_tokens)
            x1, y1, x2, y2 = row["bbox"]
            if px is not None and py is not None and x1 <= px <= x2 and y1 <= py <= y2:
                hits += 1

    n_eval = max(len(latencies), 1)
    p50 = float(np.percentile(latencies, 50)) if latencies else 0.0
    p90 = float(np.percentile(latencies, 90)) if latencies else 0.0
    mean_ms = float(np.mean(latencies)) if latencies else 0.0
    return {
        "max_edge": max_edge,
        "n_eval": len(latencies),
        "accuracy": round(hits / n_eval, 4),
        "p50_ms": round(p50, 1),
        "p90_ms": round(p90, 1),
        "mean_ms": round(mean_ms, 1),
        "clicks_per_sec": round(1000.0 / max(mean_ms, 1e-3), 2),
        "mean_input_tokens": round(float(np.mean(in_toks)), 1) if in_toks else 0.0,
        "mean_output_tokens": round(float(np.mean(out_toks)), 1) if out_toks else 0.0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    parser.add_argument("--split", default="dev_confirm")
    parser.add_argument("--limit", type=int, default=33)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--edges", default="1920,1536,1280,1024")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    split_path = REPO / "data" / "splits" / f"{args.split}.jsonl"
    rows = data.load_jsonl(split_path)[: args.limit]
    model = models.load_model(args.model)
    edges = [int(e.strip()) for e in args.edges.split(",") if e.strip()]

    results = []
    for edge in edges:
        res = bench_resolution(model, rows, max_edge=edge, warmup=args.warmup)
        results.append(res)
        print(
            f"[latency] max_edge={edge:4d} acc={res['accuracy']:.4f} "
            f"p50={res['p50_ms']:6.1f}ms p90={res['p90_ms']:6.1f}ms "
            f"cps={res['clicks_per_sec']:.2f} in_tok={res['mean_input_tokens']:.0f}",
            flush=True,
        )

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"model": args.model, "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
