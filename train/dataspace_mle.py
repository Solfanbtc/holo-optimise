"""CMU Data-Space Specialist MLE Replay (arXiv:2611.33102) for Holo-3.1-0.8B.

Paper finding (Sheng et al., CMU/UIUC/Harvard, Nov 2026):
  Fitting a base model via maximum likelihood (MLE) on archived final rollouts from
  multiple specialist policies (without reward filtering) recovers online RL performance
  within <1 percentage point AND achieves a better multi-domain trade-off than merging
  the specialists in weight space!

Pipeline:
  1. `sample`: Generate batched rollouts from each specialist on its strongest domain
     (e.g., Holo4-27B on OS-Atlas/ShowUI, UI-Venus-2-9B on dense icons, Base 0.8B on
     dev_search replay) in either 1-pass or multi-pass zoom mode.
  2. `merge-pools`: Combine specialist rollout JSONLs with balanced per-specialist quotas
     into a single shuffled Data-Space MLE training pool (zero test contamination).
  3. `train`: Fit a fresh Holo-3.1-0.8B DeltaNet+PatchMerger LoRA via GUI-SD 10:3:1
     weighted MLE + 35% surrogate 2x zoom crops + mild KL anti-forgetting anchor.
"""

from __future__ import annotations

import argparse
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from harness import data, models
from harness.eval_fast import _batched_generate, _load_rgb
from train.zoom_writeback import collect_writeback_trajectories, train_writeback

REPO = Path(__file__).resolve().parent.parent


def parse_pool_spec(spec: str) -> tuple[str, Path, int | None]:
    """Parse `name=path[:quota]` into `(specialist_name, Path, optional_quota)`."""
    if "=" not in spec:
        raise ValueError(f"Pool spec must be name=path[:quota], got: {spec!r}")
    name, rest = spec.split("=", 1)
    name = name.strip()
    if ":" in rest:
        path_s, quota_s = rest.rsplit(":", 1)
        if quota_s.isdigit():
            return name, Path(path_s), int(quota_s)
    return name, Path(rest), None


def merge_specialist_pools(
    pool_specs: list[str],
    out_jsonl: Path,
    *,
    seed: int = 42,
) -> dict[str, int]:
    """Combine multiple specialist rollout JSONLs with balanced quotas into one MLE pool."""
    rng = random.Random(seed)
    combined: list[dict[str, Any]] = []
    counts: dict[str, int] = {}

    for spec in pool_specs:
        name, path, quota = parse_pool_spec(spec)
        rows = data.load_jsonl(path)
        valid = [r for r in rows if r.get("deep_xy") and r.get("deep_norm") and r.get("image_path")]
        rng.shuffle(valid)
        if quota is not None and quota < len(valid):
            valid = valid[:quota]
        for r in valid:
            rec = dict(r)
            rec["specialist"] = name
            combined.append(rec)
        counts[name] = len(valid)

    rng.shuffle(combined)
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    data.write_jsonl(out_jsonl, combined)
    print(f"[dataspace_mle] Merged {len(combined)} rollouts -> {out_jsonl} ({counts})", flush=True)
    return counts


def sample_specialist_rollouts(
    model_id: str,
    input_jsonl: Path,
    out_jsonl: Path,
    *,
    specialist_name: str,
    use_zoom: bool = True,
    batch_size: int = 8,
    limit: int | None = None,
    seed: int = 42,
) -> Path:
    """Sample final rollouts from a specialist checkpoint (either 3-pass zoom or fast 1-pass)."""
    if use_zoom:
        out = collect_writeback_trajectories(
            input_jsonl=input_jsonl,
            out_jsonl=out_jsonl,
            model_id=model_id,
            batch_size=batch_size,
            limit=limit,
            verify=False,
            seed=seed,
        )
        rows = data.load_jsonl(out)
        for r in rows:
            r["specialist"] = specialist_name
        data.write_jsonl(out, rows)
        return out

    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = data.load_jsonl(input_jsonl)
    if limit is not None and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype, device_map="auto" if device == "cuda" else None
    )
    model.eval()

    rollouts: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            paths = [
                Path(r["image_path"]) if Path(r["image_path"]).is_absolute() else REPO / r["image_path"]
                for r in batch_rows
            ]
            images = list(pool.map(_load_rgb, paths))
            instrs = [r["instruction"] for r in batch_rows]
            texts, lps, _, _, _ = _batched_generate(model, processor, images, instrs, device)
            for i, row in enumerate(batch_rows):
                w, h = images[i].size
                px, py = models.parse_coordinates(texts[i], w, h)
                if px is None or py is None:
                    continue
                nx = max(0, min(1000, int(round(1000.0 * px / max(w, 1)))))
                ny = max(0, min(1000, int(round(1000.0 * py / max(h, 1)))))
                rollouts.append({
                    "id": row.get("id", f"{specialist_name}_{start + i}"),
                    "specialist": specialist_name,
                    "image_path": row["image_path"],
                    "instruction": row["instruction"],
                    "img_size": [w, h],
                    "p1_xy": [round(px, 1), round(py, 1)],
                    "deep_xy": [round(px, 1), round(py, 1)],
                    "deep_norm": [nx, ny],
                    "zoom_shift_diag": 0.0,
                    "passes": 1,
                    "p1_lp": round(lps[i], 4),
                    "deep_lp": round(lps[i], 4),
                })

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    data.write_jsonl(out_jsonl, rollouts)
    print(f"[dataspace_mle] Sampled {len(rollouts)} 1-pass rollouts ({specialist_name}) -> {out_jsonl}", flush=True)
    return out_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("sample", help="Sample specialist rollouts in data space")
    ps.add_argument("--model", required=True)
    ps.add_argument("--specialist", required=True)
    ps.add_argument("--input-jsonl", type=Path, required=True)
    ps.add_argument("--out-jsonl", type=Path, required=True)
    ps.add_argument("--one-pass", action="store_true")
    ps.add_argument("--batch-size", type=int, default=8)
    ps.add_argument("--limit", type=int, default=None)
    ps.add_argument("--seed", type=int, default=42)

    pm = sub.add_parser("merge-pools", help="Merge multiple specialist rollout pools with quotas")
    pm.add_argument("--pools", nargs="+", required=True, help="Specs of the form name=path[:quota]")
    pm.add_argument("--out-jsonl", type=Path, required=True)
    pm.add_argument("--seed", type=int, default=42)

    pt = sub.add_parser("train", help="Fit base 0.8B via GUI-SD weighted MLE on merged data-space pool")
    pt.add_argument("--pool-jsonl", type=Path, required=True)
    pt.add_argument("--out-dir", type=Path, required=True)
    pt.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    pt.add_argument("--max-steps", type=int, default=500)
    pt.add_argument("--grad-accum", type=int, default=8)
    pt.add_argument("--lr", type=float, default=1.2e-5)
    pt.add_argument("--kl-beta", type=float, default=0.025)
    pt.add_argument("--surrogate-crop-prob", type=float, default=0.35)
    pt.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.cmd == "sample":
        sample_specialist_rollouts(
            model_id=args.model,
            input_jsonl=args.input_jsonl,
            out_jsonl=args.out_jsonl,
            specialist_name=args.specialist,
            use_zoom=not args.one_pass,
            batch_size=args.batch_size,
            limit=args.limit,
            seed=args.seed,
        )
    elif args.cmd == "merge-pools":
        merge_specialist_pools(args.pools, args.out_jsonl, seed=args.seed)
    else:
        train_writeback(
            trajs_jsonl=args.pool_jsonl,
            out_dir=args.out_dir,
            model_id=args.model,
            max_steps=args.max_steps,
            grad_accum=args.grad_accum,
            lr=args.lr,
            kl_beta=args.kl_beta,
            surrogate_crop_prob=args.surrogate_crop_prob,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
