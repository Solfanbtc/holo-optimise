"""Anatomical Block-Wise TIES-Merging for Qwen3.5 / Holo-3.1-0.8B checkpoints.

Instead of a single uniform soup ratio across all 880M parameters, partitions Qwen3.5
tensors into 5 functional blocks:
  - vision_vit    : visual.blocks.*, patch_embed.*  (low-level pixel/icon encoder)
  - vision_merger : visual.merger.*                 (2x2 PatchMerger spatial projector)
  - llm_early     : layers 0..11                    (early GatedDeltaNet visual-text fusion)
  - llm_late      : layers 12..23                   (late coordinate reasoning & precision)
  - lm_head       : embed_tokens, lm_head, norm     (coordinate digit output distribution)

Applies TIES-Merging (Trim small noisy deltas -> Elect majority sign -> Disjoint weighted
merge) per block relative to the base checkpoint, eliminating destructive interference
between UI-Venus-2-9B distillation, Holo4-27B GUI-SD distillation, RLOO-GRPO, and
Zoom Write-Back models.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

BLOCKS = ("vision_vit", "vision_merger", "llm_early", "llm_late", "lm_head")
_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def classify_param_block(name: str, split_layer: int = 12) -> str:
    """Map a Qwen3.5 parameter name to one of the 5 anatomical functional blocks."""
    low = name.lower()
    if "visual" in low:
        if "merger" in low:
            return "vision_merger"
        return "vision_vit"
    m = _LAYER_RE.search(low)
    if m is not None:
        layer_idx = int(m.group(1))
        return "llm_early" if layer_idx < split_layer else "llm_late"
    return "lm_head"


def ties_merge_deltas(
    deltas: list[Any],
    weights: list[float],
    *,
    density: float = 0.5,
) -> Any:
    """Compute TIES-merged task vector from a list of float32 delta tensors.

    1. Trim: keep top-`density` fraction by magnitude per model delta.
    2. Elect Sign: sign of the weighted sum of trimmed deltas.
    3. Disjoint Merge: weighted mean over deltas agreeing with the elected sign.
    """
    import torch

    if not deltas or len(deltas) != len(weights):
        raise ValueError("deltas and weights must be non-empty and equal length")

    trimmed: list[torch.Tensor] = []
    for d, w in zip(deltas, weights):
        t = d.float()
        if w <= 0.0:
            trimmed.append(torch.zeros_like(t))
            continue
        if 0.0 < density < 1.0 and t.numel() > 16:
            flat = t.abs().reshape(-1)
            k = max(1, int(round((1.0 - density) * flat.numel())))
            if k < flat.numel():
                thresh = torch.kthvalue(flat, k).values
                t = torch.where(t.abs() >= thresh, t, torch.zeros_like(t))
        trimmed.append(t)

    weighted_sum = torch.zeros_like(trimmed[0])
    for t, w in zip(trimmed, weights):
        if w > 0.0:
            weighted_sum.add_(t, alpha=float(w))
    elected_sign = torch.sign(weighted_sum)

    num = torch.zeros_like(weighted_sum)
    den = torch.zeros_like(weighted_sum)
    for t, w in zip(trimmed, weights):
        if w <= 0.0:
            continue
        agree = (torch.sign(t) == elected_sign) & (t != 0)
        num.add_(torch.where(agree, t * float(w), torch.zeros_like(t)))
        den.add_(agree.float() * float(w))

    merged_delta = torch.where(den > 0, num / den.clamp_min(1e-8), torch.zeros_like(num))
    return merged_delta


def default_block_weights(n_models: int) -> dict[str, list[float]]:
    """Default anatomical prior when merging distilled + RL checkpoints."""
    uniform = [1.0 / max(n_models, 1)] * n_models
    return {b: list(uniform) for b in BLOCKS}


def is_qk_projection(name: str) -> bool:
    """Detect attention Q/K projection tensors for H Company's Holo4 QK-Restore trick."""
    low = name.lower()
    return any(tok in low for tok in ("q_proj", "k_proj", "qkv", ".q.", ".k."))


def merge_blockwise_ties(
    base_model_id: str,
    candidate_models: list[str],
    out_dir: Path,
    *,
    block_weights: dict[str, list[float]] | None = None,
    block_scales: dict[str, float] | None = None,
    density: float = 0.5,
    mode: str = "ties",
    qk_restore: float = 0.0,
) -> Path:
    """Merge `candidate_models` onto `base_model_id` using per-block TIES or linear task arithmetic."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not candidate_models:
        raise ValueError("Provide at least one candidate model to merge")
    bw = block_weights or default_block_weights(len(candidate_models))
    bs = block_scales or {b: 1.0 for b in BLOCKS}

    print(f"[evolve_merge] Loading base anchor: {base_model_id}", flush=True)
    processor = AutoProcessor.from_pretrained(base_model_id)
    base_model = AutoModelForImageTextToText.from_pretrained(base_model_id, dtype=torch.bfloat16, device_map="cpu")
    base_sd = {k: v.detach().clone() for k, v in base_model.state_dict().items()}

    cand_sds: list[dict[str, torch.Tensor]] = []
    for path in candidate_models:
        print(f"[evolve_merge] Loading candidate: {path}", flush=True)
        m = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cpu")
        cand_sds.append({k: v.detach().clone() for k, v in m.state_dict().items()})
        del m

    block_counts: dict[str, int] = {b: 0 for b in BLOCKS}
    merged_sd: dict[str, torch.Tensor] = {}

    for name, base_t in base_sd.items():
        if not base_t.is_floating_point():
            merged_sd[name] = base_t
            continue
        block = classify_param_block(name)
        block_counts[block] += 1
        weights = bw.get(block, [1.0 / len(cand_sds)] * len(cand_sds))
        scale = float(bs.get(block, 1.0))

        deltas = [sd[name].float() - base_t.float() for sd in cand_sds if name in sd and sd[name].shape == base_t.shape]
        if len(deltas) != len(weights):
            merged_sd[name] = base_t
            continue

        if mode == "ties":
            delta = ties_merge_deltas(deltas, weights, density=density)
        elif mode == "linear":
            w_sum = sum(weights)
            delta = torch.zeros_like(base_t, dtype=torch.float32)
            for d, w in zip(deltas, weights):
                if w > 0.0:
                    delta.add_(d, alpha=float(w) / max(w_sum, 1e-8))
        else:
            raise ValueError(f"Unknown merge mode: {mode!r}")

        # H Company Holo4 QK-Restore: damp delta on Q/K projections to preserve base 4K routing!
        eff_scale = scale * (1.0 - max(0.0, min(1.0, qk_restore))) if (qk_restore > 0.0 and is_qk_projection(name)) else scale
        merged_sd[name] = (base_t.float() + eff_scale * delta).to(base_t.dtype)

    base_model.load_state_dict(merged_sd, strict=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    meta = {
        "base_model": base_model_id,
        "candidates": candidate_models,
        "mode": mode,
        "density": density,
        "block_weights": bw,
        "block_scales": bs,
        "block_tensor_counts": block_counts,
    }
    (out_dir / "merge_recipe.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"[evolve_merge] Saved {mode} block-wise merged model -> {out_dir} ({block_counts})", flush=True)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Hcompany/Holo-3.1-0.8B")
    parser.add_argument("--models", nargs="+", required=True, help="Candidate model directories to merge")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", "--method", dest="mode", choices=["ties", "linear"], default="ties")
    parser.add_argument("--weights", nargs="+", type=float, default=None, help="Optional per-model weights applied across blocks")
    parser.add_argument("--density", type=float, default=0.55)
    parser.add_argument("--qk-restore", type=float, default=0.0, help="H Company Holo4 QK-Restore factor in [0,1] (1.0=exact base Q/K)")
    parser.add_argument("--recipe-json", type=Path, default=None, help="Optional JSON with block_weights & block_scales")
    args = parser.parse_args(argv)

    bw = None
    bs = None
    if args.recipe_json is not None:
        cfg = json.loads(args.recipe_json.read_text(encoding="utf-8"))
        bw = cfg.get("block_weights")
        bs = cfg.get("block_scales")
    elif args.weights is not None:
        w_sum = sum(args.weights) or 1.0
        norm_w = [w / w_sum for w in args.weights]
        bw = {blk: norm_w for blk in BLOCK_NAMES}

    merge_blockwise_ties(
        base_model_id=args.base,
        candidate_models=args.models,
        out_dir=args.out_dir,
        block_weights=bw,
        block_scales=bs,
        density=args.density,
        mode=args.mode,
        qk_restore=args.qk_restore,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
