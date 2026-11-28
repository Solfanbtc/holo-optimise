"""Model Soup: linear weight merging of SFT, GRPO and base checkpoints to prevent text regression."""

from __future__ import annotations

import argparse
from pathlib import Path


def merge_soup(
    model_paths: list[Path],
    weights: list[float],
    out_dir: Path,
) -> Path:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if len(model_paths) != len(weights) or not model_paths:
        raise ValueError("model_paths and weights must have identical non-empty length")
    total_w = sum(weights)
    norm_w = [w / total_w for w in weights]

    base = AutoModelForImageTextToText.from_pretrained(str(model_paths[0]), dtype=torch.bfloat16)
    soup_state = {k: v.float() * norm_w[0] for k, v in base.state_dict().items()}

    for path, w in zip(model_paths[1:], norm_w[1:]):
        other = AutoModelForImageTextToText.from_pretrained(str(path), dtype=torch.bfloat16)
        other_state = other.state_dict()
        for k in soup_state:
            soup_state[k] += other_state[k].float() * w
        del other, other_state

    base.load_state_dict({k: v.to(torch.bfloat16) for k, v in soup_state.items()})
    out_dir.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(out_dir)
    processor = AutoProcessor.from_pretrained(str(model_paths[0]))
    processor.save_pretrained(out_dir)
    print(f"[soup] Merged {len(model_paths)} models with weights {[round(w, 3) for w in norm_w]} -> {out_dir}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", type=Path, required=True)
    parser.add_argument("--weights", nargs="+", type=float, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    merge_soup(args.models, args.weights, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
