"""Contrastive Failure-Direction Rank-1 Weight Surgery (Zero-Gradient, Zero-Latency Post-Training).

Inspired by:
  - *Language Models Can Rewrite Their Own Weights* (Fan et al., arXiv:2611.21885, Nov 2026):
    Compares internal hidden states on successful vs failed generations, identifies the linear
    direction separating failures from successes, weakens that direction directly in the weight
    matrices, and commits the edit ONLY when held-out verification accuracy strictly improves.

Application to `Holo-3.1-0.8B` GUI Grounding:
  1. Run the model on a clean calibration split (`dev_confirm` or clean training subset; NEVER test!).
  2. Collect pre-generation hidden states `h_hit` (clicks inside bbox) vs `h_miss` (wrong clicks)
     at target transformer layers (default: last 6 layers).
  3. Compute the unit failure direction `v_fail = normalize(mean(h_miss) - mean(h_hit))`.
  4. Apply exact rank-1 projection `W_new = W - alpha * (v_fail @ v_fail^T) @ W` to the layer's
     residual write-back matrices (`mlp.down_proj`, `self_attn.o_proj`, `linear_attn.out_proj`).
  5. Grid-search `alpha in (0.05, 0.10, 0.20, 0.35)` on a held-out validation slice and commit
     the edited checkpoint ONLY if accuracy strictly improves (0 ms added inference latency!).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


def compute_failure_direction(
    hit_hiddens,
    miss_hiddens,
    *,
    eps: float = 1e-8,
):
    """Compute normalized contrastive failure direction `v_fail = normalize(mu_miss - mu_hit)`.

    Args:
        hit_hiddens: Tensor of shape `(N_hit, d_model)`.
        miss_hiddens: Tensor of shape `(N_miss, d_model)`.

    Returns:
        `(v_fail [d_model], separation_norm)` where `separation_norm = ||mu_miss - mu_hit||_2`.
    """
    import torch

    if hit_hiddens.numel() == 0 or miss_hiddens.numel() == 0:
        d = hit_hiddens.shape[-1] if hit_hiddens.numel() > 0 else miss_hiddens.shape[-1]
        return torch.zeros(d, dtype=torch.float32), 0.0
    mu_hit = hit_hiddens.float().mean(dim=0)
    mu_miss = miss_hiddens.float().mean(dim=0)
    diff = mu_miss - mu_hit
    norm = float(diff.norm().item())
    if norm <= eps:
        return torch.zeros_like(diff), 0.0
    return diff / norm, norm


def apply_rank1_failure_ablation(
    weight,
    v_fail,
    *,
    alpha: float = 0.15,
):
    """Project out `alpha` fraction of `v_fail` from the output space of weight matrix `W` `(d_out, d_in)`.

    `W_new = W - alpha * outer(v_fail, v_fail^T @ W)`
    Preserves all components orthogonal to `v_fail` with zero distortion!
    """
    import torch

    if alpha <= 0.0:
        return weight.clone()
    w_f = weight.detach().float()
    v = v_fail.detach().float().to(w_f.device)
    v_norm = v.norm().clamp_min(1e-8)
    v = v / v_norm
    if w_f.shape[0] != v.shape[0]:
        raise ValueError(f"Weight output dim {w_f.shape[0]} != v_fail dim {v.shape[0]}")
    # v^T @ W -> (d_in,); outer(v, v^T @ W) -> (d_out, d_in)
    proj = torch.outer(v, torch.matmul(v, w_f))
    return (w_f - float(alpha) * proj).to(weight.dtype)


def find_residual_writeback_modules(model: Any, layer_indices: set[int] | None = None) -> list[tuple[int, str, Any]]:
    """Locate residual write-back projections (`down_proj`, `o_proj`, `out_proj`) in Qwen3.5 / Qwen-VL layers."""
    import re

    targets: list[tuple[int, str, Any]] = []
    pat = re.compile(r"\.layers\.(\d+)\.")
    for name, mod in model.named_modules():
        if not hasattr(mod, "weight") or mod.weight is None or mod.weight.ndim != 2:
            continue
        if not name.endswith(("mlp.down_proj", "self_attn.o_proj", "linear_attn.out_proj")):
            continue
        m = pat.search(name)
        if not m:
            continue
        l_idx = int(m.group(1))
        if layer_indices is not None and l_idx not in layer_indices:
            continue
        targets.append((l_idx, name, mod))
    return targets


def apply_surgery_to_model(
    model: Any,
    layer_v_fail: dict[int, Any],
    *,
    alpha: float = 0.15,
) -> int:
    """In-place rank-1 failure-direction weakening across specified layers. Returns number of edited matrices."""
    import torch

    targets = find_residual_writeback_modules(model, set(layer_v_fail.keys()))
    edited = 0
    with torch.no_grad():
        for l_idx, _, mod in targets:
            v = layer_v_fail[l_idx]
            if mod.weight.shape[0] != v.shape[0]:
                continue
            mod.weight.copy_(apply_rank1_failure_ablation(mod.weight, v, alpha=alpha))
            edited += 1
    return edited


def save_surgery_report(out_path: Path, report: dict[str, Any]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
