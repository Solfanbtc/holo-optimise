"""Coordinate-Free Spatial Action Head (MSRA GUI-Actor + Ant Group V2P Fitts' Law & Background Suppression).

References:
  - GUI-Actor (MSRA Beijing, NeurIPS 2025, arXiv:2506.03143):
    Direct cross-attention from a learned `<ACTOR>` query over 2D ViT visual patch tokens,
    removing the brittle text-digit serialization bottleneck on 4K micro-icons.
  - V2P (Zhejiang Univ. & Ant Group inclusionAI, arXiv:2508.13634, Jan 2026):
    1. Background Suppression: explicitly penalizes visual attention mass outside the target bbox.
    2. Fitts' Law 2D Gaussian Center Peaking: supervises a smooth 2D Gaussian distribution peaked
       at the target center so predicted clicks land dead-center rather than on button edges.

Designed as a lightweight (~2M params) plug-in spatial head on top of Holo-3.1-0.8B's
merged visual patch embeddings `(N_patches, d_model)` and instruction hidden state `(d_model,)`.
"""

from __future__ import annotations

import math


def build_v2p_fitts_target(
    grid_h: int,
    grid_w: int,
    bbox_norm: tuple[float, float, float, float],
    *,
    min_sigma: float = 0.75,
):
    """Build Fitts' Law 2D Gaussian target distribution + foreground mask over `(grid_h, grid_w)` patches.

    `bbox_norm = (x1, y1, x2, y2)` in `[0, 1]` screen coordinates.
    Returns `(target_prob [H*W], fg_mask [H*W])` as float32 tensors.
    """
    import torch

    x1, y1, x2, y2 = [max(0.0, min(1.0, float(v))) for v in bbox_norm]
    cx = 0.5 * (x1 + x2) * grid_w
    cy = 0.5 * (y1 + y2) * grid_h
    sx = max(min_sigma, 0.35 * max((x2 - x1) * grid_w, 1e-3))
    sy = max(min_sigma, 0.35 * max((y2 - y1) * grid_h, 1e-3))

    ys = torch.arange(grid_h, dtype=torch.float32) + 0.5
    xs = torch.arange(grid_w, dtype=torch.float32) + 0.5
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")

    gauss = torch.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    target_prob = (gauss / gauss.sum().clamp_min(1e-8)).reshape(-1)

    # Foreground mask = patches overlapping the bbox (plus nearest patch guaranteed active for micro-icons!)
    in_x = (xx >= x1 * grid_w) & (xx <= x2 * grid_w)
    in_y = (yy >= y1 * grid_h) & (yy <= y2 * grid_h)
    fg = (in_x & in_y).float()
    if float(fg.sum().item()) == 0.0:
        nearest_idx = int(torch.argmax(target_prob).item())
        fg_flat = torch.zeros(grid_h * grid_w, dtype=torch.float32)
        fg_flat[nearest_idx] = 1.0
    else:
        fg_flat = fg.reshape(-1)
    return target_prob, fg_flat


def v2p_grounding_loss(
    patch_logits,
    grid_h: int,
    grid_w: int,
    bbox_norm: tuple[float, float, float, float],
    *,
    bg_suppress_weight: float = 0.50,
    min_sigma: float = 0.75,
):
    """Combined Ant Group V2P loss: KL to Fitts' Law 2D Gaussian + Background Attention Suppression."""
    import torch
    import torch.nn.functional as F

    device = patch_logits.device
    target_prob, fg_mask = build_v2p_fitts_target(grid_h, grid_w, bbox_norm, min_sigma=min_sigma)
    target_prob = target_prob.to(device)
    fg_mask = fg_mask.to(device)

    log_p = F.log_softmax(patch_logits.float(), dim=-1)
    probs = log_p.exp()

    # 1. Center Peaking (Fitts' Law KL divergence: D_KL(target_gaussian || predicted_attn))
    center_loss = F.kl_div(log_p, target_prob, reduction="sum")

    # 2. Background Suppression (V2P): penalize attention mass outside foreground + Fitts' shoulder (target_prob < 0.01)
    far_bg_mask = ((1.0 - fg_mask) * (target_prob < 0.01).float()).clamp(0.0, 1.0)
    bg_mass = (probs * far_bg_mask).sum()
    bg_loss = -torch.log((1.0 - bg_mass).clamp_min(1e-6))

    total = center_loss + bg_suppress_weight * bg_loss
    return total, float(center_loss.item()), float(bg_mass.item())


class GUIActorAttentionHead:
    """Factory wrapper building a lightweight PyTorch `<ACTOR>` spatial cross-attention head."""

    @staticmethod
    def build(d_model: int = 1024, d_proj: int = 256):
        import torch
        import torch.nn as nn

        class _ActorHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.q_norm = nn.LayerNorm(d_model)
                self.k_norm = nn.LayerNorm(d_model)
                self.q_proj = nn.Linear(d_model, d_proj, bias=False)
                self.k_proj = nn.Linear(d_model, d_proj, bias=False)
                self.actor_bias = nn.Parameter(torch.zeros(d_proj))
                self.scale = 1.0 / math.sqrt(float(d_proj))

            def forward(self, actor_hidden, patch_hidden):
                # actor_hidden: (d_model,) or (B, d_model); patch_hidden: (N_patches, d_model) or (B, N, d_model)
                q = self.q_proj(self.q_norm(actor_hidden.float())) + self.actor_bias
                k = self.k_proj(self.k_norm(patch_hidden.float()))
                if q.dim() == 1:
                    return torch.matmul(k, q) * self.scale
                return torch.einsum("bnd,bd->bn", k, q) * self.scale

            def topk_regions(self, patch_logits, grid_h: int, grid_w: int, img_w: int, img_h: int, k: int = 2):
                """Extract Top-K spatially non-overlapping candidate pixel centers from the 2D heatmap."""
                probs = torch.softmax(patch_logits.float(), dim=-1).detach().cpu()
                order = torch.argsort(probs, descending=True).tolist()
                chosen: list[tuple[tuple[float, float], float]] = []
                min_dist = 0.08 * math.hypot(img_w, img_h)
                for idx in order:
                    r, c = divmod(int(idx), grid_w)
                    px = ((c + 0.5) / max(grid_w, 1)) * img_w
                    py = ((r + 0.5) / max(grid_h, 1)) * img_h
                    if all(math.hypot(px - ox, py - oy) >= min_dist for (ox, oy), _ in chosen):
                        chosen.append(((px, py), float(probs[idx].item())))
                        if len(chosen) >= k:
                            break
                return chosen

        return _ActorHead()
