"""LoopRes (arXiv:2611.31094v2, NUS-HPC-AI-Lab) module for pretrained Qwen3.5 backbones.

Exact paper formulation (Figure 2 & Section 3):
  - Splits pretrained backbone into:
      * Prelude: first 1/4 of layers (e.g. layers 0..5 on 24-layer Qwen3.5-0.8B) -> output `p`
      * Core:    middle 1/2 of layers (layers 6..17), looped `L` times (`L=3` -> 2x compute)
      * Coda:    last 1/4 of layers (layers 18..23)
  - Bounded Residual Window (`W = 1` optimal in paper ablations):
      Each loop attends over `{prelude} U {latest W loops}` — preventing shortcut collapse
      and keeping memory overhead constant with loop depth.
  - Joint Content + Loop-Aware Key Attention:
      alpha_s = softmax( q_loop^T k_loop_s + q_content^T RMSNorm(v_s) )
      with k_loop ~ N(0, I) and q_loop = 0 (zero-init) + identity residual mix gate at step 0.
  - Proven on Qwen3.5-2B-Base: 52.1 -> 64.1 (+12.0 pts) in post-training!
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoopResMixer(nn.Module):
    """Exact LoopRes cross-loop residual attention over prelude + bounded window W."""

    def __init__(
        self,
        hidden_size: int,
        num_loops: int = 3,
        window_size: int = 1,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if num_loops < 1:
            raise ValueError(f"num_loops must be >= 1, got {num_loops}")
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        self.hidden_size = hidden_size
        self.num_loops = num_loops
        self.window_size = window_size
        self.eps = eps

        # Exact paper initialization: k_loop ~ N(0, I), q_loop = 0!
        self.loop_keys = nn.Parameter(torch.randn(num_loops + 1, hidden_size))
        self.loop_queries = nn.Parameter(torch.zeros(num_loops, hidden_size))
        self.content_queries = nn.Parameter(torch.zeros(num_loops, hidden_size))
        # Zero-init residual gate guarantees exact identity at step 0 (zero shock to pretrained Qwen3.5!)
        self.mix_gates = nn.Parameter(torch.zeros(num_loops))

    def _rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def _select_window(self, history: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[int]]:
        """Select `{prelude (idx 0)} U {latest window_size + 1 states including current}`."""
        n = len(history)
        start = max(1, n - (self.window_size + 1))
        indices = [0] + list(range(start, n))
        # Deduplicate while preserving chronological order
        seen: set[int] = set()
        uniq_idx = [i for i in indices if not (i in seen or seen.add(i))]
        return [history[i] for i in uniq_idx], uniq_idx

    def forward(self, history: list[torch.Tensor], loop_idx: int) -> torch.Tensor:
        """Mix `{prelude} U {latest W loops + current}` via Loop-Aware + Content keys."""
        if not history:
            raise ValueError("history must contain at least one hidden state")
        current = history[-1]
        if len(history) == 1:
            return current

        window_states, src_indices = self._select_window(history)
        n_win = len(window_states)
        stacked = torch.stack(window_states, dim=0)  # [S, B, T, D]
        k_content = self._rms_norm(stacked.float())

        q_idx = min(loop_idx, self.num_loops - 1)
        scale = 1.0 / math.sqrt(self.hidden_size)

        q_c = self.content_queries[q_idx].float().view(1, 1, 1, self.hidden_size)
        content_logits = (k_content * q_c).sum(dim=-1) * scale  # [S, B, T]

        k_idx = [min(i, self.loop_keys.shape[0] - 1) for i in src_indices]
        k_l = self.loop_keys[k_idx].float()  # [S, D]
        q_l = self.loop_queries[q_idx].float()  # [D]
        loop_logits = (k_l @ q_l).view(n_win, 1, 1) * scale  # [S, 1, 1]

        attn = F.softmax(content_logits + loop_logits, dim=0).unsqueeze(-1)  # [S, B, T, 1]
        mixed = (attn * stacked.float()).sum(dim=0).to(current.dtype)
        gate = torch.tanh(self.mix_gates[q_idx]).to(current.dtype)
        return current + gate * (mixed - current)


class LoopedLayerCore(nn.Module):
    """Executes the middle core layers `num_loops` times with LoopResMixer (default L=3, W=1)."""

    def __init__(
        self,
        core_layers: nn.ModuleList | list[nn.Module],
        hidden_size: int,
        *,
        num_loops: int = 3,
        window_size: int = 1,
    ) -> None:
        super().__init__()
        self.core_layers = nn.ModuleList(core_layers)
        self.num_loops = num_loops
        self.mixer = LoopResMixer(
            hidden_size=hidden_size,
            num_loops=num_loops,
            window_size=window_size,
        )

    def forward(
        self,
        prelude_hidden: torch.Tensor,
        *,
        num_loops: int | None = None,
        layer_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run `core_layers` iteratively from `prelude_hidden` and return `(final_hidden, per_loop_outputs)`."""
        loops = self.num_loops if num_loops is None else num_loops
        kwargs = layer_kwargs or {}
        history: list[torch.Tensor] = [prelude_hidden]
        loop_outputs: list[torch.Tensor] = []

        h = prelude_hidden
        for r in range(loops):
            for layer in self.core_layers:
                out = layer(h, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
            history.append(h)
            h = self.mixer(history, loop_idx=r)
            loop_outputs.append(h)
        return h, loop_outputs
