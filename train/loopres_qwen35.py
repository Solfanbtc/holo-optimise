"""LoopRes (arXiv:2611.31094, NUS-HPC-AI-Lab) module for pretrained Qwen3.5 backbones.

Unlocks iterative depth scaling in ALREADY-pretrained LLMs/VLMs during post-training
without adding heavy new layer weights:
  1. Repeat core transformer/DeltaNet blocks (`start_layer..end_layer`) `num_loops` times
     (e.g., turning 24-layer Holo-3.1-0.8B into effective 40-layer depth at 2 loops).
  2. Loop-Aware Keys (`loop_keys[r]`): trainable per-iteration structural keys added to
     RMS-normalized loop states so cross-loop residual attention distinguishes Pass 1
     (coarse scene layout) from Pass 2 (fine micro-icon disambiguation).
  3. Residual Window (`window_size=W`): each loop attends ONLY to the most recent W
     loop states, preventing shortcut collapse back to loop 0 and forcing genuine
     iterative refinement.
  4. Exact Identity Init (`mix_gate = 0`): at initialization, loop r=0 is bit-for-bit
     identical to the base pretrained model so post-training starts with zero shock.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoopResMixer(nn.Module):
    """Cross-loop residual attention over a bounded window with learnable loop-aware keys."""

    def __init__(
        self,
        hidden_size: int,
        num_loops: int = 2,
        window_size: int = 2,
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

        # Learnable per-iteration structural keys & queries (tiny: 2 * num_loops * hidden_size params!)
        self.loop_keys = nn.Parameter(torch.randn(num_loops + 1, hidden_size) * 0.02)
        self.loop_queries = nn.Parameter(torch.randn(num_loops, hidden_size) * 0.02)
        # Zero-initialized scalar gate per loop -> exact identity at step 0!
        self.mix_gates = nn.Parameter(torch.zeros(num_loops))

    def _rms_norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, history: list[torch.Tensor], loop_idx: int) -> torch.Tensor:
        """Combine recent `window_size` hidden states from `history` for iteration `loop_idx`.

        `history` contains `[h_entry, h_loop_0, ..., h_loop_{loop_idx}]`.
        """
        if not history:
            raise ValueError("history must contain at least one hidden state")
        current = history[-1]
        if len(history) == 1 or self.window_size == 1:
            return current

        # Restrict attention strictly to the most recent `window_size` states (Residual Window W).
        start = max(0, len(history) - self.window_size)
        window_states = history[start:]
        n_win = len(window_states)

        stacked = torch.stack(window_states, dim=0)  # [W, B, T, D]
        normed = self._rms_norm(stacked.float())

        key_indices = [min(start + j, self.loop_keys.shape[0] - 1) for j in range(n_win)]
        keys = normed + self.loop_keys[key_indices].float().view(n_win, 1, 1, self.hidden_size)

        q_idx = min(loop_idx, self.loop_queries.shape[0] - 1)
        q = self.loop_queries[q_idx].float().view(1, 1, 1, self.hidden_size)
        logits = (keys * q).sum(dim=-1) / math.sqrt(self.hidden_size)  # [W, B, T]
        attn = F.softmax(logits, dim=0).unsqueeze(-1)  # [W, B, T, 1]

        mixed = (attn * stacked.float()).sum(dim=0).to(current.dtype)
        gate = torch.tanh(self.mix_gates[q_idx]).to(current.dtype)
        return current + gate * (mixed - current)


class LoopedLayerCore(nn.Module):
    """Executes a contiguous slice of decoder layers `num_loops` times with LoopResMixer."""

    def __init__(
        self,
        core_layers: nn.ModuleList | list[nn.Module],
        hidden_size: int,
        *,
        num_loops: int = 2,
        window_size: int = 2,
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
        hidden_states: torch.Tensor,
        *,
        num_loops: int | None = None,
        layer_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run `core_layers` iteratively and return `(final_hidden, per_loop_outputs)`."""
        loops = self.num_loops if num_loops is None else num_loops
        kwargs = layer_kwargs or {}
        history: list[torch.Tensor] = [hidden_states]
        loop_outputs: list[torch.Tensor] = []

        h = hidden_states
        for r in range(loops):
            for layer in self.core_layers:
                out = layer(h, **kwargs)
                h = out[0] if isinstance(out, tuple) else out
            history.append(h)
            h = self.mixer(history, loop_idx=r)
            loop_outputs.append(h)
        return h, loop_outputs
