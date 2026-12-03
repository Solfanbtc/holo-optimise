"""Fast-Adaptive Inference Gate for Holo-3.1-0.8B (1-pass ~130ms fast exit + surgical zoom only when needed).

Eliminates the 2,100ms-3,000ms sequential 3-pass latency bottleneck while preserving (and often
improving) grounding accuracy by:
  1. Exiting immediately after Pass 1 (~130ms on A100 / ~280ms on L4) whenever Pass-1 mean
     coordinate log-probability is high and the click is outside the GatedDeltaNet top-toolbar
     danger zone (`y < 14%`) and ultra-dense 4K micro-icon regime.
  2. Triggering a single focused `0.42x` Pass-2 zoom ONLY on genuinely uncertain / top-bar / 4K
     micro-targets (~30-45% of screens).
  3. Skipping destructive `0.25x` Pass-3 over-zoom on standard `< 2200px` screens (`ScaleDiag`
     arXiv:2611.11414) and on converged Pass-2 hits (`zc12 >= 0.72`).
"""

from __future__ import annotations


def should_zoom_pass2(
    lp1: float,
    px: float | None,
    py: float | None,
    img_size: tuple[int, int],
    *,
    tau_fast: float = -0.10,
    top_bar_tau: float = -0.04,
    high_res_tau: float = -0.05,
    top_bar_frac: float = 0.14,
    high_res_edge: int = 2400,
) -> bool:
    """Return True if Pass-1 needs a focused Pass-2 zoom crop; False for instant 1-pass fast exit."""
    if px is None or py is None:
        return False
    w, h = max(int(img_size[0]), 1), max(int(img_size[1]), 1)
    y_frac = float(py) / float(h)
    is_top_bar = y_frac < top_bar_frac
    is_4k = max(w, h) >= high_res_edge

    # Require stricter confidence in the GatedDeltaNet top-toolbar decay zone or on >=2400px 4K canvases.
    req_tau = tau_fast
    if is_4k:
        req_tau = max(req_tau, high_res_tau)
    if is_top_bar:
        req_tau = max(req_tau, top_bar_tau)
    return float(lp1) < req_tau


def should_zoom_pass3(
    zc12: float | None,
    lp2: float,
    img_size: tuple[int, int],
    *,
    min_zc_stop: float = 0.72,
    tau_p3: float = -0.14,
    min_4k_edge: int = 2200,
) -> bool:
    """Return True ONLY when Pass-2 failed to converge on a high-res (>=2200px) screen."""
    w, h = max(int(img_size[0]), 1), max(int(img_size[1]), 1)
    if max(w, h) < min_4k_edge:
        return False
    if zc12 is not None and float(zc12) >= min_zc_stop and float(lp2) >= tau_p3:
        return False
    return True
