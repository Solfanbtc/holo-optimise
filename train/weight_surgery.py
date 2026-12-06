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


def run_self_validating_surgery(
    *,
    model_id: str,
    calib_jsonl: Path,
    out_dir: Path,
    last_k_layers: int = 6,
    alphas: tuple[float, ...] = (0.05, 0.10, 0.18),
    calib_frac: float = 0.60,
    max_samples: int = 380,
    max_edge: int = 1280,
) -> dict[str, Any]:
    """End-to-end Self-Validating Rank-1 Failure-Direction Surgery (arXiv:2611.21885).

    Strictly splits `calib_jsonl` (e.g. `dev_confirm`, NEVER test!) into disjoint calibration and
    validation halves. Commits edited weights to `out_dir` ONLY if held-out validation accuracy
    strictly improves over baseline `alpha=0.0` (0 ms added inference latency!).
    """
    import copy
    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from harness import data, metrics, models
    from strategies.adaptive_zoom import _downscale
    from strategies.baseline import SYSTEM_PROMPT

    rows = data.load_jsonl(calib_jsonl)[:max_samples]
    split_idx = max(20, int(round(len(rows) * calib_frac)))
    calib_rows = rows[:split_idx]
    val_rows = rows[split_idx:]
    if len(calib_rows) < 10 or len(val_rows) < 10:
        raise ValueError(f"Need >= 20 rows in {calib_jsonl}, got {len(rows)}")

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device == "mps":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype, device_map="auto" if device == "cuda" else None, attn_implementation="sdpa", use_kernels=False
    )
    if device == "mps":
        model = model.to(device)
    model.eval()

    n_layers = int(
        getattr(getattr(model.config, "text_config", model.config), "num_hidden_layers", 24)
    )
    target_layers = list(range(max(0, n_layers - last_k_layers), n_layers))

    def _prep(row: dict[str, Any]):
        p = Path(row["image_path"])
        if not p.exists():
            p = data.REPO / p
        with Image.open(p) as im:
            raw = im.convert("RGB")
        ow, oh = raw.size
        im_in = _downscale(raw, max_edge)
        msgs = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im_in},
                    {"type": "text", "text": f"Locate the UI element for: {row['instruction']}"},
                ],
            },
        ]
        try:
            inp = processor.apply_chat_template(
                msgs, enable_thinking=False, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
        except TypeError:
            inp = processor.apply_chat_template(
                msgs, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
        inp = {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}
        return inp, ow, oh

    # 1. Collect contrastive hit vs miss hidden states on calibration slice
    hits_by_l: dict[int, list[Any]] = {l: [] for l in target_layers}
    miss_by_l: dict[int, list[Any]] = {l: [] for l in target_layers}
    for row in calib_rows:
        inp, ow, oh = _prep(row)
        plen = int(inp["input_ids"].shape[-1])
        with torch.inference_mode():
            out_h = model(**inp, output_hidden_states=True, use_cache=False)
            gen = model.generate(**inp, max_new_tokens=18, do_sample=False)
        txt = processor.decode(gen[0, plen:], skip_special_tokens=True).strip()
        px, py = models.parse_coordinates(txt, ow, oh)
        ok = px is not None and py is not None and metrics.point_in_bbox(px, py, row["bbox"])
        hs = out_h.hidden_states
        for l_idx in target_layers:
            # hidden_states[l_idx + 1] is the output of transformer block l_idx
            vec = hs[l_idx + 1][0, -1].detach().float().cpu()
            (hits_by_l[l_idx] if ok else miss_by_l[l_idx]).append(vec)

    layer_v_fail: dict[int, Any] = {}
    seps: dict[int, float] = {}
    for l_idx in target_layers:
        if len(hits_by_l[l_idx]) >= 5 and len(miss_by_l[l_idx]) >= 5:
            v, sep = compute_failure_direction(torch.stack(hits_by_l[l_idx]), torch.stack(miss_by_l[l_idx]))
            if sep > 1e-4:
                layer_v_fail[l_idx] = v
                seps[l_idx] = round(sep, 4)

    def _eval_val() -> float:
        ok_n = 0
        for row in val_rows:
            inp, ow, oh = _prep(row)
            plen = int(inp["input_ids"].shape[-1])
            with torch.inference_mode():
                gen = model.generate(**inp, max_new_tokens=18, do_sample=False)
            txt = processor.decode(gen[0, plen:], skip_special_tokens=True).strip()
            px, py = models.parse_coordinates(txt, ow, oh)
            if px is not None and py is not None and metrics.point_in_bbox(px, py, row["bbox"]):
                ok_n += 1
        return ok_n / max(len(val_rows), 1)

    base_acc = _eval_val()
    print(f"[WeightSurgery] Baseline held-out dev acc={base_acc*100:.2f}% (n={len(val_rows)}), layers={sorted(layer_v_fail)}", flush=True)

    # Backup original target weights so we can test each alpha cleanly
    targets = find_residual_writeback_modules(model, set(layer_v_fail.keys()))
    orig_weights = {name: mod.weight.detach().cpu().clone() for _, name, mod in targets}

    best_alpha = 0.0
    best_acc = base_acc
    alpha_scores: dict[str, float] = {"0.0": round(base_acc, 4)}
    for alpha in alphas:
        with torch.no_grad():
            for _, name, mod in targets:
                mod.weight.copy_(orig_weights[name].to(mod.weight.device, dtype=mod.weight.dtype))
        apply_surgery_to_model(model, layer_v_fail, alpha=alpha)
        acc = _eval_val()
        alpha_scores[str(alpha)] = round(acc, 4)
        print(f"[WeightSurgery] alpha={alpha:.2f} -> held-out dev acc={acc*100:.2f}%", flush=True)
        if acc > best_acc + 1e-6:
            best_acc = acc
            best_alpha = alpha

    # Restore best weights (either strictly improved alpha, or untouched baseline!)
    with torch.no_grad():
        for _, name, mod in targets:
            mod.weight.copy_(orig_weights[name].to(mod.weight.device, dtype=mod.weight.dtype))
    edited = 0
    if best_alpha > 0.0:
        edited = apply_surgery_to_model(model, layer_v_fail, alpha=best_alpha)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        processor.save_pretrained(out_dir)

    report = {
        "model_id": model_id,
        "calib_n": len(calib_rows),
        "val_n": len(val_rows),
        "base_val_acc": round(base_acc, 4),
        "best_alpha": best_alpha,
        "best_val_acc": round(best_acc, 4),
        "committed": best_alpha > 0.0,
        "edited_matrices": edited,
        "alpha_scores": alpha_scores,
        "layer_separations": seps,
    }
    save_surgery_report(out_dir / "surgery_report.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--calib-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--last-k-layers", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=380)
    args = parser.parse_args(argv)
    run_self_validating_surgery(
        model_id=args.model,
        calib_jsonl=args.calib_jsonl,
        out_dir=args.out_dir,
        last_k_layers=args.last_k_layers,
        max_samples=args.max_samples,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
