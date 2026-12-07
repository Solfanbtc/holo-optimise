"""15-Minute Frozen-Backbone Trainer for Coordinate-Free Spatial Dual-Head (`GUIActorAttentionHead`).

Attaches a <1M-parameter MSRA GUI-Actor + Ant Group V2P cross-attention spatial head on top of
a frozen `Holo-3.1-0.8B` (or `Holo-0.8B-V3-Super`) backbone:
  - 0% risk of degrading the autoregressive JSON head (backbone stays 100% frozen).
  - Trains on our verified Multi-Teacher / OS-Atlas / Wave-UI clicks with V2P Fitts' Law
    2D Gaussian Center Peaking + Far-Background Attention Suppression (`train/gui_actor_v2p.py`).
  - Unlocks Dual-Head Self-Agreement inside ONE 0.8B VLM (`strategies/dual_head_agreement.py`):
    when the 2D patch heatmap peak and the autoregressive JSON click agree, zero-cost fast-accept;
    when they disagree, explore both hypotheses with native zoom crops!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data
from strategies.adaptive_zoom import _downscale
from strategies.baseline import SYSTEM_PROMPT
from train.gui_actor_v2p import GUIActorAttentionHead, v2p_grounding_loss


def extract_bbox_norm(
    row: dict[str, Any],
    img_w: int,
    img_h: int,
    *,
    point_box_half_frac: float = 0.015,
) -> tuple[float, float, float, float] | None:
    """Extract normalized `(x1, y1, x2, y2)` in `[0, 1]` from a dataset row (bbox or point click)."""
    w = max(float(img_w), 1.0)
    h = max(float(img_h), 1.0)
    bbox = row.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
        x1, y1, x2, y2 = [float(v) for v in bbox]
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) > 1.5:
            x1, x2 = x1 / w, x2 / w
            y1, y2 = y1 / h, y2 / h
        x1, x2 = sorted((max(0.0, min(1.0, x1)), max(0.0, min(1.0, x2))))
        y1, y2 = sorted((max(0.0, min(1.0, y1)), max(0.0, min(1.0, y2))))
        if x2 <= x1:
            x2 = min(1.0, x1 + 1.0 / w)
        if y2 <= y1:
            y2 = min(1.0, y1 + 1.0 / h)
        return (x1, y1, x2, y2)

    # Fallback: point supervision from Multi-Teacher fused dataset (`x`/`y` in [0, 1000] or pixels)
    px = row.get("pred_x") if row.get("pred_x") is not None else row.get("x")
    py = row.get("pred_y") if row.get("pred_y") is not None else row.get("y")
    if px is None or py is None:
        return None
    fx, fy = float(px), float(py)
    if 0.0 <= fx <= 1.0 and 0.0 <= fy <= 1.0:
        nx, ny = fx, fy
    elif fx <= 1000.0 and fy <= 1000.0 and row.get("pred_x") is None:
        nx, ny = fx / 1000.0, fy / 1000.0
    else:
        nx, ny = fx / w, fy / h
    nx = max(0.0, min(1.0, nx))
    ny = max(0.0, min(1.0, ny))
    r = max(0.004, float(point_box_half_frac))
    return (max(0.0, nx - r), max(0.0, ny - r), min(1.0, nx + r), min(1.0, ny + r))


def resolve_merged_grid(
    image_grid_thw: Any,
    spatial_merge_size: int = 2,
) -> tuple[int, int]:
    """Compute merged 2D `(grid_h, grid_w)` patch dimensions from Qwen-VL `image_grid_thw`."""
    if hasattr(image_grid_thw, "tolist"):
        thw = image_grid_thw.tolist()
    else:
        thw = list(image_grid_thw)
    if thw and isinstance(thw[0], (list, tuple)):
        thw = thw[0]
    if len(thw) < 3:
        raise ValueError(f"Expected (t, h, w) image_grid_thw, got {thw}")
    h_raw, w_raw = int(thw[1]), int(thw[2])
    m = max(1, int(spatial_merge_size))
    return max(1, h_raw // m), max(1, w_raw // m)


def _resolve_image_path(raw_path: str) -> Path | None:
    p = Path(raw_path)
    if p.exists():
        return p
    cand = data.REPO / p
    return cand if cand.exists() else None


def train_dual_head(
    *,
    model_id: str,
    train_jsonl: Path,
    out_dir: Path,
    d_proj: int = 256,
    epochs: int = 2,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    bg_suppress_weight: float = 0.50,
    min_sigma: float = 0.75,
    max_edge: int = 1280,
    max_samples: int = 10000,
    grad_accum: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Train the frozen-backbone `<ACTOR>` spatial head and save `dual_head.pt`."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rng = random.Random(seed)
    rows = data.load_jsonl(train_jsonl)
    rng.shuffle(rows)
    if max_samples > 0:
        rows = rows[:max_samples]
    if not rows:
        raise ValueError(f"No training rows found in {train_jsonl}")

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = (
        torch.bfloat16
        if (device == "mps" or (device == "cuda" and torch.cuda.is_bf16_supported()))
        else (torch.float16 if device == "cuda" else torch.float32)
    )
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    print(f"[DualHead] Loading frozen backbone {model_id} on {device} ({len(rows)} rows)...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        attn_implementation="sdpa",
        use_kernels=False,
    )
    if device == "mps":
        model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    d_model = int(
        getattr(getattr(model.config, "text_config", model.config), "hidden_size", 0)
        or getattr(model.config, "hidden_size", 1024)
    )
    spatial_merge_size = int(getattr(getattr(model.config, "vision_config", None), "spatial_merge_size", 2))
    image_token_id = getattr(model.config, "image_token_id", None)
    if image_token_id is None and hasattr(processor, "tokenizer"):
        image_token_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    if image_token_id is None or int(image_token_id) < 0:
        raise RuntimeError("Could not resolve image_token_id from model config or tokenizer.")
    image_token_id = int(image_token_id)

    head = GUIActorAttentionHead.build(d_model=d_model, d_proj=d_proj).to(device)
    n_params = sum(p.numel() for p in head.parameters())
    print(
        f"[DualHead] Built GUIActorAttentionHead (d_model={d_model}, d_proj={d_proj}, params={n_params:,})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    total_updates = max(1, (len(rows) * epochs) // max(grad_accum, 1))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_updates, eta_min=lr * 0.05)

    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    seen = 0
    skipped = 0
    updates = 0
    loss_sum = 0.0
    bg_sum = 0.0
    hit_sum = 0

    optimizer.zero_grad(set_to_none=True)
    for ep in range(epochs):
        rng.shuffle(rows)
        for idx, row in enumerate(rows, 1):
            img_p = _resolve_image_path(str(row.get("image_path", "")))
            if img_p is None:
                skipped += 1
                continue
            with Image.open(img_p) as im:
                raw_im = im.convert("RGB")
            orig_w, orig_h = raw_im.size
            bbox_norm = extract_bbox_norm(row, orig_w, orig_h)
            if bbox_norm is None:
                skipped += 1
                continue
            im_in = _downscale(raw_im, max_edge)
            instr = str(row.get("instruction", "")).strip()
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im_in},
                        {"type": "text", "text": f"Locate the UI element for: {instr}"},
                    ],
                },
            ]
            try:
                inputs = processor.apply_chat_template(
                    messages,
                    enable_thinking=False,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            except TypeError:
                inputs = processor.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                )
            if "image_grid_thw" not in inputs:
                skipped += 1
                continue
            grid_h, grid_w = resolve_merged_grid(inputs["image_grid_thw"], spatial_merge_size=spatial_merge_size)
            inputs = {k: v.to(device, non_blocking=True) if hasattr(v, "to") else v for k, v in inputs.items()}

            with torch.inference_mode():
                out = model(**inputs, output_hidden_states=True, use_cache=False)
                last_h = out.hidden_states[-1][0]
                vis_mask = inputs["input_ids"][0] == image_token_id
                patch_hidden = last_h[vis_mask].detach().clone()
                actor_hidden = last_h[-1].detach().clone()

            if patch_hidden.shape[0] != grid_h * grid_w:
                skipped += 1
                continue

            patch_logits = head(actor_hidden, patch_hidden)
            loss, _, bg_mass = v2p_grounding_loss(
                patch_logits,
                grid_h,
                grid_w,
                bbox_norm,
                bg_suppress_weight=bg_suppress_weight,
                min_sigma=min_sigma,
            )
            (loss / float(grad_accum)).backward()

            # Track online top-1 patch hit inside bbox_norm
            best_idx = int(torch.argmax(patch_logits).item())
            r_idx, c_idx = divmod(best_idx, grid_w)
            px_n = (c_idx + 0.5) / grid_w
            py_n = (r_idx + 0.5) / grid_h
            if bbox_norm[0] <= px_n <= bbox_norm[2] and bbox_norm[1] <= py_n <= bbox_norm[3]:
                hit_sum += 1

            seen += 1
            loss_sum += float(loss.item())
            bg_sum += float(bg_mass)

            if seen % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1

            if seen % 200 == 0 or (ep == epochs - 1 and idx == len(rows)):
                elapsed = time.perf_counter() - t0
                print(
                    f"[DualHead] ep={ep + 1}/{epochs} seen={seen} upd={updates} "
                    f"loss={loss_sum / max(seen, 1):.3f} bg_mass={bg_sum / max(seen, 1):.3f} "
                    f"top1_hit={100.0 * hit_sum / max(seen, 1):.1f}% ({elapsed:.0f}s)",
                    flush=True,
                )

    if seen % grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        updates += 1

    ckpt = {
        "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "d_model": d_model,
        "d_proj": d_proj,
        "spatial_merge_size": spatial_merge_size,
        "image_token_id": image_token_id,
        "model_id": model_id,
        "seen": seen,
        "updates": updates,
        "mean_loss": round(loss_sum / max(seen, 1), 4),
        "mean_bg_mass": round(bg_sum / max(seen, 1), 4),
        "train_top1_hit": round(hit_sum / max(seen, 1), 4),
    }
    ckpt_path = out_dir / "dual_head.pt"
    torch.save(ckpt, ckpt_path)
    meta = {k: v for k, v in ckpt.items() if k != "state_dict"}
    meta["checkpoint_path"] = str(ckpt_path)
    meta["params"] = n_params
    meta["skipped"] = skipped
    meta["elapsed_sec"] = round(time.perf_counter() - t0, 1)
    (out_dir / "dual_head_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2), flush=True)
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Frozen Holo-3.1-0.8B or Holo-0.8B-V3-Super checkpoint")
    parser.add_argument("--train-jsonl", type=Path, required=True, help="JSONL with image_path, instruction, bbox or x/y")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--d-proj", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bg-suppress-weight", type=float, default=0.50)
    parser.add_argument("--min-sigma", type=float, default=0.75)
    parser.add_argument("--max-edge", type=int, default=1280)
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    train_dual_head(
        model_id=args.model,
        train_jsonl=args.train_jsonl,
        out_dir=args.out_dir,
        d_proj=args.d_proj,
        epochs=args.epochs,
        lr=args.lr,
        bg_suppress_weight=args.bg_suppress_weight,
        min_sigma=args.min_sigma,
        max_edge=args.max_edge,
        max_samples=args.max_samples,
        grad_accum=args.grad_accum,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
