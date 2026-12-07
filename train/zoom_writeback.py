"""Zoom Write-Back & Compositional Harness Self-Distillation for Holo-3.1-0.8B.

Combines two breakthrough mechanisms from Nov 2026 research:
1. Learning from Recurrence (Microsoft, arXiv:2611.33468 — "Preference Write-Back"):
   Run our proven 3-pass RecursiveUpscaledZoom (+ optional 1-token Red-Dot Verifier)
   on desktop screenshots (no ground-truth labels required!) to collect sharp deep-zoom
   click coordinates, then write them back into the 1-pass 0.8B model via completion-only
   NLL weighted with GUI-SD 10:3:1 digit importance. This lifts BOTH 1-pass accuracy
   (129 ms speed) AND subsequent 3-pass zoom accuracy (better Pass 1 framing -> flywheel!).
2. Compositional Harnesses (MIT CSAIL, arXiv:2611.28298 — "Surrogate Harness Training"):
   Mix 65% full-screen 1-pass write-back views with 35% surrogate 2x-upscaled local crops
   anchored off-center near Pass 1's imperfect click so Pass 2/3 become locally in-distribution
   specialists at snapping off-center micro-icons.

Usage:
  # Stage A: Collect self-generated 3-pass trajectories (fast batched GPU)
  python3 -m train.zoom_writeback collect \
      --input-jsonl data/train/osatlas_mix.jsonl \
      --out-jsonl data/train/writeback_trajs.jsonl \
      --model runs/checkpoints/holo4_soup/merged_model \
      --batch-size 8 --verify

  # Stage B: Write-back into 1-pass + surrogate zoom role (LoRA DeltaNet + PatchMerger)
  python3 -m train.zoom_writeback train \
      --trajs-jsonl data/train/writeback_trajs.jsonl \
      --out-dir runs/checkpoints/holo4_08b_writeback \
      --model runs/checkpoints/holo4_soup/merged_model \
      --max-steps 500
"""

from __future__ import annotations

import argparse
import json
import math
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data, models
from harness.eval_fast import _batched_generate, _load_rgb, _make_upscaled_crop
from strategies.adaptive_zoom import _downscale
from strategies.baseline import SYSTEM_PROMPT
from strategies.reddot_verifier import (
    candidates_disagree,
    draw_red_reticle,
    score_reticle_crops_batch,
    select_verified_candidate,
)
from train.distill_v2_opd import digit_position_weights

REPO = Path(__file__).resolve().parent.parent


def trajectory_weight(record: dict[str, Any]) -> float:
    """Self-discovered hard-case importance weight for a write-back trajectory.

    - 2.0x when multi-pass zoom shifted Pass 1 by >1.5% diag and kept strong confidence
      (exact micro-icon cases where 1-pass was blind but 3-pass zoom resolved the target).
    - 1.25x for moderate refinements (0.5% - 1.5% diag shift).
    - 0.65x anchor weight when Pass 1 and deep zoom already agreed tightly (preserves easy text).
    """
    shift = float(record.get("zoom_shift_diag", 0.0))
    p1_lp = float(record.get("p1_lp", -0.5))
    deep_lp = float(record.get("deep_lp", -0.5))
    passes = int(record.get("passes", 1))
    if passes >= 2 and shift >= 0.015 and deep_lp >= p1_lp - 0.15:
        return 2.0
    if passes >= 2 and shift >= 0.005:
        return 1.25
    return 0.65


def make_surrogate_zoom_crop(
    image: Image.Image,
    target_xy: tuple[float, float],
    anchor_xy: tuple[float, float] | None,
    rng: random.Random,
    *,
    min_scale: float = 0.35,
    max_scale: float = 0.55,
    upscale_factor: float = 2.0,
    max_edge: int = 1920,
) -> tuple[Image.Image, int, int]:
    """Build a surrogate 2x-upscaled local crop for Compositional Harness training.

    Centers the crop near `anchor_xy` (simulating an imperfect Pass 1 click) with random
    off-center jitter while guaranteeing `target_xy` stays safely inside [0.12, 0.88] of
    the crop, then upscales up to `upscale_factor` (capped at `max_edge`).
    Returns `(upscaled_crop, target_nx_0_1000, target_ny_0_1000)`.
    """
    w, h = image.size
    tx, ty = float(target_xy[0]), float(target_xy[1])
    scale = rng.uniform(min_scale, max_scale)
    cw = max(64, int(round(w * scale)))
    ch = max(64, int(round(h * scale)))

    # Anchor near Pass 1 if it keeps target inside the safe interior; otherwise jitter around target.
    ax, ay = anchor_xy if anchor_xy is not None else (tx, ty)
    margin_x = 0.14 * cw
    margin_y = 0.14 * ch
    if abs(ax - tx) > (cw * 0.5 - margin_x) or abs(ay - ty) > (ch * 0.5 - margin_y):
        ax = tx + rng.uniform(-0.28 * cw, 0.28 * cw)
        ay = ty + rng.uniform(-0.28 * ch, 0.28 * ch)
    else:
        ax += rng.uniform(-0.08 * cw, 0.08 * cw)
        ay += rng.uniform(-0.08 * ch, 0.08 * ch)

    bx1 = int(round(ax - cw / 2.0))
    by1 = int(round(ay - ch / 2.0))
    # Clamp so both image bounds AND target safe margin hold.
    min_bx1 = max(0, int(math.ceil(tx - cw + margin_x)))
    max_bx1 = min(w - cw, int(math.floor(tx - margin_x)))
    min_by1 = max(0, int(math.ceil(ty - ch + margin_y)))
    max_by1 = min(h - ch, int(math.floor(ty - margin_y)))
    bx1 = max(min_bx1, min(max_bx1, bx1)) if min_bx1 <= max_bx1 else max(0, min(w - cw, bx1))
    by1 = max(min_by1, min(max_by1, by1)) if min_by1 <= max_by1 else max(0, min(h - ch, by1))

    crop = image.crop((bx1, by1, bx1 + cw, by1 + ch))
    up_scale = min(upscale_factor, max_edge / max(cw, ch, 1))
    if up_scale > 1.05:
        up_crop = crop.resize(
            (max(32, int(round(cw * up_scale))), max(32, int(round(ch * up_scale)))),
            Image.Resampling.LANCZOS,
        )
    else:
        up_crop = crop

    lx = max(0.0, min(float(cw), tx - bx1))
    ly = max(0.0, min(float(ch), ty - by1))
    nx = max(0, min(1000, int(round(1000.0 * lx / max(cw, 1)))))
    ny = max(0, min(1000, int(round(1000.0 * ly / max(ch, 1)))))
    return up_crop, nx, ny


def collect_writeback_trajectories(
    input_jsonl: Path,
    out_jsonl: Path,
    *,
    model_id: str = "Hcompany/Holo-3.1-0.8B",
    batch_size: int = 8,
    limit: int | None = None,
    verify: bool = True,
    seed: int = 42,
) -> Path:
    """Collect self-generated 3-pass RecursiveZoom trajectories (label-free)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = data.load_jsonl(input_jsonl)
    if limit is not None and limit < len(rows):
        rng = random.Random(seed)
        rows = rng.sample(rows, limit)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype, device_map="auto" if device == "cuda" else None
    )
    model.eval()

    trajs: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            paths = [
                Path(r["image_path"]) if Path(r["image_path"]).is_absolute() else REPO / r["image_path"]
                for r in batch_rows
            ]
            images = list(pool.map(_load_rgb, paths))
            instrs = [r["instruction"] for r in batch_rows]

            t1, lp1, _, _, _ = _batched_generate(model, processor, images, instrs, device)
            p1_xy = [models.parse_coordinates(txt, im.size[0], im.size[1]) for txt, im in zip(t1, images)]
            final_xy = list(p1_xy)
            final_lp = list(lp1)
            passes = [1] * len(batch_rows)
            cand_lists: list[list[tuple[float, float]]] = [
                [(x, y)] if (x is not None and y is not None) else [] for x, y in p1_xy
            ]

            p2_idx = [i for i, (x, y) in enumerate(p1_xy) if x is not None and y is not None]
            p3_idx: list[int] = []
            if p2_idx:
                p2_crops, p2_boxes, p2_dims, p2_instrs = [], [], [], []
                for i in p2_idx:
                    up, box, cw, ch = _make_upscaled_crop(images[i], p1_xy[i][0], p1_xy[i][1], 0.50, 2.0)
                    p2_crops.append(up)
                    p2_boxes.append(box)
                    p2_dims.append((cw, ch))
                    p2_instrs.append(instrs[i])
                t2, lp2, _, _, _ = _batched_generate(model, processor, p2_crops, p2_instrs, device)
                for k, i in enumerate(p2_idx):
                    cw, ch = p2_dims[k]
                    bx1, by1, _, _ = p2_boxes[k]
                    w, h = images[i].size
                    diag = max(math.hypot(w, h), 1.0)
                    lx, ly = models.parse_coordinates(t2[k], cw, ch)
                    passes[i] += 1
                    valid_p2 = (
                        lx is not None and ly is not None
                        and 0.04 * cw <= lx <= 0.96 * cw
                        and 0.04 * ch <= ly <= 0.96 * ch
                        and lp2[k] >= lp1[i] - 0.35
                    )
                    if valid_p2:
                        fx = max(0.0, min(float(w - 1), bx1 + lx))
                        fy = max(0.0, min(float(h - 1), by1 + ly))
                        final_xy[i] = (fx, fy)
                        final_lp[i] = lp2[k]
                        cand_lists[i].append((fx, fy))
                        if math.hypot(fx - p1_xy[i][0], fy - p1_xy[i][1]) > 0.012 * diag:
                            p3_idx.append(i)
                    else:
                        p3_idx.append(i)

            if p3_idx:
                p3_crops, p3_boxes, p3_dims, p3_instrs = [], [], [], []
                for i in p3_idx:
                    cx, cy = final_xy[i]
                    up, box, cw, ch = _make_upscaled_crop(images[i], cx, cy, 0.25, 2.5)
                    p3_crops.append(up)
                    p3_boxes.append(box)
                    p3_dims.append((cw, ch))
                    p3_instrs.append(instrs[i])
                t3, lp3, _, _, _ = _batched_generate(model, processor, p3_crops, p3_instrs, device)
                for k, i in enumerate(p3_idx):
                    cw, ch = p3_dims[k]
                    bx1, by1, _, _ = p3_boxes[k]
                    w, h = images[i].size
                    lx, ly = models.parse_coordinates(t3[k], cw, ch)
                    passes[i] += 1
                    valid_p3 = (
                        lx is not None and ly is not None
                        and 0.04 * cw <= lx <= 0.96 * cw
                        and 0.04 * ch <= ly <= 0.96 * ch
                        and lp3[k] >= final_lp[i] - 0.35
                    )
                    if valid_p3:
                        fx3 = max(0.0, min(float(w - 1), bx1 + lx))
                        fy3 = max(0.0, min(float(h - 1), by1 + ly))
                        final_xy[i] = (fx3, fy3)
                        final_lp[i] = lp3[k]
                        cand_lists[i].append((fx3, fy3))

            if verify:
                v_crops, v_instrs, v_spans = [], [], []
                for i, cands in enumerate(cand_lists):
                    distinct: list[tuple[float, float]] = []
                    for c in cands:
                        if not any(
                            not candidates_disagree(c, prev, images[i].size, min_diag_frac=0.015)
                            for prev in distinct
                        ):
                            distinct.append(c)
                    if len(distinct) >= 2:
                        s0 = len(v_crops)
                        for cx, cy in distinct:
                            v_crops.append(draw_red_reticle(images[i], cx, cy, patch_size=384))
                            v_instrs.append(instrs[i])
                        v_spans.append((i, distinct, s0, len(v_crops)))
                if v_crops:
                    v_scores = score_reticle_crops_batch(model, processor, v_crops, v_instrs, device)
                    for i, distinct, s0, s1 in v_spans:
                        win = select_verified_candidate(distinct, v_scores[s0:s1], zoom_prior=0.15)
                        final_xy[i] = distinct[win]

            for i, row in enumerate(batch_rows):
                fx, fy = final_xy[i]
                x1, y1 = p1_xy[i]
                if fx is None or fy is None:
                    continue
                w, h = images[i].size
                diag = max(math.hypot(w, h), 1.0)
                shift = math.hypot(fx - x1, fy - y1) / diag if (x1 is not None and y1 is not None) else 0.0
                nx = max(0, min(1000, int(round(1000.0 * fx / max(w, 1)))))
                ny = max(0, min(1000, int(round(1000.0 * fy / max(h, 1)))))
                trajs.append({
                    "id": row.get("id", f"wb_{start + i}"),
                    "image_path": row["image_path"],
                    "instruction": row["instruction"],
                    "img_size": [w, h],
                    "p1_xy": [round(x1, 1), round(y1, 1)] if (x1 is not None and y1 is not None) else None,
                    "deep_xy": [round(fx, 1), round(fy, 1)],
                    "deep_norm": [nx, ny],
                    "zoom_shift_diag": round(shift, 5),
                    "passes": passes[i],
                    "p1_lp": round(lp1[i], 4),
                    "deep_lp": round(final_lp[i], 4),
                })

            if len(trajs) % max(batch_size * 8, 64) < batch_size or (start + len(batch_rows)) >= len(rows):
                hard_n = sum(1 for t in trajs if t["zoom_shift_diag"] >= 0.015)
                print(f"[writeback:collect] {len(trajs)}/{len(rows)} saved (hard_zoom_corrections={hard_n})", flush=True)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    data.write_jsonl(out_jsonl, trajs)
    print(f"[writeback:collect] Wrote {len(trajs)} trajectories -> {out_jsonl}", flush=True)
    return out_jsonl


def train_writeback(
    trajs_jsonl: Path,
    out_dir: Path,
    *,
    model_id: str = "Hcompany/Holo-3.1-0.8B",
    max_steps: int = 500,
    grad_accum: int = 8,
    lr: float = 1.5e-5,
    kl_beta: float = 0.03,
    surrogate_crop_prob: float = 0.35,
    lora_r: int = 64,
    lora_alpha: int = 128,
    max_image_edge: int = 1920,
    save_every: int = 150,
    merge_and_save: bool = True,
    seed: int = 42,
) -> Path:
    """Dual-role Write-Back trainer: 1-pass deep-zoom distillation + surrogate crop specialization."""
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = data.load_jsonl(trajs_jsonl)
    if not rows:
        raise RuntimeError(f"Empty write-back trajectory file: {trajs_jsonl}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    processor = AutoProcessor.from_pretrained(model_id)
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype, device_map="auto" if device == "cuda" else None
    )
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "in_proj_qkv", "in_proj_z", "out_proj",
            "gate_proj", "up_proj", "down_proj",
            "linear_fc1", "linear_fc2",
        ],
    )
    model = get_peft_model(base_model, lora_cfg)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    out_dir.mkdir(parents=True, exist_ok=True)

    optimizer.zero_grad(set_to_none=True)
    idx = 0
    for step in range(1, max_steps + 1):
        step_nll = 0.0
        step_kl = 0.0
        for _ in range(grad_accum):
            if idx % len(rows) == 0:
                rng.shuffle(rows)
            rec = rows[idx % len(rows)]
            idx += 1

            img_path = Path(rec["image_path"]) if Path(rec["image_path"]).is_absolute() else REPO / rec["image_path"]
            with Image.open(img_path) as im:
                raw_im = im.convert("RGB")

            if surrogate_crop_prob > 0.0 and rng.random() < surrogate_crop_prob:
                anchor = tuple(rec["p1_xy"]) if rec.get("p1_xy") else None
                view_im, nx, ny = make_surrogate_zoom_crop(
                    raw_im, tuple(rec["deep_xy"]), anchor, rng, max_edge=max_image_edge
                )
            else:
                view_im = _downscale(raw_im, max_image_edge)
                nx, ny = int(rec["deep_norm"][0]), int(rec["deep_norm"][1])

            target_text = json.dumps({"x": nx, "y": ny}, separators=(",", ":"))
            prompt_msgs = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": view_im},
                        {"type": "text", "text": f"Locate the UI element for: {rec['instruction']}"},
                    ],
                },
            ]
            full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target_text}]}]

            try:
                p_in = processor.apply_chat_template(
                    prompt_msgs, enable_thinking=False, tokenize=True,
                    add_generation_prompt=True, return_dict=True, return_tensors="pt",
                )
                f_in = processor.apply_chat_template(
                    full_msgs, enable_thinking=False, tokenize=True,
                    add_generation_prompt=False, return_dict=True, return_tensors="pt",
                )
            except TypeError:
                p_in = processor.apply_chat_template(
                    prompt_msgs, tokenize=True, add_generation_prompt=True,
                    return_dict=True, return_tensors="pt",
                )
                f_in = processor.apply_chat_template(
                    full_msgs, tokenize=True, add_generation_prompt=False,
                    return_dict=True, return_tensors="pt",
                )

            prompt_len = int(p_in["input_ids"].shape[-1])
            f_in = {k: v.to(device) if hasattr(v, "to") else v for k, v in f_in.items()}
            labels = f_in["input_ids"].clone()
            labels[:, :prompt_len] = -100

            logits = model(**f_in).logits
            shift_s = logits[:, :-1, :].float()
            shift_y = labels[:, 1:]
            mask = shift_y != -100
            s_sel = shift_s[mask]
            y_sel = shift_y[mask]
            if s_sel.shape[0] == 0:
                continue

            tok_strs = [processor.tokenizer.decode([int(t)]) for t in y_sel.tolist()]
            w_pos = torch.tensor(digit_position_weights(tok_strs), device=device, dtype=torch.float32)
            per_tok_nll = F.cross_entropy(s_sel, y_sel, reduction="none")
            nll = (per_tok_nll * w_pos).mean()

            kl_loss = s_sel.sum() * 0.0
            if kl_beta > 0.0:
                with torch.no_grad():
                    with model.disable_adapter():
                        ref_logits = model(**f_in).logits[:, :-1, :].float()[mask]
                log_p_s = F.log_softmax(s_sel, dim=-1)
                log_p_ref = F.log_softmax(ref_logits, dim=-1)
                p_s = log_p_s.exp()
                kl_loss = (p_s * (log_p_s - log_p_ref)).sum(dim=-1).mean()

            w_traj = trajectory_weight(rec)
            loss = (w_traj * (nll + kl_beta * kl_loss)) / float(grad_accum)
            loss.backward()
            step_nll += float(nll.item()) / float(grad_accum)
            step_kl += float(kl_loss.item()) / float(grad_accum)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % 10 == 0 or step == 1:
            print(f"[writeback:train] step={step}/{max_steps} nll={step_nll:.4f} kl={step_kl:.4f}", flush=True)
        if step % save_every == 0:
            ckpt = out_dir / f"step_{step}"
            model.save_pretrained(ckpt)
            processor.save_pretrained(ckpt)

    adapter_dir = out_dir / "adapter_final"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    if merge_and_save:
        merged_dir = out_dir / "merged_model"
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)
        print(f"[writeback:train] Saved merged model -> {merged_dir}", flush=True)
        return merged_dir
    return adapter_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_col = sub.add_parser("collect", help="Collect 3-pass RecursiveZoom write-back trajectories")
    p_col.add_argument("--input-jsonl", type=Path, required=True)
    p_col.add_argument("--out-jsonl", type=Path, required=True)
    p_col.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    p_col.add_argument("--batch-size", type=int, default=8)
    p_col.add_argument("--limit", type=int, default=None)
    p_col.add_argument("--verify", action="store_true")
    p_col.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train", help="Train 1-pass + surrogate-crop Write-Back LoRA")
    p_tr.add_argument("--trajs-jsonl", type=Path, required=True)
    p_tr.add_argument("--out-dir", type=Path, required=True)
    p_tr.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    p_tr.add_argument("--max-steps", type=int, default=500)
    p_tr.add_argument("--grad-accum", type=int, default=8)
    p_tr.add_argument("--lr", type=float, default=1.5e-5)
    p_tr.add_argument("--kl-beta", type=float, default=0.03)
    p_tr.add_argument("--surrogate-crop-prob", type=float, default=0.35)
    p_tr.add_argument("--lora-r", type=int, default=64)
    p_tr.add_argument("--lora-alpha", type=int, default=128)
    p_tr.add_argument("--max-image-edge", type=int, default=1920)
    p_tr.add_argument("--save-every", type=int, default=150)
    p_tr.add_argument("--no-merge", action="store_true")
    p_tr.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.cmd == "collect":
        collect_writeback_trajectories(
            input_jsonl=args.input_jsonl,
            out_jsonl=args.out_jsonl,
            model_id=args.model,
            batch_size=args.batch_size,
            limit=args.limit,
            verify=args.verify,
            seed=args.seed,
        )
    else:
        train_writeback(
            trajs_jsonl=args.trajs_jsonl,
            out_dir=args.out_dir,
            model_id=args.model,
            max_steps=args.max_steps,
            grad_accum=args.grad_accum,
            lr=args.lr,
            kl_beta=args.kl_beta,
            surrogate_crop_prob=args.surrogate_crop_prob,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            max_image_edge=args.max_image_edge,
            save_every=args.save_every,
            merge_and_save=not args.no_merge,
            seed=args.seed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
