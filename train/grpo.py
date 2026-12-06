"""GRPO (Group Relative Policy Optimization) with continuous click reward for Holo-3.1.

Samples G rollouts per hard GUI grounding example (~8 tokens each!), scores each rollout with:
    R = click_reward(x, y, bbox, img_size) + 0.1 * valid_json_format_bonus
and optimizes the LoRA policy with group-normalized advantages + KL regularization.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from PIL import Image

from harness import data, metrics, models
from strategies.adaptive_zoom import _downscale
from strategies.baseline import SYSTEM_PROMPT
from train import augment


def difficulty_weight(bbox: list[int], img_size: list[int]) -> float:
    """Difficulty-aware scaling: 2.5x on micro-icons (<0.1% area), 1.8x on GatedDeltaNet top-toolbar (<12% Y)."""
    w = max(float(img_size[0]), 1.0)
    h = max(float(img_size[1]), 1.0)
    area_ratio = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / (w * h)
    cy_norm = 0.5 * (float(bbox[1]) + float(bbox[3])) / h
    base_w = 2.0 if area_ratio < 0.001 else (1.4 if area_ratio < 0.005 else 1.0)
    if cy_norm < 0.12:
        base_w = max(base_w, 1.8)
    return base_w


def gaussian_point_reward(
    x: float,
    y: float,
    bbox: list[int],
    img_size: list[int],
    sigma_scale: float = 0.5,
    min_sigma_px: float = 6.0,
) -> float:
    """GUI-G2 adaptive 2D Gaussian reward scaled to target bbox dimensions.

    - Inside bbox: 1.0 + 0.5 * exp(-0.5 * ((dx/sx)^2 + (dy/sy)^2)) in [1.0, 1.5].
    - Outside bbox: smooth combination of bbox-scaled Gaussian + wide exploratory tail
      so near-misses on tiny (<0.1%) icons always receive strong directional gradients.
    """
    bw = max(float(bbox[2] - bbox[0]), 1.0)
    bh = max(float(bbox[3] - bbox[1]), 1.0)
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0

    sx = max(sigma_scale * bw, min_sigma_px)
    sy = max(sigma_scale * bh, min_sigma_px)
    d2_tight = ((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2
    g_tight = float(np.exp(-0.5 * d2_tight))

    if metrics.point_in_bbox(x, y, bbox):
        return 1.0 + 0.15 * g_tight

    diag = max(float(np.hypot(img_size[0], img_size[1])), 1.0)
    s_wide = 0.08 * diag
    d2_wide = ((x - cx) ** 2 + (y - cy) ** 2) / (s_wide * s_wide)
    g_wide = float(np.exp(-0.5 * d2_wide))
    return float(0.65 * g_tight + 0.35 * g_wide)


def grpo_reward(
    text: str,
    bbox: list[int],
    img_size: list[int],
    format_bonus: float = 0.1,
    center_bonus: float = 0.15,
    reward_mode: str = "gaussian",
) -> float:
    """Composite reward: GUI-G2 adaptive Gaussian (default) or legacy click_reward + format bonus."""
    x, y = models.parse_coordinates(text, img_size[0], img_size[1])
    if x is None or y is None:
        return 0.0
    if reward_mode == "gaussian":
        r_click = gaussian_point_reward(x, y, bbox, img_size)
    else:
        r_click = metrics.click_reward(x, y, bbox, img_size)
        if metrics.point_in_bbox(x, y, bbox):
            bw = max(bbox[2] - bbox[0], 1)
            bh = max(bbox[3] - bbox[1], 1)
            cx = (bbox[0] + bbox[2]) / 2.0
            cy = (bbox[1] + bbox[3]) / 2.0
            if abs(x - cx) <= 0.25 * bw and abs(y - cy) <= 0.25 * bh:
                r_click += center_bonus
    valid_json = False
    try:
        obj = json.loads(text.strip())
        valid_json = isinstance(obj, dict) and "x" in obj and "y" in obj
    except json.JSONDecodeError:
        pass
    return float(r_click + (format_bonus if valid_json else 0.0))


def group_advantages(rewards: list[float]) -> list[float]:
    """Normalize group rewards to zero-mean unit-std advantages; returns zeros if no variance."""
    arr = np.asarray(rewards, dtype=np.float64)
    std = float(arr.std())
    if std < 1e-6:
        return [0.0] * len(rewards)
    mean = float(arr.mean())
    return [float((r - mean) / (std + 1e-6)) for r in rewards]


def rloo_advantages(rewards: list[float]) -> list[float]:
    """REINFORCE Leave-One-Out (RLOO / Look Back, arXiv:2611.29259) unbiased advantage.

    Computes A_i = r_i - mean_{j != i}(r_j) without dividing by group std.
    Eliminates GRPO's difficulty bias and gradient spikes on low-variance continuous
    GUI-G2 Gaussian reward groups while remaining strictly unbiased.
    """
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    arr = np.asarray(rewards, dtype=np.float64)
    if float(arr.max() - arr.min()) < 1e-6:
        return [0.0] * n
    total = float(arr.sum())
    return [float(r - (total - r) / (n - 1)) for r in rewards]


def compute_advantages(rewards: list[float], mode: str = "rloo") -> list[float]:
    """Dispatch between unbiased RLOO (default) and std-normalized GRPO advantages."""
    if mode == "rloo":
        return rloo_advantages(rewards)
    if mode == "grpo":
        return group_advantages(rewards)
    raise ValueError(f"Unknown advantage mode: {mode!r}")


def train_grpo(
    train_jsonl: Path,
    out_dir: Path,
    *,
    model_id: str = "Hcompany/Holo-3.1-0.8B",
    group_size: int = 8,
    max_steps: int = 500,
    lr: float = 5e-6,
    kl_beta: float = 0.04,
    temperature: float = 0.8,
    lora_r: int = 32,
    lora_alpha: int = 64,
    max_image_edge: int = 1920,
    zoom_crop_prob: float = 0.45,
    advantage_mode: str = "rloo",
    save_every: int = 100,
    merge_and_save: bool = True,
    seed: int = 42,
) -> Path:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = data.load_jsonl(train_jsonl)
    if not rows:
        raise RuntimeError(f"Empty training dataset: {train_jsonl}")

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device == "mps":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    processor = AutoProcessor.from_pretrained(model_id)
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        use_kernels=False,
    )
    if device == "mps":
        base_model = base_model.to(device)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024**3)) if device == "cuda" else 0.0
    if device == "mps" or (device == "cuda" and vram_gb < 45.0):
        base_model.gradient_checkpointing_enable()
        base_model.enable_input_require_grads()
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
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
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    out_dir.mkdir(parents=True, exist_ok=True)

    mean_rewards: list[float] = []
    skipped_zero_var = 0

    for step in range(1, max_steps + 1):
        row = rows[(step - 1) % len(rows)]
        if step % len(rows) == 1:
            rng.shuffle(rows)

        with Image.open(row["image_path"]) as im:
            raw_im = im.convert("RGB")
        step_bbox = list(row["bbox"])
        if zoom_crop_prob > 0.0 and rng.random() < zoom_crop_prob:
            raw_im, step_bbox = augment.synthetic_zoom_crop(raw_im, step_bbox, rng, min_scale=0.38, max_scale=0.55)
            # 2.0x Lanczos upscale (capped at max_image_edge) matching UpscaledZoomStrategy at inference!
            cw, ch = raw_im.size
            up_scale = min(2.0, max_image_edge / max(cw, ch, 1))
            if up_scale > 1.05:
                image = raw_im.resize((int(round(cw * up_scale)), int(round(ch * up_scale))), Image.Resampling.LANCZOS)
            else:
                image = raw_im
            step_img_size = [cw, ch]
        else:
            image = _downscale(raw_im, max_image_edge)
            step_img_size = list(row["img_size"])

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": f"Locate the UI element for: {row['instruction']}"},
                ],
            },
        ]
        try:
            p_in = processor.apply_chat_template(
                messages, enable_thinking=False, tokenize=True,
                add_generation_prompt=True, return_dict=True, return_tensors="pt",
            )
        except TypeError:
            p_in = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt",
            )
        p_in = {k: v.to(device) if hasattr(v, "to") else v for k, v in p_in.items()}
        prompt_len = int(p_in["input_ids"].shape[-1])

        # 1. Sample G rollouts from current policy.
        model.eval()
        with torch.inference_mode():
            seqs = model.generate(
                **p_in,
                max_new_tokens=20,
                do_sample=True,
                temperature=temperature,
                num_return_sequences=group_size,
                stop_strings=["}"],
                tokenizer=processor.tokenizer,
            )

        texts = [
            processor.decode(seqs[i, prompt_len:], skip_special_tokens=True).strip()
            for i in range(group_size)
        ]
        rewards = [grpo_reward(t, step_bbox, step_img_size) for t in texts]
        advs = compute_advantages(rewards, mode=advantage_mode)
        mean_rewards.append(float(np.mean(rewards)))

        if all(a == 0.0 for a in advs):
            skipped_zero_var += 1
            continue

        # 2. Chunked micro-batch GRPO policy gradient + KL penalty (fits cleanly in 40GB A100 & 80GB H100!).
        model.train()
        optimizer.zero_grad(set_to_none=True)
        active_idx = [i for i in range(group_size) if advs[i] != 0.0 and seqs[i, prompt_len:].numel() > 0]
        if not active_idx:
            continue

        pad_id = processor.tokenizer.pad_token_id
        w_diff = difficulty_weight(step_bbox, step_img_size)
        n_active = len(active_idx)
        mb_size = 1 if (device == "cuda" and vram_gb < 32.0) else 2
        total_loss = 0.0

        for start in range(0, n_active, mb_size):
            chunk_idx = active_idx[start : start + mb_size]
            batch_seqs = seqs[chunk_idx]
            bsz = batch_seqs.shape[0]
            comp_ids = batch_seqs[:, prompt_len:]
            comp_mask = (comp_ids != pad_id).float() if pad_id is not None else torch.ones_like(comp_ids, dtype=torch.float32)

            fwd_in = {}
            comp_len = batch_seqs.shape[1] - prompt_len
            for k, v in p_in.items():
                if k in {"input_ids", "attention_mask"}:
                    continue
                if k == "mm_token_type_ids" and hasattr(v, "shape"):
                    v_exp = v.expand(bsz, *v.shape[1:])
                    zeros = torch.zeros((bsz, comp_len), dtype=v.dtype, device=v.device)
                    fwd_in[k] = torch.cat([v_exp, zeros], dim=1)
                elif hasattr(v, "repeat") and v.ndim >= 1:
                    if k in {"pixel_values", "image_grid_thw"}:
                        fwd_in[k] = v.repeat(bsz, *([1] * (v.ndim - 1)))
                    else:
                        fwd_in[k] = v.expand(bsz, *v.shape[1:])
                else:
                    fwd_in[k] = v
            fwd_in["input_ids"] = batch_seqs
            fwd_in["attention_mask"] = (batch_seqs != pad_id).long() if pad_id is not None else torch.ones_like(batch_seqs)

            logits = model(**fwd_in).logits[:, prompt_len - 1 : -1, :]
            log_probs = F.log_softmax(logits.float(), dim=-1)
            tok_lp = log_probs.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                with model.disable_adapter():
                    ref_logits = model(**fwd_in).logits[:, prompt_len - 1 : -1, :]
                    ref_lp = F.log_softmax(ref_logits.float(), dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)

            # GUI-G1 length-bias removal: normalize by fixed constant (16.0) rather than variable seq length.
            kl_per_seq = ((torch.exp(ref_lp - tok_lp) - (ref_lp - tok_lp) - 1.0) * comp_mask).sum(dim=-1) / 16.0
            lp_per_seq = (tok_lp * comp_mask).sum(dim=-1) / 16.0
            adv_tensor = torch.tensor([advs[i] for i in chunk_idx], device=device, dtype=torch.float32)

            chunk_loss = (w_diff * (-(adv_tensor * lp_per_seq) + kl_beta * kl_per_seq)).sum() / float(n_active)
            chunk_loss.backward()
            total_loss += float(chunk_loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 10 == 0 or step == 1:
            avg_r = float(np.mean(mean_rewards[-20:]))
            print(
                f"[grpo] step={step}/{max_steps} avg_reward_20={avg_r:.4f} "
                f"loss={total_loss:.4f} zero_var_skipped={skipped_zero_var}",
                flush=True,
            )

        if step % save_every == 0:
            ckpt = out_dir / f"grpo_step_{step}"
            model.save_pretrained(ckpt)
            processor.save_pretrained(ckpt)

    adapter_dir = out_dir / "grpo_adapter_final"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)

    if merge_and_save:
        merged_dir = out_dir / "grpo_merged_model"
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)
        print(f"[grpo] Saved merged model -> {merged_dir}", flush=True)
        return merged_dir
    return adapter_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--max-image-edge", type=int, default=1920)
    parser.add_argument("--zoom-crop-prob", type=float, default=0.45)
    parser.add_argument("--advantage-mode", choices=["rloo", "grpo"], default="rloo")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_grpo(
        train_jsonl=args.train_jsonl,
        out_dir=args.out_dir,
        model_id=args.model,
        group_size=args.group_size,
        max_steps=args.max_steps,
        lr=args.lr,
        kl_beta=args.kl_beta,
        temperature=args.temperature,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_image_edge=args.max_image_edge,
        zoom_crop_prob=args.zoom_crop_prob,
        advantage_mode=args.advantage_mode,
        save_every=args.save_every,
        merge_and_save=not args.no_merge,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
