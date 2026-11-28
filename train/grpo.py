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


def difficulty_weight(bbox: list[int], img_size: list[int]) -> float:
    """GUI-G1 difficulty-aware scaling: 2.0x weight on tiny targets (<0.1% area)."""
    area_ratio = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / max(img_size[0] * img_size[1], 1)
    if area_ratio < 0.001:
        return 2.0
    if area_ratio < 0.005:
        return 1.4
    return 1.0


def grpo_reward(
    text: str,
    bbox: list[int],
    img_size: list[int],
    format_bonus: float = 0.1,
    center_bonus: float = 0.15,
) -> float:
    """Composite reward: click_reward + inner-center bonus + valid JSON format bonus."""
    x, y = models.parse_coordinates(text, img_size[0], img_size[1])
    if x is None or y is None:
        return 0.0
    r_click = metrics.click_reward(x, y, bbox, img_size)
    # Extra bonus for clicking inside the inner 50% of the bbox (keeps clicks away from fragile edges).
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

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(model_id)
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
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
            image = _downscale(im.convert("RGB"), max_image_edge)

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
        rewards = [grpo_reward(t, row["bbox"], row["img_size"]) for t in texts]
        advs = group_advantages(rewards)
        mean_rewards.append(float(np.mean(rewards)))

        if all(a == 0.0 for a in advs):
            skipped_zero_var += 1
            continue

        # 2. Compute GRPO policy gradient + KL penalty against base weights (disable_adapter).
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0

        for i in range(group_size):
            if advs[i] == 0.0:
                continue
            seq_i = seqs[i : i + 1]
            comp_ids = seq_i[:, prompt_len:]
            if comp_ids.shape[-1] == 0:
                continue

            fwd_in = {k: v for k, v in p_in.items() if k != "input_ids" and k != "attention_mask"}
            fwd_in["input_ids"] = seq_i
            fwd_in["attention_mask"] = torch.ones_like(seq_i)

            logits = model(**fwd_in).logits[:, prompt_len - 1 : -1, :]
            log_probs = F.log_softmax(logits.float(), dim=-1)
            tok_lp = log_probs.gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)

            with torch.no_grad():
                with model.disable_adapter():
                    ref_logits = model(**fwd_in).logits[:, prompt_len - 1 : -1, :]
                    ref_lp = F.log_softmax(ref_logits.float(), dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)

            kl = (torch.exp(ref_lp - tok_lp) - (ref_lp - tok_lp) - 1.0).mean()
            w_diff = difficulty_weight(row["bbox"], row["img_size"])
            pg_loss = w_diff * (-(advs[i] * tok_lp.mean()) + kl_beta * kl)
            (pg_loss / group_size).backward()
            total_loss += float(pg_loss.item()) / group_size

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
        save_every=args.save_every,
        merge_and_save=not args.no_merge,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
