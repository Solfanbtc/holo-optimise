"""Hard-Example LoRA SFT for Hcompany/Holo-3.1-0.8B on high-res GUI grounding data.

Masks all prompt & visual tokens with -100 so loss is computed strictly on the coordinate JSON
tokens. Saves checkpoints periodically (Drive-safe) and optionally exports a merged HF model.
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data
from strategies.adaptive_zoom import _downscale
from strategies.baseline import SYSTEM_PROMPT
from train import augment, data_builder


def build_sft_messages(image: Image.Image, instruction: str, target_json: str) -> tuple[list[dict], list[dict]]:
    prompt_msgs = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": f"Locate the UI element for: {instruction}"},
            ],
        },
    ]
    full_msgs = prompt_msgs + [{"role": "assistant", "content": [{"type": "text", "text": target_json}]}]
    return prompt_msgs, full_msgs


def train_sft(
    train_jsonl: Path,
    out_dir: Path,
    *,
    model_id: str = "Hcompany/Holo-3.1-0.8B",
    mode: str = "full",
    epochs: int = 2,
    lr: float = 2e-5,
    vit_lr: float = 5e-6,
    grad_accum: int = 8,
    lora_r: int = 32,
    lora_alpha: int = 64,
    max_image_edge: int = 1920,
    use_augment: bool = True,
    grad_checkpointing: bool = False,
    save_every: int = 100,
    merge_and_save: bool = True,
    seed: int = 42,
) -> Path:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = data.load_jsonl(train_jsonl)
    if not rows:
        raise RuntimeError(f"Empty training dataset: {train_jsonl}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    processor = AutoProcessor.from_pretrained(model_id)
    base_model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=dtype,
        device_map="auto" if device == "cuda" else None,
    )
    if grad_checkpointing:
        base_model.gradient_checkpointing_enable()

    use_fused = device == "cuda"
    if mode == "full":
        # Unfreeze all 800M parameters with differential LR (lower on vision encoder ViT).
        model = base_model
        vit_params, llm_params = [], []
        for name, p in model.named_parameters():
            p.requires_grad = True
            if "visual" in name or "vision" in name:
                vit_params.append(p)
            else:
                llm_params.append(p)
        optimizer = torch.optim.AdamW(
            [{"params": vit_params, "lr": vit_lr}, {"params": llm_params, "lr": lr}],
            weight_decay=0.01,
            fused=use_fused,
        )
        print(f"[sft] Full-FT mode: vit_tensors={len(vit_params)} (lr={vit_lr}), llm_tensors={len(llm_params)} (lr={lr}), grad_ckpt={grad_checkpointing}, fused={use_fused}", flush=True)
    else:
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(base_model, lora_cfg)
        model.print_trainable_parameters()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, fused=use_fused)

    total_steps = max(1, (len(rows) * epochs) // grad_accum)
    out_dir.mkdir(parents=True, exist_ok=True)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    opt_step = 0
    running_loss = 0.0
    micro = 0

    for epoch in range(epochs):
        rng.shuffle(rows)
        for idx, row in enumerate(rows):
            with Image.open(row["image_path"]) as im:
                orig = im.convert("RGB")
            bbox = list(row["bbox"])
            if use_augment:
                orig, bbox = augment.augment_sample(orig, bbox, rng)
            orig_w, orig_h = orig.size
            image = _downscale(orig, max_image_edge)
            target_json = data_builder.format_holo_target(bbox, [orig_w, orig_h])

            prompt_msgs, full_msgs = build_sft_messages(image, row["instruction"], target_json)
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
            labels = f_in["input_ids"].clone()
            labels[:, :prompt_len] = -100

            batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in f_in.items()}
            batch["labels"] = labels.to(device)

            out = model(**batch)
            loss = out.loss / grad_accum
            loss.backward()
            running_loss += float(out.loss.item())
            micro += 1

            if micro % grad_accum == 0 or (idx == len(rows) - 1):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                # Cosine LR decay with 5% linear warmup.
                opt_step += 1
                warmup = max(1, int(0.05 * total_steps))
                if opt_step <= warmup:
                    scale = opt_step / warmup
                else:
                    prog = (opt_step - warmup) / max(1, total_steps - warmup)
                    scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
                for pg in optimizer.param_groups:
                    pg["lr"] = lr * scale

                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                if opt_step % 10 == 0 or opt_step == 1:
                    print(
                        f"[sft] epoch={epoch+1}/{epochs} step={opt_step}/{total_steps} "
                        f"loss={running_loss / max(micro, 1):.4f} lr={lr * scale:.2e}",
                        flush=True,
                    )
                    running_loss = 0.0
                    micro = 0

                if opt_step % save_every == 0:
                    ckpt = out_dir / f"adapter_step_{opt_step}"
                    model.save_pretrained(ckpt)
                    processor.save_pretrained(ckpt)

    final_dir = out_dir / ("merged_model" if mode == "full" else "adapter_final")
    model.save_pretrained(final_dir)
    processor.save_pretrained(final_dir)
    print(f"[sft] Saved final checkpoint ({mode}) -> {final_dir}", flush=True)

    if mode != "full" and merge_and_save:
        merged_dir = out_dir / "merged_model"
        merged = model.merge_and_unload()
        merged.save_pretrained(merged_dir)
        processor.save_pretrained(merged_dir)
        print(f"[sft] Saved merged standalone model -> {merged_dir}", flush=True)
        return merged_dir
    return final_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    parser.add_argument("--mode", choices=["full", "lora"], default="full")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--vit-lr", type=float, default=5e-6)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--max-image-edge", type=int, default=1920)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--grad-ckpt", action="store_true", help="enable gradient checkpointing (only needed on <24GB GPUs)")
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--no-merge", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    train_sft(
        train_jsonl=args.train_jsonl,
        out_dir=args.out_dir,
        model_id=args.model,
        mode=args.mode,
        epochs=args.epochs,
        lr=args.lr,
        vit_lr=args.vit_lr,
        grad_accum=args.grad_accum,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        max_image_edge=args.max_image_edge,
        use_augment=not args.no_augment,
        grad_checkpointing=args.grad_ckpt,
        save_every=args.save_every,
        merge_and_save=not args.no_merge,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
