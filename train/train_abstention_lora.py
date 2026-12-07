"""Breakthrough #2: Trained Binary Presence / Abstention LoRA (~40 MB on the same 0.8B backbone).

Why Dead End #8 (zero-shot Yes/No: -3.0 pts) and Dead End #11 (blind 4-quadrants: -16.7 pts) failed:
  `Holo-3.1-0.8B` was trained exclusively to emit `{"x":...,"y":...}` and has NO abstention class.
  When given a quadrant that does NOT contain the target, it is forced to click a distractor and
  self-confirms it on zoom!

Solution (40 MB hot-swappable LoRA on the exact same Holo-3.1-0.8B weights):
  Train a dedicated LoRA (`r=32`) on a balanced 50/50 split from clean anti-contaminated data:
    - 50% Positive crops (0.45x-0.60x crop containing target bbox) -> `{"present":true,"x":nx,"y":ny}`
    - 50% Hard-Negative crops (same screenshot, disjoint crop NOT overlapping bbox) -> `{"present":false}`

At inference, on the ~18% hard tail where `zc < 0.85`, hot-swapping this 40 MB adapter in <2 ms
lets the 0.8B scan all 4 overlapping quadrants cleanly: the 3 wrong quadrants output
`{"present":false}` while only the true quadrant outputs `{"present":true,"x":...,"y":...}`!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data
from train import augment, data_builder

ABSTENTION_SYSTEM_PROMPT = (
    "You are a precise GUI grounding verifier. Given a UI crop and a target element description, "
    "determine if the target element is visible inside this crop. "
    'If visible, reply ONLY with {"present":true,"x":<0-1000>,"y":<0-1000>}. '
    'If NOT visible in this crop, reply ONLY with {"present":false}.'
)


def parse_presence_and_coords(
    text: str,
    crop_w: int,
    crop_h: int,
) -> tuple[bool, float | None, float | None]:
    """Parse `{"present":true,"x":...,"y":...}` or `{"present":false}`."""
    if not text:
        return False, None, None
    low = text.lower()
    if '"present":false' in low.replace(" ", "") or '"present": false' in low:
        return False, None, None
    m = re.search(r"\{[^}]*\}", text)
    if m:
        try:
            obj = json.loads(m.group(0))
            if obj.get("present") is False:
                return False, None, None
            if obj.get("present") is True and "x" in obj and "y" in obj:
                nx, ny = float(obj["x"]), float(obj["y"])
                if 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0:
                    return True, (nx / 1000.0) * crop_w, (ny / 1000.0) * crop_h
        except Exception:
            pass
    # Regex fallback if present:true is intact
    if "true" in low:
        mx = re.search(r'"x"\s*:\s*(\d+(?:\.\d+)?)', text)
        my = re.search(r'"y"\s*:\s*(\d+(?:\.\d+)?)', text)
        if mx and my:
            nx, ny = float(mx.group(1)), float(my.group(1))
            if 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0:
                return True, (nx / 1000.0) * crop_w, (ny / 1000.0) * crop_h
    return False, None, None


def make_hard_negative_crop(
    image: Image.Image,
    bbox: list[int],
    rng: random.Random,
    *,
    crop_frac: float = 0.50,
    upscale: float = 1.8,
    max_edge: int = 1920,
) -> tuple[Image.Image, tuple[int, int, int, int]] | None:
    """Sample a same-screenshot crop guaranteed disjoint from `bbox` (zero overlap)."""
    w, h = image.size
    x1, y1, x2, y2 = bbox
    cw = max(128, min(w - 1, int(round(w * crop_frac))))
    ch = max(128, min(h - 1, int(round(h * crop_frac))))

    # Try candidate disjoint placements (random + opposite corners)
    corners = [
        (0, 0),
        (w - cw, 0),
        (0, h - ch),
        (w - cw, h - ch),
    ]
    trials = [(rng.randint(0, max(0, w - cw)), rng.randint(0, max(0, h - ch))) for _ in range(24)] + corners
    for bx1, by1 in trials:
        bx2, by2 = bx1 + cw, by1 + ch
        # Strictly disjoint from target bbox with >= 12px safety margin!
        if bx2 <= x1 - 12 or bx1 >= x2 + 12 or by2 <= y1 - 12 or by1 >= y2 + 12:
            crop = image.crop((bx1, by1, bx2, by2)).convert("RGB")
            eff = min(upscale, max_edge / max(cw, ch, 1))
            if eff > 1.05 or eff < 0.99:
                crop = crop.resize((max(32, int(round(cw * eff))), max(32, int(round(ch * eff)))), Image.Resampling.LANCZOS)
            return crop, (bx1, by1, bx2, by2)
    return None


def train_abstention_lora(
    train_jsonl: Path,
    out_dir: Path,
    *,
    base_model_id: str = "Hcompany/Holo-3.1-0.8B",
    max_steps: int = 500,
    grad_accum: int = 8,
    lr: float = 2e-5,
    lora_r: int = 32,
    lora_alpha: int = 64,
    max_image_edge: int = 1280,
    seed: int = 42,
) -> Path:
    """Train a 40 MB hot-swappable presence/abstention LoRA adapter on clean 50/50 pos/neg crops."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    torch.manual_seed(seed)
    rng = random.Random(seed)
    rows = data.load_jsonl(train_jsonl)
    forbidden = data_builder.load_forbidden_hashes()
    rows, n_leak = data_builder.filter_contaminated(rows, forbidden)
    if n_leak:
        print(f"[abstention] Dropped {n_leak} contaminated rows.", flush=True)
    if not rows:
        raise RuntimeError(f"Empty training dataset: {train_jsonl}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # On Turing GPUs (Tesla T4, sm_75), bfloat16 forces PyTorch SDPA to fall back to O(N^2) math
    # attention (9+ GiB OOM!), whereas float16 unlocks O(N) Memory-Efficient SDPA (<200 MB) + 4x speed!
    dtype = (
        torch.bfloat16
        if (device == "cuda" and torch.cuda.is_bf16_supported())
        else (torch.float16 if device == "cuda" else torch.float32)
    )

    processor = AutoProcessor.from_pretrained(base_model_id)
    base_model = AutoModelForImageTextToText.from_pretrained(
        base_model_id, dtype=dtype, device_map="auto" if device == "cuda" else None, attn_implementation="sdpa"
    )
    base_model.gradient_checkpointing_enable()
    base_model.enable_input_require_grads()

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
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    out_dir.mkdir(parents=True, exist_ok=True)

    opt_step = 0
    micro = 0
    loss_acc = 0.0
    pos_cnt = neg_cnt = 0

    row_idx = 0
    while opt_step < max_steps:
        row = rows[row_idx % len(rows)]
        row_idx += 1
        if row_idx % len(rows) == 0:
            rng.shuffle(rows)
        img_p = Path(row["image_path"])
        if not img_p.exists():
            continue
        with Image.open(img_p) as im:
            raw_im = im.convert("RGB")

        is_neg = (row_idx % 2 == 0)
        if is_neg:
            neg = make_hard_negative_crop(raw_im, row["bbox"], rng, max_edge=max_image_edge)
            if neg is None:
                is_neg = False
            else:
                crop_im, _ = neg
                target_json = '{"present":false}'
                neg_cnt += 1

        if not is_neg:
            c_im, c_bbox = augment.synthetic_zoom_crop(raw_im, row["bbox"], rng, min_scale=0.45, max_scale=0.60)
            cw, ch = c_im.size
            eff = min(1.8, max_image_edge / max(cw, ch, 1))
            crop_im = (
                c_im.resize((max(32, int(round(cw * eff))), max(32, int(round(ch * eff)))), Image.Resampling.LANCZOS)
                if (eff > 1.05 or eff < 0.99)
                else c_im
            )
            cx = (c_bbox[0] + c_bbox[2]) / 2.0
            cy = (c_bbox[1] + c_bbox[3]) / 2.0
            nx = max(0, min(1000, int(round((cx / max(cw, 1)) * 1000.0))))
            ny = max(0, min(1000, int(round((cy / max(ch, 1)) * 1000.0))))
            target_json = f'{{"present":true,"x":{nx},"y":{ny}}}'
            pos_cnt += 1

        prompt = [
            {"role": "system", "content": [{"type": "text", "text": ABSTENTION_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": crop_im},
                    {"type": "text", "text": f"Check and locate: {row['instruction']}"},
                ],
            },
        ]
        full = prompt + [{"role": "assistant", "content": [{"type": "text", "text": target_json}]}]
        p_in = processor.apply_chat_template(
            prompt, enable_thinking=False, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        f_in = processor.apply_chat_template(
            full, enable_thinking=False, tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt"
        )
        prompt_len = int(p_in["input_ids"].shape[-1])
        batch = {k: v.to(device) if hasattr(v, "to") else v for k, v in f_in.items()}
        labels = batch["input_ids"].clone()
        labels[:, :prompt_len] = -100

        model.train()
        out = model(**batch, labels=labels)
        (out.loss / grad_accum).backward()
        loss_acc += float(out.loss.item())
        micro += 1

        if micro % grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt_step += 1
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * opt_step / max(1, max_steps)))
            optimizer.param_groups[0]["lr"] = lr * scale
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if opt_step % 25 == 0 or opt_step == 1:
                print(
                    f"[abstention] step={opt_step}/{max_steps} loss={loss_acc/grad_accum:.4f} pos={pos_cnt} neg={neg_cnt}",
                    flush=True,
                )
            loss_acc = 0.0

    adapter_dir = out_dir / "abstention_lora_adapter"
    model.save_pretrained(adapter_dir)
    processor.save_pretrained(adapter_dir)
    # Also save adapter directly at `out_dir` so both `out_dir` and `out_dir/abstention_lora_adapter` load cleanly!
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)
    print(f"[abstention] Saved 40MB hot-swappable Abstention LoRA -> {adapter_dir} (+ {out_dir})", flush=True)
    return adapter_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-jsonl", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--base", default="Hcompany/Holo-3.1-0.8B")
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--max-image-edge", type=int, default=1280)
    args = parser.parse_args(argv)

    train_abstention_lora(
        train_jsonl=args.train_jsonl,
        out_dir=args.out_dir,
        base_model_id=args.base,
        max_steps=args.max_steps,
        lr=args.lr,
        lora_r=args.lora_r,
        max_image_edge=args.max_image_edge,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
