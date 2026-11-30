"""Cross-Tokenizer Data-Space Distillation Teacher: Alibaba mPLUG/GUI-Owl-1.5-32B-Instruct (80.3% SS-Pro).

Why Data-Space?
  `mPLUG/GUI-Owl-1.5-32B-Instruct` is built on `Qwen3-VL` (`vocab_size=151,936`), whereas
  `Hcompany/Holo-3.1-0.8B` is built on `Qwen3.5` (`vocab_size=248,320`). Direct token-level
  KL is impossible across mismatched vocabularies, so we bridge the two worlds cleanly:
    1. Load clean, SHA-256 anti-contaminated high-resolution desktop training pools (prioritizing
       micro & small UI targets `< 0.25%` screen area where 0.8B models struggle most).
    2. Query `mPLUG/GUI-Owl-1.5-32B-Instruct` (4-bit NF4, ~18 GB VRAM) using its official
       `X-PLUG/MobileAgent` `computer_use` [0, 1000] grounding prompt.
    3. Strict Verification Gate: keep ONLY clicks that land strictly inside the ground-truth
       `bbox`, storing GUI-Owl-1.5-32B's exact human-grade click point as `teacher_click_xy`.
    4. Feed the verified dataset straight into `train/distill_v2_opd.py --teacher Hcompany/Holo4-27B
       --copd --taid` so Holo-3.1-0.8B absorbs BOTH GUI-Owl-1.5-32B's target localization AND
       Holo4-27B's white-box logits & hidden representations!
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data, metrics
from strategies.adaptive_zoom import _downscale
from train import data_builder

# Official X-PLUG/MobileAgent v3.5 grounding system prompt (1000x1000 normalized coords).
GUI_OWL_SYSTEM_PROMPT = (
    '# Tools\n\n'
    'You may call one or more functions to assist with the user query.\n\n'
    'You are provided with function signatures within <tools></tools> XML tags:\n'
    '<tools>\n'
    '{"type": "function", "function": {"name": "computer_use", '
    '"description": "Use a mouse to interact with a computer.\\n'
    '* The screen\'s resolution is 1000x1000.\\n'
    '* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. '
    'Don\'t click boxes on their edges unless asked.\\n'
    '* don\'t use any other computer use tool like type, key, scroll, left_click_drag and so on.\\n'
    '* you can only use the left_click and mouse_move action to interact with the computer.", '
    '"parameters": {"properties": {"action": {"description": "The action to perform.", '
    '"enum": ["mouse_move", "left_click"], "type": "string"}, '
    '"coordinate": {"description": "(x, y): The x and y coordinates in [0, 1000].", "type": "array"}}, '
    '"required": ["action"], "type": "object"}}}\n'
    '</tools>\n\n'
    'For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n'
    '<tool_call>\n'
    '{"name": <function-name>, "arguments": <args-json-object>}\n'
    '</tool_call>\n'
)


def parse_gui_owl_coords(text: str, img_w: int, img_h: int) -> tuple[float | None, float | None]:
    """Parse GUI-Owl-1.5 `<tool_call>` `coordinate: [x, y]` in [0, 1000] to pixel coordinates."""
    if not text:
        return None, None
    # 1. Try explicit JSON inside <tool_call>...</tool_call>
    m = re.search(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
            args = obj.get("arguments", obj)
            coord = args.get("coordinate") or args.get("point")
            if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                nx, ny = float(coord[0]), float(coord[1])
                if 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0:
                    return (nx / 1000.0) * img_w, (ny / 1000.0) * img_h
        except Exception:
            pass
    # 2. Fallback regex for `"coordinate": [x, y]`
    m2 = re.search(r'"coordinate"\s*:\s*\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]', text)
    if m2:
        nx, ny = float(m2.group(1)), float(m2.group(2))
        if 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0:
            return (nx / 1000.0) * img_w, (ny / 1000.0) * img_h
    return None, None


def prioritize_micro_icons(
    rows: list[dict[str, Any]],
    *,
    max_rows: int = 2500,
    micro_area_thresh: float = 0.0025,
) -> list[dict[str, Any]]:
    """Order training rows so micro/small UI targets (< 0.25% screen area) come first."""
    def _area(r: dict[str, Any]) -> float:
        w, h = r.get("img_size") or [1920, 1080]
        x1, y1, x2, y2 = r.get("bbox") or [0, 0, 1, 1]
        return max(0.0, float(x2 - x1) * float(y2 - y1)) / max(float(w * h), 1.0)

    micro = [r for r in rows if _area(r) <= micro_area_thresh]
    rest = [r for r in rows if _area(r) > micro_area_thresh]
    micro.sort(key=_area)
    selected = micro[:max_rows]
    if len(selected) < max_rows:
        selected.extend(rest[: max_rows - len(selected)])
    return selected


def run_gui_owl_relabel(
    input_jsonl: Path,
    out_jsonl: Path,
    *,
    teacher_id: str = "mPLUG/GUI-Owl-1.5-32B-Instruct",
    max_samples: int = 2500,
    load_4bit: bool = True,
    max_image_edge: int = 1920,
    keep_fallback_gt: bool = True,
) -> dict[str, Any]:
    """Query GUI-Owl-1.5-32B-Instruct to verify & refine click centers on clean desktop data."""
    import torch
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    rows = data.load_jsonl(input_jsonl)
    forbidden = data_builder.load_forbidden_hashes()
    rows, n_leak = data_builder.filter_contaminated(rows, forbidden)
    if n_leak > 0:
        print(f"[gui_owl] Dropped {n_leak} contaminated rows (SHA-256 guard).", flush=True)

    candidates = prioritize_micro_icons(rows, max_rows=max_samples)
    print(f"[gui_owl] Selected {len(candidates)} prioritized desktop rows (micro-icons first).", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    processor = AutoProcessor.from_pretrained(teacher_id)
    if load_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig
        qcfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            teacher_id, quantization_config=qcfg, device_map="auto"
        )
    else:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            teacher_id, dtype=dtype, device_map="auto" if device == "cuda" else None
        )
    model.eval()

    verified_rows: list[dict[str, Any]] = []
    owl_hits = 0
    owl_parse_ok = 0

    for idx, row in enumerate(candidates, 1):
        img_p = Path(row["image_path"])
        if not img_p.exists():
            continue
        with Image.open(img_p) as im:
            raw_im = im.convert("RGB")
        ow, oh = raw_im.size
        im_in = _downscale(raw_im, max_image_edge)

        messages = [
            {"role": "system", "content": [{"type": "text", "text": GUI_OWL_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im_in},
                    {"type": "text", "text": f"Click the UI element described as: {row['instruction']}"},
                ],
            },
        ]
        inputs = processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        )
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
        p_len = int(inputs["input_ids"].shape[-1])

        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        gen_text = processor.decode(out_ids[0, p_len:], skip_special_tokens=True).strip()
        px, py = parse_gui_owl_coords(gen_text, ow, oh)
        if px is not None and py is not None:
            owl_parse_ok += 1
            if metrics.point_in_bbox(px, py, row["bbox"]):
                owl_hits += 1
                new_row = dict(row)
                new_row["teacher_click_xy"] = [round(px, 2), round(py, 2)]
                new_row["teacher_source"] = teacher_id
                verified_rows.append(new_row)
            elif keep_fallback_gt:
                verified_rows.append(dict(row))
        elif keep_fallback_gt:
            verified_rows.append(dict(row))

        if idx % 50 == 0 or idx == len(candidates):
            print(
                f"[gui_owl] {idx}/{len(candidates)} parse={owl_parse_ok}/{idx} "
                f"verified_hits={owl_hits}/{idx} ({owl_hits/idx*100:.1f}%) kept={len(verified_rows)}",
                flush=True,
            )

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    data.write_jsonl(out_jsonl, verified_rows)
    summary = {
        "teacher_id": teacher_id,
        "processed": len(candidates),
        "owl_parse_ok": owl_parse_ok,
        "owl_verified_hits": owl_hits,
        "owl_hit_rate": owl_hits / max(len(candidates), 1),
        "out_rows": len(verified_rows),
        "out_jsonl": str(out_jsonl),
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--in-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--teacher", default="mPLUG/GUI-Owl-1.5-32B-Instruct")
    parser.add_argument("--max-samples", type=int, default=2500)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--strict-only", action="store_true", help="Drop rows where GUI-Owl misses instead of keeping GT center")
    parser.add_argument("--max-image-edge", type=int, default=1920)
    args = parser.parse_args(argv)

    run_gui_owl_relabel(
        input_jsonl=args.in_jsonl,
        out_jsonl=args.out_jsonl,
        teacher_id=args.teacher,
        max_samples=args.max_samples,
        load_4bit=not args.no_4bit,
        max_image_edge=args.max_image_edge,
        keep_fallback_gt=not args.strict_only,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
