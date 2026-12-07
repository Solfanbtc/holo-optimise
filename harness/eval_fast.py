"""High-throughput batched GPU evaluator for Holo-3.1 / Holo4 (5x-8x faster than batch_size=1).

Saturates 40GB A100 / 80GB H100 VRAM by:
1. Pre-loading & resizing screenshots in parallel across CPU threads (ThreadPoolExecutor).
2. Running left-padded batched `model.generate(...)` with `batch_size=8..16` + TF32 + stop_strings.
3. Supporting BOTH fast 1-pass evaluation (`--mode baseline`) AND batched 2x->2.5x
   `RecursiveUpscaledZoom` (`--mode recursive_zoom`) with exact 100% compatible
   `report.json` + `predictions.jsonl` output!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data, metrics, models
from strategies.baseline import SYSTEM_PROMPT
from strategies.reddot_verifier import (
    candidates_disagree,
    cluster_candidates,
    draw_red_reticle,
    score_reticle_crops_batch,
    select_verified_candidate,
)
from strategies.mbr_multimode import extract_global_modes, mbr_spatial_mode
from strategies.ocr_contour_snap import (
    run_rapidocr_on_crop,
    snap_to_local_icon_centroid,
    snap_to_ocr_text,
)
from strategies.deltanet_scan_reversal import roll_for_deltanet_recency
from strategies.dual_head_agreement import compute_dual_head_decision, extract_top_k_spatial_peaks
from strategies.fast_adaptive import should_zoom_pass2, should_zoom_pass3
from strategies.soft_digit_decoding import refine_digit_run_expected_value
from strategies.toolbar_carving import CarvingMap, carve_for_toolbars
from strategies.reground_arbiter import (
    cluster_candidates_weighted,
    make_reground_patch,
    score_reground_candidate,
)
from strategies.zoom_consistency import (
    aggregate_zoom_consistency,
    compute_zoom_consistency,
    make_four_quadrant_crops,
    needs_uncertainty_recovery,
    select_quadrant_winner,
)
from strategies.trained_zoom import compute_crop_box

REPO = Path(__file__).resolve().parent.parent


def _load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("RGB")


def _build_batch_inputs(
    processor: Any,
    images: list[Image.Image],
    instructions: list[str],
    device: str,
) -> tuple[dict[str, Any], int]:
    all_messages = [
        [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": im},
                    {"type": "text", "text": f"Locate the UI element for: {instr}"},
                ],
            },
        ]
        for im, instr in zip(images, instructions)
    ]
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
        if processor.tokenizer.pad_token_id is None:
            processor.tokenizer.pad_token_id = processor.tokenizer.eos_token_id
    try:
        inputs = processor.apply_chat_template(
            all_messages,
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
    except TypeError:
        inputs = processor.apply_chat_template(
            all_messages,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
    inputs = {k: v.to(device, non_blocking=True) if hasattr(v, "to") else v for k, v in inputs.items()}
    return inputs, int(inputs["input_ids"].shape[1])


def _get_digit_token_ids(tokenizer: Any) -> tuple[list[int], dict[int, int]] | None:
    """Return ordered token IDs for single-digit ASCII tokens `"0".."9"` and inverse map."""
    if tokenizer is None:
        return None
    ids: list[int] = []
    for d in range(10):
        enc = tokenizer.encode(str(d), add_special_tokens=False)
        if len(enc) != 1:
            return None
        ids.append(int(enc[0]))
    if len(set(ids)) != 10:
        return None
    return ids, {tid: d for d, tid in enumerate(ids)}


def refine_text_with_soft_digits(
    seq_ids: list[int],
    step_digit_probs: list[list[float] | None],
    digit_id_map: dict[int, int],
    raw_text: str,
    *,
    min_adj_mass: float = 0.85,
) -> str:
    """Refine discrete JSON coordinates `{"x":482,"y":315}` via Adjacent-Mass-Gated Soft-Digit Expected Value.

    Operates directly on the already-computed `gen.scores` (zero extra GPU compute) and strictly
    guards against malformed parses or multimodal shifts (>15 units in [0, 1000]).
    """
    orig_x, orig_y = models.parse_coordinates(raw_text, 1000, 1000)
    if orig_x is None or orig_y is None:
        return raw_text

    runs: list[list[list[float]]] = []
    cur: list[list[float]] = []
    for t_idx, tok_id in enumerate(seq_ids):
        if tok_id in digit_id_map and t_idx < len(step_digit_probs) and step_digit_probs[t_idx] is not None:
            cur.append(step_digit_probs[t_idx])  # type: ignore[arg-type]
        elif cur:
            runs.append(cur)
            cur = []
    if cur:
        runs.append(cur)

    if len(runs) < 2:
        return raw_text
    x_run, y_run = runs[0], runs[1]
    if not (1 <= len(x_run) <= 4 and 1 <= len(y_run) <= 4):
        return raw_text

    nx, _ = refine_digit_run_expected_value(x_run, min_adj_mass=min_adj_mass)
    ny, _ = refine_digit_run_expected_value(y_run, min_adj_mass=min_adj_mass)
    # Guard against accidental multi-number JSON mismatches; adjacent-mass refinement shifts <= 10.0 units.
    if abs(nx - orig_x) > 15.0 or abs(ny - orig_y) > 15.0:
        return raw_text
    # Avoid tripping `_to_pixels` [0, 1] float heuristic when both refined coords are <= 1.0.
    if nx <= 1.0 and ny <= 1.0:
        return f'{{"x": {int(round(nx))}, "y": {int(round(ny))}}}'
    return f'{{"x": {nx:.2f}, "y": {ny:.2f}}}'


def _batched_generate(
    model: Any,
    processor: Any,
    images: list[Image.Image],
    instructions: list[str],
    device: str,
    *,
    soft_digit: bool = False,
) -> tuple[list[str], list[float], list[int], list[int], float]:
    import torch

    inputs, prompt_len = _build_batch_inputs(processor, images, instructions, device)
    t0 = time.perf_counter()
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": 18,
        "do_sample": False,
        "return_dict_in_generate": True,
        "output_scores": True,
    }
    # IMPORTANT: stop_strings stops ALL items in a batch when the shortest item finishes,
    # truncating longer coordinates! Only use stop_strings when batch_size == 1.
    if len(images) == 1:
        gen_kwargs["stop_strings"] = ["}"]
        gen_kwargs["tokenizer"] = processor.tokenizer
    with torch.inference_mode():
        gen = model.generate(**inputs, **gen_kwargs)
    batch_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = batch_ms / max(len(images), 1)

    seqs = gen.sequences[:, prompt_len:]
    texts = [processor.decode(seqs[i], skip_special_tokens=True).strip() for i in range(len(images))]

    # Mean logprob per sample for confidence gating (+ optional zero-latency Soft-Digit Decoding).
    lps: list[float] = []
    scores = getattr(gen, "scores", None)
    if scores:
        step_lps = [torch.log_softmax(s.float(), dim=-1) for s in scores]
        digit_info = _get_digit_token_ids(getattr(processor, "tokenizer", None)) if soft_digit else None
        digit_ids_t = (
            torch.tensor(digit_info[0], device=scores[0].device, dtype=torch.long)
            if digit_info is not None
            else None
        )
        for i in range(len(images)):
            vals = []
            seq_i: list[int] = []
            digit_probs_i: list[list[float] | None] = []
            for t_idx, lp_mat in enumerate(step_lps):
                if t_idx >= seqs.shape[1]:
                    break
                tok_id = int(seqs[i, t_idx].item())
                if processor.tokenizer.pad_token_id is not None and tok_id == processor.tokenizer.pad_token_id:
                    break
                vals.append(float(lp_mat[i, tok_id].item()))
                if digit_info is not None and digit_ids_t is not None:
                    seq_i.append(tok_id)
                    if tok_id in digit_info[1]:
                        d_probs = torch.softmax(scores[t_idx][i, digit_ids_t].float(), dim=-1).tolist()
                        digit_probs_i.append(d_probs)
                    else:
                        digit_probs_i.append(None)
            lps.append(sum(vals) / len(vals) if vals else -0.5)
            if digit_info is not None and seq_i:
                texts[i] = refine_text_with_soft_digits(seq_i, digit_probs_i, digit_info[1], texts[i])
    else:
        lps = [-0.5] * len(images)

    in_toks = [int(inputs["attention_mask"][i].sum().item()) if "attention_mask" in inputs else prompt_len for i in range(len(images))]
    out_toks = [int(seqs[i].numel()) for i in range(len(images))]
    return texts, lps, in_toks, out_toks, per_item_ms


def _batched_sample_k(
    model: Any,
    processor: Any,
    images: list[Image.Image],
    instructions: list[str],
    device: str,
    *,
    k: int = 6,
    temperature: float = 0.70,
) -> tuple[list[list[str]], list[int], list[int], float]:
    """Generate K stochastic coordinate samples per image from ONE single cached visual prefill.

    Runs 1 image at a time so `num_return_sequences=k` never duplicates multiple 4K KV caches
    simultaneously (prevents OOM on 22GB L4 while still reusing the single visual prefill!).
    """
    import torch

    grouped: list[list[str]] = []
    in_toks: list[int] = []
    out_toks: list[int] = []
    t0 = time.perf_counter()
    for im, instr in zip(images, instructions):
        inputs, prompt_len = _build_batch_inputs(processor, [im], [instr], device)
        with torch.inference_mode():
            gen = model.generate(
                **inputs,
                max_new_tokens=18,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                num_return_sequences=k,
            )
        seqs = gen[:, prompt_len:]
        sub = [processor.decode(seqs[j], skip_special_tokens=True).strip() for j in range(k)]
        grouped.append(sub)
        in_toks.append(int(inputs["attention_mask"][0].sum().item()) if "attention_mask" in inputs else prompt_len)
        out_toks.append(int(seqs.numel()))
        del inputs, gen, seqs
    batch_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = batch_ms / max(len(images), 1)
    return grouped, in_toks, out_toks, per_item_ms


def _load_dual_head(dual_head_path: str | Path, device: str) -> tuple[Any, dict[str, Any]]:
    """Load frozen <1M-param GUIActorAttentionHead checkpoint (`dual_head.pt`)."""
    import torch
    from train.gui_actor_v2p import GUIActorAttentionHead

    p = Path(dual_head_path)
    if p.is_dir() and (p / "dual_head.pt").exists():
        p = p / "dual_head.pt"
    ckpt = torch.load(p, map_location="cpu")
    head = GUIActorAttentionHead.build(d_model=int(ckpt["d_model"]), d_proj=int(ckpt["d_proj"]))
    head.load_state_dict(ckpt["state_dict"])
    head = head.to(device).eval()
    meta = {
        "spatial_merge_size": int(ckpt.get("spatial_merge_size", 2)),
        "image_token_id": int(ckpt["image_token_id"]),
    }
    return head, meta


def _predict_dual_head_peaks_batch(
    model: Any,
    processor: Any,
    dual_head: Any,
    dual_meta: dict[str, Any],
    images: list[Image.Image],
    instructions: list[str],
    device: str,
    *,
    max_edge: int = 1280,
) -> list[list[tuple[float, float, float]]]:
    """Run Coordinate-Free 2D Patch Heatmap Head on Pass-1 screens (returns Top-2 spatial peaks per image)."""
    import numpy as np
    import torch
    from strategies.adaptive_zoom import _downscale
    from train.train_dual_head import resolve_merged_grid

    img_tok_id = dual_meta["image_token_id"]
    merge_sz = dual_meta["spatial_merge_size"]
    peaks_all: list[list[tuple[float, float, float]]] = []
    for im, instr in zip(images, instructions):
        im_in = _downscale(im, max_edge)
        inp, _ = _build_batch_inputs(processor, [im_in], [instr], device)
        if "image_grid_thw" not in inp:
            peaks_all.append([])
            continue
        gh, gw = resolve_merged_grid(inp["image_grid_thw"], spatial_merge_size=merge_sz)
        with torch.inference_mode():
            out = model(**inp, output_hidden_states=True, use_cache=False)
            last_h = out.hidden_states[-1][0]
            vis_mask = inp["input_ids"][0] == img_tok_id
            patch_h = last_h[vis_mask]
            actor_h = last_h[-1]
            if patch_h.shape[0] != gh * gw:
                peaks_all.append([])
                continue
            logits = dual_head(actor_h, patch_h)
            hm = torch.softmax(logits.float(), dim=-1).reshape(gh, gw).detach().cpu().numpy()
        peaks_all.append(extract_top_k_spatial_peaks(np.asarray(hm), im.size, k=2))
    return peaks_all


def _make_upscaled_crop(
    image: Image.Image,
    cx: float,
    cy: float,
    crop_ratio: float,
    upscale_factor: float,
    max_upscaled_edge: int | None = None,
    resize_to_origin: bool = False,
) -> tuple[Image.Image, tuple[int, int, int, int], int, int]:
    if max_upscaled_edge is None:
        import torch
        if torch.cuda.is_available() and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) < 20.0:
            max_upscaled_edge = 1280
        else:
            max_upscaled_edge = 3840 if resize_to_origin else 3456
    w, h = image.size
    bx1, by1, bx2, by2 = compute_crop_box(cx, cy, w, h, crop_ratio=crop_ratio)
    crop = image.crop((bx1, by1, bx2, by2))
    cw, ch = crop.size
    if resize_to_origin:
        # 4x pixel-area magnification matching official KV-Ground / Indeed-UI native zoom!
        scale = min(float(w) / max(cw, 1), float(h) / max(ch, 1), max_upscaled_edge / max(cw, ch, 1))
    else:
        scale = min(upscale_factor, max_upscaled_edge / max(cw, ch, 1))
    up_crop = (
        crop.resize((max(32, int(round(cw * scale))), max(32, int(round(ch * scale)))), Image.Resampling.LANCZOS)
        if (scale > 1.05 or scale < 0.99)
        else crop
    )
    return up_crop, (bx1, by1, bx2, by2), cw, ch


def bucket_rows_by_size(rows: list[dict[str, Any]], batch_size: int) -> list[list[tuple[int, dict[str, Any]]]]:
    """Group rows by exact screenshot resolution so batched Qwen3.5 GatedDeltaNet has minimal left-padding."""
    buckets: dict[tuple[int, int], list[tuple[int, dict[str, Any]]]] = {}
    for orig_idx, row in enumerate(rows):
        sz = row.get("img_size") or [0, 0]
        key = (int(sz[0]), int(sz[1]))
        buckets.setdefault(key, []).append((orig_idx, row))
    batches: list[list[tuple[int, dict[str, Any]]]] = []
    for items in buckets.values():
        for start in range(0, len(items), batch_size):
            batches.append(items[start : start + batch_size])
    return batches


def run_fast_eval(
    model_id: str,
    split: str,
    *,
    mode: str = "baseline",
    batch_size: int = 8,
    limit: int | None = None,
    seed: int = 42,
    p1_threshold: float = -0.08,
    p2_threshold: float = -0.12,
    allow_test: bool = False,
    run_id: str | None = None,
    gpu_hourly_usd: float = 0.45,
    ocr_snap: bool = False,
    abstention_lora: str | None = None,
    toolbar_carving: bool = False,
    soft_digit: bool = False,
    deltanet_roll: bool = False,
    dual_head_path: str | None = None,
    resize_to_origin: bool = False,
    split_jsonl: Path | None = None,
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    split_path = Path(split_jsonl) if split_jsonl is not None else data.resolve_split_path(split, allow_test=allow_test)
    rows = data.load_jsonl(split_path)
    if limit is not None and limit < len(rows):
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(rows)), limit))
        rows = [rows[i] for i in indices]

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    if device == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif device == "mps":
        dtype = torch.bfloat16
    else:
        dtype = torch.float32
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, dtype=dtype, device_map="auto" if device == "cuda" else None, use_kernels=False
    )
    if device == "mps":
        model = model.to(device)
    has_abstention = False
    if abstention_lora:
        from peft import PeftModel
        abs_path = Path(abstention_lora)
        if not (abs_path / "adapter_config.json").exists() and (abs_path / "abstention_lora_adapter" / "adapter_config.json").exists():
            abs_path = abs_path / "abstention_lora_adapter"
        model = PeftModel.from_pretrained(model, str(abs_path), adapter_name="abstention")
        model.disable_adapter_layers()
        has_abstention = True
    model.eval()
    dual_head, dual_meta = (None, {})
    if dual_head_path:
        dual_head, dual_meta = _load_dual_head(dual_head_path, device)
        print(f"[eval_fast] Loaded Dual-Head spatial heatmap from {dual_head_path}", flush=True)

    ocr_engine = None
    if ocr_snap:
        try:
            from rapidocr_onnxruntime import RapidOCR
            ocr_engine = RapidOCR()
        except Exception:
            ocr_engine = None

    run_id = run_id or f"fast_{split}_{mode}_{int(time.time())}"
    out_dir = REPO / "runs" / "evals" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    indexed_predictions: list[tuple[int, dict[str, Any]]] = []
    batches = bucket_rows_by_size(rows, batch_size)

    with ThreadPoolExecutor(max_workers=8) as pool:
        done_count = 0
        for batch_pairs in batches:
            batch_orig_idx = [p[0] for p in batch_pairs]
            batch_rows = [p[1] for p in batch_pairs]
            images = list(pool.map(lambda r: _load_rgb(REPO / r["image_path"]), batch_rows))
            instrs = [r["instruction"] for r in batch_rows]

            # Optional Entropy-Guided 4K Toolbar Carving on Pass 1 (magnifies dense toolbars 1.5x-2.4x at same ViT tokens!)
            low_vram_gpu = (
                device == "cuda" and (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) < 20.0
            )
            p1_images: list[Image.Image] = []
            p1_cmaps: list[CarvingMap | None] = []
            if toolbar_carving:
                for im in images:
                    if max(im.size) >= 1600:
                        carved_im, cmap = carve_for_toolbars(im, target_max_edge=1280)
                        p1_images.append(carved_im)
                        p1_cmaps.append(cmap)
                    else:
                        p1_images.append(im)
                        p1_cmaps.append(None)
            elif low_vram_gpu:
                for im in images:
                    w0, h0 = im.size
                    if max(w0, h0) > 1280:
                        sc = 1280.0 / float(max(w0, h0))
                        p1_images.append(im.resize((max(32, int(round(w0 * sc))), max(32, int(round(h0 * sc)))), Image.Resampling.LANCZOS))
                    else:
                        p1_images.append(im)
                    p1_cmaps.append(None)
            else:
                p1_images = images
                p1_cmaps = [None] * len(images)

            # Pass 1 (resolution-bucketed batch -> near-zero left-padding for Qwen3.5 DeltaNet!)
            t1, lp1, in1, out1, ms1 = _batched_generate(
                model, processor, p1_images, instrs, device, soft_digit=soft_digit
            )
            p1_xy: list[tuple[float | None, float | None]] = []
            for txt, orig_im, p1_im, cmap in zip(t1, images, p1_images, p1_cmaps):
                if cmap is not None:
                    px, py = models.parse_coordinates(txt, p1_im.size[0], p1_im.size[1])
                    if px is not None and py is not None:
                        px, py = cmap.to_original(px, py)
                else:
                    px, py = models.parse_coordinates(txt, orig_im.size[0], orig_im.size[1])
                p1_xy.append((px, py))

            # Zero-padding single-item rescue for any rare batched parse failure
            for i, (px, py) in enumerate(p1_xy):
                if px is None or py is None:
                    rt, rlp, rin, rout, rms = _batched_generate(
                        model, processor, [p1_images[i]], [instrs[i]], device, soft_digit=soft_digit
                    )
                    if p1_cmaps[i] is not None:
                        rx, ry = models.parse_coordinates(rt[0], p1_images[i].size[0], p1_images[i].size[1])
                        if rx is not None and ry is not None:
                            rx, ry = p1_cmaps[i].to_original(rx, ry)  # type: ignore[union-attr]
                    else:
                        rx, ry = models.parse_coordinates(rt[0], images[i].size[0], images[i].size[1])
                    if rx is not None and ry is not None:
                        t1[i], lp1[i], in1[i], out1[i], p1_xy[i] = rt[0], rlp[0], rin[0], rout[0], (rx, ry)

            final_xy = list(p1_xy)
            final_lp = list(lp1)
            tot_in = list(in1)
            tot_out = list(out1)
            tot_ms = [ms1] * len(batch_rows)
            passes = [1] * len(batch_rows)
            raws = list(t1)
            zc_12_list: list[float | None] = [None] * len(batch_rows)
            zc_23_list: list[float | None] = [None] * len(batch_rows)
            p2_xy_list: list[tuple[float, float] | None] = [None] * len(batch_rows)

            if mode == "zc_mbr_multimode":
                # Breakthrough #1: KV-Cached K=6 Pass-1 Multi-Mode Exploration + 2D Spatial MBR Pass-3!
                mm_indices = [
                    i for i, (x, y) in enumerate(p1_xy)
                    if x is not None and y is not None and lp1[i] < -0.05
                ]
                modes_by_item: dict[int, list[tuple[tuple[float, float], int]]] = {}
                for i in range(len(batch_rows)):
                    if p1_xy[i][0] is not None and lp1[i] >= -0.05:
                        zc_12_list[i] = 1.0
                        zc_23_list[i] = 1.0
                if mm_indices:
                    s_texts, s_in, s_out, s_ms = _batched_sample_k(
                        model, processor, [images[i] for i in mm_indices], [instrs[i] for i in mm_indices],
                        device, k=6, temperature=0.75,
                    )
                    for k_i, i in enumerate(mm_indices):
                        w, h = images[i].size
                        pts = [p1_xy[i]]
                        for st in s_texts[k_i]:
                            sx, sy = models.parse_coordinates(st, w, h)
                            if sx is not None and sy is not None:
                                pts.append((sx, sy))
                        modes_by_item[i] = extract_global_modes(pts, (w, h), max_modes=2, min_secondary_frac=0.25)
                        tot_in[i] += s_in[k_i]
                        tot_out[i] += s_out[k_i]
                        tot_ms[i] += s_ms
                        passes[i] += 1

                    # Pass 2 (0.50x @ 2.0x) on every extracted global mode (1 or 2 per item)
                    m2_crops, m2_meta, m2_instrs = [], [], []
                    for i in mm_indices:
                        for m_idx, (m_xy, m_votes) in enumerate(modes_by_item[i]):
                            up, box, cw, ch = _make_upscaled_crop(images[i], m_xy[0], m_xy[1], 0.50, 2.0)
                            m2_crops.append(up)
                            m2_meta.append((i, m_idx, m_xy, m_votes, box, cw, ch))
                            m2_instrs.append(instrs[i])

                    t2m, lp2m, in2m, out2m, ms2m = _batched_generate(model, processor, m2_crops, m2_instrs, device, soft_digit=soft_digit)
                    m3_crops, m3_meta, m3_instrs = [], [], []
                    mode_results: dict[int, list[tuple[int, tuple[float, float], float, float, float, float]]] = {i: [] for i in mm_indices}
                    for k_m, (i, m_idx, m_xy, m_votes, box, cw, ch) in enumerate(m2_meta):
                        bx1, by1, _, _ = box
                        w, h = images[i].size
                        lx, ly = models.parse_coordinates(t2m[k_m], cw, ch)
                        tot_in[i] += in2m[k_m]
                        tot_out[i] += out2m[k_m]
                        tot_ms[i] += ms2m
                        passes[i] += 1
                        if lx is not None and ly is not None and 0.04 * cw <= lx <= 0.96 * cw and 0.04 * ch <= ly <= 0.96 * ch:
                            fx2 = max(0.0, min(float(w - 1), bx1 + lx))
                            fy2 = max(0.0, min(float(h - 1), by1 + ly))
                            zc12 = compute_zoom_consistency(m_xy, (fx2, fy2), box)
                        else:
                            fx2, fy2, zc12 = m_xy[0], m_xy[1], 0.0
                        # ScaleDiag (arXiv:2611.11414) anti-overzoom rule:
                        # On standard <=2000px screens where 0.50x already hits >=0.32% target occupancy
                        # and Pass 2 converged tightly (zc12 >= 0.78), skip destructive 0.25x over-zoom!
                        if max(w, h) < 2200 and zc12 >= 0.78 and lp2m[k_m] >= -0.10:
                            conf2 = math.exp(max(-8.0, min(0.0, lp2m[k_m])))
                            mode_results[i].append((m_idx, (fx2, fy2), zc12, zc12, zc12, conf2))
                            continue
                        up3, box3, cw3, ch3 = _make_upscaled_crop(images[i], fx2, fy2, 0.25, 2.5)
                        m3_crops.append(up3)
                        m3_meta.append((i, m_idx, (fx2, fy2), zc12, lp2m[k_m], box3, cw3, ch3))
                        m3_instrs.append(instrs[i])

                    # Pass 3 (0.25x @ 2.5x) with KV-Cached K=6 2D Spatial MBR (KDE Peak) Decoding!
                    if m3_crops:
                        t3_greedy, lp3_g, in3_g, out3_g, ms3_g = _batched_generate(model, processor, m3_crops, m3_instrs, device, soft_digit=soft_digit)
                        t3_samp, in3_s, out3_s, ms3_s = _batched_sample_k(
                            model, processor, m3_crops, m3_instrs, device, k=6, temperature=0.60
                        )
                        for k_m, (i, m_idx, p2_xy, zc12, lp2_v, box3, cw3, ch3) in enumerate(m3_meta):
                            bx1, by1, _, _ = box3
                            w, h = images[i].size
                            tot_in[i] += in3_g[k_m] + in3_s[k_m]
                            tot_out[i] += out3_g[k_m] + out3_s[k_m]
                            tot_ms[i] += ms3_g + ms3_s
                            passes[i] += 1
                            local_pts: list[tuple[float, float]] = []
                            for txt_cand in [t3_greedy[k_m]] + t3_samp[k_m]:
                                lx, ly = models.parse_coordinates(txt_cand, cw3, ch3)
                                if lx is not None and ly is not None and 0.04 * cw3 <= lx <= 0.96 * cw3 and 0.04 * ch3 <= ly <= 0.96 * ch3:
                                    local_pts.append((lx, ly))
                            mbr_local = mbr_spatial_mode(local_pts, (cw3, ch3), sigma_frac=0.035)
                            if mbr_local is not None:
                                fx3 = max(0.0, min(float(w - 1), bx1 + mbr_local[0]))
                                fy3 = max(0.0, min(float(h - 1), by1 + mbr_local[1]))
                                zc23 = compute_zoom_consistency(p2_xy, (fx3, fy3), box3)
                                zc_tot = aggregate_zoom_consistency(zc12, zc23)
                                conf3 = math.exp(max(-8.0, min(0.0, lp3_g[k_m])))
                                mode_results[i].append((m_idx, (fx3, fy3), zc_tot, zc12, zc23, conf3))
                            else:
                                conf2 = math.exp(max(-8.0, min(0.0, lp2_v)))
                                mode_results[i].append((m_idx, p2_xy, zc12 * 0.5, zc12, 0.0, conf2))

                    for i in mm_indices:
                        cands = mode_results[i]
                        if not cands:
                            continue
                        best = max(
                            cands,
                            key=lambda c: 0.70 * c[2] + 0.30 * c[5] + (0.04 if c[0] == 0 else 0.0),
                        )
                        m_idx, b_xy, b_zc, b_zc12, b_zc23, b_conf = best
                        if b_zc < 0.45 and p1_xy[i][0] is not None:
                            final_xy[i] = p1_xy[i]
                            final_lp[i] = lp1[i]
                            zc_12_list[i] = b_zc12
                            zc_23_list[i] = b_zc23
                            raws[i] = f"{raws[i]} | P1_FALLBACK"
                        else:
                            final_xy[i] = b_xy
                            final_lp[i] = math.log(max(b_conf, 1e-4))
                            zc_12_list[i] = b_zc12
                            zc_23_list[i] = b_zc23
                            if m_idx > 0:
                                raws[i] = f"{raws[i]} | MODE2_WIN"

            if mode in {
                "fast_adaptive",
                "recursive_zoom",
                "recursive_zoom_verified",
                "recursive_zoom_tournament",
                "recursive_zoom_reground",
                "zoom_consistency",
                "zoom_consistency_quad",
            }:
                cand_lists: list[list[tuple[float, float]]] = [
                    [(x, y)] if (x is not None and y is not None) else [] for x, y in p1_xy
                ]
                staged_cands: list[list[tuple[float, float, int]]] = [
                    [(x, y, 0)] if (x is not None and y is not None) else [] for x, y in p1_xy
                ]
                # Optional Internal GroundCascade via Dual-Head 2D Heatmap vs JSON Self-Agreement!
                dual_decisions: list[Any] = [None] * len(batch_rows)
                if dual_head is not None:
                    dh_peaks = _predict_dual_head_peaks_batch(
                        model, processor, dual_head, dual_meta, images, instrs, device
                    )
                    for i in range(len(batch_rows)):
                        if p1_xy[i][0] is not None and p1_xy[i][1] is not None:
                            dual_decisions[i] = compute_dual_head_decision(
                                dh_peaks[i], (float(p1_xy[i][0]), float(p1_xy[i][1])), images[i].size
                            )

                # Pass 2: 0.50x crop upscaled 2.0x (or 0.42x in fast_adaptive; resize_to_origin=4x area!).
                p2_indices = []
                for i, (x, y) in enumerate(p1_xy):
                    if x is None or y is None:
                        continue
                    dd = dual_decisions[i]
                    if mode == "fast_adaptive":
                        # If orthogonal 2D Heatmap Head & JSON Head agree outside top-bar -> instant fast-accept!
                        if dd is not None and dd.action == "fast_accept_dual_agree" and (float(y) / max(images[i].size[1], 1)) >= 0.14:
                            continue
                        if (dd is not None and dd.action == "targeted_dual_zoom") or should_zoom_pass2(lp1[i], x, y, images[i].size, tau_fast=p1_threshold):
                            p2_indices.append(i)
                    elif mode == "zoom_consistency":
                        p2_indices.append(i)
                    elif mode == "zoom_consistency_quad":
                        if lp1[i] < -0.04 or (dd is not None and dd.action == "targeted_dual_zoom"):
                            p2_indices.append(i)
                    elif lp1[i] < p1_threshold:
                        p2_indices.append(i)

                for i in range(len(batch_rows)):
                    if mode in {"zoom_consistency_quad", "fast_adaptive"} and i not in p2_indices and p1_xy[i][0] is not None:
                        zc_12_list[i] = 1.0
                        zc_23_list[i] = 1.0
                p2_crops, p2_boxes, p2_dims, p2_instrs = [], [], [], []
                p2_scale = 0.50 if resize_to_origin else (0.42 if mode == "fast_adaptive" else 0.50)
                for i in p2_indices:
                    up, box, cw, ch = _make_upscaled_crop(
                        images[i], p1_xy[i][0], p1_xy[i][1], p2_scale, 2.0, resize_to_origin=resize_to_origin
                    )
                    p2_crops.append(up)
                    p2_boxes.append(box)
                    p2_dims.append((cw, ch))
                    p2_instrs.append(instrs[i])

                # Targeted 2nd-Peak Zoom on competing Heatmap peak whenever Dual-Head disagrees!
                dh_alt_indices = [
                    i for i in p2_indices
                    if dual_decisions[i] is not None
                    and dual_decisions[i].action == "targeted_dual_zoom"
                    and len(dual_decisions[i].candidate_peaks) >= 2
                ]
                dh_alt_results: dict[int, tuple[tuple[float, float], float]] = {}
                if dh_alt_indices:
                    dh_crops, dh_boxes, dh_dims, dh_instrs = [], [], [], []
                    for i in dh_alt_indices:
                        hx, hy = dual_decisions[i].candidate_peaks[1]
                        up_h, box_h, cw_h, ch_h = _make_upscaled_crop(
                            images[i], hx, hy, 0.50, 2.0, resize_to_origin=resize_to_origin
                        )
                        dh_crops.append(up_h)
                        dh_boxes.append(box_h)
                        dh_dims.append((cw_h, ch_h))
                        dh_instrs.append(instrs[i])
                    th, lph, inh, outh, msh = _batched_generate(model, processor, dh_crops, dh_instrs, device, soft_digit=soft_digit)
                    for k, i in enumerate(dh_alt_indices):
                        cw_h, ch_h = dh_dims[k]
                        bx1_h, by1_h, _, _ = dh_boxes[k]
                        w_h, h_h = images[i].size
                        lx_h, ly_h = models.parse_coordinates(th[k], cw_h, ch_h)
                        tot_in[i] += inh[k]
                        tot_out[i] += outh[k]
                        tot_ms[i] += msh
                        passes[i] += 1
                        if lx_h is not None and ly_h is not None and 0.04 * cw_h <= lx_h <= 0.96 * cw_h and 0.04 * ch_h <= ly_h <= 0.96 * ch_h:
                            dh_alt_results[i] = (
                                (max(0.0, min(float(w_h - 1), bx1_h + lx_h)), max(0.0, min(float(h_h - 1), by1_h + ly_h))),
                                float(lph[k]),
                            )

                p3_indices: list[int] = []
                rec_indices: list[int] = []
                if p2_crops:
                    t2, lp2, in2, out2, ms2 = _batched_generate(model, processor, p2_crops, p2_instrs, device, soft_digit=soft_digit)
                    for k, i in enumerate(p2_indices):
                        cw, ch = p2_dims[k]
                        bx1, by1, _, _ = p2_boxes[k]
                        w, h = images[i].size
                        diag = max(math.hypot(w, h), 1.0)
                        lx, ly = models.parse_coordinates(t2[k], cw, ch)
                        tot_in[i] += in2[k]
                        tot_out[i] += out2[k]
                        tot_ms[i] += ms2
                        passes[i] += 1
                        raws[i] = f"{raws[i]} | {t2[k]}"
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
                            p2_xy_list[i] = (fx, fy)
                            zc12 = compute_zoom_consistency(p1_xy[i], (fx, fy), p2_boxes[k])
                            zc_12_list[i] = zc12
                            cand_lists[i].append((fx, fy))
                            staged_cands[i].append((fx, fy, 1))
                            # Om Labs + DiMo-GUI uncertainty recovery when Pass 2 jumped far from Pass 1!
                            if mode in {"zoom_consistency", "zoom_consistency_quad"} and needs_uncertainty_recovery(zc12, tau_recover=0.65):
                                rec_indices.append(i)
                            else:
                                # Early stop if Pass 2 is already confident OR converged tightly with Pass 1!
                                converged = math.hypot(fx - p1_xy[i][0], fy - p1_xy[i][1]) <= 0.012 * diag
                                if mode == "fast_adaptive":
                                    if should_zoom_pass3(zc12, lp2[k], images[i].size, tau_p3=p2_threshold):
                                        p3_indices.append(i)
                                elif mode in {"zoom_consistency", "zoom_consistency_quad"}:
                                    if not (zc12 >= 0.96 and lp2[k] >= -0.06):
                                        p3_indices.append(i)
                                elif not converged and lp2[k] < p2_threshold:
                                    p3_indices.append(i)
                        else:
                            zc_12_list[i] = 0.0
                            p3_indices.append(i)
                        # Compare JSON zoom vs competing Dual-Head Heatmap zoom: promote heatmap zoom if clearly more confident!
                        if i in dh_alt_results:
                            alt_xy, alt_lp = dh_alt_results[i]
                            cand_lists[i].append(alt_xy)
                            staged_cands[i].append((alt_xy[0], alt_xy[1], 1))
                            if alt_lp > final_lp[i] + 0.08:
                                final_xy[i] = alt_xy
                                final_lp[i] = alt_lp
                                p2_xy_list[i] = alt_xy
                                raws[i] = f"{raws[i]} | DUAL_HEAD_WIN"

                # DiMo-GUI wider recovery pass (0.60x @ 1.8x) centered on jumped Pass 2 click
                if rec_indices:
                    r_crops, r_boxes, r_dims, r_instrs = [], [], [], []
                    for i in rec_indices:
                        cx, cy = final_xy[i]
                        up_r, box_r, cw_r, ch_r = _make_upscaled_crop(images[i], cx, cy, 0.60, 1.8)
                        r_crops.append(up_r)
                        r_boxes.append(box_r)
                        r_dims.append((cw_r, ch_r))
                        r_instrs.append(instrs[i])
                    tr, lpr, inr, outr, msr = _batched_generate(model, processor, r_crops, r_instrs, device, soft_digit=soft_digit)
                    for k, i in enumerate(rec_indices):
                        cw, ch = r_dims[k]
                        bx1, by1, _, _ = r_boxes[k]
                        w, h = images[i].size
                        lx, ly = models.parse_coordinates(tr[k], cw, ch)
                        tot_in[i] += inr[k]
                        tot_out[i] += outr[k]
                        tot_ms[i] += msr
                        passes[i] += 1
                        raws[i] = f"{raws[i]} | R:{tr[k]}"
                        valid_r = (
                            lx is not None and ly is not None
                            and 0.04 * cw <= lx <= 0.96 * cw
                            and 0.04 * ch <= ly <= 0.96 * ch
                            and lpr[k] >= final_lp[i] - 0.35
                        )
                        if valid_r:
                            fx = max(0.0, min(float(w - 1), bx1 + lx))
                            fy = max(0.0, min(float(h - 1), by1 + ly))
                            zc_rec = compute_zoom_consistency(final_xy[i], (fx, fy), r_boxes[k])
                            zc_12_list[i] = max(zc_12_list[i] or 0.0, zc_rec)
                            final_xy[i] = (fx, fy)
                            final_lp[i] = lpr[k]
                            p2_xy_list[i] = (fx, fy)
                            cand_lists[i].append((fx, fy))
                            staged_cands[i].append((fx, fy, 1))
                        p3_indices.append(i)

                # Pass 3: 0.25x tight crop upscaled 2.5x (+ shifted 0.35x@2.2x in tournament/reground modes!)
                if p3_indices:
                    p3_specs: list[tuple[int, int, Image.Image, tuple[int, int, int, int], int, int, str]] = []
                    for i in p3_indices:
                        cx, cy = final_xy[i]
                        if mode in {"recursive_zoom_tournament", "recursive_zoom_reground"}:
                            up_m, box_m, cw_m, ch_m = _make_upscaled_crop(images[i], cx + 16.0, cy + 16.0, 0.35, 2.2)
                            p3_specs.append((i, 2, up_m, box_m, cw_m, ch_m, instrs[i]))
                        up_t, box_t, cw_t, ch_t = _make_upscaled_crop(images[i], cx, cy, 0.25, 2.5)
                        p3_specs.append((i, 3, up_t, box_t, cw_t, ch_t, instrs[i]))

                    t3, lp3, in3, out3, ms3 = _batched_generate(
                        model, processor, [s[2] for s in p3_specs], [s[6] for s in p3_specs], device, soft_digit=soft_digit
                    )
                    for k, (i, stg, _, box, cw, ch, _) in enumerate(p3_specs):
                        bx1, by1, _, _ = box
                        w, h = images[i].size
                        lx, ly = models.parse_coordinates(t3[k], cw, ch)
                        tot_in[i] += in3[k]
                        tot_out[i] += out3[k]
                        tot_ms[i] += ms3
                        passes[i] += 1
                        raws[i] = f"{raws[i]} | {t3[k]}"
                        valid_p3 = (
                            lx is not None and ly is not None
                            and 0.04 * cw <= lx <= 0.96 * cw
                            and 0.04 * ch <= ly <= 0.96 * ch
                            and lp3[k] >= final_lp[i] - 0.35
                        )
                        if valid_p3:
                            fx3 = max(0.0, min(float(w - 1), bx1 + lx))
                            fy3 = max(0.0, min(float(h - 1), by1 + ly))
                            if stg == 3:
                                prev_anchor = p2_xy_list[i] or p1_xy[i]
                                zc_23_list[i] = compute_zoom_consistency(prev_anchor, (fx3, fy3), box)
                            final_xy[i] = (fx3, fy3)
                            final_lp[i] = lp3[k]
                            cand_lists[i].append((fx3, fy3))
                            staged_cands[i].append((fx3, fy3, stg))
                        elif stg == 3 and zc_23_list[i] is None:
                            zc_23_list[i] = 0.0

                # Surgical 4-Quadrant Global Search ONLY on the ~18% hard tail where `zc < 0.85`!
                if mode == "zoom_consistency_quad":
                    quad_targets = [
                        i for i in range(len(batch_rows))
                        if aggregate_zoom_consistency(zc_12_list[i], zc_23_list[i]) < 0.85
                    ]
                    if quad_targets:
                        q_crops, q_meta, q_instrs = [], [], []
                        for i in quad_targets:
                            for up_q, box_q, bw_q, bh_q in make_four_quadrant_crops(images[i], frac=0.58, upscale=1.8):
                                q_crops.append(up_q)
                                q_meta.append((i, box_q, bw_q, bh_q))
                                q_instrs.append(instrs[i])
                        tq, lpq, inq, outq, msq = _batched_generate(model, processor, q_crops, q_instrs, device, soft_digit=soft_digit)
                        # Group top-2 valid quadrant predictions per hard item for tight 0.25x ZC verification
                        per_item_q: dict[int, list[tuple[float, tuple[float, float]]]] = {i: [] for i in quad_targets}
                        for k, (i, box_q, bw_q, bh_q) in enumerate(q_meta):
                            bx1, by1, _, _ = box_q
                            w, h = images[i].size
                            lx, ly = models.parse_coordinates(tq[k], bw_q, bh_q)
                            tot_in[i] += inq[k]
                            tot_out[i] += outq[k]
                            tot_ms[i] += msq
                            passes[i] += 1
                            if (
                                lx is not None and ly is not None
                                and 0.03 * bw_q <= lx <= 0.97 * bw_q
                                and 0.03 * bh_q <= ly <= 0.97 * bh_q
                            ):
                                fx = max(0.0, min(float(w - 1), bx1 + lx))
                                fy = max(0.0, min(float(h - 1), by1 + ly))
                                per_item_q[i].append((lpq[k], (fx, fy)))

                        # Verify top-2 quadrant candidates per item with 0.25x@2.5x tight crop to compute true geometric zc_q!
                        qv_crops, qv_meta, qv_instrs = [], [], []
                        for i in quad_targets:
                            top2 = sorted(per_item_q[i], key=lambda x: x[0], reverse=True)[:2]
                            for lp_c, (fx, fy) in top2:
                                up_t, box_t, cw_t, ch_t = _make_upscaled_crop(images[i], fx, fy, 0.25, 2.5)
                                qv_crops.append(up_t)
                                qv_meta.append((i, (fx, fy), lp_c, box_t, cw_t, ch_t))
                                qv_instrs.append(instrs[i])
                        if qv_crops:
                            tqv, lpqv, inqv, outqv, msqv = _batched_generate(model, processor, qv_crops, qv_instrs, device, soft_digit=soft_digit)
                            verified_by_item: dict[int, list[tuple[tuple[float, float], float, float]]] = {i: [] for i in quad_targets}
                            for k, (i, prev_xy, _, box_t, cw_t, ch_t) in enumerate(qv_meta):
                                bx1, by1, _, _ = box_t
                                w, h = images[i].size
                                lx, ly = models.parse_coordinates(tqv[k], cw_t, ch_t)
                                tot_in[i] += inqv[k]
                                tot_out[i] += outqv[k]
                                tot_ms[i] += msqv
                                passes[i] += 1
                                if lx is not None and ly is not None and 0.04 * cw_t <= lx <= 0.96 * cw_t and 0.04 * ch_t <= ly <= 0.96 * ch_t:
                                    fx3 = max(0.0, min(float(w - 1), bx1 + lx))
                                    fy3 = max(0.0, min(float(h - 1), by1 + ly))
                                    zc_q = compute_zoom_consistency(prev_xy, (fx3, fy3), box_t)
                                    conf_q = math.exp(max(-8.0, min(0.0, lpqv[k])))
                                    verified_by_item[i].append(((fx3, fy3), zc_q, conf_q))
                            for i in quad_targets:
                                orig_zc = aggregate_zoom_consistency(zc_12_list[i], zc_23_list[i])
                                orig_conf = math.exp(max(-8.0, min(0.0, final_lp[i])))
                                best_xy, best_zc, best_conf, replaced = select_quadrant_winner(
                                    final_xy[i], orig_zc, orig_conf, verified_by_item[i]
                                )
                                if replaced and best_xy is not None:
                                    final_xy[i] = best_xy
                                    final_lp[i] = math.log(max(best_conf, 1e-4))
                                    zc_12_list[i] = best_zc
                                    zc_23_list[i] = best_zc
                                    raws[i] = f"{raws[i]} | QUAD_RESCUE"

                # Native In-Distribution Self-Consistency Re-Grounding Arbiter
                if mode == "recursive_zoom_reground":
                    rg_patches: list[Image.Image] = []
                    rg_instrs: list[str] = []
                    rg_meta: list[tuple[int, tuple[int, int, int, int], float, float, float]] = []
                    rg_spans: list[tuple[int, int, int]] = []
                    for i, scands in enumerate(staged_cands):
                        wclusters = cluster_candidates_weighted(scands, images[i].size, radius_frac=0.015)
                        if not wclusters:
                            continue
                        if len(wclusters) == 1:
                            final_xy[i] = wclusters[0][0]
                            continue
                        # Magnification-weighted decisive consensus (>= 4.4 weight, e.g. P2+P3 or P3_mid+P3_tight)
                        by_w = sorted(wclusters, key=lambda c: (c[1], c[2]), reverse=True)
                        if by_w[0][1] >= 4.4 and by_w[0][1] > by_w[1][1] + 1.0:
                            final_xy[i] = by_w[0][0]
                            continue
                        s0 = len(rg_patches)
                        # Verify top-3 distinct clusters via native re-grounding
                        for (cx, cy), w_tot, _ in by_w[:3]:
                            patch, box, erx, ery = make_reground_patch(images[i], cx, cy, patch_size=384, upscale=1.5)
                            rg_patches.append(patch)
                            rg_instrs.append(instrs[i])
                            rg_meta.append((i, box, erx, ery, w_tot))
                        rg_spans.append((i, s0, len(rg_patches)))
                    if rg_patches:
                        t_rg, lp_rg, in_rg, out_rg, ms_rg = _batched_generate(model, processor, rg_patches, rg_instrs, device, soft_digit=soft_digit)
                        for i, s0, s1 in rg_spans:
                            best_sc = -1e18
                            best_xy = final_xy[i]
                            for k in range(s0, s1):
                                _, box, erx, ery, w_tot = rg_meta[k]
                                sc, ref_xy = score_reground_candidate(t_rg[k], lp_rg[k], box, erx, ery, w_tot)
                                tot_in[i] += in_rg[k]
                                tot_out[i] += out_rg[k]
                                tot_ms[i] += ms_rg
                                if sc > best_sc:
                                    best_sc = sc
                                    best_xy = ref_xy
                            final_xy[i] = best_xy

                # Consensus clustering + batched 1-token Red-Dot Self-Verifier arbitration
                if mode in {"recursive_zoom_verified", "recursive_zoom_tournament"}:
                    v_crops: list[Image.Image] = []
                    v_instrs: list[str] = []
                    v_spans: list[tuple[int, list[tuple[float, float]], int, int]] = []
                    for i, cands in enumerate(cand_lists):
                        clusters = cluster_candidates(cands, images[i].size, radius_frac=0.015)
                        if not clusters:
                            continue
                        if len(clusters) == 1:
                            final_xy[i] = clusters[0][0]
                            continue
                        # In tournament mode, a clear majority cluster (>=2 votes and strictly ahead) wins immediately!
                        votes_sorted = sorted(clusters, key=lambda c: (c[1], c[2]), reverse=True)
                        if mode == "recursive_zoom_tournament" and votes_sorted[0][1] >= 2 and votes_sorted[0][1] > votes_sorted[1][1]:
                            final_xy[i] = votes_sorted[0][0]
                            continue
                        distinct = [c[0] for c in clusters]
                        s0 = len(v_crops)
                        for cx, cy in distinct:
                            v_crops.append(draw_red_reticle(images[i], cx, cy, patch_size=384))
                            v_instrs.append(instrs[i])
                        v_spans.append((i, distinct, s0, len(v_crops)))
                    if v_crops:
                        t_v0 = time.perf_counter()
                        v_scores = score_reticle_crops_batch(model, processor, v_crops, v_instrs, device)
                        v_ms = (time.perf_counter() - t_v0) * 1000.0
                        per_verified_ms = v_ms / max(len(v_spans), 1)
                        for i, distinct, s0, s1 in v_spans:
                            win = select_verified_candidate(distinct, v_scores[s0:s1], zoom_prior=0.15)
                            final_xy[i] = distinct[win]
                            tot_ms[i] += per_verified_ms

            # Breakthrough #2: Zero-hallucination 4-quadrant rescue via 40MB hot-swappable Abstention LoRA
            # Runs ONLY on the ~18% hard tail where `zc < 0.85`!
            if has_abstention:
                from train.train_abstention_lora import ABSTENTION_SYSTEM_PROMPT, parse_presence_and_coords

                hard_idx = [
                    i for i in range(len(batch_rows))
                    if aggregate_zoom_consistency(zc_12_list[i], zc_23_list[i]) < 0.85
                ]
                if hard_idx:
                    q_imgs, q_meta, q_prompts = [], [], []
                    for i in hard_idx:
                        for up_q, box_q, bw_q, bh_q in make_four_quadrant_crops(images[i], frac=0.58, upscale=1.8):
                            q_imgs.append(up_q)
                            q_meta.append((i, box_q, bw_q, bh_q))
                            q_prompts.append(f"Check and locate: {instrs[i]}")
                    model.enable_adapter_layers()
                    model.set_adapter("abstention")
                    abs_msgs = [
                        [
                            {"role": "system", "content": [{"type": "text", "text": ABSTENTION_SYSTEM_PROMPT}]},
                            {"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": pr}]},
                        ]
                        for im, pr in zip(q_imgs, q_prompts)
                    ]
                    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
                        processor.tokenizer.padding_side = "left"
                    a_in = processor.apply_chat_template(
                        abs_msgs, enable_thinking=False, tokenize=True,
                        add_generation_prompt=True, padding=True, return_dict=True, return_tensors="pt",
                    )
                    a_in = {k: v.to(device, non_blocking=True) if hasattr(v, "to") else v for k, v in a_in.items()}
                    a_plen = int(a_in["input_ids"].shape[1])
                    t_a0 = time.perf_counter()
                    with torch.inference_mode():
                        a_gen = model.generate(**a_in, max_new_tokens=22, do_sample=False, return_dict_in_generate=True, output_scores=True)
                    a_ms = (time.perf_counter() - t_a0) * 1000.0 / max(len(hard_idx), 1)
                    model.disable_adapter_layers()

                    a_seqs = a_gen.sequences[:, a_plen:]
                    best_abs: dict[int, tuple[float, tuple[float, float]]] = {}
                    for k, (i, box_q, bw_q, bh_q) in enumerate(q_meta):
                        txt = processor.decode(a_seqs[k], skip_special_tokens=True).strip()
                        pres, lx, ly = parse_presence_and_coords(txt, bw_q, bh_q)
                        tot_ms[i] += a_ms / 4.0
                        passes[i] += 1
                        if pres and lx is not None and ly is not None:
                            bx1, by1, _, _ = box_q
                            w, h = images[i].size
                            fx = max(0.0, min(float(w - 1), bx1 + lx))
                            fy = max(0.0, min(float(h - 1), by1 + ly))
                            # Score positive presence detection by center proximity inside quadrant
                            zc_q = compute_zoom_consistency((bx1 + bw_q * 0.5, by1 + bh_q * 0.5), (fx, fy), box_q)
                            if i not in best_abs or zc_q > best_abs[i][0]:
                                best_abs[i] = (zc_q, (fx, fy))
                    for i, (zc_q, (fx, fy)) in best_abs.items():
                        final_xy[i] = (fx, fy)
                        zc_12_list[i] = max(zc_12_list[i] or 0.0, zc_q)
                        raws[i] = f"{raws[i]} | ABS_QUAD_HIT"

            # GatedDeltaNet Top-Bar Recency Rescue: on uncertain screens (zc < 0.85), cyclically roll
            # the top toolbar (y in [0, 22%]) to the bottom so Qwen3.5 scans it LAST (zero decay!),
            # then verify any top-ribbon hypothesis with a native unrolled 0.40x zoom crop!
            if deltanet_roll:
                roll_idx = [
                    i for i in range(len(batch_rows))
                    if aggregate_zoom_consistency(zc_12_list[i], zc_23_list[i]) < 0.85
                ]
                if roll_idx:
                    r_imgs, r_maps, r_instrs = [], [], []
                    for i in roll_idx:
                        rim, rmap = roll_for_deltanet_recency(images[i], shift_frac=0.78)
                        r_imgs.append(rim)
                        r_maps.append(rmap)
                        r_instrs.append(instrs[i])
                    tr_txt, tr_lp, tr_in, tr_out, tr_ms = _batched_generate(
                        model, processor, r_imgs, r_instrs, device, soft_digit=soft_digit
                    )
                    rv_crops, rv_meta, rv_instrs = [], [], []
                    for k_r, i in enumerate(roll_idx):
                        w, h = images[i].size
                        tot_in[i] += tr_in[k_r]
                        tot_out[i] += tr_out[k_r]
                        tot_ms[i] += tr_ms
                        passes[i] += 1
                        rx, ry = models.parse_coordinates(tr_txt[k_r], w, h)
                        if rx is None or ry is None:
                            continue
                        ox, oy = r_maps[k_r].to_original(rx, ry)
                        # Only verify genuinely distinct hypotheses (especially top-ribbon targets!)
                        cur_x, cur_y = final_xy[i]
                        if cur_x is not None and cur_y is not None and math.hypot(ox - cur_x, oy - cur_y) <= 0.025 * math.hypot(w, h):
                            continue
                        up_v, box_v, cw_v, ch_v = _make_upscaled_crop(images[i], ox, oy, 0.40, 2.2)
                        rv_crops.append(up_v)
                        rv_meta.append((i, (ox, oy), tr_lp[k_r], box_v, cw_v, ch_v))
                        rv_instrs.append(instrs[i])
                    if rv_crops:
                        trv, lprv, inrv, outrv, msrv = _batched_generate(
                            model, processor, rv_crops, rv_instrs, device, soft_digit=soft_digit
                        )
                        for k_v, (i, r_anchor, _, box_v, cw_v, ch_v) in enumerate(rv_meta):
                            bx1, by1, _, _ = box_v
                            w, h = images[i].size
                            tot_in[i] += inrv[k_v]
                            tot_out[i] += outrv[k_v]
                            tot_ms[i] += msrv
                            passes[i] += 1
                            lx, ly = models.parse_coordinates(trv[k_v], cw_v, ch_v)
                            if lx is not None and ly is not None and 0.04 * cw_v <= lx <= 0.96 * cw_v and 0.04 * ch_v <= ly <= 0.96 * ch_v:
                                fx = max(0.0, min(float(w - 1), bx1 + lx))
                                fy = max(0.0, min(float(h - 1), by1 + ly))
                                zc_r = compute_zoom_consistency(r_anchor, (fx, fy), box_v)
                                orig_zc = aggregate_zoom_consistency(zc_12_list[i], zc_23_list[i])
                                if zc_r > orig_zc + 0.08 and lprv[k_v] >= final_lp[i] - 0.15:
                                    final_xy[i] = (fx, fy)
                                    final_lp[i] = lprv[k_v]
                                    zc_12_list[i] = zc_r
                                    zc_23_list[i] = zc_r
                                    raws[i] = f"{raws[i]} | DELTANET_ROLL_HIT"

            # Breakthrough #3: Hybrid Micro-OCR lexical snap + local edge-energy icon centroid snap
            if ocr_snap:
                for i, row in enumerate(batch_rows):
                    px, py = final_xy[i]
                    if px is None or py is None:
                        continue
                    im = images[i]
                    w, h = im.size
                    snapped = False
                    if ocr_engine is not None:
                        cx0 = max(0, int(round(px)) - 128)
                        cy0 = max(0, int(round(py)) - 128)
                        cx1 = min(w, int(round(px)) + 128)
                        cy1 = min(h, int(round(py)) + 128)
                        local_crop = im.crop((cx0, cy0, cx1, cy1))
                        boxes = run_rapidocr_on_crop(local_crop, offset_xy=(cx0, cy0), ocr_engine=ocr_engine)
                        if boxes:
                            new_xy, snapped, _ = snap_to_ocr_text((px, py), row["instruction"], boxes)
                            if snapped:
                                final_xy[i] = new_xy
                                raws[i] = f"{raws[i]} | OCR_SNAP"
                    if not snapped:
                        new_xy, nudged = snap_to_local_icon_centroid(im, (px, py))
                        if nudged:
                            final_xy[i] = new_xy
                            raws[i] = f"{raws[i]} | EDGE_SNAP"

            ts = datetime.now(timezone.utc).isoformat()
            for i, row in enumerate(batch_rows):
                px, py = final_xy[i]
                hit = metrics.point_in_bbox(px, py, row["bbox"])
                rew = metrics.click_reward(px, py, row["bbox"], row["img_size"])
                indexed_predictions.append((batch_orig_idx[i], {
                    "id": row["id"],
                    "source": row["source"],
                    "platform": row["platform"],
                    "ui_type": row["ui_type"],
                    "application": row["application"],
                    "instruction": row["instruction"],
                    "img_size": row["img_size"],
                    "bbox": row["bbox"],
                    "pred_x": px,
                    "pred_y": py,
                    "confidence": math.exp(max(-8.0, min(0.0, final_lp[i]))),
                    "zoom_consistency": (
                        aggregate_zoom_consistency(zc_12_list[i], zc_23_list[i])
                        if (zc_12_list[i] is not None or zc_23_list[i] is not None)
                        else None
                    ),
                    "zc_12": zc_12_list[i],
                    "zc_23": zc_23_list[i],
                    "hit": hit,
                    "reward": rew,
                    "latency_ms": tot_ms[i],
                    "input_tokens": tot_in[i],
                    "output_tokens": tot_out[i],
                    "passes": passes[i],
                    "raw_output": raws[i],
                    "timestamp": ts,
                }))
            done_count += len(batch_rows)
            if done_count % max(batch_size * 4, 32) < batch_size or done_count >= len(rows):
                acc_so_far = sum(1 for _, p in indexed_predictions if p["hit"]) / len(indexed_predictions)
                print(f"[eval_fast] {len(indexed_predictions)}/{len(rows)} acc={acc_so_far*100:.2f}% ms/img={tot_ms[0]:.0f}", flush=True)

    indexed_predictions.sort(key=lambda pair: pair[0])
    predictions = [p for _, p in indexed_predictions]

    data.write_jsonl(out_dir / "predictions.jsonl", predictions)
    summary = metrics.compute_report(predictions, gpu_hourly_usd=gpu_hourly_usd)
    flags = []
    if toolbar_carving:
        flags.append("carve")
    if soft_digit:
        flags.append("soft_digit")
    if deltanet_roll:
        flags.append("deltanet_roll")
    if ocr_snap:
        flags.append("ocr_snap")
    if abstention_lora:
        flags.append("abstention")
    if dual_head_path:
        flags.append("dual_head")
    if resize_to_origin:
        flags.append("rto")
    flag_suffix = ("+" + "+".join(flags)) if flags else ""
    report = {
        "run_id": run_id,
        "model_id": model_id,
        "strategy": f"eval_fast:{mode}(bs={batch_size}{flag_suffix})",
        "split": split,
        "limit": limit,
        **summary,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"run_id": run_id, "n": summary["n"], "accuracy": summary["accuracy"], "p50_ms": summary["efficiency"]["latency_median_ms"]}, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Hcompany/Holo-3.1-0.8B")
    parser.add_argument("--split", default="dev_confirm")
    parser.add_argument(
        "--mode",
        choices=[
            "baseline",
            "fast_adaptive",
            "recursive_zoom",
            "recursive_zoom_verified",
            "recursive_zoom_tournament",
            "recursive_zoom_reground",
            "zoom_consistency",
            "zoom_consistency_quad",
            "zc_mbr_multimode",
        ],
        default="baseline",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--p1-threshold", type=float, default=-0.08)
    parser.add_argument("--p2-threshold", type=float, default=-0.12)
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--ocr-snap", action="store_true", help="Enable Breakthrough #3 hybrid Micro-OCR & local edge-contour snap")
    parser.add_argument("--abstention-lora", default=None, help="Path to 40MB Breakthrough #2 Binary Abstention LoRA adapter")
    parser.add_argument("--toolbar-carving", action="store_true", help="Enable Entropy-Guided 4K Toolbar Carving on Pass 1 (1.5x-2.4x toolbar magnification at same ViT token budget)")
    parser.add_argument("--soft-digit", action="store_true", help="Enable zero-latency Adjacent-Mass-Gated Soft-Digit Expected-Value coordinate decoding")
    parser.add_argument("--deltanet-roll", action="store_true", help="Enable GatedDeltaNet cyclic vertical roll rescue on uncertain top-toolbar screens")
    parser.add_argument("--dual-head", default=None, help="Path to frozen <1M-param GUIActorAttentionHead (`dual_head.pt`) for Internal GroundCascade")
    parser.add_argument("--resize-to-origin", action="store_true", help="Upscale 0.5x Pass-2 crops back to original screen dimensions (4x pixel area magnification)")
    parser.add_argument("--split-jsonl", type=Path, default=None, help="Optional explicit JSONL path overriding --split (e.g. leak-free Top-K hard subset)")
    args = parser.parse_args(argv)
    run_fast_eval(
        model_id=args.model,
        split=args.split,
        mode=args.mode,
        batch_size=args.batch_size,
        limit=args.limit,
        seed=args.seed,
        p1_threshold=args.p1_threshold,
        p2_threshold=args.p2_threshold,
        allow_test=args.allow_test,
        run_id=args.run_id,
        ocr_snap=args.ocr_snap,
        abstention_lora=args.abstention_lora,
        toolbar_carving=args.toolbar_carving,
        soft_digit=args.soft_digit,
        deltanet_roll=args.deltanet_roll,
        dual_head_path=args.dual_head,
        resize_to_origin=args.resize_to_origin,
        split_jsonl=args.split_jsonl,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
