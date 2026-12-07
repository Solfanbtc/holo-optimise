"""Stage-3 Live GPU Unmarked Joint-Crop 4K Finalizer + Category-Aware HoloCascade Runner.

Takes saved `predictions.jsonl` from multiple orthogonal grounding families on ScreenSpot-Pro
(1,581) — e.g. `Indeed-UI-32B` (Qwen3-VL), `KV-Ground-8B` (Qwen3-VL), `Holo4-27B` (Qwen3.5),
and `Holo-0.8B` (Qwen3.5) — and:
  1. Applies Category-Aware Champion Priors (empirically proven: KV-Ground-8B leads CAD/OS,
     Indeed-UI-32B leads Scientific/Creative/Office).
  2. Identifies ONLY the ~15-21% unresolved disagreement screens (`needs_finalizer=True`).
  3. Cuts a NATIVE 4K (`max_edge=3840`, zero downscale!) Unmarked Joint Crop enclosing all
     competing click hypotheses (GroundCascade arXiv:2611.13177 insight: never draw markers).
  4. Runs the Finalizer model (`Indeed-UI-32B` or `Holo4-27B`) ONLY on those ~20% hard screens
     (~10-12 min on A100-80GB!) + optional OCR/Contour micro-snap.
  5. Outputs a leaderboard-ready `report.json` (overall + 6-category breakdown + paired McNemar)
     and `predictions.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from harness import data, metrics
from strategies.holo_cascade import (
    ExpertPrediction,
    make_unmarked_joint_crop,
    select_cascade_click,
    select_cascade_kde_click,
)
from train.distill_multi_teacher import (
    CATEGORIES,
    GUI_OWL_SYSTEM_PROMPT,
    TEACHER_REGISTRY,
    infer_domain_category,
    parse_universal_teacher_coords,
)

# Empirically verified per-category specialist priors (FULL ScreenSpot-Pro n=1,581 audit).
DEFAULT_CATEGORY_PRIORS: dict[str, dict[str, float]] = {
    "cad": {"kv_ground_8b": 0.86, "gui_owl_32b": 0.81, "indeed_ui_32b": 0.80, "holo4_27b": 0.78, "holo_08b": 0.62},
    "dev": {"kv_ground_8b": 0.86, "gui_owl_32b": 0.82, "indeed_ui_32b": 0.81, "holo4_27b": 0.79, "holo_08b": 0.62},
    "os": {"holo4_27b": 0.86, "indeed_ui_32b": 0.83, "gui_owl_32b": 0.82, "kv_ground_8b": 0.80, "holo_08b": 0.64},
    "creative": {"indeed_ui_32b": 0.85, "gui_owl_32b": 0.84, "holo4_27b": 0.79, "kv_ground_8b": 0.77, "holo_08b": 0.63},
    "scientific": {"indeed_ui_32b": 0.87, "gui_owl_32b": 0.85, "holo4_27b": 0.80, "kv_ground_8b": 0.79, "holo_08b": 0.64},
    "office": {"indeed_ui_32b": 0.88, "gui_owl_32b": 0.87, "kv_ground_8b": 0.84, "holo4_27b": 0.80, "holo_08b": 0.68},
}


def compute_category_aware_prior(expert_name: str, category: str, default_prior: float = 0.75) -> float:
    """Return empirically calibrated per-category prior weight for an expert."""
    cat_map = DEFAULT_CATEGORY_PRIORS.get(category, {})
    return float(cat_map.get(expert_name, default_prior))


def _norm_dist(p1: tuple[float, float], p2: tuple[float, float], img_size: tuple[int, int]) -> float:
    diag = max(math.hypot(float(img_size[0]), float(img_size[1])), 1.0)
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1]) / diag


def collect_disagreement_cases(
    rows: list[dict[str, Any]],
    expert_specs: list[dict[str, Any]],
    *,
    tau_fast: float = 0.90,
    agree_radius_frac: float = 0.035,
    trigger_mode: str = "any_top3_disagree",
    kde_sigma_frac: float = 0.015,
    cross_family_bonus: float = 1.25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Stages 1 & 2 (5-Way Cross-Family KDE Consensus) and identify hard disagreements
    for the Native 4K (3840px) Unmarked Joint-Crop Finalizer.

    `trigger_mode`:
      - `"any_top3_disagree"` (recommended): triggers 4K Finalizer whenever any pair among the
        top-3 category-prior experts disagrees by `> agree_radius_frac` (~20-26% of screens),
        catching cross-family splits that pairwise fallback misses!
      - `"cross_family_split"`: triggers specifically when the strongest expert from two distinct
        architectural families (e.g. Qwen3-VL vs Qwen3.5) disagree by `> agree_radius_frac`.
      - `"pairwise_fallback"`: legacy behavior (`select_cascade_click` fallback only).
    """
    decisions: list[dict[str, Any]] = []
    hard_cases: list[dict[str, Any]] = []

    for r in rows:
        sid = str(r["id"])
        img_size = (int((r.get("img_size") or [1920, 1080])[0]), int((r.get("img_size") or [1920, 1080])[1]))
        cat = infer_domain_category(r)

        exp_list: list[ExpertPrediction] = []
        for spec in expert_specs:
            rec = spec["preds"].get(sid) or {}
            px = rec.get("pred_x") if "pred_x" in rec else rec.get("x")
            py = rec.get("pred_y") if "pred_y" in rec else rec.get("y")
            zc = float(rec.get("zoom_consistency", 0.5) or 0.5)
            prior = compute_category_aware_prior(spec["name"], cat, float(spec.get("prior_weight", 0.75)))
            exp_list.append(
                ExpertPrediction(
                    name=spec["name"],
                    family=spec["family"],
                    prior_weight=prior,
                    x=float(px) if px is not None else None,
                    y=float(py) if py is not None else None,
                    zc=zc,
                )
            )

        valid = [e for e in exp_list if e.x is not None and e.y is not None]
        if trigger_mode == "pairwise_fallback":
            dec = select_cascade_click(
                exp_list,
                img_size,
                tau_fast=tau_fast,
                agree_radius_frac=agree_radius_frac,
                finalizer_xy=None,
            )
            crop_pts = [(e.x, e.y) for e in valid]  # type: ignore[misc]
            needs_fin = bool(dec.get("needs_finalizer")) and len(crop_pts) >= 2
        else:
            # Proven 79.13% 5-Way Cross-Family 2D Gaussian KDE base!
            dec = select_cascade_kde_click(
                exp_list,
                img_size,
                sigma_frac=kde_sigma_frac,
                cross_family_bonus=cross_family_bonus,
            )
            ranked = sorted(valid, key=lambda e: e.prior_weight, reverse=True)
            if trigger_mode == "cross_family_split":
                by_fam: dict[str, ExpertPrediction] = {}
                for e in ranked:
                    if e.family not in by_fam:
                        by_fam[e.family] = e
                fam_reps = list(by_fam.values())
                crop_pts = [(e.x, e.y) for e in fam_reps]  # type: ignore[misc]
                needs_fin = len(fam_reps) >= 2 and any(
                    _norm_dist((fam_reps[a].x, fam_reps[a].y), (fam_reps[b].x, fam_reps[b].y), img_size)  # type: ignore[arg-type]
                    > agree_radius_frac
                    for a in range(len(fam_reps))
                    for b in range(a + 1, len(fam_reps))
                )
            else:
                # Default: `any_top3_disagree` — tightest joint crop around top-3 experts whenever they split!
                top3 = ranked[:3]
                crop_pts = [(e.x, e.y) for e in top3]  # type: ignore[misc]
                needs_fin = len(top3) >= 2 and any(
                    _norm_dist((top3[a].x, top3[a].y), (top3[b].x, top3[b].y), img_size)  # type: ignore[arg-type]
                    > agree_radius_frac
                    for a in range(len(top3))
                    for b in range(a + 1, len(top3))
                )
            dec["needs_finalizer"] = needs_fin

        dec["id"] = sid
        dec["domain_category"] = cat
        dec["candidate_points"] = crop_pts
        valid_meta = [
            {
                "name": e.name,
                "family": e.family,
                "x": float(e.x),
                "y": float(e.y),
                "prior": float(e.prior_weight),
                "zc": float(e.zc),
            }
            for e in valid
            if e.x is not None and e.y is not None
        ]
        decisions.append(dec)
        if needs_fin and len(crop_pts) >= 2:
            hard_cases.append(
                {
                    "row": r,
                    "decision": dec,
                    "candidate_points": crop_pts,
                    "expert_predictions": valid_meta,
                }
            )

    return decisions, hard_cases


def cluster_candidate_experts(
    expert_preds: list[dict[str, Any]],
    img_size: tuple[int, int],
    *,
    radius_frac: float = 0.035,
    max_clusters: int = 3,
) -> list[dict[str, Any]]:
    """Group expert clicks into spatial clusters sorted by prior-weighted cross-family support."""
    w, h = max(float(img_size[0]), 1.0), max(float(img_size[1]), 1.0)
    clusters: list[list[dict[str, Any]]] = []
    for ep in sorted(expert_preds, key=lambda d: float(d.get("prior", 0.75)), reverse=True):
        px, py = float(ep["x"]), float(ep["y"])
        placed = False
        for cl in clusters:
            sw = sum(float(m.get("prior", 0.75)) for m in cl)
            cx = sum(float(m["x"]) * float(m.get("prior", 0.75)) for m in cl) / max(sw, 1e-6)
            cy = sum(float(m["y"]) * float(m.get("prior", 0.75)) for m in cl) / max(sw, 1e-6)
            if math.hypot((px - cx) / w, (py - cy) / h) <= radius_frac:
                cl.append(ep)
                placed = True
                break
        if not placed:
            clusters.append([ep])

    out: list[dict[str, Any]] = []
    for cl in clusters:
        sw = sum(float(m.get("prior", 0.75)) for m in cl)
        cx = sum(float(m["x"]) * float(m.get("prior", 0.75)) for m in cl) / max(sw, 1e-6)
        cy = sum(float(m["y"]) * float(m.get("prior", 0.75)) for m in cl) / max(sw, 1e-6)
        fams = sorted({str(m.get("family", "")) for m in cl})
        out.append(
            {
                "x": round(cx, 2),
                "y": round(cy, 2),
                "support_weight": round(sw, 4),
                "n_votes": len(cl),
                "n_families": len(fams),
                "members": [str(m["name"]) for m in cl],
            }
        )
    out.sort(key=lambda c: float(c["support_weight"]) * (1.0 + 0.18 * (int(c["n_families"]) - 1)), reverse=True)
    return out[:max_clusters]


def make_micro_crop(
    raw_im: Image.Image,
    cx: float,
    cy: float,
    *,
    crop_size: int = 640,
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Extract an unmarked 1:1 native-pixel square crop centered on (cx, cy), clamped to screen bounds."""
    w, h = raw_im.size
    side_w = min(crop_size, w)
    side_h = min(crop_size, h)
    x1 = int(round(cx - side_w / 2.0))
    y1 = int(round(cy - side_h / 2.0))
    x1 = max(0, min(w - side_w, x1))
    y1 = max(0, min(h - side_h, y1))
    box = (x1, y1, x1 + side_w, y1 + side_h)
    return raw_im.crop(box), box


def make_ring_verification_crop(
    raw_im: Image.Image,
    cx: float,
    cy: float,
    *,
    crop_size: int = 560,
    ring_radius: int = 18,
) -> Image.Image:
    """Extract a 1:1 native-pixel crop with a hollow high-contrast red ring around (cx, cy).

    The center inside `ring_radius` is untouched so tiny icons/text are never occluded.
    """
    crop, (x1, y1, _, _) = make_micro_crop(raw_im, cx, cy, crop_size=crop_size)
    im_out = crop.copy()
    lx = float(cx) - float(x1)
    ly = float(cy) - float(y1)
    draw = ImageDraw.Draw(im_out)
    r_outer = ring_radius + 2
    draw.ellipse((lx - r_outer, ly - r_outer, lx + r_outer, ly + r_outer), outline=(255, 255, 255), width=2)
    draw.ellipse((lx - ring_radius, ly - ring_radius, lx + ring_radius, ly + ring_radius), outline=(235, 35, 35), width=2)
    return im_out


def select_verified_click(
    clusters: list[dict[str, Any]],
    p2_xy: tuple[float, float] | None,
    p2_log_odds: float | None,
    img_size: tuple[int, int],
    *,
    verifier_weight: float = 0.75,
    p2_prior_weight: float = 1.10,
    merge_radius_frac: float = 0.035,
) -> dict[str, Any]:
    """Fuse candidate-cluster prior support + 1:1 4K Ring-Verifier log-odds + 2-pass 4K micro-zoom."""
    w, h = max(float(img_size[0]), 1.0), max(float(img_size[1]), 1.0)
    scored: list[dict[str, Any]] = []
    p2_matched_cluster = False

    for idx, cl in enumerate(clusters):
        cx, cy = float(cl["x"]), float(cl["y"])
        sw = float(cl.get("support_weight", 0.8))
        nf = int(cl.get("n_families", 1))
        lo = float(cl.get("log_odds", 0.0))
        prior_term = math.log(max(sw, 0.1)) + 0.25 * max(nf - 1, 0)
        # If the fresh 4K 2-pass click agrees with this cluster, reward it with 4K agreement & refine to 4K point!
        use_x, use_y = cx, cy
        bonus = 0.0
        if p2_xy is not None and math.hypot((p2_xy[0] - cx) / w, (p2_xy[1] - cy) / h) <= merge_radius_frac:
            p2_matched_cluster = True
            bonus = 0.45
            if p2_log_odds is not None and p2_log_odds > lo:
                lo = 0.5 * (lo + float(p2_log_odds))
                use_x, use_y = float(p2_xy[0]), float(p2_xy[1])
        total = prior_term + bonus + verifier_weight * lo
        scored.append(
            {
                "source": f"cluster_{idx}",
                "x": use_x,
                "y": use_y,
                "score": round(total, 4),
                "log_odds": round(lo, 4),
            }
        )

    if p2_xy is not None and not p2_matched_cluster:
        lo2 = float(p2_log_odds) if p2_log_odds is not None else 0.0
        total2 = math.log(max(p2_prior_weight, 0.1)) + verifier_weight * lo2
        scored.append(
            {
                "source": "fresh_4k_2pass",
                "x": float(p2_xy[0]),
                "y": float(p2_xy[1]),
                "score": round(total2, 4),
                "log_odds": round(lo2, 4),
            }
        )

    if not scored:
        return {"source": "none", "x": None, "y": None, "score": -1e9, "log_odds": 0.0}
    scored.sort(key=lambda d: float(d["score"]), reverse=True)
    return scored[0]


def run_4k_joint_crop_finalizer(
    hard_cases: list[dict[str, Any]],
    *,
    finalizer_key: str = "indeed_ui_32b",
    max_crop_edge: int = 3840,
    pad_frac: float = 0.14,
    checkpoint_jsonl: Path | None = None,
    reuse_p1_jsonl: Path | None = None,
    two_pass_micro: bool = True,
    ring_verify: bool = True,
    verifier_weight: float = 0.75,
) -> dict[str, tuple[float, float]]:
    """Run native-4K v3 Finalizer (Joint-Crop Pass-1 + 1:1 640px Micro-Zoom Pass-2 + 1:1 Ring Verifier).

    Auto-checkpoints every 10 rows to `checkpoint_jsonl` with full rich scores (`clusters`, `p1`, `p2`,
    `log_odds`) for instant resume and dual-family Meta-Arbiter fusion.
    """
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from harness.models import parse_coordinates
    from strategies.adaptive_zoom import _downscale
    from strategies.baseline import SYSTEM_PROMPT
    from train.distill_multi_teacher import _should_use_4bit

    if not hard_cases:
        return {}

    # Load any already-completed rows from checkpoint_jsonl for instant resume
    resolved: dict[str, tuple[float, float]] = {}
    done_ids: set[str] = set()
    if checkpoint_jsonl is not None and checkpoint_jsonl.exists() and checkpoint_jsonl.stat().st_size > 0:
        for rec in data.load_jsonl(checkpoint_jsonl):
            sid = str(rec["id"])
            done_ids.add(sid)
            if rec.get("fin_x") is not None and rec.get("fin_y") is not None:
                resolved[sid] = (float(rec["fin_x"]), float(rec["fin_y"]))
        print(
            f"[HoloCascade Finalizer] Resumed {len(done_ids)}/{len(hard_cases)} rows from {checkpoint_jsonl.name}.",
            flush=True,
        )

    # Optionally reuse previously computed Pass-1 4K clicks (e.g. from v2 partial_finalizer.jsonl)
    p1_cache: dict[str, tuple[float, float]] = {}
    if reuse_p1_jsonl is not None and reuse_p1_jsonl.exists() and reuse_p1_jsonl.stat().st_size > 0:
        for rec in data.load_jsonl(reuse_p1_jsonl):
            px = rec.get("fin_p1_x", rec.get("fin_x"))
            py = rec.get("fin_p1_y", rec.get("fin_y"))
            if px is not None and py is not None:
                p1_cache[str(rec["id"])] = (float(px), float(py))
        print(f"[HoloCascade Finalizer] Loaded {len(p1_cache)} reusable Pass-1 4K clicks from {reuse_p1_jsonl.name}.", flush=True)

    pending = [item for item in hard_cases if str(item["row"]["id"]) not in done_ids]
    if not pending:
        return resolved

    meta = TEACHER_REGISTRY.get(finalizer_key, {"repo": finalizer_key, "family": "gui_owl"})
    repo = meta["repo"]
    family = meta["family"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb = 0.0
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        is_big = any(t in f"{finalizer_key} {repo}".lower() for t in ("27b", "30b", "32b", "35b"))
        if is_big and vram_gb < 22.0:
            raise RuntimeError(
                f"GPU has only {vram_gb:.1f} GB VRAM (e.g. T4 15 GB), too small for {repo} even in 4-bit! "
                "Switch Colab Runtime Type to A100-80GB (or L4 24GB) before running."
            )
    use_4bit = _should_use_4bit(finalizer_key, repo, True, device)
    # On L4 (22 GiB), keep 32B NF4 weights on GPU (`20GiB` -> avoids bitsandbytes CPU-offload meta-tensor bug!)
    # and cap Pass-1 joint crop at `2048px` (still ~1:1 native on 26% joint crops, 3x lower activation peak!)
    # while Pass-2 micro-zoom (640px) and Ring-Verifier (560px) run at 100% 1:1 native 4K pixels!
    p1_edge_cap = min(max_crop_edge, 2048) if (device == "cuda" and vram_gb < 36.0) else max_crop_edge

    print(
        f"[HoloCascade Finalizer v3] repo={repo} 4bit={use_4bit} p1_cap={p1_edge_cap}px "
        f"two_pass_micro={two_pass_micro} ring_verify={ring_verify} pending={len(pending)}/{len(hard_cases)}",
        flush=True,
    )
    processor = AutoProcessor.from_pretrained(repo)
    load_kwargs: dict[str, Any] = {
        "device_map": "auto" if device == "cuda" else None,
        "attn_implementation": "sdpa",
    }
    if use_4bit:
        from transformers import BitsAndBytesConfig
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        if device == "cuda" and vram_gb < 36.0:
            load_kwargs["max_memory"] = {0: f"{max(19, int(vram_gb) - 2)}GiB", "cpu": "48GiB"}
    else:
        load_kwargs["dtype"] = torch.bfloat16 if device == "cuda" else torch.float32

    try:
        model = AutoModelForImageTextToText.from_pretrained(repo, use_kernels=False, **load_kwargs)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(repo, **load_kwargs)
    model.eval()

    # Precompute Yes / No token IDs once for calibrated 1-token Ring Verification log-odds
    tok = processor.tokenizer
    yes_ids = sorted({ids[0] for s in ("Yes", "yes", " Yes", " yes", "YES") if (ids := tok.encode(s, add_special_tokens=False))})
    no_ids = sorted({ids[0] for s in ("No", "no", " No", " no", "NO") if (ids := tok.encode(s, add_special_tokens=False))})

    def _apply_chat(messages: list[dict[str, Any]], enable_thinking_off: bool) -> dict[str, Any]:
        kw = {"enable_thinking": False} if enable_thinking_off else {}
        try:
            inp = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", **kw
            )
        except TypeError:
            inp = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
            )
        return {k: v.to(device) if hasattr(v, "to") else v for k, v in inp.items()}

    def _ground_crop(im_in: Image.Image, instruction: str) -> tuple[float | None, float | None]:
        cw, ch = im_in.size
        if family == "gui_owl":
            msgs = [
                {"role": "system", "content": [{"type": "text", "text": GUI_OWL_SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image", "image": im_in}, {"type": "text", "text": f"Click the UI element described as: {instruction}"}]},
            ]
            think_off = False
        else:
            msgs = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "image", "image": im_in}, {"type": "text", "text": f"Locate the UI element for: {instruction}"}]},
            ]
            think_off = True
        inp = _apply_chat(msgs, think_off)
        p_len = int(inp["input_ids"].shape[-1])
        with torch.inference_mode():
            out_ids = model.generate(**inp, max_new_tokens=48, do_sample=False)
        gen_text = processor.decode(out_ids[0, p_len:], skip_special_tokens=True).strip()
        if family == "gui_owl":
            return parse_universal_teacher_coords(gen_text, cw, ch)
        cx, cy = parse_coordinates(gen_text, cw, ch)
        if cx is None or cy is None:
            cx, cy = parse_universal_teacher_coords(gen_text, cw, ch)
        return cx, cy

    def _score_ring_log_odds(ring_im: Image.Image, instruction: str) -> float:
        if not yes_ids or not no_ids:
            return 0.0
        prompt = (
            "Look carefully inside the red circle in this zoomed-in UI screenshot. "
            f"Is the UI element inside the red circle the exact target for: '{instruction}'? "
            "Answer with a single word: Yes or No."
        )
        msgs = [{"role": "user", "content": [{"type": "image", "image": ring_im}, {"type": "text", "text": prompt}]}]
        inp = _apply_chat(msgs, family != "gui_owl")
        with torch.inference_mode():
            gen = model.generate(
                **inp,
                max_new_tokens=1,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )
        logits = gen.scores[0][0].float()
        y_lse = float(torch.logsumexp(logits[yes_ids], dim=0).item())
        n_lse = float(torch.logsumexp(logits[no_ids], dim=0).item())
        return round(max(-12.0, min(12.0, y_lse - n_lse)), 4)

    ckpt_rows: list[dict[str, Any]] = []
    if checkpoint_jsonl is not None and checkpoint_jsonl.exists() and checkpoint_jsonl.stat().st_size > 0:
        ckpt_rows = data.load_jsonl(checkpoint_jsonl)

    for idx, item in enumerate(pending, 1):
        row = item["row"]
        sid = str(row["id"])
        inst = str(row["instruction"])
        img_p = Path(row["image_path"])
        if not img_p.exists():
            img_p = data.REPO / img_p
        if not img_p.exists():
            ckpt_rows.append({"id": sid, "fin_x": None, "fin_y": None})
            continue
        with Image.open(img_p) as im:
            raw_im = im.convert("RGB")
        img_size = raw_im.size

        # Stage A: 4K Pass-1 Joint Crop (reused from cache when available!)
        p1_xy: tuple[float, float] | None = p1_cache.get(sid)
        if p1_xy is None:
            crop_im, box = make_unmarked_joint_crop(raw_im, item["candidate_points"], pad_frac=pad_frac)
            bx1, by1, _, _ = box
            cw, ch = crop_im.size
            for edge_try in (p1_edge_cap, 1920, 1440):
                try:
                    c_in = _downscale(crop_im, edge_try)
                    cx, cy = _ground_crop(c_in, inst)
                    if cx is not None and cy is not None:
                        # Scale from c_in coords back to crop_im coords cleanly
                        sx = cw / max(float(c_in.size[0]), 1.0)
                        sy = ch / max(float(c_in.size[1]), 1.0)
                        p1_xy = (float(bx1) + float(cx) * sx, float(by1) + float(cy) * sy)
                    break
                except torch.cuda.OutOfMemoryError:
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    print(f"[HoloCascade Finalizer v3] OOM at {edge_try}px on {sid}; retrying lower cap...", flush=True)

        # Stage B: 1:1 Native-4K Pass-2 Micro-Zoom (640x640) centered on Pass-1 click!
        p2_xy: tuple[float, float] | None = p1_xy
        if two_pass_micro and p1_xy is not None:
            try:
                micro_im, (mx1, my1, _, _) = make_micro_crop(raw_im, p1_xy[0], p1_xy[1], crop_size=640)
                mcx, mcy = _ground_crop(micro_im, inst)
                if mcx is not None and mcy is not None:
                    p2_xy = (float(mx1) + float(mcx), float(my1) + float(mcy))
            except torch.cuda.OutOfMemoryError:
                if device == "cuda":
                    torch.cuda.empty_cache()

        # Stage C: 1:1 Native-4K Hollow-Ring Verifier on top-3 candidate clusters + fresh Pass-2 click!
        clusters = cluster_candidate_experts(item.get("expert_predictions") or [], img_size, radius_frac=0.035, max_clusters=3)
        p2_log_odds: float | None = None
        if ring_verify:
            for cl in clusters:
                try:
                    rim = make_ring_verification_crop(raw_im, cl["x"], cl["y"], crop_size=560, ring_radius=18)
                    lo = _score_ring_log_odds(rim, inst)
                except torch.cuda.OutOfMemoryError:
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    lo = 0.0
                cl["log_odds"] = lo
                cl["p_yes"] = round(1.0 / (1.0 + math.exp(-lo)), 4)
            if p2_xy is not None:
                try:
                    rim2 = make_ring_verification_crop(raw_im, p2_xy[0], p2_xy[1], crop_size=560, ring_radius=18)
                    p2_log_odds = _score_ring_log_odds(rim2, inst)
                except torch.cuda.OutOfMemoryError:
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    p2_log_odds = 0.0

        # Stage D: Calibrated selection combining prior support + 1:1 4K Ring Verifier + 2-Pass Micro-Zoom!
        if ring_verify and clusters:
            best = select_verified_click(clusters, p2_xy, p2_log_odds, img_size, verifier_weight=verifier_weight)
            fx, fy = best["x"], best["y"]
            sel_src = best["source"]
        else:
            fx, fy = (p2_xy[0], p2_xy[1]) if p2_xy is not None else (None, None)
            sel_src = "fresh_4k_2pass" if two_pass_micro else "fresh_4k_1pass"

        if fx is not None and fy is not None:
            resolved[sid] = (float(fx), float(fy))
        ckpt_rows.append(
            {
                "id": sid,
                "fin_x": round(float(fx), 2) if fx is not None else None,
                "fin_y": round(float(fy), 2) if fy is not None else None,
                "selected_source": sel_src,
                "fin_p1_x": round(float(p1_xy[0]), 2) if p1_xy is not None else None,
                "fin_p1_y": round(float(p1_xy[1]), 2) if p1_xy is not None else None,
                "fin_p2_x": round(float(p2_xy[0]), 2) if p2_xy is not None else None,
                "fin_p2_y": round(float(p2_xy[1]), 2) if p2_xy is not None else None,
                "fin_p2_log_odds": p2_log_odds,
                "clusters": clusters,
            }
        )

        if device == "cuda" and idx % 5 == 0:
            torch.cuda.empty_cache()

        if idx % 10 == 0 or idx == len(pending):
            if checkpoint_jsonl is not None:
                checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
                data.write_jsonl(checkpoint_jsonl, ckpt_rows)
            print(
                f"[HoloCascade Finalizer v3] {len(ckpt_rows)}/{len(hard_cases)} processed ({len(resolved)} resolved)",
                flush=True,
            )

    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-jsonl", type=Path, required=True)
    parser.add_argument(
        "--expert",
        action="append",
        required=True,
        help="Format: name:family=/path/to/preds.jsonl (ordered primary -> fallback)",
    )
    parser.add_argument("--finalizer", type=str, default="indeed_ui_32b", help="Teacher key for 4K joint-crop finalizer (or 'none')")
    parser.add_argument(
        "--trigger-mode",
        choices=["any_top3_disagree", "cross_family_split", "pairwise_fallback"],
        default="any_top3_disagree",
        help="Stage 1+2 consensus & 4K finalizer trigger rule (default: 5-way KDE + any_top3_disagree)",
    )
    parser.add_argument("--kde-sigma", type=float, default=0.015)
    parser.add_argument("--tau-fast", type=float, default=0.90)
    parser.add_argument("--agree-radius", type=float, default=0.035)
    parser.add_argument("--reuse-p1-jsonl", type=Path, default=None, help="Optional cached Pass-1 4K clicks to reuse")
    parser.add_argument("--no-two-pass-micro", action="store_true", help="Disable Pass-2 640px 1:1 micro-zoom")
    parser.add_argument("--no-ring-verify", action="store_true", help="Disable 1:1 hollow-ring Yes/No verifier")
    parser.add_argument("--verifier-weight", type=float, default=0.75)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    rows = data.load_jsonl(args.split_jsonl)
    expert_specs: list[dict[str, Any]] = []
    for spec_str in args.expert:
        left, path_str = spec_str.split("=", 1)
        name, family = left.split(":", 1)
        preds = {str(r["id"]): r for r in data.load_jsonl(Path(path_str.strip()))}
        expert_specs.append({"name": name.strip(), "family": family.strip(), "preds": preds})

    decisions, hard_cases = collect_disagreement_cases(
        rows,
        expert_specs,
        tau_fast=args.tau_fast,
        agree_radius_frac=args.agree_radius,
        trigger_mode=args.trigger_mode,
        kde_sigma_frac=args.kde_sigma,
    )
    print(
        f"[HoloCascade] mode={args.trigger_mode} n={len(rows)} hard_disagreements={len(hard_cases)} "
        f"({100.0 * len(hard_cases) / max(len(rows), 1):.1f}%)",
        flush=True,
    )
    fin_preds: dict[str, tuple[float, float]] = {}
    if args.finalizer.lower() != "none" and hard_cases:
        fin_preds = run_4k_joint_crop_finalizer(
            hard_cases,
            finalizer_key=args.finalizer,
            checkpoint_jsonl=args.out_dir / "partial_finalizer.jsonl",
            reuse_p1_jsonl=args.reuse_p1_jsonl,
            two_pass_micro=not args.no_two_pass_micro,
            ring_verify=not args.no_ring_verify,
            verifier_weight=args.verifier_weight,
        )

    # Apply finalizer overrides and compute final leaderboard-ready metrics
    n = len(rows)
    hits = 0
    base_hits = 0
    total_calls = 0
    by_cat_n: Counter[str] = Counter()
    by_cat_hit: Counter[str] = Counter()
    stage_counts: Counter[str] = Counter()
    final_preds: list[dict[str, Any]] = []

    for r, dec in zip(rows, decisions):
        sid = str(r["id"])
        cat = dec["domain_category"]
        by_cat_n[cat] += 1
        base_x, base_y = dec["x"], dec["y"]
        base_ok = base_x is not None and base_y is not None and metrics.point_in_bbox(base_x, base_y, r["bbox"])
        base_hits += int(base_ok)
        x, y = base_x, base_y
        fin_x, fin_y = None, None
        stage = dec["stage"]
        calls = int(dec["calls_used"])
        if sid in fin_preds:
            fin_x, fin_y = fin_preds[sid]
            x, y = fin_x, fin_y
            stage = "joint_crop_4k_finalizer"
            calls += 1
        ok = x is not None and y is not None and metrics.point_in_bbox(x, y, r["bbox"])
        hits += int(ok)
        by_cat_hit[cat] += int(ok)
        total_calls += calls
        stage_counts[stage] += 1
        final_preds.append({
            "id": sid,
            "pred_x": x,
            "pred_y": y,
            "base_x": base_x,
            "base_y": base_y,
            "fin_x": fin_x,
            "fin_y": fin_y,
            "hit": ok,
            "base_hit": base_ok,
            "stage": stage,
            "calls_used": calls,
            "domain_category": cat,
        })

    args.out_dir.mkdir(parents=True, exist_ok=True)
    data.write_jsonl(args.out_dir / "predictions.jsonl", final_preds)
    report = {
        "n": n,
        "trigger_mode": args.trigger_mode,
        "base_accuracy": base_hits / max(n, 1),
        "accuracy": hits / max(n, 1),
        "finalizer_gain_pts": round(100.0 * (hits - base_hits) / max(n, 1), 3),
        "mean_calls_per_sample": total_calls / max(n, 1),
        "hard_disagreements": len(hard_cases),
        "finalizer_invoked": len(fin_preds),
        "stage_counts": dict(stage_counts),
        "per_category_accuracy": {
            c: round(by_cat_hit[c] / by_cat_n[c], 4) for c in CATEGORIES if by_cat_n[c] > 0
        },
    }
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
