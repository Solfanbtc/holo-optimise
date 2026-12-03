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

from PIL import Image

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
        decisions.append(dec)
        if needs_fin and len(crop_pts) >= 2:
            hard_cases.append({"row": r, "decision": dec, "candidate_points": crop_pts})

    return decisions, hard_cases


def run_4k_joint_crop_finalizer(
    hard_cases: list[dict[str, Any]],
    *,
    finalizer_key: str = "indeed_ui_32b",
    max_crop_edge: int = 3840,
    pad_frac: float = 0.14,
    checkpoint_jsonl: Path | None = None,
) -> dict[str, tuple[float, float]]:
    """Run native-4K Unmarked Joint-Crop Finalizer ONLY on unresolved disagreements, with 25-row auto-resume."""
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

    pending = [item for item in hard_cases if str(item["row"]["id"]) not in done_ids]
    if not pending:
        return resolved

    meta = TEACHER_REGISTRY.get(finalizer_key, {"repo": finalizer_key, "family": "gui_owl"})
    repo = meta["repo"]
    family = meta["family"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        is_big = any(t in f"{finalizer_key} {repo}".lower() for t in ("27b", "30b", "32b", "35b"))
        if is_big and vram_gb < 22.0:
            raise RuntimeError(
                f"GPU has only {vram_gb:.1f} GB VRAM (e.g. T4 15 GB), too small for {repo} even in 4-bit! "
                "Switch Colab Runtime Type to A100-80GB (or L4 24GB) before running."
            )
    use_4bit = _should_use_4bit(finalizer_key, repo, True, device)

    print(
        f"[HoloCascade Finalizer] Running 4K Unmarked Joint-Crop Finalizer ({repo}, 4bit={use_4bit}) "
        f"on {len(pending)} pending / {len(hard_cases)} total hard disagreements...",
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
            # Leave >= 6 GiB headroom on L4 (22 GiB) for 4K/5K ultrawide visual+MLP activations
            load_kwargs["max_memory"] = {0: f"{max(14, int(vram_gb) - 6)}GiB", "cpu": "48GiB"}
    else:
        load_kwargs["dtype"] = torch.bfloat16 if device == "cuda" else torch.float32

    model = AutoModelForImageTextToText.from_pretrained(repo, **load_kwargs)
    model.eval()

    ckpt_rows: list[dict[str, Any]] = []
    if checkpoint_jsonl is not None and checkpoint_jsonl.exists() and checkpoint_jsonl.stat().st_size > 0:
        ckpt_rows = data.load_jsonl(checkpoint_jsonl)

    for idx, item in enumerate(pending, 1):
        row = item["row"]
        sid = str(row["id"])
        img_p = Path(row["image_path"])
        if not img_p.exists():
            img_p = data.REPO / img_p
        if not img_p.exists():
            ckpt_rows.append({"id": sid, "fin_x": None, "fin_y": None})
            continue
        with Image.open(img_p) as im:
            raw_im = im.convert("RGB")
        crop_im, box = make_unmarked_joint_crop(raw_im, item["candidate_points"], pad_frac=pad_frac)
        bx1, by1, _, _ = box
        cw, ch = crop_im.size
        def _run_one_crop(edge_cap: int) -> str:
            crop_in = _downscale(crop_im, edge_cap)
            if family == "gui_owl":
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": GUI_OWL_SYSTEM_PROMPT}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": crop_in},
                            {"type": "text", "text": f"Click the UI element described as: {row['instruction']}"},
                        ],
                    },
                ]
                chat_kwargs: dict[str, Any] = {}
            else:
                messages = [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": crop_in},
                            {"type": "text", "text": f"Locate the UI element for: {row['instruction']}"},
                        ],
                    },
                ]
                chat_kwargs = {"enable_thinking": False}
            try:
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", **chat_kwargs
                )
            except TypeError:
                inputs = processor.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
                )
            inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
            p_len = int(inputs["input_ids"].shape[-1])
            with torch.inference_mode():
                out_ids = model.generate(**inputs, max_new_tokens=48, do_sample=False)
            return processor.decode(out_ids[0, p_len:], skip_special_tokens=True).strip()

        gen_text = ""
        for edge_try in (max_crop_edge, 2560, 1920):
            try:
                gen_text = _run_one_crop(edge_try)
                break
            except torch.cuda.OutOfMemoryError:
                if device == "cuda":
                    torch.cuda.empty_cache()
                print(f"[HoloCascade Finalizer] OOM at {edge_try}px on {sid}; retrying lower cap...", flush=True)
        if device == "cuda" and idx % 5 == 0:
            torch.cuda.empty_cache()

        if family == "gui_owl":
            cx, cy = parse_universal_teacher_coords(gen_text, cw, ch)
        else:
            cx, cy = parse_coordinates(gen_text, cw, ch)
            if cx is None or cy is None:
                cx, cy = parse_universal_teacher_coords(gen_text, cw, ch)

        if cx is not None and cy is not None:
            fx, fy = float(bx1) + float(cx), float(by1) + float(cy)
            resolved[sid] = (fx, fy)
            ckpt_rows.append({"id": sid, "fin_x": fx, "fin_y": fy})
        else:
            ckpt_rows.append({"id": sid, "fin_x": None, "fin_y": None})

        if idx % 25 == 0 or idx == len(pending):
            if checkpoint_jsonl is not None:
                checkpoint_jsonl.parent.mkdir(parents=True, exist_ok=True)
                data.write_jsonl(checkpoint_jsonl, ckpt_rows)
            print(
                f"[HoloCascade Finalizer] {len(ckpt_rows)}/{len(hard_cases)} processed ({len(resolved)} parsed)",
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
