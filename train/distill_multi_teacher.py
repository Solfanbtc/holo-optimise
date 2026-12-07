"""Per-Category Multi-Teacher Ensemble & Multi-Scale Zoom Trajectory Distiller.

Implements Paul's Per-Category Multi-Teacher Super-Distillation strategy:
  1. Evaluates and collects predictions from multiple frontier open-weight teachers
     across families:
       - `intelligence-indeed/Indeed-UI-32B` (Qwen3-VL / GUI-Owl-1.5, 82.7% SS-Pro)
       - `vocaela/KV-Ground-8B-BaseGuiOwl1.5-0315` (Qwen3-VL / GRPO, 80.5% SS-Pro)
       - `mPLUG/GUI-Owl-1.5-32B-Instruct` (Qwen3-VL, 80.3% SS-Pro)
       - `Hcompany/Holo4-27B` / `Hcompany/Holo4-35B-A3B` (Qwen3.5, same tokenizer!)
  2. Measures each teacher's verified hit-rate PER DOMAIN CATEGORY
     (`dev`, `creative`, `cad`, `scientific`, `office`, `os`) to build a
     Category Champion Matrix.
  3. Purges noisy public labels (~30% error rate noted by KV-Ground) via
     Multi-Teacher Verified Bbox-Hit Filtering (keeps only samples where at least
     one frontier teacher hits the ground-truth bbox).
  4. Selects the best verified click per sample using Category Champion priority
     + spatial consensus, AND synthesizes Multi-Scale Zoom Trajectories
     (`1.0x` full screen + `0.50x` coarse zoom + `0.25x` fine zoom crops) so the
     0.8B student learns native zoom-in localization, not just Pass-1 clicks.
  5. Exports both:
       - Unified `super_distill.jsonl` (for backbone SFT / W2S-OPD / cOPD)
       - Per-category `by_category/<category>.jsonl` (for 6x 40 MB Domain LoRAs)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data, metrics
from strategies.adaptive_zoom import _downscale
from train import data_builder
from train.distill_gui_owl_dataspace import GUI_OWL_SYSTEM_PROMPT, parse_gui_owl_coords


def _crop_around_point(
    image: Image.Image, cx: float, cy: float, *, crop_frac: float
) -> tuple[Image.Image, tuple[int, int, int, int]]:
    w, h = image.size
    cw = max(64, min(w, int(round(w * crop_frac))))
    ch = max(64, min(h, int(round(h * crop_frac))))
    x1 = max(0, min(w - cw, int(round(cx - cw / 2.0))))
    y1 = max(0, min(h - ch, int(round(cy - ch / 2.0))))
    box = (x1, y1, x1 + cw, y1 + ch)
    return image.crop(box), box

CATEGORIES = ("dev", "creative", "cad", "scientific", "office", "os")

_CATEGORY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "dev": (
        "vscode", "vs code", "visual studio", "pycharm", "intellij", "android studio",
        "xcode", "terminal", "iterm", "github", "git", "jupyter", "sublime", "vim",
        "cursor", "docker", "postman", "devtools", "inspector", "code", "ide",
    ),
    "creative": (
        "photoshop", "illustrator", "premiere", "after effects", "blender", "figma",
        "davinci", "fl studio", "ableton", "gimp", "inkscape", "krita", "lightroom",
        "indesign", "sketch", "canva", "audacity", "obs", "unreal", "unity", "creative",
    ),
    "cad": (
        "autocad", "solidworks", "vivado", "inventor", "fusion", "catia", "freecad",
        "revit", "rhino", "kicad", "altium", "cad", "3d", "mesh", "extrude",
    ),
    "scientific": (
        "origin", "matlab", "stata", "eviews", "spss", "rstudio", "r studio",
        "mathematica", "qgis", "imagej", "labview", "scientific", "plot", "graph",
    ),
    "office": (
        "word", "excel", "powerpoint", "libreoffice", "calc", "writer", "impress",
        "sheets", "docs", "slides", "notion", "outlook", "gmail", "slack", "teams",
        "calendar", "pdf", "acrobat", "office", "spreadsheet",
    ),
    "os": (
        "macos", "windows", "ubuntu", "linux", "vmware", "finder", "explorer",
        "settings", "system", "desktop", "taskbar", "dock", "browser", "chrome",
        "firefox", "safari", "edge", "web", "os",
    ),
}

# Canonical open-weight frontier teachers covering ALL top families on the ScreenSpot-Pro leaderboard.
TEACHER_REGISTRY: dict[str, dict[str, str]] = {
    "indeed_ui_32b": {
        "repo": "intelligence-indeed/Indeed-UI-32B",
        "family": "gui_owl",
    },
    "kv_ground_8b": {
        "repo": "vocaela/KV-Ground-8B-BaseGuiOwl1.5-0315",
        "family": "gui_owl",
    },
    "gui_owl_32b": {
        "repo": "mPLUG/GUI-Owl-1.5-32B-Instruct",
        "family": "gui_owl",
    },
    "holo4_27b": {
        "repo": "Hcompany/Holo4-27B",
        "family": "holo_qwen35",
    },
    "holo4_35b_a3b": {
        "repo": "Hcompany/Holo4-35B-A3B",
        "family": "holo_qwen35",
    },
    "ui_venus_2_9b": {
        "repo": "inclusionAI/UI-Venus-2-9B",
        "family": "holo_qwen35",
    },
    "ui_venus_15_30b": {
        "repo": "inclusionAI/UI-Venus-1.5-30B-A3B",
        "family": "gui_owl",
    },
    "mai_ui_8b": {
        "repo": "Tongyi-MAI/MAI-UI-8B",
        "family": "gui_owl",
    },
    "holo2_30b_a3b": {
        "repo": "Hcompany/Holo2-30B-A3B",
        "family": "holo_qwen35",
    },
}


def parse_universal_teacher_coords(text: str, img_w: int, img_h: int) -> tuple[float | None, float | None]:
    """Parse [0, 1000] coordinates from GUI-Owl / Indeed-UI / KV-Ground / MAI-UI / UI-Venus outputs."""
    import re

    px, py = parse_gui_owl_coords(text, img_w, img_h)
    if px is not None and py is not None:
        return px, py
    # Fallback for `[x, y]` or `(x, y)` or `<point>x y</point>` formats emitted by UI-Venus / MAI-UI.
    for pat in (
        r'[\[\(]\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*[\]\)]',
        r'<point>\s*(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s*</point>',
    ):
        m = re.search(pat, text or "")
        if m:
            nx, ny = float(m.group(1)), float(m.group(2))
            if 0.0 <= nx <= 1000.0 and 0.0 <= ny <= 1000.0:
                return (nx / 1000.0) * img_w, (ny / 1000.0) * img_h
    return None, None


def infer_domain_category(row: dict[str, Any]) -> str:
    """Classify a GUI grounding sample into one of the 6 canonical ScreenSpot-Pro domains."""
    group = str(row.get("group") or "").strip().lower()
    if group in CATEGORIES:
        return group
    if group in {"development", "devops"}:
        return "dev"
    if group in {"engineering"}:
        return "cad"
    if group in {"operating system", "system"}:
        return "os"

    haystack = " ".join(
        str(row.get(k) or "") for k in ("application", "source", "platform", "instruction")
    ).lower()
    for cat in ("cad", "scientific", "creative", "dev", "office", "os"):
        for kw in _CATEGORY_KEYWORDS[cat]:
            if kw in haystack:
                return cat
    return "os"


def build_category_champion_matrix(
    rows: list[dict[str, Any]],
    teacher_preds: dict[str, dict[str, tuple[float, float]]],
) -> dict[str, dict[str, Any]]:
    """Compute per-category accuracy for every teacher and identify the #1 champion per domain.

    Args:
        rows: Canonical grounding rows containing `id` and `bbox`.
        teacher_preds: Mapping `teacher_name -> {sample_id: (x, y)}`.

    Returns:
        Dict keyed by category (`dev`, `creative`, `cad`, `scientific`, `office`, `os`, `overall`)
        with per-teacher accuracy, counts, and ordered `ranking` (`champion` first).
    """
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[infer_domain_category(r)].append(r)

    matrix: dict[str, dict[str, Any]] = {}
    teacher_names = sorted(teacher_preds.keys())

    for scope in list(CATEGORIES) + ["overall"]:
        subset = rows if scope == "overall" else by_cat.get(scope, [])
        scores: dict[str, float] = {}
        hits_map: dict[str, int] = {}
        eval_map: dict[str, int] = {}
        for tname in teacher_names:
            preds = teacher_preds[tname]
            n_eval = 0
            n_hit = 0
            for r in subset:
                xy = preds.get(r["id"])
                if xy is None:
                    continue
                n_eval += 1
                if metrics.point_in_bbox(xy[0], xy[1], r["bbox"]):
                    n_hit += 1
            eval_map[tname] = n_eval
            hits_map[tname] = n_hit
            scores[tname] = (n_hit / n_eval) if n_eval > 0 else 0.0

        ranking = sorted(teacher_names, key=lambda t: (scores[t], hits_map[t]), reverse=True)
        matrix[scope] = {
            "n_samples": len(subset),
            "scores": {t: round(scores[t], 4) for t in ranking},
            "hits": {t: hits_map[t] for t in ranking},
            "evaluated": {t: eval_map[t] for t in ranking},
            "champion": ranking[0] if ranking else None,
            "ranking": ranking,
        }
    return matrix


def select_best_teacher_click(
    row: dict[str, Any],
    teacher_preds: dict[str, dict[str, tuple[float, float]]],
    champion_matrix: dict[str, dict[str, Any]],
) -> tuple[tuple[float, float] | None, str | None, list[str]]:
    """Select the highest-trust verified teacher click inside `row['bbox']`.

    Rules:
      1. Collect all teachers whose predicted `(x, y)` lands strictly inside `row['bbox']`.
      2. If zero teachers hit -> sample is likely noisy/corrupted (drop it during noise purge!).
      3. Among hitting teachers, compute weighted consensus weighted by each teacher's
         category accuracy (giving the category champion priority), and pick the exact
         verified click closest to that weighted consensus (or champion click on ties) so
         the coordinate stays strictly on a real UI anchor inside the bbox.
    """
    cat = infer_domain_category(row)
    cat_info = champion_matrix.get(cat) or champion_matrix.get("overall") or {}
    cat_scores: dict[str, float] = cat_info.get("scores") or {}
    ranking: list[str] = cat_info.get("ranking") or sorted(teacher_preds.keys())

    valid: list[tuple[str, float, float, float]] = []
    for tname in ranking:
        xy = teacher_preds.get(tname, {}).get(row["id"])
        if xy is None:
            continue
        if metrics.point_in_bbox(xy[0], xy[1], row["bbox"]):
            w = max(0.05, float(cat_scores.get(tname, 0.5)))
            valid.append((tname, float(xy[0]), float(xy[1]), w))

    if not valid:
        return None, None, []

    hitting_names = [v[0] for v in valid]
    if len(valid) == 1:
        tname, x, y, _ = valid[0]
        return (x, y), tname, hitting_names

    # Weighted centroid inside bbox (convex -> guaranteed inside bbox), then snap to
    # best hitting teacher closest to consensus (tie-break by category rank).
    w_sum = sum(v[3] for v in valid)
    cx = sum(v[1] * v[3] for v in valid) / w_sum
    cy = sum(v[2] * v[3] for v in valid) / w_sum

    best = min(
        valid,
        key=lambda v: (
            math.hypot(v[1] - cx, v[2] - cy) / max(v[3], 0.05),
            ranking.index(v[0]) if v[0] in ranking else 999,
        ),
    )
    return (best[1], best[2]), best[0], hitting_names


def synthesize_zoom_crops_for_row(
    row: dict[str, Any],
    click_xy: tuple[float, float],
    crop_out_dir: Path,
    *,
    scales: tuple[float, ...] = (0.50, 0.25),
    jitter_frac: float = 0.08,
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    """Generate native Multi-Scale Zoom Trajectory samples (`0.50x`, `0.25x`) from a verified click.

    Why this matters:
      Our 0.8B student was previously trained ONLY on full-screen Pass-1 images, yet
      at inference it runs 2-pass / 3-pass zoom (`0.50x` -> `0.25x`). By saving real
      slightly-jittered zoom crops around the verified teacher click and remapping
      `bbox` + `teacher_click_xy` into crop coordinates, the 0.8B learns pixel-sharp
      micro-icon grounding across every zoom stage!
    """
    img_p = Path(row["image_path"])
    if not img_p.exists():
        return []
    rng = rng or random.Random(42)
    crop_out_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(img_p) as im:
        raw_im = im.convert("RGB")
    ow, oh = raw_im.size
    tx, ty = float(click_xy[0]), float(click_xy[1])
    x1, y1, x2, y2 = [float(v) for v in row["bbox"]]

    out_rows: list[dict[str, Any]] = []
    for scale in scales:
        # Small realistic Pass-1 drift jitter so the student learns to correct imperfect crops.
        jx = tx + rng.uniform(-jitter_frac, jitter_frac) * (ow * scale)
        jy = ty + rng.uniform(-jitter_frac, jitter_frac) * (oh * scale)
        jx = max(0.0, min(float(ow - 1), jx))
        jy = max(0.0, min(float(oh - 1), jy))

        crop_im, box = _crop_around_point(raw_im, jx, jy, crop_frac=scale)
        cx1, cy1, cx2, cy2 = box
        cw, ch = crop_im.size

        # Ensure the verified teacher click stays comfortably inside the crop.
        local_tx = tx - cx1
        local_ty = ty - cy1
        if not (2.0 <= local_tx <= cw - 2.0 and 2.0 <= local_ty <= ch - 2.0):
            continue

        # Remap GT bbox into crop coordinates (clamped to crop bounds).
        nb_x1 = max(0, min(cw, int(round(x1 - cx1))))
        nb_y1 = max(0, min(ch, int(round(y1 - cy1))))
        nb_x2 = max(0, min(cw, int(round(x2 - cx1))))
        nb_y2 = max(0, min(ch, int(round(y2 - cy1))))
        if nb_x2 <= nb_x1 or nb_y2 <= nb_y1:
            continue

        tag = f"z{int(round(scale * 100))}"
        key_hash = hashlib.md5(f"{row['id']}_{tag}".encode()).hexdigest()[:12]
        crop_path = crop_out_dir / f"{key_hash}_{tag}.png"
        if not crop_path.exists():
            crop_im.save(crop_path, format="PNG")

        new_row = dict(row)
        new_row["id"] = f"{row['id']}_{tag}"
        new_row["image_path"] = str(crop_path)
        new_row["img_size"] = [cw, ch]
        new_row["bbox"] = [nb_x1, nb_y1, nb_x2, nb_y2]
        new_row["teacher_click_xy"] = [round(local_tx, 2), round(local_ty, 2)]
        new_row["zoom_scale"] = scale
        out_rows.append(new_row)

    return out_rows


def fuse_digit_probs(
    hitting_teachers: list[str],
    teacher_digit_probs: dict[str, dict[str, list[list[float]]]],
    sample_id: str,
    cat_scores: dict[str, float],
) -> list[list[float]] | None:
    """Fuse 10-way digit probability vectors across hitting cross-tokenizer teachers."""
    usable: list[tuple[float, list[list[float]]]] = []
    for tname in hitting_teachers:
        dp = teacher_digit_probs.get(tname, {}).get(sample_id)
        if dp and all(len(v) == 10 for v in dp):
            usable.append((max(0.05, float(cat_scores.get(tname, 0.5))), dp))
    if not usable:
        return None
    # Keep teachers whose coordinate digit length matches the highest-weighted teacher.
    usable.sort(key=lambda x: x[0], reverse=True)
    target_len = len(usable[0][1])
    aligned = [(w, dp) for w, dp in usable if len(dp) == target_len]
    w_sum = sum(w for w, _ in aligned)
    fused: list[list[float]] = []
    for pos in range(target_len):
        vec = [0.0] * 10
        for w, dp in aligned:
            for d in range(10):
                vec[d] += (w / w_sum) * float(dp[pos][d])
        s = sum(vec)
        fused.append([round(v / max(s, 1e-8), 5) for v in vec])
    return fused


def fuse_multi_teacher_dataset(
    rows: list[dict[str, Any]],
    teacher_preds: dict[str, dict[str, tuple[float, float]]],
    out_dir: Path,
    *,
    teacher_digit_probs: dict[str, dict[str, list[list[float]]]] | None = None,
    min_agreeing_teachers: int = 1,
    synthesize_zoom: bool = False,
    zoom_scales: tuple[float, ...] = (0.50, 0.25),
    seed: int = 42,
) -> dict[str, Any]:
    """Build verified Super-Distillation unified JSONL + 6 per-category LoRA JSONLs."""
    out_dir.mkdir(parents=True, exist_ok=True)
    by_cat_dir = out_dir / "by_category"
    by_cat_dir.mkdir(parents=True, exist_ok=True)
    crop_dir = out_dir / "zoom_crops"

    champion_matrix = build_category_champion_matrix(rows, teacher_preds)
    rng = random.Random(seed)

    unified: list[dict[str, Any]] = []
    per_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dropped_noisy = 0
    zoom_added = 0
    soft_digit_attached = 0

    for row in rows:
        click_xy, winner, hitting = select_best_teacher_click(row, teacher_preds, champion_matrix)
        if click_xy is None or len(hitting) < min_agreeing_teachers:
            dropped_noisy += 1
            continue

        cat = infer_domain_category(row)
        enriched = dict(row)
        enriched["domain_category"] = cat
        enriched["teacher_click_xy"] = [round(click_xy[0], 2), round(click_xy[1], 2)]
        enriched["teacher_winner"] = winner
        enriched["teachers_hit"] = hitting
        enriched["teacher_consensus_count"] = len(hitting)
        enriched["zoom_scale"] = 1.0

        if teacher_digit_probs:
            cat_scores = (champion_matrix.get(cat) or {}).get("scores") or {}
            fused_dp = fuse_digit_probs(hitting, teacher_digit_probs, str(row["id"]), cat_scores)
            if fused_dp:
                enriched["teacher_digit_probs"] = fused_dp
                soft_digit_attached += 1

        unified.append(enriched)
        per_cat[cat].append(enriched)

        if synthesize_zoom:
            z_rows = synthesize_zoom_crops_for_row(
                enriched, click_xy, crop_dir, scales=zoom_scales, rng=rng
            )
            for zr in z_rows:
                zr.pop("teacher_digit_probs", None)  # crop coords differ from full-screen digit probs
                unified.append(zr)
                per_cat[cat].append(zr)
                zoom_added += 1

    data.write_jsonl(out_dir / "super_distill.jsonl", unified)
    for cat in CATEGORIES:
        data.write_jsonl(by_cat_dir / f"{cat}.jsonl", per_cat.get(cat, []))

    summary = {
        "input_rows": len(rows),
        "verified_base_rows": len(unified) - zoom_added,
        "dropped_noisy_rows": dropped_noisy,
        "soft_digit_rows": soft_digit_attached,
        "zoom_trajectory_rows": zoom_added,
        "total_super_distill_rows": len(unified),
        "per_category_counts": {cat: len(per_cat.get(cat, [])) for cat in CATEGORIES},
        "champion_matrix": champion_matrix,
    }
    (out_dir / "multi_teacher_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def _is_small_model_name(low_name: str) -> bool:
    """Return True for <=9B models without falsely matching '27b'/'32b' on '7b'/'2b'."""
    import re
    return bool(re.search(r"(?<![0-9])(0\.8b|4b|7b|8b|9b)(?![a-z0-9])", low_name))


def _should_use_4bit(teacher_key: str, repo: str, load_4bit: bool, device: str) -> bool:
    """Use native bf16 on 80GB A100 (2.5-3x faster than NF4!) unless model exceeds VRAM."""
    if not load_4bit or device != "cuda":
        return False
    import torch

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    low_name = f"{teacher_key} {repo}".lower()
    is_small = _is_small_model_name(low_name)
    if is_small and vram_gb >= 22.0:
        return False  # 8B in native bf16 = ~16GB -> fits on L4 & A100, 3x faster than 4-bit!
    if vram_gb >= 74.0 and not any(tag in low_name for tag in ("72b", "235b")):
        return False  # 27B-32B in native bf16 = 54-64GB -> fits on A100-80GB, 2.5x faster!
    return True


# Exact official Qwen3-VL / GUI-Owl-1.5 / Indeed-UI / KV-Ground <tools> system prompt (82.7% / 80.5% SS-Pro)
QWEN3VL_OFFICIAL_SYSTEM_PROMPT = """You are a helpful assistant. The user will give you an instruction, and you MUST left click on the corresponding UI element via tool call. If you are not sure about where to click, guess a most likely one.

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{"type": "function", "function": {"name": "computer_use", "description": "Use a mouse to interact with a computer.\\n* The screen's resolution is 1000x1000.\\n* Make sure to click any buttons, links, icons, etc with the cursor tip in the center of the element. \\n* You can only use the left_click action to interact with the computer.", "parameters": {"properties": {"action": {"description": "The action to perform. The available actions are:\\n* `left_click`: Click the left mouse button with coordinate (x, y).", "enum": ["left_click"], "type": "string"}, "coordinate": {"description": "(x, y): The x (pixels from the left edge) and y (pixels from the top edge) coordinates to move the mouse to. Required only by `action=left_click`.", "type": "array"}, "required": ["action"], "type": "object"}}}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""


def parse_tool_call_coords(text: str, w: int, h: int) -> tuple[float | None, float | None]:
    """Parse official Qwen3-VL `<tool_call>` JSON coordinates normalized to [0, 1000]."""
    if "<tool_call>" in text:
        try:
            start = text.index("<tool_call>") + len("<tool_call>")
            end = text.index("</tool_call>", start) if "</tool_call>" in text[start:] else len(text)
            obj = json.loads(text[start:end].strip())
            args = obj.get("arguments") or {}
            if args.get("action") == "refusal":
                return (None, None)
            coord = args.get("coordinate")
            if isinstance(coord, (list, tuple)) and len(coord) >= 2:
                cx, cy = float(coord[0]), float(coord[1])
                if cx >= 0 and cy >= 0:
                    return (w * cx / 1000.0, h * cy / 1000.0)
        except Exception:
            pass
    return parse_universal_teacher_coords(text, w, h)


def run_single_teacher_labeler(
    input_jsonl: Path,
    out_preds_jsonl: Path,
    *,
    teacher_key: str,
    teacher_repo: str | None = None,
    max_samples: int = 3000,
    load_4bit: bool = True,
    max_image_edge: int = 1920,
    eval_split: bool = False,
    zoom_in: bool = False,
    zoom_crop_frac: float = 0.45,
    native_qwen3vl: bool = False,
    resize_to_origin: bool = False,
) -> dict[str, Any]:
    """Run one frontier open-weight teacher on clean training rows or eval split (+ optional 2-pass Zoom-In & zc)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    from harness.models import parse_coordinates
    from strategies.baseline import SYSTEM_PROMPT
    from strategies.zoom_consistency import compute_zoom_consistency

    meta = TEACHER_REGISTRY.get(teacher_key, {"repo": teacher_repo or teacher_key, "family": "gui_owl"})
    repo = teacher_repo or meta["repo"]
    family = meta["family"]

    rows = data.load_jsonl(input_jsonl)
    if not eval_split:
        forbidden = data_builder.load_forbidden_hashes()
        rows, n_leak = data_builder.filter_contaminated(rows, forbidden)
        if n_leak > 0:
            print(f"[multi_teacher:{teacher_key}] Dropped {n_leak} contaminated rows (SHA-256).", flush=True)
    rows = rows[:max_samples]
    if not rows:
        raise RuntimeError(f"[multi_teacher:{teacher_key}] Zero rows remaining in {input_jsonl}")

    # Auto-resume from partial file on Drive so zero GPU compute is ever lost!
    preds: list[dict[str, Any]] = []
    done_ids: set[str] = set()
    if out_preds_jsonl.exists() and out_preds_jsonl.stat().st_size > 0:
        existing = data.load_jsonl(out_preds_jsonl)
        for rec in existing:
            preds.append(rec)
            done_ids.add(str(rec["id"]))
        if len(done_ids) >= len(rows):
            hits = sum(1 for r in preds if r.get("hit"))
            print(f"[multi_teacher:{teacher_key}] Already complete ({len(preds)}/{len(rows)}, acc={hits/max(len(preds),1):.1%}).", flush=True)
            return {"teacher": teacher_key, "repo": repo, "n": len(preds), "hits": hits, "acc": hits / max(len(preds), 1)}
        print(f"[multi_teacher:{teacher_key}] Resuming from {len(done_ids)}/{len(rows)} saved rows.", flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    use_4bit = _should_use_4bit(teacher_key, repo, load_4bit, device)
    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if device == "cuda" else 0.0
    if native_qwen3vl:
        # Official Indeed-UI / KV-Ground recipe: 0.5x crop + resize_to_origin + full native 4K on A100 (>=38GB)!
        zoom_crop_frac = 0.50
        resize_to_origin = True
        max_image_edge = 4096 if vram_gb >= 38.0 else 2560
    print(
        f"[multi_teacher:{teacher_key}] Loading {repo} (family={family}, 4bit={use_4bit}, zoom_in={zoom_in}, "
        f"native_qwen3vl={native_qwen3vl}, max_edge={max_image_edge}, resize_to_origin={resize_to_origin})...",
        flush=True,
    )
    if native_qwen3vl:
        max_pix = 99999999 if vram_gb >= 38.0 else 3686400
        processor = AutoProcessor.from_pretrained(repo, min_pixels=65536, max_pixels=max_pix)
    else:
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
        if device == "cuda":
            vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if vram_gb < 36.0:
                load_kwargs["max_memory"] = {0: f"{max(18, int(vram_gb) - 2)}GiB", "cpu": "48GiB"}
    else:
        load_kwargs["dtype"] = dtype

    # AutoModelForImageTextToText dispatches Qwen3VL, Qwen3VLMoe (UI-Venus-1.5-30B-A3B), and Qwen3_5 cleanly!
    try:
        model = AutoModelForImageTextToText.from_pretrained(repo, use_kernels=False, **load_kwargs)
    except TypeError:
        model = AutoModelForImageTextToText.from_pretrained(repo, **load_kwargs)
    model.eval()

    digit_ids = [
        int(processor.tokenizer.encode(str(d), add_special_tokens=False)[-1])
        for d in range(10)
    ]
    digit_id_set = set(digit_ids)
    digit_ids_t = torch.tensor(digit_ids, device=device, dtype=torch.long)

    def _infer_one(im_in: Image.Image, instr: str, w_ref: int, h_ref: int, capture_probs: bool):
        if native_qwen3vl and family == "gui_owl":
            messages = [
                {"role": "system", "content": [{"type": "text", "text": QWEN3VL_OFFICIAL_SYSTEM_PROMPT}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im_in},
                        {"type": "text", "text": instr},
                    ],
                },
            ]
            chat_kwargs = {}
            max_tok = 96
        elif family == "gui_owl":
            messages = [
                {"role": "system", "content": [{"type": "text", "text": GUI_OWL_SYSTEM_PROMPT}]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": im_in},
                        {"type": "text", "text": f"Click the UI element described as: {instr}"},
                    ],
                },
            ]
            chat_kwargs = {}
            max_tok = 48
        else:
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
            chat_kwargs = {"enable_thinking": False}
            max_tok = 48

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
            gen = model.generate(
                **inputs,
                max_new_tokens=max_tok,
                do_sample=False,
                output_scores=capture_probs,
                return_dict_in_generate=True,
            )
        gen_seq = gen.sequences[0, p_len:]
        gen_text = processor.decode(gen_seq, skip_special_tokens=True).strip()

        dprobs: list[list[float]] = []
        if capture_probs and gen.scores:
            for step_i, tid_t in enumerate(gen_seq):
                tid = int(tid_t.item())
                if tid in digit_id_set and step_i < len(gen.scores):
                    d_logits = gen.scores[step_i][0, digit_ids_t].float()
                    d_p = torch.softmax(d_logits / 1.5, dim=-1).cpu().tolist()
                    dprobs.append([round(float(v), 5) for v in d_p])

        if native_qwen3vl and family == "gui_owl":
            px, py = parse_tool_call_coords(gen_text, w_ref, h_ref)
        elif family == "gui_owl":
            px, py = parse_universal_teacher_coords(gen_text, w_ref, h_ref)
        else:
            px, py = parse_coordinates(gen_text, w_ref, h_ref)
            if px is None or py is None:
                px, py = parse_universal_teacher_coords(gen_text, w_ref, h_ref)
        return px, py, dprobs, gen_text

    def _infer_safe(im_raw: Image.Image, instr: str, w_ref: int, h_ref: int, capture_probs: bool):
        edges = [max_image_edge, 2560, 1920, 1440] if max_image_edge > 2560 else [max_image_edge, 1920, 1440]
        last_err: Exception | None = None
        for edge in edges:
            try:
                im_cur = _downscale(im_raw, edge) if max(im_raw.size) > edge else im_raw
                return _infer_one(im_cur, instr, w_ref, h_ref, capture_probs)
            except torch.cuda.OutOfMemoryError as exc:
                last_err = exc
                torch.cuda.empty_cache()
        raise last_err if last_err is not None else RuntimeError("OOM in _infer_safe")

    hits = sum(1 for r in preds if r.get("hit"))
    for idx, row in enumerate(rows, 1):
        if str(row["id"]) in done_ids:
            continue
        img_p = Path(row["image_path"])
        if not img_p.exists():
            img_p = data.REPO / img_p
        if not img_p.exists():
            continue
        with Image.open(img_p) as im:
            raw_im = im.convert("RGB")
        ow, oh = raw_im.size

        p1_x, p1_y, digit_probs_row, gen_text = _infer_safe(
            raw_im, row["instruction"], ow, oh, capture_probs=not zoom_in
        )
        px, py, zc = p1_x, p1_y, 0.5

        if zoom_in and p1_x is not None and p1_y is not None:
            crop_im, box = _crop_around_point(raw_im, p1_x, p1_y, crop_frac=zoom_crop_frac)
            bx1, by1, bx2, by2 = box
            cw, ch = crop_im.size
            if resize_to_origin:
                # Official Indeed-UI / KV-Ground zoom-in: upscale 0.5x crop back to original image size!
                crop_for_model = crop_im.resize((ow, oh), Image.BICUBIC)
            else:
                crop_for_model = crop_im
            c_x, c_y, _, gen_text2 = _infer_safe(
                crop_for_model, row["instruction"], cw, ch, capture_probs=False
            )
            if c_x is not None and c_y is not None:
                px = float(bx1) + float(c_x)
                py = float(by1) + float(c_y)
                zc = float(compute_zoom_consistency((p1_x, p1_y), (px, py), box))
                gen_text = gen_text2

        ok = (px is not None and py is not None and metrics.point_in_bbox(px, py, row["bbox"]))
        if ok:
            hits += 1
        preds.append({
            "id": row["id"],
            "teacher": teacher_key,
            "domain_category": infer_domain_category(row),
            "p1_x": p1_x,
            "p1_y": p1_y,
            "pred_x": px,
            "pred_y": py,
            "zoom_consistency": round(zc, 4),
            "hit": ok,
            "digit_probs": digit_probs_row,
            "raw": gen_text,
        })
        n_cur = len(preds)
        if n_cur % 25 == 0 or idx == len(rows):
            print(
                f"[multi_teacher:{teacher_key}] {n_cur}/{len(rows)} | hits={hits} ({hits/max(n_cur,1):.1%})",
                flush=True,
            )
            data.write_jsonl(out_preds_jsonl, preds)

    data.write_jsonl(out_preds_jsonl, preds)
    return {"teacher": teacher_key, "repo": repo, "n": len(preds), "hits": hits, "acc": hits / max(len(preds), 1)}


def load_teacher_preds_file(path: Path) -> tuple[dict[str, tuple[float, float]], dict[str, list[list[float]]]]:
    """Load `id -> (x, y)` and optional `id -> digit_probs` from a labeler or harness JSONL."""
    coords: dict[str, tuple[float, float]] = {}
    dprobs: dict[str, list[list[float]]] = {}
    for row in data.load_jsonl(path):
        sid = str(row["id"])
        px = row.get("pred_x") if "pred_x" in row else row.get("x")
        py = row.get("pred_y") if "pred_y" in row else row.get("y")
        if px is not None and py is not None:
            coords[sid] = (float(px), float(py))
        if row.get("digit_probs"):
            dprobs[sid] = row["digit_probs"]
    return coords, dprobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_label = sub.add_parser("label", help="Run one frontier teacher on clean training rows")
    p_label.add_argument("--input", type=Path, required=True)
    p_label.add_argument("--out", type=Path, required=True)
    p_label.add_argument("--teacher", type=str, required=True, help="Key in TEACHER_REGISTRY or HF repo")
    p_label.add_argument("--max-samples", type=int, default=3000)
    p_label.add_argument("--no-4bit", action="store_true")
    p_label.add_argument("--eval-split", action="store_true", help="Allow labeling held-out eval splits for cascade eval")
    p_label.add_argument("--zoom-in", action="store_true", help="Enable 2-pass coarse-to-fine zoom + zoom_consistency logging")
    p_label.add_argument(
        "--native-qwen3vl",
        action="store_true",
        help="Use official Qwen3-VL <tools> prompt + full 4K native resolution + 0.5x resize_to_origin=True zoom (82.7%/80.5% recipe)",
    )

    p_fuse = sub.add_parser("fuse", help="Fuse multiple teacher JSONLs into Super-Distill + per-category splits")
    p_fuse.add_argument("--input", type=Path, required=True)
    p_fuse.add_argument("--out-dir", type=Path, required=True)
    p_fuse.add_argument(
        "--teacher-pred",
        action="append",
        required=True,
        help="Format: name=/path/to/preds.jsonl (repeatable)",
    )
    p_fuse.add_argument("--min-agree", type=int, default=1)
    p_fuse.add_argument("--synthesize-zoom", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "label":
        rep = run_single_teacher_labeler(
            args.input,
            args.out,
            teacher_key=args.teacher,
            max_samples=args.max_samples,
            load_4bit=not args.no_4bit,
            eval_split=args.eval_split,
            zoom_in=args.zoom_in,
            native_qwen3vl=args.native_qwen3vl,
        )
        print(json.dumps(rep, indent=2))
        return 0

    rows = data.load_jsonl(args.input)
    teacher_preds: dict[str, dict[str, tuple[float, float]]] = {}
    teacher_dprobs: dict[str, dict[str, list[list[float]]]] = {}
    for spec in args.teacher_pred:
        name, path_str = spec.split("=", 1)
        t_c, t_dp = load_teacher_preds_file(Path(path_str.strip()))
        teacher_preds[name.strip()] = t_c
        if t_dp:
            teacher_dprobs[name.strip()] = t_dp

    summary = fuse_multi_teacher_dataset(
        rows,
        teacher_preds,
        args.out_dir,
        teacher_digit_probs=teacher_dprobs,
        min_agreeing_teachers=args.min_agree,
        synthesize_zoom=args.synthesize_zoom,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
