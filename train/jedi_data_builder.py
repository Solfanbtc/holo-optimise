"""Build a 25K 6-domain-balanced, zero-leakage Pro-UI & Icon corpus from xlangai/Jedi + ShowUI-desktop + OS-Atlas.

Fixes the catastrophic domain imbalance of v2/v3 (`creative: 0`, `cad: 3`, 90% generic OS) by pulling
compact single-shard tarballs directly from `xlangai/Jedi` (`gated=False`):
  - `figma400k` (1.6 GB)     -> Creative / Design UI (Figma canvases, layers, toolbars)
  - `os_layout_v1` (1.0 GB)  -> OS desktop & window controls (OSWorld-G rocket fuel)
  - `ethercalc_v1` (1.35 GB) -> Spreadsheet / Office cell & toolbar grounding
  - `slide_v1_17k` (1.25 GB) -> Presentation handles, shapes & Office UI
  - `doc_scroll` (0.53 GB)   -> Scrollbars & document controls (OSWorld-G micro-targets)
  - `component_v1` (1.79 GB) -> Dense UI components (sliders, dropdowns, pickers)
combined with `showlab/ShowUI-desktop`, `OS-Atlas` (linux + macos), and `WaveUI-25k`.

Guarantees ZERO `image_sha256` overlap with any file in `data/splits/test/`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import tarfile
from collections import Counter
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data
from strategies.deltanet_scan_reversal import roll_for_deltanet_recency
from train.data_builder import (
    build_showui_desktop,
    format_holo_target,
    load_forbidden_hashes,
)

REPO = Path(__file__).resolve().parent.parent

# Single-shard compact Jedi subsets (each fits comfortably on Colab NVMe; total ~7.5 GB)
JEDI_SUBSETS: dict[str, dict[str, str]] = {
    "os_layout": {
        "jsonl": "datasets/layout/os_layout_v1_grounding/os_layout_v1_grounding_training_data_qwen25_split.jsonl",
        "tar": "images/os_layout_data/os_layout_data.tar.gz000",
        "domain": "os",
    },
    "figma400k": {
        "jsonl": "datasets/layout/layout400k_claude_grounding/layout400k_claude_grounding_training_data_qwen25_split.jsonl",
        "tar": "images/figma400k/figma400k.tar.gz000",
        "domain": "creative",
    },
    "ethercalc": {
        "jsonl": "datasets/component/rule-based/ethercalc_v1/ethercalc_v1.jsonl",
        "tar": "images/ethercalc_data/ethercalc_data.tar.gz000",
        "domain": "office",
    },
    "slide_v1": {
        "jsonl": "datasets/component/rule-based/slide_v1_17k/slide_v1_17k.jsonl",
        "tar": "images/slide_v1_17k/slide_v1_17k.tar.gz000",
        "domain": "office",
    },
    "doc_scroll": {
        "jsonl": "datasets/component/rule-based/doc_scroll_data_new/doc_scroll_data_new.jsonl",
        "tar": "images/doc_scroll/doc_scroll.tar.gz000",
        "domain": "scientific",
    },
    "component_v1": {
        "jsonl": "datasets/component/generated/component_v1_130k/component_v1_130k.jsonl",
        "tar": "images/component_v1_130k/component_v1_130k.tar.gz000",
        "domain": "dev",
    },
}

_RE_COORD_ARR = re.compile(r'"coordinate"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')
_RE_XYWH_KV = re.compile(
    r'x\s*=\s*(-?\d+(?:\.\d+)?)\s*,?\s*y\s*=\s*(-?\d+(?:\.\d+)?)\s*,?\s*w\s*=\s*(-?\d+(?:\.\d+)?)\s*,?\s*h\s*=\s*(-?\d+(?:\.\d+)?)',
    re.IGNORECASE,
)
_RE_FOUR_NUMS = re.compile(
    r'(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)'
)


def clean_jedi_instruction(raw_human: str) -> str:
    """Strip <image> tags and verbose Jedi wrapper prompts into a crisp UI grounding instruction."""
    txt = raw_human.replace("<image>", "").strip()
    if "Instruction:" in txt:
        txt = txt.split("Instruction:", 1)[1].strip()
    for prefix in (
        "Please generate the next move according to the UI screenshot and instruction.",
        "Click on the icon with functionality:",
    ):
        if txt.startswith(prefix):
            txt = txt[len(prefix) :].strip()
    # Keep instructions compact (<= 220 chars) so Holo-3.1-0.8B stays crisp and fast.
    txt = " ".join(txt.split())
    if len(txt) > 220:
        cut = txt[:220]
        last_dot = cut.rfind(".")
        txt = cut[: last_dot + 1] if last_dot > 80 else cut.rsplit(" ", 1)[0]
    return txt.strip()


def parse_jedi_gpt_bbox(gpt_text: str, w: int, h: int, point_radius_px: int = 16) -> list[int] | None:
    """Parse Jedi assistant turn (either computer_use point click or (x, y, w, h) layout box) to pixel xyxy."""
    s = gpt_text.strip()
    m_pt = _RE_COORD_ARR.search(s)
    if m_pt:
        px, py = float(m_pt.group(1)), float(m_pt.group(2))
        if px <= 1.05 and py <= 1.05 and max(w, h) > 10:
            px, py = px * w, py * h
        return data.clamp_xyxy([px - point_radius_px, py - point_radius_px, px + point_radius_px, py + point_radius_px], w, h)

    m_kv = _RE_XYWH_KV.search(s)
    if m_kv:
        x, y, bw, bh = (float(m_kv.group(i)) for i in range(1, 5))
        if max(x, y, bw, bh) <= 1.05 and max(w, h) > 10:
            x, y, bw, bh = x * w, y * h, bw * w, bh * h
        if bw > 1.0 and bh > 1.0:
            return data.clamp_xyxy([x, y, x + bw, y + bh], w, h)

    m_four = _RE_FOUR_NUMS.search(s)
    if m_four:
        x, y, bw, bh = (float(m_four.group(i)) for i in range(1, 5))
        if max(x, y, bw, bh) <= 1.05 and max(w, h) > 10:
            x, y, bw, bh = x * w, y * h, bw * w, bh * h
        if bw > 1.0 and bh > 1.0:
            return data.clamp_xyxy([x, y, x + bw, y + bh], w, h)
    return None


def extract_jedi_pairs_from_record(rec: dict[str, Any], w: int, h: int, max_per_image: int = 3) -> list[tuple[str, list[int]]]:
    """Extract up to `max_per_image` clean (instruction, pixel_bbox) pairs from one Jedi conversation."""
    convs = rec.get("conversations") or []
    pairs: list[tuple[str, list[int]]] = []
    seen_boxes: set[tuple[int, int]] = set()
    i = 0
    while i + 1 < len(convs):
        cur, nxt = convs[i], convs[i + 1]
        if cur.get("from") == "human" and nxt.get("from") == "gpt":
            inst = clean_jedi_instruction(str(cur.get("value", "")))
            bbox = parse_jedi_gpt_bbox(str(nxt.get("value", "")), w, h)
            if inst and bbox is not None and bbox[2] > bbox[0] and bbox[3] > bbox[1]:
                # Deduplicate multiple paraphrases pointing to the exact same element center on the same screenshot
                key = (int((bbox[0] + bbox[2]) // 20), int((bbox[1] + bbox[3]) // 20))
                if key not in seen_boxes:
                    seen_boxes.add(key)
                    pairs.append((inst, bbox))
                    if len(pairs) >= max_per_image:
                        break
            i += 2
        else:
            i += 1
    return pairs


def load_jedi_subset(
    subset_key: str,
    out_dir: Path,
    *,
    max_samples: int = 3000,
    max_area_ratio: float = 0.04,
    min_width: int = 800,
    forbidden: set[str] | None = None,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Download one compact single-shard Jedi subset and extract zero-leakage grounding samples."""
    from huggingface_hub import hf_hub_download

    if subset_key not in JEDI_SUBSETS:
        raise ValueError(f"Unknown Jedi subset {subset_key!r}; choose from {sorted(JEDI_SUBSETS)}")
    if forbidden is None:
        forbidden = load_forbidden_hashes()

    spec = JEDI_SUBSETS[subset_key]
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    print(f"[jedi_builder:{subset_key}] Downloading JSONL + single-shard tarball from xlangai/Jedi...", flush=True)
    jsonl_path = Path(hf_hub_download("xlangai/Jedi", filename=spec["jsonl"], repo_type="dataset"))
    tar_path = Path(hf_hub_download("xlangai/Jedi", filename=spec["tar"], repo_type="dataset"))

    # Index JSONL records by normalized suffix path & basename so tar member lookup is O(1)
    by_rel: dict[str, list[dict[str, Any]]] = {}
    by_base: dict[str, list[dict[str, Any]]] = {}
    with jsonl_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            im_ref = str(rec.get("image") or "").lstrip("./")
            if not im_ref:
                continue
            by_rel.setdefault(im_ref, []).append(rec)
            by_base.setdefault(Path(im_ref).name, []).append(rec)
            if len(by_rel) >= max_samples * 4:
                break

    collected: list[dict[str, Any]] = []
    skipped_leak = 0
    rng = random.Random(seed)

    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf:
            if len(collected) >= max_samples:
                break
            if not member.isfile():
                continue
            mname = member.name.lstrip("./")
            recs = by_rel.get(mname) or by_base.get(Path(mname).name)
            if not recs:
                continue
            fobj = tf.extractfile(member)
            if fobj is None:
                continue
            raw_bytes = fobj.read()
            if not raw_bytes:
                continue
            img_sha = hashlib.sha256(raw_bytes).hexdigest()
            if img_sha in forbidden:
                skipped_leak += 1
                continue
            try:
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im = im.convert("RGB")
                    w, h = im.size
            except Exception:
                continue
            if w < min_width:
                continue

            rec = rng.choice(recs)
            pairs = extract_jedi_pairs_from_record(rec, w, h, max_per_image=2)
            if not pairs:
                continue

            img_path = img_dir / f"{img_sha[:16]}.png"
            if not img_path.exists():
                with Image.open(io.BytesIO(raw_bytes)) as im:
                    im.convert("RGB").save(img_path, format="PNG")

            for p_idx, (inst, bbox) in enumerate(pairs):
                if len(collected) >= max_samples:
                    break
                area_ratio = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / max(float(w * h), 1.0)
                if area_ratio > max_area_ratio:
                    continue
                collected.append(
                    {
                        "id": f"jedi_{subset_key}_{len(collected):06d}_{p_idx}",
                        "source": f"jedi_{subset_key}",
                        "domain": spec["domain"],
                        "instruction": inst,
                        "image_path": str(img_path),
                        "img_size": [w, h],
                        "bbox": bbox,
                        "area_ratio": round(area_ratio, 6),
                        "target_json": format_holo_target(bbox, [w, h]),
                        "image_sha256": img_sha,
                    }
                )

    print(
        f"[jedi_builder:{subset_key}] Collected {len(collected)} samples (domain={spec['domain']}, leak_skipped={skipped_leak})",
        flush=True,
    )
    return collected


def add_deltanet_top_bar_roll_augmentations(
    rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    roll_prob: float = 0.25,
    top_band_max_y: float = 0.14,
    shift_frac: float = 0.78,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Create bijectively rolled copies for top-toolbar targets so GatedDeltaNet learns top-bar immunity."""
    rng = random.Random(seed)
    roll_dir = out_dir / "rolled_images"
    roll_dir.mkdir(parents=True, exist_ok=True)
    extra: list[dict[str, Any]] = []

    for r in rows:
        w, h = int(r["img_size"][0]), int(r["img_size"][1])
        x1, y1, x2, y2 = [float(v) for v in r["bbox"]]
        cy = 0.5 * (y1 + y2) / max(float(h), 1.0)
        if cy >= top_band_max_y or rng.random() > roll_prob:
            continue
        p = Path(r["image_path"])
        if not p.exists():
            continue
        with Image.open(p) as im:
            rolled_im, rmap = roll_for_deltanet_recency(im.convert("RGB"), shift_frac=shift_frac)
        _, ry1 = rmap.to_rolled(x1, y1)
        _, ry2 = rmap.to_rolled(x2, y2)
        if ry2 <= ry1:
            # Skip boxes straddling the wrap boundary
            continue
        new_bbox = data.clamp_xyxy([x1, ry1, x2, ry2], w, h)
        r_path = roll_dir / f"roll_{r['id']}.png"
        if not r_path.exists():
            rolled_im.save(r_path, format="PNG")
        extra.append(
            {
                **r,
                "id": f"roll_{r['id']}",
                "source": f"{r.get('source', 'base')}_deltanet_roll",
                "image_path": str(r_path),
                "bbox": new_bbox,
                "target_json": format_holo_target(new_bbox, [w, h]),
            }
        )
    return extra


def build_v4_jedi_corpus(
    out_dir: Path,
    *,
    showui_samples: int = 4000,
    os_atlas_linux: int = 2500,
    os_atlas_macos: int = 2500,
    wave_ui: int = 2000,
    jedi_per_subset: int = 2500,
    subsets: list[str] | None = None,
    roll_prob: float = 0.25,
    seed: int = 42,
) -> Path:
    """Build complete ~25K 6-domain-balanced zero-leakage corpus for Holo-0.8B-V4-Jedi."""
    out_dir.mkdir(parents=True, exist_ok=True)
    forbidden = load_forbidden_hashes()
    all_rows: list[dict[str, Any]] = []

    # 1. Existing ShowUI-desktop + OS-Atlas + WaveUI-25k + dev_search replay
    base_rows = build_showui_desktop(
        out_dir=out_dir,
        max_samples=showui_samples,
        os_atlas_linux=os_atlas_linux,
        os_atlas_macos=os_atlas_macos,
        wave_ui=wave_ui,
    )
    all_rows.extend(base_rows)

    # 2. High-res Pro-UI & Creative/Office/OS Jedi subsets
    chosen = subsets or ["os_layout", "figma400k", "ethercalc", "slide_v1", "doc_scroll", "component_v1"]
    for sk in chosen:
        try:
            j_rows = load_jedi_subset(
                sk,
                out_dir,
                max_samples=jedi_per_subset,
                forbidden=forbidden,
                seed=seed,
            )
            all_rows.extend(j_rows)
        except Exception as exc:
            print(f"[jedi_builder] WARNING: subset {sk} failed ({exc}); continuing with remaining subsets.", flush=True)

    # 3. Top-Toolbar Cyclic-Roll augmentations (fixes -23 pt GatedDeltaNet top-bar decay in 1 pass!)
    if roll_prob > 0.0:
        rolled = add_deltanet_top_bar_roll_augmentations(all_rows, out_dir, roll_prob=roll_prob, seed=seed)
        print(f"[jedi_builder] Added {len(rolled)} GatedDeltaNet top-bar cyclic-roll samples!", flush=True)
        all_rows.extend(rolled)

    random.Random(seed).shuffle(all_rows)
    out_jsonl = out_dir / "train_v4_jedi.jsonl"
    data.write_jsonl(out_jsonl, all_rows)

    by_src = Counter(str(r.get("source", "unknown")) for r in all_rows)
    summary = {
        "total_rows": len(all_rows),
        "forbidden_test_hashes": len(forbidden),
        "by_source": dict(by_src),
        "out_jsonl": str(out_jsonl),
    }
    (out_dir / "v4_jedi_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[jedi_builder] COMPLETE: {len(all_rows)} rows -> {out_jsonl}", flush=True)
    return out_jsonl


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--showui", type=int, default=4000)
    parser.add_argument("--os-atlas-linux", type=int, default=2500)
    parser.add_argument("--os-atlas-macos", type=int, default=2500)
    parser.add_argument("--wave-ui", type=int, default=2000)
    parser.add_argument("--jedi-per-subset", type=int, default=2500)
    parser.add_argument("--subsets", nargs="+", default=None)
    parser.add_argument("--roll-prob", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    build_v4_jedi_corpus(
        out_dir=args.out_dir,
        showui_samples=args.showui,
        os_atlas_linux=args.os_atlas_linux,
        os_atlas_macos=args.os_atlas_macos,
        wave_ui=args.wave_ui,
        jedi_per_subset=args.jedi_per_subset,
        subsets=args.subsets,
        roll_prob=args.roll_prob,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
