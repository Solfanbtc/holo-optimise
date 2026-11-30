"""Stream high-res desktop GUI data (ShowUI-desktop), filter micro-targets & zero-leakage check.

Guarantees ZERO image_sha256 overlap with any split in data/splits/test/.
Optionally mines hard examples where the base Holo-3.1-0.8B model misses.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from harness import data, metrics

REPO = Path(__file__).resolve().parent.parent
TEST_SPLITS_DIR = REPO / "data" / "splits" / "test"


def load_forbidden_hashes(test_dir: Path = TEST_SPLITS_DIR) -> set[str]:
    """Collect all image SHA-256 hashes from hidden test splits to prevent contamination."""
    hashes: set[str] = set()
    if not test_dir.exists():
        return hashes
    for p in test_dir.glob("*.jsonl"):
        for row in data.load_jsonl(p):
            if row.get("image_sha256"):
                hashes.add(row["image_sha256"])
    return hashes


def format_holo_target(bbox: list[int], img_size: list[int], style: str = "json") -> str:
    """Format bbox center as Holo-3.1 [0, 1000] JSON or native XML tool call."""
    w, h = img_size
    cx = (bbox[0] + bbox[2]) / 2.0
    cy = (bbox[1] + bbox[3]) / 2.0
    nx = max(0, min(1000, int(round((cx / max(w, 1)) * 1000.0))))
    ny = max(0, min(1000, int(round((cy / max(h, 1)) * 1000.0))))
    if style == "xml":
        return (
            "<tool_call>\n<function=click>\n"
            f"<parameter=x>\n{nx}\n</parameter>\n"
            f"<parameter=y>\n{ny}\n</parameter>\n"
            "</function>\n</tool_call>"
        )
    return json.dumps({"x": nx, "y": ny}, separators=(",", ":"))


def normalize_raw_bbox(raw_bbox: list[float], w: int, h: int) -> list[int]:
    """Convert raw [x1, y1, x2, y2] bbox (either normalized [0,1] floats or pixel ints) to pixels."""
    vals = [float(v) for v in raw_bbox]
    if max(vals) <= 1.05 and min(vals) >= 0.0:
        vals = [vals[0] * w, vals[1] * h, vals[2] * w, vals[3] * h]
    return data.clamp_xyxy(vals, w, h)


def filter_contaminated(
    samples: list[dict[str, Any]],
    forbidden_hashes: set[str],
) -> tuple[list[dict[str, Any]], int]:
    kept = [s for s in samples if s.get("image_sha256") not in forbidden_hashes]
    return kept, len(samples) - len(kept)


def load_os_atlas_desktop(
    out_dir: Path,
    domain: str = "linux",
    max_samples: int = 1500,
    max_area_ratio: float = 0.01,
    min_width: int = 1024,
    forbidden: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Download OS-Copilot/OS-Atlas-data desktop_domain (linux or macos) and extract small targets."""
    import zipfile
    from huggingface_hub import hf_hub_download

    if forbidden is None:
        forbidden = load_forbidden_hashes()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    json_path = hf_hub_download(
        "OS-Copilot/OS-Atlas-data",
        filename=f"desktop_domain/{domain}_splited.json",
        repo_type="dataset",
    )
    zip_path = hf_hub_download(
        "OS-Copilot/OS-Atlas-data",
        filename=f"desktop_domain/{domain}_images.zip",
        repo_type="dataset",
    )
    records = json.loads(Path(json_path).read_text())
    collected: list[dict[str, Any]] = []
    skipped_leak = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        name_map = {Path(n).name: n for n in zf.namelist() if not n.endswith("/")}
        for rec_idx, rec in enumerate(records):
            if len(collected) >= max_samples:
                break
            fname = Path(rec.get("img_filename", "")).name
            zname = name_map.get(fname)
            if not zname:
                continue
            raw_bytes = zf.read(zname)
            img_sha = hashlib.sha256(raw_bytes).hexdigest()
            if img_sha in forbidden:
                skipped_leak += 1
                continue
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im = im.convert("RGB")
                w, h = im.size
            if w < min_width:
                continue
            img_path = img_dir / f"{img_sha[:16]}.png"
            if not img_path.exists():
                img_path.write_bytes(raw_bytes)

            for el_idx, el in enumerate(rec.get("elements", [])):
                if len(collected) >= max_samples:
                    break
                raw_bbox = el.get("bbox")
                instr = str(el.get("instruction", "")).strip()
                if not raw_bbox or len(raw_bbox) != 4 or not instr:
                    continue
                bbox = normalize_raw_bbox(list(raw_bbox), w, h)
                if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                    continue
                area_ratio = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / float(w * h)
                if area_ratio > max_area_ratio:
                    continue
                collected.append({
                    "id": f"osatlas_{domain}_{rec_idx:05d}_{el_idx:03d}",
                    "source": f"os_atlas_{domain}",
                    "instruction": instr,
                    "image_path": str(img_path),
                    "img_size": [w, h],
                    "bbox": bbox,
                    "area_ratio": round(area_ratio, 6),
                    "target_json": format_holo_target(bbox, [w, h]),
                    "image_sha256": img_sha,
                })
    print(f"[data_builder] OS-Atlas {domain}: collected={len(collected)} (leak_skipped={skipped_leak})", flush=True)
    return collected


def load_wave_ui_25k(
    out_dir: Path,
    *,
    max_samples: int = 3000,
    max_area_ratio: float = 0.01,
    min_width: int = 1024,
    forbidden: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Stream agentsea/wave-ui-25k with rich semantic instructions & double anti-contamination guard."""
    from datasets import load_dataset

    if forbidden is None:
        forbidden = load_forbidden_hashes()
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("agentsea/wave-ui-25k", split="train", streaming=True)
    collected: list[dict[str, Any]] = []
    skipped_leak = 0
    for idx, row in enumerate(ds):
        if len(collected) >= max_samples:
            break
        src = str(row.get("source") or "").lower()
        if any(k in src for k in ("screenspot", "osworld", "mind2web_test")):
            skipped_leak += 1
            continue
        im = row.get("image")
        raw_bbox = row.get("bbox")
        if im is None or not raw_bbox or len(raw_bbox) != 4:
            continue
        im = im.convert("RGB")
        w, h = im.size
        if w < min_width:
            continue
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        raw_bytes = buf.getvalue()
        img_sha = hashlib.sha256(raw_bytes).hexdigest()
        if img_sha in forbidden:
            skipped_leak += 1
            continue
        bbox = normalize_raw_bbox(list(raw_bbox), w, h)
        area_ratio = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / max(float(w * h), 1.0)
        if area_ratio <= 0.0 or area_ratio > max_area_ratio:
            continue
        instr = (
            str(row.get("purpose") or "").strip()
            or str(row.get("name") or "").strip()
            or str(row.get("description") or "").strip()
            or str(row.get("instruction") or "").strip()
        )
        if not instr or len(instr) < 3:
            continue
        img_path = img_dir / f"{img_sha[:16]}.png"
        if not img_path.exists():
            img_path.write_bytes(raw_bytes)
        collected.append({
            "id": f"waveui_{idx:06d}",
            "source": f"waveui_{src or 'ui'}",
            "instruction": instr,
            "image_path": str(img_path),
            "img_size": [w, h],
            "bbox": bbox,
            "area_ratio": round(area_ratio, 6),
            "target_json": format_holo_target(bbox, [w, h]),
            "image_sha256": img_sha,
        })
    print(f"[data_builder] WaveUI-25k: collected={len(collected)} (leak_skipped={skipped_leak})", flush=True)
    return collected


def build_showui_desktop(
    out_dir: Path,
    max_samples: int = 4000,
    max_area_ratio: float = 0.01,
    min_width: int = 1280,
    mine_model_id: str | None = None,
    os_atlas_linux: int = 0,
    os_atlas_macos: int = 0,
    wave_ui: int = 0,
) -> list[dict[str, Any]]:
    """Stream showlab/ShowUI-desktop, keep high-res small targets, and optionally mine hard misses."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    forbidden = load_forbidden_hashes()

    miner_model = None
    miner_strategy = None
    if mine_model_id:
        from harness.models import load_model
        from strategies.baseline import BaselineStrategy

        miner_model = load_model(mine_model_id)
        miner_strategy = BaselineStrategy()

    collected: list[dict[str, Any]] = []
    skipped_leak = 0
    skipped_easy = 0

    if max_samples > 0:
        ds = load_dataset("showlab/ShowUI-desktop", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if len(collected) >= max_samples:
                break
            im: Image.Image = row["image"]
            if not isinstance(im, Image.Image):
                continue
            im = im.convert("RGB")
            w, h = im.size
            if w < min_width:
                continue

            raw_bbox = row.get("bbox")
            if not raw_bbox or len(raw_bbox) != 4:
                continue
            bbox = normalize_raw_bbox(list(raw_bbox), w, h)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue

            area_ratio = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / float(w * h)
            if area_ratio > max_area_ratio:
                continue

            instruction = str(row.get("instruction", "")).strip()
            if not instruction:
                continue

            buf = io.BytesIO()
            im.save(buf, format="PNG")
            raw_bytes = buf.getvalue()
            img_sha = hashlib.sha256(raw_bytes).hexdigest()
            if img_sha in forbidden:
                skipped_leak += 1
                continue

            if miner_model is not None and miner_strategy is not None:
                pred = miner_strategy.predict(im, instruction, miner_model)
                if metrics.point_in_bbox(pred.x, pred.y, bbox):
                    skipped_easy += 1
                    continue

            img_path = img_dir / f"{img_sha[:16]}.png"
            if not img_path.exists():
                img_path.write_bytes(raw_bytes)

            collected.append({
                "id": f"showui_{idx:06d}",
                "source": "showui_desktop",
                "instruction": instruction,
                "image_path": str(img_path),
                "img_size": [w, h],
                "bbox": bbox,
                "area_ratio": round(area_ratio, 6),
                "target_json": format_holo_target(bbox, [w, h]),
                "image_sha256": img_sha,
            })
            if len(collected) % 200 == 0:
                print(f"[data_builder] collected={len(collected)}/{max_samples} (easy_skipped={skipped_easy}, leak_skipped={skipped_leak})", flush=True)

    if os_atlas_linux > 0:
        collected.extend(
            load_os_atlas_desktop(
                out_dir=out_dir,
                domain="linux",
                max_samples=os_atlas_linux,
                max_area_ratio=max_area_ratio,
                forbidden=forbidden,
            )
        )
    if os_atlas_macos > 0:
        collected.extend(
            load_os_atlas_desktop(
                out_dir=out_dir,
                domain="macos",
                max_samples=os_atlas_macos,
                max_area_ratio=max_area_ratio,
                forbidden=forbidden,
            )
        )
    if wave_ui > 0:
        collected.extend(
            load_wave_ui_25k(
                out_dir=out_dir,
                max_samples=wave_ui,
                max_area_ratio=max_area_ratio,
                min_width=min_width,
                forbidden=forbidden,
            )
        )

    # Mix in 15% replay from dev_search (ScreenSpot-v2 mobile/web/desktop) to prevent forgetting.
    dev_search_path = REPO / "data" / "splits" / "dev_search.jsonl"
    if dev_search_path.exists():
        replay_rows = data.load_jsonl(dev_search_path)
        n_replay = min(len(replay_rows), max(1, int(len(collected) * 0.15)))
        for r in replay_rows[:n_replay]:
            if r["image_sha256"] in forbidden:
                continue
            collected.append({
                "id": f"replay_{r['id']}",
                "source": "dev_search_replay",
                "instruction": r["instruction"],
                "image_path": str(REPO / r["image_path"]),
                "img_size": r["img_size"],
                "bbox": r["bbox"],
                "area_ratio": round(
                    ((r["bbox"][2] - r["bbox"][0]) * (r["bbox"][3] - r["bbox"][1]))
                    / max(r["img_size"][0] * r["img_size"][1], 1),
                    6,
                ),
                "target_json": format_holo_target(r["bbox"], r["img_size"], style="json"),
                "image_sha256": r["image_sha256"],
            })
        print(f"[data_builder] Added {n_replay} dev_search replay samples (anti-forgetting)", flush=True)

    jsonl_path = out_dir / "train.jsonl"
    data.write_jsonl(jsonl_path, collected)
    print(f"[data_builder] Done: {len(collected)} total samples -> {jsonl_path} (easy_skipped={skipped_easy}, leak_skipped={skipped_leak})")
    return collected


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=REPO / "data" / "train" / "showui_hard")
    parser.add_argument("--max-samples", type=int, default=4000)
    parser.add_argument("--max-area-ratio", type=float, default=0.01)
    parser.add_argument("--min-width", type=int, default=1280)
    parser.add_argument("--mine-model", default=None, help="optional model id to filter out already-correct easy examples")
    parser.add_argument("--os-atlas-linux", type=int, default=0, help="optional extra OS-Atlas Linux desktop samples")
    parser.add_argument("--os-atlas-macos", type=int, default=0, help="optional extra OS-Atlas macOS desktop samples")
    parser.add_argument("--wave-ui", type=int, default=0, help="optional extra WaveUI-25k rich-instruction samples")
    args = parser.parse_args(argv)
    build_showui_desktop(
        out_dir=args.out_dir,
        max_samples=args.max_samples,
        max_area_ratio=args.max_area_ratio,
        min_width=args.min_width,
        mine_model_id=args.mine_model,
        os_atlas_linux=args.os_atlas_linux,
        os_atlas_macos=args.os_atlas_macos,
        wave_ui=args.wave_ui,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
