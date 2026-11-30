"""Dataset download, canonicalization, stratified dev/confirm/test splits and integrity checks.

Every sample is normalized to pixel xyxy bbox: [x1, y1, x2, y2].
Splits are grouped by image_sha256 so the same screenshot never leaks across splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
DATA_DIR = REPO / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
MANIFEST_PATH = SPLITS_DIR / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def xywh_to_xyxy(bbox: list[float], width: int, height: int) -> list[int]:
    x, y, w, h = bbox
    x1 = max(0, min(width, int(round(x))))
    y1 = max(0, min(height, int(round(y))))
    x2 = max(0, min(width, int(round(x + w))))
    y2 = max(0, min(height, int(round(y + h))))
    return [min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)]


def clamp_xyxy(bbox: list[float], width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = bbox
    if max(x1, y1, x2, y2) <= 1.0:
        x1, x2 = x1 * width, x2 * width
        y1, y2 = y1 * height, y2 * height
    ix1 = max(0, min(width, int(round(x1))))
    iy1 = max(0, min(height, int(round(y1))))
    ix2 = max(0, min(width, int(round(x2))))
    iy2 = max(0, min(height, int(round(y2))))
    return [min(ix1, ix2), min(iy1, iy2), max(ix1, ix2), max(iy1, iy2)]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _index_images(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}:
            index[p.name] = p
            index[p.relative_to(root).as_posix()] = p
    return index


def prepare_screenspot_v2(seed: int = 42, confirm_ratio: float = 0.30) -> tuple[list[dict], list[dict]]:
    """Download OS-Copilot/ScreenSpot-v2 and split by image into dev_search / dev_confirm."""
    out_dir = RAW_DIR / "screenspot_v2"
    img_dir = out_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    repo_id = "OS-Copilot/ScreenSpot-v2"
    json_files = {
        "desktop": "screenspot_desktop_v2.json",
        "mobile": "screenspot_mobile_v2.json",
        "web": "screenspot_web_v2.json",
    }
    downloaded_jsons: dict[str, Path] = {}
    for platform, fname in json_files.items():
        local = hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset")
        downloaded_jsons[platform] = Path(local)

    if not img_dir.exists() or not any(img_dir.rglob("*.png")):
        zip_path = Path(hf_hub_download(repo_id=repo_id, filename="screenspotv2_image.zip", repo_type="dataset"))
        img_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(img_dir)

    img_index = _index_images(img_dir)
    img_cache: dict[Path, tuple[int, int, str]] = {}

    samples: list[dict[str, Any]] = []
    for platform, jpath in downloaded_jsons.items():
        raw_items = json.loads(jpath.read_text(encoding="utf-8"))
        for idx, item in enumerate(raw_items):
            fname = item["img_filename"]
            img_path = img_index.get(fname) or img_index.get(Path(fname).name)
            if img_path is None:
                continue
            if img_path not in img_cache:
                with Image.open(img_path) as im:
                    w, h = im.size
                img_cache[img_path] = (w, h, sha256_file(img_path))
            w, h, img_sha = img_cache[img_path]
            bbox = xywh_to_xyxy(item["bbox"], w, h)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            samples.append({
                "id": f"ssv2_{platform}_{idx:04d}",
                "source": "screenspot_v2",
                "platform": platform,
                "ui_type": item.get("data_type", "unknown"),
                "application": item.get("data_source", platform),
                "instruction": item["instruction"].strip(),
                "image_path": img_path.relative_to(REPO).as_posix(),
                "img_size": [w, h],
                "bbox": bbox,
                "image_sha256": img_sha,
            })

    by_img: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in samples:
        by_img[s["image_sha256"]].append(s)

    by_platform: dict[str, list[str]] = defaultdict(list)
    for sha, group in by_img.items():
        by_platform[group[0]["platform"]].append(sha)

    rng = random.Random(seed)
    dev_search: list[dict[str, Any]] = []
    dev_confirm: list[dict[str, Any]] = []
    for platform in sorted(by_platform):
        shas = sorted(by_platform[platform])
        rng.shuffle(shas)
        n_confirm = max(1, int(round(len(shas) * confirm_ratio)))
        confirm_set = set(shas[:n_confirm])
        for sha in shas:
            target = dev_confirm if sha in confirm_set else dev_search
            target.extend(by_img[sha])

    dev_search.sort(key=lambda r: r["id"])
    dev_confirm.sort(key=lambda r: r["id"])
    full_v2 = sorted(dev_search + dev_confirm, key=lambda r: r["id"])
    write_jsonl(SPLITS_DIR / "dev_search.jsonl", dev_search)
    write_jsonl(SPLITS_DIR / "dev_confirm.jsonl", dev_confirm)
    write_jsonl(SPLITS_DIR / "test" / "screenspot_v2_full.jsonl", full_v2)
    return dev_search, dev_confirm


def prepare_screenspot_pro() -> list[dict[str, Any]]:
    """Download likaixin/ScreenSpot-Pro into the hidden test split (Paul only)."""
    out_dir = RAW_DIR / "screenspot_pro"
    snapshot_download(
        repo_id="likaixin/ScreenSpot-Pro",
        repo_type="dataset",
        local_dir=str(out_dir),
    )
    ann_dir = out_dir / "annotations"
    img_dir = out_dir / "images"
    img_index = _index_images(img_dir if img_dir.exists() else out_dir)
    img_cache: dict[Path, tuple[int, int, str]] = {}

    samples: list[dict[str, Any]] = []
    for jpath in sorted(ann_dir.glob("*.json")):
        raw_items = json.loads(jpath.read_text(encoding="utf-8"))
        for idx, item in enumerate(raw_items):
            fname = item["img_filename"]
            img_path = img_index.get(fname) or img_index.get(Path(fname).name)
            if img_path is None:
                continue
            if img_path not in img_cache:
                with Image.open(img_path) as im:
                    w, h = im.size
                img_cache[img_path] = (w, h, sha256_file(img_path))
            w, h, img_sha = img_cache[img_path]
            bbox = clamp_xyxy(item["bbox"], w, h)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            samples.append({
                "id": item.get("id", f"sspro_{jpath.stem}_{idx:04d}"),
                "source": "screenspot_pro",
                "platform": item.get("platform", "desktop"),
                "ui_type": item.get("ui_type", "unknown"),
                "application": item.get("application", jpath.stem),
                "group": item.get("group", "unknown"),
                "instruction": item["instruction"].strip(),
                "image_path": img_path.relative_to(REPO).as_posix(),
                "img_size": [w, h],
                "bbox": bbox,
                "image_sha256": img_sha,
            })

    samples.sort(key=lambda r: r["id"])
    write_jsonl(SPLITS_DIR / "test" / "screenspot_pro.jsonl", samples)
    return samples


def prepare_osworld_g() -> list[dict[str, Any]]:
    """Download MMInstruction/OSWorld-G into the hidden test split (Paul only)."""
    import io

    from datasets import load_dataset

    out_dir = RAW_DIR / "osworld_g"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    ds = load_dataset("MMInstruction/OSWorld-G", split="test")
    samples: list[dict[str, Any]] = []
    for idx, item in enumerate(ds):
        if item.get("box_type") != "bbox":
            continue
        im = item.get("image")
        if not isinstance(im, Image.Image):
            continue
        im = im.convert("RGB")
        w, h = im.size
        coords = item.get("box_coordinates")
        if not coords or len(coords) != 4:
            continue
        bbox = xywh_to_xyxy(list(coords), w, h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue

        buf = io.BytesIO()
        im.save(buf, format="PNG")
        raw_bytes = buf.getvalue()
        img_sha = hashlib.sha256(raw_bytes).hexdigest()
        img_path = img_dir / f"{img_sha[:16]}.png"
        if not img_path.exists():
            img_path.write_bytes(raw_bytes)

        gui_types = [str(g).lower() for g in (item.get("GUI_types") or [])]
        ui_type = "icon" if any("icon" in g for g in gui_types) else "text"
        samples.append({
            "id": str(item.get("id", f"oswg_{idx:04d}")),
            "source": "osworld_g",
            "platform": "desktop",
            "ui_type": ui_type,
            "application": "ubuntu",
            "instruction": str(item.get("instruction", "")).strip(),
            "image_path": img_path.relative_to(REPO).as_posix(),
            "img_size": [w, h],
            "bbox": bbox,
            "image_sha256": img_sha,
        })

    samples.sort(key=lambda r: r["id"])
    write_jsonl(SPLITS_DIR / "test" / "osworld_g.jsonl", samples)
    return samples


def _save_pil_and_hash(im: Any, img_dir: Path) -> tuple[Path, int, int, str] | None:
    """Convert PIL Image / raw bytes to canonical RGB PNG, returning (path, w, h, sha256)."""
    import io

    if isinstance(im, dict) and im.get("bytes"):
        im = Image.open(io.BytesIO(im["bytes"]))
    elif isinstance(im, (bytes, bytearray)):
        im = Image.open(io.BytesIO(im))
    elif isinstance(im, (str, Path)) and Path(im).exists():
        im = Image.open(im)
    if not isinstance(im, Image.Image):
        return None
    im = im.convert("RGB")
    w, h = im.size
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    raw_bytes = buf.getvalue()
    img_sha = hashlib.sha256(raw_bytes).hexdigest()
    img_path = img_dir / f"{img_sha[:16]}.png"
    if not img_path.exists():
        img_path.write_bytes(raw_bytes)
    return img_path, w, h, img_sha


def prepare_webclick() -> list[dict[str, Any]]:
    """Download Hcompany/WebClick (1,639 samples) for 1-to-1 H Company Grounding UI Card."""
    from datasets import load_dataset

    out_dir = RAW_DIR / "webclick"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("Hcompany/WebClick", split="test")
    samples: list[dict[str, Any]] = []
    for idx, item in enumerate(ds):
        saved = _save_pil_and_hash(item.get("image"), img_dir)
        if saved is None:
            continue
        img_path, w, h, img_sha = saved
        raw_bbox = item.get("bbox")
        if not raw_bbox or len(raw_bbox) != 4:
            continue
        bbox = clamp_xyxy(list(raw_bbox), w, h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        samples.append({
            "id": f"webclick_{idx:04d}",
            "source": "webclick",
            "platform": "web",
            "ui_type": "unknown",
            "application": str(item.get("bucket") or "web"),
            "instruction": str(item.get("instruction", "")).strip(),
            "image_path": img_path.relative_to(REPO).as_posix(),
            "img_size": [w, h],
            "bbox": bbox,
            "image_sha256": img_sha,
        })
    samples.sort(key=lambda r: r["id"])
    write_jsonl(SPLITS_DIR / "test" / "webclick.jsonl", samples)
    return samples


def prepare_showdown() -> list[dict[str, Any]]:
    """Download generalagents/showdown-clicks (557 samples) for 1-to-1 H Company Grounding UI Card."""
    import csv

    out_dir = RAW_DIR / "showdown"
    snapshot_download(
        repo_id="generalagents/showdown-clicks",
        repo_type="dataset",
        local_dir=str(out_dir),
    )
    csv_files = list(out_dir.rglob("data.csv"))
    if not csv_files:
        return []
    img_index = _index_images(out_dir)
    img_cache: dict[Path, tuple[int, int, str]] = {}
    samples: list[dict[str, Any]] = []
    with csv_files[0].open("r", encoding="utf-8", newline="") as f:
        for idx, item in enumerate(csv.DictReader(f)):
            raw_img = str(item.get("image") or "").strip()
            img_path = img_index.get(raw_img) or img_index.get(Path(raw_img).name)
            if img_path is None:
                continue
            if img_path not in img_cache:
                with Image.open(img_path) as im:
                    w, h = im.size
                img_cache[img_path] = (w, h, sha256_file(img_path))
            w, h, img_sha = img_cache[img_path]
            try:
                coords = [float(item["x1"]), float(item["y1"]), float(item["x2"]), float(item["y2"])]
            except (KeyError, TypeError, ValueError):
                continue
            bbox = clamp_xyxy(coords, w, h)
            if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
                continue
            samples.append({
                "id": f"showdown_{item.get('id', f'{idx:04d}')}",
                "source": "showdown",
                "platform": "desktop",
                "ui_type": "unknown",
                "application": "macos",
                "instruction": str(item.get("instruction", "")).strip(),
                "image_path": img_path.relative_to(REPO).as_posix(),
                "img_size": [w, h],
                "bbox": bbox,
                "image_sha256": img_sha,
            })
    samples.sort(key=lambda r: r["id"])
    write_jsonl(SPLITS_DIR / "test" / "showdown.jsonl", samples)
    return samples


def prepare_groundui_1k() -> list[dict[str, Any]]:
    """Download agent-studio/GroundUI-1K (1,000 samples) for 1-to-1 H Company Grounding UI Card."""
    from datasets import load_dataset

    out_dir = RAW_DIR / "groundui_1k"
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("agent-studio/GroundUI-1K", split="train")
    samples: list[dict[str, Any]] = []
    for idx, item in enumerate(ds):
        saved = _save_pil_and_hash(item.get("image"), img_dir)
        if saved is None:
            continue
        img_path, w, h, img_sha = saved
        raw_bbox = item.get("bbox")
        if not raw_bbox or len(raw_bbox) != 4:
            continue
        bbox = clamp_xyxy([float(c) for c in raw_bbox], w, h)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            continue
        samples.append({
            "id": f"groundui1k_{idx:04d}",
            "source": "groundui_1k",
            "platform": str(item.get("platform") or "desktop"),
            "ui_type": "unknown",
            "application": str(item.get("source") or "desktop"),
            "instruction": str(item.get("instruction", "")).strip(),
            "image_path": img_path.relative_to(REPO).as_posix(),
            "img_size": [w, h],
            "bbox": bbox,
            "image_sha256": img_sha,
        })
    samples.sort(key=lambda r: r["id"])
    write_jsonl(SPLITS_DIR / "test" / "groundui_1k.jsonl", samples)
    return samples


def _is_expected_superset_pair(k1: str, k2: str) -> bool:
    pair = {k1, k2}
    return "test/screenspot_v2_full.jsonl" in pair and bool(
        pair & {"dev_search.jsonl", "dev_confirm.jsonl"}
    )


def build_manifest() -> dict[str, Any]:
    """Compute SHA-256 and counts for all split JSONL files, checking zero image overlap."""
    splits: dict[str, dict[str, Any]] = {}
    image_sets: dict[str, set[str]] = {}
    for p in sorted(SPLITS_DIR.rglob("*.jsonl")):
        if p.name.startswith("."):
            continue
        rel_key = p.relative_to(SPLITS_DIR).as_posix()
        rows = load_jsonl(p)
        shas = {r["image_sha256"] for r in rows}
        image_sets[rel_key] = shas
        splits[rel_key] = {
            "count": len(rows),
            "unique_images": len(shas),
            "sha256": sha256_file(p),
        }

    overlaps: list[str] = []
    keys = sorted(image_sets)
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            if _is_expected_superset_pair(k1, k2):
                continue
            inter = image_sets[k1] & image_sets[k2]
            if inter:
                overlaps.append(f"{k1} <-> {k2}: {len(inter)} overlapping images")
    if overlaps:
        raise RuntimeError("Cross-split image leakage detected: " + "; ".join(overlaps))

    manifest = {"splits": splits}
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def verify_manifest() -> list[str]:
    """Verify every split matches data/splits/manifest.json and has zero cross-split overlap."""
    if not MANIFEST_PATH.exists():
        return ["missing data/splits/manifest.json"]
    expected = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["splits"]
    problems: list[str] = []
    image_sets: dict[str, set[str]] = {}
    for rel_key, meta in expected.items():
        p = SPLITS_DIR / rel_key
        if not p.exists():
            problems.append(f"missing split file: {rel_key}")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != meta["sha256"]:
            problems.append(f"checksum mismatch: {rel_key}")
        rows = load_jsonl(p)
        if len(rows) != meta["count"]:
            problems.append(f"count mismatch: {rel_key} ({len(rows)} != {meta['count']})")
        image_sets[rel_key] = {r["image_sha256"] for r in rows}

    keys = sorted(image_sets)
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            if _is_expected_superset_pair(k1, k2):
                continue
            inter = image_sets[k1] & image_sets[k2]
            if inter:
                problems.append(f"image overlap {k1} <-> {k2}: {len(inter)}")
    return problems


def resolve_split_path(split: str, allow_test: bool = False) -> Path:
    mapping = {
        "dev_search": SPLITS_DIR / "dev_search.jsonl",
        "dev_confirm": SPLITS_DIR / "dev_confirm.jsonl",
        "screenspot_v2_full": SPLITS_DIR / "test" / "screenspot_v2_full.jsonl",
        "screenspot_pro": SPLITS_DIR / "test" / "screenspot_pro.jsonl",
        "osworld_g": SPLITS_DIR / "test" / "osworld_g.jsonl",
        "webclick": SPLITS_DIR / "test" / "webclick.jsonl",
        "showdown": SPLITS_DIR / "test" / "showdown.jsonl",
        "groundui_1k": SPLITS_DIR / "test" / "groundui_1k.jsonl",
    }
    test_splits = {"screenspot_v2_full", "screenspot_pro", "osworld_g", "webclick", "showdown", "groundui_1k"}
    if split not in mapping:
        raise ValueError(f"Unknown split '{split}'. Expected one of {sorted(mapping)}")
    if split in test_splits and not allow_test:
        raise PermissionError(f"Split '{split}' is a hidden test split; pass --allow-test explicitly.")
    return mapping[split]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", choices=["dev", "test", "hcompany_card", "all"], help="download and build splits")
    parser.add_argument("--verify", action="store_true", help="verify split checksums and leakage")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    if args.prepare in {"dev", "hcompany_card", "all"}:
        ds, dc = prepare_screenspot_v2(seed=args.seed)
        print(f"Prepared ScreenSpot-v2: dev_search={len(ds)}, dev_confirm={len(dc)}, full={len(ds)+len(dc)}")
    if args.prepare in {"test", "hcompany_card", "all"}:
        sp = prepare_screenspot_pro()
        print(f"Prepared ScreenSpot-Pro (test): {len(sp)}")
        try:
            oswg = prepare_osworld_g()
            print(f"Prepared OSWorld-G (test): {len(oswg)}")
        except ImportError:
            print("Skipped OSWorld-G (install 'datasets' to prepare parquet test split)")
    if args.prepare in {"hcompany_card", "all"}:
        for name, fn in [
            ("WebClick", prepare_webclick),
            ("Showdown", prepare_showdown),
            ("GroundUI-1K", prepare_groundui_1k),
        ]:
            try:
                rows = fn()
                print(f"Prepared {name} (test): {len(rows)}")
            except Exception as e:
                print(f"Skipped {name}: {e}")
    if args.prepare:
        manifest = build_manifest()
        print(json.dumps(manifest, indent=2))
    if args.verify:
        problems = verify_manifest()
        if problems:
            for p in problems:
                print(f"ERROR: {p}")
            return 1
        print("manifest-ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
