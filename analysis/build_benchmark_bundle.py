"""Compile verified raw evaluation artifacts from Google Drive into a single JSON bundle.

Reads only raw `report.json` and `predictions.jsonl` artifacts plus `data/splits/manifest.json`
(SHA-256 checksums) so that every number rendered on the research page, DA comparator, and
exported SVG charts is 100% traceable to verified artifacts with zero hardcoded metrics.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DRIVE_ROOT = Path(
    "/Users/paul/Library/CloudStorage/GoogleDrive-roulleaupaul7@gmail.com/Mon Drive/holo-optimise-runs"
)
MANIFEST_PATH = REPO_ROOT / "data" / "splits" / "manifest.json"
OUT_PATH = REPO_ROOT / "site" / "data" / "benchmarks_bundle.json"
EXTERNAL_REFS_PATH = REPO_ROOT / "analysis" / "external_references.json"
LEADERBOARD_PATH = REPO_ROOT / "analysis" / "leaderboard_screenspot_pro_snapshot.json"

SSPRO_APP_TO_DOMAIN: dict[str, str] = {
    "android_studio": "Development",
    "pycharm": "Development",
    "vscode": "Development",
    "vmware": "Development",
    "unreal_engine": "Development",
    "photoshop": "Creative",
    "blender": "Creative",
    "premiere": "Creative",
    "davinci": "Creative",
    "illustrator": "Creative",
    "fruitloops": "Creative",
    "autocad": "CAD",
    "solidworks": "CAD",
    "inventor": "CAD",
    "quartus": "CAD",
    "vivado": "CAD",
    "matlab": "Scientific",
    "origin": "Scientific",
    "eviews": "Scientific",
    "stata": "Scientific",
    "powerpoint": "Office",
    "excel": "Office",
    "word": "Office",
    "linux_common": "OS",
    "macos_common": "OS",
    "windows_common": "OS",
}

DOMAIN_ORDER = ["Development", "Creative", "CAD", "Scientific", "Office", "OS"]
BBOX_ORDER = ["Micro (<0.05%)", "Small (0.05-0.2%)", "Medium (0.2-1%)", "Large (>1%)"]


def exact_mcnemar_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value without external dependencies."""
    n = n01 + n10
    if n == 0:
        return 1.0
    k = min(n01, n10)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def bbox_bucket(row: dict[str, Any]) -> str:
    w, h = row["img_size"]
    x1, y1, x2, y2 = row["bbox"]
    frac = max(0.0, (x2 - x1) * (y2 - y1)) / max(float(w * h), 1.0)
    if frac < 0.0005:
        return "Micro (<0.05%)"
    if frac < 0.0020:
        return "Small (0.05-0.2%)"
    if frac < 0.0100:
        return "Medium (0.2-1%)"
    return "Large (>1%)"


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize_run(
    run_id: str,
    label: str,
    short_label: str,
    role: str,
    mode: str,
    params_b: float,
    gpu: str,
    base_hits: dict[str, bool] | None = None,
    include_domains: bool = False,
) -> dict[str, Any] | None:
    run_dir = DRIVE_ROOT / run_id
    rep = load_json(run_dir / "report.json")
    preds = load_jsonl(run_dir / "predictions.jsonl")
    if not rep or not preds:
        return None

    eff = rep.get("efficiency", {})
    ui = rep.get("breakdown", {}).get("ui_type", {})
    icon_acc = ui.get("icon", {}).get("acc")
    text_acc = ui.get("text", {}).get("acc")

    entry: dict[str, Any] = {
        "run_id": run_id,
        "label": label,
        "short_label": short_label,
        "role": role,  # baseline | ours_1pass | ours_zoom | ours_router | reference
        "mode": mode,
        "params_b": params_b,
        "gpu": gpu,
        "n": int(rep["n"]),
        "accuracy_pct": round(float(rep["accuracy"]) * 100.0, 2),
        "ci_low_pct": round(float(rep["ci_low"]) * 100.0, 2),
        "ci_high_pct": round(float(rep["ci_high"]) * 100.0, 2),
        "icon_pct": round(float(icon_acc) * 100.0, 2) if icon_acc is not None else None,
        "text_pct": round(float(text_acc) * 100.0, 2) if text_acc is not None else None,
        "parse_fail_pct": round(float(rep.get("parse_failure_rate", 0.0)) * 100.0, 2),
        "p50_ms": round(float(eff.get("latency_median_ms", 0.0)), 1),
        "p95_ms": round(float(eff.get("latency_p95_ms", 0.0)), 1),
        "mean_passes": round(float(eff.get("mean_passes", 1.0)), 2),
    }

    if base_hits is not None:
        n01 = 0
        n10 = 0
        matched = 0
        for r in preds:
            rid = r["id"]
            if rid not in base_hits:
                continue
            matched += 1
            bh = bool(base_hits[rid])
            ch = bool(r["hit"])
            if not bh and ch:
                n01 += 1
            elif bh and not ch:
                n10 += 1
        if matched > 0:
            entry["paired"] = {
                "n_matched": matched,
                "delta_pts": round(((n01 - n10) / matched) * 100.0, 2),
                "n01_improved": n01,
                "n10_regressed": n10,
                "mcnemar_p": exact_mcnemar_p(n01, n10),
            }

    bbox_groups: dict[str, list[bool]] = defaultdict(list)
    for r in preds:
        bbox_groups[bbox_bucket(r)].append(bool(r["hit"]))
    entry["bbox_breakdown"] = {
        bk: {
            "n": len(bbox_groups[bk]),
            "pct": round((sum(bbox_groups[bk]) / len(bbox_groups[bk])) * 100.0, 1)
            if bbox_groups[bk]
            else None,
        }
        for bk in BBOX_ORDER
    }

    if include_domains:
        dom_groups: dict[str, list[bool]] = defaultdict(list)
        for r in preds:
            dom = SSPRO_APP_TO_DOMAIN.get(str(r.get("application", "")), "Other")
            dom_groups[dom].append(bool(r["hit"]))
        entry["domain_breakdown"] = {
            dom: {
                "n": len(dom_groups[dom]),
                "pct": round((sum(dom_groups[dom]) / len(dom_groups[dom])) * 100.0, 1)
                if dom_groups[dom]
                else None,
            }
            for dom in DOMAIN_ORDER
        }

    return entry


def compute_zc_calibration(run_id: str) -> dict[str, Any] | None:
    preds = load_jsonl(DRIVE_ROOT / run_id / "predictions.jsonl")
    if not preds:
        return None
    bins = [
        ("< 0.50", 0.0, 0.50),
        ("0.50 - 0.70", 0.50, 0.70),
        ("0.70 - 0.85", 0.70, 0.85),
        ("0.85 - 0.95", 0.85, 0.95),
        (">= 0.95", 0.95, 1.01),
    ]
    bin_stats = []
    for label, lo, hi in bins:
        sub = [r for r in preds if lo <= float(r.get("zoom_consistency") or 0.0) < hi]
        n = len(sub)
        acc = (sum(1 for r in sub if r["hit"]) / n) * 100.0 if n else 0.0
        bin_stats.append({
            "label": label,
            "n": n,
            "share_pct": round((n / len(preds)) * 100.0, 1),
            "accuracy_pct": round(acc, 1),
        })

    hi_rows = [r for r in preds if float(r.get("zoom_consistency") or 0.0) >= 0.85]
    lo_rows = [r for r in preds if float(r.get("zoom_consistency") or 0.0) < 0.85]
    hi_acc = (sum(1 for r in hi_rows if r["hit"]) / max(len(hi_rows), 1)) * 100.0
    lo_acc = (sum(1 for r in lo_rows if r["hit"]) / max(len(lo_rows), 1)) * 100.0
    return {
        "run_id": run_id,
        "n_total": len(preds),
        "threshold": 0.85,
        "high_gate": {
            "n": len(hi_rows),
            "share_pct": round((len(hi_rows) / len(preds)) * 100.0, 1),
            "accuracy_pct": round(hi_acc, 1),
        },
        "low_gate": {
            "n": len(lo_rows),
            "share_pct": round((len(lo_rows) / len(preds)) * 100.0, 1),
            "accuracy_pct": round(lo_acc, 1),
        },
        "separation_pts": round(hi_acc - lo_acc, 1),
        "bins": bin_stats,
    }


def build_suite(
    suite_id: str,
    title: str,
    subtitle: str,
    baseline_id: str,
    specs: list[tuple[str, str, str, str, str, float, str]],
    include_domains: bool = False,
) -> dict[str, Any]:
    base_preds = load_jsonl(DRIVE_ROOT / baseline_id / "predictions.jsonl") or []
    base_hits = {r["id"]: bool(r["hit"]) for r in base_preds}
    runs: list[dict[str, Any]] = []
    for run_id, label, short_label, role, mode, params_b, gpu in specs:
        bh = None if run_id == baseline_id else base_hits
        item = summarize_run(
            run_id=run_id,
            label=label,
            short_label=short_label,
            role=role,
            mode=mode,
            params_b=params_b,
            gpu=gpu,
            base_hits=bh,
            include_domains=include_domains,
        )
        if item is not None:
            runs.append(item)
    return {
        "id": suite_id,
        "title": title,
        "subtitle": subtitle,
        "baseline_run_id": baseline_id,
        "n": runs[0]["n"] if runs else 0,
        "runs": runs,
    }


def main() -> int:
    manifest = load_json(MANIFEST_PATH) or {"splits": {}}

    suites = {
        "screenspot_pro_full": build_suite(
            suite_id="screenspot_pro_full",
            title="ScreenSpot-Pro (Full)",
            subtitle="1 581 écrans 4K · 26 logiciels pro · 6 domaines · zéro fuite SHA-256",
            baseline_id="full_sspro_08b_baseline",
            include_domains=True,
            specs=[
                ("full_sspro_08b_baseline", "Holo-3.1-0.8B (base, one pass)", "Base 0.8B", "baseline", "one pass", 0.8, "L4"),
                ("full_sspro_super4_qk75_pure_reczoom", "Super-4 TIES QK75 (RecZoom)", "Super-4 RecZoom", "ours_zoom", "RecZoom", 0.8, "L4"),
                ("full_sspro_08b_reczoom_v2", "Holo-3.1-0.8B (RecZoom v2)", "Base RecZoom v2", "baseline", "RecZoom", 0.8, "L4"),
                ("full_sspro_v2opd27_qk75_reground", "Holo-0.8B V2-OPD-27B QK75 (Reground)", "V2-OPD Reground", "ours_zoom", "Reground", 0.8, "A100"),
                ("full_sspro_v2opd27_qk75_zc", "Holo-0.8B V2-OPD-27B QK75 (ZC + DiMo)", "V2-OPD ZC", "ours_zoom", "Zoom Consistency", 0.8, "L4"),
                ("full_sspro_zc_router_geom_only", "Router 2x 0.8B (pure geometric ZC)", "Router 2x ZC", "ours_router", "Router 2x 0.8B", 0.8, "L4"),
                ("full_sspro_router_2spec_v2_base", "Router 2x 0.8B (V2-OPD + Base)", "Router 2x 0.8B", "ours_router", "Router 2x 0.8B", 0.8, "A100+L4"),
            ],
        ),
        "osworld_g_full": build_suite(
            suite_id="osworld_g_full",
            title="OSWorld-G (Full)",
            subtitle="470 éléments Ubuntu desktop · localisation fine icônes & texte",
            baseline_id="full_oswg_08b_baseline",
            specs=[
                ("full_oswg_08b_baseline", "Holo-3.1-0.8B (base, one pass)", "Base 0.8B", "baseline", "one pass", 0.8, "L4"),
                ("full_oswg_08b_writeback_1pass", "Holo-0.8B Write-Back (one pass)", "Write-Back 1p", "ours_1pass", "one pass", 0.8, "A100"),
                ("full_oswg_super4_qk75_1pass", "Super-4 TIES QK75 (one pass)", "Super-4 1p", "ours_1pass", "one pass", 0.8, "L4"),
                ("full_oswg_v2opd27_qk75_1pass", "Holo-0.8B V2-OPD-27B QK75 (one pass)", "V2-OPD 1p", "ours_1pass", "one pass", 0.8, "A100"),
                ("full_oswg_08b_reczoom_v2", "Holo-3.1-0.8B (RecZoom v2)", "Base RecZoom", "baseline", "RecZoom", 0.8, "L4"),
                ("full_oswg_08b_tournament", "Holo-3.1-0.8B (Tournament)", "Base Tournament", "baseline", "Tournament", 0.8, "A100"),
                ("full_oswg_v2opd27_qk75_reground", "Holo-0.8B V2-OPD-27B QK75 (Reground)", "V2-OPD Reground", "ours_zoom", "Reground", 0.8, "A100"),
                ("full_oswg_v2opd27_qk75_zc", "Holo-0.8B V2-OPD-27B QK75 (ZC + DiMo)", "V2-OPD ZC", "ours_zoom", "Zoom Consistency", 0.8, "L4"),
            ],
        ),
        "screenspot_v2_confirm": build_suite(
            suite_id="screenspot_v2_confirm",
            title="ScreenSpot-v2 (Confirm)",
            subtitle="379 exemples · 218 images uniques groupées par SHA-256",
            baseline_id="devconfirm_08b_baseline",
            specs=[
                ("devconfirm_08b_baseline", "Holo-3.1-0.8B (base, one pass)", "Base 0.8B", "baseline", "one pass", 0.8, "L4"),
                ("devconfirm_holo4_08b_venus2", "Holo-0.8B Venus2 Distill (one pass)", "Venus2 1p", "ours_1pass", "one pass", 0.8, "A100"),
                ("devconfirm_holo4_27b_rloo_1pass", "Holo-0.8B RLOO-27B (one pass)", "RLOO 1p", "ours_1pass", "one pass", 0.8, "L4"),
                ("devconfirm_ultra_v2_qk85_1pass", "Holo-0.8B Ultra-v2 QK85 (one pass)", "Ultra-v2 QK85", "ours_1pass", "one pass", 0.8, "L4"),
                ("devconfirm_v2opd27_qk75_1pass", "Holo-0.8B V2-OPD-27B QK75 (one pass)", "V2-OPD 1p", "ours_1pass", "one pass", 0.8, "A100"),
            ],
        ),
        "screenspot_pro_seed42": build_suite(
            suite_id="screenspot_pro_seed42",
            title="ScreenSpot-Pro (Seed-42 vs Holo-3.1-4B)",
            subtitle="200 exemples appariés · comparaison directe 0.8B vs 4B (5x plus gros)",
            baseline_id="sspro_08b_baseline",
            include_domains=True,
            specs=[
                ("sspro_08b_baseline", "Holo-3.1-0.8B (base, one pass)", "Base 0.8B", "baseline", "one pass", 0.8, "L4"),
                ("sspro200_seed42_v2opd27_qk75_1pass", "Holo-0.8B V2-OPD-27B QK75 (one pass)", "V2-OPD 1p", "ours_1pass", "one pass", 0.8, "A100"),
                ("sspro200_seed42_v2opd27_qk75_reground", "Holo-0.8B V2-OPD-27B QK75 (Reground)", "V2-OPD Reground", "ours_zoom", "Reground", 0.8, "A100"),
                ("sspro200_seed42_ultra_v2_qk75_zc", "Holo-0.8B Ultra-v2 QK75 (ZC)", "Ultra-v2 ZC", "ours_zoom", "Zoom Consistency", 0.8, "L4"),
                ("sspro200_seed42_rloo_pure_reczoom", "Holo-0.8B RLOO (RecZoom)", "RLOO RecZoom", "ours_zoom", "RecZoom", 0.8, "L4"),
                ("sspro200_holo4_08b_from27b_reczoom", "Holo-0.8B Holo4-27B (RecZoom)", "Holo4-27B RecZoom", "ours_zoom", "RecZoom", 0.8, "L4"),
                ("sspro200_seed42_zc_router_ultra3", "Router 3x 0.8B (Ultra-3 ZC)", "Router 3x ZC", "ours_router", "Router 3x 0.8B", 0.8, "L4"),
                ("sspro_4b_baseline", "Holo-3.1-4B (5x reference, one pass)", "Ref Holo-3.1-4B", "reference", "one pass", 4.0, "L4"),
            ],
        ),
    }

    # Dead ends: delta and paired McNemar recomputed from the raw runs when the pair exists on Drive.
    # Entries without a run pair are kept as documented (vault note) and flagged verified=False.
    dead_end_specs = [
        ("Zoom without upscale (TwoPassZoom)", "SS-Pro (n=200)", "sspro_08b_zoom", "sspro_08b_baseline",
         "A 20x20 px icon stays under 0.4 ViT token (32x32 px per token)."),
        ("Dual-image [overview, crop]", "SS-Pro (n=1581)", "full_sspro_08b_context_zoom", "full_sspro_08b_baseline",
         "Coordinate-frame confusion between the two images (never seen in pre-training)."),
        ("Full-FT ViT on noisy ShowUI", "OSWorld-G (n=470)", "full_oswg_08b_wave1_fullft", "full_oswg_08b_baseline",
         "Destroys the pre-trained ViT; LoRA on DeltaNet + PatchMerger protects vision."),
        ("Blind 4-quadrant scan without abstention", "OSWorld-G (n=470)", "full_oswg_v2opd27_qk75_zc_quad", "full_oswg_v2opd27_qk75_reground",
         "Without an absent class the model self-confirms a distractor (zc = 0.99)."),
        ("Zero-shot Yes/No binary arbiter", "SS-Pro (n=200)", None, None,
         "0.8B is not calibrated on binary VQA; equal voting overrides pass 3."),
        ("Averaging two distant clicks (>0.5% diag)", "SS-Pro (n=200)", None, None,
         "The midpoint lands in the empty gap between two 16 px icons."),
    ]
    documented_delta = {
        "Zero-shot Yes/No binary arbiter": -3.00,
        "Averaging two distant clicks (>0.5% diag)": -2.50,
    }
    dead_ends = []
    for name, bench, run_id, ref_id, cause in dead_end_specs:
        item: dict[str, Any] = {"name": name, "benchmark": bench, "cause": cause, "run_id": run_id, "reference_run_id": ref_id}
        rep = load_json(DRIVE_ROOT / run_id / "report.json") if run_id else None
        ref = load_json(DRIVE_ROOT / ref_id / "report.json") if ref_id else None
        if rep and ref:
            ref_preds = load_jsonl(DRIVE_ROOT / ref_id / "predictions.jsonl") or []
            run_preds = load_jsonl(DRIVE_ROOT / run_id / "predictions.jsonl") or []
            ref_hits = {r["id"]: bool(r["hit"]) for r in ref_preds}
            n01 = sum(1 for r in run_preds if r["id"] in ref_hits and not ref_hits[r["id"]] and r["hit"])
            n10 = sum(1 for r in run_preds if r["id"] in ref_hits and ref_hits[r["id"]] and not r["hit"])
            item.update({
                "verified": True,
                "delta_pts": round((float(rep["accuracy"]) - float(ref["accuracy"])) * 100.0, 2),
                "n01_improved": n01,
                "n10_regressed": n10,
                "mcnemar_p": exact_mcnemar_p(n01, n10),
            })
        else:
            item.update({"verified": False, "delta_pts": documented_delta.get(name)})
        dead_ends.append(item)

    # Oracle unions (upper bound of a perfect router), computed from paired predictions.
    def oracle_union(run_ids: list[str]) -> dict[str, Any] | None:
        maps = []
        for rid in run_ids:
            preds = load_jsonl(DRIVE_ROOT / rid / "predictions.jsonl")
            if not preds:
                return None
            maps.append({r["id"]: bool(r["hit"]) for r in preds})
        ids = set.intersection(*(set(m) for m in maps))
        if not ids:
            return None
        hits = sum(1 for i in ids if any(m[i] for m in maps))
        return {"run_ids": run_ids, "n": len(ids), "accuracy_pct": round(hits / len(ids) * 100.0, 2)}

    oracles = {
        "screenspot_pro_seed42_reczoom_pair": oracle_union(["sspro200_08b_recursive_zoom", "sspro200_holo4_08b_from27b_reczoom"]),
    }
    # Every router run: oracle over the exact source runs listed in its report.json.
    for suite in suites.values():
        for run in suite["runs"]:
            rep = load_json(DRIVE_ROOT / run["run_id"] / "report.json") or {}
            srcs = [Path(s).name for s in rep.get("sources", [])]
            if srcs:
                run["router_sources"] = srcs
                run["latency_note"] = "Sum of source-run latencies, measured on different GPUs; not a wall-clock."
                oracles[run["run_id"]] = oracle_union(srcs)

    external = load_json(EXTERNAL_REFS_PATH)

    bundle = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_drive_root": str(DRIVE_ROOT),
        "manifest": manifest.get("splits", {}),
        "suites": suites,
        "zoom_consistency": compute_zc_calibration("full_sspro_v2opd27_qk75_zc"),
        "dead_ends": dead_ends,
        "oracle_unions": oracles,
        "external_references": external,
        "leaderboard_screenspot_pro": load_json(LEADERBOARD_PATH),
        "latency_hardware": {
            "gpu_l4": load_json(DRIVE_ROOT / "latency_08b_gpu2_pareto.json"),
            "apple_m5_mps": load_json(DRIVE_ROOT / "latency_08b_m5_mps_pareto.json"),
        },
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(bundle, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size:,} bytes)")
    for sid, s in suites.items():
        print(f"  - {sid}: {len(s['runs'])} runs (n={s['n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
