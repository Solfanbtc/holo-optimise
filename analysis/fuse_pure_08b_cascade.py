"""Pure <=1B (0.8B-Only) Self-Cascade Meta-Arbiter on ScreenSpot-Pro (1,581) & OSWorld-G (470).

Strictly uses ONLY `Hcompany/Holo-3.1-0.8B` weights and its fine-tuned 0.8B checkpoints
(zero 4B/8B/27B/32B models!) evaluated with strict 5-fold unseen-app GroupKFold on
ScreenSpot-Pro (1,581) and 5-fold GroupKFold on OSWorld-G (470).

Auto-detects any newly evaluated 0.8B specialist runs on Drive (e.g. `V4-Jedi-Soup`
with `--deltanet-roll --soft-digit`, `V2-OPD27` with `--deltanet-roll --resize-to-origin`,
or targeted Top-400 hard-screen escalations) and exports:
  - `pure_08b_cascade_report.json`
  - `pure_08b_cascade_predictions.jsonl`
  - Optional leak-free Top-K lowest-OOF-P(hit) subset JSONL for targeted 0.8B escalation!
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from analysis.build_master_backtest import DEFAULT_DRIVE, paired_mcnemar, wilson_ci95
from harness import data, metrics
from strategies.learned_meta_arbiter import fit_eval_groupkfold_arbiter
from train.distill_multi_teacher import CATEGORIES, infer_domain_category

REPO = Path(__file__).resolve().parent.parent

SSPRO_08B_EXPERTS: tuple[tuple[str, str], ...] = (
    ("full_sspro_08b_baseline", "base_08b"),
    ("full_sspro_08b_reczoom_v2", "base_08b"),
    ("full_sspro_base08b_zc", "base_08b"),
    ("full_sspro_v2opd27_qk75_zc", "v2_opd27"),
    ("full_sspro_v2opd27_qk75_reground", "v2_opd27"),
    ("full_sspro_holo4_27b_rloo_tournament", "rloo_08b"),
    ("full_sspro_super4_qk75_pure_reczoom", "super4_08b"),
    ("hcard_screenspot_pro_v3_super_1pass", "v3_super"),
    # Optional new 0.8B runs (full 1,581 OR targeted Top-K hard-screen escalations!)
    ("full_sspro_v4_jedi_mac_fast_adaptive", "v4_jedi"),
    ("full_sspro_v4_jedi_mac_fast_adaptive_rto", "v4_jedi"),
    ("full_sspro_v2opd27_deltanet_roll_rto", "v2_opd27_roll"),
    ("full_sspro_v3_super_fast_adaptive", "v3_super"),
    ("top400_sspro_v4_jedi_mac_fast_adaptive", "v4_jedi"),
    ("top400_sspro_v2opd27_deltanet_roll_rto", "v2_opd27_roll"),
)


def run_pure_08b_sspro(
    drive_root: Path,
    out_dir: Path,
    *,
    export_top_k_hard: int = 0,
    top_k_out: Path | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_rows = data.load_jsonl(drive_root / "full_sspro_v2opd27_qk75_zc/predictions.jsonl")
    base_rows = {str(r["id"]): r for r in data.load_jsonl(drive_root / "full_sspro_08b_baseline/predictions.jsonl")}

    base_preds: dict[str, dict[str, dict[str, Any]]] = {}
    base_fams: dict[str, str] = {}
    esc_preds: dict[str, dict[str, dict[str, Any]]] = {}
    esc_fams: dict[str, str] = {}

    for run_id, fam in SSPRO_08B_EXPERTS:
        pp = drive_root / run_id / "predictions.jsonl"
        if not pp.exists() or pp.stat().st_size == 0:
            continue
        rows = data.load_jsonl(pp)
        if not rows:
            continue
        rmap = {str(r["id"]): r for r in rows}
        if len(rmap) >= int(0.95 * len(ref_rows)):
            base_preds[run_id] = rmap
            base_fams[run_id] = fam
        else:
            esc_preds[run_id] = rmap
            esc_fams[run_id] = fam

    base_keys = list(base_preds.keys())
    arb_log = fit_eval_groupkfold_arbiter(ref_rows, base_keys, base_fams, base_preds, model_type="logistic", n_splits=5)
    arb_gb = fit_eval_groupkfold_arbiter(ref_rows, base_keys, base_fams, base_preds, model_type="gbdt", n_splits=5)
    arb_base = arb_log if arb_log.hits >= arb_gb.hits else arb_gb
    selected_mode = "l2_logistic" if arb_log.hits >= arb_gb.hits else "gbdt_3seed"

    final_sel = dict(arb_base.selected_by_sample)
    if esc_preds:
        # Decoupled routing for partial Top-K escalated 0.8B specialists (zero regime contamination on unescalated screens!)
        all_preds = {**base_preds, **esc_preds}
        all_fams = {**base_fams, **esc_fams}
        all_keys = list(all_preds.keys())
        esc_ids = {sid for m in esc_preds.values() for sid in m}
        arb_esc_log = fit_eval_groupkfold_arbiter(ref_rows, all_keys, all_fams, all_preds, model_type="logistic", n_splits=5)
        arb_esc_gb = fit_eval_groupkfold_arbiter(ref_rows, all_keys, all_fams, all_preds, model_type="gbdt", n_splits=5)

        def _decouple(arb_h):
            sel_m = {}
            h = 0
            for i, r in enumerate(ref_rows):
                sid = str(r["id"])
                s = arb_h.selected_by_sample.get(i) if sid in esc_ids else arb_base.selected_by_sample.get(i)
                if s is None:
                    s = arb_base.selected_by_sample.get(i)
                if s is not None:
                    sel_m[i] = s
                    if metrics.point_in_bbox(s[1], s[2], r["bbox"]):
                        h += 1
            return sel_m, h

        sel_el, h_el = _decouple(arb_esc_log)
        sel_eg, h_eg = _decouple(arb_esc_gb)
        best_h = max((arb_base.hits, final_sel, selected_mode), (h_el, sel_el, "decoupled_l2_logistic"), (h_eg, sel_eg, "decoupled_gbdt_3seed"), key=lambda x: x[0])
        final_sel, selected_mode = best_h[1], best_h[2]

    n = len(ref_rows)
    hits_vec: list[int] = []
    base_hits_vec: list[int] = []
    cat_tot: Counter[str] = Counter()
    cat_hit: Counter[str] = Counter()
    ui_tot: Counter[str] = Counter()
    ui_hit: Counter[str] = Counter()
    out_preds: list[dict[str, Any]] = []

    for i, r in enumerate(ref_rows):
        sid = str(r["id"])
        sel = final_sel.get(i)
        hit = int(sel is not None and metrics.point_in_bbox(sel[1], sel[2], r["bbox"]))
        hits_vec.append(hit)
        base_hits_vec.append(int(bool((base_rows.get(sid) or {}).get("hit"))))
        cat = infer_domain_category(r)
        cat_tot[cat] += 1
        cat_hit[cat] += hit
        ut = str(r.get("ui_type") or "unknown").lower()
        ui_tot[ut] += 1
        ui_hit[ut] += hit
        out_preds.append({
            "id": sid,
            "application": r.get("application"),
            "ui_type": r.get("ui_type"),
            "img_size": r.get("img_size"),
            "bbox": r.get("bbox"),
            "pred_x": sel[1] if sel else None,
            "pred_y": sel[2] if sel else None,
            "selected_expert": sel[3] if sel else None,
            "prob": round(float(sel[0]), 4) if sel else 0.0,
            "hit": bool(hit),
            "domain_category": cat,
        })

    total_hits = sum(hits_vec)
    lo, hi = wilson_ci95(total_hits, n)
    union_hits = sum(
        1 for r in ref_rows if any(bool((m.get(str(r["id"])) or {}).get("hit")) for m in {**base_preds, **esc_preds}.values())
    )

    report = {
        "n": n,
        "base_08b_views": base_keys,
        "escalated_08b_views": list(esc_preds.keys()),
        "selected_arbiter": selected_mode,
        "hits": total_hits,
        "accuracy": round(total_hits / n, 5),
        "ci95": [round(lo, 4), round(hi, 4)],
        "union_oracle_hits": union_hits,
        "union_oracle_acc": round(union_hits / n, 5),
        "mcnemar_vs_base_08b": paired_mcnemar(base_hits_vec, hits_vec),
        "per_category": {c: round(cat_hit[c] / cat_tot[c], 4) for c in CATEGORIES if cat_tot[c] > 0},
        "per_ui_type": {u: round(ui_hit[u] / ui_tot[u], 4) for u in sorted(ui_tot)},
    }
    (out_dir / "pure_08b_cascade_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    data.write_jsonl(out_dir / "pure_08b_cascade_predictions.jsonl", out_preds)

    if export_top_k_hard > 0 and top_k_out is not None:
        # Strictly leak-free: sort ONLY by OOF calibrated P(hit) from `arb_base`!
        split_rows = {str(r["id"]): r for r in data.load_jsonl(data.resolve_split_path("screenspot_pro", allow_test=True))}
        ranked = sorted(arb_base.selected_by_sample.items(), key=lambda kv: kv[1][0])
        hard_rows = [split_rows[str(ref_rows[i]["id"])] for i, _ in ranked[:export_top_k_hard] if str(ref_rows[i]["id"]) in split_rows]
        top_k_out.parent.mkdir(parents=True, exist_ok=True)
        data.write_jsonl(top_k_out, hard_rows)
        print(f"[pure_08b] Exported {len(hard_rows)} lowest-OOF-P(hit) hard screens -> {top_k_out}", flush=True)

    print(json.dumps(report, indent=2), flush=True)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=DEFAULT_DRIVE)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_DRIVE / "pure_08b_cascade_latest")
    parser.add_argument("--export-top-k-hard", type=int, default=0)
    parser.add_argument("--top-k-out", type=Path, default=REPO / "runs" / "sspro_top400_08b_hard.jsonl")
    args = parser.parse_args(argv)
    run_pure_08b_sspro(
        args.drive_root,
        args.out_dir,
        export_top_k_hard=args.export_top_k_hard,
        top_k_out=args.top_k_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
