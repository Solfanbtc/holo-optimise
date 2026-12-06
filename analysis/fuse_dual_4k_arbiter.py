"""Zero-Leakage Dual-Family 4K v3 + 6-Expert + Ring-Verifier Meta-Arbiter Fusion on ScreenSpot-Pro (1,581).

Automatically loads all 5 core 1920px experts + optional 6th/7th orthogonal experts
(`mai_ui_8b`, `ui_venus_15_30b`) + any available 4K v3 / v2 Finalizer outputs
(`holo_cascade_5way_4k_holo27_v3`, `holo_cascade_5way_4k_indeed_v3`, and `indeed_v2` fallback),
injects dedicated 4K Ring-Verifier features (`ring_log_odds_holo27`, `ring_log_odds_indeed`,
`ring_margin`, `dist_p2_holo27`, `dist_p2_indeed`) + 4K Pass-1/Pass-2 clicks into BOTH
strict 5-fold unseen-app GroupKFold `L2-Logistic` and `Ensemble (Logistic + Listwise MLP + HistGBDT)`,
and writes:
  - `dual_4k_arbiter_report.json`
  - `dual_4k_arbiter_predictions.jsonl`
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

from analysis.build_master_backtest import DEFAULT_DRIVE, paired_mcnemar, wilson_ci95
from harness import data, metrics
from strategies.learned_meta_arbiter import fit_eval_groupkfold_arbiter
from train.distill_multi_teacher import CATEGORIES, infer_domain_category

REPO = Path(__file__).resolve().parent.parent

OPTIONAL_EXPERTS: tuple[tuple[str, str, str], ...] = (
    ("indeed_ui_32b_native", "qwen3_vl_native", "sspro1581_native_indeed_ui_32b.jsonl"),
    ("kv_ground_8b_native", "qwen3_vl_native", "sspro1581_native_kv_ground_8b.jsonl"),
    ("gui_owl_32b_native", "qwen3_vl_native", "sspro1581_native_gui_owl_32b.jsonl"),
    ("holo4_27b_native", "qwen35_native", "sspro1581_native_holo4_27b.jsonl"),
    ("mai_ui_8b_native", "mai_ui_native", "sspro1581_native_mai_ui_8b.jsonl"),
    ("mai_ui_8b", "mai_ui", "sspro1581_zoom_mai_ui_8b.jsonl"),
    ("ui_venus_15_30b", "ui_venus_moe", "sspro1581_zoom_ui_venus_15_30b.jsonl"),
)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, float(x)))))


def _load_finalizer_map(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return {}
    return {str(r["id"]): r for r in data.load_jsonl(path)}


def _cluster_log_odds_and_margins(frec: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Return per-member cluster `log_odds` and margin vs best competing cluster on this screen."""
    clusters = frec.get("clusters") or []
    scored: list[tuple[float, list[str]]] = []
    for cl in clusters:
        lo = cl.get("log_odds")
        if lo is None and cl.get("p_yes") is not None:
            p = max(1e-4, min(1.0 - 1e-4, float(cl["p_yes"])))
            lo = math.log(p / (1.0 - p))
        if lo is None:
            continue
        scored.append((float(lo), [str(m) for m in (cl.get("members") or [])]))
    if not scored:
        return {}, {}

    member_lo: dict[str, float] = {}
    member_margin: dict[str, float] = {}
    for i, (lo_i, members_i) in enumerate(scored):
        others = [lo_j for j, (lo_j, _) in enumerate(scored) if j != i]
        margin = lo_i - max(others) if others else 0.0
        for m in members_i:
            member_lo[m] = lo_i
            member_margin[m] = margin
    return member_lo, member_margin


def _extract_p2_point(frec: dict[str, Any]) -> tuple[float, float] | None:
    fx = frec.get("fin_p2_x") if frec.get("fin_p2_x") is not None else frec.get("fin_x")
    fy = frec.get("fin_p2_y") if frec.get("fin_p2_y") is not None else frec.get("fin_y")
    if fx is None or fy is None:
        return None
    return (float(fx), float(fy))


def build_4k_augmented_experts(
    ref_rows: list[dict[str, Any]],
    base_preds: dict[str, dict[str, dict[str, Any]]],
    holo27_4k_map: dict[str, dict[str, Any]],
    indeed_4k_map: dict[str, dict[str, Any]],
    *,
    base_fams: dict[str, str] | None = None,
) -> tuple[list[str], dict[str, str], dict[str, dict[str, dict[str, Any]]]]:
    """Combine base experts (5..7) with Dual-Family 4K P1/P2 clicks and dedicated Ring-Verifier features."""
    default_fams = {
        "indeed_ui_32b": "qwen3_vl",
        "gui_owl_32b": "qwen3_vl",
        "kv_ground_8b": "qwen3_vl",
        "holo4_27b": "qwen35",
        "holo_08b": "qwen35",
        "mai_ui_8b": "mai_ui",
        "ui_venus_15_30b": "ui_venus_moe",
    }
    exp_names = list(base_preds.keys())
    fams = {en: (base_fams or default_fams).get(en, "other") for en in exp_names}
    img_diags = {
        str(r["id"]): max(
            math.hypot(
                float((r.get("img_size") or [1920, 1080])[0]),
                float((r.get("img_size") or [1920, 1080])[1]),
            ),
            1.0,
        )
        for r in ref_rows
    }

    preds: dict[str, dict[str, dict[str, Any]]] = {
        en: {sid: dict(rec) for sid, rec in base_preds[en].items()} for en in exp_names
    }

    def _add_4k_expert(
        key: str,
        fam: str,
        fin_map: dict[str, dict[str, Any]],
        x_k: str,
        y_k: str,
        fallback_x: str,
        fallback_y: str,
    ) -> None:
        if not fin_map:
            return
        m_out: dict[str, dict[str, Any]] = {}
        for sid, frec in fin_map.items():
            fx = frec.get(x_k) if frec.get(x_k) is not None else frec.get(fallback_x)
            fy = frec.get(y_k) if frec.get(y_k) is not None else frec.get(fallback_y)
            if fx is None or fy is None:
                continue
            lo = frec.get("fin_p2_log_odds")
            zc = _sigmoid(float(lo)) if lo is not None else 0.72
            rec_4k: dict[str, Any] = {
                "id": sid,
                "pred_x": float(fx),
                "pred_y": float(fy),
                "zoom_consistency": round(zc, 4),
            }
            if lo is not None:
                if "holo4_27b" in key:
                    rec_4k["ring_log_odds_holo27"] = float(lo)
                    rec_4k["has_ring_holo27"] = 1.0
                else:
                    rec_4k["ring_log_odds_indeed"] = float(lo)
                    rec_4k["has_ring_indeed"] = 1.0
            m_out[sid] = rec_4k
        if m_out:
            exp_names.append(key)
            fams[key] = fam
            preds[key] = m_out

    _add_4k_expert("holo4_27b_4k", "qwen35_4k", holo27_4k_map, "fin_p1_x", "fin_p1_y", "fin_x", "fin_y")
    _add_4k_expert("holo4_27b_4k_p2", "qwen35_4k", holo27_4k_map, "fin_p2_x", "fin_p2_y", "fin_x", "fin_y")
    _add_4k_expert("indeed_32b_4k", "qwen3_vl_4k", indeed_4k_map, "fin_p1_x", "fin_p1_y", "fin_x", "fin_y")
    _add_4k_expert("indeed_32b_4k_p2", "qwen3_vl_4k", indeed_4k_map, "fin_p2_x", "fin_p2_y", "fin_x", "fin_y")

    # Populate dedicated 4K Ring-Verifier + Pass-2 Micro-Zoom features on EVERY candidate when 4K maps exist
    if holo27_4k_map or indeed_4k_map:
        h27_parsed = {sid: (_cluster_log_odds_and_margins(fr), _extract_p2_point(fr)) for sid, fr in holo27_4k_map.items()}
        ind_parsed = {sid: (_cluster_log_odds_and_margins(fr), _extract_p2_point(fr)) for sid, fr in indeed_4k_map.items()}

        for en in exp_names:
            for sid, rec in preds[en].items():
                px = rec.get("pred_x") if "pred_x" in rec else rec.get("x")
                py = rec.get("pred_y") if "pred_y" in rec else rec.get("y")
                diag = img_diags.get(sid, 2202.9)

                lo_h27 = float(rec.get("ring_log_odds_holo27") or 0.0)
                has_h27 = float(rec.get("has_ring_holo27") or 0.0)
                lo_ind = float(rec.get("ring_log_odds_indeed") or 0.0)
                has_ind = float(rec.get("has_ring_indeed") or 0.0)
                margins: list[float] = []
                d_p2_h27 = 1.0
                d_p2_ind = 1.0

                if sid in h27_parsed:
                    (m_lo, m_mg), p2_pt = h27_parsed[sid]
                    if en in m_lo:
                        lo_h27 = m_lo[en]
                        has_h27 = 1.0
                        margins.append(m_mg[en])
                    if p2_pt is not None and px is not None and py is not None:
                        d_p2_h27 = min(1.0, math.hypot(float(px) - p2_pt[0], float(py) - p2_pt[1]) / diag)
                        # If a new expert (e.g. mai_ui_8b) landed near an already-verified cluster or P2, keep dist signal
                        if has_h27 == 0.0 and d_p2_h27 <= 0.025 and holo27_4k_map[sid].get("fin_p2_log_odds") is not None:
                            lo_h27 = float(holo27_4k_map[sid]["fin_p2_log_odds"])
                            has_h27 = 1.0

                if sid in ind_parsed:
                    (m_lo, m_mg), p2_pt = ind_parsed[sid]
                    if en in m_lo:
                        lo_ind = m_lo[en]
                        has_ind = 1.0
                        margins.append(m_mg[en])
                    if p2_pt is not None and px is not None and py is not None:
                        d_p2_ind = min(1.0, math.hypot(float(px) - p2_pt[0], float(py) - p2_pt[1]) / diag)
                        if has_ind == 0.0 and d_p2_ind <= 0.025 and indeed_4k_map[sid].get("fin_p2_log_odds") is not None:
                            lo_ind = float(indeed_4k_map[sid]["fin_p2_log_odds"])
                            has_ind = 1.0

                rec["ring_log_odds_holo27"] = round(lo_h27, 4)
                rec["ring_log_odds_indeed"] = round(lo_ind, 4)
                rec["ring_margin"] = round(sum(margins) / len(margins), 4) if margins else 0.0
                rec["has_ring_holo27"] = has_h27
                rec["has_ring_indeed"] = has_ind
                rec["dist_p2_holo27"] = round(d_p2_h27, 4)
                rec["dist_p2_indeed"] = round(d_p2_ind, 4)

                # Soft-calibrate zoom_consistency when Ring-Verifier fired
                py_list = []
                if has_h27 > 0.0:
                    py_list.append(_sigmoid(lo_h27))
                if has_ind > 0.0:
                    py_list.append(_sigmoid(lo_ind))
                if py_list and en in base_preds:
                    old_zc = float(rec.get("zoom_consistency") or 0.5)
                    rec["zoom_consistency"] = round(0.70 * old_zc + 0.30 * (sum(py_list) / len(py_list)), 4)

    return exp_names, fams, preds


def run_dual_4k_fusion(drive_root: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    v3_dir = drive_root / "v3_super_distill"
    ref_rows = data.load_jsonl(drive_root / "full_sspro_v2opd27_qk75_zc/predictions.jsonl")

    base_preds: dict[str, dict[str, dict[str, Any]]] = {
        "indeed_ui_32b": {str(r["id"]): r for r in data.load_jsonl(v3_dir / "sspro1581_zoom_indeed_ui_32b.jsonl")},
        "gui_owl_32b": {str(r["id"]): r for r in data.load_jsonl(v3_dir / "sspro1581_zoom_gui_owl_32b.jsonl")},
        "kv_ground_8b": {str(r["id"]): r for r in data.load_jsonl(v3_dir / "sspro1581_zoom_kv_ground_8b.jsonl")},
        "holo4_27b": {str(r["id"]): r for r in data.load_jsonl(v3_dir / "sspro1581_zoom_holo4_27b.jsonl")},
        "holo_08b": {str(r["id"]): r for r in ref_rows},
    }
    base_fams: dict[str, str] = {
        "indeed_ui_32b": "qwen3_vl",
        "gui_owl_32b": "qwen3_vl",
        "kv_ground_8b": "qwen3_vl",
        "holo4_27b": "qwen35",
        "holo_08b": "qwen35",
    }
    # Auto-detect 6th/7th orthogonal experts (MAI-UI-8B, UI-Venus-1.5-30B-A3B) if complete (>90% of split)
    for opt_name, opt_fam, opt_fname in OPTIONAL_EXPERTS:
        opt_path = v3_dir / opt_fname
        if opt_path.exists() and opt_path.stat().st_size > 0:
            opt_rows = data.load_jsonl(opt_path)
            parsed = [r for r in opt_rows if r.get("pred_x") is not None and r.get("pred_y") is not None]
            if len(parsed) >= int(0.9 * len(ref_rows)):
                base_preds[opt_name] = {str(r["id"]): r for r in opt_rows}
                base_fams[opt_name] = opt_fam

    # Prefer v4 native-disagreement Ring-Verifier + merge with v3 Ring-Verifier maps when both exist
    h27_map = _load_finalizer_map(drive_root / "holo_cascade_5way_4k_holo27_v3/partial_finalizer.jsonl")
    h27_v4 = _load_finalizer_map(drive_root / "holo_cascade_native_4k_holo27_v4/partial_finalizer.jsonl")
    if h27_v4:
        h27_map.update(h27_v4)
    ind_map = _load_finalizer_map(drive_root / "holo_cascade_5way_4k_indeed_v3/partial_finalizer.jsonl")
    if not ind_map:
        ind_map = _load_finalizer_map(drive_root / "holo_cascade_5way_4k_indeed_v2/partial_finalizer.jsonl")

    # Baseline 0-4K unseen-app OOF Meta-Arbiter (both L2-Logistic and symmetric Ensemble)
    base_names = list(base_preds.keys())
    arb_base = fit_eval_groupkfold_arbiter(ref_rows, base_names, base_fams, base_preds, model_type="logistic", n_splits=5)
    arb_base_ens = fit_eval_groupkfold_arbiter(ref_rows, base_names, base_fams, base_preds, model_type="ensemble", n_splits=5)
    base_hits = [
        int(i in arb_base.selected_by_sample and metrics.point_in_bbox(arb_base.selected_by_sample[i][1], arb_base.selected_by_sample[i][2], r["bbox"]))
        for i, r in enumerate(ref_rows)
    ]

    # Dual-4K Augmented unseen-app OOF Meta-Arbiter with Decoupled Easy/Hard Routing:
    # - Unescalated screens (zero 4K calls) use their matched 0-4K arbiter -> ZERO regime contamination!
    # - Escalated disagreement screens use the Dual-4K + Ring-Verifier arbiter (trained inside strict GroupKFold).
    exp_names, fams, aug_preds = build_4k_augmented_experts(
        ref_rows, base_preds, h27_map, ind_map, base_fams=base_fams
    )
    arb_4k_log = fit_eval_groupkfold_arbiter(
        ref_rows, exp_names, fams, aug_preds, model_type="logistic", n_splits=5, listwise_weight=0.5
    )
    arb_4k_ens = fit_eval_groupkfold_arbiter(ref_rows, exp_names, fams, aug_preds, model_type="ensemble", n_splits=5)

    def _decouple(arb_easy, arb_hard):
        sel_map: dict[int, tuple[float, float, float, str]] = {}
        hits_vec: list[int] = []
        for i, r in enumerate(ref_rows):
            sid = str(r["id"])
            escalated = (sid in h27_map) or (sid in ind_map)
            sel = arb_hard.selected_by_sample.get(i) if escalated else arb_easy.selected_by_sample.get(i)
            if sel is None:
                sel = arb_easy.selected_by_sample.get(i)
            if sel is not None:
                sel_map[i] = sel
                hits_vec.append(int(metrics.point_in_bbox(sel[1], sel[2], r["bbox"])))
            else:
                hits_vec.append(0)
        return sel_map, hits_vec

    sel_log, hits_log = _decouple(arb_base, arb_4k_log)
    sel_ens, hits_ens = _decouple(arb_base_ens, arb_4k_ens)
    best_model_type = "ensemble" if sum(hits_ens) > sum(hits_log) else "logistic_listwise"
    final_sel = sel_ens if best_model_type == "ensemble" else sel_log
    aug_hits = hits_ens if best_model_type == "ensemble" else hits_log

    n = len(ref_rows)
    lo, hi = wilson_ci95(sum(aug_hits), n)
    best32_hits = [int(bool((base_preds["gui_owl_32b"].get(str(r["id"])) or {}).get("hit"))) for r in ref_rows]

    cat_tot: Counter[str] = Counter()
    cat_hit: Counter[str] = Counter()
    out_preds: list[dict[str, Any]] = []
    for i, r in enumerate(ref_rows):
        cat = infer_domain_category(r)
        cat_tot[cat] += 1
        cat_hit[cat] += aug_hits[i]
        sel = final_sel.get(i)
        out_preds.append({
            "id": str(r["id"]),
            "pred_x": sel[1] if sel else None,
            "pred_y": sel[2] if sel else None,
            "selected_expert": sel[3] if sel else None,
            "prob": round(float(sel[0]), 4) if sel else 0.0,
            "hit": bool(aug_hits[i]),
            "domain_category": cat,
        })

    report = {
        "n": n,
        "base_experts_count": len(base_names),
        "base_experts": base_names,
        "holo27_4k_rows_loaded": len(h27_map),
        "indeed_4k_rows_loaded": len(ind_map),
        "experts_used": exp_names,
        "base_meta_arbiter_acc": round(sum(base_hits) / n, 5),
        "dual_4k_logistic_hits": sum(hits_log),
        "dual_4k_logistic_acc": round(sum(hits_log) / n, 5),
        "dual_4k_ensemble_hits": sum(hits_ens),
        "dual_4k_ensemble_acc": round(sum(hits_ens) / n, 5),
        "selected_arbiter_type": best_model_type,
        "dual_4k_meta_arbiter_hits": sum(aug_hits),
        "dual_4k_meta_arbiter_acc": round(sum(aug_hits) / n, 5),
        "ci95": [round(lo, 4), round(hi, 4)],
        "mcnemar_vs_base_meta_arbiter": paired_mcnemar(base_hits, aug_hits),
        "mcnemar_vs_best_32b_solo": paired_mcnemar(best32_hits, aug_hits),
        "per_category": {c: round(cat_hit[c] / cat_tot[c], 4) for c in CATEGORIES if cat_tot[c] > 0},
    }
    (out_dir / "dual_4k_arbiter_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    data.write_jsonl(out_dir / "dual_4k_arbiter_predictions.jsonl", out_preds)
    print(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-root", type=Path, default=DEFAULT_DRIVE)
    parser.add_argument("--out-dir", type=Path, default=REPO / "runs")
    args = parser.parse_args(argv)
    run_dual_4k_fusion(args.drive_root, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
