"""#1 World-Cascade Super-Teacher Consensus Denoiser & Soft-Digit Synthesizer (V5-ULTRA).

Combines predictions from multiple orthogonal frontier teachers (e.g. `KV-Ground-8B`,
`Indeed-UI-32B`, `Holo4-27B`) on any grounding training corpus to:
  1. Denoise the 15-25% corrupted/off-center boxes found in raw desktop/web datasets via
     Cross-Family Spatial Consensus:
       - If ground-truth bbox is verified by >=1 teacher: keep with high weight (`1.0`).
       - If >=2 orthogonal teachers strongly agree (`dist <= consensus_radius_frac * diag`)
         outside a noisy ground-truth box: re-center bbox onto the exact teacher consensus!
       - If all teachers wildly disagree AND miss ground truth: tag as `ambiguous` and drop
         (unless `--keep-ambiguous`), preventing label noise from poisoning the 0.8B student.
  2. Fuse Cross-Tokenizer 10-way Soft-Digit probability distributions (`teacher_digit_probs`)
     over `'0'..'9'` for direct consumption by `train/distill_v2_opd.py`.
  3. Mine Round-2 Hard Examples where a Round-1 0.8B student failed so the Super-Teacher
     produces surgical recovery trajectories.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from harness import data, metrics
from train.data_builder import format_holo_target


def fuse_digit_prob_tables(tables: list[list[list[float]]]) -> list[list[float]]:
    """Average multiple teachers' per-digit 10-way softmax tables into one calibrated distribution."""
    valid = [t for t in tables if isinstance(t, list) and len(t) > 0]
    if not valid:
        return []
    n_pos = min(len(t) for t in valid)
    fused: list[list[float]] = []
    for pos in range(n_pos):
        acc = [0.0] * 10
        cnt = 0
        for t in valid:
            row = t[pos]
            if isinstance(row, list) and len(row) == 10:
                s = sum(max(0.0, float(v)) for v in row)
                if s > 0.0:
                    for d in range(10):
                        acc[d] += max(0.0, float(row[d])) / s
                    cnt += 1
        if cnt == 0:
            return []
        fused.append([round(v / float(cnt), 6) for v in acc])
    return fused


def consensus_denoise_row(
    row: dict[str, Any],
    teacher_preds: list[dict[str, Any]],
    *,
    consensus_radius_frac: float = 0.025,
    min_agree_for_relabel: int = 2,
    relabel_box_radius_px: int = 12,
    keep_ambiguous: bool = False,
) -> dict[str, Any] | None:
    """Fuse orthogonal teacher clicks with raw ground-truth bbox into a denoised V5-ULTRA row."""
    w = max(float(row["img_size"][0]), 1.0)
    h = max(float(row["img_size"][1]), 1.0)
    diag = max(math.hypot(w, h), 1.0)
    gt_bbox = [float(v) for v in row["bbox"]]

    pts: list[tuple[float, float, dict[str, Any]]] = []
    for tp in teacher_preds:
        px, py = tp.get("pred_x"), tp.get("pred_y")
        if px is not None and py is not None:
            pts.append((float(px), float(py), tp))

    if not pts:
        return row if keep_ambiguous else None

    hits_gt = [p for p in pts if metrics.point_in_bbox(p[0], p[1], gt_bbox)]
    digit_tables = [p[2].get("teacher_digit_probs") for p in pts if p[2].get("teacher_digit_probs")]
    fused_digits = fuse_digit_prob_tables(digit_tables)

    # Case 1: At least one orthogonal teacher confirms the ground-truth bbox -> clean verified sample!
    if hits_gt:
        # Compute teacher spread for curriculum difficulty tagging
        mean_x = sum(p[0] for p in hits_gt) / len(hits_gt)
        mean_y = sum(p[1] for p in hits_gt) / len(hits_gt)
        max_dist = max(math.hypot(p[0] - mean_x, p[1] - mean_y) for p in pts) / diag
        out = {
            **row,
            "cascade_status": "gt_verified",
            "teacher_hits": len(hits_gt),
            "teacher_count": len(pts),
            "teacher_spread_norm": round(max_dist, 5),
            "hard_example": bool(len(hits_gt) < len(pts) or max_dist > 0.03),
        }
        if fused_digits:
            out["teacher_digit_probs"] = fused_digits
        return out

    # Case 2: No teacher hit the raw bbox — check if >=2 orthogonal teachers tightly agree elsewhere (noisy GT!)
    rad_px = consensus_radius_frac * diag
    best_cluster: list[tuple[float, float, dict[str, Any]]] = []
    for anchor in pts:
        cluster = [p for p in pts if math.hypot(p[0] - anchor[0], p[1] - anchor[1]) <= rad_px]
        if len(cluster) > len(best_cluster):
            best_cluster = cluster

    if len(best_cluster) >= min_agree_for_relabel:
        cx = sum(p[0] for p in best_cluster) / len(best_cluster)
        cy = sum(p[1] for p in best_cluster) / len(best_cluster)
        new_bbox = data.clamp_xyxy(
            [cx - relabel_box_radius_px, cy - relabel_box_radius_px, cx + relabel_box_radius_px, cy + relabel_box_radius_px],
            int(w),
            int(h),
        )
        out = {
            **row,
            "bbox": new_bbox,
            "target_json": format_holo_target(new_bbox, [int(w), int(h)]),
            "cascade_status": "teacher_consensus_relabeled",
            "teacher_hits": len(best_cluster),
            "teacher_count": len(pts),
            "teacher_spread_norm": round(
                max(math.hypot(p[0] - cx, p[1] - cy) for p in best_cluster) / diag, 5
            ),
            "hard_example": True,
        }
        rel_digits = fuse_digit_prob_tables(
            [p[2].get("teacher_digit_probs") for p in best_cluster if p[2].get("teacher_digit_probs")]
        )
        if rel_digits:
            out["teacher_digit_probs"] = rel_digits
        return out

    # Case 3: Total disagreement & GT miss -> drop noisy/ambiguous label unless explicitly kept
    if keep_ambiguous:
        return {**row, "cascade_status": "ambiguous_kept", "teacher_hits": 0, "teacher_count": len(pts), "hard_example": True}
    return None


def fuse_teacher_caches(
    corpus_jsonl: Path,
    teacher_jsonls: list[Path],
    out_jsonl: Path,
    *,
    consensus_radius_frac: float = 0.025,
    min_agree_for_relabel: int = 2,
    keep_ambiguous: bool = False,
) -> dict[str, Any]:
    """Combine multiple cached teacher prediction JSONLs to denoise & enrich `corpus_jsonl`."""
    rows = data.load_jsonl(corpus_jsonl)
    by_id: dict[str, list[dict[str, Any]]] = {}
    for tj in teacher_jsonls:
        if not tj.exists():
            continue
        for rec in data.load_jsonl(tj):
            rid = str(rec.get("id", ""))
            if rid:
                by_id.setdefault(rid, []).append(rec)

    out_rows: list[dict[str, Any]] = []
    stats = {"input": len(rows), "gt_verified": 0, "relabeled": 0, "dropped": 0, "passthrough": 0, "hard_examples": 0}
    for row in rows:
        rid = str(row.get("id", ""))
        t_preds = by_id.get(rid, [])
        if not t_preds:
            # Keep untouched if teachers haven't scored this subset yet
            out_rows.append(row)
            stats["passthrough"] += 1
            continue
        cleaned = consensus_denoise_row(
            row,
            t_preds,
            consensus_radius_frac=consensus_radius_frac,
            min_agree_for_relabel=min_agree_for_relabel,
            keep_ambiguous=keep_ambiguous,
        )
        if cleaned is None:
            stats["dropped"] += 1
            continue
        st = cleaned.get("cascade_status")
        if st == "gt_verified":
            stats["gt_verified"] += 1
        elif st == "teacher_consensus_relabeled":
            stats["relabeled"] += 1
        if cleaned.get("hard_example"):
            stats["hard_examples"] += 1
        out_rows.append(cleaned)

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    data.write_jsonl(out_jsonl, out_rows)
    stats["output"] = len(out_rows)
    return stats


def mine_student_hard_examples(
    corpus_jsonl: Path,
    student_preds_jsonl: Path,
    out_hard_jsonl: Path,
    *,
    include_low_conf_thresh: float = 0.72,
) -> dict[str, Any]:
    """Extract all samples where Round-1 student missed or had low confidence for Round-2 Bootstrapping."""
    rows = data.load_jsonl(corpus_jsonl)
    preds = {str(r["id"]): r for r in data.load_jsonl(student_preds_jsonl) if "id" in r}
    hard: list[dict[str, Any]] = []
    for row in rows:
        p = preds.get(str(row.get("id", "")))
        if p is None:
            continue
        is_miss = not bool(p.get("hit", False))
        low_conf = float(p.get("confidence", 1.0)) < include_low_conf_thresh
        if is_miss or low_conf:
            hard.append({**row, "hard_example": True, "r1_hit": not is_miss, "r1_conf": p.get("confidence")})
    out_hard_jsonl.parent.mkdir(parents=True, exist_ok=True)
    data.write_jsonl(out_hard_jsonl, hard)
    return {"total_scored": len(preds), "mined_hard": len(hard), "out_jsonl": str(out_hard_jsonl)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_fuse = sub.add_parser("fuse", help="Denoise corpus & fuse soft-digit distributions from cached teachers")
    p_fuse.add_argument("--corpus", type=Path, required=True)
    p_fuse.add_argument("--teachers", type=Path, nargs="+", required=True)
    p_fuse.add_argument("--out", type=Path, required=True)
    p_fuse.add_argument("--radius-frac", type=float, default=0.025)
    p_fuse.add_argument("--min-agree", type=int, default=2)
    p_fuse.add_argument("--keep-ambiguous", action="store_true")

    p_mine = sub.add_parser("mine-hard", help="Mine Round-1 student misses for Round-2 Bootstrapping")
    p_mine.add_argument("--corpus", type=Path, required=True)
    p_mine.add_argument("--student-preds", type=Path, required=True)
    p_mine.add_argument("--out", type=Path, required=True)
    p_mine.add_argument("--low-conf", type=float, default=0.72)

    args = parser.parse_args(argv)
    if args.cmd == "fuse":
        res = fuse_teacher_caches(
            args.corpus,
            args.teachers,
            args.out,
            consensus_radius_frac=args.radius_frac,
            min_agree_for_relabel=args.min_agree,
            keep_ambiguous=args.keep_ambiguous,
        )
    else:
        res = mine_student_hard_examples(
            args.corpus,
            args.student_preds,
            args.out,
            include_low_conf_thresh=args.low_conf,
        )
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
