"""Multi-Specialist Zoom-Consistency Router (Offline + Online Evaluator).

Routes across K specialized 0.8B models (e.g. V2-OPD-Holo4-27B Dense + V2-OPD-Holo4-35B-A3B
MoE + Base/RLOO) using Om Labs' calibration-free geometric Zoom Consistency signal.

Supports:
  1. Offline routing over already-computed `predictions.jsonl` runs (zero GPU cost, exact
     paired McNemar comparison, fast-path latency simulation when primary `zc >= tau_zc`).
  2. Strict `dev_confirm` calibration of `(w_zc, w_conf, w_agree, tau_zc)` before evaluating
     on `ScreenSpot-Pro` or `OSWorld-G`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from harness import data, metrics
from strategies.zoom_consistency import select_best_specialist, should_fast_accept

REPO = Path(__file__).resolve().parent.parent


def route_predictions_offline(
    run_dirs: list[Path],
    *,
    run_id: str = "routed_zc",
    out_root: Path | None = None,
    w_zc: float = 0.60,
    w_conf: float = 0.25,
    w_agree: float = 0.15,
    tau_fast_zc: float = 1.01,
    tau_fast_conf: float = 1.01,
    prior_bonuses: list[float] | None = None,
) -> dict[str, Any]:
    """Combine K saved prediction runs via Zoom Consistency routing and emit a standard report."""
    if len(run_dirs) < 2:
        raise ValueError("Provide at least 2 run directories to route between.")

    loaded: list[dict[str, dict[str, Any]]] = []
    for d in run_dirs:
        pf = d / "predictions.jsonl" if d.is_dir() else d
        rows = data.load_jsonl(pf)
        loaded.append({r["id"]: r for r in rows})

    common_ids = [r["id"] for r in data.load_jsonl((run_dirs[0] / "predictions.jsonl") if run_dirs[0].is_dir() else run_dirs[0])
                  if all(r["id"] in m for m in loaded[1:])]
    if not common_ids:
        raise ValueError("No overlapping sample IDs across the provided prediction files.")

    routed_preds: list[dict[str, Any]] = []
    picked_counts = [0] * len(run_dirs)
    fast_accepted = 0

    for sid in common_ids:
        cands = [m[sid] for m in loaded]
        primary = cands[0]
        p_zc = primary.get("zoom_consistency")
        p_conf = float(primary.get("confidence") or 0.0)

        if p_zc is not None and should_fast_accept(p_zc, p_conf, tau_zc=tau_fast_zc, tau_conf=tau_fast_conf):
            win_idx = 0
            winner = primary
            fast_accepted += 1
            eff_latency = float(primary.get("latency_ms") or 0.0)
            eff_passes = int(primary.get("passes") or 1)
            eff_in = int(primary.get("input_tokens") or 0)
            eff_out = int(primary.get("output_tokens") or 0)
        else:
            win_idx, winner = select_best_specialist(
                cands,
                primary["img_size"],
                w_zc=w_zc,
                w_conf=w_conf,
                w_agree=w_agree,
                prior_bonuses=prior_bonuses,
            )
            eff_latency = sum(float(c.get("latency_ms") or 0.0) for c in cands)
            eff_passes = sum(int(c.get("passes") or 1) for c in cands)
            eff_in = sum(int(c.get("input_tokens") or 0) for c in cands)
            eff_out = sum(int(c.get("output_tokens") or 0) for c in cands)

        picked_counts[win_idx] += 1
        rec = dict(winner)
        rec["routed_from"] = win_idx
        rec["latency_ms"] = eff_latency
        rec["passes"] = eff_passes
        rec["input_tokens"] = eff_in
        rec["output_tokens"] = eff_out
        routed_preds.append(rec)

    summary = metrics.compute_report(routed_preds)
    report = {
        "run_id": run_id,
        "strategy": f"zoom_consistency_router(K={len(run_dirs)}, w_zc={w_zc}, w_conf={w_conf}, w_agree={w_agree}, tau_fast={tau_fast_zc})",
        "sources": [str(d) for d in run_dirs],
        "picked_counts": picked_counts,
        "fast_accept_rate": fast_accepted / max(len(common_ids), 1),
        **summary,
    }

    out_dir = (out_root or (REPO / "runs" / "evals")) / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    data.write_jsonl(out_dir / "predictions.jsonl", routed_preds)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--run-id", default="routed_zc")
    parser.add_argument("--out-root", type=Path, default=None)
    parser.add_argument("--w-zc", type=float, default=0.60)
    parser.add_argument("--w-conf", type=float, default=0.25)
    parser.add_argument("--w-agree", type=float, default=0.15)
    parser.add_argument("--tau-fast-zc", type=float, default=1.01)
    parser.add_argument("--tau-fast-conf", type=float, default=1.01)
    parser.add_argument("--priors", nargs="*", type=float, default=None)
    args = parser.parse_args(argv)

    rep = route_predictions_offline(
        args.runs,
        run_id=args.run_id,
        out_root=args.out_root,
        w_zc=args.w_zc,
        w_conf=args.w_conf,
        w_agree=args.w_agree,
        tau_fast_zc=args.tau_fast_zc,
        tau_fast_conf=args.tau_fast_conf,
        prior_bonuses=args.priors,
    )
    print(json.dumps({
        "run_id": rep["run_id"],
        "n": rep["n"],
        "accuracy": rep["accuracy"],
        "picked_counts": rep["picked_counts"],
        "fast_accept_rate": rep["fast_accept_rate"],
        "p50_ms": rep["efficiency"]["latency_median_ms"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
