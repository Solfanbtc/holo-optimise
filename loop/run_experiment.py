"""Run one approved experiment through the frozen arbiter with budget & fidelity-rung enforcement."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from harness import data, eval as arbiter, metrics
from infra import budget
from loop.schemas import ExperimentSpec

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
LEADERBOARD = RUNS / "leaderboard.md"

# Fidelity ladder from program.md: (split, limit, seeds)
RUNG_CONFIG: dict[int, tuple[str, int | None, tuple[int, ...]]] = {
    1: ("dev_search", 100, (42,)),
    2: ("dev_search", 300, (42,)),
    3: ("dev_search", None, (42,)),
    4: ("dev_search", None, (42, 1337, 2026)),
    5: ("dev_confirm", None, (42,)),
}


def _load_hits(run_id: str) -> list[int] | None:
    pred_path = arbiter.EVALS_DIR / run_id / "predictions.jsonl"
    if not pred_path.exists():
        return None
    return [1 if r["hit"] else 0 for r in data.load_jsonl(pred_path)]


def _update_leaderboard(entry: dict[str, Any]) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    header = (
        "# Leaderboard (dev splits only)\n\n"
        "| Run ID | Model | Strategy | Split | Rung | Acc | 95% CI | Med Latency (ms) | $/1k actions | Status |\n"
        "|---|---|---|---|---:|---:|---|---:|---:|---|\n"
    )
    if not LEADERBOARD.exists():
        LEADERBOARD.write_text(header, encoding="utf-8")
    row = (
        f"| `{entry['run_id']}` | `{entry['model_id']}` | `{entry['strategy']}` | "
        f"`{entry['split']}` | {entry['rung']} | {entry['accuracy']:.4f} | "
        f"[{entry['ci_low']:.4f}, {entry['ci_high']:.4f}] | "
        f"{entry['latency_median_ms']:.1f} | {entry['cost_per_1k_usd']:.4f} | {entry['status']} |\n"
    )
    with LEADERBOARD.open("a", encoding="utf-8") as f:
        f.write(row)


def run(
    spec: ExperimentSpec,
    *,
    baseline_run_id: str | None = None,
    estimated_usd: float = 0.0,
    device: str | None = None,
) -> dict[str, Any]:
    """Execute one approved experiment on its fidelity rung and compare against baseline."""
    budget.check_can_spend(estimated_usd)
    split, limit, seeds = RUNG_CONFIG[spec.rung]
    if os.environ.get("HOLO_DRY_RUN") == "1":
        model_id = "dummy"
    else:
        model_id = spec.model_id

    reports = []
    for seed in seeds:
        rid = f"{spec.id}_r{spec.rung}_s{seed}"
        rep = arbiter.evaluate(
            model_id=model_id,
            strategy_spec=spec.strategy_spec,
            split=split,
            limit=limit,
            seed=seed,
            device=device,
            allow_test=False,
            run_id=rid,
        )
        reports.append(rep)

    primary = reports[0]
    comparison: dict[str, Any] | None = None
    if baseline_run_id:
        base_hits = _load_hits(baseline_run_id)
        cand_hits = _load_hits(primary["run_id"])
        if base_hits and cand_hits and len(base_hits) == len(cand_hits):
            comparison = metrics.paired_comparison(base_hits, cand_hits)

    status = "promoted" if (comparison and comparison["significant_gain"]) else "evaluated"
    summary = {
        "run_id": primary["run_id"],
        "model_id": model_id,
        "strategy": spec.strategy_spec,
        "split": split,
        "rung": spec.rung,
        "seeds": list(seeds),
        "accuracy": sum(r["accuracy"] for r in reports) / len(reports),
        "ci_low": primary["ci_low"],
        "ci_high": primary["ci_high"],
        "latency_median_ms": primary["efficiency"]["latency_median_ms"],
        "cost_per_1k_usd": primary["efficiency"]["est_cost_per_1k_actions_usd"],
        "comparison": comparison,
        "status": status,
    }
    _update_leaderboard(summary)
    if estimated_usd > 0.0:
        budget.record_spend(primary["run_id"], estimated_usd, gpu=device or "remote", notes=spec.hypothesis)
    return summary
