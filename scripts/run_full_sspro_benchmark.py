"""Full-scale (1,581 examples) ScreenSpot-Pro benchmark runner for Colab H100/A100/L4.

Resumable: skips runs already saved on Google Drive.
Saves report.json, predictions.jsonl and atlas.json to Drive after each run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DRIVE_OUT = Path("/content/drive/MyDrive/holo-optimise-runs")

RUNS = [
    ("Hcompany/Holo-3.1-0.8B", "strategies.baseline:BaselineStrategy", "full_sspro_08b_baseline"),
    ("Hcompany/Holo-3.1-0.8B", "strategies.context_zoom:ContextGatedZoomStrategy", "full_sspro_08b_context_zoom"),
    ("Hcompany/Holo-3.1-4B", "strategies.baseline:BaselineStrategy", "full_sspro_4b_baseline"),
]


def main() -> int:
    DRIVE_OUT.mkdir(parents=True, exist_ok=True)
    for model_id, strat, run_id in RUNS:
        dst = DRIVE_OUT / run_id
        if (dst / "report.json").exists():
            print(f"[skip] {run_id} already exists on Drive: {dst}")
            continue

        print(f"\n================ {run_id} ({model_id} | {strat} | n=1581) ================", flush=True)
        cmd = [
            sys.executable, "-u", "-m", "harness.eval",
            "--model", model_id,
            "--strategy", strat,
            "--split", "screenspot_pro",
            "--allow-test",
            "--seed", "42",
            "--run-id", run_id,
        ]
        subprocess.run(cmd, cwd=REPO, check=True)

        local_dir = REPO / "runs" / "evals" / run_id
        subprocess.run(
            [sys.executable, "-m", "analysis.atlas", str(local_dir / "predictions.jsonl"), "--out", str(local_dir / "atlas.json")],
            cwd=REPO,
            check=True,
        )
        shutil.copytree(local_dir, dst, dirs_exist_ok=True)
        rep = json.loads((local_dir / "report.json").read_text())
        print(
            f"[done] {run_id}: acc={rep['accuracy']*100:.2f}% "
            f"[{rep['ci_low']*100:.1f}%, {rep['ci_high']*100:.1f}%] | "
            f"med={rep['efficiency']['latency_median_ms']:.0f}ms | "
            f"in_tok={rep['efficiency']['mean_input_tokens']:.0f}",
            flush=True,
        )

    # Final paired comparison across all 1,581 examples
    from harness import data, metrics

    print("\n================ FINAL FULL-SCALE TABLE (ScreenSpot-Pro, n=1581) ================")
    hits = {}
    for _, _, run_id in RUNS:
        rp = DRIVE_OUT / run_id / "report.json"
        pp = DRIVE_OUT / run_id / "predictions.jsonl"
        if rp.exists():
            r = json.loads(rp.read_text())
            ui = r["breakdown"]["ui_type"]
            print(
                f"{run_id:<28} | N={r['n']:>4} | Acc={r['accuracy']*100:5.2f}% "
                f"[{r['ci_low']*100:4.1f}%, {r['ci_high']*100:4.1f}%] | "
                f"Icon={ui.get('icon',{}).get('acc',0)*100:4.1f}% | "
                f"Text={ui.get('text',{}).get('acc',0)*100:4.1f}% | "
                f"Med={r['efficiency']['latency_median_ms']:5.0f}ms | "
                f"InTok={r['efficiency']['mean_input_tokens']:5.0f}"
            )
        if pp.exists():
            hits[run_id] = [1 if x["hit"] else 0 for x in data.load_jsonl(pp)]

    if "full_sspro_08b_baseline" in hits and "full_sspro_08b_context_zoom" in hits:
        print("\n=== Paired McNemar: 0.8B baseline vs 0.8B context_gated_zoom ===")
        print(json.dumps(metrics.paired_comparison(hits["full_sspro_08b_baseline"], hits["full_sspro_08b_context_zoom"]), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
