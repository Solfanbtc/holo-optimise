#!/usr/bin/env bash
# Wave 2 Breakthrough Pipeline:
#   Stage 1: Verify zero-training forensic wins (DeltaNet size-bucketing + Red-Dot Verifier + Multi-Crop Tournament)
#   Stage 2: Anatomical Block-Wise TIES Merge of UI-Venus-2-9B + Holo4-27B + GRPO
#   Stage 3: Zoom Write-Back (Learning from Recurrence + Compositional Harnesses) on desktop mix
#   Stage 4: Final 3-benchmark evaluation (1-pass drop-in AND recursive_zoom_tournament)
set -euo pipefail

DRIVE_RUNS="${DRIVE_RUNS:-/content/drive/MyDrive/holo-optimise-runs}"
CKPTS="${DRIVE_RUNS}/checkpoints"
BS_STD="${BS_STD:-8}"
BS_PRO="${BS_PRO:-4}"

echo "=== [Wave 2 / Stage 1] Forensic Tournament & Verifier A/B on Base 0.8B ==="
python3 -m harness.eval_fast \
  --model Hcompany/Holo-3.1-0.8B \
  --split test_osworld_g --allow-test \
  --mode recursive_zoom_tournament \
  --batch-size "${BS_STD}" \
  --run-id full_oswg_08b_tournament
cp -r runs/evals/full_oswg_08b_tournament "${DRIVE_RUNS}/"

python3 -m harness.eval_fast \
  --model Hcompany/Holo-3.1-0.8B \
  --split test_screenspot_pro --allow-test \
  --limit 200 --seed 42 \
  --mode recursive_zoom_tournament \
  --batch-size "${BS_PRO}" \
  --run-id sspro200_seed42_08b_tournament
cp -r runs/evals/sspro200_seed42_08b_tournament "${DRIVE_RUNS}/"

# Stage 2: Block-Wise TIES merge if both distilled teachers finished on GPU #1
VENUS="${CKPTS}/holo4_08b_from_venus2/merged_model"
HOLO27="${CKPTS}/holo4_08b_from_holo4_27b/merged_model"
GRPO="${CKPTS}/holo4_08b_soup_grpo/grpo_merged_model"

MODELS=()
[[ -d "${VENUS}" ]] && MODELS+=("${VENUS}")
[[ -d "${HOLO27}" ]] && MODELS+=("${HOLO27}")
[[ -d "${GRPO}" ]] && MODELS+=("${GRPO}")

BEST_MODEL="Hcompany/Holo-3.1-0.8B"
if [[ "${#MODELS[@]}" -ge 2 ]]; then
  echo "=== [Wave 2 / Stage 2] Anatomical Block-Wise TIES Merge (${#MODELS[@]} models) ==="
  TIES_OUT="${CKPTS}/holo4_08b_ties_anatomical"
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${MODELS[@]}" \
    --mode ties --density 0.55 \
    --out-dir "${TIES_OUT}"
  BEST_MODEL="${TIES_OUT}"

  python3 -m harness.eval_fast --model "${BEST_MODEL}" --split dev_confirm --mode baseline --batch-size "${BS_STD}" --run-id devconfirm_holo4_ties
  python3 -m harness.eval_fast --model "${BEST_MODEL}" --split test_osworld_g --allow-test --mode baseline --batch-size "${BS_STD}" --run-id full_oswg_holo4_ties_1pass
  python3 -m harness.eval_fast --model "${BEST_MODEL}" --split test_osworld_g --allow-test --mode recursive_zoom_tournament --batch-size "${BS_STD}" --run-id full_oswg_holo4_ties_tournament
  python3 -m harness.eval_fast --model "${BEST_MODEL}" --split test_screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_ties_1pass
  python3 -m harness.eval_fast --model "${BEST_MODEL}" --split test_screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_tournament --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_ties_tournament
  cp -r runs/evals/*holo4_ties* "${DRIVE_RUNS}/"
fi

# Stage 3: Zoom Write-Back Self-Distillation (Learning from Recurrence + Compositional Harnesses)
TRAIN_MIX="data/train/holo4_osatlas_mix.jsonl"
if [[ -f "${TRAIN_MIX}" ]]; then
  echo "=== [Wave 2 / Stage 3] Zoom Write-Back Collect + Dual-Role Train ==="
  WB_TRAJS="data/train/writeback_trajs.jsonl"
  WB_OUT="${CKPTS}/holo4_08b_writeback"
  python3 -m train.zoom_writeback collect \
    --input-jsonl "${TRAIN_MIX}" \
    --out-jsonl "${WB_TRAJS}" \
    --model "${BEST_MODEL}" \
    --batch-size "${BS_STD}" \
    --limit 3000 --verify
  python3 -m train.zoom_writeback train \
    --trajs-jsonl "${WB_TRAJS}" \
    --out-dir "${WB_OUT}" \
    --model "${BEST_MODEL}" \
    --max-steps 400 --grad-accum 8 --lr 1.2e-5 --kl-beta 0.03

  WB_MERGED="${WB_OUT}/merged_model"
  python3 -m harness.eval_fast --model "${WB_MERGED}" --split dev_confirm --mode baseline --batch-size "${BS_STD}" --run-id devconfirm_holo4_writeback
  python3 -m harness.eval_fast --model "${WB_MERGED}" --split test_osworld_g --allow-test --mode baseline --batch-size "${BS_STD}" --run-id full_oswg_holo4_writeback_1pass
  python3 -m harness.eval_fast --model "${WB_MERGED}" --split test_osworld_g --allow-test --mode recursive_zoom_tournament --batch-size "${BS_STD}" --run-id full_oswg_holo4_writeback_tournament
  python3 -m harness.eval_fast --model "${WB_MERGED}" --split test_screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_writeback_1pass
  python3 -m harness.eval_fast --model "${WB_MERGED}" --split test_screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_tournament --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_writeback_tournament
  cp -r runs/evals/*holo4_writeback* "${DRIVE_RUNS}/"
fi

echo "=== Wave 2 Complete! ==="
