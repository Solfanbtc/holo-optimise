#!/usr/bin/env bash
# GPU #2 Next Wave (L4-22.5GB — ALREADY CONNECTED, all 1,581 images cached locally!):
#   Stage 1: Build 4-Champion Anatomical TIES + H Company QK-Restore (0.75):
#            UI-Venus-2-9B + Holo4-27B + RLOO (Look Back) + Zoom Write-Back!
#   Stage 2: Fast Head-to-Head on ScreenSpot-v2, OSWorld-G (470), and ScreenSpot-Pro Seed-42 (200)
#            comparing 1-pass AND PURE RecursiveZoom (--p1-threshold 0.0, zero Yes/No penalty!)
#            on BOTH `holo4_08b_holo27b_rloo` AND `holo4_08b_super_ties_qk75`!
#   Stage 3: FULL ScreenSpot-Pro (n=1,581) in PURE RecursiveZoom (--p1-threshold 0.0) on our winner!
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_XET_HIGH_PERFORMANCE=1
cd /content/holo-optimise
tar -xzf /content/drive/MyDrive/holo-optimise-runs/holo-optimise.tar.gz -C /content/holo-optimise
find /content/holo-optimise -name '._*' -delete 2>/dev/null || true
export PYTHONPATH=/content/holo-optimise

DRIVE_RUNS="/content/drive/MyDrive/holo-optimise-runs"
CKPTS="${DRIVE_RUNS}/checkpoints"

VENUS="${CKPTS}/holo4_08b_from_venus2_9b/merged_model"
HOLO27="${CKPTS}/holo4_08b_from_holo4_27b/merged_model"
RLOO="${CKPTS}/holo4_08b_holo27b_rloo/grpo_merged_model"
WB="${CKPTS}/holo4_08b_writeback_r1/merged_model"
SUPER="${CKPTS}/holo4_08b_super4_ties_qk75"

echo "=== [GPU2-W2 / STAGE 1] 4-Champion Anatomical TIES + QK-Restore (0.75) ==="
python3 -m train.evolve_merge \
  --base Hcompany/Holo-3.1-0.8B \
  --models "${VENUS}" "${HOLO27}" "${RLOO}" "${WB}" \
  --mode ties --density 0.55 --qk-restore 0.75 \
  --out-dir "${SUPER}"

echo "=== [GPU2-W2 / STAGE 2A] PURE RecZoom (p1=0.0) on RLOO Champion ==="
python3 -m harness.eval_fast --model "${RLOO}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom --p1-threshold 0.0 --batch-size 4 --run-id sspro200_seed42_rloo_pure_reczoom
python3 -m harness.eval_fast --model "${RLOO}" --split osworld_g --allow-test --mode recursive_zoom --p1-threshold 0.0 --batch-size 8 --run-id full_oswg_rloo_pure_reczoom
cp -r runs/evals/*rloo_pure_reczoom* "${DRIVE_RUNS}/"

echo "=== [GPU2-W2 / STAGE 2B] Eval 4-Champion Super-TIES + QK-Restore (1-pass + PURE RecZoom) ==="
python3 -m harness.eval_fast --model "${SUPER}" --split dev_confirm --mode baseline --batch-size 8 --run-id devconfirm_super4_qk75_1pass
python3 -m harness.eval_fast --model "${SUPER}" --split osworld_g --allow-test --mode baseline --batch-size 8 --run-id full_oswg_super4_qk75_1pass
python3 -m harness.eval_fast --model "${SUPER}" --split osworld_g --allow-test --mode recursive_zoom --p1-threshold 0.0 --batch-size 8 --run-id full_oswg_super4_qk75_pure_reczoom
python3 -m harness.eval_fast --model "${SUPER}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size 4 --run-id sspro200_seed42_super4_qk75_1pass
python3 -m harness.eval_fast --model "${SUPER}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom --p1-threshold 0.0 --batch-size 4 --run-id sspro200_seed42_super4_qk75_pure_reczoom
cp -r runs/evals/*super4_qk75* "${DRIVE_RUNS}/"

echo "=== [GPU2-W2 / STAGE 3] FULL ScreenSpot-Pro (n=1,581) PURE RecZoom on 4-Champion Super-TIES-QK75 ==="
python3 -m harness.eval_fast --model "${SUPER}" --split screenspot_pro --allow-test --mode recursive_zoom --p1-threshold 0.0 --batch-size 4 --run-id full_sspro_super4_qk75_pure_reczoom
cp -r runs/evals/full_sspro_super4_qk75_pure_reczoom "${DRIVE_RUNS}/"

echo "=== GPU #2 Wave 2 Complete! ==="
