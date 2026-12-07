#!/usr/bin/env bash
# GPU #2 (L4-22.5GB — ALREADY has all benchmark datasets cached on /content/holo-optimise/data!):
#   1. Immediately evaluate Holo4-27B distilled model (1-pass + recursive_zoom_tournament)
#   2. Run L4-safe unbiased RLOO-GRPO (mb_size=1 + grad_ckpt -> ~9 GB VRAM!) on Holo4-27B
#   3. Evaluate RLOO-polished Holo4-27B on all 3 benchmarks (dev_confirm, OSWorld-G 470, ScreenSpot-Pro Seed-42 & FULL!)
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_XET_HIGH_PERFORMANCE=1
cd /content/holo-optimise
tar -xzf /content/drive/MyDrive/holo-optimise-runs/holo-optimise.tar.gz -C /content/holo-optimise
find /content/holo-optimise -name '._*' -delete 2>/dev/null || true
export PYTHONPATH=/content/holo-optimise

DRIVE_RUNS="/content/drive/MyDrive/holo-optimise-runs"
CKPTS="${DRIVE_RUNS}/checkpoints"
HOLO27="${CKPTS}/holo4_08b_from_holo4_27b/merged_model"
RLOO_OUT="${CKPTS}/holo4_08b_holo27b_rloo"

echo "=== [GPU2 / STAGE 1] Direct Eval of Hcompany/Holo4-27B Distilled 0.8B (1-pass + Tournament) ==="
python3 -m harness.eval_fast --model "${HOLO27}" --split dev_confirm --mode baseline --batch-size 8 --run-id devconfirm_holo4_27b_1pass
python3 -m harness.eval_fast --model "${HOLO27}" --split osworld_g --allow-test --mode baseline --batch-size 8 --run-id full_oswg_holo4_27b_1pass
python3 -m harness.eval_fast --model "${HOLO27}" --split osworld_g --allow-test --mode recursive_zoom_tournament --batch-size 8 --run-id full_oswg_holo4_27b_tournament
python3 -m harness.eval_fast --model "${HOLO27}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size 4 --run-id sspro200_seed42_holo4_27b_1pass
python3 -m harness.eval_fast --model "${HOLO27}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_tournament --batch-size 4 --run-id sspro200_seed42_holo4_27b_tournament
cp -r runs/evals/*holo4_27b* "${DRIVE_RUNS}/"

echo "=== [GPU2 / STAGE 2] L4-Safe Unbiased RLOO (Look Back) + GUI-G2 on Holo4-27B Distilled ==="
python3 -m train.grpo \
  --train-jsonl data/train/gpu2_grpo_linux/train.jsonl \
  --out-dir "${RLOO_OUT}" \
  --model "${HOLO27}" \
  --advantage-mode rloo \
  --group-size 6 --max-steps 350 --lr 4e-6 --kl-beta 0.04 \
  --lora-r 32 --lora-alpha 64 --zoom-crop-prob 0.45 --save-every 100

RLOO_MERGED="${RLOO_OUT}/grpo_merged_model"
echo "=== [GPU2 / STAGE 3] Eval RLOO-Polished Holo4-27B (1-pass + Tournament + FULL ScreenSpot-Pro 1581) ==="
python3 -m harness.eval_fast --model "${RLOO_MERGED}" --split dev_confirm --mode baseline --batch-size 8 --run-id devconfirm_holo4_27b_rloo_1pass
python3 -m harness.eval_fast --model "${RLOO_MERGED}" --split osworld_g --allow-test --mode baseline --batch-size 8 --run-id full_oswg_holo4_27b_rloo_1pass
python3 -m harness.eval_fast --model "${RLOO_MERGED}" --split osworld_g --allow-test --mode recursive_zoom_tournament --batch-size 8 --run-id full_oswg_holo4_27b_rloo_tournament
python3 -m harness.eval_fast --model "${RLOO_MERGED}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size 4 --run-id sspro200_seed42_holo4_27b_rloo_1pass
python3 -m harness.eval_fast --model "${RLOO_MERGED}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_tournament --batch-size 4 --run-id sspro200_seed42_holo4_27b_rloo_tournament
cp -r runs/evals/*holo4_27b_rloo* "${DRIVE_RUNS}/"

python3 -m harness.eval_fast --model "${RLOO_MERGED}" --split screenspot_pro --allow-test --mode recursive_zoom_tournament --batch-size 4 --run-id full_sspro_holo4_27b_rloo_tournament
cp -r runs/evals/full_sspro_holo4_27b_rloo_tournament "${DRIVE_RUNS}/"

echo "=== GPU #2 RLOO + Tournament Complete! ==="
