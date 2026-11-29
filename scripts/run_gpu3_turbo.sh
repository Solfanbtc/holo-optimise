#!/usr/bin/env bash
# GPU #3 Turbo Pipeline (A100 / H100):
#   Stage 1 (~4 min):  Forensic A/B proof — DeltaNet size-bucketing + Pass-1/2 early-stop +
#                      Multi-Crop Tournament + 1-token Red-Dot Self-Verifier on Base 0.8B
#   Stage 2 (~30 min): Zoom Write-Back (Learning from Recurrence + Compositional Harnesses)
#                      collect 2000 verified 3-pass trajectories -> dual-role write-back into 1-pass!
#   Stage 3 (~55 min): Full-Spectrum V2 OPD (GUI-SD 10:3:1 + True On-Policy GKD + Hidden-State Alignment)
#                      Teacher #3 Hcompany/Holo4-35B-A3B MoE (auto-fallback to Holo4-27B if MoE 4bit OOMs)
set -euo pipefail

DRIVE_RUNS="${DRIVE_RUNS:-/content/drive/MyDrive/holo-optimise-runs}"
CKPTS="${DRIVE_RUNS}/checkpoints"
BS_STD="${BS_STD:-8}"
BS_PRO="${BS_PRO:-4}"

echo "=== [GPU3 / STAGE 1] Forensic DeltaNet Fix + Multi-Crop Tournament + Red-Dot Verifier ==="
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

# Build clean desktop training mix (OS-Atlas Linux + macOS + WaveUI, SHA-256 anti-contamination verified)
TRAIN_MIX="data/train/holo4_osatlas_mix.jsonl"
if [[ ! -f "${TRAIN_MIX}" ]]; then
  echo "=== [GPU3 / DATA] Building clean OS-Atlas + WaveUI desktop mix ==="
  python3 -m train.data_builder \
    --out-jsonl "${TRAIN_MIX}" \
    --os-atlas-linux 1800 \
    --os-atlas-macos 1200 \
    --waveui 1600 \
    --seed 42
fi

echo "=== [GPU3 / STAGE 2] Zoom Write-Back (Learning from Recurrence + Compositional Harnesses) ==="
WB_TRAJS="data/train/writeback_trajs_2000.jsonl"
WB_OUT="${CKPTS}/holo4_08b_writeback_r1"
python3 -m train.zoom_writeback collect \
  --input-jsonl "${TRAIN_MIX}" \
  --out-jsonl "${WB_TRAJS}" \
  --model Hcompany/Holo-3.1-0.8B \
  --batch-size "${BS_STD}" \
  --limit 2000 --verify --seed 42

python3 -m train.zoom_writeback train \
  --trajs-jsonl "${WB_TRAJS}" \
  --out-dir "${WB_OUT}" \
  --model Hcompany/Holo-3.1-0.8B \
  --max-steps 400 --grad-accum 8 --lr 1.5e-5 --kl-beta 0.03 --surrogate-crop-prob 0.35

WB_MERGED="${WB_OUT}/merged_model"
python3 -m harness.eval_fast --model "${WB_MERGED}" --split dev_confirm --mode baseline --batch-size "${BS_STD}" --run-id devconfirm_08b_writeback_1pass
python3 -m harness.eval_fast --model "${WB_MERGED}" --split test_osworld_g --allow-test --mode baseline --batch-size "${BS_STD}" --run-id full_oswg_08b_writeback_1pass
python3 -m harness.eval_fast --model "${WB_MERGED}" --split test_osworld_g --allow-test --mode recursive_zoom_tournament --batch-size "${BS_STD}" --run-id full_oswg_08b_writeback_tournament
python3 -m harness.eval_fast --model "${WB_MERGED}" --split test_screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${BS_PRO}" --run-id sspro200_seed42_08b_writeback_1pass
python3 -m harness.eval_fast --model "${WB_MERGED}" --split test_screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_tournament --batch-size "${BS_PRO}" --run-id sspro200_seed42_08b_writeback_tournament
cp -r runs/evals/*writeback* "${DRIVE_RUNS}/"

echo "=== [GPU3 / STAGE 3] Full-Spectrum V2 OPD (GUI-SD 10:3:1 + On-Policy GKD + Hidden-State Align) ==="
OPD_OUT="${CKPTS}/holo4_08b_v2_opd_35b"
if ! python3 -m train.distill_v2_opd \
  --train-jsonl "${TRAIN_MIX}" \
  --out-dir "${OPD_OUT}" \
  --student Hcompany/Holo-3.1-0.8B \
  --teacher Hcompany/Holo4-35B-A3B \
  --on-policy-prob 0.50 --hidden-weight 0.15 --kl-mode reverse_kl --alpha-kl 0.70 \
  --lora-r 64 --lora-alpha 128 --lr 2e-5 --grad-accum 8 --epochs 1 --save-every 150; then
  echo "[GPU3] Holo4-35B-A3B 4bit fallback -> running V2 OPD with Hcompany/Holo4-27B!"
  OPD_OUT="${CKPTS}/holo4_08b_v2_opd_27b"
  python3 -m train.distill_v2_opd \
    --train-jsonl "${TRAIN_MIX}" \
    --out-dir "${OPD_OUT}" \
    --student Hcompany/Holo-3.1-0.8B \
    --teacher Hcompany/Holo4-27B \
    --on-policy-prob 0.50 --hidden-weight 0.15 --kl-mode reverse_kl --alpha-kl 0.70 \
    --lora-r 64 --lora-alpha 128 --lr 2e-5 --grad-accum 8 --epochs 1 --save-every 150
fi

OPD_MERGED="${OPD_OUT}/merged_model"
python3 -m harness.eval_fast --model "${OPD_MERGED}" --split dev_confirm --mode baseline --batch-size "${BS_STD}" --run-id devconfirm_08b_v2_opd_1pass
python3 -m harness.eval_fast --model "${OPD_MERGED}" --split test_osworld_g --allow-test --mode baseline --batch-size "${BS_STD}" --run-id full_oswg_08b_v2_opd_1pass
python3 -m harness.eval_fast --model "${OPD_MERGED}" --split test_osworld_g --allow-test --mode recursive_zoom_tournament --batch-size "${BS_STD}" --run-id full_oswg_08b_v2_opd_tournament
python3 -m harness.eval_fast --model "${OPD_MERGED}" --split test_screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${BS_PRO}" --run-id sspro200_seed42_08b_v2_opd_1pass
python3 -m harness.eval_fast --model "${OPD_MERGED}" --split test_screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_tournament --batch-size "${BS_PRO}" --run-id sspro200_seed42_08b_v2_opd_tournament
cp -r runs/evals/*v2_opd* "${DRIVE_RUNS}/"

echo "=== GPU #3 Turbo Pipeline Complete! ==="
