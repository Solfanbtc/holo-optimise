#!/usr/bin/env bash
# GPU #3 Turbo Pipeline (A100-80GB — self-bootstrapping from Drive tarball):
#   Stage 1 (~4 min):  Anatomical Block-Wise TIES Merge (Holo4-27B + UI-Venus-2-9B) +
#                      Forensic A/B proof (DeltaNet fix + Multi-Crop Tournament + Red-Dot Verifier)
#   Stage 2 (~25 min): Zoom Write-Back (Learning from Recurrence + Compositional Harnesses)
#                      on top of Anatomical TIES -> 1-pass & tournament evals!
#   Stage 3 (~50 min): Full-Spectrum V2 OPD (GUI-SD 10:3:1 + True On-Policy GKD + Hidden-State Align)
#                      Teacher #3 Hcompany/Holo4-35B-A3B MoE (auto-fallback Holo4-27B)
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_XET_HIGH_PERFORMANCE=1
nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q --upgrade transformers accelerate peft bitsandbytes datasets pillow huggingface_hub hf_transfer flash-linear-attention

mkdir -p /content/holo-optimise
tar -xzf /content/drive/MyDrive/holo-optimise-runs/holo-optimise.tar.gz -C /content/holo-optimise
cd /content/holo-optimise
find /content/holo-optimise -name '._*' -delete 2>/dev/null || true
export PYTHONPATH=/content/holo-optimise

DRIVE_RUNS="/content/drive/MyDrive/holo-optimise-runs"
CKPTS="${DRIVE_RUNS}/checkpoints"

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${VRAM_MB:-15000}" -ge 35000 ]; then
  BS_PRO=8; BS_STD=12
elif [ "${VRAM_MB:-15000}" -ge 20000 ]; then
  BS_PRO=4; BS_STD=8
else
  BS_PRO=2; BS_STD=4
fi
echo "[gpu3] Detected VRAM=${VRAM_MB} MiB -> BS_PRO=${BS_PRO}, BS_STD=${BS_STD}"

if [ ! -f data/splits/test/osworld_g.jsonl ] || [ ! -f data/splits/test/screenspot_pro.jsonl ] || [ ! -d data/images ]; then
  echo "[gpu3] Preparing benchmark datasets (ScreenSpot-v2, OSWorld-G, ScreenSpot-Pro)..."
  python3 -m harness.data --prepare all --verify
else
  python3 -m harness.data --verify
fi

# Build Anatomical Block-Wise TIES Merge from BOTH distilled super-teachers on Drive!
VENUS="${CKPTS}/holo4_08b_from_venus2_9b/merged_model"
HOLO27="${CKPTS}/holo4_08b_from_holo4_27b/merged_model"
TIES_OUT="${CKPTS}/holo4_08b_ties_v1"
START_MODEL="Hcompany/Holo-3.1-0.8B"
if [[ -d "${VENUS}" && -d "${HOLO27}" ]]; then
  echo "=== [GPU3 / STAGE 0] Anatomical Block-Wise TIES Merge (UI-Venus-2-9B + Holo4-27B) ==="
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${VENUS}" "${HOLO27}" \
    --mode ties --density 0.55 \
    --out-dir "${TIES_OUT}"
  START_MODEL="${TIES_OUT}"
fi

echo "=== [GPU3 / STAGE 1] Forensic DeltaNet Fix + Multi-Crop Tournament + Red-Dot Verifier ==="
python3 -m harness.eval_fast \
  --model Hcompany/Holo-3.1-0.8B \
  --split osworld_g --allow-test \
  --mode recursive_zoom_tournament \
  --batch-size "${BS_STD}" \
  --run-id full_oswg_08b_tournament
cp -r runs/evals/full_oswg_08b_tournament "${DRIVE_RUNS}/"

python3 -m harness.eval_fast \
  --model Hcompany/Holo-3.1-0.8B \
  --split screenspot_pro --allow-test \
  --limit 200 --seed 42 \
  --mode recursive_zoom_tournament \
  --batch-size "${BS_PRO}" \
  --run-id sspro200_seed42_08b_tournament
cp -r runs/evals/sspro200_seed42_08b_tournament "${DRIVE_RUNS}/"

if [[ "${START_MODEL}" != "Hcompany/Holo-3.1-0.8B" ]]; then
  echo "=== [GPU3 / STAGE 1B] Evaluating Anatomical TIES (Holo4-27B + UI-Venus-2-9B) ==="
  python3 -m harness.eval_fast --model "${START_MODEL}" --split dev_confirm --mode baseline --batch-size "${BS_STD}" --run-id devconfirm_holo4_ties_1pass
  python3 -m harness.eval_fast --model "${START_MODEL}" --split osworld_g --allow-test --mode baseline --batch-size "${BS_STD}" --run-id full_oswg_holo4_ties_1pass
  python3 -m harness.eval_fast --model "${START_MODEL}" --split osworld_g --allow-test --mode recursive_zoom_tournament --batch-size "${BS_STD}" --run-id full_oswg_holo4_ties_tournament
  python3 -m harness.eval_fast --model "${START_MODEL}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_ties_1pass
  python3 -m harness.eval_fast --model "${START_MODEL}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_tournament --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_ties_tournament
  cp -r runs/evals/*holo4_ties* "${DRIVE_RUNS}/"
fi

# Build clean desktop training mix (ShowUI + OS-Atlas Linux + macOS + dev_search replay, SHA-256 verified)
TRAIN_DIR="data/train/holo4_gpu3_mix"
TRAIN_MIX="${TRAIN_DIR}/train.jsonl"
if [[ ! -f "${TRAIN_MIX}" ]]; then
  echo "=== [GPU3 / DATA] Building clean OS-Atlas + ShowUI desktop mix ==="
  python3 -m train.data_builder \
    --out-dir "${TRAIN_DIR}" \
    --max-samples 2000 \
    --os-atlas-linux 1500 \
    --os-atlas-macos 1200
fi

echo "=== [GPU3 / STAGE 2] Zoom Write-Back (Learning from Recurrence + Compositional Harnesses) ==="
WB_TRAJS="${TRAIN_DIR}/writeback_trajs_2000.jsonl"
WB_OUT="${CKPTS}/holo4_08b_writeback_r1"
python3 -m train.zoom_writeback collect \
  --input-jsonl "${TRAIN_MIX}" \
  --out-jsonl "${WB_TRAJS}" \
  --model "${START_MODEL}" \
  --batch-size "${BS_STD}" \
  --limit 2000 --verify --seed 42

python3 -m train.zoom_writeback train \
  --trajs-jsonl "${WB_TRAJS}" \
  --out-dir "${WB_OUT}" \
  --model "${START_MODEL}" \
  --max-steps 400 --grad-accum 8 --lr 1.2e-5 --kl-beta 0.03 --surrogate-crop-prob 0.35

WB_MERGED="${WB_OUT}/merged_model"
python3 -m harness.eval_fast --model "${WB_MERGED}" --split dev_confirm --mode baseline --batch-size "${BS_STD}" --run-id devconfirm_08b_writeback_1pass
python3 -m harness.eval_fast --model "${WB_MERGED}" --split osworld_g --allow-test --mode baseline --batch-size "${BS_STD}" --run-id full_oswg_08b_writeback_1pass
python3 -m harness.eval_fast --model "${WB_MERGED}" --split osworld_g --allow-test --mode recursive_zoom_tournament --batch-size "${BS_STD}" --run-id full_oswg_08b_writeback_tournament
python3 -m harness.eval_fast --model "${WB_MERGED}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${BS_PRO}" --run-id sspro200_seed42_08b_writeback_1pass
python3 -m harness.eval_fast --model "${WB_MERGED}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_tournament --batch-size "${BS_PRO}" --run-id sspro200_seed42_08b_writeback_tournament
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
python3 -m harness.eval_fast --model "${OPD_MERGED}" --split osworld_g --allow-test --mode baseline --batch-size "${BS_STD}" --run-id full_oswg_08b_v2_opd_1pass
python3 -m harness.eval_fast --model "${OPD_MERGED}" --split osworld_g --allow-test --mode recursive_zoom_tournament --batch-size "${BS_STD}" --run-id full_oswg_08b_v2_opd_tournament
python3 -m harness.eval_fast --model "${OPD_MERGED}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${BS_PRO}" --run-id sspro200_seed42_08b_v2_opd_1pass
python3 -m harness.eval_fast --model "${OPD_MERGED}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_tournament --batch-size "${BS_PRO}" --run-id sspro200_seed42_08b_v2_opd_tournament
cp -r runs/evals/*v2_opd* "${DRIVE_RUNS}/"

echo "=== GPU #3 Turbo Pipeline Complete! ==="
