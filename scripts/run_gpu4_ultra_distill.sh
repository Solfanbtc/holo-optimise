#!/usr/bin/env bash
# GPU #4 Ultra-Distillation & 70%+ Strike Pipeline (A100 / H100 — self-bootstrapping):
#   Stage 1 (~5 min):  H Company QK-Restore (0.75) TIES Merge + Native Self-Consistency Re-Grounding
#                      (--mode recursive_zoom_reground) on Holo4-27B (67.5% record!) & TIES-QK75
#                      -> Immediate shot at breaking 70.0%+ on ScreenSpot-Pro!
#   Stage 2 (~50 min): Ultra-Precise V2 OPD (GUI-SD 10:3:1 + True On-Policy GKD 50% + Hidden-State
#                      Cosine Alignment + Visual Spotlight) from Hcompany/Holo4-27B
#   Stage 3 (~15 min): QK-Restore (0.75) on V2 OPD + Full 3-benchmark eval (1-pass + RecZoom + ReGround)
#                      + FULL ScreenSpot-Pro (n=1,581)!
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
echo "[gpu4] Detected VRAM=${VRAM_MB} MiB -> BS_PRO=${BS_PRO}, BS_STD=${BS_STD}"

if [ ! -f data/splits/test/osworld_g.jsonl ] || [ ! -f data/splits/test/screenspot_pro.jsonl ] || [ ! -d data/images ]; then
  python3 -m harness.data --prepare all --verify
else
  python3 -m harness.data --verify
fi

VENUS="${CKPTS}/holo4_08b_from_venus2_9b/merged_model"
HOLO27="${CKPTS}/holo4_08b_from_holo4_27b/merged_model"
QK75="${CKPTS}/holo4_08b_ties_qk75"

echo "=== [GPU4 / STAGE 1] H Company QK-Restore (0.75) TIES Merge + Re-Grounding Strike ==="
if [[ -d "${VENUS}" && -d "${HOLO27}" ]]; then
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${VENUS}" "${HOLO27}" \
    --mode ties --density 0.55 --qk-restore 0.75 \
    --out-dir "${QK75}"

  python3 -m harness.eval_fast --model "${QK75}" --split dev_confirm --mode baseline --batch-size "${BS_STD}" --run-id devconfirm_holo4_ties_qk75_1pass
  python3 -m harness.eval_fast --model "${QK75}" --split osworld_g --allow-test --mode baseline --batch-size "${BS_STD}" --run-id full_oswg_holo4_ties_qk75_1pass
  python3 -m harness.eval_fast --model "${QK75}" --split osworld_g --allow-test --mode recursive_zoom_reground --batch-size "${BS_STD}" --run-id full_oswg_holo4_ties_qk75_reground
  python3 -m harness.eval_fast --model "${QK75}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_ties_qk75_1pass
  python3 -m harness.eval_fast --model "${QK75}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_ties_qk75_reczoom
  python3 -m harness.eval_fast --model "${QK75}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_reground --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_ties_qk75_reground
  cp -r runs/evals/*ties_qk75* "${DRIVE_RUNS}/"
fi

if [[ -d "${HOLO27}" ]]; then
  echo "=== [GPU4 / STAGE 1B] Testing Native Re-Grounding on 67.5% Record Holo4-27B ==="
  python3 -m harness.eval_fast --model "${HOLO27}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_reground --batch-size "${BS_PRO}" --run-id sspro200_seed42_holo4_27b_reground
  python3 -m harness.eval_fast --model "${HOLO27}" --split osworld_g --allow-test --mode recursive_zoom_reground --batch-size "${BS_STD}" --run-id full_oswg_holo4_27b_reground
  cp -r runs/evals/*holo4_27b_reground* "${DRIVE_RUNS}/"
fi

echo "=== [GPU4 / STAGE 2] Ultra-Precise V2 OPD (GUI-SD 10:3:1 + On-Policy GKD 50% + Hidden Align) ==="
TRAIN_DIR="data/train/holo4_gpu4_mix"
TRAIN_MIX="${TRAIN_DIR}/train.jsonl"
if [[ ! -f "${TRAIN_MIX}" ]]; then
  python3 -m train.data_builder \
    --out-dir "${TRAIN_DIR}" \
    --max-samples 2000 \
    --os-atlas-linux 1500 \
    --os-atlas-macos 1200
fi

OPD27_OUT="${CKPTS}/holo4_08b_v2_opd_27b"
python3 -m train.distill_v2_opd \
  --train-jsonl "${TRAIN_MIX}" \
  --out-dir "${OPD27_OUT}" \
  --student Hcompany/Holo-3.1-0.8B \
  --teacher Hcompany/Holo4-27B \
  --on-policy-prob 0.50 --hidden-weight 0.15 --kl-mode reverse_kl --alpha-kl 0.70 \
  --lora-r 64 --lora-alpha 128 --lr 1.5e-5 --grad-accum 8 --epochs 1 --save-every 150

OPD27_QK="${CKPTS}/holo4_08b_v2_opd_27b_qk75"
python3 -m train.evolve_merge \
  --base Hcompany/Holo-3.1-0.8B \
  --models "${OPD27_OUT}/merged_model" \
  --mode linear --qk-restore 0.75 \
  --out-dir "${OPD27_QK}"

echo "=== [GPU4 / STAGE 3] Full Benchmark Eval of V2 OPD 27B + QK-Restore ==="
python3 -m harness.eval_fast --model "${OPD27_QK}" --split dev_confirm --mode baseline --batch-size "${BS_STD}" --run-id devconfirm_v2opd27_qk75_1pass
python3 -m harness.eval_fast --model "${OPD27_QK}" --split osworld_g --allow-test --mode baseline --batch-size "${BS_STD}" --run-id full_oswg_v2opd27_qk75_1pass
python3 -m harness.eval_fast --model "${OPD27_QK}" --split osworld_g --allow-test --mode recursive_zoom_reground --batch-size "${BS_STD}" --run-id full_oswg_v2opd27_qk75_reground
python3 -m harness.eval_fast --model "${OPD27_QK}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${BS_PRO}" --run-id sspro200_seed42_v2opd27_qk75_1pass
python3 -m harness.eval_fast --model "${OPD27_QK}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom --batch-size "${BS_PRO}" --run-id sspro200_seed42_v2opd27_qk75_reczoom
python3 -m harness.eval_fast --model "${OPD27_QK}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom_reground --batch-size "${BS_PRO}" --run-id sspro200_seed42_v2opd27_qk75_reground
cp -r runs/evals/*v2opd27_qk75* "${DRIVE_RUNS}/"

python3 -m harness.eval_fast --model "${OPD27_QK}" --split screenspot_pro --allow-test --mode recursive_zoom_reground --batch-size "${BS_PRO}" --run-id full_sspro_v2opd27_qk75_reground
cp -r runs/evals/full_sspro_v2opd27_qk75_reground "${DRIVE_RUNS}/"

echo "=== GPU #4 Ultra-Distillation Strike Complete! ==="
