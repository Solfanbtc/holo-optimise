#!/usr/bin/env bash
# "Big Lab" Full-Stack Disruption Pipeline for A100 (40GB / 80GB):
#   Stage 1: Build expanded ~10,000-row micro-icon dataset (ShowUI + OS-Atlas Linux/macOS + WaveUI-25k,
#            strict SHA-256 anti-contamination against all test splits).
#   Stage 2: Train Breakthrough #2 — 40MB Binary Presence / Abstention LoRA (500 steps, ~15 min).
#   Stage 3: Benchmark Breakthrough #1 (zc_mbr_multimode) + Breakthrough #2 (--abstention-lora)
#            + Breakthrough #3 (--ocr-snap) on our current champion `holo4_08b_v2_opd_27b_qk75`!
#   Stage 4: Cross-tokenizer Data-Space verification of 2,500 micro-icon rows with Alibaba
#            `mPLUG/GUI-Owl-1.5-32B-Instruct` (80.3% ScreenSpot-Pro!) in 4-bit NF4.
#   Stage 5: V2 OPD Round 2 (`Holo4-27B` + Tsinghua/ByteDance `--w2s-proxy-beta 0.80` + UC Merced
#            `--copd` + Sakana `--taid` + JSON key protection 2.0) -> `QK-Restore 0.75`
#            -> GroundGUI D2RL `RLOO` 400 steps -> Full 3-benchmark suite!

set -euo pipefail

DRIVE_ROOT="/content/drive/MyDrive/holo-optimise-runs"
CKPT_ROOT="${DRIVE_ROOT}/checkpoints"
REPO="/content/Holo-optimise"
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"

mkdir -p "${DRIVE_ROOT}" "${CKPT_ROOT}" "${HF_HOME}"

if [ -f "${DRIVE_ROOT}/holo-optimise.tar.gz" ]; then
  mkdir -p "${REPO}"
  tar -xzf "${DRIVE_ROOT}/holo-optimise.tar.gz" -C "${REPO}"
fi
cd "${REPO}"

pip install -q rapidocr-onnxruntime qwen-vl-utils bitsandbytes peft accelerate || true

if [ ! -f "${REPO}/data/splits/test/osworld_g.jsonl" ] || [ ! -d "${REPO}/data/images" ]; then
  python3 -m harness.data --prepare all
fi

sync_run() {
  local rid="$1"
  if [ -d "${REPO}/runs/evals/${rid}" ]; then
    rm -rf "${DRIVE_ROOT}/${rid}"
    cp -r "${REPO}/runs/evals/${rid}" "${DRIVE_ROOT}/${rid}"
  fi
}

BS=$(python3 -c 'import torch; gb=torch.cuda.get_device_properties(0).total_memory/(1024**3) if torch.cuda.is_available() else 0; print(8 if gb >= 35 else 4)')
M_CHAMP="${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75"
BIG_DATA_DIR="${REPO}/data/train/biglab_10k"
BIG_DATA="${BIG_DATA_DIR}/train.jsonl"
ABS_DIR="${CKPT_ROOT}/holo4_08b_abstention_lora"
ABS_ADAPTER="${ABS_DIR}/abstention_lora_adapter"

echo "=== [STAGE 1] Building Expanded 10K Micro-Icon Training Mix (ShowUI + OS-Atlas + WaveUI-25k) ==="
if [ ! -f "${BIG_DATA}" ]; then
  python3 -m train.data_builder \
    --out-dir "${BIG_DATA_DIR}" \
    --max-samples 3500 \
    --os-atlas-linux 2500 \
    --os-atlas-macos 2500 \
    --wave-ui 2500 \
    --max-area-ratio 0.01 \
    --min-width 1024
fi

echo "=== [STAGE 2] Training Breakthrough #2: 40MB Hot-Swappable Binary Abstention LoRA ==="
if [ ! -d "${ABS_ADAPTER}" ]; then
  python3 -m train.train_abstention_lora \
    --train-jsonl "${BIG_DATA}" \
    --out-dir "${ABS_DIR}" \
    --base "${M_CHAMP}" \
    --max-steps 500 \
    --lr 2e-5 \
    --lora-r 32
fi

echo "=== [STAGE 3] Benchmarking Full Disruptive Inference Stack (MBR Multi-Mode + Abstention LoRA + OCR Snap) ==="
for cmd_tag in \
  "sspro200_seed42_v2opd27_biglab_stack:screenspot_pro:zc_mbr_multimode:--allow-test --limit 200 --seed 42 --ocr-snap --abstention-lora ${ABS_ADAPTER}" \
  "full_oswg_v2opd27_biglab_stack:osworld_g:recursive_zoom_reground:--allow-test --ocr-snap --abstention-lora ${ABS_ADAPTER}" \
  "full_sspro_v2opd27_biglab_stack:screenspot_pro:zc_mbr_multimode:--allow-test --ocr-snap --abstention-lora ${ABS_ADAPTER}"; do
  IFS=':' read -r rid spl md extra <<< "${cmd_tag}"
  if [ ! -f "${DRIVE_ROOT}/${rid}/report.json" ]; then
    python3 -m harness.eval_fast --model "${M_CHAMP}" --split "${spl}" --mode "${md}" --batch-size "${BS}" --run-id "${rid}" ${extra}
    sync_run "${rid}"
  fi
done

echo "=== [STAGE 4] Cross-Tokenizer Data-Space Verification with mPLUG/GUI-Owl-1.5-32B-Instruct (80.3% SS-Pro) ==="
OWL_DATA="${DRIVE_ROOT}/data/gui_owl32b_biglab_verified.jsonl"
if [ ! -f "${OWL_DATA}" ]; then
  python3 -m train.distill_gui_owl_dataspace \
    --in-jsonl "${BIG_DATA}" \
    --out-jsonl "${OWL_DATA}" \
    --teacher "mPLUG/GUI-Owl-1.5-32B-Instruct" \
    --max-samples 2500
fi

echo "=== [STAGE 5] V2 OPD Round 2: GUI-Owl-32B Data + Holo4-27B W2S-OPD + cOPD + TAID -> QK75 -> D2RL RLOO ==="
OUT_R2="${CKPT_ROOT}/holo4_08b_biglab_v2_w2s_copd"
OUT_R2_QK="${CKPT_ROOT}/holo4_08b_biglab_v2_w2s_copd_qk75"
OUT_R2_RL="${CKPT_ROOT}/holo4_08b_biglab_v2_d2rl_rloo"

if [ ! -d "${OUT_R2}/merged_model" ]; then
  python3 -m train.distill_v2_opd \
    --train-jsonl "${OWL_DATA}" \
    --out-dir "${OUT_R2}" \
    --student "${M_CHAMP}" \
    --teacher "Hcompany/Holo4-27B" \
    --kl-mode skew_rkl \
    --w2s-proxy-beta 0.80 \
    --copd --copd-weight 0.25 \
    --taid --taid-min 0.50 \
    --on-policy-prob 0.50 \
    --lora-r 64 --lora-alpha 128 \
    --lr 1.5e-5 --epochs 1 --grad-accum 8 --save-every 100
fi

if [ ! -f "${OUT_R2_QK}/model.safetensors" ]; then
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${OUT_R2}/merged_model" \
    --weights 1.0 --mode linear --qk-restore 0.75 \
    --out-dir "${OUT_R2_QK}"
fi

if [ ! -d "${OUT_R2_RL}/grpo_merged_model" ]; then
  python3 -m train.grpo \
    --model "${OUT_R2_QK}" \
    --train-jsonl "${OWL_DATA}" \
    --out-dir "${OUT_R2_RL}" \
    --advantage-mode rloo \
    --group-size 8 --max-steps 400 --lr 4e-6 --kl-beta 0.04 --zoom-crop-prob 0.50 --save-every 100
fi

echo "=== [STAGE 6] Final Full Benchmark Suite on Big-Lab Champion ==="
M_FINAL="${OUT_R2_RL}/grpo_merged_model"
for cmd_tag in \
  "devconfirm_biglab_final_1pass:dev_confirm:baseline:" \
  "full_oswg_biglab_final_1pass:osworld_g:baseline:--allow-test" \
  "full_oswg_biglab_final_stack:osworld_g:recursive_zoom_reground:--allow-test --ocr-snap --abstention-lora ${ABS_ADAPTER}" \
  "sspro200_seed42_biglab_final_1pass:screenspot_pro:baseline:--allow-test --limit 200 --seed 42" \
  "sspro200_seed42_biglab_final_stack:screenspot_pro:zc_mbr_multimode:--allow-test --limit 200 --seed 42 --ocr-snap --abstention-lora ${ABS_ADAPTER}" \
  "full_sspro_biglab_final_stack:screenspot_pro:zc_mbr_multimode:--allow-test --ocr-snap --abstention-lora ${ABS_ADAPTER}"; do
  IFS=':' read -r rid spl md extra <<< "${cmd_tag}"
  if [ ! -f "${DRIVE_ROOT}/${rid}/report.json" ]; then
    python3 -m harness.eval_fast --model "${M_FINAL}" --split "${spl}" --mode "${md}" --batch-size "${BS}" --run-id "${rid}" ${extra}
    sync_run "${rid}"
  fi
done

echo "=== BIG LAB DISRUPTION PIPELINE COMPLETE ==="
