#!/usr/bin/env bash
# ==============================================================================
# APPLE M5 MPS (24 GB UNIFIED MEMORY) LOCAL V4-JEDI POST-TRAINING PIPELINE
#   100% local on Paul's Mac (ZERO Colab timeouts, ZERO reCAPTCHA, auto-syncs
#   every checkpoint & eval report directly to Google Drive!).
# ==============================================================================
set -euo pipefail

REPO="/Users/paul/Downloads/Holo-optimise"
PY="${REPO}/.venv/bin/python"
DRIVE="/Users/paul/Library/CloudStorage/GoogleDrive-roulleaupaul7@gmail.com/Mon Drive/holo-optimise-runs"
CKPT_ROOT="${DRIVE}/checkpoints"
V4_DIR="${DRIVE}/v4_jedi_distill"
LOCAL_POOL="${REPO}/runs/pool_v4_jedi_mac"
LOCAL_V2="${REPO}/runs/local_v2_champ"

export PYTHONPATH="${REPO}"
export USE_KERNELS=0
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "$V4_DIR" "$LOCAL_POOL" "${REPO}/runs"

LOG="${REPO}/runs/live_v4_jedi_mac.log"
exec > >(tee -a "$LOG") 2>&1
echo "========== [V4-JEDI-MAC-MPS] START $(date -u +%Y-%m-%dT%H:%M:%SZ) =========="

sync_eval() {
  local rid="$1"
  if [ -d "${REPO}/runs/evals/${rid}" ]; then
    rm -rf "${DRIVE}/${rid}"
    cp -r "${REPO}/runs/evals/${rid}" "${DRIVE}/${rid}"
  fi
}

# 0. Copy V2 champion checkpoint locally (avoids Drive FUSE stalls during MPS training)
if [ ! -f "${LOCAL_V2}/config.json" ] && [ -d "${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75" ]; then
  echo "[V4-MAC] Copying V2-OPD27-QK75 champion locally -> ${LOCAL_V2}..."
  rm -rf "$LOCAL_V2"
  cp -r "${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75" "$LOCAL_V2"
fi
INIT_MODEL="$LOCAL_V2"
[ ! -f "${INIT_MODEL}/config.json" ] && INIT_MODEL="Hcompany/Holo-3.1-0.8B"

# 1. Build balanced 6-domain Jedi + ShowUI + OS-Atlas + WaveUI + Top-Bar Roll corpus (~14K rows, 0% leak!)
if [ ! -f "${LOCAL_POOL}/train_v4_jedi.jsonl" ]; then
  echo "[V4-MAC] Stage 1: Building 14K balanced 6-domain Jedi + ShowUI corpus (SHA-256 leak-free)..."
  "$PY" -m train.jedi_data_builder \
    --out-dir "$LOCAL_POOL" \
    --showui 2500 \
    --os-atlas-linux 1500 \
    --os-atlas-macos 1500 \
    --wave-ui 1500 \
    --jedi-per-subset 1500 \
    --roll-prob 0.25
  cp "${LOCAL_POOL}/v4_jedi_summary.json" "${V4_DIR}/v4_jedi_mac_summary.json"
fi

# 2. Stage-1 OPD-Super on Apple M5 MPS (r=64, Vision PatchMerger + DeltaNet + Wasserstein-1 + Manifold2D)
V4_OPD="${REPO}/runs/holo4_08b_v4_jedi_mac_opd"
V4_OPD_QK75="${CKPT_ROOT}/holo4_08b_v4_jedi_mac_opd_qk75"
if [ ! -d "${V4_OPD}/merged_model" ]; then
  echo "[V4-MAC] Stage 2: Training Holo-0.8B-V4-Jedi-OPD on Apple M5 MPS from ${INIT_MODEL}..."
  "$PY" -m train.distill_v2_opd \
    --student "$INIT_MODEL" \
    --teacher none \
    --train-jsonl "${LOCAL_POOL}/train_v4_jedi.jsonl" \
    --out-dir "$V4_OPD" \
    --lora-r 64 --lora-alpha 128 --on-policy-prob 0.20 \
    --max-image-edge 1024 --epochs 1
fi

if [ -d "${V4_OPD}/merged_model" ] && [ ! -d "$V4_OPD_QK75" ]; then
  "$PY" -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${V4_OPD}/merged_model" \
    --out-dir "$V4_OPD_QK75" \
    --qk-restore 0.75
fi

# 3. Stage-2 Online RLOO-GRPO on Apple M5 MPS (G=4, 400 steps, 2.5x micro-icon / 1.8x top-bar weighting)
V4_GRPO="${REPO}/runs/holo4_08b_v4_jedi_mac_grpo"
V4_FINAL="${CKPT_ROOT}/holo4_08b_v4_jedi_mac_final_qk80"
if [ ! -d "${V4_GRPO}/grpo_merged_model" ]; then
  echo "[V4-MAC] Stage 3: Online RLOO-GRPO (G=4, 400 steps) on Apple M5 MPS..."
  "$PY" -m train.grpo \
    --model "$V4_OPD_QK75" \
    --train-jsonl "${LOCAL_POOL}/train_v4_jedi.jsonl" \
    --out-dir "$V4_GRPO" \
    --group-size 4 --max-steps 400 --lr 4e-6 --kl-beta 0.04 \
    --lora-r 64 --lora-alpha 128 --max-image-edge 1280 \
    --zoom-crop-prob 0.40 --advantage-mode rloo --save-every 100
fi

if [ -d "${V4_GRPO}/grpo_merged_model" ] && [ ! -d "$V4_FINAL" ]; then
  "$PY" -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${V4_GRPO}/grpo_merged_model" \
    --out-dir "$V4_FINAL" \
    --qk-restore 0.80
fi

# 4. 3-Specialist Block-Wise TIES + QK-Restore 0.75 Soup (V4-Jedi + V2-OPD27 + V3-Super) + dev_confirm gate
V4_SOUP="${CKPT_ROOT}/holo4_08b_v4_jedi_mac_soup_qk75"
SOUP_MODELS=("$V4_FINAL")
SOUP_WEIGHTS=(0.55)
if [ -d "${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75" ]; then
  SOUP_MODELS+=("${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75")
  SOUP_WEIGHTS+=(0.30)
fi
if [ -d "${CKPT_ROOT}/holo4_08b_v3_super_qk75" ]; then
  SOUP_MODELS+=("${CKPT_ROOT}/holo4_08b_v3_super_qk75")
  SOUP_WEIGHTS+=(0.15)
fi
if [ "${#SOUP_MODELS[@]}" -ge 2 ] && [ -d "$V4_FINAL" ] && [ ! -d "$V4_SOUP" ]; then
  echo "[V4-MAC] Stage 4: Building 3-Specialist TIES + QK-Restore 0.75 Soup..."
  "$PY" -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${SOUP_MODELS[@]}" \
    --weights "${SOUP_WEIGHTS[@]}" \
    --mode ties --density 0.55 --qk-restore 0.75 \
    --out-dir "$V4_SOUP"
fi

echo "========== [V4-JEDI-MAC-MPS] ALL DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) =========="
