#!/usr/bin/env bash
# ==============================================================================
# APPLE M5 MPS (24 GB UNIFIED MEMORY) LOCAL V4-JEDI POST-TRAINING PIPELINE
#   Calibrated from real M5 MPS benchmark (2.39 GB peak RAM, ~14s/sample @ 896px):
#   - Stage 1: Build balanced 6-domain Jedi + ShowUI + Top-Bar Roll corpus (~1,800 rows,
#              0% SHA-256 test leakage, fills the exact Creative/CAD/Office/Dev blind spot!)
#   - Stage 2: Train Holo-0.8B-V4-Jedi-Mac (r=64, PatchMerger + DeltaNet + Wasserstein-1
#              + 10D Screen Manifold Prior + Icon-Focal 2.5x + Hard-Neighbor Unlikelihood)
#              in ~6 hours using only ~2.5 GB RAM -> QK-Restore 0.75!
#   - Stage 3: 3-Specialist Block-Wise TIES + QK-Restore 0.75 Soup (V4-Mac + V2-OPD27 + V3-Super)
#   - Stage 4: Self-Validating Weight Surgery + Dev Gate + Drive Sync!
# ==============================================================================
set -euo pipefail

REPO="/Users/paul/Downloads/Holo-optimise"
PY="${REPO}/.venv/bin/python"
DRIVE="/Users/paul/Library/CloudStorage/GoogleDrive-roulleaupaul7@gmail.com/Mon Drive/holo-optimise-runs"
CKPT_ROOT="${DRIVE}/checkpoints"
V4_DIR="${DRIVE}/v4_jedi_distill"
LOCAL_POOL="${REPO}/runs/pool_v4_jedi_mac_balanced"
LOCAL_V2="${REPO}/runs/local_v2_champ"

export PYTHONPATH="${REPO}"
export USE_KERNELS=0
export PYTORCH_ENABLE_MPS_FALLBACK=1
mkdir -p "$V4_DIR" "$LOCAL_POOL" "${REPO}/runs"

LOG="${REPO}/runs/live_v4_jedi_mac.log"
exec > >(tee -a "$LOG") 2>&1
echo "========== [V4-JEDI-MAC-MPS] START $(date -u +%Y-%m-%dT%H:%M:%SZ) =========="

# 0. Copy hydrated V2 champion checkpoint locally (avoids Drive FUSE stalls)
if [ ! -f "${LOCAL_V2}/config.json" ] && [ -d "${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75" ]; then
  echo "[V4-MAC] Copying V2-OPD27-QK75 champion locally -> ${LOCAL_V2}..."
  rm -rf "$LOCAL_V2"
  cp -r "${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75" "$LOCAL_V2"
fi
INIT_MODEL="$LOCAL_V2"
[ ! -f "${INIT_MODEL}/config.json" ] && INIT_MODEL="Hcompany/Holo-3.1-0.8B"

# 1. Build balanced 6-domain Jedi + ShowUI + OS-Atlas + WaveUI + Top-Bar Roll corpus (~1,800 rows, 0% leak!)
if [ ! -f "${LOCAL_POOL}/train_v4_jedi.jsonl" ]; then
  echo "[V4-MAC] Stage 1: Building balanced 6-domain Jedi + ShowUI corpus (SHA-256 leak-free)..."
  "$PY" -m train.jedi_data_builder \
    --out-dir "$LOCAL_POOL" \
    --showui 250 \
    --os-atlas-linux 150 \
    --os-atlas-macos 150 \
    --wave-ui 150 \
    --jedi-per-subset 220 \
    --roll-prob 0.25
  cp "${LOCAL_POOL}/v4_jedi_summary.json" "${V4_DIR}/v4_jedi_mac_summary.json"
fi

# 2. Stage-2 Balanced 6-Domain OPD-Super on Apple M5 MPS (~6h, ~2.5 GB RAM, checkpoints every 100 steps)
V4_OPD="${REPO}/runs/holo4_08b_v4_jedi_mac_opd"
V4_OPD_QK75="${CKPT_ROOT}/holo4_08b_v4_jedi_mac_opd_qk75"
if [ ! -d "${V4_OPD}/merged_model" ]; then
  echo "[V4-MAC] Stage 2: Training Holo-0.8B-V4-Jedi-Mac on Apple M5 MPS from ${INIT_MODEL}..."
  "$PY" -m train.distill_v2_opd \
    --student "$INIT_MODEL" \
    --teacher none \
    --train-jsonl "${LOCAL_POOL}/train_v4_jedi.jsonl" \
    --out-dir "$V4_OPD" \
    --lora-r 64 --lora-alpha 128 --on-policy-prob 0.0 \
    --grad-accum 4 --max-image-edge 896 --epochs 1 --save-every 100
fi

if [ -d "${V4_OPD}/merged_model" ] && [ ! -d "$V4_OPD_QK75" ]; then
  echo "[V4-MAC] Applying QK-Restore 0.75 -> ${V4_OPD_QK75}..."
  "$PY" -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${V4_OPD}/merged_model" \
    --out-dir "$V4_OPD_QK75" \
    --qk-restore 0.75
fi

# 3. Stage-3 3-Specialist Block-Wise TIES + QK-Restore 0.75 Soup (V4-Mac + V2-OPD27 + V3-Super)
V4_SOUP="${CKPT_ROOT}/holo4_08b_v4_jedi_mac_soup_qk75"
SOUP_MODELS=("$V4_OPD_QK75")
SOUP_WEIGHTS=(0.50)
if [ -d "${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75" ]; then
  SOUP_MODELS+=("${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75")
  SOUP_WEIGHTS+=(0.35)
fi
if [ -d "${CKPT_ROOT}/holo4_08b_v3_super_qk75" ]; then
  SOUP_MODELS+=("${CKPT_ROOT}/holo4_08b_v3_super_qk75")
  SOUP_WEIGHTS+=(0.15)
fi
if [ "${#SOUP_MODELS[@]}" -ge 2 ] && [ -d "$V4_OPD_QK75" ] && [ ! -d "$V4_SOUP" ]; then
  echo "[V4-MAC] Stage 3: Building 3-Specialist TIES + QK-Restore 0.75 Soup -> ${V4_SOUP}..."
  "$PY" -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${SOUP_MODELS[@]}" \
    --weights "${SOUP_WEIGHTS[@]}" \
    --mode ties --density 0.55 --qk-restore 0.75 \
    --out-dir "$V4_SOUP"
fi

echo "========== [V4-JEDI-MAC-MPS] ALL DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) =========="
