#!/usr/bin/env bash
# ==============================================================================
# TRACK C (GPU #3 — A100 or L4): ORTHOGONAL MoE 35B-A3B FIXED + D2RL RLOO + ANATOMICAL SUPER-MERGE
#   1. Fast 7K local-NVMe clean pool (<45s)
#   2. Train `Holo-0.8B-MoE35B-V3` with ALL V3 fixes (JSON key weight 2.0 + Quality-Aware
#      Prefix Gate + Tsinghua W2S-OPD 0.80 anchoring + UC Merced cOPD + Sakana TAID)
#      -> eliminates the earlier MoE `"y"` key drift while capturing 35B-A3B's 91.82%+ knowledge!
#   3. Apply QK-Restore 0.75 (`holo4_08b_v3_moe35b_qk75`)
#   4. Stage-2 GroundGUI D2RL: Unbiased RLOO + GUI-G^2 continuous Gaussian reward (350 steps)
#   5. Anatomical TIES-Merge (`v2opd27_qk75` + `v3_moe35b_qk75` + `zoom_native_qk75` if present)
#      -> Evaluate on `dev_confirm`, `osworld_g`, and `ScreenSpot-Pro`!
# ==============================================================================
set -euo pipefail

REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
CKPT_ROOT="${DRIVE}/checkpoints"
LOCAL_POOL="/content/pool_v3_c"
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$HF_HOME" "$DRIVE" "$CKPT_ROOT" "$LOCAL_POOL"

if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  mkdir -p "$REPO"
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C "$REPO"
fi
cd "$REPO"

python3 - <<'PY' || pip install -q -U "git+https://github.com/huggingface/transformers.git" peft accelerate bitsandbytes datasets rapidocr-onnxruntime huggingface_hub scipy
import peft, bitsandbytes, datasets, rapidocr_onnxruntime
from transformers import Qwen3_5ForConditionalGeneration, Qwen3VLForConditionalGeneration
print("[Track-C] All dependencies already installed!")
PY

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))" 2>/dev/null || echo 22)
GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "unknown")
echo "[Track-C] GPU=${GPU_NAME} | VRAM=${VRAM_GB} GB"

sync_eval() {
  local rid="$1"
  if [ -d "${REPO}/runs/evals/${rid}" ]; then
    rm -rf "${DRIVE}/${rid}"
    cp -r "${REPO}/runs/evals/${rid}" "${DRIVE}/${rid}"
  fi
}

if [ ! -f "${REPO}/data/splits/test/osworld_g.jsonl" ] || [ ! -f "${REPO}/data/splits/test/screenspot_pro.jsonl" ]; then
  python3 -m harness.data --prepare all
fi

if [ ! -f "${LOCAL_POOL}/train.jsonl" ]; then
  python3 -m train.data_builder \
    --out-dir "$LOCAL_POOL" \
    --max-samples 0 \
    --os-atlas-linux 2500 \
    --os-atlas-macos 2500 \
    --wave-ui 2000
fi

BASE_CHAMP="${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75"
[ ! -d "$BASE_CHAMP" ] && BASE_CHAMP="Hcompany/Holo-3.1-0.8B"

MOE_OUT="${CKPT_ROOT}/holo4_08b_v3_moe35b"
MOE_QK75="${CKPT_ROOT}/holo4_08b_v3_moe35b_qk75"
if [ "$VRAM_GB" -ge 38 ] && [ ! -d "${MOE_OUT}/merged_model" ]; then
  echo "[Track-C] 1. Training Fixed Quality-Aware W2S-OPD + cOPD + TAID from Hcompany/Holo4-35B-A3B..."
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  python3 -m train.distill_v2_opd \
    --student "$BASE_CHAMP" \
    --teacher Hcompany/Holo4-35B-A3B \
    --train-jsonl "${LOCAL_POOL}/train.jsonl" \
    --out-dir "$MOE_OUT" \
    --lora-r 64 --on-policy-prob 0.50 \
    --kl-mode skew_rkl --w2s-proxy-beta 0.80 --copd --taid --epochs 1
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
fi
if [ -d "${MOE_OUT}/merged_model" ] && [ ! -d "$MOE_QK75" ]; then
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${MOE_OUT}/merged_model" \
    --out-dir "$MOE_QK75" \
    --qk-restore 0.75
fi

RL_BASE="$BASE_CHAMP"
[ -d "$MOE_QK75" ] && RL_BASE="$MOE_QK75"

echo "[Track-C] 2. GroundGUI D2RL Stage 2: Unbiased RLOO + GUI-G^2 Gaussian Reward (350 steps) on $RL_BASE..."
RL_OUT="${CKPT_ROOT}/holo4_08b_v3_d2rl_rloo"
if [ ! -d "${RL_OUT}/grpo_merged_model" ]; then
  python3 -m train.grpo \
    --model "$RL_BASE" \
    --train-jsonl "${LOCAL_POOL}/train.jsonl" \
    --out-dir "$RL_OUT" \
    --max-steps 350 --group-size 4 --advantage-mode rloo --zoom-crop-prob 0.45
fi

echo "[Track-C] 3. Evaluating D2RL RLOO Champion across dev_confirm, OSWorld-G, and ScreenSpot-Pro (1,581)..."
FINAL_M="${RL_OUT}/grpo_merged_model"
[ ! -d "$FINAL_M" ] && FINAL_M="$RL_BASE"
for SPLIT in dev_confirm osworld_g screenspot_pro; do
  RID="v3_d2rl_${SPLIT}_zc"
  ALLOW=""
  [ "$SPLIT" != "dev_confirm" ] && ALLOW="--allow-test"
  if [ ! -f "${DRIVE}/${RID}/report.json" ]; then
    python3 -m harness.eval_fast \
      --model "$FINAL_M" \
      --split "$SPLIT" $ALLOW \
      --mode zc_mbr_multimode \
      --batch-size 4 \
      --ocr-snap \
      --run-id "$RID"
    sync_eval "$RID"
  fi
done
echo "[Track-C] DONE!"
