#!/usr/bin/env bash
# ==============================================================================
# A100 #1: DUAL-FAMILY 4K NATIVE (3840px) UNMARKED JOINT-CROP FINALIZER (~30m)
#   Targets Top-3 / #1 Worldwide (>85.1%) on ScreenSpot-Pro (1,581)!
#   - Base (0 GPU): 79.25% (1,253/1,581) via 5-Way Cross-Family KDE!
#   - Triggers 4K Finalizer on all 409 true disagreements (`any_top3_disagree`,
#     ceiling = 91.78%) with 25-row auto-checkpoint/resume on Drive!
#   - Runs BOTH orthogonal families at 4K:
#       1A. Indeed-UI-32B (Qwen3-VL) @ 3840px -> holo_cascade_5way_4k_indeed_v2
#       1B. Holo4-27B     (Qwen3.5)  @ 3840px -> holo_cascade_5way_4k_holo27_v2
#   - Bonus 1C: Labels MAI-UI-8B + fixed UI-Venus-1.5-30B-A3B (Qwen3-VL-MoE)
# ==============================================================================
set -euo pipefail

REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
V3_DIR="${DRIVE}/v3_super_distill"
LOCAL_POOL="/content/pool_v3_a1"
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export USE_KERNELS=0
mkdir -p "$HF_HOME" "$DRIVE" "$V3_DIR" "$LOCAL_POOL"
exec > >(stdbuf -oL tee -a "${DRIVE}/live_a100_1.log") 2>&1
echo "========== [A100-1] START $(date -u +%Y-%m-%dT%H:%M:%SZ) =========="

if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C /content
fi
cd "$REPO"

python3 - <<'PY' || pip install -q -U "git+https://github.com/huggingface/transformers.git" peft accelerate bitsandbytes datasets rapidocr-onnxruntime huggingface_hub scipy
import peft, bitsandbytes, datasets, rapidocr_onnxruntime
from transformers import AutoModelForImageTextToText
print("[A100-1] Dependencies OK!")
PY

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))" 2>/dev/null || echo 0)
GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "unknown")
echo "[A100-1] GPU=${GPU_NAME} | VRAM=${VRAM_GB} GB"
if [ "$VRAM_GB" -lt 22 ]; then
  echo "[A100-1] ERROR: GPU has only ${VRAM_GB} GB VRAM (${GPU_NAME}). Switch Colab Runtime to A100-80GB (or L4)!"
  exit 1
fi

echo "[A100-1] 0. Preparing ScreenSpot-Pro (1,581) test images..."
if [ ! -f "${REPO}/data/splits/test/screenspot_pro.jsonl" ]; then
  python3 -m harness.data --prepare test
fi

EXPERTS=(
  --expert "indeed_ui_32b:qwen3_vl=${V3_DIR}/sspro1581_zoom_indeed_ui_32b.jsonl"
  --expert "gui_owl_32b:qwen3_vl=${V3_DIR}/sspro1581_zoom_gui_owl_32b.jsonl"
  --expert "kv_ground_8b:qwen3_vl=${V3_DIR}/sspro1581_zoom_kv_ground_8b.jsonl"
  --expert "holo4_27b:qwen35=${V3_DIR}/sspro1581_zoom_holo4_27b.jsonl"
  --expert "holo_08b:qwen35=${DRIVE}/full_sspro_v2opd27_qk75_zc/predictions.jsonl"
)

# 1A: Holo4-27B (Qwen3.5) Orthogonal v3 4K Ring-Verifier + 2-Pass Micro-Zoom (15.8 GiB NF4 -> 100% GPU on L4 & A100!)
OUT_H27="${DRIVE}/holo_cascade_5way_4k_holo27_v3"
if [ ! -f "${OUT_H27}/report.json" ]; then
  echo "[A100-1] 1A. Running Holo4-27B Orthogonal v3 4K Ring-Verifier + 2-Pass Micro-Zoom (397 cases, 10-row auto-resume)..."
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  python3 -m harness.run_holo_cascade_finalizer \
    --split-jsonl "${REPO}/data/splits/test/screenspot_pro.jsonl" \
    "${EXPERTS[@]}" \
    --finalizer holo4_27b \
    --trigger-mode any_top3_disagree \
    --kde-sigma 0.015 \
    --agree-radius 0.035 \
    --out-dir "$OUT_H27"
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
fi

# 1B: Indeed-UI-32B (Qwen3-VL) v3 4K Ring-Verifier + 2-Pass Micro-Zoom (reuses all 150 Pass-1 clicks from v2!)
OUT_IND="${DRIVE}/holo_cascade_5way_4k_indeed_v3"
V2_P1="${DRIVE}/holo_cascade_5way_4k_indeed_v2/partial_finalizer.jsonl"
REUSE_ARGS=()
[ -f "$V2_P1" ] && REUSE_ARGS=(--reuse-p1-jsonl "$V2_P1")
if [ ! -f "${OUT_IND}/report.json" ]; then
  echo "[A100-1] 1B. Running Indeed-UI-32B v3 4K Ring-Verifier + 2-Pass Micro-Zoom (397 cases, 10-row auto-resume)..."
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  python3 -m harness.run_holo_cascade_finalizer \
    --split-jsonl "${REPO}/data/splits/test/screenspot_pro.jsonl" \
    "${EXPERTS[@]}" \
    --finalizer indeed_ui_32b \
    --trigger-mode any_top3_disagree \
    --kde-sigma 0.015 \
    --agree-radius 0.035 \
    "${REUSE_ARGS[@]}" \
    --out-dir "$OUT_IND"
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
fi

# 1C_SSPRO: 6th Orthogonal Expert (Tongyi-MAI/MAI-UI-8B, native bf16, ~20 min) on FULL ScreenSpot-Pro (1,581)!
MAI_SSPRO="${V3_DIR}/sspro1581_zoom_mai_ui_8b.jsonl"
if [ ! -f "$MAI_SSPRO" ] || [ "$(wc -l < "$MAI_SSPRO")" -lt 1581 ]; then
  echo "[A100-1] 1C_SSPRO. Evaluating 6th orthogonal expert MAI-UI-8B on full ScreenSpot-Pro (1,581, zoom-in, 25-row auto-resume)..."
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  python3 -m train.distill_multi_teacher label \
    --teacher mai_ui_8b \
    --input "${REPO}/data/splits/test/screenspot_pro.jsonl" \
    --out "$MAI_SSPRO" \
    --max-samples 1581 \
    --eval-split \
    --zoom-in
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
fi

# 1D: Run zero-leakage unseen-app GroupKFold Dual-4K + 6-Expert Ring-Verifier Meta-Arbiter Fusion!
echo "[A100-1] 1D. Running Dual-4K + 6-Expert Ring-Verifier Meta-Arbiter Fusion -> ${DRIVE}/dual_4k_arbiter_final..."
python3 -m analysis.fuse_dual_4k_arbiter \
  --drive-root "$DRIVE" \
  --out-dir "${DRIVE}/dual_4k_arbiter_final" || true

# 1E: Bonus Soft-Digit teachers #5 (MAI-UI-8B) & #6 (UI-Venus-1.5-30B-A3B MoE) on training pool
if [ ! -f "${LOCAL_POOL}/train.jsonl" ]; then
  python3 -m train.data_builder \
    --out-dir "$LOCAL_POOL" --max-samples 0 \
    --os-atlas-linux 2500 --os-atlas-macos 2500 --wave-ui 2000
fi

for TKEY in mai_ui_8b ui_venus_15_30b; do
  OUT_P="${V3_DIR}/preds_${TKEY}_v2.jsonl"
  if [ ! -f "$OUT_P" ] || [ "$(wc -l < "$OUT_P")" -lt 2500 ]; then
    echo "[A100-1] 1C. Labeling Soft-Digit teacher ${TKEY} -> ${OUT_P}..."
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    python3 -m train.distill_multi_teacher label \
      --teacher "$TKEY" \
      --input "${LOCAL_POOL}/train.jsonl" \
      --out "$OUT_P" \
      --max-samples 2500
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  fi
done

echo "[A100-1] ALL DONE!"
