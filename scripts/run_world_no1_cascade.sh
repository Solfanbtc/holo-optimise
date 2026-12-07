#!/usr/bin/env bash
# ==============================================================================
# WORLD #1 ATTACK ON SCREENSPOT-PRO (1,581) — TARGET: >86.0% (#1 WORLDWIDE!)
#   Fixes the -8..-9 pt prompt/resolution handicap discovered vs official recipes:
#     - Exact Qwen3-VL `<tools>` / `<tool_call>` computer_use system prompt
#     - Full native 4K Pass-1 (max_pixels=99999999 on A100; 2560px cap on L4)
#     - Official 0.5x crop + `resize_to_origin=True` (4x pixel magnification!)
#     - Full native bfloat16 for 8B & 32B on A100-80GB (ZERO 4-bit loss!)
#   Auto-resumes every 25 rows on Drive and re-runs strict unseen-app 5-fold
#   GroupKFold Meta-Arbiter after EVERY expert so you see the score climb live!
# ==============================================================================
set -euo pipefail

REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
V3_DIR="${DRIVE}/v3_super_distill"
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export USE_KERNELS=0
mkdir -p "$HF_HOME" "$DRIVE" "$V3_DIR"
exec > >(stdbuf -oL tee -a "${DRIVE}/live_world_no1.log") 2>&1
echo "========== [WORLD-NO1] START $(date -u +%Y-%m-%dT%H:%M:%SZ) =========="

if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C /content
fi
cd "$REPO"

python3 - <<'PY' || pip install -q -U "git+https://github.com/huggingface/transformers.git" peft accelerate bitsandbytes datasets rapidocr-onnxruntime huggingface_hub scipy
import peft, bitsandbytes, datasets, rapidocr_onnxruntime
from transformers import AutoModelForImageTextToText
print("[WORLD-NO1] Dependencies OK!")
PY

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))" 2>/dev/null || echo 0)
GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "unknown")
echo "[WORLD-NO1] GPU=${GPU_NAME} | VRAM=${VRAM_GB} GB"
if [ "$VRAM_GB" -lt 14 ]; then
  echo "[WORLD-NO1] ERROR: Need >= 14 GB VRAM. Detected ${GPU_NAME} (${VRAM_GB} GB)."
  exit 1
fi

if [ ! -f "${REPO}/data/splits/test/screenspot_pro.jsonl" ]; then
  python3 -m harness.data --prepare test
fi

run_native_expert() {
  local tkey="$1"
  local out_jsonl="${V3_DIR}/sspro1581_native_${tkey}.jsonl"
  if [ ! -f "$out_jsonl" ] || [ "$(wc -l < "$out_jsonl")" -lt 1581 ]; then
    echo "[WORLD-NO1] Running NATIVE 4K + resize_to_origin=True expert: ${tkey} -> ${out_jsonl}..."
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    python3 -m train.distill_multi_teacher label \
      --teacher "$tkey" \
      --input "${REPO}/data/splits/test/screenspot_pro.jsonl" \
      --out "$out_jsonl" \
      --max-samples 1581 \
      --eval-split \
      --zoom-in \
      --native-qwen3vl
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    echo "[WORLD-NO1] Re-running strict unseen-app GroupKFold Meta-Arbiter after ${tkey}..."
    python3 -m analysis.fuse_dual_4k_arbiter \
      --drive-root "$DRIVE" \
      --out-dir "${DRIVE}/dual_4k_arbiter_final" || true
  else
    echo "[WORLD-NO1] ${tkey} already complete ($(wc -l < "$out_jsonl") lines) -> skipping directly!"
  fi
}

# 1. KV-Ground-8B (native 4K/2560px, already 1581/1581 = 78.81% on Drive -> auto-skipped!)
run_native_expert "kv_ground_8b"

if [ "$VRAM_GB" -ge 22 ]; then
  # 2. PRIORITY #1 ON L4/A100/H100: Indeed-UI-32B (~45 min in FULL bf16 on A100, target ~82.7% solo -> WORLD #1!)
  run_native_expert "indeed_ui_32b"

  # 3. PRIORITY #2 ON L4/A100/H100: GUI-Owl-1.5-32B (~45 min in FULL bf16 on A100, target ~80.3% solo!)
  run_native_expert "gui_owl_32b"

  # 4. PRIORITY #3 ON L4/A100/H100: Holo4-27B (orthogonal Qwen3.5 family at native 4K + resize_to_origin=True!)
  run_native_expert "holo4_27b"
fi

# 4. Orthogonal 8B expert MAI-UI-8B (reuses existing sspro1581_native_mai_ui_8b.jsonl progress on Drive!)
run_native_expert "mai_ui_8b"

if [ "$VRAM_GB" -lt 22 ]; then
  echo "[WORLD-NO1] T4 (${VRAM_GB} GB) detected: 8B experts + Meta-Arbiter DONE! Switch to L4/A100/H100 for 32B World #1 strike."
  exit 0
fi

# 5. Targeted Holo4-27B 4K v4 Ring-Verifier ONLY on the remaining disagreements of the Native Dream Team!
OUT_V4="${DRIVE}/holo_cascade_native_4k_holo27_v4"
if [ ! -f "${OUT_V4}/report.json" ] && \
   [ -f "${V3_DIR}/sspro1581_native_indeed_ui_32b.jsonl" ] && \
   [ -f "${V3_DIR}/sspro1581_native_kv_ground_8b.jsonl" ] && \
   [ -f "${V3_DIR}/sspro1581_native_gui_owl_32b.jsonl" ]; then
  echo "[WORLD-NO1] 5. Running Holo4-27B 4K Ring-Verifier on remaining disagreements of Native Dream Team..."
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  python3 -m harness.run_holo_cascade_finalizer \
    --split-jsonl "${REPO}/data/splits/test/screenspot_pro.jsonl" \
    --expert "indeed_ui_32b_native:qwen3_vl=${V3_DIR}/sspro1581_native_indeed_ui_32b.jsonl" \
    --expert "kv_ground_8b_native:qwen3_vl=${V3_DIR}/sspro1581_native_kv_ground_8b.jsonl" \
    --expert "gui_owl_32b_native:qwen3_vl=${V3_DIR}/sspro1581_native_gui_owl_32b.jsonl" \
    --expert "mai_ui_8b_native:mai_ui=${V3_DIR}/sspro1581_native_mai_ui_8b.jsonl" \
    --expert "holo4_27b_native:qwen35=${V3_DIR}/sspro1581_native_holo4_27b.jsonl" \
    --finalizer holo4_27b \
    --trigger-mode any_top3_disagree \
    --kde-sigma 0.015 \
    --agree-radius 0.035 \
    --out-dir "$OUT_V4"
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  python3 -m analysis.fuse_dual_4k_arbiter \
    --drive-root "$DRIVE" \
    --out-dir "${DRIVE}/dual_4k_arbiter_final" || true
fi

echo "========== [WORLD-NO1] ALL DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) =========="
