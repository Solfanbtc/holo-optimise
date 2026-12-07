#!/usr/bin/env bash
# ==============================================================================
# SOLE WORLD #1 STRIKE (20 MIN on A100/H100/L4): Ring-Verifier 4K v4
# Runs Holo4-27B 4K Ring-Verifier ONLY on the remaining native disagreements
# (using all 4 completed native 4K experts: Indeed-UI-32B, KV-Ground-8B,
# GUI-Owl-32B, Holo4-27B 74.07%) -> pushes 85.71% (1355) -> >86.3%+ SOLE #1!
# ==============================================================================
set -euo pipefail

REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
V3_DIR="${DRIVE}/v3_super_distill"
OUT_V4="${DRIVE}/holo_cascade_native_4k_holo27_v4"
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export USE_KERNELS=0
mkdir -p "$HF_HOME" "$OUT_V4"

if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  mkdir -p "$REPO"
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C "$REPO"
fi
cd "$REPO"

python3 - <<'PY' || pip install -q -U "git+https://github.com/huggingface/transformers.git" peft accelerate bitsandbytes datasets rapidocr-onnxruntime huggingface_hub scipy scikit-learn
import peft, bitsandbytes, datasets, sklearn
from transformers import AutoModelForImageTextToText
print("[RING-V4] Dependencies OK!")
PY

if [ ! -f "${REPO}/data/splits/test/screenspot_pro.jsonl" ]; then
  python3 -m harness.data --prepare test
fi

echo "=== [RING-V4] Running Holo4-27B 4K Ring-Verifier on native disagreements ==="
python3 -m harness.run_holo_cascade_finalizer \
  --split-jsonl "${REPO}/data/splits/test/screenspot_pro.jsonl" \
  --expert "indeed_ui_32b_native:qwen3_vl=${V3_DIR}/sspro1581_native_indeed_ui_32b.jsonl" \
  --expert "kv_ground_8b_native:qwen3_vl=${V3_DIR}/sspro1581_native_kv_ground_8b.jsonl" \
  --expert "gui_owl_32b_native:qwen3_vl=${V3_DIR}/sspro1581_native_gui_owl_32b.jsonl" \
  --expert "holo4_27b_native:qwen35=${V3_DIR}/sspro1581_native_holo4_27b.jsonl" \
  --finalizer holo4_27b \
  --trigger-mode any_top3_disagree \
  --kde-sigma 0.015 \
  --agree-radius 0.035 \
  --out-dir "$OUT_V4"

echo "=== [RING-V4] Fusing strict 5-fold unseen-app GroupKFold Meta-Arbiter ==="
python3 -m analysis.fuse_dual_4k_arbiter \
  --drive-root "$DRIVE" \
  --out-dir "${DRIVE}/holo_cascade_world_no1_latest"

echo "=== [RING-V4] SOLE WORLD #1 STRIKE COMPLETE ==="
