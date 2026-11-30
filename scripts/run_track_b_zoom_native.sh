#!/usr/bin/env bash
# ==============================================================================
# TRACK B (GPU #2 — L4 or A100): CREATIVE ZOOM-NATIVE + ABSTENTION + H COMPANY 6-CARD
#   1. Ensure 6 H Company benchmarks + fast 7K local-NVMe clean pool (<45s)
#   2. Train 40 MB Binary Abstention LoRA (`r=32`, 450 steps) -> eliminates blind clicks!
#   3. Synthesize Jittered 3-Scale Native Zoom Recovery Dataset (`1.0x` + `0.50x` + `0.25x`
#      with ±10% drift jitter on micro-icons `< 0.25%` screen area!) so our 0.8B becomes
#      a native zoom-recovery specialist instead of only ever seeing Pass-1 full screens!
#   4. Train `Holo-0.8B-ZoomNative` (V2 Quality-Aware OPD + cOPD + TAID on jittered crops)
#      + QK-Restore 0.75 (`holo4_08b_zoom_native_qk75`)
#   5. Evaluate Full 6-Benchmark H Company Grounding UI Card (`screenspot_v2_full`, `osworld_g`,
#      `showdown`, `groundui_1k`, `webclick`, `screenspot_pro`) with `zc_mbr_multimode + Abstention + OCR Snap`!
# ==============================================================================
set -euo pipefail

REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
CKPT_ROOT="${DRIVE}/checkpoints"
LOCAL_POOL="/content/pool_v3_b"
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
print("[Track-B] All dependencies already installed!")
PY

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))" 2>/dev/null || echo 22)
GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "unknown")
echo "[Track-B] GPU=${GPU_NAME} | VRAM=${VRAM_GB} GB"

sync_eval() {
  local rid="$1"
  if [ -d "${REPO}/runs/evals/${rid}" ]; then
    rm -rf "${DRIVE}/${rid}"
    cp -r "${REPO}/runs/evals/${rid}" "${DRIVE}/${rid}"
  fi
}

if [ ! -f "${REPO}/data/splits/test/showdown.jsonl" ] || [ ! -s "${REPO}/data/splits/test/showdown.jsonl" ] || [ ! -f "${REPO}/data/splits/test/webclick.jsonl" ]; then
  python3 -m harness.data --prepare hcompany_card
fi

if [ ! -f "${LOCAL_POOL}/train.jsonl" ]; then
  echo "[Track-B] Building fast 7K local-NVMe clean pool (OS-Atlas Linux/macOS + Wave-UI-25K)..."
  python3 -m train.data_builder \
    --out-dir "$LOCAL_POOL" \
    --max-samples 0 \
    --os-atlas-linux 2500 \
    --os-atlas-macos 2500 \
    --wave-ui 2000
fi

BASE_CHAMP="${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75"
[ ! -d "$BASE_CHAMP" ] && BASE_CHAMP="Hcompany/Holo-3.1-0.8B"

echo "[Track-B] 1. Training 40 MB Binary Abstention LoRA (r=32, 450 steps)..."
ABS_OUT="${CKPT_ROOT}/holo4_08b_abstention_lora"
if [ ! -f "${ABS_OUT}/adapter_config.json" ]; then
  python3 -m train.train_abstention_lora \
    --base "$BASE_CHAMP" \
    --train-jsonl "${LOCAL_POOL}/train.jsonl" \
    --out-dir "$ABS_OUT" \
    --max-steps 450 --lora-r 32
fi

echo "[Track-B] 2. Synthesizing Jittered 3-Scale Native Zoom Recovery Dataset (1.0x + 0.50x + 0.25x on micro-targets)..."
ZOOM_JSONL="/content/zoom_native_train.jsonl"
if [ ! -f "$ZOOM_JSONL" ]; then
  python3 - <<'PY'
import random
from pathlib import Path
from harness import data
from train.distill_gui_owl_dataspace import prioritize_micro_icons
from train.distill_multi_teacher import synthesize_zoom_crops_for_row

rows = data.load_jsonl(Path("/content/pool_v3_b/train.jsonl"))
hard = prioritize_micro_icons(rows, max_rows=1800, micro_area_thresh=0.0035)
crop_dir = Path("/content/zoom_native_crops")
rng = random.Random(42)
out = []
for r in hard:
    bx1, by1, bx2, by2 = r["bbox"]
    cx, cy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)
    r_copy = dict(r)
    r_copy["zoom_scale"] = 1.0
    out.append(r_copy)
    # ±11% jittered recovery crops at 0.50x and 0.25x so 0.8B learns to fix imperfect Pass-1 clicks!
    out.extend(synthesize_zoom_crops_for_row(r, (cx, cy), crop_dir, scales=(0.50, 0.25), jitter_frac=0.11, rng=rng))
rng.shuffle(out)
data.write_jsonl(Path("/content/zoom_native_train.jsonl"), out)
print(f"[Track-B] Built Zoom-Native recovery dataset: {len(out)} rows from {len(hard)} micro-targets!")
PY
fi

echo "[Track-B] 3. Training Holo-0.8B-ZoomNative (Self-Distillation / 9B Venus2 / 27B Holo4 depending on VRAM)..."
ZN_OUT="${CKPT_ROOT}/holo4_08b_zoom_native"
ZN_QK75="${CKPT_ROOT}/holo4_08b_zoom_native_qk75"
if [ ! -d "${ZN_OUT}/merged_model" ]; then
  TEACHER_ZN="Hcompany/Holo4-27B"
  [ "$VRAM_GB" -lt 38 ] && TEACHER_ZN="inclusionAI/UI-Venus-2-9B"
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  python3 -m train.distill_v2_opd \
    --student "$BASE_CHAMP" \
    --teacher "$TEACHER_ZN" \
    --train-jsonl "$ZOOM_JSONL" \
    --out-dir "$ZN_OUT" \
    --lora-r 64 --on-policy-prob 0.50 \
    --kl-mode skew_rkl --w2s-proxy-beta 0.80 --copd --taid --epochs 1
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
fi
if [ -d "${ZN_OUT}/merged_model" ] && [ ! -d "$ZN_QK75" ]; then
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${ZN_OUT}/merged_model" \
    --out-dir "$ZN_QK75" \
    --qk-restore 0.75
fi

EVAL_MODEL="$BASE_CHAMP"
[ -d "$ZN_QK75" ] && EVAL_MODEL="$ZN_QK75"

echo "[Track-B] 4. Evaluating Full 6-Benchmark H Company Grounding UI Card ($EVAL_MODEL + Abstention + OCR Snap)!"
for SPLIT in screenspot_v2_full osworld_g showdown groundui_1k webclick screenspot_pro; do
  RID="hcard_${SPLIT}_zoom_native_abs_ocr"
  if [ ! -f "${DRIVE}/${RID}/report.json" ]; then
    python3 -m harness.eval_fast \
      --model "$EVAL_MODEL" \
      --split "$SPLIT" --allow-test \
      --mode zc_mbr_multimode \
      --batch-size 4 \
      --abstention-lora "$ABS_OUT" \
      --ocr-snap \
      --run-id "$RID"
    sync_eval "$RID"
  fi
done
echo "[Track-B] DONE!"
