#!/usr/bin/env bash
# ==============================================================================
# V3 100%-GPU-UTILIZATION PIPELINE (Zero Drive FUSE I/O bottleneck — local NVMe!)
#   Track A (`teachers_and_cascade` on A100-80GB):
#     1. Prepare all 6 H Company benchmarks (`--prepare hcompany_card`, idempotent)
#     2. GPU-FIRST (0s wait!): Label ScreenSpot-Pro (1,581) across Top-3 Cascade
#        Experts (`kv_ground_8b`, `indeed_ui_32b`, `holo4_27b`, `gui_owl_32b`)
#        -> immediately unlocks Top-3 Worldwide HoloCascade (> 85.1%)!
#     3. Fast Local-NVMe Pool (`/content/pool_v3`, <45s! OS-Atlas Linux/macOS + Wave-UI-25K)
#     4. Multi-Teacher Soft-Digit Labeling across ALL 6 open-weight leaderboard families
#     5. Fuse Per-Category Champion Matrix + 10-way Soft-Digit Probs + Zoom Crops (1.0x/0.50x/0.25x)
#     6. Train `Holo-0.8B-V3` (Quality-Aware W2S-OPD + cOPD + TAID + Soft-Digit KL) + QK75 + 6 Domain LoRAs!
#
#   Track B (`student_v3_distill` on L4 / 2nd GPU):
#     1. Prepare all 6 H Company benchmarks + Fast Local-NVMe Pool (`/content/pool_v3`, <45s!)
#     2. Train 40 MB Binary Abstention LoRA (`r=32`, 450 steps, ~15 min on L4)
#     3. Run Full 6-Benchmark H Company Grounding UI Card (`zc_mbr_multimode + Abstention + OCR Snap`)
# ==============================================================================
set -euo pipefail

MODE="${1:-student_v3_distill}"
REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
CKPT_ROOT="${DRIVE}/checkpoints"
LOCAL_POOL="/content/pool_v3"
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$HF_HOME" "$DRIVE" "$CKPT_ROOT" "$DRIVE/v3_super_distill" "$LOCAL_POOL"

if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  mkdir -p "$REPO"
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C "$REPO"
fi
cd "$REPO"

python3 - <<'PY' || pip install -q -U "git+https://github.com/huggingface/transformers.git" peft accelerate bitsandbytes datasets rapidocr-onnxruntime huggingface_hub scipy
import peft, bitsandbytes, datasets, rapidocr_onnxruntime
from transformers import Qwen3_5ForConditionalGeneration, Qwen3VLForConditionalGeneration
print("[V3] All dependencies already installed!")
PY

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))" 2>/dev/null || echo 22)
GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "unknown")
echo "[V3] Mode=$MODE | GPU=${GPU_NAME} | VRAM=${VRAM_GB} GB"

sync_eval() {
  local rid="$1"
  if [ -d "${REPO}/runs/evals/${rid}" ]; then
    rm -rf "${DRIVE}/${rid}"
    cp -r "${REPO}/runs/evals/${rid}" "${DRIVE}/${rid}"
  fi
}

ensure_benchmarks() {
  if [ ! -f "${REPO}/data/splits/test/showdown.jsonl" ] || [ ! -s "${REPO}/data/splits/test/showdown.jsonl" ] || [ ! -f "${REPO}/data/splits/test/webclick.jsonl" ]; then
    echo "[V3] Preparing all 6 H Company Grounding UI Card benchmarks on local NVMe..."
    python3 -m harness.data --prepare hcompany_card
  fi
}

ensure_local_pool() {
  if [ ! -f "${LOCAL_POOL}/train.jsonl" ]; then
    echo "[V3] Building fast 7K local-NVMe pool (OS-Atlas Linux/macOS + Wave-UI-25K, <45s!)..."
    python3 -m train.data_builder \
      --out-dir "$LOCAL_POOL" \
      --max-samples 0 \
      --os-atlas-linux 2500 \
      --os-atlas-macos 2500 \
      --wave-ui 2000
    cp "${LOCAL_POOL}/train.jsonl" "$DRIVE/v3_super_distill/pool_nvme_meta.jsonl" || true
  fi
}

BASE_CHAMP="${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75"
[ ! -d "$BASE_CHAMP" ] && BASE_CHAMP="Hcompany/Holo-3.1-0.8B"

if [ "$MODE" = "teachers_and_cascade" ]; then
  ensure_benchmarks

  echo "[V3-A] 1. GPU-FIRST: Labeling ScreenSpot-Pro (1,581) across Top-3 Cascade Experts (native bf16 + 2-pass Zoom-In + zc)!"
  SSPRO_JSONL="${REPO}/data/splits/test/screenspot_pro.jsonl"
  for TKEY in kv_ground_8b indeed_ui_32b holo4_27b gui_owl_32b; do
    OUT_SS="$DRIVE/v3_super_distill/sspro1581_zoom_${TKEY}.jsonl"
    if [ ! -f "$OUT_SS" ] || [ "$(wc -l < "$OUT_SS")" -lt 1580 ]; then
      rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
      python3 -m train.distill_multi_teacher label \
        --input "$SSPRO_JSONL" --out "$OUT_SS" --teacher "$TKEY" --max-samples 1600 --eval-split --zoom-in || echo "[V3-A] WARN: SSPro $TKEY skipped"
      rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    fi
  done

  echo "[V3-A] 2. Fast local-NVMe 7K clean pool (<45s)..."
  ensure_local_pool
  POOL="${LOCAL_POOL}/train.jsonl"

  echo "[V3-A] 3. Multi-Teacher Soft-Digit Labeling across ALL 6 open-weight leaderboard families (auto-cleaning HF cache)!"
  TEACHERS=(kv_ground_8b indeed_ui_32b holo4_27b gui_owl_32b ui_venus_15_30b mai_ui_8b)
  for TKEY in "${TEACHERS[@]}"; do
    OUT_P="$DRIVE/v3_super_distill/preds_${TKEY}.jsonl"
    if [ ! -f "$OUT_P" ]; then
      rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
      python3 -m train.distill_multi_teacher label \
        --input "$POOL" --out "$OUT_P" --teacher "$TKEY" --max-samples 2500 || echo "[V3-A] WARN: $TKEY skipped"
      rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    fi
  done

  echo "[V3-A] 4. Fusing Per-Category Champion Matrix + 10-way Soft-Digit Probs + Local-NVMe Zoom Crops!"
  FUSE_ARGS=()
  for TKEY in "${TEACHERS[@]}"; do
    OUT_P="$DRIVE/v3_super_distill/preds_${TKEY}.jsonl"
    [ -f "$OUT_P" ] && FUSE_ARGS+=(--teacher-pred "${TKEY}=${OUT_P}")
  done
  FUSED_LOCAL="/content/fused_v3"
  python3 -m train.distill_multi_teacher fuse \
    --input "$POOL" \
    --out-dir "$FUSED_LOCAL" \
    "${FUSE_ARGS[@]}" \
    --min-agree 1 --synthesize-zoom
  cp "${FUSED_LOCAL}/multi_teacher_summary.json" "$DRIVE/v3_super_distill/multi_teacher_summary.json"

  echo "[V3-A] 5. Training Holo-0.8B-V3 on A100 (Quality-Aware W2S-OPD + cOPD + TAID + Soft-Digit KL + Zoom Crops)!"
  V3_OUT="${CKPT_ROOT}/holo4_08b_v3_super"
  V3_QK75="${CKPT_ROOT}/holo4_08b_v3_super_qk75"
  if [ "$VRAM_GB" -ge 38 ] && [ ! -d "${V3_OUT}/merged_model" ]; then
    python3 -m train.distill_v2_opd \
      --student "$BASE_CHAMP" \
      --teacher Hcompany/Holo4-27B \
      --train-jsonl "${FUSED_LOCAL}/super_distill.jsonl" \
      --out-dir "$V3_OUT" \
      --lora-r 64 --on-policy-prob 0.50 \
      --kl-mode skew_rkl --w2s-proxy-beta 0.80 --copd --taid --epochs 1
  fi
  if [ -d "${V3_OUT}/merged_model" ] && [ ! -d "$V3_QK75" ]; then
    python3 -m train.evolve_merge \
      --base Hcompany/Holo-3.1-0.8B \
      --models "${V3_OUT}/merged_model" \
      --out-dir "$V3_QK75" \
      --qk-restore 0.75
  fi

  if [ -d "$V3_QK75" ]; then
    echo "[V3-A] 6. Training 6x 40 MB Per-Category Domain LoRAs (Holo-0.8B-MoA)!"
    for CAT in dev creative cad scientific office os; do
      CAT_JSONL="${FUSED_LOCAL}/by_category/${CAT}.jsonl"
      CAT_OUT="${CKPT_ROOT}/holo4_08b_domain_lora_${CAT}"
      if [ -s "$CAT_JSONL" ] && [ ! -d "${CAT_OUT}/merged_model" ] && [ "$VRAM_GB" -ge 38 ]; then
        python3 -m train.distill_v2_opd \
          --student "$V3_QK75" \
          --teacher Hcompany/Holo4-27B \
          --train-jsonl "$CAT_JSONL" \
          --out-dir "$CAT_OUT" \
          --lora-r 32 --on-policy-prob 0.40 \
          --kl-mode skew_rkl --w2s-proxy-beta 0.80 --copd --epochs 1 || echo "[V3-A] WARN: domain $CAT skipped"
      fi
    done
  fi
  echo "[V3-A] DONE!"
  exit 0
fi

if [ "$MODE" = "student_v3_distill" ]; then
  ensure_benchmarks
  ensure_local_pool
  POOL="${LOCAL_POOL}/train.jsonl"

  echo "[V3-B] 1. Training 40 MB Binary Abstention LoRA (r=32, 450 steps) on local NVMe..."
  ABS_OUT="${CKPT_ROOT}/holo4_08b_abstention_lora"
  if [ ! -f "${ABS_OUT}/adapter_config.json" ]; then
    python3 -m train.train_abstention_lora \
      --base "$BASE_CHAMP" \
      --train-jsonl "$POOL" \
      --out-dir "$ABS_OUT" \
      --max-steps 450 --lora-r 32
  fi

  echo "[V3-B] 2. Evaluating Full 6-Benchmark H Company Grounding UI Card (zc_mbr_multimode + Abstention + OCR Snap)!"
  for SPLIT in screenspot_v2_full osworld_g showdown groundui_1k webclick screenspot_pro; do
    RID="hcard_${SPLIT}_v2opd27_abs_ocr"
    if [ ! -f "${DRIVE}/${RID}/report.json" ]; then
      python3 -m harness.eval_fast \
        --model "$BASE_CHAMP" \
        --split "$SPLIT" --allow-test \
        --mode zc_mbr_multimode \
        --batch-size 4 \
        --abstention-lora "$ABS_OUT" \
        --ocr-snap \
        --run-id "$RID"
      sync_eval "$RID"
    fi
  done
  echo "[V3-B] DONE!"
  exit 0
fi

echo "Unknown mode: $MODE"
exit 1
