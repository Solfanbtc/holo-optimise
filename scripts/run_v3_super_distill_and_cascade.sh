#!/usr/bin/env bash
# ==============================================================================
# V3 100%-GPU-UTILIZATION PIPELINE (Verified CLI flags + Colab bootstrap)
#   Track A (`teachers_and_cascade` on A100 #1):
#     1. Prepare full 6-benchmark H Company Grounding UI Card (`--prepare hcompany_card`)
#     2. Build clean 10K anti-contaminated desktop pool (`ShowUI + OS-Atlas + Wave-UI-25K`)
#     3. Multi-Teacher Soft-Digit Labeling (`KV-Ground-8B` 80.5% -> `Indeed-UI-32B` 82.7% -> `Holo4-27B`)
#     4. Fuse Per-Category Champion Matrix + 10-way Soft-Digit Probs + Multi-Scale Zoom Crops (1.0x/0.50x/0.25x)
#     5. Evaluate `KV-Ground-8B` & `Indeed-UI-32B` on `ScreenSpot-Pro` (`1,581`) for Top-3 Worldwide `HoloCascade`!
#
#   Track B (`student_v3_distill` on A100 #2):
#     1. Build/reuse clean 10K anti-contaminated desktop pool
#     2. Train 40 MB Binary Abstention LoRA (`r=32`, 450 steps)
#     3. Train `Holo-0.8B-V3` (`Quality-Aware W2S-OPD + cOPD + TAID + Cross-Tokenizer Soft-Digit KL`)
#        + QK-Restore 0.75 (`holo4_08b_v3_super_qk75`)
#     4. Run Full 6-Benchmark H Company Grounding UI Card Eval (`zc_mbr_multimode + Abstention LoRA + OCR Snap`)
# ==============================================================================
set -euo pipefail

MODE="${1:-student_v3_distill}"
REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
CKPT_ROOT="${DRIVE}/checkpoints"
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$HF_HOME" "$DRIVE" "$CKPT_ROOT" "$DRIVE/v3_super_distill"

# Sync latest repo from Drive tarball without wiping cached datasets
if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  mkdir -p "$REPO"
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C "$REPO"
fi
cd "$REPO"

# Fast idempotent dependency bootstrap for fresh Colab A100 runtimes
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

ensure_pool() {
  local pool_dir="$DRIVE/v3_super_distill/pool_10k"
  if [ ! -f "$pool_dir/train.jsonl" ]; then
    echo "[V3] Building clean 10K anti-contaminated pool (ShowUI + OS-Atlas Linux/macOS + Wave-UI-25K)..."
    python3 -m train.data_builder \
      --out-dir "$pool_dir" \
      --max-samples 3500 \
      --os-atlas-linux 2000 \
      --os-atlas-macos 2000 \
      --wave-ui 2500
  fi
}

BASE_CHAMP="${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75"
if [ ! -d "$BASE_CHAMP" ]; then
  BASE_CHAMP="Hcompany/Holo-3.1-0.8B"
fi

if [ "$MODE" = "teachers_and_cascade" ]; then
  echo "[V3-A] 1. Preparing full 6-benchmark H Company Grounding UI Card..."
  python3 -m harness.data --prepare hcompany_card

  echo "[V3-A] 2. Ensuring clean 10K pool..."
  ensure_pool
  POOL="$DRIVE/v3_super_distill/pool_10k/train.jsonl"

  echo "[V3-A] 3. Multi-Teacher Soft-Digit Labeling across ALL top open-weight leaderboard families!"
  TEACHERS=(kv_ground_8b indeed_ui_32b holo4_27b gui_owl_32b ui_venus_15_30b mai_ui_8b)
  for TKEY in "${TEACHERS[@]}"; do
    OUT_P="$DRIVE/v3_super_distill/preds_${TKEY}.jsonl"
    if [ ! -f "$OUT_P" ]; then
      python3 -m train.distill_multi_teacher label \
        --input "$POOL" --out "$OUT_P" --teacher "$TKEY" --max-samples 3000 || echo "[V3-A] WARN: $TKEY skipped"
    fi
  done

  echo "[V3-A] 4. Fusing Per-Category Champion Matrix + 10-way Soft-Digit Probs + Multi-Scale Zoom Crops..."
  FUSE_ARGS=()
  for TKEY in "${TEACHERS[@]}"; do
    OUT_P="$DRIVE/v3_super_distill/preds_${TKEY}.jsonl"
    [ -f "$OUT_P" ] && FUSE_ARGS+=(--teacher-pred "${TKEY}=${OUT_P}")
  done
  python3 -m train.distill_multi_teacher fuse \
    --input "$POOL" \
    --out-dir "$DRIVE/v3_super_distill/fused" \
    "${FUSE_ARGS[@]}" \
    --min-agree 1 --synthesize-zoom

  echo "[V3-A] 5. Labeling ScreenSpot-Pro (1,581) across Top-3 Cascade Experts (KV-Ground-8B + Indeed-UI-32B + Holo4-27B + GUI-Owl-32B)!"
  SSPRO_JSONL="${REPO}/data/splits/test/screenspot_pro.jsonl"
  for TKEY in kv_ground_8b indeed_ui_32b holo4_27b gui_owl_32b; do
    OUT_SS="$DRIVE/v3_super_distill/sspro1581_${TKEY}.jsonl"
    if [ ! -f "$OUT_SS" ]; then
      python3 -m train.distill_multi_teacher label \
        --input "$SSPRO_JSONL" --out "$OUT_SS" --teacher "$TKEY" --max-samples 1600 || echo "[V3-A] WARN: SSPro $TKEY skipped"
    fi
  done

  echo "[V3-A] DONE! Fused super_distill.jsonl + Top-3 Cascade predictions saved on Drive!"
  exit 0
fi

if [ "$MODE" = "student_v3_distill" ]; then
  echo "[V3-B] 1. Preparing full 6-benchmark H Company Grounding UI Card & clean 10K pool..."
  python3 -m harness.data --prepare hcompany_card
  ensure_pool
  POOL="$DRIVE/v3_super_distill/pool_10k/train.jsonl"

  echo "[V3-B] 2. Training 40 MB Binary Abstention LoRA (r=32, 450 steps)..."
  ABS_OUT="${CKPT_ROOT}/holo4_08b_abstention_lora"
  if [ ! -f "${ABS_OUT}/adapter_config.json" ]; then
    python3 -m train.train_abstention_lora \
      --base "$BASE_CHAMP" \
      --train-jsonl "$POOL" \
      --out-dir "$ABS_OUT" \
      --max-steps 450 --lora-r 32
  fi

  # Immediately benchmark current champion + Abstention LoRA + OCR Snap on H Company 6-Benchmark Card
  echo "[V3-B] 3. Running Baseline V2+Abstention+OCR 6-Benchmark H Company Card..."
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

  # Pick fused Multi-Teacher Soft-Digit + Zoom Trajectories if Track A already finished it, else clean 10K pool
  TRAIN_JSONL="$DRIVE/v3_super_distill/fused/super_distill.jsonl"
  if [ ! -f "$TRAIN_JSONL" ]; then
    echo "[V3-B] Fused super_distill.jsonl not ready yet -> launching Quality-Aware W2S-OPD + cOPD + TAID on clean 10K pool!"
    TRAIN_JSONL="$POOL"
  fi

  echo "[V3-B] 4. Training Holo-0.8B-V3 (Quality-Aware W2S-OPD + cOPD + TAID + Soft-Digit KL)..."
  V3_OUT="${CKPT_ROOT}/holo4_08b_v3_super"
  V3_QK75="${CKPT_ROOT}/holo4_08b_v3_super_qk75"
  if [ "$VRAM_GB" -ge 38 ] && [ ! -d "${V3_OUT}/merged_model" ]; then
    python3 -m train.distill_v2_opd \
      --student "$BASE_CHAMP" \
      --teacher Hcompany/Holo4-27B \
      --train-jsonl "$TRAIN_JSONL" \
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
    echo "[V3-B] 5. Training 6x 40 MB Per-Category Domain LoRAs (Holo-0.8B-MoA) if by_category splits exist..."
    CAT_DIR="$DRIVE/v3_super_distill/fused/by_category"
    if [ -d "$CAT_DIR" ]; then
      for CAT in dev creative cad scientific office os; do
        CAT_JSONL="${CAT_DIR}/${CAT}.jsonl"
        CAT_OUT="${CKPT_ROOT}/holo4_08b_domain_lora_${CAT}"
        if [ -s "$CAT_JSONL" ] && [ ! -d "${CAT_OUT}/merged_model" ] && [ "$VRAM_GB" -ge 38 ]; then
          python3 -m train.distill_v2_opd \
            --student "$V3_QK75" \
            --teacher Hcompany/Holo4-27B \
            --train-jsonl "$CAT_JSONL" \
            --out-dir "$CAT_OUT" \
            --lora-r 32 --on-policy-prob 0.40 \
            --kl-mode skew_rkl --w2s-proxy-beta 0.80 --copd --epochs 1 || echo "[V3-B] WARN: domain $CAT skipped"
        fi
      done
    fi

    echo "[V3-B] 6. Evaluating Holo-0.8B-V3-QK75 on Full 6-Benchmark H Company Card!"
    for SPLIT in screenspot_v2_full osworld_g showdown groundui_1k webclick screenspot_pro; do
      RID="hcard_${SPLIT}_v3_super_qk75"
      if [ ! -f "${DRIVE}/${RID}/report.json" ]; then
        python3 -m harness.eval_fast \
          --model "$V3_QK75" \
          --split "$SPLIT" --allow-test \
          --mode zc_mbr_multimode \
          --batch-size 4 \
          --abstention-lora "$ABS_OUT" \
          --ocr-snap \
          --run-id "$RID"
        sync_eval "$RID"
      fi
    done
  fi
  echo "[V3-B] DONE!"
  exit 0
fi

echo "Unknown mode: $MODE (use teachers_and_cascade | student_v3_distill)"
exit 1
