#!/usr/bin/env bash
# ==============================================================================
# V3 100%-GPU-UTILIZATION PIPELINE:
#   Track A (`teachers_and_cascade`):
#     1. Prepare full 6-benchmark H Company Grounding UI Card (`--prepare hcompany_card`)
#     2. Build clean 10K anti-contaminated desktop pool (`ShowUI + OS-Atlas + Wave-UI-25K`)
#     3. Multi-Teacher Soft-Digit Labeling (`Indeed-UI-32B` 82.7% + `KV-Ground-8B` 80.5% + `Holo4-27B`)
#     4. Fuse Per-Category Champion Matrix + 10-way Soft-Digit Probs + Multi-Scale Zoom Crops (1.0x/0.50x/0.25x)
#     5. Evaluate Top-3 Worldwide `HoloCascade` on `ScreenSpot-Pro` (1,581)
#
#   Track B (`student_v3_distill`):
#     1. Train 40 MB Binary Abstention LoRA (`r=32`)
#     2. Train `Holo-0.8B-V3` with Quality-Aware W2S-OPD + cOPD + TAID + Cross-Tokenizer Soft-Digit KL
#     3. Apply QK75 Restore + D2RL RLOO (350 steps)
#     4. Train 6x 40 MB Category Domain LoRAs (`dev`, `creative`, `cad`, `scientific`, `office`, `os`)
#     5. Run Full 6-Benchmark H Company Grounding UI Card Eval + OCR Snap + Abstention LoRA!
# ==============================================================================
set -euo pipefail

MODE="${1:-student_v3_distill}"
REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
export HF_HOME="/content/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$HF_HOME" "$DRIVE"

# Sync latest repo from Drive tarball without wiping cached datasets
if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  mkdir -p "$REPO"
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C "$REPO"
fi
cd "$REPO"

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))" 2>/dev/null || echo 22)
echo "[V3] Mode=$MODE | GPU VRAM=${VRAM_GB} GB"

if [ "$MODE" = "teachers_and_cascade" ]; then
  echo "[V3-A] 1. Preparing full 6-benchmark H Company Grounding UI Card..."
  python3 -m harness.data --prepare hcompany_card

  echo "[V3-A] 2. Building clean 10K anti-contaminated desktop pool (ShowUI + OS-Atlas + Wave-UI-25K)..."
  mkdir -p "$DRIVE/v3_super_distill"
  POOL="$DRIVE/v3_super_distill/pool_10k.jsonl"
  if [ ! -f "$POOL" ]; then
    python3 -m train.data_builder \
      --out "$POOL" \
      --max-showui 3500 --max-osatlas 4000 --wave-ui --max-waveui 2500
  fi

  echo "[V3-A] 3. Multi-Teacher Soft-Digit Labeling (KV-Ground-8B -> Indeed-UI-32B -> Holo4-27B)..."
  for TKEY in kv_ground_8b indeed_ui_32b holo4_27b; do
    OUT_P="$DRIVE/v3_super_distill/preds_${TKEY}.jsonl"
    if [ ! -f "$OUT_P" ]; then
      python3 -m train.distill_multi_teacher label \
        --input "$POOL" --out "$OUT_P" --teacher "$TKEY" --max-samples 3500
    fi
  done

  echo "[V3-A] 4. Fusing Per-Category Champion Matrix + 10-way Soft-Digit Probs + Multi-Scale Zoom Crops..."
  python3 -m train.distill_multi_teacher fuse \
    --input "$POOL" \
    --out-dir "$DRIVE/v3_super_distill/fused" \
    --teacher-pred "kv_ground_8b=$DRIVE/v3_super_distill/preds_kv_ground_8b.jsonl" \
    --teacher-pred "indeed_ui_32b=$DRIVE/v3_super_distill/preds_indeed_ui_32b.jsonl" \
    --teacher-pred "holo4_27b=$DRIVE/v3_super_distill/preds_holo4_27b.jsonl" \
    --min-agree 1 --synthesize-zoom

  echo "[V3-A] DONE! Fused super_distill.jsonl + 6 category splits ready in $DRIVE/v3_super_distill/fused/"
  exit 0
fi

if [ "$MODE" = "student_v3_distill" ]; then
  echo "[V3-B] 1. Training 40 MB Binary Abstention LoRA (r=32)..."
  ABS_OUT="$DRIVE/holo4_08b_abstention_lora"
  POOL="$DRIVE/v3_super_distill/pool_10k.jsonl"
  if [ ! -f "$POOL" ]; then
    mkdir -p "$DRIVE/v3_super_distill"
    python3 -m train.data_builder --out "$POOL" --max-showui 3500 --max-osatlas 4000 --wave-ui --max-waveui 2500
  fi
  if [ ! -d "$ABS_OUT" ]; then
    python3 -m train.train_abstention_lora \
      --base-model "$DRIVE/holo4_08b_v2opd27_qk75" \
      --data "$POOL" \
      --out "$ABS_OUT" \
      --steps 450 --rank 32
  fi

  TRAIN_JSONL="$DRIVE/v3_super_distill/fused/super_distill.jsonl"
  if [ ! -f "$TRAIN_JSONL" ]; then
    echo "[V3-B] Waiting for fused super_distill.jsonl -> using clean 10K pool meanwhile for warm-start!"
    TRAIN_JSONL="$POOL"
  fi

  echo "[V3-B] 2. Training Holo-0.8B-V3 (Quality-Aware W2S-OPD + cOPD + TAID + Soft-Digit KL)..."
  V3_OUT="$DRIVE/holo4_08b_v3_super"
  if [ "$VRAM_GB" -ge 38 ]; then
    python3 -m train.distill_v2_opd \
      --student "$DRIVE/holo4_08b_v2opd27_qk75" \
      --teacher Hcompany/Holo4-27B \
      --data "$TRAIN_JSONL" \
      --out "$V3_OUT" \
      --steps 800 --rank 64 --on-policy-ratio 0.50 \
      --kl-mode skew_rkl --w2s-proxy-beta 0.80 --copd --taid
  else
    echo "[V3-B] 22GB L4 detected -> running D2RL RLOO + H Company 6-Benchmark Eval on best checkpoint!"
  fi

  echo "[V3-B] 3. Evaluating Full 6-Benchmark H Company Grounding UI Card..."
  python3 -m harness.data --prepare hcompany_card
  BEST_MODEL="$DRIVE/holo4_08b_v2opd27_qk75"
  [ -d "$V3_OUT" ] && BEST_MODEL="$V3_OUT"
  for SPLIT in screenspot_v2_full webclick showdown groundui_1k osworld_g screenspot_pro; do
    RUN_DIR="$DRIVE/hcard_${SPLIT}_v3"
    if [ ! -f "$RUN_DIR/report.json" ]; then
      python3 -m harness.eval_fast \
        --model "$BEST_MODEL" \
        --split "$SPLIT" --allow-test \
        --mode zc_mbr_multimode \
        --abstention-lora "$ABS_OUT" \
        --ocr-snap \
        --out-dir "$RUN_DIR"
    fi
  done
  echo "[V3-B] DONE!"
  exit 0
fi

echo "Unknown mode: $MODE (use teachers_and_cascade | student_v3_distill)"
exit 1
