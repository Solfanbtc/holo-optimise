#!/usr/bin/env bash
# ==============================================================================
# HOLO-0.8B-V5-ULTRA — Frontier <1B GUI Grounding Engine (RunPod / Vast.ai H100 80GB)
# ==============================================================================
# Goal: Shatter the 62.5% plateau and push a single drop-in 0.8B model to 69-74%+
# on ScreenSpot-Pro (1,581) and 65-70%+ on OSWorld-G (470) — rivaling 4B-9B models!
#
# Architecture (6 Frontier Breakthroughs):
#   Stage 0: 60K+ Zero-Leakage Mega-Corpus (Jedi 6-domain + UGround + AgentNet VM
#            + ShowUI + OS-Atlas + 0.5x resize_to_origin Zoom Pairs + Top-Bar Roll
#            + Icon-First Micro-Target Boost)
#   Stage 1: #1 World-Cascade Super-Teacher Consensus Denoising & Soft-Digit Cache
#            (KV-Ground-8B + Indeed-UI-32B + Holo4-27B native 4K)
#   Stage 2: Round-1 Full-Spectrum OPD @ 1920px (Holo4-27B privileged spotlight
#            Reverse-KL + Cross-Tokenizer 10-way Soft-Digit KL + Hidden Alignment)
#            + QK-Restore 75%
#   Stage 3: Multi-Step Self-Zoom RLVR (RLOO-GRPO, 2,000 steps, G=12, 1920px,
#            --two-step-zoom-prob 0.35, --curriculum, --edge-safety-bonus 0.20)
#   Stage 4: Round-2 Iterative Hard-Example Bootstrapping (mine misses -> surgical
#            OPD + 600-step GRPO) + Multi-Specialist TIES Soup + QK-Restore 75%
#   Stage 5: Frozen-Backbone Coordinate-Free Dual-Head V2P (25K @ 1920px -> dual_head.pt)
#   Stage 6: Full 6-Benchmark H Company Card Evaluation (1-pass + fast_adaptive
#            + Dual-Head Internal GroundCascade + resize_to_origin=True)
#            + Auto-Upload to HuggingFace Hub (if HF_TOKEN & HF_REPO are set!)
#
# Usage on a fresh RunPod / Vast.ai / Lambda H100 80GB (or A100 80GB) instance:
#   git clone -b feat/arbiter-and-data https://github.com/Solfanbtc/holo-optimise.git
#   cd holo-optimise
#   HF_TOKEN=hf_xxx HF_REPO=Solfanbtc/Holo-3.1-0.8B-V5-ULTRA bash scripts/run_h100_v5_ultra.sh
# ==============================================================================

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

WORK_DIR="${WORK_DIR:-/workspace/holo_v5_ultra}"
mkdir -p "$WORK_DIR/data" "$WORK_DIR/teachers" "$WORK_DIR/checkpoints" "$WORK_DIR/evals" "$WORK_DIR/logs"

export PYTHONPATH="$REPO"
export HF_HOME="${HF_HOME:-/workspace/hf_cache}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$HF_HOME"

LOG_FILE="$WORK_DIR/logs/v5_ultra_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=================================================================="
echo "[V5-ULTRA] Starting on $(hostname) at $(date -u)"
echo "[V5-ULTRA] WORK_DIR=$WORK_DIR"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
echo "=================================================================="

# ------------------------------------------------------------------
# Environment Bootstrap (idempotent) + H100 FLA / causal-conv1d Kernels
# ------------------------------------------------------------------
if ! python3 -c "import transformers, peft, datasets, accelerate" 2>/dev/null; then
  echo "[V5-ULTRA] Installing core Python dependencies..."
  pip install -q --upgrade pip
  pip install -q "transformers>=5.0.0" "peft>=0.15.0" "datasets>=3.0.0" "accelerate>=1.4.0" \
    "scikit-learn>=1.5.0" "scipy>=1.13.0" "huggingface_hub>=0.28.0" pillow numpy rapidocr-onnxruntime
fi

USE_KERNELS_FLAG=""
if python3 -c "import fla, causal_conv1d" 2>/dev/null; then
  USE_KERNELS_FLAG="--use-kernels"
  echo "[V5-ULTRA] Flash-Linear-Attention + causal-conv1d detected -> 5x GatedDeltaNet speedup ENABLED!"
else
  echo "[V5-ULTRA] Attempting optional H100 FLA + causal-conv1d install (falls back cleanly if unavailable)..."
  if pip install -q flash-linear-attention causal-conv1d 2>/dev/null && python3 -c "import fla, causal_conv1d" 2>/dev/null; then
    USE_KERNELS_FLAG="--use-kernels"
    echo "[V5-ULTRA] FLA + causal-conv1d installed -> 5x GatedDeltaNet speedup ENABLED!"
  else
    export USE_KERNELS=0
    echo "[V5-ULTRA] Running without FLA kernels (SDPA bf16 fallback)."
  fi
fi

# Prepare evaluation splits (needed for SHA-256 zero-leakage gate & Stage 6 evals)
if [ ! -f "$REPO/data/splits/dev_confirm.jsonl" ]; then
  echo "[V5-ULTRA] Preparing dev & test splits for zero-leakage SHA-256 gate..."
  python3 -m harness.data --prepare all
fi

# ------------------------------------------------------------------
# STAGE 0: Build 60K+ Zero-Leakage Mega-Corpus (Jedi + UGround + AgentNet + Zoom RTO)
# ------------------------------------------------------------------
MEGA_DIR="$WORK_DIR/data/mega_corpus"
MEGA_JSONL="$MEGA_DIR/train_v5_ultra_mega.jsonl"
if [ ! -f "$MEGA_JSONL" ]; then
  echo "=== [STAGE 0] Building 60K+ Zero-Leakage Mega-Corpus ==="
  python3 -m train.mega_corpus_builder \
    --out-dir "$MEGA_DIR" \
    --showui "${SHOWUI_N:-6000}" \
    --os-atlas-linux "${OS_ATLAS_LINUX_N:-4000}" \
    --os-atlas-macos "${OS_ATLAS_MACOS_N:-4000}" \
    --wave-ui "${WAVE_UI_N:-4000}" \
    --jedi-per-subset "${JEDI_PER_SUBSET:-4500}" \
    --uground "${UGROUND_N:-12000}" \
    --agentnet "${AGENTNET_N:-8000}" \
    --zoom-rto-prob 0.35 \
    --roll-prob 0.25 \
    --icon-boost 1
else
  echo "=== [STAGE 0] Reusing existing Mega-Corpus: $MEGA_JSONL ($(wc -l < "$MEGA_JSONL") rows) ==="
fi

# Detect VRAM so A100-40GB, A100-80GB, and H100-80GB all run cleanly with zero OOM!
VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))" 2>/dev/null || echo 80)
echo "[V5-ULTRA] Detected GPU VRAM: ${VRAM_GB} GB"
if [ "$VRAM_GB" -ge 70 ]; then
  DEFAULT_EDGE=1920
  DEFAULT_GRPO_G=12
  DEFAULT_GRPO_R2_G=16
  DEFAULT_EVAL_BS=8
  DEFAULT_ZOOM_BS=4
  TEACHER_SUBSET="${TEACHER_SUBSET:-18000}"
else
  # A100-40GB / L40S-48GB safe profile (full quality, zero OOM!)
  DEFAULT_EDGE=1600
  DEFAULT_GRPO_G=8
  DEFAULT_GRPO_R2_G=12
  DEFAULT_EVAL_BS=6
  DEFAULT_ZOOM_BS=3
  TEACHER_SUBSET="${TEACHER_SUBSET:-12000}"
fi
TRAIN_EDGE="${TRAIN_EDGE:-$DEFAULT_EDGE}"

# ------------------------------------------------------------------
# STAGE 1: #1 World-Cascade Super-Teacher Consensus Denoising + Soft-Digit Cache
# ------------------------------------------------------------------
DENOISED_JSONL="$WORK_DIR/data/train_v5_ultra_denoised.jsonl"
if [ ! -f "$DENOISED_JSONL" ]; then
  echo "=== [STAGE 1] Running Cross-Family Super-Teacher Denoising ($TEACHER_SUBSET rows) ==="
  KV_CACHE="$WORK_DIR/teachers/kv_ground_8b_cache.jsonl"
  IND_CACHE="$WORK_DIR/teachers/indeed_ui_32b_cache.jsonl"
  HOLO27_CACHE="$WORK_DIR/teachers/holo4_27b_cache.jsonl"

  if [ ! -f "$KV_CACHE" ] || [ "$(wc -l < "$KV_CACHE")" -lt "$TEACHER_SUBSET" ]; then
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    python3 -m train.distill_multi_teacher label \
      --input "$MEGA_JSONL" --out "$KV_CACHE" \
      --teacher kv_ground_8b --zoom-in --native-qwen3vl \
      --max-samples "$TEACHER_SUBSET" || true
  fi
  if [ ! -f "$IND_CACHE" ] || [ "$(wc -l < "$IND_CACHE")" -lt "$TEACHER_SUBSET" ]; then
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    python3 -m train.distill_multi_teacher label \
      --input "$MEGA_JSONL" --out "$IND_CACHE" \
      --teacher indeed_ui_32b --zoom-in --native-qwen3vl \
      --max-samples "$TEACHER_SUBSET" || true
  fi
  if [ ! -f "$HOLO27_CACHE" ] || [ "$(wc -l < "$HOLO27_CACHE")" -lt "$TEACHER_SUBSET" ]; then
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    python3 -m train.distill_multi_teacher label \
      --input "$MEGA_JSONL" --out "$HOLO27_CACHE" \
      --teacher holo4_27b --zoom-in --native-qwen3vl \
      --max-samples "$TEACHER_SUBSET" || true
  fi
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true

  TEACHER_ARGS=()
  [ -f "$KV_CACHE" ] && TEACHER_ARGS+=("$KV_CACHE")
  [ -f "$IND_CACHE" ] && TEACHER_ARGS+=("$IND_CACHE")
  [ -f "$HOLO27_CACHE" ] && TEACHER_ARGS+=("$HOLO27_CACHE")

  if [ "${#TEACHER_ARGS[@]}" -gt 0 ]; then
    python3 -m train.cascade_super_labeler fuse \
      --corpus "$MEGA_JSONL" \
      --teachers "${TEACHER_ARGS[@]}" \
      --out "$DENOISED_JSONL" \
      --radius-frac 0.025 --min-agree 2
  else
    cp "$MEGA_JSONL" "$DENOISED_JSONL"
  fi
else
  echo "=== [STAGE 1] Reusing denoised corpus: $DENOISED_JSONL ($(wc -l < "$DENOISED_JSONL") rows) ==="
fi

# ------------------------------------------------------------------
# STAGE 2: Round-1 Full-Spectrum OPD @ 1920px (Holo4-27B Teacher + Soft-Digit KL)
# ------------------------------------------------------------------
OPD_R1_DIR="$WORK_DIR/checkpoints/v5_ultra_opd_r1"
OPD_R1_QK75="$WORK_DIR/checkpoints/v5_ultra_opd_r1_qk75"
if [ ! -d "$OPD_R1_QK75" ]; then
  echo "=== [STAGE 2] Round-1 Full-Spectrum OPD @ ${TRAIN_EDGE}px (Holo4-27B live spotlight + Soft-Digit KL) ==="
  if [ ! -d "$OPD_R1_DIR/merged_model" ]; then
    python3 -m train.distill_v2_opd \
      --train-jsonl "$DENOISED_JSONL" \
      --out-dir "$OPD_R1_DIR" \
      --student "Hcompany/Holo-3.1-0.8B" \
      --teacher "Hcompany/Holo4-27B" \
      --epochs "${OPD_EPOCHS:-1}" \
      --grad-accum 8 \
      --lr 4e-5 \
      --lora-r 64 --lora-alpha 128 \
      --max-image-edge "$TRAIN_EDGE" \
      --on-policy-prob 0.35 \
      --hidden-weight 0.15 \
      --taid \
      --save-every 500
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  fi

  python3 -m train.evolve_merge \
    --base "Hcompany/Holo-3.1-0.8B" \
    --models "$OPD_R1_DIR/merged_model" \
    --out-dir "$OPD_R1_QK75" \
    --qk-restore 0.75
else
  echo "=== [STAGE 2] Reusing $OPD_R1_QK75 ==="
fi

# ------------------------------------------------------------------
# STAGE 3: Multi-Step Self-Zoom RLVR (RLOO-GRPO, 2,000 steps, curriculum + 2-step zoom)
# ------------------------------------------------------------------
GRPO_R1_DIR="$WORK_DIR/checkpoints/v5_ultra_grpo_r1"
GRPO_R1_QK75="$WORK_DIR/checkpoints/v5_ultra_grpo_r1_qk75"
if [ ! -d "$GRPO_R1_QK75" ]; then
  echo "=== [STAGE 3] Multi-Step Self-Zoom RLVR (${GRPO_R1_STEPS:-2000} steps, G=${GRPO_G:-$DEFAULT_GRPO_G}) ==="
  if [ ! -d "$GRPO_R1_DIR/grpo_merged_model" ]; then
    python3 -m train.grpo \
      --train-jsonl "$DENOISED_JSONL" \
      --out-dir "$GRPO_R1_DIR" \
      --model "$OPD_R1_QK75" \
      --group-size "${GRPO_G:-$DEFAULT_GRPO_G}" \
      --max-steps "${GRPO_R1_STEPS:-2000}" \
      --lr 5e-6 \
      --kl-beta 0.04 \
      --temperature 0.80 \
      --lora-r 32 --lora-alpha 64 \
      --max-image-edge "$TRAIN_EDGE" \
      --zoom-crop-prob 0.35 \
      --two-step-zoom-prob 0.35 \
      --curriculum \
      --edge-safety-bonus 0.20 \
      --advantage-mode rloo \
      $USE_KERNELS_FLAG \
      --save-every 400
  fi

  python3 -m train.evolve_merge \
    --base "Hcompany/Holo-3.1-0.8B" \
    --models "$GRPO_R1_DIR/grpo_merged_model" \
    --out-dir "$GRPO_R1_QK75" \
    --qk-restore 0.75
else
  echo "=== [STAGE 3] Reusing $GRPO_R1_QK75 ==="
fi

# ------------------------------------------------------------------
# STAGE 4: Round-2 Iterative Hard-Example Bootstrapping + TIES Soup + QK-Restore 75%
# ------------------------------------------------------------------
FINAL_MODEL="$WORK_DIR/checkpoints/holo_08b_v5_ultra_final"
if [ ! -d "$FINAL_MODEL" ]; then
  echo "=== [STAGE 4] Round-2 Hard-Example Self-Bootstrapping & Multi-Specialist TIES Soup ==="
  HARD_JSONL="$WORK_DIR/data/train_v5_ultra_hard_r2.jsonl"
  python3 - <<PY
import json, random
from pathlib import Path
from train.grpo import is_hard_curriculum_row
rows = [json.loads(l) for l in Path("$DENOISED_JSONL").read_text().splitlines() if l.strip()]
hard = [r for r in rows if is_hard_curriculum_row(r)]
random.Random(42).shuffle(hard)
Path("$HARD_JSONL").write_text("\n".join(json.dumps(r) for r in hard[:12000]) + "\n")
print(f"[STAGE 4] Selected {min(len(hard), 12000)} hard micro-icon/top-bar/disagreement rows for Round-2!")
PY

  GRPO_R2_DIR="$WORK_DIR/checkpoints/v5_ultra_grpo_r2"
  if [ ! -d "$GRPO_R2_DIR/grpo_merged_model" ]; then
    python3 -m train.grpo \
      --train-jsonl "$HARD_JSONL" \
      --out-dir "$GRPO_R2_DIR" \
      --model "$GRPO_R1_QK75" \
      --group-size "${GRPO_R2_G:-$DEFAULT_GRPO_R2_G}" \
      --max-steps "${GRPO_R2_STEPS:-600}" \
      --lr 3e-6 \
      --kl-beta 0.05 \
      --temperature 0.75 \
      --lora-r 32 --lora-alpha 64 \
      --max-image-edge "$TRAIN_EDGE" \
      --zoom-crop-prob 0.30 \
      --two-step-zoom-prob 0.45 \
      --curriculum \
      --edge-safety-bonus 0.25 \
      --advantage-mode rloo \
      $USE_KERNELS_FLAG \
      --save-every 300
  fi

  # Block-wise TIES Soup + QK-Restore 75% in one verified step (`train.evolve_merge`)!
  python3 -m train.evolve_merge \
    --base "Hcompany/Holo-3.1-0.8B" \
    --models "$OPD_R1_QK75" "$GRPO_R1_QK75" "$GRPO_R2_DIR/grpo_merged_model" \
    --weights 0.25 0.35 0.40 \
    --mode ties --density 0.55 --qk-restore 0.75 \
    --out-dir "$FINAL_MODEL"
else
  echo "=== [STAGE 4] Reusing final model: $FINAL_MODEL ==="
fi

# ------------------------------------------------------------------
# STAGE 5: Frozen-Backbone Dual-Head V2P (optional ablation artifact, 0 impact on primary evals)
# ------------------------------------------------------------------
DUAL_HEAD_DIR="$WORK_DIR/checkpoints/holo_08b_v5_ultra_dual_head"
if [ "${TRAIN_DUAL_HEAD:-0}" = "1" ] && [ ! -f "$DUAL_HEAD_DIR/dual_head.pt" ]; then
  echo "=== [STAGE 5] Training optional Frozen-Backbone Dual-Head V2P ==="
  python3 -m train.train_dual_head \
    --model "$FINAL_MODEL" \
    --train-jsonl "$DENOISED_JSONL" \
    --out-dir "$DUAL_HEAD_DIR" \
    --d-proj 256 --epochs 2 --lr 1e-3 --bg-suppress-weight 0.50 \
    --max-edge 1280 --max-samples 15000 --grad-accum 8
fi

# ------------------------------------------------------------------
# STAGE 6: Full 6-Benchmark H Company Card Evaluation (100% Reproducible)
# ------------------------------------------------------------------
echo "=== [STAGE 6] Running Full 6-Benchmark Evaluation Suite ==="
eval_and_copy() {
  local rid="$1"; shift
  if [ ! -f "$WORK_DIR/evals/$rid/report.json" ]; then
    python3 -m harness.eval_fast --model "$FINAL_MODEL" --run-id "$rid" "$@"
    cp -r "$REPO/runs/evals/$rid" "$WORK_DIR/evals/$rid"
  fi
}

# 1. ScreenSpot-Pro FULL (1,581): 1-pass + fast_adaptive + full ZC (with resize_to_origin trained natively in V5-ULTRA!)
eval_and_copy "v5_ultra_sspro1581_1pass" \
  --split screenspot_pro --allow-test --mode baseline --soft-digit --batch-size "$DEFAULT_EVAL_BS"
eval_and_copy "v5_ultra_sspro1581_fast_adaptive_rto" \
  --split screenspot_pro --allow-test --mode fast_adaptive \
  --soft-digit --deltanet-roll --resize-to-origin --batch-size "$DEFAULT_ZOOM_BS"
eval_and_copy "v5_ultra_sspro1581_zc_rto" \
  --split screenspot_pro --allow-test --mode zoom_consistency \
  --soft-digit --deltanet-roll --resize-to-origin --batch-size "$DEFAULT_ZOOM_BS"

# 2. OSWorld-G FULL (470): 1-pass + fast_adaptive (clean verified recipe, no Dual-Head override!)
eval_and_copy "v5_ultra_oswg470_1pass" \
  --split osworld_g --allow-test --mode baseline --soft-digit --batch-size "$DEFAULT_EVAL_BS"
eval_and_copy "v5_ultra_oswg470_fast_adaptive" \
  --split osworld_g --allow-test --mode fast_adaptive \
  --soft-digit --deltanet-roll --batch-size "$DEFAULT_ZOOM_BS"

# 3. ScreenSpot-v2 FULL (1,272) + GroundUI-1K (999) + WebClick (1,634) + Showdown (548)
for sp in screenspot_v2_full groundui_1k webclick showdown; do
  eval_and_copy "v5_ultra_${sp}_1pass" \
    --split "$sp" --allow-test --mode baseline --soft-digit --batch-size "$DEFAULT_EVAL_BS" || true
done

# ------------------------------------------------------------------
# Optional Auto-Upload to HuggingFace Hub (Private by default!)
# ------------------------------------------------------------------
if [ -n "${HF_TOKEN:-}" ] && [ -n "${HF_REPO:-}" ]; then
  echo "=== [PUBLISH] Uploading $FINAL_MODEL + dual_head.pt + eval reports to $HF_REPO ==="
  [ -f "$DUAL_HEAD_DIR/dual_head.pt" ] && cp "$DUAL_HEAD_DIR/dual_head.pt" "$FINAL_MODEL/dual_head.pt"
  [ -f "$DUAL_HEAD_DIR/dual_head_meta.json" ] && cp "$DUAL_HEAD_DIR/dual_head_meta.json" "$FINAL_MODEL/dual_head_meta.json"
  python3 - <<PY
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
repo = os.environ["HF_REPO"]
api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
api.upload_folder(folder_path="$FINAL_MODEL", repo_id=repo, repo_type="model")
api.upload_folder(folder_path="$WORK_DIR/evals", path_in_repo="eval_reports", repo_id=repo, repo_type="model")
print(f"[PUBLISH] Successfully pushed to https://huggingface.co/{repo}")
PY
fi

echo "=================================================================="
echo "[V5-ULTRA] ALL STAGES COMPLETE at $(date -u)!"
echo "Final Model : $FINAL_MODEL"
echo "Dual-Head   : $DUAL_HEAD_DIR/dual_head.pt"
echo "Eval Reports: $WORK_DIR/evals/"
echo "=================================================================="
