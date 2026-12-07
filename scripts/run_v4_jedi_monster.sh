#!/usr/bin/env bash
# ==============================================================================
# HOLO-0.8B-V4-JEDI MONSTER PIPELINE (L4 22GB / A100 40-80GB auto-adaptive)
#   Targets +18..25 pts on OSWorld-G & ScreenSpot-Pro, 94-95%+ ScreenSpot-v2,
#   and 8x faster fluid inference (<250 ms via --mode fast_adaptive)!
#
#   Stage 1: Build 25K 6-domain-balanced zero-leakage Jedi + ShowUI-desktop corpus
#            (figma400k Creative + os_layout + ethercalc + slide_v1 + doc_scroll
#             + component_v1 + ShowUI-desktop + OS-Atlas + WaveUI + Top-Bar Roll)
#   Stage 2: Multi-Teacher Soft-Digit Labeling on Jedi/ShowUI (Holo4-27B + Indeed-32B)
#   Stage 3: Stage-1 OPD-Super (r=128 + Vision PatchMerger + Wasserstein-1 + Manifold2D)
#            + QK-Restore 0.75
#   Stage 4: Stage-2 Online RLOO/GRPO-RLVR (G=8 rollouts, 800 steps, 2.5x icon / 1.8x top-bar)
#            + QK-Restore 0.80
#   Stage 5: Weight Surgery + Dual-Head + Full 6-Benchmark H Company Card
#            (1-Pass drop-in ~130ms + Fast-Adaptive ~220ms + Full ZC stack!)
# ==============================================================================
set -euo pipefail

REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
V4_DIR="${DRIVE}/v4_jedi_distill"
CKPT_ROOT="${DRIVE}/checkpoints"
LOCAL_POOL="/content/pool_v4_jedi"
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export USE_KERNELS=0
mkdir -p "$HF_HOME" "$DRIVE" "$V4_DIR" "$CKPT_ROOT" "$LOCAL_POOL"
exec > >(stdbuf -oL tee -a "${DRIVE}/live_v4_jedi.log") 2>&1
echo "========== [V4-JEDI] START $(date -u +%Y-%m-%dT%H:%M:%SZ) =========="

if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C /content
fi
cd "$REPO"

python3 - <<'PY' || pip install -q -U "git+https://github.com/huggingface/transformers.git" peft accelerate bitsandbytes datasets rapidocr-onnxruntime huggingface_hub scipy
import peft, bitsandbytes, datasets, rapidocr_onnxruntime
from transformers import AutoModelForImageTextToText
print("[V4-JEDI] Dependencies OK!")
PY

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))" 2>/dev/null || echo 0)
GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "unknown")
echo "[V4-JEDI] GPU=${GPU_NAME} | VRAM=${VRAM_GB} GB"
if [ "$VRAM_GB" -lt 14 ]; then
  echo "[V4-JEDI] ERROR: Need >= 14 GB VRAM (L4 / A100 recommended). Detected ${GPU_NAME} (${VRAM_GB} GB)."
  exit 1
fi

EVAL_BS=4
TRAIN_EDGE=1280
GRPO_EDGE=1536
if [ "$VRAM_GB" -ge 38 ]; then
  EVAL_BS=8
  TRAIN_EDGE=1536
  GRPO_EDGE=1920
fi

sync_eval() {
  local rid="$1"
  if [ -d "${REPO}/runs/evals/${rid}" ]; then
    rm -rf "${DRIVE}/${rid}"
    cp -r "${REPO}/runs/evals/${rid}" "${DRIVE}/${rid}"
  fi
}

# 0. Ensure hidden test hashes exist so SHA-256 leak filter is 100% airtight
if [ ! -f "${REPO}/data/splits/test/screenspot_pro.jsonl" ]; then
  python3 -m harness.data --prepare all
fi

# 1. Build 25K 6-domain-balanced Jedi + ShowUI-desktop + OS-Atlas + Top-Bar Roll corpus
if [ ! -f "${LOCAL_POOL}/train_v4_jedi.jsonl" ]; then
  echo "[V4-JEDI] Stage 1: Building 25K balanced Jedi + ShowUI-desktop corpus (0% test leakage)..."
  python3 -m train.jedi_data_builder \
    --out-dir "$LOCAL_POOL" \
    --showui 4000 \
    --os-atlas-linux 2500 \
    --os-atlas-macos 2500 \
    --wave-ui 2000 \
    --jedi-per-subset 2500 \
    --roll-prob 0.25
  cp "${LOCAL_POOL}/v4_jedi_summary.json" "${V4_DIR}/v4_jedi_summary.json"
fi

# 2. Fast Cross-Family Multi-Teacher Soft-Digit Labeling on 2,000 balanced Jedi+ShowUI samples
#    (KV-Ground-8B native bf16 = 3x faster & 78.8% SS-Pro + Holo4-27B = exact Qwen3.5 tokenizer Soft-Digit KL!)
FUSED_V4="/content/fused_v4_jedi"
TRAIN_STAGE3_JSONL="${LOCAL_POOL}/train_v4_jedi.jsonl"
if [ "$VRAM_GB" -ge 20 ]; then
  for TKEY in kv_ground_8b holo4_27b; do
    OUT_P="${V4_DIR}/preds_jedi_${TKEY}_2k.jsonl"
    NATIVE_FLAG=()
    [ "$TKEY" = "kv_ground_8b" ] && NATIVE_FLAG=(--native-qwen3vl)
    if [ ! -f "$OUT_P" ] || [ "$(wc -l < "$OUT_P")" -lt 2000 ]; then
      echo "[V4-JEDI] Stage 2: Soft-Digit labeling ${TKEY} on 2,000 balanced Jedi+ShowUI rows -> ${OUT_P}..."
      rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
      python3 -m train.distill_multi_teacher label \
        --teacher "$TKEY" \
        --input "${LOCAL_POOL}/train_v4_jedi.jsonl" \
        --out "$OUT_P" \
        --max-samples 2000 \
        "${NATIVE_FLAG[@]}"
      rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    fi
  done

  FUSE_ARGS=()
  for TKEY in kv_ground_8b holo4_27b indeed_ui_32b; do
    for CAND in "${V4_DIR}/preds_jedi_${TKEY}_2k.jsonl" "${V4_DIR}/preds_jedi_${TKEY}.jsonl"; do
      if [ -f "$CAND" ] && [ "$(wc -l < "$CAND")" -ge 500 ]; then
        FUSE_ARGS+=(--teacher-pred "${TKEY}=${CAND}")
        break
      fi
    done
  done
  if [ "${#FUSE_ARGS[@]}" -gt 0 ]; then
    echo "[V4-JEDI] Fusing Jedi Cross-Family Soft-Digit teachers + Multi-Scale Zoom Crops..."
    python3 -m train.distill_multi_teacher fuse \
      --input "${LOCAL_POOL}/train_v4_jedi.jsonl" \
      --out-dir "$FUSED_V4" \
      "${FUSE_ARGS[@]}" \
      --min-agree 1 --synthesize-zoom
    cp "${FUSED_V4}/multi_teacher_summary.json" "${V4_DIR}/multi_teacher_summary_v4.json"
    # Combine verified Soft-Digit multi-scale zoom trajectories WITH full 22K balanced Jedi+ShowUI GT!
    cat "${FUSED_V4}/super_distill.jsonl" "${LOCAL_POOL}/train_v4_jedi.jsonl" > "${FUSED_V4}/combined_v4_jedi.jsonl"
    TRAIN_STAGE3_JSONL="${FUSED_V4}/combined_v4_jedi.jsonl"
  fi
else
  echo "[V4-JEDI] T4 (${VRAM_GB} GB) detected: skipping 27B labeling and training Stage-3 OPD + Stage-4 GRPO directly on 22K Jedi+ShowUI GT!"
  TRAIN_EDGE=960
  GRPO_EDGE=1280
  EVAL_BS=2
fi

# 3. Stage-1 OPD-Super on V4-Jedi (starting from clean champion V2-OPD27-QK75, avoiding V3 OS-only bias!)
INIT_MODEL="${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75"
[ ! -d "$INIT_MODEL" ] && INIT_MODEL="Hcompany/Holo-3.1-0.8B"
V4_OPD="${CKPT_ROOT}/holo4_08b_v4_jedi_opd"
V4_OPD_QK75="${CKPT_ROOT}/holo4_08b_v4_jedi_opd_qk75"

if [ ! -d "${V4_OPD}/merged_model" ]; then
  echo "[V4-JEDI] Stage 3: Training Holo-0.8B-V4-Jedi-OPD (r=128, Vision PatchMerger, Wasserstein-1 + Manifold2D) from ${INIT_MODEL}..."
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  python3 -m train.distill_v2_opd \
    --student "$INIT_MODEL" \
    --teacher none \
    --train-jsonl "$TRAIN_STAGE3_JSONL" \
    --out-dir "$V4_OPD" \
    --lora-r 128 --on-policy-prob 0.30 \
    --max-image-edge "$TRAIN_EDGE" --epochs 1
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
fi

if [ -d "${V4_OPD}/merged_model" ] && [ ! -d "$V4_OPD_QK75" ]; then
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${V4_OPD}/merged_model" \
    --out-dir "$V4_OPD_QK75" \
    --qk-restore 0.75
fi

# 4. Stage-2 Online RLOO/GRPO-RLVR (G=8 rollouts, 800 steps, 2.5x icon / 1.8x top-bar weighting!)
V4_GRPO="${CKPT_ROOT}/holo4_08b_v4_jedi_grpo"
V4_FINAL="${CKPT_ROOT}/holo4_08b_v4_jedi_final_qk80"
if [ ! -d "${V4_GRPO}/grpo_merged_model" ]; then
  echo "[V4-JEDI] Stage 4: Online RLOO-RLVR (G=8, 800 steps) on 25K Jedi+ShowUI hard icons..."
  python3 -m train.grpo \
    --model "$V4_OPD_QK75" \
    --train-jsonl "${LOCAL_POOL}/train_v4_jedi.jsonl" \
    --out-dir "$V4_GRPO" \
    --group-size 8 --max-steps 800 --lr 4e-6 --kl-beta 0.04 \
    --lora-r 64 --lora-alpha 128 --max-image-edge "$GRPO_EDGE" \
    --zoom-crop-prob 0.40 --advantage-mode rloo --save-every 200
fi

if [ -d "${V4_GRPO}/grpo_merged_model" ] && [ ! -d "$V4_FINAL" ]; then
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${V4_GRPO}/grpo_merged_model" \
    --out-dir "$V4_FINAL" \
    --qk-restore 0.80
fi

# 4B. Multi-Specialist Block-Wise TIES + QK-Restore 0.75 Model Soup (0 ms overhead!)
#     Merges V4-Jedi-GRPO (balanced 6-domain Jedi+ShowUI) + V2-OPD27 (27B distillation) [+ V3-Super if ready],
#     then empirically compares V4_FINAL vs V4_SOUP on dev_confirm.jsonl (1-pass) and promotes the strict winner!
V4_SOUP="${CKPT_ROOT}/holo4_08b_v4_jedi_soup_qk75"
SOUP_MODELS=("$V4_FINAL")
SOUP_WEIGHTS=(0.55)
if [ -d "${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75" ]; then
  SOUP_MODELS+=("${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75")
  SOUP_WEIGHTS+=(0.30)
fi
if [ -d "${CKPT_ROOT}/holo4_08b_v3_super_qk75" ]; then
  SOUP_MODELS+=("${CKPT_ROOT}/holo4_08b_v3_super_qk75")
  SOUP_WEIGHTS+=(0.15)
fi
if [ "${#SOUP_MODELS[@]}" -ge 2 ] && [ -d "$V4_FINAL" ] && [ ! -d "$V4_SOUP" ]; then
  echo "[V4-JEDI] Stage 4B: Building Multi-Specialist TIES + QK-Restore 0.75 Soup (${SOUP_MODELS[*]})..."
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${SOUP_MODELS[@]}" \
    --weights "${SOUP_WEIGHTS[@]}" \
    --mode ties --density 0.55 --qk-restore 0.75 \
    --out-dir "$V4_SOUP"
fi

BEST_V4="$V4_FINAL"
if [ -d "$V4_SOUP" ]; then
  echo "[V4-JEDI] Stage 4B Gate: Head-to-head 1-pass check on dev_confirm (V4_FINAL vs V4_SOUP)..."
  python3 -m harness.eval_fast --model "$V4_FINAL" --split dev_confirm --mode baseline --soft-digit --batch-size "$EVAL_BS" --run-id "devgate_v4_final" || true
  python3 -m harness.eval_fast --model "$V4_SOUP"  --split dev_confirm --mode baseline --soft-digit --batch-size "$EVAL_BS" --run-id "devgate_v4_soup"  || true
  WINNER=$(python3 - <<'PY'
import json
from pathlib import Path
def acc(rid):
    p = Path("/content/Holo-optimise/runs/evals") / rid / "report.json"
    if not p.exists():
        return -1.0
    d = json.loads(p.read_text())
    return float(d.get("accuracy", d.get("acc", -1.0)))
a_fin, a_soup = acc("devgate_v4_final"), acc("devgate_v4_soup")
print(f"soup" if a_soup >= a_fin and a_soup > 0 else "final")
PY
)
  echo "[V4-JEDI] Stage 4B Winner on dev_confirm: ${WINNER}"
  [ "$WINNER" = "soup" ] && BEST_V4="$V4_SOUP"
fi

# 5. Weight Surgery + Dual-Head + Full 6-Benchmark H Company Card (1-pass + fast_adaptive + full ZC!)
V4_SURG="${CKPT_ROOT}/holo4_08b_v4_jedi_surgery"
if [ ! -f "${V4_SURG}/surgery_report.json" ]; then
  python3 -m train.weight_surgery \
    --model "$BEST_V4" \
    --calib-jsonl "${REPO}/data/splits/dev_confirm.jsonl" \
    --out-dir "$V4_SURG" || true
fi
EVAL_MODEL="$BEST_V4"
[ -f "${V4_SURG}/config.json" ] && EVAL_MODEL="$V4_SURG"

ABS_ARGS=()
[ -f "${CKPT_ROOT}/holo4_08b_abstention_lora/adapter_config.json" ] && ABS_ARGS=(--abstention-lora "${CKPT_ROOT}/holo4_08b_abstention_lora")

for SPLIT in screenspot_v2_full osworld_g screenspot_pro webclick showdown groundui_1k; do
  # A. Pure 1-pass drop-in (~130ms, ZERO scaffolding!)
  RID_1P="hcard_${SPLIT}_v4_jedi_1pass"
  if [ ! -f "${DRIVE}/${RID_1P}/report.json" ]; then
    echo "[V4-JEDI] Eval 1-pass drop-in: ${SPLIT}..."
    python3 -m harness.eval_fast \
      --model "$EVAL_MODEL" --split "$SPLIT" --mode baseline \
      --soft-digit --batch-size "$EVAL_BS" --allow-test --run-id "$RID_1P"
    sync_eval "$RID_1P"
  fi
  # B. Fast-Adaptive (<250ms fluid production mode!)
  RID_FA="hcard_${SPLIT}_v4_jedi_fast_adaptive"
  if [ ! -f "${DRIVE}/${RID_FA}/report.json" ]; then
    echo "[V4-JEDI] Eval fast_adaptive (<250ms): ${SPLIT}..."
    python3 -m harness.eval_fast \
      --model "$EVAL_MODEL" --split "$SPLIT" --mode fast_adaptive \
      --soft-digit --deltanet-roll "${ABS_ARGS[@]}" \
      --batch-size "$EVAL_BS" --allow-test --run-id "$RID_FA"
    sync_eval "$RID_FA"
  fi
  # C. Full ZC maximum accuracy stack
  RID_ZC="hcard_${SPLIT}_v4_jedi_full_zc"
  if [ ! -f "${DRIVE}/${RID_ZC}/report.json" ]; then
    echo "[V4-JEDI] Eval full ZC stack: ${SPLIT}..."
    python3 -m harness.eval_fast \
      --model "$EVAL_MODEL" --split "$SPLIT" --mode zoom_consistency \
      --soft-digit --toolbar-carving --deltanet-roll "${ABS_ARGS[@]}" \
      --batch-size "$EVAL_BS" --allow-test --run-id "$RID_ZC"
    sync_eval "$RID_ZC"
  fi
done

echo "========== [V4-JEDI] ALL DONE $(date -u +%Y-%m-%dT%H:%M:%SZ) =========="
