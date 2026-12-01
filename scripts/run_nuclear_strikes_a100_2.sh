#!/usr/bin/env bash
# ==============================================================================
# AUTO-ADAPTIVE GPU LAUNCHER (T4 14GB / L4 22GB / A100 80GB):
#   HOLO-0.8B-V3-SUPER + ABSTENTION LORA + DUAL-HEAD + FULL 6-BENCHMARK CARD!
#   - On A100/H100 (>=38 GB): live Holo4-27B W2S-OPD + cOPD + TAID + 4-Giant
#     Soft-Digit KL + Wasserstein-1 + Soft-Coord + Icon-Focal 2.5x!
#   - On T4/L4 (12-37 GB): `--teacher none` (~6 GB VRAM!) using our 10,000
#     already-saved 4-Giant Soft-Digit 10-way probability vectors on Drive +
#     Wasserstein-1 + Soft-Coord + Hard-Neighbor Unlikelihood + Icon-Focal 2.5x!
# ==============================================================================
set -euo pipefail

MODE="${1:-strike2}"
REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
V3_DIR="${DRIVE}/v3_super_distill"
CKPT_ROOT="${DRIVE}/checkpoints"
LOCAL_POOL="/content/pool_v3_s2"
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
from transformers import AutoModelForImageTextToText
print("[STRIKE] All dependencies already installed!")
PY

VRAM_GB=$(python3 -c "import torch; print(int(torch.cuda.get_device_properties(0).total_memory / (1024**3)))" 2>/dev/null || echo 0)
GPU_NAME=$(python3 -c "import torch; print(torch.cuda.get_device_name(0))" 2>/dev/null || echo "unknown")
echo "[STRIKE] MODE=${MODE} | GPU=${GPU_NAME} | VRAM=${VRAM_GB} GB"
if [ "$VRAM_GB" -lt 12 ]; then
  echo "[STRIKE] ERROR: No CUDA GPU >= 12 GB detected (${GPU_NAME}). Attach T4, L4, or A100!"
  exit 1
fi

EVAL_BS=4
[ "$VRAM_GB" -lt 20 ] && EVAL_BS=2

sync_eval() {
  local rid="$1"
  if [ -d "${REPO}/runs/evals/${rid}" ]; then
    rm -rf "${DRIVE}/${rid}"
    cp -r "${REPO}/runs/evals/${rid}" "${DRIVE}/${rid}"
  fi
}

# Optional Strike 1 if running solo on >=22GB GPU (`bash run_nuclear_strikes_a100_2.sh all`)
if [ "$MODE" = "all" ] && [ "$VRAM_GB" -ge 22 ]; then
  if [ ! -f "${REPO}/data/splits/test/screenspot_pro.jsonl" ]; then
    python3 -m harness.data --prepare test
  fi
  FIN_OUT="${DRIVE}/holo_cascade_5way_4k_indeed_v2"
  if [ ! -f "${FIN_OUT}/report.json" ]; then
    echo "[STRIKE-1] Running 4K Native Unmarked Joint-Crop Finalizer (any_top3_disagree, 409 cases)..."
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
    python3 -m harness.run_holo_cascade_finalizer \
      --split-jsonl "${REPO}/data/splits/test/screenspot_pro.jsonl" \
      --expert "indeed_ui_32b:qwen3_vl=${V3_DIR}/sspro1581_zoom_indeed_ui_32b.jsonl" \
      --expert "gui_owl_32b:qwen3_vl=${V3_DIR}/sspro1581_zoom_gui_owl_32b.jsonl" \
      --expert "kv_ground_8b:qwen3_vl=${V3_DIR}/sspro1581_zoom_kv_ground_8b.jsonl" \
      --expert "holo4_27b:qwen35=${V3_DIR}/sspro1581_zoom_holo4_27b.jsonl" \
      --expert "holo_08b:qwen35=${DRIVE}/full_sspro_v2opd27_qk75_zc/predictions.jsonl" \
      --finalizer indeed_ui_32b \
      --trigger-mode any_top3_disagree \
      --kde-sigma 0.015 \
      --agree-radius 0.035 \
      --out-dir "$FIN_OUT"
    rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  fi
fi

# ==============================================================================
# STRIKE 2: Fuse ready Soft-Digit Multi-Teachers + Train Holo-0.8B-V3-Super!
# ==============================================================================
if [ ! -f "${LOCAL_POOL}/train.jsonl" ]; then
  echo "[STRIKE-2] Building local-NVMe 7K clean pool (<45s)..."
  python3 -m train.data_builder \
    --out-dir "$LOCAL_POOL" \
    --max-samples 0 \
    --os-atlas-linux 2500 \
    --os-atlas-macos 2500 \
    --wave-ui 2000
fi

FUSE_ARGS=()
for TKEY in kv_ground_8b indeed_ui_32b holo4_27b gui_owl_32b mai_ui_8b ui_venus_15_30b; do
  P="${V3_DIR}/preds_${TKEY}_v2.jsonl"
  [ ! -f "$P" ] && P="${V3_DIR}/preds_${TKEY}.jsonl"
  [ -f "$P" ] && [ "$(wc -l < "$P")" -ge 500 ] && FUSE_ARGS+=(--teacher-pred "${TKEY}=${P}")
done
FUSED_LOCAL="/content/fused_v3_s2"
echo "[STRIKE-2] Fusing ${#FUSE_ARGS[@]} Soft-Digit teachers + Multi-Scale Zoom Crops (1.0x/0.50x/0.25x)..."
python3 -m train.distill_multi_teacher fuse \
  --input "${LOCAL_POOL}/train.jsonl" \
  --out-dir "$FUSED_LOCAL" \
  "${FUSE_ARGS[@]}" \
  --min-agree 1 --synthesize-zoom
cp "${FUSED_LOCAL}/multi_teacher_summary.json" "${V3_DIR}/multi_teacher_summary_s2.json"

BASE_CHAMP="${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75"
[ ! -d "$BASE_CHAMP" ] && BASE_CHAMP="Hcompany/Holo-3.1-0.8B"

ABS_OUT="${CKPT_ROOT}/holo4_08b_abstention_lora"
if [ ! -f "${ABS_OUT}/adapter_config.json" ]; then
  echo "[STRIKE-2] Training 40 MB Binary Abstention LoRA (r=32, 450 steps)..."
  python3 -m train.train_abstention_lora \
    --base "$BASE_CHAMP" \
    --train-jsonl "${LOCAL_POOL}/train.jsonl" \
    --out-dir "$ABS_OUT" \
    --max-steps 450 --lora-r 32
fi

V3_OUT="${CKPT_ROOT}/holo4_08b_v3_super"
V3_QK75="${CKPT_ROOT}/holo4_08b_v3_super_qk75"
if [ ! -d "${V3_OUT}/merged_model" ]; then
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
  if [ "$VRAM_GB" -ge 38 ]; then
    echo "[STRIKE-2] A100/H100 Live-Teacher Mode: Holo-0.8B-V3-Super (Holo4-27B W2S-OPD + cOPD + TAID + 4-Giant Soft-Digit KL + Wasserstein-1 + Soft-Coord + Icon-Focal 2.5x)..."
    python3 -m train.distill_v2_opd \
      --student "$BASE_CHAMP" \
      --teacher Hcompany/Holo4-27B \
      --train-jsonl "${FUSED_LOCAL}/super_distill.jsonl" \
      --out-dir "$V3_OUT" \
      --lora-r 64 --on-policy-prob 0.50 \
      --kl-mode skew_rkl --w2s-proxy-beta 0.80 --copd --taid --epochs 1
  else
    echo "[STRIKE-2] T4/L4 Offline Multi-Teacher Mode (~6 GB VRAM): Holo-0.8B-V3-Super (10K 4-Giant Soft-Digit KL + Wasserstein-1 + Soft-Coord + Hard-Neighbor Unlikelihood + Icon-Focal 2.5x)..."
    python3 -m train.distill_v2_opd \
      --student "$BASE_CHAMP" \
      --teacher none \
      --train-jsonl "${FUSED_LOCAL}/super_distill.jsonl" \
      --out-dir "$V3_OUT" \
      --lora-r 64 --on-policy-prob 0.25 \
      --max-image-edge 1280 --epochs 1
  fi
  rm -rf "$HF_HOME/hub" "$HF_HOME/xet" || true
fi

if [ -d "${V3_OUT}/merged_model" ] && [ ! -d "$V3_QK75" ]; then
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${V3_OUT}/merged_model" \
    --out-dir "$V3_QK75" \
    --qk-restore 0.75
fi

EVAL_M="$V3_QK75"
[ ! -d "$EVAL_M" ] && EVAL_M="$BASE_CHAMP"

# 15-min Frozen-Backbone Spatial Dual-Head (`GUIActorAttentionHead`, 0.53M params, ~4 GB VRAM -> runs on T4/L4/A100!)
DH_OUT="${CKPT_ROOT}/holo4_08b_v3_super_dual_head"
if [ ! -f "${DH_OUT}/dual_head.pt" ]; then
  echo "[STRIKE-2] Training 15-min Frozen-Backbone Spatial Dual-Head on ${EVAL_M}..."
  python3 -m train.train_dual_head \
    --model "$EVAL_M" \
    --train-jsonl "${FUSED_LOCAL}/super_distill.jsonl" \
    --out-dir "$DH_OUT" \
    --epochs 2 --max-samples 6000 --max-edge 1280
fi

echo "[STRIKE-2] Preparing all 6 H Company Grounding UI Card benchmarks..."
if [ ! -f "${REPO}/data/splits/test/showdown.jsonl" ] || [ ! -s "${REPO}/data/splits/test/showdown.jsonl" ] || [ ! -f "${REPO}/data/splits/test/webclick.jsonl" ]; then
  python3 -m harness.data --prepare hcompany_card
fi

echo "[STRIKE-2] Evaluating ${EVAL_M} (bs=${EVAL_BS}) on Full 6-Benchmark H Company Grounding UI Card (+ToolbarCarving +SoftDigit +OCRSnap +Abstention)!"
for SPLIT in screenspot_v2_full osworld_g showdown groundui_1k webclick screenspot_pro; do
  RID="hcard_${SPLIT}_v3_super_qk75_full"
  if [ ! -f "${DRIVE}/${RID}/report.json" ]; then
    python3 -m harness.eval_fast \
      --model "$EVAL_M" \
      --split "$SPLIT" --allow-test \
      --mode zc_mbr_multimode \
      --batch-size "$EVAL_BS" \
      --abstention-lora "$ABS_OUT" \
      --toolbar-carving \
      --soft-digit \
      --ocr-snap \
      --run-id "$RID"
    sync_eval "$RID"
  fi
done
echo "[STRIKE] ALL DONE!"
