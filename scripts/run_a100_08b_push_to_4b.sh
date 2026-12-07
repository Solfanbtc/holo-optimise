#!/usr/bin/env bash
# ==============================================================================
# 20-MINUTE A100 STRIKE: PUSH PURE 0.8B FROM 63.57% (#1 <=1B) TOWARD HOLO3.1-4B (66.5%)!
# Runs our 3 strongest orthogonal 0.8B specialists with --deltanet-roll + --soft-digit
# (+ --resize-to-origin) on full ScreenSpot-Pro (1,581), then fuses strictly via 5-fold
# unseen-app GroupKFold (`analysis.fuse_pure_08b_cascade`)!
# ==============================================================================
set -euo pipefail

REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export USE_KERNELS=0
mkdir -p "$REPO" "$HF_HOME"

if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C "$REPO"
fi
cd "$REPO"

if [ ! -f "${REPO}/data/splits/test/screenspot_pro.jsonl" ]; then
  python3 -m harness.data --prepare test
fi

run_08b_eval() {
  local rid="$1"; local ckpt="$2"; shift 2
  if [ ! -f "${DRIVE}/${rid}/report.json" ] && [ -d "$ckpt" ]; then
    echo "=== [0.8B->4B] Running ${rid} ==="
    python3 -m harness.eval_fast --model "$ckpt" --split screenspot_pro --allow-test --run-id "$rid" "$@"
    rm -rf "${DRIVE}/${rid}"
    cp -r "${REPO}/runs/evals/${rid}" "${DRIVE}/${rid}"
  else
    echo "=== [0.8B->4B] Skipping ${rid} (done or ckpt missing) ==="
  fi
}

# 1. V4-Jedi-Soup (6-domain Jedi + DeltaNet Roll) on full 1,581
run_08b_eval "full_sspro_v4_jedi_mac_fast_adaptive" \
  "${DRIVE}/checkpoints/holo4_08b_v4_jedi_mac_soup_qk75" \
  --mode fast_adaptive --soft-digit --deltanet-roll --batch-size 8

# 2. V2-OPD27-QK75 with DeltaNet Roll + Soft-Digit + 4x resize_to_origin on full 1,581
run_08b_eval "full_sspro_v2opd27_deltanet_roll_rto" \
  "${DRIVE}/checkpoints/holo4_08b_v2_opd_27b_qk75" \
  --mode fast_adaptive --soft-digit --deltanet-roll --resize-to-origin --batch-size 6

# 3. V3-Super-QK75 fast_adaptive + DeltaNet Roll on full 1,581
run_08b_eval "full_sspro_v3_super_fast_adaptive" \
  "${DRIVE}/checkpoints/holo4_08b_v3_super_qk75" \
  --mode fast_adaptive --soft-digit --deltanet-roll --batch-size 8

echo "=== [0.8B->4B] Fusing Pure 0.8B Self-Cascade (5-fold unseen-app GroupKFold) ==="
python3 -m analysis.fuse_pure_08b_cascade --drive-root "$DRIVE" --out-dir "${DRIVE}/pure_08b_cascade_latest"
