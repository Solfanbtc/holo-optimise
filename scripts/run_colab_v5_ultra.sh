#!/usr/bin/env bash
# ==============================================================================
# COLAB PRO+ H100 / A100-80GB LAUNCHER FOR HOLO-0.8B-V5-ULTRA
# Keeps fast datasets on local /content NVMe while syncing every checkpoint &
# eval report directly onto Google Drive so timeouts NEVER lose progress!
# ==============================================================================
set -euo pipefail

REPO="/content/Holo-optimise"
DRIVE="/content/drive/MyDrive/holo-optimise-runs"
export HF_HOME="/content/hf_cache"
export WORK_DIR="/content/holo_v5_ultra"
DRIVE_V5="${DRIVE}/v5_ultra"
mkdir -p "$REPO" "$HF_HOME" "$WORK_DIR/data" "$DRIVE_V5/checkpoints" "$DRIVE_V5/evals" "$DRIVE_V5/teachers" "$DRIVE_V5/logs"

# Fail fast if the Colab runtime is still on CPU or TPU instead of an NVIDIA GPU!
if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "[V5-ULTRA][ERROR] No NVIDIA GPU detected (nvidia-smi missing). Switch Colab runtime to A100 GPU!"
  exit 1
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Symlink persistent outputs (teachers, checkpoints, evals, logs) straight onto Drive!
ln -sfn "$DRIVE_V5/teachers" "$WORK_DIR/teachers"
ln -sfn "$DRIVE_V5/checkpoints" "$WORK_DIR/checkpoints"
ln -sfn "$DRIVE_V5/evals" "$WORK_DIR/evals"
ln -sfn "$DRIVE_V5/logs" "$WORK_DIR/logs"

if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C /content
fi
cd "$REPO"

# Smart A100-80GB / A100-40GB Colab profile: ~35K balanced Mega-Corpus + 4K Super-Teacher denoising
# + live Holo4-27B OPD + 1500+500 Multi-Step Self-Zoom RLVR -> completes end-to-end in ~7-9h on 1x A100!
export SHOWUI_N="${SHOWUI_N:-4000}"
export OS_ATLAS_LINUX_N="${OS_ATLAS_LINUX_N:-3000}"
export OS_ATLAS_MACOS_N="${OS_ATLAS_MACOS_N:-3000}"
export WAVE_UI_N="${WAVE_UI_N:-2500}"
export JEDI_PER_SUBSET="${JEDI_PER_SUBSET:-3000}"
export UGROUND_N="${UGROUND_N:-6000}"
export AGENTNET_N="${AGENTNET_N:-4000}"
export TEACHER_SUBSET="${TEACHER_SUBSET:-4000}"
export GRPO_R1_STEPS="${GRPO_R1_STEPS:-1500}"
export GRPO_R2_STEPS="${GRPO_R2_STEPS:-500}"

exec bash "$REPO/scripts/run_h100_v5_ultra.sh"
