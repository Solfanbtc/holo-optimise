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

# Symlink persistent outputs (teachers, checkpoints, evals, logs) straight onto Drive!
ln -sfn "$DRIVE_V5/teachers" "$WORK_DIR/teachers"
ln -sfn "$DRIVE_V5/checkpoints" "$WORK_DIR/checkpoints"
ln -sfn "$DRIVE_V5/evals" "$WORK_DIR/evals"
ln -sfn "$DRIVE_V5/logs" "$WORK_DIR/logs"

if [ -f "$DRIVE/holo-optimise.tar.gz" ]; then
  tar -xzf "$DRIVE/holo-optimise.tar.gz" -C "$REPO"
fi
cd "$REPO"

exec bash "$REPO/scripts/run_h100_v5_ultra.sh"
