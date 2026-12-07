#!/usr/bin/env bash
# Runs inside a fresh GCP GPU VM to install uv and sync holo-optimise + inference deps.
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

uv sync --extra inference
echo "[vm_setup] Environment ready: $(.venv/bin/python -c 'import torch; print(torch.__version__, "cuda=", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")')"
