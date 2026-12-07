#!/usr/bin/env bash
# Launch a GCP Spot GPU VM, run one holo-optimise job, pull runs/evals back, and DELETE the VM.
# Guarantees zero idle GPU spend via EXIT trap + pre-flight budget check (infra/budget.py).
#
# Usage:
#   GCP_PROJECT=<project-id> ./infra/run.sh \
#     --gpu l4 --zone us-central1-a --max-hours 1.0 \
#     --cmd ".venv/bin/python -m harness.eval --model Hcompany/Holo-3.1-0.8B --split screenspot_pro --allow-test"

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

GPU_TYPE="l4"
ZONE="${GCP_ZONE:-us-central1-a}"
PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null || true)}"
MAX_HOURS="1.0"
JOB_CMD=""
RUN_NAME="holo-$(date +%Y%m%d-%H%M%S)"
KEEP_VM="0"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU_TYPE="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;
    --project) PROJECT="$2"; shift 2 ;;
    --max-hours) MAX_HOURS="$2"; shift 2 ;;
    --name) RUN_NAME="$2"; shift 2 ;;
    --cmd) JOB_CMD="$2"; shift 2 ;;
    --keep-vm) KEEP_VM="1"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$PROJECT" || "$PROJECT" == "(unset)" ]]; then
  echo "ERROR: set GCP_PROJECT or pass --project <id> (run: gcloud config set project <id>)" >&2
  exit 1
fi
if [[ -z "$JOB_CMD" ]]; then
  echo "ERROR: --cmd is required" >&2
  exit 1
fi

# Map GPU tier to GCP machine type and conservative spot hourly rate (USD).
case "$GPU_TYPE" in
  l4)
    MACHINE_TYPE="g2-standard-8"
    ACCEL_FLAGS=""
    HOURLY_USD="0.50"
    ;;
  a100)
    MACHINE_TYPE="a2-highgpu-1g"
    ACCEL_FLAGS="--accelerator=type=nvidia-tesla-a100,count=1"
    HOURLY_USD="2.50"
    ;;
  a100-80g)
    MACHINE_TYPE="a2-ultragpu-1g"
    ACCEL_FLAGS="--accelerator=type=nvidia-a100-80gb,count=1"
    HOURLY_USD="3.10"
    ;;
  *)
    echo "ERROR: unsupported --gpu '$GPU_TYPE' (use l4, a100, or a100-80g)" >&2
    exit 1
    ;;
esac

EST_USD="$(.venv/bin/python -c "print(round(float('$MAX_HOURS') * float('$HOURLY_USD'), 4))")"
echo "[budget] Pre-flight check: max ${MAX_HOURS}h on ${GPU_TYPE} spot (~${EST_USD} USD)"
.venv/bin/python -c "from infra import budget; rem = budget.check_can_spend(${EST_USD}); print(f'[budget] OK, remaining after cap: \${rem:.2f}')"

VM_NAME="holo-spot-$(date +%H%M%S)"
START_TS="$(date +%s)"

cleanup() {
  local exit_code=$?
  local end_ts
  end_ts="$(date +%s)"
  local dur_s=$(( end_ts - START_TS ))
  local actual_usd
  actual_usd="$(.venv/bin/python -c "print(round((${dur_s} / 3600.0) * float('${HOURLY_USD}'), 4))")"
  if [[ "$KEEP_VM" == "0" ]]; then
    echo "[gcp] Deleting spot VM ${VM_NAME} in ${ZONE}..."
    gcloud compute instances delete "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --quiet >/dev/null 2>&1 || true
  else
    echo "[gcp] --keep-vm set; remember to delete ${VM_NAME} manually!"
  fi
  .venv/bin/python -c "from infra import budget; budget.record_spend('${RUN_NAME}', ${actual_usd}, gpu='${GPU_TYPE}-spot', duration_s=${dur_s}, notes='gcp spot run')" || true
  echo "[budget] Recorded ${dur_s}s (~${actual_usd} USD) for ${RUN_NAME}"
  exit "$exit_code"
}
trap cleanup EXIT

echo "[gcp] Creating Spot VM ${VM_NAME} (${MACHINE_TYPE}, zone=${ZONE}, project=${PROJECT})..."
# shellcheck disable=SC2086
gcloud compute instances create "$VM_NAME" \
  --project="$PROJECT" \
  --zone="$ZONE" \
  --machine-type="$MACHINE_TYPE" \
  $ACCEL_FLAGS \
  --provisioning-model=SPOT \
  --instance-termination-action=DELETE \
  --maintenance-policy=TERMINATE \
  --boot-disk-size=150GB \
  --boot-disk-type=pd-balanced \
  --image-family=pytorch-2-7-cu128-ubuntu-2204-nvidia-570 \
  --image-project=deeplearning-platform-release \
  --scopes=https://www.googleapis.com/auth/cloud-platform \
  --metadata=install-nvidia-driver=True

echo "[gcp] Waiting for SSH on ${VM_NAME}..."
for i in $(seq 1 30); do
  if gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --command="nvidia-smi --query-gpu=name,memory.total --format=csv,noheader" 2>/dev/null; then
    break
  fi
  sleep 5
done

echo "[gcp] Syncing code (excluding .venv, data/raw, runs)..."
tar czf "/tmp/${RUN_NAME}.tar.gz" \
  --exclude='.venv' --exclude='data/raw' --exclude='runs' --exclude='.git' --exclude='__pycache__' .
gcloud compute scp "/tmp/${RUN_NAME}.tar.gz" "${VM_NAME}:~/holo-optimise.tar.gz" --project="$PROJECT" --zone="$ZONE"
rm -f "/tmp/${RUN_NAME}.tar.gz"

echo "[gcp] Bootstrapping environment and executing job..."
gcloud compute ssh "$VM_NAME" --project="$PROJECT" --zone="$ZONE" --command="
  set -euo pipefail
  mkdir -p ~/holo-optimise
  tar xzf ~/holo-optimise.tar.gz -C ~/holo-optimise
  cd ~/holo-optimise
  bash infra/vm_setup.sh
  timeout $(( $(.venv/bin/python -c "print(int(float('$MAX_HOURS') * 3600))") )) bash -lc $(printf '%q' "$JOB_CMD")
"

echo "[gcp] Pulling runs/evals back to local workspace..."
mkdir -p "$REPO_ROOT/runs/evals"
gcloud compute scp --recurse "${VM_NAME}:~/holo-optimise/runs/evals/*" "$REPO_ROOT/runs/evals/" --project="$PROJECT" --zone="$ZONE" || true
echo "[gcp] Done. Results saved under runs/evals/."
