#!/usr/bin/env bash
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q --upgrade transformers accelerate peft datasets pillow huggingface_hub hf_transfer flash-linear-attention

cd /content/holo-optimise
find /content/holo-optimise -name '._*' -delete 2>/dev/null || true
export PYTHONPATH=/content/holo-optimise
export HF_HUB_ENABLE_HF_TRANSFER=1

DRIVE_RUNS="/content/drive/MyDrive/holo-optimise-runs"
WAVE1_MODEL="$DRIVE_RUNS/checkpoints/holo08b_wave1_fullft/merged_model"
WAVE2_DIR="$DRIVE_RUNS/checkpoints/holo08b_wave2_grpo_v2"

python3 -m harness.data --prepare all --verify

echo "=== 1. EVAL WAVE 1 FULL-FT ON ALL 3 BENCHMARKS ==="
python3 -m harness.eval --model "$WAVE1_MODEL" --strategy strategies.baseline:BaselineStrategy --split dev_confirm --run-id devconfirm_08b_wave1_fullft
cp -r runs/evals/devconfirm_08b_wave1_fullft "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE1_MODEL" --strategy strategies.baseline:BaselineStrategy --split osworld_g --allow-test --run-id full_oswg_08b_wave1_fullft
cp -r runs/evals/full_oswg_08b_wave1_fullft "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE1_MODEL" --strategy strategies.baseline:BaselineStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_wave1_fullft
cp -r runs/evals/full_sspro_08b_wave1_fullft "$DRIVE_RUNS/"

echo "=== 2. LATENCY BENCHMARK WITH FLASH-LINEAR-ATTENTION ==="
python3 scripts/bench_latency.py --model "$WAVE1_MODEL" --split dev_confirm --limit 33 --warmup 3 --edges 1920,1536,1280,1024 --out "$DRIVE_RUNS/latency_08b_fastkernels_pareto.json"

echo "=== 3. BUILD HARD TRAINING SET & RUN FIXED WAVE 2 GUI-G2 GRPO ==="
python3 -m train.data_builder --out-dir data/train/wave2_grpo --max-samples 1200 --max-area-ratio 0.005
python3 -m train.grpo \
  --model "$WAVE1_MODEL" \
  --train-jsonl data/train/wave2_grpo/train.jsonl \
  --out-dir "$WAVE2_DIR" \
  --group-size 8 \
  --max-steps 400 \
  --lr 5e-6 \
  --kl-beta 0.04 \
  --save-every 100

WAVE2_MODEL="$WAVE2_DIR/grpo_merged_model"

echo "=== 4. EVAL WAVE 2 GRPO ON ALL 3 BENCHMARKS ==="
python3 -m harness.eval --model "$WAVE2_MODEL" --strategy strategies.baseline:BaselineStrategy --split dev_confirm --run-id devconfirm_08b_wave2_grpo
cp -r runs/evals/devconfirm_08b_wave2_grpo "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE2_MODEL" --strategy strategies.baseline:BaselineStrategy --split osworld_g --allow-test --run-id full_oswg_08b_wave2_grpo
cp -r runs/evals/full_oswg_08b_wave2_grpo "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE2_MODEL" --strategy strategies.baseline:BaselineStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_wave2_grpo
cp -r runs/evals/full_sspro_08b_wave2_grpo "$DRIVE_RUNS/"

echo "=== 5. EVAL WAVE 2 GRPO WITH TRAINED ZOOM-IN (HUZZLEWORLD) ==="
python3 -m harness.eval --model "$WAVE2_MODEL" --strategy strategies.trained_zoom:TrainedZoomStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_wave2_grpo_zoom
cp -r runs/evals/full_sspro_08b_wave2_grpo_zoom "$DRIVE_RUNS/"

echo "ALL DONE!"
