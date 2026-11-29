#!/usr/bin/env bash
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q --upgrade transformers accelerate peft datasets pillow huggingface_hub hf_transfer flash-linear-attention

cd /content/holo-optimise
find /content/holo-optimise -name '._*' -delete 2>/dev/null || true
export PYTHONPATH=/content/holo-optimise
export HF_XET_HIGH_PERFORMANCE=1

DRIVE_RUNS="/content/drive/MyDrive/holo-optimise-runs"
WAVE1_DIR="$DRIVE_RUNS/checkpoints/holo08b_wave1_clean"
WAVE2_DIR="$DRIVE_RUNS/checkpoints/holo08b_wave2_grpo_clean"
SOUP_DIR="$DRIVE_RUNS/checkpoints/holo08b_wave2_soup"

python3 -m harness.data --prepare all --verify

echo "=== 1. BUILD CLEAN SHOWUI-DESKTOP (FIXED [0,1]->PIXEL BBOXES) ==="
python3 -m train.data_builder \
  --out-dir data/train/wave1_clean \
  --max-samples 2500 \
  --max-area-ratio 0.01 \
  --min-width 1280

echo "=== SANITY CHECK FIRST 3 SAMPLES (MUST BE REAL PIXEL BBOXES) ==="
head -n 3 data/train/wave1_clean/train.jsonl

echo "=== 2. CLEAN WAVE 1 FULL-FT (ViT + LLM + HUZZLEWORLD ZOOM CROP + ANTI-GRID) ==="
python3 -m train.sft_lora \
  --mode full \
  --model Hcompany/Holo-3.1-0.8B \
  --train-jsonl data/train/wave1_clean/train.jsonl \
  --out-dir "$WAVE1_DIR" \
  --epochs 2 \
  --lr 1.5e-5 \
  --vit-lr 3e-6 \
  --grad-accum 8 \
  --max-image-edge 1920 \
  --save-every 200

WAVE1_MODEL="$WAVE1_DIR/merged_model"

echo "=== 3. EVAL CLEAN WAVE 1 ON ALL 3 BENCHMARKS ==="
python3 -m harness.eval --model "$WAVE1_MODEL" --strategy strategies.baseline:BaselineStrategy --split dev_confirm --run-id devconfirm_08b_wave1_clean
cp -r runs/evals/devconfirm_08b_wave1_clean "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE1_MODEL" --strategy strategies.baseline:BaselineStrategy --split osworld_g --allow-test --run-id full_oswg_08b_wave1_clean
cp -r runs/evals/full_oswg_08b_wave1_clean "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE1_MODEL" --strategy strategies.baseline:BaselineStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_wave1_clean
cp -r runs/evals/full_sspro_08b_wave1_clean "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE1_MODEL" --strategy strategies.trained_zoom:TrainedZoomStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_wave1_clean_zoom
cp -r runs/evals/full_sspro_08b_wave1_clean_zoom "$DRIVE_RUNS/"

echo "=== 4. WAVE 2 GUI-G2 ADAPTIVE GAUSSIAN GRPO (FIXED QWEN3.5 ROPE) ==="
python3 -m train.grpo \
  --model "$WAVE1_MODEL" \
  --train-jsonl data/train/wave1_clean/train.jsonl \
  --out-dir "$WAVE2_DIR" \
  --group-size 8 \
  --max-steps 400 \
  --lr 5e-6 \
  --kl-beta 0.04 \
  --save-every 100

WAVE2_MODEL="$WAVE2_DIR/grpo_merged_model"

echo "=== 5. EVAL WAVE 2 GRPO ON ALL 3 BENCHMARKS + TRAINED ZOOM ==="
python3 -m harness.eval --model "$WAVE2_MODEL" --strategy strategies.baseline:BaselineStrategy --split dev_confirm --run-id devconfirm_08b_wave2_clean
cp -r runs/evals/devconfirm_08b_wave2_clean "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE2_MODEL" --strategy strategies.baseline:BaselineStrategy --split osworld_g --allow-test --run-id full_oswg_08b_wave2_clean
cp -r runs/evals/full_oswg_08b_wave2_clean "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE2_MODEL" --strategy strategies.baseline:BaselineStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_wave2_clean
cp -r runs/evals/full_sspro_08b_wave2_clean "$DRIVE_RUNS/"

python3 -m harness.eval --model "$WAVE2_MODEL" --strategy strategies.trained_zoom:TrainedZoomStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_wave2_clean_zoom
cp -r runs/evals/full_sspro_08b_wave2_clean_zoom "$DRIVE_RUNS/"

echo "=== 6. MODEL SOUP (0.65 WAVE2 + 0.35 BASE) & EVAL ==="
python3 -m train.merge_soup \
  --models "$WAVE2_MODEL" Hcompany/Holo-3.1-0.8B \
  --weights 0.65 0.35 \
  --out-dir "$SOUP_DIR"

python3 -m harness.eval --model "$SOUP_DIR" --strategy strategies.baseline:BaselineStrategy --split dev_confirm --run-id devconfirm_08b_wave2_soup
cp -r runs/evals/devconfirm_08b_wave2_soup "$DRIVE_RUNS/"

python3 -m harness.eval --model "$SOUP_DIR" --strategy strategies.baseline:BaselineStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_wave2_soup
cp -r runs/evals/full_sspro_08b_wave2_soup "$DRIVE_RUNS/"

echo "ALL CLEAN WAVE 1 + WAVE 2 + SOUP DONE!"
