#!/usr/bin/env bash
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q --upgrade transformers accelerate peft datasets pillow huggingface_hub hf_transfer flash-linear-attention

cd /content/holo-optimise
find /content/holo-optimise -name '._*' -delete 2>/dev/null || true
export PYTHONPATH=/content/holo-optimise
export HF_XET_HIGH_PERFORMANCE=1

DRIVE_RUNS="/content/drive/MyDrive/holo-optimise-runs"
WAVE1_CLEAN="$DRIVE_RUNS/checkpoints/holo08b_wave1_clean/merged_model"
SOUP_W1_DIR="$DRIVE_RUNS/checkpoints/holo08b_soup_w1_base"
GRPO_INTACT_DIR="$DRIVE_RUNS/checkpoints/holo08b_grpo_intact_multios"

python3 -m harness.data --prepare all --verify

echo "=== PROBE 1 (3 MIN): 2x-UPSCALED CONFIDENCE-GATED ZOOM ON INTACT HOLO-3.1-0.8B ==="
python3 -m harness.eval \
  --model Hcompany/Holo-3.1-0.8B \
  --strategy strategies.upscaled_zoom:UpscaledZoomStrategy \
  --split screenspot_pro --allow-test --limit 200 \
  --run-id sspro200_08b_upscaled_zoom
cp -r runs/evals/sspro200_08b_upscaled_zoom "$DRIVE_RUNS/"

echo "=== PROBE 2 (3 MIN): RECURSIVE 2x->2.5x SUPER-RES ZOOM ON INTACT HOLO-3.1-0.8B ==="
python3 -m harness.eval \
  --model Hcompany/Holo-3.1-0.8B \
  --strategy strategies.upscaled_zoom:RecursiveUpscaledZoomStrategy \
  --split screenspot_pro --allow-test --limit 200 \
  --run-id sspro200_08b_recursive_zoom
cp -r runs/evals/sspro200_08b_recursive_zoom "$DRIVE_RUNS/"

echo "=== PROBE 3 (3 MIN): FREE MODEL SOUP (0.5 WAVE1_CLEAN + 0.5 BASE) ==="
python3 -m train.merge_soup \
  --models "$WAVE1_CLEAN" Hcompany/Holo-3.1-0.8B \
  --weights 0.5 0.5 \
  --out-dir "$SOUP_W1_DIR"

python3 -m harness.eval \
  --model "$SOUP_W1_DIR" \
  --strategy strategies.baseline:BaselineStrategy \
  --split screenspot_pro --allow-test --limit 200 \
  --run-id sspro200_08b_soup_w1_base
cp -r runs/evals/sspro200_08b_soup_w1_base "$DRIVE_RUNS/"

echo "=== STAGE 4 (5 MIN): BUILD MULTI-OS CLEAN DATASET (OS-ATLAS LINUX + SHOWUI TINY) ==="
python3 -m train.data_builder \
  --out-dir data/train/multios_grpo \
  --max-samples 1000 \
  --os-atlas-linux 1500 \
  --max-area-ratio 0.008 \
  --min-width 1280

echo "=== STAGE 5 (25 MIN): PURE GUI-G2 GRPO ON INTACT HOLO-3.1-0.8B (KL-ANCHORED + 2x ZOOM CROPS) ==="
python3 -m train.grpo \
  --model Hcompany/Holo-3.1-0.8B \
  --train-jsonl data/train/multios_grpo/train.jsonl \
  --out-dir "$GRPO_INTACT_DIR" \
  --group-size 8 \
  --max-steps 400 \
  --lr 5e-6 \
  --kl-beta 0.05 \
  --zoom-crop-prob 0.45 \
  --save-every 100

GRPO_MODEL="$GRPO_INTACT_DIR/grpo_merged_model"

echo "=== STAGE 6: EVAL GRPO INTACT MULTI-OS ON ALL 3 BENCHMARKS (1-PASS & 2x-UPSCALED ZOOM) ==="
python3 -m harness.eval --model "$GRPO_MODEL" --strategy strategies.baseline:BaselineStrategy --split dev_confirm --run-id devconfirm_08b_grpo_intact
cp -r runs/evals/devconfirm_08b_grpo_intact "$DRIVE_RUNS/"

python3 -m harness.eval --model "$GRPO_MODEL" --strategy strategies.baseline:BaselineStrategy --split osworld_g --allow-test --run-id full_oswg_08b_grpo_intact
cp -r runs/evals/full_oswg_08b_grpo_intact "$DRIVE_RUNS/"

python3 -m harness.eval --model "$GRPO_MODEL" --strategy strategies.baseline:BaselineStrategy --split screenspot_pro --allow-test --limit 200 --run-id sspro200_08b_grpo_intact
cp -r runs/evals/sspro200_08b_grpo_intact "$DRIVE_RUNS/"

python3 -m harness.eval --model "$GRPO_MODEL" --strategy strategies.upscaled_zoom:UpscaledZoomStrategy --split screenspot_pro --allow-test --limit 200 --run-id sspro200_08b_grpo_intact_zoom
cp -r runs/evals/sspro200_08b_grpo_intact_zoom "$DRIVE_RUNS/"

python3 -m harness.eval --model "$GRPO_MODEL" --strategy strategies.upscaled_zoom:UpscaledZoomStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_grpo_intact_zoom
cp -r runs/evals/full_sspro_08b_grpo_intact_zoom "$DRIVE_RUNS/"

echo "EXPLOSION PIPELINE COMPLETE!"
