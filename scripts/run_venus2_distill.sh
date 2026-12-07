#!/usr/bin/env bash
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q --upgrade transformers accelerate peft datasets pillow huggingface_hub hf_transfer flash-linear-attention

cd /content/holo-optimise
find /content/holo-optimise -name '._*' -delete 2>/dev/null || true
export PYTHONPATH=/content/holo-optimise
export HF_XET_HIGH_PERFORMANCE=1

DRIVE_RUNS="/content/drive/MyDrive/holo-optimise-runs"
VENUS_DIR="$DRIVE_RUNS/checkpoints/holo08b_distill_venus2_9b"
GRPO_DIR="$DRIVE_RUNS/checkpoints/holo08b_venus2_plus_grpo"
SOUP_DIR="$DRIVE_RUNS/checkpoints/holo08b_venus2_soup"

python3 -m harness.data --prepare all --verify

echo "=== 1. BUILD MULTI-OS CLEAN DATASET (OS-ATLAS LINUX + SHOWUI TINY ICONS) ==="
python3 -m train.data_builder \
  --out-dir data/train/multios_venus \
  --max-samples 1200 \
  --os-atlas-linux 1800 \
  --max-area-ratio 0.008 \
  --min-width 1280

echo "=== 2. CROSS-COMPANY GT-GATED JS-KL DISTILLATION: inclusionAI/UI-Venus-2-9B (73.0% SS-Pro) -> Holo-3.1-0.8B ==="
python3 -m train.distill_online \
  --student Hcompany/Holo-3.1-0.8B \
  --teacher inclusionAI/UI-Venus-2-9B \
  --mode lora --lora-r 64 --lora-alpha 128 \
  --kl-mode js --alpha-hit 0.65 --temperature 1.5 \
  --train-jsonl data/train/multios_venus/train.jsonl \
  --out-dir "$VENUS_DIR" \
  --epochs 2 --lr 2e-5 --grad-accum 8 --save-every 150

VENUS_MODEL="$VENUS_DIR/merged_model"

echo "=== 3. FAST PROBE EVAL OF UI-VENUS-2-9B DISTILLED 0.8B ==="
python3 -m harness.eval --model "$VENUS_MODEL" --strategy strategies.baseline:BaselineStrategy --split dev_confirm --run-id devconfirm_08b_venus2_distill
cp -r runs/evals/devconfirm_08b_venus2_distill "$DRIVE_RUNS/"

python3 -m harness.eval --model "$VENUS_MODEL" --strategy strategies.baseline:BaselineStrategy --split osworld_g --allow-test --run-id full_oswg_08b_venus2_distill
cp -r runs/evals/full_oswg_08b_venus2_distill "$DRIVE_RUNS/"

python3 -m harness.eval --model "$VENUS_MODEL" --strategy strategies.baseline:BaselineStrategy --split screenspot_pro --allow-test --limit 200 --run-id sspro200_08b_venus2_distill
cp -r runs/evals/sspro200_08b_venus2_distill "$DRIVE_RUNS/"

python3 -m harness.eval --model "$VENUS_MODEL" --strategy strategies.upscaled_zoom:UpscaledZoomStrategy --split screenspot_pro --allow-test --limit 200 --run-id sspro200_08b_venus2_distill_zoom
cp -r runs/evals/sspro200_08b_venus2_distill_zoom "$DRIVE_RUNS/"

echo "=== 4. GUI-G2 GAUSSIAN GRPO ON TOP OF UI-VENUS-2 DISTILLED 0.8B ==="
python3 -m train.grpo \
  --model "$VENUS_MODEL" \
  --train-jsonl data/train/multios_venus/train.jsonl \
  --out-dir "$GRPO_DIR" \
  --group-size 8 --max-steps 400 --lr 5e-6 --kl-beta 0.05 --zoom-crop-prob 0.45 --save-every 100

FINAL_MODEL="$GRPO_DIR/grpo_merged_model"

echo "=== 5. FULL 3-BENCHMARK EVAL + MODEL SOUP ==="
python3 -m harness.eval --model "$FINAL_MODEL" --strategy strategies.baseline:BaselineStrategy --split dev_confirm --run-id devconfirm_08b_venus2_grpo
cp -r runs/evals/devconfirm_08b_venus2_grpo "$DRIVE_RUNS/"

python3 -m harness.eval --model "$FINAL_MODEL" --strategy strategies.baseline:BaselineStrategy --split osworld_g --allow-test --run-id full_oswg_08b_venus2_grpo
cp -r runs/evals/full_oswg_08b_venus2_grpo "$DRIVE_RUNS/"

python3 -m harness.eval --model "$FINAL_MODEL" --strategy strategies.baseline:BaselineStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_venus2_grpo
cp -r runs/evals/full_sspro_08b_venus2_grpo "$DRIVE_RUNS/"

python3 -m harness.eval --model "$FINAL_MODEL" --strategy strategies.upscaled_zoom:UpscaledZoomStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_venus2_grpo_zoom
cp -r runs/evals/full_sspro_08b_venus2_grpo_zoom "$DRIVE_RUNS/"

python3 -m train.merge_soup --models "$FINAL_MODEL" Hcompany/Holo-3.1-0.8B --weights 0.70 0.30 --out-dir "$SOUP_DIR"
python3 -m harness.eval --model "$SOUP_DIR" --strategy strategies.upscaled_zoom:UpscaledZoomStrategy --split screenspot_pro --allow-test --run-id full_sspro_08b_venus2_soup_zoom
cp -r runs/evals/full_sspro_08b_venus2_soup_zoom "$DRIVE_RUNS/"

echo "CROSS-COMPANY UI-VENUS-2-9B -> HOLO-3.1-0.8B DISTILLATION COMPLETE!"
