#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q --upgrade transformers accelerate peft datasets pillow huggingface_hub hf_transfer flash-linear-attention bitsandbytes

cd /content/holo-optimise
find /content/holo-optimise -name '._*' -delete 2>/dev/null || true
export PYTHONPATH=/content/holo-optimise
export HF_XET_HIGH_PERFORMANCE=1

DRIVE_RUNS="/content/drive/MyDrive/holo-optimise-runs"
VENUS_9B_DIR="$DRIVE_RUNS/checkpoints/holo4_08b_from_venus2_9b"
HOLO4_27B_DIR="$DRIVE_RUNS/checkpoints/holo4_08b_from_holo4_27b"
HOLO4_35B_DIR="$DRIVE_RUNS/checkpoints/holo4_08b_from_holo4_35b"
SOUP_DIR="$DRIVE_RUNS/checkpoints/holo4_08b_triple_teacher_soup"
FINAL_GRPO_DIR="$DRIVE_RUNS/checkpoints/holo4_08b_final_grpo"

python3 -m harness.data --prepare all --verify

echo "=== 1. BUILD 4,500-SAMPLE MULTI-OS DATASET (REUSE IF CACHED) ==="
if [ ! -f data/train/holo4_multios_4k/train.jsonl ]; then
  python3 -m train.data_builder \
    --out-dir data/train/holo4_multios_4k \
    --max-samples 1000 \
    --os-atlas-linux 1800 \
    --os-atlas-macos 1200 \
    --max-area-ratio 0.008 \
    --min-width 1280
else
  echo "[cache] Reusing existing data/train/holo4_multios_4k/train.jsonl ($(wc -l < data/train/holo4_multios_4k/train.jsonl) samples)"
fi

echo "=== 2. TEACHER #1 (FASTEST & #1 SS-PRO 73.0%): inclusionAI/UI-Venus-2-9B (REUSE IF ALREADY SAVED) ==="
if [ ! -f "$VENUS_9B_DIR/merged_model/config.json" ]; then
  python3 -m train.distill_online \
    --student Hcompany/Holo-3.1-0.8B \
    --teacher inclusionAI/UI-Venus-2-9B \
    --mode lora --lora-r 64 --lora-alpha 128 \
    --kl-mode js --alpha-hit 0.65 --temperature 1.5 \
    --train-jsonl data/train/holo4_multios_4k/train.jsonl \
    --out-dir "$VENUS_9B_DIR" \
    --epochs 1 --lr 2e-5 --grad-accum 8 --save-every 150
else
  echo "[cache] Reusing completed $VENUS_9B_DIR/merged_model"
fi

M_VENUS="$VENUS_9B_DIR/merged_model"

echo "=== PROBE A (FAST BATCHED GPU): UI-VENUS-2-9B DISTILLED 0.8B ==="
python3 -m harness.eval_fast --model "$M_VENUS" --mode baseline --batch-size 16 --split dev_confirm --run-id devconfirm_holo4_08b_venus2
cp -r runs/evals/devconfirm_holo4_08b_venus2 "$DRIVE_RUNS/"

python3 -m harness.eval_fast --model "$M_VENUS" --mode baseline --batch-size 12 --split osworld_g --allow-test --run-id full_oswg_holo4_08b_venus2
cp -r runs/evals/full_oswg_holo4_08b_venus2 "$DRIVE_RUNS/"

python3 -m harness.eval_fast --model "$M_VENUS" --mode baseline --batch-size 8 --split screenspot_pro --allow-test --limit 200 --run-id sspro200_holo4_08b_venus2
cp -r runs/evals/sspro200_holo4_08b_venus2 "$DRIVE_RUNS/"

python3 -m harness.eval_fast --model "$M_VENUS" --mode recursive_zoom --batch-size 8 --split screenspot_pro --allow-test --limit 200 --run-id sspro200_holo4_08b_venus2_reczoom
cp -r runs/evals/sspro200_holo4_08b_venus2_reczoom "$DRIVE_RUNS/"

echo "=== 3. TEACHER #2 (85.2% OSWORLD): Hcompany/Holo4-27B (4-bit NF4) -> Holo-3.1-0.8B ==="
python3 -m train.distill_online \
  --student Hcompany/Holo-3.1-0.8B \
  --teacher Hcompany/Holo4-27B \
  --teacher-4bit \
  --mode lora --lora-r 64 --lora-alpha 128 \
  --kl-mode js --alpha-hit 0.65 --temperature 1.5 \
  --train-jsonl data/train/holo4_multios_4k/train.jsonl \
  --out-dir "$HOLO4_27B_DIR" \
  --epochs 1 --lr 2e-5 --grad-accum 8 --save-every 150

M_27B="$HOLO4_27B_DIR/merged_model"

python3 -m harness.eval --model "$M_27B" --strategy strategies.baseline:BaselineStrategy --split screenspot_pro --allow-test --limit 200 --run-id sspro200_holo4_08b_from27b
cp -r runs/evals/sspro200_holo4_08b_from27b "$DRIVE_RUNS/"

python3 -m harness.eval --model "$M_27B" --strategy strategies.upscaled_zoom:RecursiveUpscaledZoomStrategy --split screenspot_pro --allow-test --limit 200 --run-id sspro200_holo4_08b_from27b_reczoom
cp -r runs/evals/sspro200_holo4_08b_from27b_reczoom "$DRIVE_RUNS/"

echo "=== 4. MULTI-TEACHER MODEL SOUP (0.45 VENUS2-9B + 0.45 HOLO4-27B + 0.10 BASE) ==="
python3 -m train.merge_soup \
  --models "$M_VENUS" "$M_27B" Hcompany/Holo-3.1-0.8B \
  --weights 0.45 0.45 0.10 \
  --out-dir "$SOUP_DIR"

echo "=== 5. FINAL POLISH: CHUNKED GUI-G2 GAUSSIAN GRPO + 2x ZOOM CROPS (ZERO OOM!) ==="
python3 -m train.grpo \
  --model "$SOUP_DIR" \
  --train-jsonl data/train/holo4_multios_4k/train.jsonl \
  --out-dir "$FINAL_GRPO_DIR" \
  --group-size 8 --max-steps 400 --lr 5e-6 --kl-beta 0.05 --zoom-crop-prob 0.45 --save-every 100

FINAL_M="$FINAL_GRPO_DIR/grpo_merged_model"

echo "=== 6. OFFICIAL FULL 3-BENCHMARK EVALUATION OF HOLO4-0.8B (FAST BATCHED GPU) ==="
python3 -m harness.eval_fast --model "$FINAL_M" --mode baseline --batch-size 16 --split dev_confirm --run-id devconfirm_holo4_08b_final
cp -r runs/evals/devconfirm_holo4_08b_final "$DRIVE_RUNS/"

python3 -m harness.eval_fast --model "$FINAL_M" --mode baseline --batch-size 12 --split osworld_g --allow-test --run-id full_oswg_holo4_08b_final
cp -r runs/evals/full_oswg_holo4_08b_final "$DRIVE_RUNS/"

python3 -m harness.eval_fast --model "$FINAL_M" --mode recursive_zoom --batch-size 8 --split osworld_g --allow-test --run-id full_oswg_holo4_08b_final_reczoom
cp -r runs/evals/full_oswg_holo4_08b_final_reczoom "$DRIVE_RUNS/"

python3 -m harness.eval_fast --model "$FINAL_M" --mode baseline --batch-size 8 --split screenspot_pro --allow-test --run-id full_sspro_holo4_08b_final
cp -r runs/evals/full_sspro_holo4_08b_final "$DRIVE_RUNS/"

python3 -m harness.eval_fast --model "$FINAL_M" --mode recursive_zoom --batch-size 8 --split screenspot_pro --allow-test --run-id full_sspro_holo4_08b_final_reczoom
cp -r runs/evals/full_sspro_holo4_08b_final_reczoom "$DRIVE_RUNS/"

echo "HOLO4-0.8B COMPLETE!"
