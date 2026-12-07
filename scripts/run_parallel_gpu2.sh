#!/usr/bin/env bash
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q --upgrade transformers accelerate peft datasets pillow huggingface_hub hf_transfer flash-linear-attention

mkdir -p /content/holo-optimise
tar -xzf /content/drive/MyDrive/holo-optimise-runs/holo-optimise.tar.gz -C /content/holo-optimise
cd /content/holo-optimise
find /content/holo-optimise -name '._*' -delete 2>/dev/null || true
export PYTHONPATH=/content/holo-optimise
export HF_XET_HIGH_PERFORMANCE=1

DRIVE_RUNS="/content/drive/MyDrive/holo-optimise-runs"
SOUP_W1="$DRIVE_RUNS/checkpoints/holo08b_soup_w1_base"
GRPO_SOUP_DIR="$DRIVE_RUNS/checkpoints/holo08b_gpu2_grpo_deltanet"

# Auto-tune batch size to GPU VRAM (works cleanly on T4 15GB, L4 24GB, A100 40GB, H100 80GB!)
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "${VRAM_MB:-15000}" -ge 35000 ]; then
  BS_PRO=8; BS_STD=12
elif [ "${VRAM_MB:-15000}" -ge 20000 ]; then
  BS_PRO=4; BS_STD=8
else
  BS_PRO=2; BS_STD=4
fi
echo "[gpu2] Detected VRAM=${VRAM_MB} MiB -> BS_PRO=${BS_PRO}, BS_STD=${BS_STD}"

if [ ! -f data/splits/manifest.json ]; then
  python3 -m harness.data --prepare all --verify
else
  python3 -m harness.data --verify
fi

echo "=== GPU2 TEST 1: MODEL SOUP (58.5%) + OPTIMIZED RECURSIVE ZOOM (SS-PRO n=200) ==="
python3 -m harness.eval_fast \
  --model "$SOUP_W1" --mode recursive_zoom --batch-size "$BS_PRO" \
  --split screenspot_pro --allow-test --limit 200 \
  --run-id sspro200_08b_soup_plus_reczoom_v2
cp -r runs/evals/sspro200_08b_soup_plus_reczoom_v2 "$DRIVE_RUNS/"

echo "=== GPU2 TEST 2: INTACT 0.8B + OPTIMIZED RECURSIVE ZOOM v2 (SS-PRO n=200, WITH 4% GUARD & EARLY-STOP) ==="
python3 -m harness.eval_fast \
  --model Hcompany/Holo-3.1-0.8B --mode recursive_zoom --batch-size "$BS_PRO" \
  --split screenspot_pro --allow-test --limit 200 \
  --run-id sspro200_08b_reczoom_v2
cp -r runs/evals/sspro200_08b_reczoom_v2 "$DRIVE_RUNS/"

echo "=== GPU2 TEST 3: FULL OSWORLD-G (n=470) WITH OPTIMIZED RECURSIVE ZOOM v2 ==="
python3 -m harness.eval_fast \
  --model Hcompany/Holo-3.1-0.8B --mode recursive_zoom --batch-size "$BS_STD" \
  --split osworld_g --allow-test \
  --run-id full_oswg_08b_reczoom_v2
cp -r runs/evals/full_oswg_08b_reczoom_v2 "$DRIVE_RUNS/"

echo "=== GPU2 TEST 4: FULL SCREENSPOT-PRO (n=1581) WITH OPTIMIZED RECURSIVE ZOOM v2 ==="
python3 -m harness.eval_fast \
  --model Hcompany/Holo-3.1-0.8B --mode recursive_zoom --batch-size "$BS_PRO" \
  --split screenspot_pro --allow-test \
  --run-id full_sspro_08b_reczoom_v2
cp -r runs/evals/full_sspro_08b_reczoom_v2 "$DRIVE_RUNS/"

echo "=== GPU2 TEST 5: LATENCY PARETO WITH FLASH-LINEAR-ATTENTION ==="
python3 scripts/bench_latency.py \
  --model Hcompany/Holo-3.1-0.8B --split dev_confirm --limit 33 --warmup 3 \
  --edges 1920,1536,1280,1024 \
  --out "$DRIVE_RUNS/latency_08b_gpu2_pareto.json"

echo "=== GPU2 TEST 6: GUI-G2 GAUSSIAN GRPO (FULL QWEN3.5 DELTANET + PATCHMERGER LORA) ON MODEL SOUP ==="
python3 -m train.data_builder \
  --out-dir data/train/gpu2_grpo_linux \
  --max-samples 800 --os-atlas-linux 1200 --max-area-ratio 0.008 --min-width 1280

python3 -m train.grpo \
  --model "$SOUP_W1" \
  --train-jsonl data/train/gpu2_grpo_linux/train.jsonl \
  --out-dir "$GRPO_SOUP_DIR" \
  --group-size 8 --max-steps 300 --lr 5e-6 --kl-beta 0.05 --zoom-crop-prob 0.45 --save-every 100

GRPO_M="$GRPO_SOUP_DIR/grpo_merged_model"
python3 -m harness.eval_fast --model "$GRPO_M" --mode baseline --batch-size "$BS_PRO" --split screenspot_pro --allow-test --limit 200 --run-id sspro200_gpu2_grpo_deltanet
cp -r runs/evals/sspro200_gpu2_grpo_deltanet "$DRIVE_RUNS/"

python3 -m harness.eval_fast --model "$GRPO_M" --mode recursive_zoom --batch-size "$BS_PRO" --split screenspot_pro --allow-test --limit 200 --run-id sspro200_gpu2_grpo_deltanet_reczoom
cp -r runs/evals/sspro200_gpu2_grpo_deltanet_reczoom "$DRIVE_RUNS/"

echo "GPU2 PARALLEL SUITE COMPLETE!"
