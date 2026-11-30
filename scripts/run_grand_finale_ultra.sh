#!/usr/bin/env bash
# Grand Finale Ultra Pipeline (A100-80GB & L4 parallel roles):
#   Role 1 (`ultra_eval` on A100-80GB):
#     A. Build `v2_opd_35b_qk75`, `ultra_v2_qk75` (4-way V2-27B+V2-35B+RLOO+Venus2 TIES + QK75),
#        and `ultra_v2_qk85` (2-way V2-27B+V2-35B TIES + QK85).
#     B. Benchmark all champions (`1pass`, `zoom_consistency`, `reground`) on `dev_confirm`,
#        `osworld_g`, and `sspro200` (Seed-42).
#     C. Run Om Labs Multi-Specialist Zoom-Consistency Router on `sspro200` & `full_oswg`.
#     D. GroundGUI D2RL Stage 2: 350 steps unbiased RLOO + GUI-G^2 on top of `ultra_v2_qk75`
#        -> `holo4_08b_ultra_d2rl_rloo` + full benchmark suite.
#     E. FULL `ScreenSpot-Pro` (`n=1,581`) with `--mode zoom_consistency` on `ultra_v2_qk75`,
#        `v2opd35_qk75`, and `ultra_d2rl_rloo` -> FULL `1,581` Zoom-Consistency Router!
#
#   Role 2 (`zc_full_1581` on L4-22.5GB):
#     Run FULL `ScreenSpot-Pro` (`n=1,581`) with `--mode zoom_consistency` on `v2opd27_qk75`
#     and `Hcompany/Holo-3.1-0.8B` (Base) in parallel so the FULL `1,581` router has 5 specialists!

set -euo pipefail

ROLE="${1:-ultra_eval}"
DRIVE_ROOT="/content/drive/MyDrive/holo-optimise-runs"
CKPT_ROOT="${DRIVE_ROOT}/checkpoints"
REPO="/content/Holo-optimise"
# Use local NVMe cache to avoid 0-byte Drive FUSE race conditions across concurrent Colab VMs
export HF_HOME="/content/hf_cache"
export PYTHONPATH="${REPO}"

mkdir -p "${DRIVE_ROOT}" "${CKPT_ROOT}" "${HF_HOME}"

if [ -f "${DRIVE_ROOT}/holo-optimise.tar.gz" ]; then
  mkdir -p "${REPO}"
  tar -xzf "${DRIVE_ROOT}/holo-optimise.tar.gz" -C "${REPO}"
fi
cd "${REPO}"

if [ ! -f "${REPO}/data/splits/test/osworld_g.jsonl" ] || [ ! -d "${REPO}/data/images" ]; then
  python3 -m harness.data --prepare all
fi

sync_run() {
  local rid="$1"
  if [ -d "${REPO}/runs/evals/${rid}" ]; then
    rm -rf "${DRIVE_ROOT}/${rid}"
    cp -r "${REPO}/runs/evals/${rid}" "${DRIVE_ROOT}/${rid}"
  fi
}

eval_model_suite() {
  local model_path="$1"
  local tag="$2"
  local bs="${3:-8}"

  if [ ! -f "${DRIVE_ROOT}/devconfirm_${tag}_1pass/report.json" ]; then
    python3 -m harness.eval_fast --model "${model_path}" --split dev_confirm --mode baseline --batch-size "${bs}" --run-id "devconfirm_${tag}_1pass"
    sync_run "devconfirm_${tag}_1pass"
  fi
  if [ ! -f "${DRIVE_ROOT}/full_oswg_${tag}_1pass/report.json" ]; then
    python3 -m harness.eval_fast --model "${model_path}" --split osworld_g --allow-test --mode baseline --batch-size "${bs}" --run-id "full_oswg_${tag}_1pass"
    sync_run "full_oswg_${tag}_1pass"
  fi
  if [ ! -f "${DRIVE_ROOT}/full_oswg_${tag}_zc/report.json" ]; then
    python3 -m harness.eval_fast --model "${model_path}" --split osworld_g --allow-test --mode zoom_consistency --batch-size "${bs}" --run-id "full_oswg_${tag}_zc"
    sync_run "full_oswg_${tag}_zc"
  fi
  if [ ! -f "${DRIVE_ROOT}/sspro200_seed42_${tag}_1pass/report.json" ]; then
    python3 -m harness.eval_fast --model "${model_path}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode baseline --batch-size "${bs}" --run-id "sspro200_seed42_${tag}_1pass"
    sync_run "sspro200_seed42_${tag}_1pass"
  fi
  if [ ! -f "${DRIVE_ROOT}/sspro200_seed42_${tag}_zc/report.json" ]; then
    python3 -m harness.eval_fast --model "${model_path}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode zoom_consistency --batch-size "${bs}" --run-id "sspro200_seed42_${tag}_zc"
    sync_run "sspro200_seed42_${tag}_zc"
  fi
}

M_V2_27B="${CKPT_ROOT}/holo4_08b_v2_opd_27b/merged_model"
M_V2_27B_QK="${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75"
M_V2_35B="${CKPT_ROOT}/holo4_08b_v2_opd_35b/merged_model"
M_V2_35B_QK="${CKPT_ROOT}/holo4_08b_v2_opd_35b_qk75"
M_RLOO="${CKPT_ROOT}/holo4_08b_holo27b_rloo/grpo_merged_model"
M_VENUS="${CKPT_ROOT}/holo4_08b_from_venus2_9b/merged_model"
M_ULTRA="${CKPT_ROOT}/holo4_08b_ultra_v2_qk75"
M_ULTRA_85="${CKPT_ROOT}/holo4_08b_ultra_v2_qk85"
M_D2RL="${CKPT_ROOT}/holo4_08b_ultra_d2rl_rloo"

if [ "${ROLE}" = "ultra_eval" ]; then
  echo "=== [STAGE A] Building V2-OPD-35B-QK75 & Holo4-0.8B-Ultra (QK75 & QK85) ==="

  if [ ! -f "${M_V2_35B_QK}/model.safetensors" ] && [ -d "${M_V2_35B}" ]; then
    python3 -m train.evolve_merge \
      --base Hcompany/Holo-3.1-0.8B \
      --models "${M_V2_35B}" \
      --weights 1.0 \
      --mode linear \
      --qk-restore 0.75 \
      --out-dir "${M_V2_35B_QK}"
  fi

  if [ ! -f "${M_ULTRA}/model.safetensors" ] && [ -d "${M_V2_27B}" ] && [ -d "${M_V2_35B}" ]; then
    python3 -m train.evolve_merge \
      --base Hcompany/Holo-3.1-0.8B \
      --models "${M_V2_27B}" "${M_V2_35B}" "${M_RLOO}" "${M_VENUS}" \
      --weights 0.42 0.38 0.12 0.08 \
      --mode ties \
      --density 0.60 \
      --qk-restore 0.75 \
      --out-dir "${M_ULTRA}"
  fi

  if [ ! -f "${M_ULTRA_85}/model.safetensors" ] && [ -d "${M_V2_27B}" ] && [ -d "${M_V2_35B}" ]; then
    python3 -m train.evolve_merge \
      --base Hcompany/Holo-3.1-0.8B \
      --models "${M_V2_27B}" "${M_V2_35B}" \
      --weights 0.55 0.45 \
      --mode ties \
      --density 0.65 \
      --qk-restore 0.85 \
      --out-dir "${M_ULTRA_85}"
  fi

  # Auto-select safe batch size (4 on L4 22GB, 8 on A100 40/80GB)
  BS=$(python3 -c 'import torch; gb=torch.cuda.get_device_properties(0).total_memory/(1024**3) if torch.cuda.is_available() else 0; print(8 if gb >= 35 else 4)')
  echo "=== [STAGE B] Benchmarking Champions with Zoom Consistency (BS=${BS}) ==="
  eval_model_suite "${M_V2_35B_QK}" "v2opd35_qk75" "${BS}"
  eval_model_suite "${M_ULTRA}" "ultra_v2_qk75" "${BS}"
  eval_model_suite "${M_ULTRA_85}" "ultra_v2_qk85" "${BS}"
  eval_model_suite "${M_V2_27B_QK}" "v2opd27_qk75" "${BS}"
  eval_model_suite "Hcompany/Holo-3.1-0.8B" "base08b" "${BS}"
  eval_model_suite "${M_RLOO}" "rloo27b" "${BS}"

  # Also evaluate V2-OPD-27B-QK75 & Ultra with pure_reczoom (p1_threshold=0.0) on sspro200 for fair apples-to-apples!
  for pair in "${M_V2_27B_QK}:v2opd27_qk75" "${M_ULTRA}:ultra_v2_qk75" "${M_V2_35B_QK}:v2opd35_qk75"; do
    mp="${pair%%:*}"
    tg="${pair##*:}"
    if [ ! -f "${DRIVE_ROOT}/sspro200_seed42_${tg}_pure_reczoom/report.json" ]; then
      python3 -m harness.eval_fast --model "${mp}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode recursive_zoom --p1-threshold 0.0 --p2-threshold 0.0 --batch-size "${BS}" --run-id "sspro200_seed42_${tg}_pure_reczoom"
      sync_run "sspro200_seed42_${tg}_pure_reczoom"
    fi
  done

  echo "=== [STAGE C] Om Labs Multi-Specialist Zoom-Consistency Router ==="
  python3 -m harness.eval_router \
    --runs "${DRIVE_ROOT}/sspro200_seed42_v2opd27_qk75_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_v2opd35_qk75_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_rloo27b_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_base08b_zc" \
    --run-id "sspro200_seed42_zc_router_4spec" \
    --out-root "${DRIVE_ROOT}"

  python3 -m harness.eval_router \
    --runs "${DRIVE_ROOT}/sspro200_seed42_ultra_v2_qk75_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_v2opd27_qk75_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_base08b_zc" \
    --run-id "sspro200_seed42_zc_router_ultra3" \
    --out-root "${DRIVE_ROOT}"

  python3 -m harness.eval_router \
    --runs "${DRIVE_ROOT}/full_oswg_v2opd27_qk75_zc" \
           "${DRIVE_ROOT}/full_oswg_v2opd35_qk75_zc" \
           "${DRIVE_ROOT}/full_oswg_ultra_v2_qk75_zc" \
    --run-id "full_oswg_zc_router_ultra3" \
    --out-root "${DRIVE_ROOT}"

  echo "=== [STAGE D] GroundGUI D2RL Stage 2: 350 steps Unbiased RLOO on Holo4-0.8B-Ultra ==="
  TRAIN_RL="${REPO}/data/train/clean_mix.jsonl"
  if [ ! -f "${TRAIN_RL}" ]; then
    python3 -m train.data_builder --out-dir "${REPO}/data/train"
  fi
  if [ ! -d "${M_D2RL}/grpo_merged_model" ]; then
    python3 -m train.grpo \
      --model "${M_ULTRA}" \
      --train-jsonl "${TRAIN_RL}" \
      --out-dir "${M_D2RL}" \
      --advantage-mode rloo \
      --group-size 8 \
      --max-steps 350 \
      --lr 4e-6 \
      --kl-beta 0.04 \
      --zoom-crop-prob 0.50 \
      --save-every 100
  fi
  eval_model_suite "${M_D2RL}/grpo_merged_model" "ultra_d2rl_rloo" "${BS}"

  python3 -m harness.eval_router \
    --runs "${DRIVE_ROOT}/sspro200_seed42_ultra_d2rl_rloo_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_v2opd27_qk75_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_v2opd35_qk75_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_base08b_zc" \
    --run-id "sspro200_seed42_zc_router_5final" \
    --out-root "${DRIVE_ROOT}"

  echo "=== [STAGE E] FULL 1,581 ScreenSpot-Pro Zoom-Consistency Sweeps + Router ==="
  for pair in "${M_D2RL}/grpo_merged_model:ultra_d2rl_rloo" "${M_ULTRA}:ultra_v2_qk75" "${M_V2_35B_QK}:v2opd35_qk75"; do
    mp="${pair%%:*}"
    tg="${pair##*:}"
    if [ ! -f "${DRIVE_ROOT}/full_sspro_${tg}_zc/report.json" ]; then
      python3 -m harness.eval_fast --model "${mp}" --split screenspot_pro --allow-test --mode zoom_consistency --batch-size "${BS}" --run-id "full_sspro_${tg}_zc"
      sync_run "full_sspro_${tg}_zc"
    fi
  done

  # Build final FULL 1,581 router from every available full_sspro_*_zc run!
  FULL_RUNS=()
  for tg in ultra_d2rl_rloo ultra_v2_qk75 v2opd27_qk75 v2opd35_qk75 base08b; do
    if [ -f "${DRIVE_ROOT}/full_sspro_${tg}_zc/predictions.jsonl" ]; then
      FULL_RUNS+=("${DRIVE_ROOT}/full_sspro_${tg}_zc")
    fi
  done
  if [ "${#FULL_RUNS[@]}" -ge 2 ]; then
    python3 -m harness.eval_router \
      --runs "${FULL_RUNS[@]}" \
      --run-id "full_sspro_zc_router_grand_finale" \
      --out-root "${DRIVE_ROOT}"
  fi

elif [ "${ROLE}" = "zc_full_1581" ]; then
  echo "=== [ROLE: zc_full_1581] Full 1,581 ScreenSpot-Pro Zoom-Consistency Specialist Sweeps ==="
  for pair in "${M_V2_27B_QK}:v2opd27_qk75" "Hcompany/Holo-3.1-0.8B:base08b"; do
    mp="${pair%%:*}"
    tg="${pair##*:}"
    if [ ! -f "${DRIVE_ROOT}/full_sspro_${tg}_zc/report.json" ]; then
      python3 -m harness.eval_fast --model "${mp}" --split screenspot_pro --allow-test --mode zoom_consistency --batch-size 4 --run-id "full_sspro_${tg}_zc"
      sync_run "full_sspro_${tg}_zc"
    fi
  done
fi

echo "=== Grand Finale role=${ROLE} COMPLETE ==="
