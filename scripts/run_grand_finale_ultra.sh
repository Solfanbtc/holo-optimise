#!/usr/bin/env bash
# Grand Finale Ultra Pipeline:
#   Role 1 (`--role ultra_eval` on A100-80GB / A100-40GB):
#     1. Build QK-Restore 0.75 on V2-OPD-35B-A3B MoE (`holo4_08b_v2_opd_35b_qk75`).
#     2. Build `Holo4-0.8B-Ultra` (Anatomical TIES + QK-Restore 0.75 of V2-OPD-27B + V2-OPD-35B-A3B + RLOO + UI-Venus-2-9B).
#     3. Evaluate ALL 4 champion models (`V2-OPD-27B`, `V2-OPD-27B-QK75`, `V2-OPD-35B`, `V2-OPD-35B-QK75`, `Ultra`, `Base`)
#        with `zoom_consistency` mode (logging geometric Zoom Consistency + DiMo-GUI recovery) on:
#          - `dev_confirm` (n=379)
#          - `osworld_g` (n=470)
#          - `screenspot_pro` Seed-42 (n=200)
#     4. Run Om Labs Multi-Specialist Zoom-Consistency Router (V2-OPD-27B + V2-OPD-35B + Base + Ultra)!
#     5. Run FULL `ScreenSpot-Pro` (`n=1,581`) on the top single-model champion AND top Zoom-Consistency Router!
#
#   Role 2 (`--role d2rl_rloo` on A100-40GB / L4):
#     1. Run GroundGUI D2RL Stage 2: 400 steps unbiased RLOO + GUI-G^2 directly on top of `holo4_08b_v2_opd_27b_qk75`!
#     2. Apply QK-Restore sweep (`0.75`) -> `holo4_08b_v2opd27_d2rl_rloo` & evaluate across all 3 benchmarks (`1pass` + `zoom_consistency`)!
#
#   Role 3 (`--role zc_full_1581` on L4 / A100-40GB):
#     1. Run FULL `ScreenSpot-Pro` (`n=1,581`) with `--mode zoom_consistency` on `holo4_08b_v2_opd_27b` + `holo4_08b_v2_opd_35b` + `Base`
#        so we can run the Om Labs Multi-Specialist Zoom-Consistency Router on ALL 1,581 ScreenSpot-Pro samples!

set -euo pipefail

ROLE="${1:-ultra_eval}"
DRIVE_ROOT="/content/drive/MyDrive/holo-optimise-runs"
CKPT_ROOT="${DRIVE_ROOT}/checkpoints"
REPO="/content/Holo-optimise"
export HF_HOME="${DRIVE_ROOT}/hf_cache"
export PYTHONPATH="${REPO}"

mkdir -p "${DRIVE_ROOT}" "${CKPT_ROOT}" "${HF_HOME}"

# Refresh repo from latest Drive tarball cleanly
if [ -f "${DRIVE_ROOT}/holo-optimise.tar.gz" ]; then
  rm -rf "${REPO}"
  mkdir -p "${REPO}"
  tar -xzf "${DRIVE_ROOT}/holo-optimise.tar.gz" -C "${REPO}"
fi
cd "${REPO}"

# Ensure evaluation datasets are materialized locally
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
M_ULTRA_RAW="${CKPT_ROOT}/holo4_08b_ultra_v2_raw"

if [ "${ROLE}" = "ultra_eval" ]; then
  echo "=== [ROLE: ultra_eval] Building V2-OPD-35B-QK75 & Holo4-0.8B-Ultra ==="

  if [ ! -f "${M_V2_35B_QK}/model.safetensors" ] && [ -d "${M_V2_35B}" ]; then
    python3 -m train.evolve_merge \
      --base Hcompany/Holo-3.1-0.8B \
      --models "${M_V2_35B}" \
      --weights 1.0 \
      --method linear \
      --qk-restore 0.75 \
      --out-dir "${M_V2_35B_QK}"
  fi

  if [ ! -f "${M_ULTRA}/model.safetensors" ] && [ -d "${M_V2_27B}" ] && [ -d "${M_V2_35B}" ]; then
    python3 -m train.evolve_merge \
      --base Hcompany/Holo-3.1-0.8B \
      --models "${M_V2_27B}" "${M_V2_35B}" "${M_RLOO}" "${M_VENUS}" \
      --weights 0.40 0.40 0.12 0.08 \
      --method ties \
      --density 0.60 \
      --qk-restore 0.75 \
      --out-dir "${M_ULTRA}"
  fi

  if [ ! -f "${M_ULTRA_RAW}/model.safetensors" ] && [ -d "${M_V2_27B}" ] && [ -d "${M_V2_35B}" ]; then
    python3 -m train.evolve_merge \
      --base Hcompany/Holo-3.1-0.8B \
      --models "${M_V2_27B}" "${M_V2_35B}" \
      --weights 0.50 0.50 \
      --method ties \
      --density 0.65 \
      --qk-restore 0.0 \
      --out-dir "${M_ULTRA_RAW}"
  fi

  # Evaluate all key specialists with Zoom Consistency!
  eval_model_suite "${M_V2_35B_QK}" "v2opd35_qk75" 8
  eval_model_suite "${M_ULTRA}" "ultra_v2_qk75" 8
  eval_model_suite "${M_V2_27B}" "v2opd27_raw" 8
  eval_model_suite "${M_V2_35B}" "v2opd35_raw" 8
  eval_model_suite "${M_ULTRA_RAW}" "ultra_v2_raw" 8
  eval_model_suite "Hcompany/Holo-3.1-0.8B" "base08b" 8
  eval_model_suite "${M_V2_27B_QK}" "v2opd27_qk75" 8

  echo "=== Running Om Labs Multi-Specialist Zoom-Consistency Router (Seed-42 SSPro + Full OSWorld-G) ==="
  python3 -m harness.eval_router \
    --runs "${DRIVE_ROOT}/sspro200_seed42_v2opd27_raw_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_v2opd35_raw_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_base08b_zc" \
    --run-id "sspro200_seed42_zc_router_27_35_base" \
    --out-root "${DRIVE_ROOT}"

  python3 -m harness.eval_router \
    --runs "${DRIVE_ROOT}/sspro200_seed42_v2opd27_qk75_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_v2opd35_qk75_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_v2opd27_raw_zc" \
           "${DRIVE_ROOT}/sspro200_seed42_base08b_zc" \
    --run-id "sspro200_seed42_zc_router_4spec" \
    --out-root "${DRIVE_ROOT}"

  python3 -m harness.eval_router \
    --runs "${DRIVE_ROOT}/full_oswg_v2opd27_qk75_zc" \
           "${DRIVE_ROOT}/full_oswg_v2opd35_qk75_zc" \
           "${DRIVE_ROOT}/full_oswg_ultra_v2_qk75_zc" \
    --run-id "full_oswg_zc_router_ultra3" \
    --out-root "${DRIVE_ROOT}"

  # FULL 1,581 ScreenSpot-Pro on V2-OPD-35B-QK75 & Ultra & V2-OPD-27B-RAW with zoom_consistency!
  for pair in "${M_V2_35B_QK}:v2opd35_qk75" "${M_ULTRA}:ultra_v2_qk75" "${M_V2_27B}:v2opd27_raw" "${M_V2_35B}:v2opd35_raw"; do
    mp="${pair%%:*}"
    tg="${pair##*:}"
    if [ ! -f "${DRIVE_ROOT}/full_sspro_${tg}_zc/report.json" ]; then
      python3 -m harness.eval_fast --model "${mp}" --split screenspot_pro --allow-test --mode zoom_consistency --batch-size 8 --run-id "full_sspro_${tg}_zc"
      sync_run "full_sspro_${tg}_zc"
    fi
  done

  echo "=== Running FULL 1,581 ScreenSpot-Pro Multi-Specialist Zoom-Consistency Router ==="
  python3 -m harness.eval_router \
    --runs "${DRIVE_ROOT}/full_sspro_v2opd27_raw_zc" \
           "${DRIVE_ROOT}/full_sspro_v2opd35_raw_zc" \
           "${DRIVE_ROOT}/full_sspro_ultra_v2_qk75_zc" \
    --run-id "full_sspro_zc_router_ultra3" \
    --out-root "${DRIVE_ROOT}"

elif [ "${ROLE}" = "d2rl_rloo" ]; then
  echo "=== [ROLE: d2rl_rloo] GroundGUI D2RL Stage 2: Unbiased RLOO on V2-OPD-27B-QK75 ==="
  TRAIN_RL="${REPO}/data/train/clean_mix.jsonl"
  if [ ! -f "${TRAIN_RL}" ]; then
    python3 -m train.data_builder --out-dir "${REPO}/data/train"
  fi
  RL_OUT="${CKPT_ROOT}/holo4_08b_v2opd27_d2rl_rloo"
  if [ ! -d "${RL_OUT}/grpo_merged_model" ]; then
    python3 -m train.grpo \
      --model "${M_V2_27B_QK}" \
      --train-jsonl "${TRAIN_RL}" \
      --out-dir "${RL_OUT}" \
      --advantage-mode rloo \
      --group-size 8 \
      --max-steps 400 \
      --lr 4e-6 \
      --kl-beta 0.04 \
      --zoom-crop-prob 0.50 \
      --save-every 100
  fi
  eval_model_suite "${RL_OUT}/grpo_merged_model" "v2opd27_d2rl_rloo" 8

  # Also run FULL 1,581 ScreenSpot-Pro on D2RL-RLOO with zoom_consistency!
  if [ ! -f "${DRIVE_ROOT}/full_sspro_v2opd27_d2rl_rloo_zc/report.json" ]; then
    python3 -m harness.eval_fast --model "${RL_OUT}/grpo_merged_model" --split screenspot_pro --allow-test --mode zoom_consistency --batch-size 8 --run-id "full_sspro_v2opd27_d2rl_rloo_zc"
    sync_run "full_sspro_v2opd27_d2rl_rloo_zc"
  fi

elif [ "${ROLE}" = "zc_full_1581" ]; then
  echo "=== [ROLE: zc_full_1581] Full 1,581 ScreenSpot-Pro Zoom-Consistency Specialist Sweeps ==="
  # Run Base + V2-OPD-27B-QK75 full 1,581 with zoom_consistency so router has complementary full-dataset pools!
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
