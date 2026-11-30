#!/usr/bin/env bash
# GPU #1 (A100-40GB) Breakthrough Pipeline:
#   Phase 1 (~15 min): Instant benchmark of `--mode zoom_consistency_quad` (large-panel guard +
#                      surgical 4-quadrant global rescue ONLY on the 18% hard tail where zc < 0.85!)
#                      on `holo4_08b_v2_opd_27b_qk75` across OSWorld-G (470) + ScreenSpot-Pro (200 & FULL 1,581).
#   Phase 2 (~35 min): Cross-tokenizer Data-Space relabeling of 2,000 prioritized micro-icon desktop rows
#                      using Alibaba `mPLUG/GUI-Owl-1.5-32B-Instruct` (80.3% ScreenSpot-Pro!) in 4-bit NF4.
#   Phase 3 (~80 min): V2 OPD Round 2 (`Holo4-27B` + `--copd` + `--taid` + protected JSON key weight 2.0)
#                      starting from `holo4_08b_v2_opd_27b_qk75` on the GUI-Owl-1.5-32B-verified micro-icon mix,
#                      followed by `QK-Restore 0.75` and full evaluation on all 3 benchmarks!

set -euo pipefail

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

M_V2_27B_QK="${CKPT_ROOT}/holo4_08b_v2_opd_27b_qk75"

echo "=== [PHASE 1] Benchmarking Breakthrough #1 (zc_mbr_multimode: KV-cached K=6 Multi-Mode + 2D MBR) ==="
if [ ! -f "${DRIVE_ROOT}/sspro200_seed42_v2opd27_qk75_mbr_mm/report.json" ]; then
  python3 -m harness.eval_fast --model "${M_V2_27B_QK}" --split screenspot_pro --allow-test --limit 200 --seed 42 --mode zc_mbr_multimode --batch-size 4 --run-id "sspro200_seed42_v2opd27_qk75_mbr_mm"
  sync_run "sspro200_seed42_v2opd27_qk75_mbr_mm"
fi
if [ ! -f "${DRIVE_ROOT}/full_oswg_v2opd27_qk75_mbr_mm/report.json" ]; then
  python3 -m harness.eval_fast --model "${M_V2_27B_QK}" --split osworld_g --allow-test --mode zc_mbr_multimode --batch-size 4 --run-id "full_oswg_v2opd27_qk75_mbr_mm"
  sync_run "full_oswg_v2opd27_qk75_mbr_mm"
fi
if [ ! -f "${DRIVE_ROOT}/full_sspro_v2opd27_qk75_mbr_mm/report.json" ]; then
  python3 -m harness.eval_fast --model "${M_V2_27B_QK}" --split screenspot_pro --allow-test --mode zc_mbr_multimode --batch-size 4 --run-id "full_sspro_v2opd27_qk75_mbr_mm"
  sync_run "full_sspro_v2opd27_qk75_mbr_mm"
fi

echo "=== [PHASE 2] Cross-Tokenizer Data-Space Relabeling with mPLUG/GUI-Owl-1.5-32B-Instruct (80.3% SS-Pro) ==="
TRAIN_RAW="${REPO}/data/train/clean_mix.jsonl"
if [ ! -f "${TRAIN_RAW}" ]; then
  python3 -m train.data_builder --out-dir "${REPO}/data/train"
fi
OWL_DATA="${DRIVE_ROOT}/data/gui_owl32b_verified_mix.jsonl"
if [ ! -f "${OWL_DATA}" ]; then
  python3 -m train.distill_gui_owl_dataspace \
    --in-jsonl "${TRAIN_RAW}" \
    --out-jsonl "${OWL_DATA}" \
    --teacher "mPLUG/GUI-Owl-1.5-32B-Instruct" \
    --max-samples 2000
fi

echo "=== [PHASE 3] V2 OPD Round 2: GUI-Owl-1.5-32B Verified Data + Holo4-27B White-Box cOPD + TAID ==="
OUT_R2="${CKPT_ROOT}/holo4_08b_owl32_holo27_copd"
OUT_R2_QK="${CKPT_ROOT}/holo4_08b_owl32_holo27_copd_qk75"
if [ ! -d "${OUT_R2}/merged_model" ]; then
  python3 -m train.distill_v2_opd \
    --train-jsonl "${OWL_DATA}" \
    --out-dir "${OUT_R2}" \
    --student "${M_V2_27B_QK}" \
    --teacher "Hcompany/Holo4-27B" \
    --kl-mode skew_rkl \
    --w2s-proxy-beta 0.80 \
    --copd --copd-weight 0.25 \
    --taid --taid-min 0.50 \
    --on-policy-prob 0.50 \
    --lora-r 64 --lora-alpha 128 \
    --lr 1.5e-5 --epochs 1 --grad-accum 8 --save-every 100
fi

if [ ! -f "${OUT_R2_QK}/model.safetensors" ]; then
  python3 -m train.evolve_merge \
    --base Hcompany/Holo-3.1-0.8B \
    --models "${OUT_R2}/merged_model" \
    --weights 1.0 \
    --mode linear \
    --qk-restore 0.75 \
    --out-dir "${OUT_R2_QK}"
fi

echo "=== [PHASE 4] Full Benchmark Suite on holo4_08b_owl32_holo27_copd_qk75 ==="
for cmd_tag in \
  "devconfirm_owl32_copd_qk75_1pass:dev_confirm:baseline:" \
  "full_oswg_owl32_copd_qk75_1pass:osworld_g:baseline:--allow-test" \
  "full_oswg_owl32_copd_qk75_reground:osworld_g:recursive_zoom_reground:--allow-test" \
  "sspro200_seed42_owl32_copd_qk75_1pass:screenspot_pro:baseline:--allow-test --limit 200 --seed 42" \
  "sspro200_seed42_owl32_copd_qk75_zc:screenspot_pro:zoom_consistency:--allow-test --limit 200 --seed 42" \
  "full_sspro_owl32_copd_qk75_zc:screenspot_pro:zoom_consistency:--allow-test"; do
  IFS=':' read -r rid spl md extra <<< "${cmd_tag}"
  if [ ! -f "${DRIVE_ROOT}/${rid}/report.json" ]; then
    python3 -m harness.eval_fast --model "${OUT_R2_QK}" --split "${spl}" --mode "${md}" --batch-size 8 --run-id "${rid}" ${extra}
    sync_run "${rid}"
  fi
done

echo "=== GPU #1 GUI-Owl-1.5-32B + cOPD + 4-Quadrant Pipeline COMPLETE ==="
