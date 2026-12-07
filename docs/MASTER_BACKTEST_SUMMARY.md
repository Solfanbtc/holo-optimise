# Master Backtest & Statistical Audit — Holo-3.1-0.8B & HoloCascade
_Generated UTC: 2026-12-02T16:52:07.094190+00:00 | Total Drive `report.json` audited: 125_

## 1. Holo-3.1-0.8B Verified Benchmark Ladders (Paired McNemar vs Baseline)

### screenspot_pro_full
| Run | n | Accuracy | 95% CI | Delta vs Base | McNemar p | p50 ms | Text | Icon |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `full_sspro_08b_baseline` | 1581 | **50.79%** | [48.3%, 53.2%] | base | — | 1866 | 65.3% | 27.3% |
| `full_sspro_base08b_zc` | 1581 | **59.14%** | [56.7%, 61.5%] | +8.35 pts | 3.79e-17 | 2133 | 73.0% | 36.8% |
| `full_sspro_08b_reczoom_v2` | 1581 | **59.46%** | [57.0%, 61.9%] | +8.67 pts | 3.96e-19 | 2090 | 72.9% | 37.8% |
| `full_sspro_v2opd27_qk75_reground` | 1581 | **61.54%** | [59.1%, 63.9%] | +10.75 pts | 2.88e-24 | 813 | 75.9% | 38.2% |
| `full_sspro_v2opd27_qk75_zc` | 1581 | **61.80%** | [59.4%, 64.2%] | +11.01 pts | 2.10e-23 | 2129 | 76.0% | 38.7% |
| `full_sspro_zc_router_default` | 1581 | **62.24%** | [59.8%, 64.6%] | +11.45 pts | 2.97e-27 | 4554 | 76.2% | 39.6% |
| `full_sspro_router_2spec_v2_base` | 1581 | **62.49%** | [60.1%, 64.8%] | +11.70 pts | 3.73e-29 | 3000 | 76.1% | 40.4% |

### osworld_g_full
| Run | n | Accuracy | 95% CI | Delta vs Base | McNemar p | p50 ms | Text | Icon |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `full_oswg_08b_baseline` | 470 | **51.28%** | [46.8%, 55.8%] | base | — | 1397 | 54.9% | 46.6% |
| `full_oswg_v2opd27_qk75_1pass` | 470 | **57.66%** | [53.1%, 62.1%] | +6.38 pts | 1.76e-04 | 132 | 59.9% | 54.9% |
| `full_oswg_v2opd27_qk75_zc` | 470 | **61.06%** | [56.6%, 65.4%] | +9.79 pts | 5.91e-06 | 1532 | 62.1% | 59.7% |

### screenspot_v2
| Run | n | Accuracy | 95% CI | Delta vs Base | McNemar p | p50 ms | Text | Icon |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `devconfirm_08b_baseline` | 379 | **88.92%** | [85.4%, 91.7%] | base | — | 1500 | 91.2% | 85.8% |
| `devconfirm_v2opd27_qk75_1pass` | 379 | **91.82%** | [88.6%, 94.2%] | +2.90 pts | 4.33e-02 | 205 | 96.8% | 85.2% |
| `devconfirm_ultra_v2_qk85_1pass` | 379 | **91.82%** | [88.6%, 94.2%] | +2.90 pts | 2.66e-02 | 792 | 96.3% | 85.8% |

### screenspot_pro_seed42
| Run | n | Accuracy | 95% CI | Delta vs Base | McNemar p | p50 ms | Text | Icon |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| `sspro200_seed42_base08b_1pass` | 200 | **55.50%** | [48.6%, 62.2%] | base | — | 1030 | 67.4% | 32.4% |
| `sspro200_seed42_v2opd27_qk75_1pass` | 200 | **59.50%** | [52.6%, 66.1%] | +4.00 pts | 9.63e-02 | 276 | 72.0% | 35.3% |
| `sspro200_seed42_ultra_v2_qk75_1pass` | 200 | **59.50%** | [52.6%, 66.1%] | +4.00 pts | 1.52e-01 | 1040 | 74.2% | 30.9% |
| `sspro200_seed42_base08b_zc` | 200 | **65.00%** | [58.2%, 71.3%] | +9.50 pts | 1.57e-04 | 2649 | 77.3% | 41.2% |
| `sspro200_seed42_v2opd27_qk75_zc` | 200 | **66.50%** | [59.7%, 72.7%] | +11.00 pts | 1.95e-04 | 2519 | 75.8% | 48.5% |
| `sspro200_seed42_ultra_v2_qk75_zc` | 200 | **67.00%** | [60.2%, 73.1%] | +11.50 pts | 1.17e-04 | 2563 | 79.5% | 42.6% |
| `sspro200_seed42_zc_router_ultra3` | 200 | **68.00%** | [61.3%, 74.1%] | +12.50 pts | 4.65e-06 | 8324 | 78.8% | 47.1% |

## 2. HoloCascade Cross-Family Backtest on Full ScreenSpot-Pro (n=1,581)

| System | Accuracy | 95% CI | CAD | Dev | Creative | Scientific | Office | OS |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `indeed_ui_32b` (qwen3_vl) | 74.07% | [71.9%, 76.2%] | 67.9% | 69.8% | 71.3% | 78.3% | 87.6% | 72.5% |
| `gui_owl_32b` (qwen3_vl) | 74.19% | [72.0%, 76.3%] | 65.7% | 74.0% | 73.8% | 76.7% | 86.2% | 71.9% |
| `kv_ground_8b` (qwen3_vl) | 72.61% | [70.4%, 74.8%] | 71.4% | 73.5% | 69.5% | 73.1% | 83.5% | 67.7% |
| `holo4_27b` (qwen35) | 70.40% | [68.1%, 72.6%] | 60.7% | 71.0% | 70.6% | 67.6% | 85.3% | 70.3% |
| `holo_08b` (qwen35) | 61.80% | [59.4%, 64.2%] | 57.9% | 56.7% | 56.6% | 65.2% | 78.0% | 59.7% |
| **Meta-Arbiter L2-Logistic (OOF unseen apps, 0 4K calls)** | **80.08%** | [78.0%, 82.0%] | **77.1%** | **78.6%** | **78.1%** | **82.2%** | **91.3%** | **76.0%** |

- Paired McNemar vs best 32B solo (`GUI-Owl-1.5-32B`, 74.19%): **136 wins / 43 losses, p = 1.91e-12**
- Paired McNemar vs 5-Way KDE (`79.25%`): **28 wins / 15 losses, p = 6.60e-02**
- 5-Way Union Oracle (`1920px`): **91.08%** (1440/1581)

### Learned Uncertainty Escalation Curve (4K Finalizer Budget vs Accuracy Ceiling)
| 4K Escalation Budget | Samples Escalated | Misses Caught | Post-4K Ceiling |
|---:|---:|---:|---:|
| 10.0% | 158 | 101 | **86.46%** |
| 15.0% | 237 | 138 | **88.80%** |
| 20.0% | 316 | 173 | **91.02%** |
| 25.9% | 409 | 204 | **92.98%** |

## 3. Mechanistic GatedDeltaNet Vertical-Band Decay Audit (n=1,581)

| Vertical Band | n (% Bench) | Holo-0.8B 1-Pass | Holo-0.8B ZC | Holo4-27B | Indeed-UI-32B | KV-Ground-8B |
|---|---:|---:|---:|---:|---:|---:|
| `top_bar [0-12%]` | 401 (25.4%) | 35.4% | 53.6% | 63.1% | 68.1% | 67.8% |
| `upper [12-35%]` | 447 (28.3%) | 58.4% | 67.3% | 75.8% | 74.9% | 76.5% |
| `mid [35-70%]` | 527 (33.3%) | 58.4% | 66.2% | 73.6% | 79.1% | 75.3% |
| `bottom [70-100%]` | 206 (13.0%) | 44.7% | 54.4% | 64.6% | 70.9% | 66.5% |

## 4. Honest Negative Ablations & Mechanistic Lessons

| Run | n | Accuracy | Delta vs Base | Lesson Learned |
|---|---:|---:|---:|---|
| `full_oswg_08b_wave1_fullft` | 470 | 36.38% | -14.89 pts | Naive Full-FT catastrophic forgetting on GatedDeltaNet |
| `full_oswg_08b_v2_opd_1pass` | 470 | 19.36% | -31.91 pts | Syntax weight 0.5 caused JSON key drift on 316/470 rows (raw coords 54.47%); QK75 merge restored 0% parse-fail -> 57.66% |
| `full_sspro_08b_context_zoom` | 1581 | 36.56% | -14.23 pts | Multi-panel context grid breaks 0.8B spatial mapping |
| `full_sspro_router_3spec_v2_base_rloo` | 1581 | 60.47% | +9.68 pts | 3-specialist router diluted by weaker RLOO branch vs 2-specialist (62.49%) |
| `full_oswg_v2opd27_qk75_zc_quad` | 470 | 57.66% | +6.38 pts | 4-quadrant split underperforms focused Zoom-Crop (61.06%) on OSWorld-G |

## 5. Multi-Teacher Soft-Digit Distillation Corpus (Drive `v3_super_distill/`)

| Teacher Artifact | n | Accuracy | Soft-Digit 10-Way Vectors |
|---|---:|---:|---:|
| `preds_gui_owl_32b` | 2500 | 81.28% | 2500 |
| `preds_holo4_27b` | 2500 | 86.84% | 2500 |
| `preds_indeed_ui_32b` | 2500 | 83.16% | 2500 |
| `preds_kv_ground_8b` | 2500 | 82.52% | 2500 |
| `preds_mai_ui_8b` | 100 | 86.00% | 100 |
| `preds_ui_venus_15_30b` | 200 | 0.00% | 0 |

