# Insights

Facts learned from real GPU experiments, each with evidence.

- **Full-scale official `Hcompany/Holo-3.1-0.8B` baseline on ScreenSpot-Pro** (`full_sspro_08b_baseline`, `n=1581`, NVIDIA L4):
  - Global accuracy: **`50.79%`** (95% CI `[48.3%, 53.3%]`).
  - Massive icon gap: **Text `65.3%`** vs **Icon `27.3%`** (`-38.0 pts`).
  - Error Atlas (`778` misses): **`91.5%`** of all failures come from `tiny_target (<0.1% area)` (`503`, `64.7%`) and `near_miss (<3% img)` (`209`, `26.9%`).
  - Efficiency: `5,819` mean input tokens/image; adding `stop_strings=["}"]` cut output tokens from `20.0 -> 11.9` (`-40%`) with zero accuracy loss.
- **`Hcompany/Holo-3.1-4B` target bar on ScreenSpot-Pro** (`sspro_4b_baseline`, `n=200`, NVIDIA L4):
  - Global accuracy: **`70.5%`** (95% CI `[64.5%, 76.5%]`), Icon `51.5%`, Text `80.3%`, Tiny `67.3%`, median latency `3,317 ms` (`2x` slower than `0.8B`).
  - Paired vs `0.8B` (`55.5%`): `+15.0 pts` (`40` improved, `10` regressed, McNemar `p=2.4e-5`). Notably `0.8B` succeeds on `10` examples where `4B` fails (oracle ensemble ceiling `75.5%` > `Holo-3.1-35B-A3B`'s official `71.5%`).
- **Strategic takeaway**: Untrained inference zoom tricks fail on `Holo-3.1-0.8B`. Real gains require (1) checking H Company's exact native function-calling prompt format, and (2) weight adaptation via Hard-Example LoRA SFT + GRPO with continuous click reward on H100.
