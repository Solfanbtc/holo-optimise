# Dead ends

Directions that failed, with evidence, so they are never retried blindly.

- **Naive two-pass crop zoom without training** (`strategies.zoom:TwoPassZoomStrategy`, `sspro_08b_zoom`, `n=200` on ScreenSpot-Pro):
  - Result: `51.0%` vs `55.5%` baseline (`-4.5 pts`, `14` improved, `23` regressed, McNemar `p=0.188`).
  - Why: helped icons slightly (`32.4% -> 35.3%`), but broke text (`67.4% -> 59.1%`, `-8.3 pts`) because cropping 35% of the screen destroys global spatial context ("left", "top bar").
- **Untrained dual-image context zoom** (`strategies.context_zoom:ContextGatedZoomStrategy`, `full_sspro_08b_context_zoom`, `n=1581` on ScreenSpot-Pro):
  - Result: `36.56%` vs `50.79%` baseline (`-14.23 pts`, `104` improved, `329` regressed, McNemar `p=2.8e-28`, `passes=1.99`).
  - Why: `Holo-3.1-0.8B` was never trained on dual-image `[overview_with_box, crop]` inputs, so it confuses coordinate frames across the two images; additionally `logprob_threshold=-0.35` triggered Pass 2 on 99% of samples.


### 3. `NativeToolStrategy` without JSON system prompt (`dev_confirm`, `n = 379`, A100)
- **Result**: **`23.22%`** vs **`88.92%`** JSON baseline (**`-65.70 pts`**, `2` improved / `251` regressed, `mcnemar_p = 4.4e-72`).
- **Root cause**: Without the explicit JSON system prompt, `Holo-3.1-0.8B` emits safety refusals (*"I'm sorry, but I can't complete this task"*) on ~75% of screenshots.
- **Verdict**: Rejected. Keep strict JSON system prompt (`0.0%` parse fail on OSWorld-G & ScreenSpot-Pro).

### 4. `SubPatchShiftStrategy` zero-shot anti-grid `32x32` (`ScreenSpot-Pro`, `n = 50`, M5 MPS)
- **Result**: **`60.0%`** vs **`60.0%`** paired baseline (**`+0.0 pts`**, `2` improved / `2` regressed, `mcnemar_p = 1.0`, `mean_passes = 3.0`, 3x slower). Icon `38.9% -> 33.3%`, Text `71.9% -> 75.0%`.
- **Verdict**: Rejected. Zero-shot half-patch shifting adds 3x latency for zero net accuracy gain. All real gains must come from training the weights (Full-FT ViT+LLM, 9B->0.8B Distillation, GUI-G2 Gaussian GRPO, and trained Zoom-In SFT).
