# Dead ends

Directions that failed, with evidence, so they are never retried blindly.

- **Naive two-pass crop zoom without training** (`strategies.zoom:TwoPassZoomStrategy`, `sspro_08b_zoom`, `n=200` on ScreenSpot-Pro):
  - Result: `51.0%` vs `55.5%` baseline (`-4.5 pts`, `14` improved, `23` regressed, McNemar `p=0.188`).
  - Why: helped icons slightly (`32.4% -> 35.3%`), but broke text (`67.4% -> 59.1%`, `-8.3 pts`) because cropping 35% of the screen destroys global spatial context ("left", "top bar").
- **Untrained dual-image context zoom** (`strategies.context_zoom:ContextGatedZoomStrategy`, `full_sspro_08b_context_zoom`, `n=1581` on ScreenSpot-Pro):
  - Result: `36.56%` vs `50.79%` baseline (`-14.23 pts`, `104` improved, `329` regressed, McNemar `p=2.8e-28`, `passes=1.99`).
  - Why: `Holo-3.1-0.8B` was never trained on dual-image `[overview_with_box, crop]` inputs, so it confuses coordinate frames across the two images; additionally `logprob_threshold=-0.35` triggered Pass 2 on 99% of samples.
