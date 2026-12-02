---
license: cc-by-nc-4.0
base_model: Hcompany/Holo-3.1-0.8B
pipeline_tag: image-text-to-text
library_name: transformers
language:
- en
tags:
- gui-grounding
- computer-use
- screenspot-pro
- osworld-g
model-index:
- name: Holo-0.8B-V2-OPD-QK75
  results:
  - task:
      type: image-text-to-text
      name: GUI grounding
    dataset:
      type: likaixin/ScreenSpot-Pro
      name: ScreenSpot-Pro
      split: test
    metrics:
    - type: accuracy
      value: 61.80
      name: Accuracy, Zoom Consistency + DiMo-GUI (3.05 calls per click)
      verified: false
  - task:
      type: image-text-to-text
      name: GUI grounding
    dataset:
      type: MMInstruction/OSWorld-G
      name: OSWorld-G (bbox items only, n=470)
      split: test
    metrics:
    - type: accuracy
      value: 57.66
      name: Accuracy, one pass
      verified: false
    - type: accuracy
      value: 61.06
      name: Accuracy, Zoom Consistency + DiMo-GUI
      verified: false
---

# Holo-0.8B-V2-OPD-QK75

`Hcompany/Holo-3.1-0.8B` post-trained for GUI grounding on high-resolution professional screens:
on-policy distillation from `Hcompany/Holo4-27B`, then QK-Restore 0.75. Same architecture, same
tokenizer, same output format as the base model.

## Results

Same harness, same items, base vs. this checkpoint. McNemar test on paired items.

| Benchmark | Mode | Base | This model | Δ | Calls / click |
|---|---|---:|---:|---:|---:|
| ScreenSpot-Pro (1,581) | Zoom Consistency + DiMo-GUI | 50.79 | **61.80** | +11.01 (p = 2.1e-23) | 3.05 |
| OSWorld-G, bbox subset (470) | one pass | 51.28 | **57.66** | +6.38 (p = 1.8e-04) | 1 |
| OSWorld-G, bbox subset (470) | Zoom Consistency + DiMo-GUI | 51.28 | **61.06** | +9.79 (p = 5.9e-06) | 3.07 |
| ScreenSpot-v2, dev subset (379) | one pass | 88.92 | **91.82** | +2.90 (p = 0.043) | 1 |

One-pass median latency on OSWorld-G: 132 ms on A100.
A router over this model and the base model with recursive zoom reaches 62.49 on ScreenSpot-Pro; this is a two-model system result.

![Table 1](assets/holo-optimise_plate-05-table1@2x.png)

**Calibration.** With Zoom Consistency, zc ≥ 0.85 on 82.0 % of ScreenSpot-Pro screens, where accuracy is 69.5 %; on the remaining 18.0 %, 26.7 %.

**Comparison with reported scores** (each from the authors' harness, not re-run):
Holo3.1-0.8B 54.3, GUI-Owl-1.5-2B 57.8, UI-Venus-1.5-2B 57.7 on ScreenSpot-Pro.
Our harness measures the base Holo3.1-0.8B at 50.79, below the 54.3 reported by H Company.
On the public ScreenSpot-Pro leaderboard (snapshot `b0f829d`) this model would rank 41 of 101.

![Pareto](assets/holo-optimise_plate-01-pareto_size-screenspot-pro@2x.png)

## Usage

Prompt and output format are those of the base model: a screenshot, an instruction, and a JSON
click `{"x": int, "y": int}` in [0, 1000] normalised to the image.

```python
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image

repo = "Solfanbtc/Holo-0.8B-V2-OPD-QK75"
model = AutoModelForImageTextToText.from_pretrained(repo, torch_dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(repo)

system = ("You are Holo, a GUI grounding agent for computer-use automation. "
          "Given a screenshot and an instruction, locate the exact UI element to click. "
          "Return ONLY a JSON object {\"x\": int, \"y\": int} where x and y are integers "
          "in [0, 1000] normalized to the image with (0, 0) at the top-left corner.")
image = Image.open("screenshot.png").convert("RGB")
messages = [
    {"role": "system", "content": [{"type": "text", "text": system}]},
    {"role": "user", "content": [{"type": "image", "image": image},
                                 {"type": "text", "text": "Locate the UI element for: open the export menu"}]},
]
inputs = processor.apply_chat_template(messages, enable_thinking=False, tokenize=True,
                                       add_generation_prompt=True, return_dict=True,
                                       return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(processor.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True))
```

The one-pass numbers above use exactly this call. The Zoom Consistency numbers add two passes on
crops around the previous answer; that wrapper is not included in this repository.

## Training

- Base: `Hcompany/Holo-3.1-0.8B`.
- On-policy distillation from `Hcompany/Holo4-27B`: digit-position-weighted reverse KL on the student's own clicks, hidden-state cosine alignment through a projector removed at export. LoRA on attention, Gated DeltaNet, MLP and vision PatchMerger, merged.
- QK-Restore 0.75: Q and K projection deltas scaled by 0.25 against the base.
- Training pools de-duplicated against every evaluation image by SHA-256.

## Limitations

- One harness, one prompt; external scores are quoted from their sources.
- OSWorld-G and ScreenSpot-v2 rows are subsets, not official numbers.
- Icon targets remain hard: 38.74 % on ScreenSpot-Pro icons against 76.05 % on text.
- License: the teacher `Hcompany/Holo4-27B` is cc-by-nc-4.0; this card uses cc-by-nc-4.0.
