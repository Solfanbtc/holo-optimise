"""Build every publication artefact from the benchmark bundle (no number is typed by hand).

Reads site/data/benchmarks_bundle.json (compiled by analysis/build_benchmark_bundle.py from the
raw report.json / predictions.jsonl on Drive) and writes, under publish/:

    blog/holo-0.8b-post-training.md       technical "Blog Research" article (EN)
    hf_model_card/README.md               Hugging Face model card with model-index YAML
    hf_space/                             static Hugging Face Space (plates, gallery, data)
    leaderboard_pr/                       entries in the GUI-Agent/grounding-leaderboard format + PR body

Nothing is uploaded or submitted: publishing to Hugging Face and opening the leaderboard PR stay
manual steps.

    python3 analysis/build_publications.py
    python3 analysis/build_publications.py --model-repo <org>/<name>
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SITE = REPO / "site"
BUNDLE = SITE / "data" / "benchmarks_bundle.json"
OUT = REPO / "publish"

# Placeholder until the weights are uploaded; override with --model-repo.
DEFAULT_MODEL_REPO = "Solfanbtc/Holo-0.8B-V2-OPD-QK75"
# The checkpoint is distilled from Hcompany/Holo4-27B (cc-by-nc-4.0): conservative default.
DEFAULT_LICENSE = "cc-by-nc-4.0"

BEST_SINGLE = "full_sspro_v2opd27_qk75_zc"
BEST_ROUTER = "full_sspro_router_2spec_v2_base"
LB_GROUP = {"Development": "Dev", "Creative": "Creative", "CAD": "CAD",
            "Scientific": "Scientific", "Office": "Office", "OS": "OS"}

PLATES = {
    "pareto": "holo-optimise_plate-01-pareto_size-screenspot-pro@2x.png",
    "pareto_lat": "holo-optimise_plate-01-pareto_lat-osworld-g-full-a100@2x.png",
    "bars": "holo-optimise_plate-02-bars_runs-screenspot-pro-full@2x.png",
    "parchment": "holo-optimise_plate-03-parchment@2x.png",
    "table1": "holo-optimise_plate-05-table1@2x.png",
    "leaderboard": "holo-optimise_plate-06-leaderboard_neighbours@2x.png",
}


# --------------------------------------------------------------------------- helpers
def f2(x: float) -> str:
    return f"{x:.2f}"


def f1(x: float) -> str:
    return f"{x:.1f}"


def sgn(x: float) -> str:
    return f"+{x:.2f}" if x >= 0 else f"{x:.2f}"


def pval(p: float) -> str:
    return f"{p:.1e}" if p < 1e-3 else f"{p:.3f}"


def ms(x: float) -> str:
    return f"{x:,.0f} ms"


class Data:
    def __init__(self, bundle: dict) -> None:
        self.b = bundle
        self.suites = bundle["suites"]
        self.ext = {m["id"]: m for m in bundle["external_references"]["models"]}
        self.sources = bundle["external_references"]["sources"]
        self.lb = bundle["leaderboard_screenspot_pro"]

    def run(self, suite: str, run_id: str) -> dict:
        for r in self.suites[suite]["runs"]:
            if r["run_id"] == run_id:
                return r
        raise KeyError(f"{run_id} not in {suite}")

    def base(self, suite: str) -> dict:
        return next(r for r in self.suites[suite]["runs"] if r["role"] == "baseline" and r["mean_passes"] == 1.0)

    def lb_rank(self, avg_pct: float) -> tuple[int, int]:
        """Rank if this single score were added to the public leaderboard snapshot."""
        above = sum(1 for e in self.lb["entries"] if e["avg"] > avg_pct)
        return above + 1, len(self.lb["entries"]) + 1

    def lb_small_above(self, avg_pct: float, max_b: float = 2.0) -> list[dict]:
        """Leaderboard entries whose name states a size of max_b billions or less and that score higher."""
        out = []
        for e in self.lb["entries"]:
            m = re.search(r"(?<![\d.])(\d+(?:\.\d+)?)B\b", e["name"])
            if m and float(m.group(1)) <= max_b and e["avg"] > avg_pct:
                out.append(e)
        return sorted(out, key=lambda e: -e["avg"])


def run_line(d: Data, suite: str, r: dict, gpu_note: bool = True) -> str:
    p = r.get("paired")
    delta = f"{sgn(p['delta_pts'])} (p = {pval(p['mcnemar_p'])})" if p else "—"
    lat = "sum of sources, n/a" if r["role"] == "ours_router" else f"{ms(r['p50_ms'])} ({r['gpu']})"
    return f"| {r['label']} | {f2(r['accuracy_pct'])} | [{f2(r['ci_low_pct'])}, {f2(r['ci_high_pct'])}] | {delta} | {r['mean_passes']} | {lat} |"


def results_table(d: Data, suite: str, ids: list[str]) -> str:
    head = "| Run | Accuracy (%) | 95% CI | vs. base (pts, McNemar) | Calls / click | Median latency (GPU) |\n|---|---:|---:|---:|---:|---:|"
    return head + "\n" + "\n".join(run_line(d, suite, d.run(suite, i)) for i in ids)


# --------------------------------------------------------------------------- blog
def build_blog(d: Data, repo_id: str) -> str:
    sp = "screenspot_pro_full"
    og = "osworld_g_full"
    v2 = "screenspot_v2_confirm"
    s42 = "screenspot_pro_seed42"
    base_sp, zc, rg, router = d.base(sp), d.run(sp, BEST_SINGLE), d.run(sp, "full_sspro_v2opd27_qk75_reground"), d.run(sp, BEST_ROUTER)
    geom = d.run(sp, "full_sspro_zc_router_geom_only")
    base_og, og1, og_rg, og_zc = d.base(og), d.run(og, "full_oswg_v2opd27_qk75_1pass"), d.run(og, "full_oswg_v2opd27_qk75_reground"), d.run(og, "full_oswg_v2opd27_qk75_zc")
    base_v2, v2_1 = d.base(v2), d.run(v2, "devconfirm_v2opd27_qk75_1pass")
    base_42, ref4b = d.base(s42), d.run(s42, "sspro_4b_baseline")
    s42_1 = d.run(s42, "sspro200_seed42_v2opd27_qk75_1pass")
    s42_holo4 = d.run(s42, "sspro200_holo4_08b_from27b_reczoom")
    s42_router = d.run(s42, "sspro200_seed42_zc_router_ultra3")
    zcs = d.b["zoom_consistency"]
    oracle = d.b["oracle_unions"]
    h08, h4 = d.ext["holo31_08b"], d.ext["holo31_4b"]
    rank_r, tot = d.lb_rank(router["accuracy_pct"])
    rank_s, _ = d.lb_rank(zc["accuracy_pct"])
    small = d.lb_small_above(zc["accuracy_pct"])
    lbsrc = d.lb["source"]
    n_sp = d.suites[sp]["n"]
    img = lambda k: f"../../site/exports/{PLATES[k]}"

    zc_bins = "\n".join(f"| {b['label']} | {b['n']} | {f1(b['share_pct'])} | {f1(b['accuracy_pct'])} |" for b in zcs["bins"])
    dead = []
    for x in d.b["dead_ends"]:
        status = "re-computed from runs" if x.get("verified") else "documented, run not on Drive"
        extra = f" (+{x['n01_improved']}/−{x['n10_regressed']}, p = {pval(x['mcnemar_p'])})" if x.get("verified") else ""
        dead.append(f"| {x['name']} | {x['benchmark']} | {sgn(x['delta_pts'])}{extra} | {x['cause']} | {status} |")
    dead_tbl = "\n".join(dead)
    small_txt = ", ".join(f"{e['name']} ({f2(e['avg'])})" for e in small) or "none"

    return f"""# Post-training a 0.8B GUI grounding model for professional screens

*What moved ScreenSpot-Pro from {f2(base_sp['accuracy_pct'])} to {f2(zc['accuracy_pct'])} with a single 0.8B model, what did not, and where the result sits among public models.*

All numbers below are generated from the raw `report.json` and `predictions.jsonl` of each run by
`analysis/build_publications.py`. Scores from other teams are quoted from their own reports and were not re-run.

## Summary

- **ScreenSpot-Pro (all {n_sp:,} items).** Base Holo3.1-0.8B: {f2(base_sp['accuracy_pct'])} in our harness.
  Post-trained checkpoint with Zoom Consistency: **{f2(zc['accuracy_pct'])}** ({sgn(zc['paired']['delta_pts'])} pts, +{zc['paired']['n01_improved']}/−{zc['paired']['n10_regressed']} items, McNemar p = {pval(zc['paired']['mcnemar_p'])}), {zc['mean_passes']} model calls per click on average.
  A router over two 0.8B runs reaches {f2(router['accuracy_pct'])}.
- **OSWorld-G (bbox subset, n = {d.suites[og]['n']}).** {f2(base_og['accuracy_pct'])} → **{f2(og1['accuracy_pct'])} in one pass** ({ms(og1['p50_ms'])} median on {og1['gpu']}), {f2(og_rg['accuracy_pct'])} with re-grounding ({ms(og_rg['p50_ms'])}, {og_rg['gpu']}), {f2(og_zc['accuracy_pct'])} with Zoom Consistency.
- **Zoom Consistency is a usable confidence signal.** When the model agrees with itself across zoom levels (zc ≥ {zcs['threshold']}), accuracy is {f1(zcs['high_gate']['accuracy_pct'])} % on {f1(zcs['high_gate']['share_pct'])} % of screens; below, {f1(zcs['low_gate']['accuracy_pct'])} % on the other {f1(zcs['low_gate']['share_pct'])} %.
- **Where it sits.** Added to the public ScreenSpot-Pro leaderboard ({tot - 1} entries, commit `{lbsrc['commit'][:7]}`), the single model would rank {rank_s} of {tot} and the router {rank_r} of {tot}. Small models with zoom-in score higher: {small_txt}. This is not the best small model on that board.

![Table 1]({img('table1')})

## Setup

**Model.** `Hcompany/Holo-3.1-0.8B` (Qwen3.5 architecture, apache-2.0). The model returns a JSON click `{{"x", "y"}}` in a 0–1000 frame normalised to the screenshot.

**Benchmarks.**

| Split | Items | Role |
|---|---:|---|
| ScreenSpot-Pro, full test | {n_sp:,} | headline, same items as the official benchmark |
| ScreenSpot-Pro, seed-42 sample | {d.suites[s42]['n']} | fast screening during development |
| OSWorld-G, bbox items only | {d.suites[og]['n']} | second benchmark; polygon and refusal items dropped by the loader |
| ScreenSpot-v2, dev-confirm | {d.suites[v2]['n']} | held-out dev subset, not the official 1,272 items |

Split files are frozen and hashed (`data/splits/manifest.json`), training pools are de-duplicated against every evaluation image by SHA-256. Every comparison against the base model is paired on the same items and tested with an exact McNemar test (`n01` items fixed, `n10` items broken).

**Hardware.** Runs were executed on NVIDIA A100 and L4 GPUs. Latencies are only ever compared within one GPU type; router latencies are sums of runs measured on different GPUs and are not reported as wall-clock numbers.

## Training: on-policy distillation, then QK-Restore

1. **V2-OPD.** On-policy distillation from `Hcompany/Holo4-27B` (same tokenizer as the student): the 0.8B student generates its own click, the teacher scores that trajectory with a reverse KL weighted by coordinate digit position (GUI-SD, 10:3:1 on hundreds:tens:ones), plus a hidden-state cosine alignment through a projector that is dropped at export. LoRA targets attention, Gated DeltaNet, MLP and the vision PatchMerger; the ViT blocks are not LoRA targets.
2. **QK-Restore 0.75.** The merged delta is re-applied to the base with the Q and K projection deltas scaled by 0.25, which keeps the base model's attention routing on 4K screenshots while retaining most of the distilled behaviour.

One pass, no zoom: seed-42 SS-Pro {f2(base_42['accuracy_pct'])} → {f2(s42_1['accuracy_pct'])}; OSWorld-G {f2(base_og['accuracy_pct'])} → {f2(og1['accuracy_pct'])} (+{og1['paired']['n01_improved']}/−{og1['paired']['n10_regressed']}, p = {pval(og1['paired']['mcnemar_p'])}); ScreenSpot-v2 dev-confirm {f2(base_v2['accuracy_pct'])} → {f2(v2_1['accuracy_pct'])} (p = {pval(v2_1['paired']['mcnemar_p'])}).

## Inference: look again, closer, and check agreement

- **Re-grounding arbiter.** Multi-scale passes are clustered and weighted by effective magnification; when clusters disagree, each candidate is re-asked as the model's own grounding task on a 384 px crop upscaled 1.5×, and the candidate that re-grounds near the crop centre wins. No Yes/No verification, which this model was never trained for.
- **Zoom Consistency + DiMo-GUI.** Coarse-to-fine passes (full view, then crops around the previous click). The score is `zc = max(0, 1 − 2·drift)`, with drift the distance between a pass's click and the previous crop centre, divided by the crop diagonal (Om Labs, 2026; DiMo-GUI, arXiv:2507.00008). It needs no training and no calibration.
- **Router.** Picks one run per item. `full_sspro_router_2spec_v2_base` scores candidates with zc, model confidence and cross-run agreement (weights 0.6 / 0.25 / 0.15); `full_sspro_zc_router_geom_only` uses zc alone. The oracle is the share of items solved by at least one source.

## Results

### ScreenSpot-Pro, all {n_sp:,} items

{results_table(d, sp, [base_sp['run_id'], rg['run_id'], zc['run_id'], geom['run_id'], router['run_id']])}

Oracle of the router sources: {f2(oracle[BEST_ROUTER]['accuracy_pct'])} % for `{BEST_ROUTER}`, {f2(oracle['full_sspro_zc_router_geom_only']['accuracy_pct'])} % for the geometric ZC router. Per-domain and per-type breakdowns are in plate 06 (Detailed view) of the Space.

![Bars]({img('bars')})

### OSWorld-G, bbox subset (n = {d.suites[og]['n']})

{results_table(d, og, [base_og['run_id'], og1['run_id'], og_rg['run_id'], og_zc['run_id']])}

![Latency Pareto, A100 only]({img('pareto_lat')})

### Seed-42 ScreenSpot-Pro sample (n = {d.suites[s42]['n']})

Used for screening. The best single 0.8B run with zoom reaches {f2(s42_holo4['accuracy_pct'])} against {f2(ref4b['accuracy_pct'])} for Holo-3.1-4B in one pass in the same harness; a three-way ZC router reaches {f2(s42_router['accuracy_pct'])} (oracle {f2(oracle['sspro200_seed42_zc_router_ultra3']['accuracy_pct'])}). A pair of recursive-zoom runs has an oracle of {f2(oracle['screenspot_pro_seed42_reczoom_pair']['accuracy_pct'])}: the headroom is in choosing, not in generating.

## Zoom Consistency as calibration

Run `{zcs['run_id']}`, {zcs['n_total']:,} items.

| zc | Items | Share (%) | Accuracy (%) |
|---|---:|---:|---:|
{zc_bins}

The gap between the two sides of the {zcs['threshold']} threshold is {f1(zcs['separation_pts'])} points. In a computer-use loop the low-zc fifth of screens is where an agent should ask, scroll or try another tool instead of clicking.

![Calibration and comparison]({img('parchment')})

## Where this sits among public models

![Pareto]({img('pareto')})

Reported scores, each from the authors' own harness:

| Model | Params | ScreenSpot-Pro | OSWorld-G | Source |
|---|---:|---:|---:|---|
""" + "\n".join(
        f"| {m['label']} | {m['params_b']:g}B | {f1(m['scores']['screenspot_pro'])} | {f1(m['scores']['osworld_g']) if 'osworld_g' in m['scores'] else '—'} | {d.sources[m['source']]['short']} |"
        for m in d.b["external_references"]["models"]
    ) + f"""

Two caveats. First, harnesses differ: H Company reports {f1(h08['scores']['screenspot_pro'])} for Holo3.1-0.8B on ScreenSpot-Pro, our harness measures {f2(base_sp['accuracy_pct'])} for the same weights, so the cleanest comparison is ours against the base in our harness. Second, the {tot - 1}-entry public leaderboard (`{lbsrc['repo']}`, commit `{lbsrc['commit'][:7]}`, {lbsrc['commit_date'][:10]}) places the single model at rank {rank_s} and the router at rank {rank_r}; {len(small)} entries that state 2B parameters or fewer score higher, all with zoom-in. Holo3.1-4B reports {f1(h4['scores']['screenspot_pro'])}.

![Leaderboard neighbourhood]({img('leaderboard')})

## What did not work

| Attempt | Benchmark | Δ (pts) | Cause | Status |
|---|---|---:|---|---|
{dead_tbl}

## Limitations

- One harness, one prompt; external numbers are quoted, not re-run.
- OSWorld-G and ScreenSpot-v2 results are on subsets and are not comparable to official numbers.
- The router uses runs from two checkpoints, one of which is the base model with recursive zoom; it is a system result, not a model result.
- The checkpoint is distilled from a cc-by-nc-4.0 teacher; check the license before any commercial use.

## Reproduce

```bash
python3 analysis/build_benchmark_bundle.py      # raw runs -> site/data/benchmarks_bundle.json
python3 analysis/export_plates.py               # plates -> site/exports/*@2x.png
python3 analysis/build_publications.py          # this article, model card, Space, leaderboard PR
```

Weights: `{repo_id}` (upload pending). Visual gallery of fixed and broken items: `site/gallery.html`.
"""


# --------------------------------------------------------------------------- model card
def build_model_card(d: Data, repo_id: str, license_id: str) -> str:
    sp, og = "screenspot_pro_full", "osworld_g_full"
    zc, router, base_sp = d.run(sp, BEST_SINGLE), d.run(sp, BEST_ROUTER), d.base(sp)
    og1, og_zc, base_og = d.run(og, "full_oswg_v2opd27_qk75_1pass"), d.run(og, "full_oswg_v2opd27_qk75_zc"), d.base(og)
    v2, v2b = d.run("screenspot_v2_confirm", "devconfirm_v2opd27_qk75_1pass"), d.base("screenspot_v2_confirm")
    zcs = d.b["zoom_consistency"]
    rank_s, tot = d.lb_rank(zc["accuracy_pct"])
    name = repo_id.split("/")[-1]
    h08, owl2, ven2 = d.ext["holo31_08b"], d.ext["guiowl15_2b"], d.ext["uivenus15_2b"]

    yaml = f"""---
license: {license_id}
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
- name: {name}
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
      value: {f2(zc['accuracy_pct'])}
      name: Accuracy, Zoom Consistency + DiMo-GUI ({zc['mean_passes']} calls per click)
      verified: false
  - task:
      type: image-text-to-text
      name: GUI grounding
    dataset:
      type: MMInstruction/OSWorld-G
      name: OSWorld-G (bbox items only, n={d.suites[og]['n']})
      split: test
    metrics:
    - type: accuracy
      value: {f2(og1['accuracy_pct'])}
      name: Accuracy, one pass
      verified: false
    - type: accuracy
      value: {f2(og_zc['accuracy_pct'])}
      name: Accuracy, Zoom Consistency + DiMo-GUI
      verified: false
---
"""
    return yaml + f"""
# {name}

`Hcompany/Holo-3.1-0.8B` post-trained for GUI grounding on high-resolution professional screens:
on-policy distillation from `Hcompany/Holo4-27B`, then QK-Restore 0.75. Same architecture, same
tokenizer, same output format as the base model.

## Results

Same harness, same items, base vs. this checkpoint. McNemar test on paired items.

| Benchmark | Mode | Base | This model | Δ | Calls / click |
|---|---|---:|---:|---:|---:|
| ScreenSpot-Pro ({d.suites[sp]['n']:,}) | Zoom Consistency + DiMo-GUI | {f2(base_sp['accuracy_pct'])} | **{f2(zc['accuracy_pct'])}** | {sgn(zc['paired']['delta_pts'])} (p = {pval(zc['paired']['mcnemar_p'])}) | {zc['mean_passes']} |
| OSWorld-G, bbox subset ({d.suites[og]['n']}) | one pass | {f2(base_og['accuracy_pct'])} | **{f2(og1['accuracy_pct'])}** | {sgn(og1['paired']['delta_pts'])} (p = {pval(og1['paired']['mcnemar_p'])}) | 1 |
| OSWorld-G, bbox subset ({d.suites[og]['n']}) | Zoom Consistency + DiMo-GUI | {f2(base_og['accuracy_pct'])} | **{f2(og_zc['accuracy_pct'])}** | {sgn(og_zc['paired']['delta_pts'])} (p = {pval(og_zc['paired']['mcnemar_p'])}) | {og_zc['mean_passes']} |
| ScreenSpot-v2, dev subset ({d.suites['screenspot_v2_confirm']['n']}) | one pass | {f2(v2b['accuracy_pct'])} | **{f2(v2['accuracy_pct'])}** | {sgn(v2['paired']['delta_pts'])} (p = {pval(v2['paired']['mcnemar_p'])}) | 1 |

One-pass median latency on OSWorld-G: {ms(og1['p50_ms'])} on {og1['gpu']}.
A router over this model and the base model with recursive zoom reaches {f2(router['accuracy_pct'])} on ScreenSpot-Pro; this is a two-model system result.

![Table 1](assets/{PLATES['table1']})

**Calibration.** With Zoom Consistency, zc ≥ {zcs['threshold']} on {f1(zcs['high_gate']['share_pct'])} % of ScreenSpot-Pro screens, where accuracy is {f1(zcs['high_gate']['accuracy_pct'])} %; on the remaining {f1(zcs['low_gate']['share_pct'])} %, {f1(zcs['low_gate']['accuracy_pct'])} %.

**Comparison with reported scores** (each from the authors' harness, not re-run):
Holo3.1-0.8B {f1(h08['scores']['screenspot_pro'])}, GUI-Owl-1.5-2B {f1(owl2['scores']['screenspot_pro'])}, UI-Venus-1.5-2B {f1(ven2['scores']['screenspot_pro'])} on ScreenSpot-Pro.
Our harness measures the base Holo3.1-0.8B at {f2(base_sp['accuracy_pct'])}, below the {f1(h08['scores']['screenspot_pro'])} reported by H Company.
On the public ScreenSpot-Pro leaderboard (snapshot `{d.lb['source']['commit'][:7]}`) this model would rank {rank_s} of {tot}.

![Pareto](assets/{PLATES['pareto']})

## Usage

Prompt and output format are those of the base model: a screenshot, an instruction, and a JSON
click `{{"x": int, "y": int}}` in [0, 1000] normalised to the image.

```python
from transformers import AutoModelForImageTextToText, AutoProcessor
from PIL import Image

repo = "{repo_id}"
model = AutoModelForImageTextToText.from_pretrained(repo, torch_dtype="auto", device_map="auto")
processor = AutoProcessor.from_pretrained(repo)

system = ("You are Holo, a GUI grounding agent for computer-use automation. "
          "Given a screenshot and an instruction, locate the exact UI element to click. "
          "Return ONLY a JSON object {{\\"x\\": int, \\"y\\": int}} where x and y are integers "
          "in [0, 1000] normalized to the image with (0, 0) at the top-left corner.")
image = Image.open("screenshot.png").convert("RGB")
messages = [
    {{"role": "system", "content": [{{"type": "text", "text": system}}]}},
    {{"role": "user", "content": [{{"type": "image", "image": image}},
                                 {{"type": "text", "text": "Locate the UI element for: open the export menu"}}]}},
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
- Icon targets remain hard: {f2(zc['icon_pct'])} % on ScreenSpot-Pro icons against {f2(zc['text_pct'])} % on text.
- License: the teacher `Hcompany/Holo4-27B` is cc-by-nc-4.0; this card uses {license_id}.
"""


# --------------------------------------------------------------------------- Space
def build_space(d: Data, repo_id: str, out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for name in ("screenshots.html", "gallery.html"):
        shutil.copy2(SITE / name, out / name)
    for sub in ("data", "exports", "gallery"):
        shutil.copytree(SITE / sub, out / sub)
    zc = d.run("screenspot_pro_full", BEST_SINGLE)
    base = d.base("screenspot_pro_full")
    (out / "README.md").write_text(f"""---
title: Holo-0.8B post-training benchmarks
sdk: static
app_file: index.html
pinned: false
license: {DEFAULT_LICENSE}
short_description: ScreenSpot-Pro and OSWorld-G plates for a 0.8B GUI grounder
---

Interactive benchmark plates and a visual gallery for `{repo_id}`.
Generated by `analysis/build_publications.py` from the raw evaluation runs.
""")
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/><meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Holo-0.8B post-training</title>
<style>
body{{margin:0;font-family:Inter,-apple-system,sans-serif;color:#111827;background:#fff;-webkit-font-smoothing:antialiased}}
main{{max-width:760px;margin:0 auto;padding:64px 28px}}
h1{{font-size:28px;letter-spacing:-.02em;margin:0 0 10px}}
p{{font-size:15px;line-height:1.6;color:#4B5563}}
a{{color:#0F766E;text-decoration:none;border-bottom:1px solid #C6D5CC}}
ul{{padding-left:18px;line-height:2}}
</style></head><body><main>
<h1>Holo-0.8B post-training</h1>
<p>ScreenSpot-Pro, all {d.suites['screenspot_pro_full']['n']:,} items: {f2(base['accuracy_pct'])} for the base Holo3.1-0.8B in our harness,
{f2(zc['accuracy_pct'])} after post-training with Zoom Consistency. Model: <code>{repo_id}</code>.</p>
<ul>
<li><a href="screenshots.html">Benchmark plates</a>: Pareto, bars, comparison table, leaderboard placement</li>
<li><a href="gallery.html">Visual gallery</a>: items fixed and broken by post-training</li>
<li><a href="data/benchmarks_bundle.json">Data</a>: every number on these pages</li>
</ul>
</main></body></html>
""")


# --------------------------------------------------------------------------- leaderboard PR
def leaderboard_entry(preds: Path, description: str, link: str) -> dict:
    from build_benchmark_bundle import SSPRO_APP_TO_DOMAIN  # same mapping as the bundle

    acc: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    with preds.open() as fh:
        for line in fh:
            r = json.loads(line)
            hit = int(bool(r["hit"]))
            keys = ("overall", "app:" + r["application"], "group:" + LB_GROUP[SSPRO_APP_TO_DOMAIN[r["application"]]])
            for k in keys:
                acc[k][r["ui_type"]].append(hit)
                acc[k]["avg"].append(hit)

    def cell(k: str) -> dict:
        return {t: sum(v) / len(v) for t, v in sorted(acc[k].items())}

    return {
        "description": description,
        "link": link,
        "results": {
            "application": {k[4:]: cell(k) for k in sorted(acc) if k.startswith("app:")},
            "group": {k[6:]: cell(k) for k in sorted(acc) if k.startswith("group:")},
            "overall": cell("overall"),
        },
    }


def build_leaderboard_pr(d: Data, repo_id: str, out: Path) -> None:
    import sys

    sys.path.insert(0, str(REPO / "analysis"))
    out.mkdir(parents=True, exist_ok=True)
    root = Path(d.b["source_drive_root"])
    sp = "screenspot_pro_full"
    link = f"https://huggingface.co/{repo_id}"
    specs = {
        "Holo-0.8B-V2-OPD-QK75 (Zoom In)": (
            BEST_SINGLE,
            "Holo3.1-0.8B post-trained by on-policy distillation from Holo4-27B, then QK-Restore 0.75; "
            "Zoom Consistency + DiMo-GUI test-time zoom (full view, 2x crop, finer crop); single 0.8B model; "
            f"{d.run(sp, BEST_SINGLE)['mean_passes']} average model calls/example.",
        ),
        "Holo-0.8B Router (2 x 0.8B, Zoom In)": (
            BEST_ROUTER,
            "Router over two 0.8B runs: Holo-0.8B-V2-OPD-QK75 with re-grounding and base Holo3.1-0.8B with recursive "
            "upscaled zoom; per-item selection from zoom consistency, confidence and agreement; "
            f"{d.run(sp, BEST_ROUTER)['mean_passes']} average model calls/example.",
        ),
    }
    entries = {}
    for name, (run_id, desc) in specs.items():
        e = leaderboard_entry(root / run_id / "predictions.jsonl", desc, link)
        got = round(100 * e["results"]["overall"]["avg"], 2)
        want = d.run(sp, run_id)["accuracy_pct"]
        if abs(got - want) > 0.005:
            raise SystemExit(f"{run_id}: leaderboard entry {got} != bundle {want}")
        entries[name] = e
    (out / "screenspot_pro_entries.json").write_text(json.dumps(entries, indent=2) + "\n")

    single = d.run(sp, BEST_SINGLE)
    rank_s, tot = d.lb_rank(single["accuracy_pct"])
    rank_r, _ = d.lb_rank(d.run(sp, BEST_ROUTER)["accuracy_pct"])
    (out / "PR_BODY.md").write_text(f"""## Add Holo-0.8B-V2-OPD-QK75 to ScreenSpot-Pro

Adds two entries to `results/screenspot_pro.json` (merge the objects of `screenspot_pro_entries.json`):

| Entry | Overall | Text | Icon | Avg. calls |
|---|---:|---:|---:|---:|
""" + "\n".join(
        f"| {n} | {100 * e['results']['overall']['avg']:.2f} | {100 * e['results']['overall']['text']:.2f} | {100 * e['results']['overall']['icon']:.2f} | {d.run(sp, specs[n][0])['mean_passes']} |"
        for n, e in entries.items()
    ) + f"""

- Model: {link}
- Evaluation: all 1,581 ScreenSpot-Pro items, hit = click inside the ground-truth box, one frozen harness.
  Per-application and per-group values are computed from the per-item predictions.
- The base Holo3.1-0.8B scores {f2(d.base(sp)['accuracy_pct'])} in this harness (H Company reports 54.3), so the
  improvement is measured against our own base number.
- The router entry combines two runs, one of which is the base model; it is listed as a system, like other cascades on the board.
- Expected positions against commit `{d.lb['source']['commit'][:7]}`: {rank_s} and {rank_r} of {tot}.
""")


# --------------------------------------------------------------------------- main
def copy_assets(dest: Path, keys: list[str]) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for k in keys:
        shutil.copy2(SITE / "exports" / PLATES[k], dest / PLATES[k])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    ap.add_argument("--license", default=DEFAULT_LICENSE)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    d = Data(json.loads(BUNDLE.read_text()))
    missing = [p for p in PLATES.values() if not (SITE / "exports" / p).exists()]
    if missing:
        raise SystemExit(f"Missing plate exports (run analysis/export_plates.py): {missing}")

    blog = args.out / "blog" / "holo-0.8b-post-training.md"
    blog.parent.mkdir(parents=True, exist_ok=True)
    blog.write_text(build_blog(d, args.model_repo))

    card_dir = args.out / "hf_model_card"
    card_dir.mkdir(parents=True, exist_ok=True)
    (card_dir / "README.md").write_text(build_model_card(d, args.model_repo, args.license))
    copy_assets(card_dir / "assets", ["table1", "pareto"])

    build_space(d, args.model_repo, args.out / "hf_space")
    build_leaderboard_pr(d, args.model_repo, args.out / "leaderboard_pr")

    for p in sorted(args.out.rglob("*.md")) + sorted(args.out.rglob("*.json")):
        if "hf_space/data" not in str(p) and "hf_space/gallery" not in str(p):
            print(p.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
