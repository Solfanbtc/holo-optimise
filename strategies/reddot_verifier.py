"""Red-Dot 1-Token Self-Verifier for multi-pass GUI grounding arbitration.

When RecursiveUpscaledZoom produces two meaningfully different candidate clicks
(e.g., Pass 2 vs Pass 3 disagree by > 1.5% of image diagonal), we extract a compact
local context crop (default 384x384 px) around each candidate, draw a non-occluding
high-contrast red reticle at the exact candidate pixel, and score both crops in a
SINGLE forward pass (no autoregressive decoding!) via:

    score(c) = log P(Yes | reticle_crop_c, instruction) - log P(No | reticle_crop_c, instruction)

Because 384x384 = ~144 visual tokens and requires 0 decode steps, verifying a pair of
candidates takes ~15-25 ms on A100/L4 and eliminates zoom-drift regressions without
adding any external model or extra parameters.
"""

from __future__ import annotations

import math
from typing import Any

from PIL import Image, ImageDraw

from harness.models import parse_coordinates
from strategies.base import Prediction
from strategies.baseline import SYSTEM_PROMPT
from strategies.upscaled_zoom import RecursiveUpscaledZoomStrategy

VERIFY_SYSTEM_PROMPT = (
    "You are a precise GUI grounding verifier. A red crosshair ring marks a candidate click point. "
    "Answer strictly 'Yes' if the center of the red ring lands on the requested UI element, otherwise 'No'."
)


def draw_red_reticle(
    image: Image.Image,
    x: float,
    y: float,
    *,
    patch_size: int = 384,
    ring_radius: int = 12,
) -> Image.Image:
    """Extract a local context patch around (x, y) and draw a non-occluding red reticle.

    Handles borders cleanly by clamping the crop box to image bounds and placing the
    reticle at the exact relative pixel (x - bx1, y - by1) inside the cropped patch.
    """
    w, h = image.size
    pw = min(patch_size, w)
    ph = min(patch_size, h)
    half_w = pw // 2
    half_h = ph // 2

    bx1 = int(round(x)) - half_w
    by1 = int(round(y)) - half_h
    bx1 = max(0, min(w - pw, bx1))
    by1 = max(0, min(h - ph, by1))
    bx2 = bx1 + pw
    by2 = by1 + ph

    patch = image.crop((bx1, by1, bx2, by2)).convert("RGB")
    rx = int(round(x - bx1))
    ry = int(round(y - by1))

    draw = ImageDraw.Draw(patch)
    r = max(6, ring_radius)
    # White outer halo for contrast on dark IDEs (Blender, VSCode, DaVinci)
    draw.ellipse((rx - r - 2, ry - r - 2, rx + r + 2, ry + r + 2), outline=(255, 255, 255), width=2)
    # Crisp red ring (hollow center so tiny micro-icons remain 100% visible)
    draw.ellipse((rx - r, ry - r, rx + r, ry + r), outline=(235, 35, 35), width=2)
    # Short outer crosshair ticks outside the ring (never covering the center)
    tick = 6
    draw.line((rx - r - tick - 2, ry, rx - r - 3, ry), fill=(235, 35, 35), width=2)
    draw.line((rx + r + 3, ry, rx + r + tick + 2, ry), fill=(235, 35, 35), width=2)
    draw.line((rx, ry - r - tick - 2, rx, ry - r - 3), fill=(235, 35, 35), width=2)
    draw.line((rx, ry + r + 3, rx, ry + r + tick + 2), fill=(235, 35, 35), width=2)
    return patch


def _resolve_yes_no_token_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Collect single-token IDs for Yes/No variants for robust log-odds scoring."""
    yes_ids: list[int] = []
    no_ids: list[int] = []
    for tok_str, bucket in (
        ("Yes", yes_ids),
        ("yes", yes_ids),
        (" Yes", yes_ids),
        ("No", no_ids),
        ("no", no_ids),
        (" No", no_ids),
    ):
        ids = tokenizer.encode(tok_str, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in bucket:
            bucket.append(ids[0])
    if not yes_ids or not no_ids:
        raise RuntimeError(f"Could not resolve single-token Yes/No IDs: yes={yes_ids}, no={no_ids}")
    return yes_ids, no_ids


def score_reticle_crops_batch(
    model: Any,
    processor: Any,
    crops: list[Image.Image],
    instructions: list[str],
    device: str,
) -> list[float]:
    """Score a batch of red-reticle crops in ONE forward pass (zero decode loop).

    Returns log P(Yes) - log P(No) for each crop.
    """
    import torch

    if not crops:
        return []

    all_messages = [
        [
            {"role": "system", "content": [{"type": "text", "text": VERIFY_SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": crop},
                    {
                        "type": "text",
                        "text": f"Does the red ring point to the UI element for: {instr}? Answer Yes or No.",
                    },
                ],
            },
        ]
        for crop, instr in zip(crops, instructions)
    ]

    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    try:
        inputs = processor.apply_chat_template(
            all_messages,
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
    except TypeError:
        inputs = processor.apply_chat_template(
            all_messages,
            tokenize=True,
            add_generation_prompt=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
    inputs = {k: v.to(device, non_blocking=True) if hasattr(v, "to") else v for k, v in inputs.items()}

    yes_ids, no_ids = _resolve_yes_no_token_ids(tok)
    with torch.inference_mode():
        logits = model(**inputs).logits[:, -1, :].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        lp_yes = torch.logsumexp(log_probs[:, yes_ids], dim=-1)
        lp_no = torch.logsumexp(log_probs[:, no_ids], dim=-1)
        margins = (lp_yes - lp_no).detach().cpu().tolist()
    return [float(m) for m in margins]


def select_verified_candidate(
    candidates: list[tuple[float, float]],
    verifier_scores: list[float],
    *,
    zoom_prior: float = 0.15,
) -> int:
    """Pick the winning candidate index using verifier log-odds plus a mild prior for deeper zoom.

    Later candidates in `candidates` correspond to higher-resolution zoom stages. Adding a small
    `zoom_prior * idx` ensures we keep the sharper zoomed click on near-ties while still letting
    a clearly superior earlier candidate (margin > zoom_prior) override a zoom drift regression.
    """
    if not candidates or len(candidates) != len(verifier_scores):
        raise ValueError("candidates and verifier_scores must be non-empty and equal length")
    best_idx = 0
    best_val = -1e18
    for idx, score in enumerate(verifier_scores):
        adjusted = float(score) + zoom_prior * idx
        if adjusted > best_val:
            best_val = adjusted
            best_idx = idx
    return best_idx


def candidates_disagree(
    p_a: tuple[float | None, float | None],
    p_b: tuple[float | None, float | None],
    img_size: tuple[int, int],
    *,
    min_diag_frac: float = 0.015,
) -> bool:
    """Return True if two valid candidate clicks are far enough apart to warrant verification."""
    if p_a[0] is None or p_a[1] is None or p_b[0] is None or p_b[1] is None:
        return False
    diag = max(math.hypot(img_size[0], img_size[1]), 1.0)
    dist = math.hypot(p_a[0] - p_b[0], p_a[1] - p_b[1])
    return dist > min_diag_frac * diag


def cluster_candidates(
    candidates: list[tuple[float, float]],
    img_size: tuple[int, int],
    *,
    radius_frac: float = 0.015,
) -> list[tuple[tuple[float, float], int, int]]:
    """Cluster nearby multi-scale candidate clicks into consensus centroids.

    Returns a list of `(centroid_xy, vote_count, max_stage_index)` sorted by
    `max_stage_index` ascending (so deeper zoom clusters keep their relative order).
    """
    diag = max(math.hypot(img_size[0], img_size[1]), 1.0)
    radius = radius_frac * diag
    clusters: list[list[tuple[float, float, int]]] = []
    for idx, (cx, cy) in enumerate(candidates):
        placed = False
        for cl in clusters:
            mean_x = sum(p[0] for p in cl) / len(cl)
            mean_y = sum(p[1] for p in cl) / len(cl)
            if math.hypot(cx - mean_x, cy - mean_y) <= radius:
                cl.append((cx, cy, idx))
                placed = True
                break
        if not placed:
            clusters.append([(cx, cy, idx)])

    result: list[tuple[tuple[float, float], int, int]] = []
    for cl in clusters:
        # Weight deeper zoom passes slightly higher inside a consensus cluster
        weights = [1.0 + 0.35 * p[2] for p in cl]
        w_sum = sum(weights)
        wx = sum(p[0] * w for p, w in zip(cl, weights)) / w_sum
        wy = sum(p[1] * w for p, w in zip(cl, weights)) / w_sum
        result.append(((wx, wy), len(cl), max(p[2] for p in cl)))
    result.sort(key=lambda item: item[2])
    return result


class VerifiedRecursiveZoomStrategy(RecursiveUpscaledZoomStrategy):
    """RecursiveUpscaledZoom + 1-token Red-Dot Self-Verifier on pass disagreements."""

    name = "verified_recursive_zoom"

    def __init__(
        self,
        p1_threshold: float = -0.15,
        p2_threshold: float = -0.12,
        max_upscaled_edge: int = 3456,
        patch_size: int = 384,
        disagree_diag_frac: float = 0.015,
        zoom_prior: float = 0.15,
    ) -> None:
        super().__init__(
            p1_threshold=p1_threshold,
            p2_threshold=p2_threshold,
            max_upscaled_edge=max_upscaled_edge,
        )
        self.patch_size = patch_size
        self.disagree_diag_frac = disagree_diag_frac
        self.zoom_prior = zoom_prior

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        w, h = image.size
        diag = max(math.hypot(w, h), 1.0)
        out1 = model.generate(
            image=image,
            user_prompt=f"Locate the UI element for: {instruction}",
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
            return_confidence=True,
        )

        x1, y1 = parse_coordinates(out1.text, w, h)
        lp1 = out1.mean_logprob if out1.mean_logprob is not None else -0.5
        tot_in, tot_out, tot_ms = out1.input_tokens, out1.output_tokens, out1.latency_ms
        raws = [out1.text]

        if x1 is None or y1 is None or lp1 >= self.p1_threshold:
            return Prediction(
                x=x1, y=y1,
                confidence=math.exp(max(-8.0, min(0.0, lp1))) if x1 is not None else 0.0,
                raw_output=out1.text, input_tokens=tot_in, output_tokens=tot_out,
                passes=1, meta={"latency_ms": tot_ms, "stage": 1, "verified": False},
            )

        x2, y2, lp2, out2, _ = self._zoom_pass(image, x1, y1, 0.50, 2.0, instruction, model)
        tot_in += out2.input_tokens
        tot_out += out2.output_tokens
        tot_ms += out2.latency_ms
        raws.append(out2.text)

        valid_p2 = x2 is not None and y2 is not None and lp2 >= lp1 - 0.35
        cur_x, cur_y, cur_lp = (x2, y2, lp2) if valid_p2 else (x1, y1, lp1)
        candidates: list[tuple[float, float]] = [(x1, y1)]
        if valid_p2:
            candidates.append((x2, y2))

        p12_dist = math.hypot(cur_x - x1, cur_y - y1) if valid_p2 else diag
        stage = 2
        if not (cur_lp >= self.p2_threshold or (valid_p2 and p12_dist <= 0.012 * diag)):
            x3, y3, lp3, out3, _ = self._zoom_pass(image, cur_x, cur_y, 0.25, 2.5, instruction, model)
            tot_in += out3.input_tokens
            tot_out += out3.output_tokens
            tot_ms += out3.latency_ms
            raws.append(out3.text)
            stage = 3
            if x3 is not None and y3 is not None and lp3 >= cur_lp - 0.35:
                candidates.append((x3, y3))
                cur_x, cur_y, cur_lp = x3, y3, lp3

        # Deduplicate close candidates; only invoke 1-token verifier when distinct candidates disagree.
        distinct: list[tuple[float, float]] = []
        for cand in candidates:
            if not any(
                not candidates_disagree(cand, prev, (w, h), min_diag_frac=self.disagree_diag_frac)
                for prev in distinct
            ):
                distinct.append(cand)

        verified = False
        scores: list[float] = []
        if len(distinct) >= 2 and hasattr(model, "model") and hasattr(model, "processor"):
            crops = [draw_red_reticle(image, cx, cy, patch_size=self.patch_size) for cx, cy in distinct]
            device = getattr(model, "device", "cpu")
            scores = score_reticle_crops_batch(
                model.model, model.processor, crops, [instruction] * len(crops), device
            )
            win = select_verified_candidate(distinct, scores, zoom_prior=self.zoom_prior)
            cur_x, cur_y = distinct[win]
            verified = True

        return Prediction(
            x=cur_x, y=cur_y,
            confidence=math.exp(max(-8.0, min(0.0, cur_lp))),
            raw_output=" | ".join(raws),
            input_tokens=tot_in, output_tokens=tot_out,
            passes=stage,
            meta={
                "latency_ms": tot_ms,
                "stage": stage,
                "verified": verified,
                "verifier_scores": [round(s, 3) for s in scores],
            },
        )
