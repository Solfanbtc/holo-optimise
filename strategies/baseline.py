"""Baseline single-pass grounding strategy matching Holo3.1's [0, 1000] coordinate recipe."""

from __future__ import annotations

from typing import Any

from PIL import Image

from harness.models import parse_coordinates
from strategies.base import Prediction, Strategy

SYSTEM_PROMPT = (
    "You are Holo, a GUI grounding agent for computer-use automation. "
    "Given a screenshot and an instruction, locate the exact UI element to click. "
    "Return ONLY a JSON object {\"x\": int, \"y\": int} where x and y are integers "
    "in [0, 1000] normalized to the image with (0, 0) at the top-left corner."
)


class BaselineStrategy(Strategy):
    name = "baseline"

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        out = model.generate(
            image=image,
            user_prompt=f"Locate the UI element for: {instruction}",
            system_prompt=SYSTEM_PROMPT,
            max_new_tokens=20,
            temperature=0.0,
        )
        w, h = image.size
        x, y = parse_coordinates(out.text, w, h)
        return Prediction(
            x=x,
            y=y,
            confidence=1.0 if (x is not None and y is not None) else 0.0,
            raw_output=out.text,
            input_tokens=out.input_tokens,
            output_tokens=out.output_tokens,
            passes=1,
            meta={"latency_ms": out.latency_ms},
        )
