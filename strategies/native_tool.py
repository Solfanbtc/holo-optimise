"""Native H Company Holo-3.1 function-calling strategy (Point 0: exact official tool schema)."""

from __future__ import annotations

from typing import Any

from PIL import Image

from harness.models import parse_coordinates
from strategies.base import Prediction, Strategy

CLICK_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "click",
            "description": "Click at normalized (x, y) coordinates in [0, 1000] on the screen, with (0, 0) at top-left.",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "description": "Normalized X coordinate in [0, 1000]."},
                    "y": {"type": "integer", "description": "Normalized Y coordinate in [0, 1000]."},
                },
                "required": ["x", "y"],
            },
        },
    }
]

NATIVE_SYSTEM_PROMPT = (
    "You are Holo, a GUI grounding agent. Locate the requested UI element on the screenshot "
    "and call the click tool with integer coordinates in [0, 1000]."
)


class NativeToolStrategy(Strategy):
    name = "native_tool"

    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        out = model.generate(
            image=image,
            user_prompt=f"Click on: {instruction}",
            system_prompt=NATIVE_SYSTEM_PROMPT,
            tools=CLICK_TOOLS,
            stop_strings=["</tool_call>"],
            max_new_tokens=48,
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
