"""Common interface for every GUI grounding inference strategy."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from PIL import Image


@dataclass
class Prediction:
    x: float | None
    y: float | None
    confidence: float = 1.0
    raw_output: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    passes: int = 1
    meta: dict[str, Any] = field(default_factory=dict)


class Strategy(ABC):
    name: str = "unnamed"

    @abstractmethod
    def predict(self, image: Image.Image, instruction: str, model: Any) -> Prediction:
        """Predict pixel coordinates (x, y) in the original image space."""
