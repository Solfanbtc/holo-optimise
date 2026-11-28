"""Model backend abstraction and coordinate parser for H Company's Holo3.1 models."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image


@dataclass
class ModelOutput:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    mean_logprob: float | None = None


def _to_pixels(x_raw: float, y_raw: float, img_width: int, img_height: int, normalized_scale: float = 1000.0) -> tuple[float, float]:
    """Map Holo3.1 [0, 1000] coordinates (or [0, 1] floats) to image pixel coordinates."""
    if 0.0 <= x_raw <= 1.0 and 0.0 <= y_raw <= 1.0 and (isinstance(x_raw, float) or isinstance(y_raw, float)):
        if x_raw != int(x_raw) or y_raw != int(y_raw):
            return x_raw * img_width, y_raw * img_height
    if x_raw <= normalized_scale and y_raw <= normalized_scale:
        return (x_raw / normalized_scale) * img_width, (y_raw / normalized_scale) * img_height
    return max(0.0, min(float(img_width), x_raw)), max(0.0, min(float(img_height), y_raw))


def parse_coordinates(text: str, img_width: int, img_height: int) -> tuple[float | None, float | None]:
    """Extract click (x, y) in pixels from Holo3.1 text/JSON/tool-call output."""
    if not text:
        return None, None

    # 0. Native Holo-3.1 XML tool call: <parameter=x>420</parameter><parameter=y>180</parameter>
    mx = re.search(r"<parameter\s*=\s*x\s*>\s*(-?\d+(?:\.\d+)?)\s*</parameter>", text, re.IGNORECASE)
    my = re.search(r"<parameter\s*=\s*y\s*>\s*(-?\d+(?:\.\d+)?)\s*</parameter>", text, re.IGNORECASE)
    if mx and my:
        return _to_pixels(float(mx.group(1)), float(my.group(1)), img_width, img_height)

    # 1. Try JSON snippets (including inside <tool_call>...</tool_call> or markdown fences).
    for match in re.finditer(r"\{[^{}]*\}", text):
        try:
            obj = json.loads(match.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            if "x" in obj and "y" in obj:
                try:
                    return _to_pixels(float(obj["x"]), float(obj["y"]), img_width, img_height)
                except (TypeError, ValueError):
                    pass
            for key in ("coordinate", "coordinates", "point", "click"):
                val = obj.get(key)
                if isinstance(val, (list, tuple)) and len(val) == 2:
                    try:
                        return _to_pixels(float(val[0]), float(val[1]), img_width, img_height)
                    except (TypeError, ValueError):
                        pass

    # 2. Named x=..., y=... or malformed Holo JSON {"x": 936, 494}.
    m = re.search(r"x\s*[=:]\s*(-?\d+(?:\.\d+)?)\s*[,;\s]+y\s*[=:]\s*(-?\d+(?:\.\d+)?)", text, re.IGNORECASE)
    if m:
        return _to_pixels(float(m.group(1)), float(m.group(2)), img_width, img_height)

    m = re.search(r"\{\s*\"?x\"?\s*:\s*(-?\d+(?:\.\d+)?)\s*,\s*(?:\"?y\"?\s*:\s*)?(-?\d+(?:\.\d+)?)\s*\}", text, re.IGNORECASE)
    if m:
        return _to_pixels(float(m.group(1)), float(m.group(2)), img_width, img_height)

    # 3. <point>x y</point> or (x, y) or [x, y].
    m = re.search(r"<point>\s*(-?\d+(?:\.\d+)?)[,\s]+(-?\d+(?:\.\d+)?)\s*</point>", text, re.IGNORECASE)
    if m:
        return _to_pixels(float(m.group(1)), float(m.group(2)), img_width, img_height)

    m = re.search(r"[\(\[]\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*[\)\]]", text)
    if m:
        return _to_pixels(float(m.group(1)), float(m.group(2)), img_width, img_height)

    return None, None


class HoloModel:
    model_id: str = "base"

    def generate(
        self,
        image: Image.Image,
        user_prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> ModelOutput:
        raise NotImplementedError


class DummyHoloModel(HoloModel):
    """Deterministic mock model for unit tests without GPU or weights."""

    def __init__(self, response_text: str = '{"x": 500, "y": 500}', latency_ms: float = 5.0):
        self.model_id = "dummy"
        self.response_text = response_text
        self.latency_ms = latency_ms

    def generate(
        self,
        image: Image.Image | list[Image.Image],
        user_prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        return_confidence: bool = False,
        **kwargs: Any,
    ) -> ModelOutput:
        return ModelOutput(
            text=self.response_text,
            input_tokens=256,
            output_tokens=10,
            latency_ms=self.latency_ms,
            mean_logprob=-0.05 if return_confidence else None,
        )


class TransformersHoloModel(HoloModel):
    """Local PyTorch / Transformers runner for Holo3.1 (Apple Silicon MPS, CUDA, or CPU)."""

    def __init__(
        self,
        model_id: str = "Hcompany/Holo-3.1-0.8B",
        device: str | None = None,
        dtype: str = "auto",
    ):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device

        torch_dtype = torch.bfloat16 if dtype == "auto" and device in {"cuda", "mps"} else (
            getattr(torch, dtype) if dtype != "auto" else torch.float32
        )

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=torch_dtype,
            device_map=device if device == "cuda" else None,
        )
        if device != "cuda":
            self.model = self.model.to(device)
        self.model.eval()
        self._torch = torch

    def _sync(self) -> None:
        if self.device == "cuda":
            self._torch.cuda.synchronize()
        elif self.device == "mps":
            self._torch.mps.synchronize()

    def generate(
        self,
        image: Image.Image | list[Image.Image],
        user_prompt: str,
        system_prompt: str = "",
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        return_confidence: bool = False,
        tools: list[dict[str, Any]] | None = None,
        stop_strings: list[str] | None = None,
        **kwargs: Any,
    ) -> ModelOutput:
        images = image if isinstance(image, list) else [image]
        messages: list[dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": [{"type": "text", "text": system_prompt}]})
        user_content: list[dict[str, Any]] = [{"type": "image", "image": im} for im in images]
        user_content.append({"type": "text", "text": user_prompt})
        messages.append({"role": "user", "content": user_content})

        template_kwargs: dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if tools:
            template_kwargs["tools"] = tools
        try:
            inputs = self.processor.apply_chat_template(
                messages, enable_thinking=False, **template_kwargs
            )
        except TypeError:
            inputs = self.processor.apply_chat_template(messages, **template_kwargs)
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        input_tokens = int(inputs["input_ids"].shape[-1])

        effective_stops = stop_strings if stop_strings is not None else (["</tool_call>"] if tools else ["}"])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
            "stop_strings": effective_stops,
            "tokenizer": self.processor.tokenizer,
        }
        if return_confidence:
            gen_kwargs["output_scores"] = True
            gen_kwargs["return_dict_in_generate"] = True
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        gen_kwargs.update(kwargs)

        self._sync()
        t0 = time.perf_counter()
        with self._torch.inference_mode():
            raw_out = self.model.generate(**inputs, **gen_kwargs)
        self._sync()
        latency_ms = (time.perf_counter() - t0) * 1000.0

        mean_logprob: float | None = None
        if return_confidence and hasattr(raw_out, "sequences"):
            output_ids = raw_out.sequences
            generated = output_ids[0, input_tokens:]
            scores = raw_out.scores or ()
            if scores and generated.numel() > 0:
                lps = []
                for step_logits, tok_id in zip(scores, generated):
                    log_probs = self._torch.log_softmax(step_logits[0].float(), dim=-1)
                    lps.append(float(log_probs[int(tok_id)].item()))
                if lps:
                    mean_logprob = sum(lps) / len(lps)
        else:
            output_ids = raw_out
            generated = output_ids[0, input_tokens:]

        text = self.processor.decode(generated, skip_special_tokens=True).strip()
        return ModelOutput(
            text=text,
            input_tokens=input_tokens,
            output_tokens=int(generated.shape[-1]),
            latency_ms=latency_ms,
            mean_logprob=mean_logprob,
        )


def load_model(model_id: str, device: str | None = None) -> HoloModel:
    if model_id == "dummy":
        return DummyHoloModel()
    return TransformersHoloModel(model_id=model_id, device=device)
