"""Drop-in GUI Grounding SDK & Agent S2 / OSWorld VM Adapter for Holo-3.1-0.8B (V5-ULTRA).

Turns our 0.8B model (+ optional <1M Dual-Head & resize_to_origin fast_adaptive zoom) into
a direct grounding engine for multi-step desktop VM agents (Agent S2, OSWorld, MCP, local Mac):

    from sdk.holo_grounder import HoloGrounder
    grounder = HoloGrounder("path/to/holo_08b_v5_ultra", dual_head_path="path/to/dual_head.pt")
    res = grounder.ground(pil_screenshot, "Click the Export to PDF button")
    # -> GroundingResult(x=1420.5, y=88.0, confidence=0.94, passes=2, latency_ms=218.4, ...)

Also exposes a zero-dependency OpenAI-compatible HTTP endpoint (`python -m sdk.holo_grounder --serve`)
so any planner (Claude, Gemini, GPT) inside OSWorld / Agent S2 can offload clicks to local 0.8B.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from PIL import Image

from harness import models
from harness.eval_fast import (
    _batched_generate,
    _load_dual_head,
    _make_upscaled_crop,
    _predict_dual_head_peaks_batch,
)
from strategies.dual_head_agreement import compute_dual_head_decision
from strategies.fast_adaptive import should_zoom_pass2


@dataclass
class GroundingResult:
    x: float
    y: float
    x_norm: float
    y_norm: float
    confidence: float
    passes: int
    latency_ms: float
    dual_head_agreement: float | None = None
    action: str = "click"

    def to_osworld_pyautogui(self) -> str:
        """Format exact PyAutoGUI command compatible with OSWorld VM executors."""
        return f"pyautogui.click({int(round(self.x))}, {int(round(self.y))})"


class HoloGrounder:
    """Single-model drop-in GUI grounder supporting CUDA (H100/A100/L4), Apple MPS, and CPU."""

    def __init__(
        self,
        model_id: str,
        *,
        dual_head_path: str | None = None,
        mode: str = "fast_adaptive",
        soft_digit: bool = True,
        resize_to_origin: bool = True,
        use_kernels: bool = False,
        device: str | None = None,
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.model_id = model_id
        self.mode = mode
        self.soft_digit = soft_digit
        self.resize_to_origin = resize_to_origin
        self.device = device or (
            "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
        dtype = (
            torch.bfloat16
            if (self.device == "mps" or (self.device == "cuda" and torch.cuda.is_bf16_supported()))
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            dtype=dtype,
            device_map="auto" if self.device == "cuda" else None,
            use_kernels=bool(use_kernels and self.device == "cuda"),
        )
        if self.device == "mps":
            self.model = self.model.to(self.device)
        self.model.eval()
        self.dual_head, self.dual_meta = (
            _load_dual_head(dual_head_path, self.device) if dual_head_path else (None, {})
        )

    def ground(self, image: Image.Image | str | Path, instruction: str) -> GroundingResult:
        """Ground a single instruction on a screenshot and return pixel + normalized coordinates."""
        if not isinstance(image, Image.Image):
            with Image.open(image) as im:
                image = im.convert("RGB")
        else:
            image = image.convert("RGB")
        w, h = image.size
        t0 = time.perf_counter()

        t1, lp1, _, _, _ = _batched_generate(
            self.model, self.processor, [image], [instruction], self.device, soft_digit=self.soft_digit
        )
        px, py = models.parse_coordinates(t1[0], w, h)
        best_lp = lp1[0]
        passes = 1
        dh_agree: float | None = None

        if px is None or py is None:
            px, py = w * 0.5, h * 0.5

        dd = None
        if self.dual_head is not None:
            peaks = _predict_dual_head_peaks_batch(
                self.model, self.processor, self.dual_head, self.dual_meta, [image], [instruction], self.device
            )[0]
            dd = compute_dual_head_decision(peaks, (px, py), (w, h))
            dh_agree = dd.agreement

        need_zoom = self.mode != "baseline" and (
            (dd is not None and dd.action == "targeted_dual_zoom")
            or (
                not (dd is not None and dd.action == "fast_accept_dual_agree" and (py / max(h, 1)) >= 0.14)
                and should_zoom_pass2(best_lp, px, py, (w, h))
            )
        )

        if need_zoom:
            peaks_to_zoom = [(px, py)]
            if dd is not None and dd.action == "targeted_dual_zoom" and len(dd.candidate_peaks) >= 2:
                peaks_to_zoom.append(dd.candidate_peaks[1])
            for cand_idx, (zx, zy) in enumerate(peaks_to_zoom):
                up, box, cw, ch = _make_upscaled_crop(
                    image, zx, zy, 0.50, 2.0, resize_to_origin=self.resize_to_origin
                )
                tz, lpz, _, _, _ = _batched_generate(
                    self.model, self.processor, [up], [instruction], self.device, soft_digit=self.soft_digit
                )
                passes += 1
                lx, ly = models.parse_coordinates(tz[0], cw, ch)
                if lx is not None and ly is not None and 0.04 * cw <= lx <= 0.96 * cw and 0.04 * ch <= ly <= 0.96 * ch:
                    fx = max(0.0, min(float(w - 1), box[0] + lx))
                    fy = max(0.0, min(float(h - 1), box[1] + ly))
                    if cand_idx == 0 or lpz[0] > best_lp + 0.08:
                        px, py, best_lp = fx, fy, lpz[0]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return GroundingResult(
            x=round(float(px), 2),
            y=round(float(py), 2),
            x_norm=round(float(px) / max(float(w), 1.0), 5),
            y_norm=round(float(py) / max(float(h), 1.0), 5),
            confidence=round(math.exp(max(-8.0, min(0.0, float(best_lp)))), 4),
            passes=passes,
            latency_ms=round(elapsed_ms, 1),
            dual_head_agreement=dh_agree,
        )


def serve_http(grounder: HoloGrounder, host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start a lightweight JSON HTTP grounding server for OSWorld / Agent S2 multi-step VMs."""

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path not in {"/ground", "/v1/ground"}:
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            instr = str(payload.get("instruction", "")).strip()
            if "image_b64" in payload:
                raw = base64.b64decode(payload["image_b64"])
                im = Image.open(io.BytesIO(raw)).convert("RGB")
            elif "image_path" in payload:
                im = Image.open(payload["image_path"]).convert("RGB")
            else:
                self.send_error(400, "Missing image_b64 or image_path")
                return
            res = grounder.ground(im, instr)
            body = json.dumps({**asdict(res), "pyautogui": res.to_osworld_pyautogui()}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), _Handler)
    print(f"[HoloGrounder] Listening on http://{host}:{port}/ground (model={grounder.model_id})", flush=True)
    server.serve_forever()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dual-head", default=None)
    parser.add_argument("--mode", choices=["baseline", "fast_adaptive"], default="fast_adaptive")
    parser.add_argument("--image", default=None, help="Single image path to ground")
    parser.add_argument("--instruction", default=None, help="UI instruction for single image")
    parser.add_argument("--serve", action="store_true", help="Run HTTP server for OSWorld / Agent S2")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    grounder = HoloGrounder(args.model, dual_head_path=args.dual_head, mode=args.mode)
    if args.serve:
        serve_http(grounder, host=args.host, port=args.port)
        return 0
    if args.image and args.instruction:
        res = grounder.ground(args.image, args.instruction)
        print(json.dumps({**asdict(res), "pyautogui": res.to_osworld_pyautogui()}, indent=2))
        return 0
    parser.error("Provide --serve OR both --image and --instruction")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
