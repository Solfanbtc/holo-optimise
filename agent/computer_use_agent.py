"""Decoupled Computer-Use Agent powered by Holo-3.1-0.8B Grounder + Zoom Consistency Guard.

Follows the winning OSWorld-Verified / Agent-S decoupled architecture:
  - High-level Planner proposes semantic desktop actions (`click`, `double_click`,
    `right_click`, `type`, `hotkey`, `scroll`, `wait`, `done`).
  - Fast local `Holo-0.8B` Grounder resolves visual targets (`target_desc` -> `(x, y)` + `zc`).
  - Self-Verification Guard (Zoom Consistency + Binary Abstention):
      1. If `zc >= tau_confident` and `present=True` -> execute click immediately (~130-270 ms).
      2. If `not present` (Abstention LoRA triggered) -> DO NOT execute a blind click; return
         a structured `replan_needed` observation (`target_not_visible`) so the Planner scrolls,
         opens a menu, or switches window instead of breaking a 15-step OSWorld trajectory!
      3. If `zc < tau_escalate` and a `heavy_grounder` is attached -> selectively escalate
         that single ambiguous step (HoloCascade) before clicking.

Compatible with OSWorld / OSWorld 2.0 / AutomationBench step interfaces (`act(screenshot, goal)`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from PIL import Image


@dataclass
class SemanticAction:
    """High-level action emitted by a Planner before visual coordinate grounding."""

    kind: str  # click | double_click | right_click | type | hotkey | scroll | wait | done
    target_desc: str | None = None
    text: str | None = None
    keys: list[str] = field(default_factory=list)
    scroll_dy: int = 0
    reasoning: str = ""


@dataclass
class GroundingObservation:
    """Output of a visual grounder (fast 0.8B or escalated heavy model)."""

    x: float | None
    y: float | None
    zc: float
    present: bool = True
    latency_ms: float = 0.0
    source_model: str = "holo-0.8b"


@dataclass
class ExecutableAction:
    """Low-level OSWorld / PyAutoGUI-compatible desktop command."""

    kind: str  # click | double_click | right_click | type | hotkey | scroll | wait | done | replan
    x: int | None = None
    y: int | None = None
    text: str | None = None
    keys: list[str] = field(default_factory=list)
    scroll_dy: int = 0
    zc: float | None = None
    escalated: bool = False
    grounder_used: str | None = None
    reason: str = ""

    def to_pyautogui_code(self) -> str:
        """Render an OSWorld-compatible PyAutoGUI command string."""
        if self.kind == "click" and self.x is not None and self.y is not None:
            return f"pyautogui.click({self.x}, {self.y})"
        if self.kind == "double_click" and self.x is not None and self.y is not None:
            return f"pyautogui.doubleClick({self.x}, {self.y})"
        if self.kind == "right_click" and self.x is not None and self.y is not None:
            return f"pyautogui.rightClick({self.x}, {self.y})"
        if self.kind == "type" and self.text is not None:
            return f"pyautogui.write({self.text!r}, interval=0.02)"
        if self.kind == "hotkey" and self.keys:
            args = ", ".join(repr(k) for k in self.keys)
            return f"pyautogui.hotkey({args})"
        if self.kind == "scroll":
            return f"pyautogui.scroll({int(self.scroll_dy)})"
        if self.kind == "wait":
            return "time.sleep(1.0)"
        if self.kind == "done":
            return "DONE"
        return "WAIT"


class GrounderFn(Protocol):
    def __call__(self, image: Image.Image, target_desc: str) -> GroundingObservation: ...


class PlannerFn(Protocol):
    def __call__(
        self,
        image: Image.Image,
        goal: str,
        history: list[dict[str, Any]],
        feedback: str | None,
    ) -> SemanticAction: ...


class HoloComputerUseAgent:
    """OSWorld-ready decoupled Computer-Use Agent with Zoom Consistency & Abstention Guard."""

    POINTER_ACTIONS = {"click", "double_click", "right_click"}

    def __init__(
        self,
        planner: PlannerFn,
        fast_grounder: GrounderFn,
        *,
        heavy_grounder: GrounderFn | None = None,
        tau_escalate: float = 0.85,
        max_replans_per_step: int = 1,
    ) -> None:
        self.planner = planner
        self.fast_grounder = fast_grounder
        self.heavy_grounder = heavy_grounder
        self.tau_escalate = tau_escalate
        self.max_replans_per_step = max_replans_per_step
        self.history: list[dict[str, Any]] = []
        self.stats: dict[str, int] = {
            "steps": 0,
            "fast_clicks": 0,
            "escalated_clicks": 0,
            "abstention_replans": 0,
        }

    def reset(self) -> None:
        self.history.clear()
        for k in self.stats:
            self.stats[k] = 0

    def act(self, screenshot: Image.Image, goal: str) -> ExecutableAction:
        """Execute one perception-plan-ground-verify step on `screenshot`."""
        self.stats["steps"] += 1
        feedback: str | None = None

        for attempt in range(self.max_replans_per_step + 1):
            plan = self.planner(screenshot, goal, list(self.history), feedback)

            if plan.kind not in self.POINTER_ACTIONS:
                exe = ExecutableAction(
                    kind=plan.kind,
                    text=plan.text,
                    keys=list(plan.keys),
                    scroll_dy=plan.scroll_dy,
                    reason=plan.reasoning,
                )
                self.history.append({"plan": plan.kind, "code": exe.to_pyautogui_code()})
                return exe

            if not plan.target_desc:
                feedback = "Pointer action missing target_desc; provide a concrete visible UI target."
                continue

            obs = self.fast_grounder(screenshot, plan.target_desc)
            escalated = False

            # Guard 1: Abstention LoRA / invisible target -> trigger Planner recovery instead of blind click!
            if not obs.present or obs.x is None or obs.y is None:
                self.stats["abstention_replans"] += 1
                feedback = (
                    f"Target '{plan.target_desc}' was not found on the current screen (abstention guard). "
                    "Scroll, open the relevant menu, or choose a visible element instead."
                )
                if attempt < self.max_replans_per_step:
                    continue
                exe = ExecutableAction(
                    kind="replan",
                    zc=obs.zc,
                    grounder_used=obs.source_model,
                    reason=feedback,
                )
                self.history.append({"plan": plan.kind, "target": plan.target_desc, "status": "abstained"})
                return exe

            # Guard 2: Low Zoom Consistency -> selective escalation to heavy cross-family grounder.
            if obs.zc < self.tau_escalate and self.heavy_grounder is not None:
                heavy_obs = self.heavy_grounder(screenshot, plan.target_desc)
                if heavy_obs.present and heavy_obs.x is not None and heavy_obs.y is not None:
                    obs = heavy_obs
                    escalated = True

            if escalated:
                self.stats["escalated_clicks"] += 1
            else:
                self.stats["fast_clicks"] += 1

            exe = ExecutableAction(
                kind=plan.kind,
                x=int(round(obs.x)),
                y=int(round(obs.y)),
                zc=obs.zc,
                escalated=escalated,
                grounder_used=obs.source_model,
                reason=plan.reasoning,
            )
            self.history.append({
                "plan": plan.kind,
                "target": plan.target_desc,
                "code": exe.to_pyautogui_code(),
                "zc": round(obs.zc, 3),
                "escalated": escalated,
            })
            return exe

        return ExecutableAction(kind="wait", reason="max_replans_exceeded")
