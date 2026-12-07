"""Hard budget ledger capping total GPU spend (default $200)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
BUDGET_PATH = REPO / "infra" / "budget.json"
DEFAULT_CAP_USD = 200.0


class BudgetExceededError(RuntimeError):
    pass


def load_budget(path: Path = BUDGET_PATH) -> dict[str, Any]:
    if not path.exists():
        return {"cap_usd": DEFAULT_CAP_USD, "spent_usd": 0.0, "entries": []}
    return json.loads(path.read_text(encoding="utf-8"))


def save_budget(data: dict[str, Any], path: Path = BUDGET_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def check_can_spend(estimated_usd: float, path: Path = BUDGET_PATH) -> float:
    """Return remaining USD after this run, or raise BudgetExceededError."""
    b = load_budget(path)
    projected = float(b["spent_usd"]) + float(estimated_usd)
    if projected > float(b["cap_usd"]):
        raise BudgetExceededError(
            f"Run estimated at ${estimated_usd:.2f} would bring spend to "
            f"${projected:.2f} > cap ${b['cap_usd']:.2f}"
        )
    return float(b["cap_usd"]) - projected


def record_spend(
    run_id: str,
    usd: float,
    gpu: str = "local",
    duration_s: float = 0.0,
    notes: str = "",
    path: Path = BUDGET_PATH,
) -> dict[str, Any]:
    b = load_budget(path)
    b["spent_usd"] = round(float(b["spent_usd"]) + float(usd), 6)
    b["entries"].append({
        "time": dt.datetime.now().isoformat(timespec="seconds"),
        "run_id": run_id,
        "usd": round(float(usd), 6),
        "gpu": gpu,
        "duration_s": round(float(duration_s), 2),
        "notes": notes,
    })
    save_budget(b, path)
    return b
