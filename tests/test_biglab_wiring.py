"""Integration checks for Big-Lab Disruption wiring (WaveUI loader, CLI flags & script syntax)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from harness import eval_fast
from train import data_builder

REPO = Path(__file__).resolve().parent.parent


def test_wave_ui_loader_exported_and_callable() -> None:
    assert hasattr(data_builder, "load_wave_ui_25k")
    assert callable(data_builder.load_wave_ui_25k)


def test_eval_fast_accepts_ocr_snap_and_abstention_lora_args() -> None:
    import inspect
    sig = inspect.signature(eval_fast.run_fast_eval)
    assert "ocr_snap" in sig.parameters
    assert "abstention_lora" in sig.parameters


def test_biglab_script_passes_bash_syntax_check() -> None:
    script = REPO / "scripts" / "run_biglab_disruption.sh"
    assert script.exists()
    res = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
