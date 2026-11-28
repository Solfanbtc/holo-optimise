"""Run one approved experiment through the frozen arbiter.

The arbiter (harness/eval.py) is built in lot 2; until then this raises.
"""

from __future__ import annotations

from loop.schemas import ExperimentSpec


class EvaluatorNotReady(RuntimeError):
    pass


def run(spec: ExperimentSpec) -> dict:
    raise EvaluatorNotReady(
        f"experiment {spec.id}: the arbiter (harness/eval.py) does not exist yet (lot 2)"
    )
