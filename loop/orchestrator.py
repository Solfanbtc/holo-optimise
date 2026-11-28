"""Research orchestrator: director -> implementer -> checks -> critic -> arbiter.

Each role is a separate Antigravity SDK agent with its own prompt, visible tools and
policies (see loop/policies.py). Every gate between roles is deterministic Python.
Runtime state (journal, specs, leaderboard) lives in runs/, outside git.

Usage:
    GEMINI_API_KEY=... .venv/bin/python -m loop.orchestrator --cycles 1
"""

from __future__ import annotations

import argparse
import asyncio
import datetime as dt
import json
import os
import subprocess

from google.antigravity import Agent, CapabilitiesConfig, LocalAgentConfig
from google.antigravity.types import BudgetConfig

from loop import guard, run_experiment
from loop.policies import ROLE_CUSTOM_TOOLS, ROLE_TOOLS, build_policies
from loop.schemas import ExperimentSpec, Verdict

REPO = guard.REPO
RUNS = REPO / "runs"
JOURNAL = RUNS / "experiments.jsonl"
SPECS = RUNS / "specs"
LEADERBOARD = RUNS / "leaderboard.md"

# Hard cap on model calls per role invocation. Optional model override per role:
# HOLO_MODEL_DIRECTOR, HOLO_MODEL_IMPLEMENTER, ...
MAX_MODEL_CALLS = {"director": 30, "scout": 60, "implementer": 80, "critic": 30, "analyst": 40}


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, capture_output=True, text=True, check=True
    ).stdout.strip()


def dirty() -> bool:
    return bool(git("status", "--porcelain"))


def log(entry: dict) -> None:
    entry = {"time": dt.datetime.now().isoformat(timespec="seconds"), **entry}
    RUNS.mkdir(exist_ok=True)
    with JOURNAL.open("a") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(entry, ensure_ascii=False))


def role_prompt(role: str) -> str:
    program = (REPO / "program.md").read_text()
    role_md = (REPO / "agents" / f"{role}.md").read_text()
    return f"{role_md}\n\n---\n\n{program}"


async def ask(role: str, prompt: str, schema=None) -> str:
    model = os.environ.get(f"HOLO_MODEL_{role.upper()}")
    config = LocalAgentConfig(
        system_instructions=role_prompt(role),
        capabilities=CapabilitiesConfig(enabled_tools=ROLE_TOOLS[role]),
        policies=build_policies(role),
        tools=ROLE_CUSTOM_TOOLS[role],
        workspaces=[str(REPO)],
        response_schema=schema,
        budget_config=BudgetConfig(max_model_calls=MAX_MODEL_CALLS[role]),
        **({"model": model} if model else {}),
    )
    async with Agent(config) as agent:
        response = await agent.chat(prompt)
        return await response.text()


def parse(model, text: str):
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    return model.model_validate_json(text)


def deterministic_checks(spec: ExperimentSpec, base: str) -> list[str]:
    problems = [f"frozen arbiter modified: {f}" for f in guard.verify_frozen()]
    changed = [c for c in git("diff", "--name-only", base).splitlines() if c]
    changed += [c for c in git("ls-files", "--others", "--exclude-standard").splitlines() if c]
    scope = guard.WRITABLE["implementer"]
    problems += [f"out of scope: {c}" for c in guard.scope_violations(changed, scope)]
    if not changed:
        problems.append("implementer changed nothing")
    test_dir = "tests/strategies" if spec.kind == "strategy" else "tests/train"
    if (REPO / test_dir).exists():
        proc = subprocess.run(
            [str(REPO / ".venv" / "bin" / "python"), "-m", "pytest", "-q", test_dir],
            cwd=REPO, capture_output=True, text=True,
        )
        if proc.returncode != 0:
            problems.append(f"unit tests failed:\n{proc.stdout[-2000:]}")
    return problems


async def propose(base: str) -> ExperimentSpec:
    state = {
        "leaderboard": LEADERBOARD.read_text() if LEADERBOARD.exists() else "empty",
        "recent_experiments": JOURNAL.read_text().splitlines()[-20:] if JOURNAL.exists() else [],
    }
    spec = parse(ExperimentSpec, await ask(
        "director",
        "Propose the next experiment as JSON matching the schema.\n"
        f"State: {json.dumps(state, ensure_ascii=False)}",
        schema=ExperimentSpec,
    ))
    # The director may only touch research/ (policy-enforced): keep its notes on the base branch.
    if dirty():
        git("add", "research")
        git("commit", "-m", f"research(director): notes for {spec.id}")
    return spec


async def experiment(spec: ExperimentSpec, base: str) -> dict:
    await ask("implementer", f"Implement this experiment spec:\n{spec.model_dump_json(indent=2)}")
    problems = deterministic_checks(spec, base)
    if problems:
        return {"stage": "checks", "status": "failed", "problems": problems}
    verdict = parse(Verdict, await ask(
        "critic",
        "Review this experiment before launch. Return JSON matching the schema.\n"
        f"Spec:\n{spec.model_dump_json(indent=2)}\n\nDiff:\n{git('diff', base)[-20000:]}",
        schema=Verdict,
    ))
    if verdict.decision == "BLOCK":
        return {"stage": "critic", "status": "blocked", "reasons": verdict.reasons}
    git("add", "-A")
    git("commit", "-m", f"exp({spec.id}): {spec.hypothesis[:60]}")
    try:
        return {"stage": "eval", "status": "done", "result": run_experiment.run(spec)}
    except run_experiment.EvaluatorNotReady as e:
        return {"stage": "eval", "status": "pending", "reason": str(e)}


async def cycle(base: str) -> None:
    spec = await propose(base)
    SPECS.mkdir(parents=True, exist_ok=True)
    (SPECS / f"{spec.id}.json").write_text(spec.model_dump_json(indent=2))
    bad = [f for f in spec.files if not guard.can_write("implementer", f)[0]]
    branch = f"exp/{spec.id}"
    if bad:
        log({"id": spec.id, "stage": "spec", "status": "rejected", "reason": f"files out of scope: {bad}"})
        return
    if git("branch", "--list", branch):
        log({"id": spec.id, "stage": "spec", "status": "rejected", "reason": f"{branch} already exists"})
        return
    git("checkout", "-b", branch)
    try:
        entry = await experiment(spec, base)
    except Exception as e:  # noqa: BLE001 - one failed cycle must not kill the loop
        entry = {"stage": "error", "status": "failed", "reason": repr(e)}
    finally:
        # Unfinished work stays on the experiment branch, never on the base.
        if dirty():
            git("add", "-A")
            git("commit", "-m", f"exp({spec.id}): work in progress")
        git("checkout", base)
    log({"id": spec.id, "branch": branch, **entry})


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, default=1)
    args = parser.parse_args()
    if dirty():
        raise SystemExit("working tree is dirty: commit or stash before running the loop")
    if guard.verify_frozen():
        raise SystemExit(f"frozen arbiter modified: {guard.verify_frozen()}")
    base = git("rev-parse", "--abbrev-ref", "HEAD")
    for _ in range(args.cycles):
        await cycle(base)


if __name__ == "__main__":
    asyncio.run(main())
