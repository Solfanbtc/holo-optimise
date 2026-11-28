"""Per-role Antigravity SDK configuration: visible tools, custom tools and policies."""

from __future__ import annotations

import subprocess
from typing import Any

from google.antigravity import BuiltinTools
from google.antigravity.hooks import policy

from loop import guard
from loop.guard import tool_paths

READ_TOOLS = [
    BuiltinTools.VIEW_FILE, BuiltinTools.LIST_DIR, BuiltinTools.SEARCH_DIR, BuiltinTools.FIND_FILE,
]
WRITE_TOOLS = [BuiltinTools.CREATE_FILE, BuiltinTools.EDIT_FILE]
WEB_TOOLS = [BuiltinTools.SEARCH_WEB, BuiltinTools.READ_URL_CONTENT]

# run_command is never visible: agents cannot run shell commands.
BASE = READ_TOOLS + WRITE_TOOLS + [BuiltinTools.FINISH]
ROLE_TOOLS: dict[str, list[BuiltinTools]] = {
    "director": BASE,
    "scout": BASE + WEB_TOOLS,
    "implementer": BASE,
    "critic": BASE,
    "analyst": BASE,
}

UNIT_TEST_DIRS = ("tests/strategies", "tests/train")


def run_unit_tests(target: str) -> str:
    """Run the unit tests of one experiment directory.

    Args:
        target: Either 'tests/strategies' or 'tests/train'.

    Returns:
        The pytest summary output.
    """
    if target.rstrip("/") not in UNIT_TEST_DIRS:
        return f"refused: target must be one of {list(UNIT_TEST_DIRS)}"
    proc = subprocess.run(
        [str(guard.REPO / ".venv" / "bin" / "python"), "-m", "pytest", "-q", target],
        cwd=guard.REPO, capture_output=True, text=True, timeout=600,
    )
    return (proc.stdout + proc.stderr)[-4000:]


ROLE_CUSTOM_TOOLS = {
    "director": [],
    "scout": [],
    "implementer": [run_unit_tests],
    "critic": [],
    "analyst": [],
}


def hidden_read(args: dict[str, Any]) -> bool:
    return any(not guard.can_read(p)[0] for p in tool_paths(args))


def write_out_of_scope(role: str):
    def predicate(args: dict[str, Any]) -> bool:
        paths = tool_paths(args)
        # Fail closed: a write call without a recognizable path is denied.
        return not paths or any(not guard.can_write(role, p)[0] for p in paths)
    return predicate


def build_policies(role: str) -> list:
    policies = [policy.deny_all()]
    for tool in ROLE_TOOLS[role]:
        policies.append(policy.allow(tool.value))
    for tool in READ_TOOLS + WRITE_TOOLS:
        policies.append(policy.deny(
            tool.value, when=hidden_read, name=f"hidden-{tool.value}",
            reason="the test split and secrets are hidden from agents",
        ))
    for tool in WRITE_TOOLS:
        policies.append(policy.deny(
            tool.value, when=write_out_of_scope(role), name=f"scope-{tool.value}",
            reason=f"role '{role}' may only write under {list(guard.WRITABLE[role])}",
        ))
    for fn in ROLE_CUSTOM_TOOLS[role]:
        policies.append(policy.allow(fn.__name__))
    return policies
