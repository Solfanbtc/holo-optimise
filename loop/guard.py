"""Scope guard shared by the SDK policies, the Antigravity hooks and CI.

One source of truth for what agents may read, write and run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Paths no agent may read: the hidden test split and secrets.
FORBIDDEN_READ = ("data/splits/test", "data/test", "runs/test", ".env")

# Paths each role may write (repo-relative prefixes).
WRITABLE = {
    "director": ("research/",),
    "scout": ("research/hypotheses/",),
    "implementer": ("strategies/", "train/", "tests/strategies/", "tests/train/"),
    "critic": ("research/reviews/",),
    "analyst": ("research/",),
}

# What an experiment branch (exp/*) may change, checked in CI.
EXPERIMENT_SCOPE = WRITABLE["implementer"] + ("research/",)

# Frozen arbiter: once harness/FROZEN exists, these files must match its hashes.
FROZEN_MANIFEST = REPO / "harness" / "FROZEN"
FROZEN_DIRS = ("harness", "data/splits")

COMMAND_DENYLIST = ("git push --force", "git push -f", "rm -rf /", "gcloud", "gsutil")

# Argument keys that carry file paths in Antigravity tool calls (SDK and hooks).
PATH_KEYS = (
    "path", "file_path", "directory_path", "TargetFile", "AbsolutePath",
    "DirectoryPath", "SearchPath", "SearchDirectory", "output_path",
)


def tool_paths(args: dict) -> list[str]:
    return [str(args[k]) for k in PATH_KEYS if args.get(k)]


def rel(path: str | Path) -> str | None:
    """Repo-relative POSIX path, or None if the path is outside the repo."""
    p = Path(path)
    if not p.is_absolute():
        p = REPO / p
    try:
        return p.resolve().relative_to(REPO).as_posix()
    except ValueError:
        return None


def _under(r: str, prefixes: tuple[str, ...]) -> bool:
    return any(r == p.rstrip("/") or r.startswith(p.rstrip("/") + "/") for p in prefixes)


def can_read(path: str | Path) -> tuple[bool, str]:
    r = rel(path)
    if r is None:
        return False, f"outside the repository: {path}"
    if _under(r, FORBIDDEN_READ):
        return False, f"hidden path (test split or secrets): {r}"
    return True, ""


def can_write(role: str, path: str | Path) -> tuple[bool, str]:
    r = rel(path)
    if r is None:
        return False, f"outside the repository: {path}"
    allowed = WRITABLE.get(role, ())
    if not _under(r, allowed):
        return False, f"role '{role}' may only write under {list(allowed)}, not {r}"
    return True, ""


def check_command(command: str, strict: bool = True) -> tuple[bool, str]:
    """Deny commands touching hidden paths. Strict mode (agent loop) also applies the denylist."""
    if strict:
        for token in COMMAND_DENYLIST:
            if token in command:
                return False, f"command contains forbidden token '{token}'"
    elif "push --force" in command or "push -f" in command:
        return False, "force push is forbidden"
    for hidden in FORBIDDEN_READ:
        if hidden in command:
            return False, f"command references hidden path '{hidden}'"
    return True, ""


def is_frozen() -> bool:
    return FROZEN_MANIFEST.exists()


def _frozen_files() -> list[Path]:
    files: list[Path] = []
    for d in FROZEN_DIRS:
        root = REPO / d
        if root.exists():
            files += [f for f in root.rglob("*") if f.is_file() and f != FROZEN_MANIFEST]
    return sorted(files)


def _hash_frozen() -> dict[str, str]:
    return {
        f.relative_to(REPO).as_posix(): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in _frozen_files()
    }


def freeze() -> None:
    FROZEN_MANIFEST.write_text(json.dumps(_hash_frozen(), indent=2, sort_keys=True) + "\n")


def verify_frozen() -> list[str]:
    """Return the list of arbiter files that differ from the frozen manifest."""
    if not is_frozen():
        return []
    expected = json.loads(FROZEN_MANIFEST.read_text())
    actual = _hash_frozen()
    return sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))


def scope_violations(changed: list[str], scope: tuple[str, ...] = EXPERIMENT_SCOPE) -> list[str]:
    return [c for c in changed if not _under(c, scope)]


def _changed_files(base: str) -> list[str]:
    out = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...HEAD"],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze", help="write harness/FROZEN with current hashes")
    sub.add_parser("verify", help="fail if frozen arbiter files changed")
    scope = sub.add_parser("scope", help="fail if an experiment branch leaves its scope")
    scope.add_argument("--base", default="origin/main")
    args = parser.parse_args(argv)

    if args.cmd == "freeze":
        freeze()
        print(f"frozen {len(_frozen_files())} files")
        return 0
    if args.cmd == "verify":
        bad = verify_frozen()
        for b in bad:
            print(f"modified frozen file: {b}")
        return 1 if bad else 0
    bad = scope_violations(_changed_files(args.base))
    for b in bad:
        print(f"out of experiment scope: {b}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
