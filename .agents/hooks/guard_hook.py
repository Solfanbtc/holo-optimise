"""Antigravity workspace hook (PreToolUse): guards interactive agy / App sessions in this repo.

Interactive sessions build the harness, so they may edit it, except:
- nobody reads the hidden test split or secrets;
- once harness/FROZEN exists, nobody edits the frozen arbiter (delete FROZEN to unfreeze);
- no command touches hidden paths, no force push.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from loop import guard  # noqa: E402
from loop.guard import tool_paths  # noqa: E402

READ = {"view_file", "list_dir", "list_directory", "find_by_name", "grep_search", "find_file", "search_directory"}
WRITE = {"write_to_file", "replace_file_content", "multi_replace_file_content", "create_file", "edit_file"}


def decide(payload: dict) -> dict:
    call = payload.get("toolCall", {})
    name, args = call.get("name", ""), call.get("args", {}) or {}
    paths = tool_paths(args)
    if name in READ | WRITE:
        for p in paths:
            ok, reason = guard.can_read(p)
            if not ok:
                return {"decision": "deny", "reason": reason}
    if name in WRITE and guard.is_frozen():
        for p in paths:
            r = guard.rel(p)
            if r and any(r.startswith(d + "/") for d in guard.FROZEN_DIRS):
                return {"decision": "deny", "reason": f"frozen arbiter: {r} (delete harness/FROZEN to unfreeze)"}
    if name == "run_command":
        ok, reason = guard.check_command(args.get("CommandLine", ""), strict=False)
        if not ok:
            return {"decision": "deny", "reason": reason}
    return {"decision": "allow"}


if __name__ == "__main__":
    print(json.dumps(decide(json.load(sys.stdin))))
