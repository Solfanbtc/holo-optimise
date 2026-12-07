import importlib.util
from pathlib import Path

from loop import policies

ROOT = Path(__file__).resolve().parent.parent


def _hook():
    spec = importlib.util.spec_from_file_location("guard_hook", ROOT / ".agents/hooks/guard_hook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_run_command_never_visible():
    for tools in policies.ROLE_TOOLS.values():
        assert "run_command" not in [t.value for t in tools]


def test_only_scout_has_web():
    for role, tools in policies.ROLE_TOOLS.items():
        has_web = "search_web" in [t.value for t in tools]
        assert has_web == (role == "scout")


def test_predicates():
    assert policies.hidden_read({"file_path": str(ROOT / "data/splits/test/x.jsonl")})
    assert not policies.hidden_read({"file_path": str(ROOT / "strategies/zoom.py")})
    out = policies.write_out_of_scope("implementer")
    assert out({"TargetFile": str(ROOT / "harness/eval.py")})
    assert not out({"TargetFile": str(ROOT / "strategies/zoom.py")})
    assert out({}), "a write without a path must be denied"


def test_policies_build_for_every_role():
    for role in policies.ROLE_TOOLS:
        assert policies.build_policies(role)


def test_unit_test_tool_refuses_other_targets():
    assert policies.run_unit_tests("harness").startswith("refused")


def test_interactive_hook():
    decide = _hook().decide
    deny = decide({"toolCall": {"name": "view_file", "args": {"AbsolutePath": str(ROOT / "data/splits/test/a.jsonl")}}})
    assert deny["decision"] == "deny"
    cmd = decide({"toolCall": {"name": "run_command", "args": {"CommandLine": "git push --force"}}})
    assert cmd["decision"] == "deny"
    ok = decide({"toolCall": {"name": "replace_file_content", "args": {"TargetFile": str(ROOT / "harness/eval.py")}}})
    assert ok["decision"] == "allow", "harness is editable while not frozen"
