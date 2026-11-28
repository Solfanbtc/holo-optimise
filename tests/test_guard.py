from loop import guard


def test_test_split_is_unreadable():
    assert not guard.can_read("data/splits/test/screenspot_pro.jsonl")[0]
    assert not guard.can_read(".env")[0]
    assert guard.can_read("data/splits/dev_search.jsonl")[0]


def test_outside_repo_is_denied():
    assert not guard.can_read("/etc/passwd")[0]
    assert not guard.can_write("implementer", "/tmp/x.py")[0]
    assert not guard.can_write("implementer", "strategies/../harness/eval.py")[0]


def test_role_write_scopes():
    assert guard.can_write("implementer", "strategies/zoom.py")[0]
    assert not guard.can_write("implementer", "harness/eval.py")[0]
    assert not guard.can_write("implementer", "program.md")[0]
    assert guard.can_write("director", "research/hypotheses/h001.md")[0]
    assert not guard.can_write("director", "strategies/zoom.py")[0]
    assert not guard.can_write("unknown-role", "research/x.md")[0]


def test_prefix_is_not_substring_match():
    assert not guard.can_write("implementer", "strategies_evil/x.py")[0]


def test_commands():
    assert not guard.check_command("cat data/splits/test/a.jsonl")[0]
    assert not guard.check_command("gcloud compute instances create x")[0]
    assert not guard.check_command("git push --force origin main")[0]
    assert guard.check_command("uv run pytest tests/strategies")[0]


def test_scope_violations():
    changed = ["strategies/zoom.py", "research/insights.md", "harness/eval.py"]
    assert guard.scope_violations(changed) == ["harness/eval.py"]
