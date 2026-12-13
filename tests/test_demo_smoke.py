"""Demo smoke tests: the parts of demo/run.py that run before any model is loaded.

These need no GPU, no adapters and no model download, so they run in CI. The model-backed
paths (--check, --compare, --eval) are exercised by hand before each presentation, as
described in demo/README.md, Part 2.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from browser_agent.tasks import load_tasks

DEMO = Path(__file__).resolve().parents[1] / "demo" / "run.py"
V2_TASKS = DEMO.parents[1] / "data" / "tasks" / "mock_shop_v2.json"


def run_demo(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(DEMO), *args], capture_output=True, text=True, timeout=120
    )


def load_demo_module():
    spec = importlib.util.spec_from_file_location("demo_run", DEMO)
    module = importlib.util.module_from_spec(spec)
    sys.modules["demo_run"] = module
    spec.loader.exec_module(module)
    return module


def test_list_prints_every_test_task():
    result = run_demo("--list")
    assert result.returncode == 0, result.stderr
    lines = result.stdout.strip().splitlines()
    test_ids = {t.id for t in load_tasks(V2_TASKS, "test")}
    assert len(lines) == len(test_ids) == 47
    assert {line.split()[0] for line in lines} == test_ids


def test_showcase_tasks_are_held_out_test_tasks():
    demo = load_demo_module()
    test_ids = {t.id for t in load_tasks(V2_TASKS, "test")}
    assert demo.SHOWCASE, "the demo menu needs at least one task"
    assert set(demo.SHOWCASE) <= test_ids


def test_missing_adapter_fails_with_a_clear_message(tmp_path):
    result = run_demo("--task", "add_mug_green_x3", "--adapter", str(tmp_path / "nope"))
    assert result.returncode != 0
    assert "no RL adapter" in result.stderr
    assert "Traceback" not in result.stderr


def test_unknown_task_fails_with_a_clear_message():
    pytest.importorskip("torch")  # building the config picks a device, which imports torch
    result = run_demo("--task", "no_such_task", "--adapter", "none")
    assert result.returncode != 0
    assert "no test task 'no_such_task'" in result.stderr
    assert "Traceback" not in result.stderr
