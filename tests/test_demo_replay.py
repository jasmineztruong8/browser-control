"""demo/replay.py rebuilds a recorded episode in the browser and writes the player page."""

import json
import sys

import pytest

from browser_agent.rollout import make_env, make_policy, run_episode
from browser_agent.tasks import load_tasks
from browser_agent.types import save_jsonl
from conftest import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "demo"))
import replay  # noqa: E402


@pytest.mark.browser
def test_replay_follows_the_recorded_episode(cfg, tmp_path, capsys):
    cfg.tasks.path = str(replay.TASKS)
    cfg.policy.name = "scripted"
    task = next(t for t in load_tasks(replay.TASKS, "test") if t.id.startswith("update_"))
    with make_env(cfg) as env:
        traj = run_episode(env, make_policy(cfg), task, cfg)
    run = tmp_path / "20261205-000000-scripted_test"
    run.mkdir()
    save_jsonl([traj], run / "trajectories.jsonl")

    assert replay.main(["--task", task.id, "--out", str(tmp_path), f"Scripted={run}"]) == 0
    assert "warning" not in capsys.readouterr().out
    page = (tmp_path / f"{task.id}.html").read_text()
    data = json.loads(page.split("const DATA = ", 1)[1].split(";\n", 1)[0])
    agent = data["agents"][0]
    assert agent["label"] == "Scripted" and agent["success"]
    assert len(agent["steps"]) == len(traj.steps)
    clicks = [s for s in agent["steps"] if s["kind"] in ("click", "type")]
    assert clicks and all(s["box"] for s in clicks)
