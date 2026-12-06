"""Token-saving observation options, token counts in run summaries, and the ablation report."""

import json
import sys

import pytest

from browser_agent.observe import relative_url, remove_labels
from browser_agent.rollout import make_env, summarize
from browser_agent.tasks import load_tasks
from browser_agent.types import Observation, StepRecord, Trajectory
from conftest import REPO_ROOT, TASKS_PATH

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import token_ablation_report  # noqa: E402


def test_relative_url_drops_machine_paths():
    assert relative_url("file:///home/me/repo/env/mock_shop.html#cart") == "mock_shop.html#cart"
    assert relative_url("file:///x/mock_shop.html") == "mock_shop.html"
    assert relative_url("http://shop:7770/catalog/item?id=3#top") == "/catalog/item?id=3#top"


def test_remove_labels_keeps_text_not_shown_as_elements():
    text = "Home Cart (0) Coffee Mug Set - $34.00 Add to Cart Shopping cart updated."
    labels = ["Home", "Cart (0)", "Coffee Mug Set", "Add to Cart", "OK"]
    assert remove_labels(text, labels) == "- $34.00 Shopping cart updated."


def test_summary_reports_mean_tokens_of_model_calls():
    def step(i, prompt, completion):
        return StepRecord(
            index=i,
            observation=Observation(url="u"),
            model_output="stop",
            prompt_tokens=prompt,
            completion_tokens=completion,
        )

    trajs = [Trajectory(task_id="a", steps=[step(0, 500, 5), step(1, 300, 7)])]
    summary = summarize(trajs)
    assert (summary["mean_prompt_tokens"], summary["mean_completion_tokens"]) == (400, 6)
    scripted = [Trajectory(task_id="a", steps=[step(0, None, None)])]
    assert summarize(scripted)["mean_prompt_tokens"] is None


@pytest.mark.browser
def test_observation_options_shorten_the_live_page(cfg):
    cfg.observation.relative_url = True
    cfg.observation.dedupe_page_text = True
    with make_env(cfg) as env:
        obs = env.reset(load_tasks(TASKS_PATH)[0])
    assert obs.url.startswith("mock_shop.html")
    assert obs.page_text
    assert not any(e.label in obs.page_text for e in obs.elements if len(e.label) > 2)


def _write_run(runs, name, summary, trajs=None):
    d = runs / f"20261205-120000-{name}"
    d.mkdir()
    (d / "summary.json").write_text(json.dumps(summary))
    if trajs is not None:
        lines = [
            json.dumps({"success": ok, "metadata": {"family": family}}) for family, ok in trajs
        ]
        (d / "trajectories.jsonl").write_text("\n".join(lines))


def test_report_tables_every_variant_against_the_baseline(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    for variant, prompt, wins in [("baseline", 560, 1), ("combined", 336, 2)]:
        _write_run(
            runs,
            f"tok_{variant}_s0",
            {"sequence_tokens": {"mean": prompt + 5}, "train_seconds": 60},
        )
        _write_run(
            runs,
            f"tok_{variant}_s0_test",
            {
                "episodes": 2,
                "success_rate": wins / 2,
                "mean_prompt_tokens": prompt,
                "mean_completion_tokens": 5,
                "mean_step_latency_s": 0.7,
                "mean_steps": 5,
                "invalid_action_rate": 0.0,
            },
            [("add_to_cart", True), ("remove_item", wins == 2)],
        )
    out = tmp_path / "out"
    assert token_ablation_report.main([str(runs), "--out", str(out)]) == 0
    md = (out / "summary.md").read_text()
    assert "| `combined` |" in md and "| 336 | -40% |" in md
    assert "| `combined` | 0 | 1/1 |  | 1/1 |  |" in md
    assert (out / "results.csv").read_text().count("\n") == 3


def test_report_adds_throughput_from_rl_runs(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    test_summary = {
        "episodes": 1,
        "success_rate": 1.0,
        "mean_prompt_tokens": 500,
        "mean_step_latency_s": 0.7,
        "mean_steps": 2,
        "invalid_action_rate": 0.0,
    }
    _write_run(runs, "tok_baseline_s0_test", test_summary, [("add_to_cart", True)])
    for variant, iph, gen in [("baseline", 3000, 0.5), ("combined", 3600, 0.4)]:
        d = runs / f"20261205-130000-tok_{variant}_s0_rl"
        d.mkdir()
        summary = {"interactions": 4, "updates": 1, "train_seconds": 10.0}
        summary |= {"interactions_per_hour": iph, "peak_gpu_memory_gb": 12.0}
        (d / "summary.json").write_text(json.dumps(summary))
        train = {"type": "train", "rollout_s": 4.0, "update_s": 2.0, "success_rate": 0.5}
        train |= {"env_steps": 4, "sequences": 4}
        metrics = [{"type": "eval"}, train]
        (d / "metrics.jsonl").write_text("\n".join(json.dumps(m) for m in metrics))
        step = {"latency_s": gen, "prompt_tokens": 400}
        (d / "rollouts.jsonl").write_text(json.dumps({"steps": [step] * 4}))
    out = tmp_path / "out"
    assert token_ablation_report.main([str(runs), "--out", str(out)]) == 0
    md = (out / "summary.md").read_text()
    assert "| `combined` | 3,600 | +20% | 2,400 | +0% | 400 | 0.400 | 0.500 | 1 of 1 | 12.0 |" in md
    assert (out / "throughput.csv").read_text().count("\n") == 3
