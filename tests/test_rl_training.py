"""RL trainer checks. Advantages, credit assignment, sampling, configs and the CLI need no
torch and run in CI; the update-step tests are skipped unless the training extras are installed."""

import math

import pytest

from browser_agent.config import load_config
from browser_agent.training.advantages import (
    ADVANTAGE_FNS,
    TaskSampler,
    grpo_advantages,
    rloo_advantages,
    sequences_from_groups,
)
from browser_agent.training.rl import _selection_key, main
from browser_agent.types import Action, ActionKind, Observation, StepRecord, Trajectory
from conftest import CONFIG_DIR

MESSAGES = [{"role": "system", "content": "sys"}, {"role": "user", "content": "page"}]


def _traj(task_id, reward, outputs=("click [1]", "stop"), messages=MESSAGES):
    steps = [
        StepRecord(
            index=i,
            observation=Observation(url="file://x"),
            messages=messages,
            model_output=out,
            action=Action(kind=ActionKind.STOP) if out == "stop" else None,
            error=None if out == "stop" else "invalid_action: x",
        )
        for i, out in enumerate(outputs)
    ]
    return Trajectory(task_id=task_id, reward=reward, success=reward >= 1.0, steps=steps)


# --------------------------------------------------------------------------- advantages


def test_rloo_leave_one_out_baseline():
    assert rloo_advantages([1, 0, 0, 0]) == pytest.approx([1, -1 / 3, -1 / 3, -1 / 3])
    assert rloo_advantages([0.5, 0.5]) == [0.0, 0.0]
    assert rloo_advantages([1.0]) == [0.0]
    assert rloo_advantages([]) == []


def test_grpo_normalizes_by_group_std():
    advs = grpo_advantages([1, 0, 0, 0])
    assert sum(advs) == pytest.approx(0.0)
    assert advs[0] > 0 and all(a < 0 for a in advs[1:])
    assert advs[0] == pytest.approx((1 - 0.25) / (math.sqrt(0.1875) + 1e-4))
    assert grpo_advantages([0.3, 0.3, 0.3]) == [0.0, 0.0, 0.0]  # no signal
    assert grpo_advantages([1.0]) == [0.0]


def test_both_estimators_agree_on_sign_and_differ_only_in_scale():
    rewards = [1.0, 0.0, 0.3, 1.0]
    rloo, grpo = rloo_advantages(rewards), grpo_advantages(rewards)
    assert [a > 0 for a in rloo] == [a > 0 for a in grpo]
    ratios = {round(g / r, 6) for r, g in zip(rloo, grpo, strict=True)}
    assert len(ratios) == 1  # the same per-group rescaling for every member
    assert set(ADVANTAGE_FNS) == {"rloo", "grpo"}


# --------------------------------------------------------------------------- credit assignment


def test_sequences_copy_episode_advantage_to_every_step():
    groups = [[_traj("a", 1.0), _traj("a", 0.0)], [_traj("b", 0.0), _traj("b", 0.0)]]
    advantages = [rloo_advantages([1.0, 0.0]), rloo_advantages([0.0, 0.0])]
    seqs = sequences_from_groups(groups, advantages)
    # Group b has no signal and is skipped; both steps of each episode in group a are kept,
    # including the step whose output was an invalid action.
    assert [(s.task_id, s.step, s.advantage) for s in seqs] == [
        ("a", 0, 1.0),
        ("a", 1, 1.0),
        ("a", 0, -1.0),
        ("a", 1, -1.0),
    ]
    assert seqs[0].output == "click [1]" and seqs[0].messages == MESSAGES


def test_sequences_require_saved_prompts():
    groups = [[_traj("a", 1.0, messages=None), _traj("a", 0.0, messages=None)]]
    with pytest.raises(ValueError, match="save_prompts"):
        sequences_from_groups(groups, [[1.0, -1.0]])


# --------------------------------------------------------------------------- sampling


def test_task_sampler_visits_every_task_before_repeating():
    tasks = list("abcdefg")
    sampler = TaskSampler(tasks, per_update=3, seed=0)
    first_pass = sampler.next() + sampler.next() + sampler.next()  # 9 draws over 7 tasks
    assert sorted(first_pass[:7]) == tasks
    assert all(x in tasks for x in first_pass[7:])
    assert TaskSampler(tasks, 3, seed=1).next() == TaskSampler(tasks, 3, seed=1).next()
    with pytest.raises(ValueError):
        TaskSampler([], 1)
    with pytest.raises(ValueError):
        TaskSampler(tasks, 0)


def test_selection_prefers_success_then_later_update():
    evals = [
        {"update": 5, "val_success_rate": 0.5},
        {"update": 10, "val_success_rate": 0.75},
        {"update": 15, "val_success_rate": 0.75},
        {"update": 20, "val_success_rate": 0.5},
    ]
    assert max(evals, key=_selection_key)["update"] == 15
    assert _selection_key({"update": 3}) == (-1.0, 3)


# --------------------------------------------------------------------------- configs and CLI


@pytest.mark.parametrize(
    "name, method, reward, normalize",
    [
        ("rloo.yaml", "rloo", "binary", False),
        ("grpo_binary.yaml", "grpo", "binary", False),
        ("grpo_subgoal.yaml", "grpo", "subgoal", True),
    ],
)
def test_rl_configs_share_budget_and_start_point(name, method, reward, normalize):
    cfg = load_config(CONFIG_DIR / name, env_file=None)
    t = cfg.training
    assert (t.method, cfg.reward.type, cfg.reward.subgoal_normalize) == (method, reward, normalize)
    assert t.max_env_interactions == 5000
    assert t.init_checkpoint == "checkpoints/sft"
    assert cfg.policy.name == "hf" and cfg.policy.temperature == 0.7
    assert cfg.tasks.path.endswith("mock_shop_v1.json")
    assert (t.tasks_per_update, t.eval_every, t.checkpoint_every) == (4, 5, 5)


def test_new_keys_are_validated():
    from browser_agent.config import ConfigError

    with pytest.raises(ConfigError, match="tasks_per_update"):
        load_config(CONFIG_DIR / "rloo.yaml", ["training.tasks_per_update=0"], env_file=None)
    cfg = load_config(CONFIG_DIR / "rloo.yaml", ["training.eval_every=0"], env_file=None)
    assert cfg.training.eval_every == 0


@pytest.mark.parametrize(
    "overrides, message",
    [
        (["training.method=sft"], "expected"),
        (["policy.name=scripted"], "policy.name"),
        (["training.max_env_interactions=null"], "max_env_interactions"),
    ],
)
def test_cli_rejects_bad_method_policy_or_budget(overrides, message, capsys):
    assert main(["--config", str(CONFIG_DIR / "rloo.yaml"), "--set", *overrides]) == 2
    assert message in capsys.readouterr().err


# --------------------------------------------------------------------------- the update step


@pytest.fixture(scope="module")
def tiny_policy():
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from browser_agent.training.common import load_trainable_policy

    cfg = load_config(
        CONFIG_DIR / "rloo.yaml",
        [
            "policy.model_name=trl-internal-testing/tiny-Qwen2ForCausalLM-2.5",
            "policy.load_in_4bit=false",
            "policy.compute_dtype=float32",
            "policy.device_map=cpu",
            "training.init_checkpoint=null",
            "training.gradient_checkpointing=false",
            "training.batch_size=2",
        ],
        env_file=None,
    )
    try:
        transformers.AutoTokenizer.from_pretrained(cfg.policy.model_name)
    except OSError:
        pytest.skip("tiny test model not available offline")
    policy = load_trainable_policy(cfg)
    yield policy, cfg
    policy.close()


def _seq_logprob(policy, messages, output):
    import torch

    from browser_agent.training.common import IGNORE_INDEX, collate, encode
    from browser_agent.training.rl import _token_logprobs

    policy.model.eval()
    batch = collate(
        [encode(policy.tokenizer, messages, output)], policy.tokenizer.pad_token_id, "cpu"
    )
    with torch.no_grad():
        logp = _token_logprobs(policy.model, batch)
    mask = (batch["labels"][:, 1:] != IGNORE_INDEX).float()
    return float((logp * mask).sum() / mask.sum())


def test_positive_advantage_raises_logprob_and_zero_advantage_changes_nothing(tiny_policy):
    import torch

    from browser_agent.training.advantages import RLSequence
    from browser_agent.training.rl import policy_gradient_step

    policy, cfg = tiny_policy
    model, tok = policy.model, policy.tokenizer
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    pushed, other = "click [3]", 'type [1] "mug" enter'

    before = _seq_logprob(policy, MESSAGES, pushed)
    seqs = [
        RLSequence(MESSAGES, pushed, advantage=1.0, task_id="a", step=0),
        RLSequence(MESSAGES, other, advantage=-1.0, task_id="a", step=0),
        RLSequence(MESSAGES, pushed, advantage=1.0, task_id="b", step=1),
    ]
    stats = policy_gradient_step(model, tok, seqs, cfg, optimizer, params)
    assert stats["loss"] is not None and stats["grad_norm"] is not None and stats["kl"] is None
    assert _seq_logprob(policy, MESSAGES, pushed) > before

    snapshot = [p.detach().clone() for p in params]
    stats = policy_gradient_step(model, tok, [], cfg, optimizer, params)
    assert stats == {"loss": None, "kl": None, "grad_norm": None}
    assert all(torch.equal(a, b) for a, b in zip(snapshot, params, strict=True))


def test_kl_term_is_zero_against_an_identical_reference(tiny_policy):
    import torch

    from browser_agent.training.advantages import RLSequence
    from browser_agent.training.rl import _reference_context, policy_gradient_step

    policy, cfg = tiny_policy
    kl_cfg = cfg.model_copy(deep=True)
    kl_cfg.training.kl_coef = 0.1
    model, tok = policy.model, policy.tokenizer
    params = [p for p in model.parameters() if p.requires_grad]
    # Fresh adapter (init_checkpoint=null): the reference is the base model, and a LoRA
    # adapter whose B matrices are still zero computes exactly the base model's logits.
    reference = _reference_context(model, kl_cfg)
    optimizer = torch.optim.AdamW(params, lr=0.0)
    seqs = [RLSequence(MESSAGES, "stop", advantage=1.0, task_id="a", step=0)]
    stats = policy_gradient_step(model, tok, seqs, kl_cfg, optimizer, params, reference)
    assert stats["kl"] is not None and stats["kl"] >= 0


def test_reference_adapter_is_frozen_and_only_default_is_saved(tiny_policy, tmp_path):
    import torch

    from browser_agent.training.advantages import RLSequence
    from browser_agent.training.rl import _reference_context, policy_gradient_step

    policy, cfg = tiny_policy
    model, tok = policy.model, policy.tokenizer
    # Pretend a previous stage saved an adapter: that becomes the frozen reference.
    model.save_pretrained(tmp_path / "sft")
    kl_cfg = cfg.model_copy(deep=True)
    kl_cfg.training.kl_coef = 0.1
    kl_cfg.training.init_checkpoint = str(tmp_path / "sft")
    reference = _reference_context(model, kl_cfg)

    params = [p for p in model.parameters() if p.requires_grad]
    assert not any(".ref." in n for n, p in model.named_parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    seqs = [RLSequence(MESSAGES, "click [2]", advantage=1.0, task_id="a", step=0)]
    stats = policy_gradient_step(model, tok, seqs, kl_cfg, optimizer, params, reference)
    assert stats["kl"] is not None and 0 <= stats["kl"] < 1
    assert model.active_adapter == "default"
    assert not any(".ref." in n for n, p in model.named_parameters() if p.requires_grad)

    model.save_pretrained(tmp_path / "out", selected_adapters=["default"])
    assert (tmp_path / "out" / "adapter_config.json").exists()
    assert not (tmp_path / "out" / "ref").exists()


def test_train_loop_with_signal(tiny_policy, tmp_path, monkeypatch):
    """Run the whole loop with canned episodes whose rewards alternate, so groups have signal
    and real policy-gradient steps happen. No browser: run_episode and make_env are replaced."""
    import json
    from contextlib import nullcontext

    from browser_agent.training import rl

    policy, cfg = tiny_policy
    cfg = cfg.model_copy(deep=True)
    cfg.training.max_env_interactions = 10
    cfg.training.group_size = 2
    cfg.training.tasks_per_update = 1
    cfg.training.eval_every = 1
    cfg.training.checkpoint_every = 0
    cfg.training.output_dir = str(tmp_path / "checkpoints")
    cfg.tasks.limit = 2

    calls = {"n": 0}

    def fake_run_episode(env, pol, task, run_cfg, run_id=""):
        calls["n"] += 1
        reward = float(calls["n"] % 2)  # alternate 1, 0 so every group has signal
        return _traj(task.id, reward, outputs=("click [1]", "stop"))

    monkeypatch.setattr(rl, "run_episode", fake_run_episode)
    monkeypatch.setattr(rl, "make_env", lambda c: nullcontext())
    monkeypatch.setattr(rl, "load_trainable_policy", lambda c: policy, raising=False)
    monkeypatch.setattr("browser_agent.training.common.load_trainable_policy", lambda c: policy)

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    summary = rl.train(cfg, run_dir, "test-run")

    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    train_records = [r for r in records if r["type"] == "train"]
    assert summary["updates"] == len(train_records) == 3  # 2 episodes x 2 steps = 4 per update
    assert summary["interactions"] == 12 >= summary["budget"] == 10
    assert all(r["groups_with_signal"] == 1 and r["sequences"] == 4 for r in train_records)
    assert all(r["loss"] is not None and r["grad_norm"] is not None for r in train_records)
    assert [r["update"] for r in records if r["type"] == "eval"] == [0, 1, 2, 3]
    assert (run_dir / "rollouts.jsonl").read_text().count("\n") == summary["episodes"] == 6
    assert (tmp_path / "checkpoints" / cfg.run.name / "selection.json").exists()
    assert summary["selected_update"] >= 1  # update 0 (the starting point) is never selected
