"""Conditions B, C and D: RL fine-tuning of the SFT adapter with RLOO or GRPO advantages.

Command line (on the GPU machine)::

    python -m browser_agent.training.rl --config experiments/configs/rloo.yaml          # B
    python -m browser_agent.training.rl --config experiments/configs/grpo_binary.yaml   # C
    python -m browser_agent.training.rl --config experiments/configs/grpo_subgoal.yaml  # D

One loop serves every condition. Per update it

1. samples ``training.tasks_per_update`` tasks and runs ``training.group_size`` episodes of each
   through the shared ``run_episode`` (sampling on, so the group's outcomes differ);
2. turns each group's episode rewards into per-episode advantages with the estimator chosen by
   ``training.method`` (see ``advantages.py``; this is the only place RLOO and GRPO differ);
3. gives every step of an episode that episode's advantage, recomputes the log-probability of
   the text the model produced at each step, and takes one policy-gradient step on
   ``-advantage * mean token log-prob`` (plus ``training.kl_coef`` times a KL estimate to the
   reference policy, when enabled).

It stops once the training rollouts have used ``training.max_env_interactions`` browser steps,
so every RL condition gets the same interaction budget. Validation episodes (greedy, on the
``val`` split) run at update 0, every ``training.eval_every`` updates and at the end; they do
not count toward the budget. The adapter with the best validation success (ties: the later
one; update 0 is the untouched SFT adapter and is never selected) is copied to
``<training.output_dir>/<run.name>``, e.g. ``checkpoints/rloo``.

Writes ``<run.output_dir>/<timestamp>-<run.name>/`` with ``config.yaml``, ``rollouts.jsonl``
(every training episode), ``metrics.jsonl`` (one line per update and per evaluation),
``val_update<k>.jsonl`` and ``summary.json``. Adapters are saved under
``<training.output_dir>/<run_id>/update-<k>``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from browser_agent.config import Config, ConfigError, load_config, save_config
from browser_agent.policy import Policy
from browser_agent.rollout import make_env, run_episode, summarize
from browser_agent.tasks import load_tasks
from browser_agent.training.advantages import (
    ADVANTAGE_FNS,
    RLSequence,
    TaskSampler,
    sequences_from_groups,
)
from browser_agent.types import Trajectory, save_jsonl

DEFAULT_CONFIG = "experiments/configs/rloo.yaml"


def _log(path: Path, record: dict[str, Any]) -> None:
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def _fmt(v: Any) -> str:
    return f"{v:.4g}" if isinstance(v, float) else str(v)


def _selection_key(record: dict[str, Any]) -> tuple[float, int]:
    """Best validation success; ties go to the later update."""
    success = record.get("val_success_rate")
    return (success if success is not None else -1.0, record.get("update", 0))


@contextmanager
def _policy_cfg(policy: Policy, cfg: Config) -> Iterator[None]:
    """Temporarily swap the config a policy generates with (e.g. greedy for validation)."""
    saved = policy.cfg
    policy.cfg = cfg
    try:
        yield
    finally:
        policy.cfg = saved


# --------------------------------------------------------------------------- the update


def _token_logprobs(model, batch):
    """Log-probability of each label token given its prefix: shape (batch, length - 1)."""
    import torch

    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
    logits = logits[:, :-1].float()
    targets = batch["labels"][:, 1:].clamp(min=0).unsqueeze(-1)
    return torch.gather(logits, -1, targets).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def _reference_context(model, cfg: Config) -> Callable[[], Any]:
    """A context manager under which ``model`` computes *reference* log-probs for the KL term.

    The reference is the policy every RL condition starts from: the SFT adapter when
    ``training.init_checkpoint`` is set (loaded a second time, frozen, as adapter ``ref``),
    otherwise the base model with the adapter disabled.
    """
    if not cfg.training.init_checkpoint:
        return model.disable_adapter
    model.load_adapter(cfg.training.init_checkpoint, adapter_name="ref", is_trainable=False)

    @contextmanager
    def use_reference() -> Iterator[None]:
        model.set_adapter("ref")
        try:
            yield
        finally:
            model.set_adapter("default")
            for name, param in model.named_parameters():  # set_adapter() unfreezes its target
                if ".ref." in name:
                    param.requires_grad_(False)

    return use_reference


def policy_gradient_step(
    model, tokenizer, sequences: list[RLSequence], cfg: Config, optimizer, params, reference=None
) -> dict[str, Any]:
    """One optimizer step on ``-advantage * mean token log-prob`` over all ``sequences``.

    Sequences are processed ``training.batch_size`` at a time with gradients accumulated, so
    the step is the same regardless of micro-batch size. Returns loss, KL and gradient norm.
    """
    import torch

    from browser_agent.training.common import IGNORE_INDEX, collate, encode, training_mode

    t = cfg.training
    if not sequences:
        return {"loss": None, "kl": None, "grad_norm": None}
    training_mode(model)
    device, pad_id = model.device, tokenizer.pad_token_id
    total = len(sequences)
    loss_sum, kl_sum = 0.0, 0.0
    for i in range(0, total, t.batch_size):
        chunk = sequences[i : i + t.batch_size]
        batch = collate([encode(tokenizer, s.messages, s.output) for s in chunk], pad_id, device)
        mask = (batch["labels"][:, 1:] != IGNORE_INDEX).float()
        tokens = mask.sum(1).clamp(min=1)
        advantage = torch.tensor([s.advantage for s in chunk], device=device, dtype=torch.float32)

        logp = _token_logprobs(model, batch)
        seq_logp = (logp * mask).sum(1) / tokens
        loss_terms = -advantage * seq_logp
        if reference is not None and t.kl_coef > 0:
            with torch.no_grad(), reference():
                ref_logp = _token_logprobs(model, batch)
            # GRPO's unbiased, non-negative KL estimator: exp(ref - logp) - (ref - logp) - 1.
            diff = ref_logp - logp
            kl = ((torch.exp(diff) - diff - 1) * mask).sum(1) / tokens
            loss_terms = loss_terms + t.kl_coef * kl
            kl_sum += float(kl.detach().sum())
        loss = loss_terms.sum() / total
        loss.backward()
        loss_sum += float(loss.detach())

    grad_norm = None
    if t.max_grad_norm:
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, t.max_grad_norm))
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return {
        "loss": loss_sum,
        "kl": kl_sum / total if reference is not None and t.kl_coef > 0 else None,
        "grad_norm": grad_norm,
    }


# --------------------------------------------------------------------------- the loop


def train(cfg: Config, run_dir: Path, run_id: str) -> dict[str, Any]:
    import torch
    from transformers import set_seed

    from browser_agent.training.common import generation_mode, load_trainable_policy

    t = cfg.training
    budget = t.max_env_interactions
    assert budget, "main() checks training.max_env_interactions"
    advantage_fn = ADVANTAGE_FNS[t.method]
    set_seed(cfg.run.seed)
    metrics = run_dir / "metrics.jsonl"

    tk = cfg.tasks
    train_tasks = load_tasks(tk.path, tk.split, tk.families, tk.limit)
    if not train_tasks:
        raise RuntimeError("no training tasks matched the tasks.* filters")
    val_cfg = cfg.model_copy(deep=True)
    val_cfg.tasks.split = "val"  # type: ignore[assignment]
    val_cfg.policy.temperature = 0.0  # validation is greedy; training samples
    vk = val_cfg.tasks
    val_tasks = load_tasks(vk.path, vk.split, vk.families, vk.limit)
    sampler = TaskSampler(train_tasks, t.tasks_per_update, cfg.run.seed)
    print(
        f"{t.method}: {len(train_tasks)} train tasks, {len(val_tasks)} val tasks, "
        f"{t.tasks_per_update} tasks x {t.group_size} episodes per update, "
        f"budget {budget} interactions, reward={cfg.reward.type}"
    )

    def peak_gb() -> float | None:
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**30, 2)
        return None

    with make_env(cfg) as env:
        start = time.perf_counter()
        policy = load_trainable_policy(cfg)
        model, tok = policy.model, policy.tokenizer
        print(f"model loaded in {time.perf_counter() - start:.1f}s (init={t.init_checkpoint})")
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=t.learning_rate)
        reference = _reference_context(model, cfg) if t.kl_coef > 0 else None
        save_kwargs = {"selected_adapters": ["default"]} if reference is not None else {}

        def save_adapter(update: int) -> Path:
            path = Path(t.output_dir) / run_id / f"update-{update}"
            model.save_pretrained(path, **save_kwargs)
            return path

        def evaluate(update: int, interactions: int) -> dict[str, Any]:
            record: dict[str, Any] = {
                "type": "eval",
                "update": update,
                "interactions": interactions,
            }
            if val_tasks:
                generation_mode(model)
                start = time.perf_counter()
                with _policy_cfg(policy, val_cfg):
                    trajs = [run_episode(env, policy, task, val_cfg, run_id) for task in val_tasks]
                save_jsonl(trajs, run_dir / f"val_update{update}.jsonl")
                record.update({f"val_{k}": v for k, v in summarize(trajs).items()})
                record["val_rollout_s"] = round(time.perf_counter() - start, 1)
            _log(metrics, record)
            print(" ".join(f"{k}={_fmt(v)}" for k, v in record.items()))
            return record

        evals = [evaluate(0, 0)]  # the SFT starting point, for the learning curve
        update, interactions, episodes = 0, 0, 0
        train_seconds = 0.0
        while interactions < budget:
            update += 1
            generation_mode(model)
            start = time.perf_counter()
            groups: list[list[Trajectory]] = [
                [run_episode(env, policy, task, cfg, run_id) for _ in range(t.group_size)]
                for task in sampler.next()
            ]
            rollout_s = time.perf_counter() - start
            flat = [traj for group in groups for traj in group]
            save_jsonl(flat, run_dir / "rollouts.jsonl", append=True)
            env_steps = sum(len(traj.steps) for traj in flat)
            interactions += env_steps
            episodes += len(flat)

            advantages = [advantage_fn([traj.reward for traj in group]) for group in groups]
            sequences = sequences_from_groups(groups, advantages)
            start = time.perf_counter()
            stats = policy_gradient_step(model, tok, sequences, cfg, optimizer, params, reference)
            update_s = time.perf_counter() - start
            train_seconds += rollout_s + update_s

            rollout_summary = summarize(flat)
            record = {
                "type": "train",
                "update": update,
                "interactions": interactions,
                "episodes": len(flat),
                "env_steps": env_steps,
                "success_rate": rollout_summary["success_rate"],
                "mean_reward": rollout_summary["mean_reward"],
                "invalid_action_rate": rollout_summary["invalid_action_rate"],
                "mean_steps": rollout_summary["mean_steps"],
                "groups_with_signal": sum(any(a != 0 for a in advs) for advs in advantages),
                "groups": len(groups),
                "sequences": len(sequences),
                "mean_abs_advantage": (
                    statistics.fmean(abs(a) for advs in advantages for a in advs)
                ),
                **stats,
                "lr": t.learning_rate,
                "rollout_s": round(rollout_s, 1),
                "update_s": round(update_s, 1),
                "peak_gpu_gb": peak_gb(),
            }
            _log(metrics, record)
            print(" ".join(f"{k}={_fmt(v)}" for k, v in record.items()))

            done = interactions >= budget
            if done:
                break
            saved = None
            if t.checkpoint_every and update % t.checkpoint_every == 0:
                saved = save_adapter(update)
            if t.eval_every and update % t.eval_every == 0:
                saved = saved or save_adapter(update)  # anything evaluated must be selectable
                record = evaluate(update, interactions)
                record["adapter"] = str(saved)
                evals.append(record)

        final = save_adapter(update)
        record = evaluate(update, interactions)
        record["adapter"] = str(final)
        evals.append(record)
        policy.close()

    best = max(evals[1:], key=_selection_key)
    selected = Path(t.output_dir) / cfg.run.name
    if selected.exists():
        print(f"replacing the previous adapter at {selected}")
        shutil.rmtree(selected)
    shutil.copytree(best["adapter"], selected)
    (selected / "selection.json").write_text(
        json.dumps({"run_id": run_id, "selected": best, "evals": evals}, indent=2)
    )

    def val_metrics(record: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in record.items() if k.startswith("val_")}

    return {
        "run_id": run_id,
        "method": t.method,
        "reward_type": cfg.reward.type,
        "init_checkpoint": t.init_checkpoint,
        "adapter": str(selected),
        "last_adapter": str(final),
        "selected_update": best["update"],
        "updates": update,
        "interactions": interactions,
        "budget": budget,
        "episodes": episodes,
        "base": val_metrics(evals[0]),
        "selected": val_metrics(best),
        "final": val_metrics(evals[-1]),
        "train_seconds": round(train_seconds, 1),
        "interactions_per_hour": (
            round(interactions / train_seconds * 3600) if train_seconds else None
        ),
        "peak_gpu_memory_gb": peak_gb(),
    }


# --------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RL-train the SFT adapter with RLOO or GRPO.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="YAML config file")
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config keys"
    )
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config, args.set)
    except ConfigError as exc:
        print(exc, file=sys.stderr)
        return 2
    if cfg.training.method not in ADVANTAGE_FNS:
        methods = ", ".join(sorted(ADVANTAGE_FNS))
        print(f"training.method is {cfg.training.method!r}, expected {methods}", file=sys.stderr)
        return 2
    if cfg.policy.name != "hf":
        print("policy.name must be 'hf' to train a model", file=sys.stderr)
        return 2
    if not cfg.training.max_env_interactions:
        print(
            "training.max_env_interactions must be set so every RL condition gets the same "
            "browser-step budget (e.g. --set training.max_env_interactions=5000)",
            file=sys.stderr,
        )
        return 2

    run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{cfg.run.name}"
    run_dir = Path(cfg.run.output_dir) / run_id
    save_config(cfg, run_dir / "config.yaml")

    summary = train(cfg, run_dir, run_id)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"Saved run to {run_dir}; adapter at {summary['adapter']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
