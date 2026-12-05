"""Advantage estimators and credit assignment for the RL trainer. No torch here.

RLOO and GRPO share the whole training loop in ``rl.py``; the only thing that differs between
them is how a group's episode rewards become per-episode advantages. Keeping that difference
in one small, pure-Python module means the B-vs-C comparison isolates the estimator, and the
arithmetic is unit-tested in CI without a GPU.
"""

from __future__ import annotations

import random
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from browser_agent.types import Trajectory

T = TypeVar("T")


def rloo_advantages(rewards: Sequence[float]) -> list[float]:
    """REINFORCE leave-one-out: each reward minus the mean of the *other* rewards in the group.

    A group of one has no baseline and gets advantage 0.
    """
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    total = sum(rewards)
    return [r - (total - r) / (n - 1) for r in rewards]


def grpo_advantages(rewards: Sequence[float], eps: float = 1e-4) -> list[float]:
    """Group-relative: each reward minus the group mean, divided by the group std (plus eps).

    A group whose rewards are all equal has no signal and gets advantages of 0.
    """
    n = len(rewards)
    if n < 2:
        return [0.0] * n
    mean = statistics.fmean(rewards)
    std = statistics.pstdev(rewards)
    if std == 0:
        return [0.0] * n
    return [(r - mean) / (std + eps) for r in rewards]


ADVANTAGE_FNS: dict[str, Callable[[Sequence[float]], list[float]]] = {
    "rloo": rloo_advantages,
    "grpo": grpo_advantages,
}


@dataclass(frozen=True)
class RLSequence:
    """One training sequence: the prompt the policy saw, the text it produced, and its weight."""

    messages: list[dict[str, str]]
    output: str
    advantage: float
    task_id: str
    step: int


def sequences_from_groups(
    groups: Sequence[Sequence[Trajectory]], advantages: Sequence[Sequence[float]]
) -> list[RLSequence]:
    """Assign each episode's advantage to every step of that episode.

    Steps with errors (unparseable output, failed browser action) are kept: the model produced
    that text and should be pushed on it like any other. Episodes with advantage 0 contribute
    no gradient and are skipped to save compute.
    """
    sequences: list[RLSequence] = []
    for group, advs in zip(groups, advantages, strict=True):
        for traj, adv in zip(group, advs, strict=True):
            if adv == 0.0:
                continue
            for step in traj.steps:
                if step.messages is None:
                    raise ValueError(
                        f"trajectory {traj.task_id} has no saved prompts; "
                        "RL needs run.save_prompts=true"
                    )
                sequences.append(
                    RLSequence(
                        messages=step.messages,
                        output=step.model_output,
                        advantage=adv,
                        task_id=traj.task_id,
                        step=step.index,
                    )
                )
    return sequences


class TaskSampler:
    """Hands out ``per_update`` tasks at a time, visiting every task once per shuffled pass."""

    def __init__(self, tasks: Sequence[T], per_update: int, seed: int = 0) -> None:
        if not tasks:
            raise ValueError("no tasks to sample from")
        if per_update < 1:
            raise ValueError("per_update must be at least 1")
        self._tasks = list(tasks)
        self._per_update = per_update
        self._rng = random.Random(seed)
        self._queue: list[T] = []

    def next(self) -> list[T]:
        batch: list[T] = []
        while len(batch) < self._per_update:
            if not self._queue:
                self._queue = self._tasks[:]
                self._rng.shuffle(self._queue)
            batch.append(self._queue.pop())
        return batch
