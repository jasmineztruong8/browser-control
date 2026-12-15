"""Replay every scripted demo of a WebArena task file once; keep only tasks whose demo succeeds.

    python scripts/webarena/validate_tasks.py data/tasks/webarena_v1.json \\
        --demos runs/.../demos.jsonl

Rewrites the task file without the train/val tasks whose reset or demo failed (test tasks are
never touched), and saves the successful demos with their prompts, in the format SFT reads with
``training.demos_path``, so they aren't replayed again. One bad task (a product page that changed,
an option label the reset can't find) then can't stop SFT or RL hours later.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from browser_agent.config import load_config
from browser_agent.rollout import make_env, make_policy, run_episode
from browser_agent.tasks import load_tasks
from browser_agent.types import save_jsonl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("tasks")
    ap.add_argument("--demos", required=True, help="where to save the successful demos (jsonl)")
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--config", default="experiments/configs/webarena_pilot.yaml")
    args = ap.parse_args(argv)

    overrides = [f"tasks.path={args.tasks}", "policy.name=scripted", "run.save_prompts=true",
                 "env.block_external_requests=true", "env.record_video_dir=null"]  # fmt: skip
    cfg = load_config(args.config, overrides)
    keep, demos, dropped = set(), [], []
    start = time.perf_counter()
    with make_env(cfg) as env:
        policy = make_policy(cfg)
        for split in args.splits:
            tasks = load_tasks(args.tasks, split)
            for n, task in enumerate(tasks, 1):
                try:
                    traj = run_episode(env, policy, task, cfg)
                except Exception as exc:  # reset or browser failure: drop the task, go on
                    dropped.append((task.id, f"{type(exc).__name__}: {str(exc).splitlines()[0]}"))
                    continue
                if traj.success:
                    keep.add(task.id)
                    demos.append(traj)
                else:
                    dropped.append((task.id, f"demo failed ({traj.terminated})"))
                if n % 25 == 0:
                    print(f"{split}: {n}/{len(tasks)} ({time.perf_counter() - start:.0f} s)",
                          flush=True)  # fmt: skip
        policy.close()

    data = json.load(open(args.tasks))
    before = len(data["tasks"])
    data["tasks"] = [t for t in data["tasks"] if t["split"] not in args.splits or t["id"] in keep]
    with open(args.tasks, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    save_jsonl(demos, args.demos)
    for tid, why in dropped:
        print(f"dropped {tid}: {why}")
    print(f"kept {len(data['tasks'])} of {before} tasks; {len(demos)} demos -> {args.demos}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
