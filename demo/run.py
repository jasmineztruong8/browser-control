"""Live demo: watch the trained agent shop in a visible browser window.

    python demo/run.py                          # pick a task from a short menu
    python demo/run.py --task add_mug_green_x3  # run one task from the v2 task set
    python demo/run.py --task update_pens_10pack_5_to_2 --compare  # SFT first, then RL
    python demo/run.py --instruction "Add two blue Ceramic Travel Mugs to the cart"
    python demo/run.py --list                   # list the test tasks
    python demo/run.py --check                  # quick headless check before presenting
    python demo/run.py --eval                   # all 47 test tasks headless: success + timing

Runs on a CUDA GPU (4-bit, as in training) or on an Apple-silicon Mac (bf16 on the GPU, no
4-bit). Each step prints the model's action, the element it targets and how long the model
took; the page outlines the element just before the action runs. For a task from the task
set, the automatic success check decides the result, exactly as in evaluation.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from browser_agent.actions import InvalidActionError, parse_action  # noqa: E402
from browser_agent.config import Config, ConfigError, load_config  # noqa: E402
from browser_agent.generate_tasks_v2 import CATALOG  # noqa: E402
from browser_agent.observe import AGENT_ID_ATTR  # noqa: E402
from browser_agent.policy import Policy, PolicyContext, PolicyOutput  # noqa: E402
from browser_agent.rollout import make_env, make_policy, run_episode, summarize  # noqa: E402
from browser_agent.tasks import Task, load_tasks  # noqa: E402
from browser_agent.types import ActionKind, Trajectory  # noqa: E402

CONFIG = REPO_ROOT / "experiments" / "configs" / "rloo.yaml"
TASKS = REPO_ROOT / "data" / "tasks" / "mock_shop_v2.json"
RL_ADAPTER = REPO_ROOT / "checkpoints" / "grpo_subgoal"  # Condition D, best on test
SFT_ADAPTER = REPO_ROOT / "checkpoints" / "sft_v1"  # Condition A, the starting point for RL
# Held-out test tasks shown in the menu: product variants never seen as targets in training.
# Picked from results/v2_sft_vs_rl/test_results.csv: the SFT adapter failed each one and the
# RL adapter solved it; the first four were solved by all three RL conditions. Recheck with
# --compare on the presenting machine (bf16 on a Mac can differ slightly from 4-bit on the L4).
SHOWCASE = [
    "update_travel_mug_blue_1_to_3",
    "remove_travel_mug_blue_from_3",
    "update_pens_10pack_5_to_2",
    "update_speaker_teal_2_to_4",
    "add_speaker_teal_x2",
]
NAMES = {p.id: p.name for p in CATALOG}


# --------------------------------------------------------------------------- setup


def device_overrides() -> list[str]:
    """4-bit needs CUDA (bitsandbytes). Elsewhere, run bf16 on Apple's GPU, else on the CPU."""
    import torch

    if torch.cuda.is_available():
        return []
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = "bfloat16" if device == "mps" else "float32"
    return [
        "policy.load_in_4bit=false",
        f"policy.device_map={device}",
        f"policy.compute_dtype={dtype}",
    ]


def build_config(args: argparse.Namespace) -> Config:
    overrides = [
        f"tasks.path={TASKS}",
        "tasks.split=test",
        "policy.name=hf",
        "policy.temperature=0",  # greedy, as in evaluation
        f"env.headless={str(args.headless).lower()}",
        f"env.settle_ms={0 if args.headless else 400}",
        "run.save_prompts=false",
        f"policy.adapter_path={args.adapter or 'null'}",
        *device_overrides(),
        *args.set,
    ]
    return load_config(CONFIG, overrides)


def check_adapter(path: str | None, label: str) -> None:
    if path and not (Path(path) / "adapter_config.json").exists():
        sys.exit(
            f"error: no {label} adapter at {path} (expected adapter_config.json there).\n"
            "Copy the adapter folder there, pass its path, or use 'none' for the base model."
        )


def custom_task(instruction: str) -> Task:
    """A free-text instruction on an empty cart. There's no success check to run on it."""
    return Task.model_construct(
        id="custom",
        intent=instruction,
        family="custom",
        split="test",
        start_path=None,
        initial_state={},
        success=[],
        subgoals=[],
        demo=None,
    )


# --------------------------------------------------------------------------- display


def describe_cart(cart: list[dict]) -> str:
    if not cart:
        return "(empty)"
    return ", ".join(
        f"{i['quantity']} × {NAMES.get(i['product_id'], i['product_id'])} ({i['option']})"
        for i in cart
    )


def friendly(error: str) -> str:
    """Short, audience-readable versions of the errors the rollout records."""
    if error.startswith("invalid_action"):
        return "couldn't read an action in the model's reply"
    if "not an <input>" in error:
        return "that element isn't a text field"
    if "no element with id" in error:
        return "that element isn't on the current page"
    if "Timeout" in error:
        return "the page didn't respond in time"
    return error.split(": ", 1)[-1][:90]


class LivePolicy(Policy):
    """Wraps the model: prints each action as it's chosen and outlines its target on the page."""

    def __init__(self, inner: Policy, env, pause_s: float) -> None:
        super().__init__(inner.cfg)
        self.inner, self.env, self.pause_s = inner, env, pause_s

    def act(self, messages: list[dict[str, str]], ctx: PolicyContext) -> PolicyOutput:
        if ctx.history and ctx.history[-1].error:
            print(f"         ↳ failed: {friendly(ctx.history[-1].error)}")
        start = time.perf_counter()
        out = self.inner.act(messages, ctx)
        seconds = time.perf_counter() - start
        text = out.text.strip().splitlines()[-1] if out.text.strip() else "(no output)"
        target = ""
        try:
            action = parse_action(out.text, self.cfg.agent.allowed_actions)
        except InvalidActionError:
            action = None
        if action and action.element_id is not None:
            el = next((e for e in ctx.observation.elements if e.id == action.element_id), None)
            if el:
                target = f"→ {el.role} “{el.label[:40]}”"
                self._outline(action.element_id)
        if action and action.kind is ActionKind.STOP:
            target = "(agent says it's done)"
        print(f"  step {ctx.step_index + 1:>2}  {text[:48]:<48} {target:<52} {seconds:4.1f} s")
        if self.pause_s and not self.cfg.env.headless:
            time.sleep(self.pause_s)
        return out

    def _outline(self, element_id: int) -> None:
        if self.cfg.env.headless:
            return
        try:
            self.env.page.evaluate(
                """([attr, id]) => { const el = document.querySelector(`[${attr}="${id}"]`);
                    if (el) { el.style.outline = '3px solid #e8590c';
                              el.scrollIntoView({block: 'center'}); } }""",
                [AGENT_ID_ATTR, element_id],
            )
        except Exception:  # cosmetic only; never let it break the episode
            pass


def report(task: Task, traj: Trajectory) -> None:
    last = traj.steps[-1] if traj.steps else None
    if last and last.error:
        print(f"         ↳ failed: {friendly(last.error)}")
    model_s = sum(s.latency_s for s in traj.steps)
    print(f"\n  Cart now:  {describe_cart(traj.final_state.get('cart', []))}")
    if task.id == "custom":
        print(
            f"  {len(traj.steps)} steps, {model_s:.1f} s of model time (no automatic check "
            "for a free-text instruction)"
        )
        return
    expected = next((s.params.get("items") for s in task.success if "items" in s.params), None)
    if expected is not None:
        print(f"  Expected:  {describe_cart(expected)}")
    verdict = "✅ task complete" if traj.success else "❌ task not completed"
    ending = {
        "stop": "agent stopped",
        "max_steps": "ran out of steps",
        "invalid_limit": "too many failed actions in a row",
    }[traj.terminated]
    print(f"  {verdict}  ({len(traj.steps)} steps, {ending}, {model_s:.1f} s of model time)")


# --------------------------------------------------------------------------- main


def pick_task(tasks: dict[str, Task]) -> Task | None:
    print("\nTasks (held-out product variants, never targets during training):")
    showcase = [tasks[i] for i in SHOWCASE if i in tasks]
    for n, t in enumerate(showcase, 1):
        print(f"  {n}. {t.intent}")
    print("  or type your own instruction, or q to quit")
    choice = input("> ").strip()
    if choice.lower() in {"q", "quit", ""}:
        return None
    if choice.isdigit() and 1 <= int(choice) <= len(showcase):
        return showcase[int(choice) - 1]
    return tasks.get(choice) or custom_task(choice)


def run(policy: Policy, env, task: Task, cfg: Config, label: str, pause_s: float) -> Trajectory:
    print(f"\n━━ {label} ━━  {task.intent}")
    if task.initial_state.get("cart"):
        print(f"  Cart at start: {describe_cart(task.initial_state['cart'])}")
    traj = run_episode(env, LivePolicy(policy, env, pause_s), task, cfg)
    report(task, traj)
    return traj


def evaluate(policy: Policy, env, tasks: list[Task], cfg: Config) -> None:
    """Every test task, headless and greedy: the evidence behind the demo's reliability claim."""
    trajectories, families = [], {}
    for n, task in enumerate(tasks, 1):
        traj = run_episode(env, policy, task, cfg)
        trajectories.append(traj)
        ok, total = families.get(task.family, (0, 0))
        families[task.family] = (ok + traj.success, total + 1)
        mark = "✅" if traj.success else "❌"
        print(f"  {n:>2}/{len(tasks)} {mark} {task.id:<46} {len(traj.steps):>2} steps", flush=True)
    s = summarize(trajectories)
    wins = sum(t.success for t in trajectories)
    print(f"\nTest success: {wins}/{len(tasks)} ({s['success_rate']:.0%})")
    for family, (ok, total) in families.items():
        print(f"  {family:<16} {ok}/{total}")
    print(
        f"Mean steps {s['mean_steps']:.1f}, invalid-action rate {s['invalid_action_rate']:.0%}, "
        f"model time per step {s['mean_step_latency_s']:.2f} s"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", help="task id from the v2 task set")
    ap.add_argument("--instruction", help="free-text instruction (starts with an empty cart)")
    ap.add_argument("--compare", action="store_true", help="run the SFT adapter first, then RL")
    ap.add_argument("--adapter", default=str(RL_ADAPTER), help="RL adapter, or 'none'")
    ap.add_argument("--baseline", default=str(SFT_ADAPTER), help="adapter used by --compare")
    ap.add_argument("--pause", type=float, default=0.6, help="seconds to pause on each step")
    ap.add_argument("--headless", action="store_true", help="don't open a browser window")
    ap.add_argument("--list", action="store_true", help="list the test tasks and exit")
    ap.add_argument("--check", action="store_true", help="headless timing check on one task")
    ap.add_argument("--eval", action="store_true", help="run every test task headless")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    args = ap.parse_args()

    tasks = {t.id: t for t in load_tasks(TASKS, "test")}
    if args.list:
        for t in tasks.values():
            print(f"{t.id:<46} {t.intent}")
        return 0
    if args.adapter.lower() == "none":
        args.adapter = None
    if args.check or args.eval:
        args.headless, args.pause = True, 0.0
    if args.check:
        args.task = args.task or SHOWCASE[0]
    check_adapter(args.adapter, "RL")
    if args.compare:
        check_adapter(args.baseline, "baseline")

    try:
        cfg = build_config(args)
    except ConfigError as exc:
        sys.exit(f"config error: {exc}")
    if args.task and args.task not in tasks:
        sys.exit(f"error: no test task '{args.task}'. See: python demo/run.py --list")

    print(
        f"Loading {cfg.policy.model_name} on {cfg.policy.device_map} "
        f"({'4-bit' if cfg.policy.load_in_4bit else cfg.policy.compute_dtype})"
        f"{' + ' + Path(args.adapter).name if args.adapter else ''} ...",
        flush=True,
    )
    start = time.perf_counter()
    policy = make_policy(cfg)
    if args.compare:
        policy.model.load_adapter(args.baseline, adapter_name="baseline")
    print(f"Model ready in {time.perf_counter() - start:.0f} s")

    def run_task(task: Task) -> None:
        if args.compare:
            policy.model.set_adapter("baseline")
            run(policy, env, task, cfg, f"SFT only ({Path(args.baseline).name})", args.pause)
            policy.model.set_adapter("default")
        label = f"RL ({Path(args.adapter).name})" if args.adapter else "Base model, no adapter"
        run(policy, env, task, cfg, label, args.pause)

    try:
        with make_env(cfg) as env:
            if args.eval:
                evaluate(policy, env, list(tasks.values()), cfg)
            elif args.task or args.instruction:
                run_task(tasks[args.task] if args.task else custom_task(args.instruction))
            else:
                while (task := pick_task(tasks)) is not None:
                    run_task(task)
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        policy.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
