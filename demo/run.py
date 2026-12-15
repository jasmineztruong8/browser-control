"""Live demo: watch the trained agent shop in a visible browser window.

    python demo/run.py                          # pick a task from a short menu
    python demo/run.py --task add_mug_green_x3  # run one task from the v2 task set
    python demo/run.py --task update_pens_10pack_5_to_2 --compare  # SFT first, then RL
    python demo/run.py --instruction "Add two blue Ceramic Travel Mugs to the cart"
    python demo/run.py --list                   # list the test tasks
    python demo/run.py --check                  # quick headless check before presenting
    python demo/run.py --eval                   # all 47 test tasks headless: success + timing
    python demo/run.py --compare --step         # pause before every action; n = next step
    python demo/run.py --compare --tour         # pause once on the open shop before each run
    python demo/run.py --compare --with-base    # base model first, then SFT, then RL
    python demo/run.py --eval --save runs/demo_rl  # ...and save the episodes for demo/replay.py
    python demo/run.py --webarena --compare --with-base  # same, on WebArena's real shop (port 7770)

Runs on a CUDA GPU (4-bit, as in training) or on an Apple-silicon Mac (bf16 on the GPU, no
4-bit). Each step prints the model's action, the element it targets and how long the model
took; the page outlines the element just before the action runs. For a task from the task
set, the automatic success check decides the result, exactly as in evaluation.
"""

from __future__ import annotations

import argparse
import os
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
from browser_agent.types import ActionKind, Trajectory, save_jsonl  # noqa: E402

CONFIG = REPO_ROOT / "experiments" / "configs" / "rloo.yaml"
TASKS = REPO_ROOT / "data" / "tasks" / "mock_shop_v2.json"
RL_ADAPTER = REPO_ROOT / "checkpoints" / "grpo_subgoal"  # Condition D, best on test
SFT_ADAPTER = REPO_ROOT / "checkpoints" / "sft"  # Condition A, the starting point for RL
# Held-out test tasks shown in the menu: product variants never seen as targets in training.
# Each one: the SFT adapter fails and the RL adapter succeeds, with the default settings (bf16 +
# NF4 rounding), in two repeated --compare runs on the presenting MacBook Air (M5, 24 GB) on
# 2026-12-07. add_plastic_bottle_1l_x5 failed for both models there and
# update_pens_10pack_5_to_2 was inconsistent, so they are left out of the menu; both still run
# with --task. Recheck with --compare on the presenting machine.
SHOWCASE = [
    "update_speaker_teal_2_to_4",
    "remove_travel_mug_blue_from_3",
    "update_earbuds_white_3_to_1",
]
NAMES = {p.id: p.name for p in CATALOG}

# --webarena: WebArena's real shopping site (Magento, "One Stop Market"), reachable at
# WEBARENA_SHOPPING_URL (default http://localhost:7770: the shop on the GPU VM through an IAP
# tunnel, see demo/WEBARENA.md). Tasks from the pilot (scripts/webarena/make_pilot_tasks.py).
WA_CONFIG = REPO_ROOT / "experiments" / "configs" / "webarena_pilot.yaml"
WA_TASKS = REPO_ROOT / "data" / "tasks" / "webarena_pilot.json"
# Chosen from runs of every task on a MacBook Pro (bf16 + NF4 rounding, 2026-12-15,
# runs/mac_webarena_{sft,rl}): wa_update_16 SFT ❌ RL ✅; wa_remove_27 and wa_update_22 both ✅;
# wa_add_00 both ❌ (adding a product with an option is the open gap). The base model solved
# none of the 30 on the VM. On the VM (L4, 4-bit), wa_update_19 is the task where only RL
# succeeds. Recheck with --compare on the presenting machine.
WA_SHOWCASE = ["wa_update_16", "wa_remove_27", "wa_update_22", "wa_add_00"]


def readable(key: str, limit: int = 60) -> str:
    """A Magento URL key as a product name: 'dentek-dentek-slim-...' -> 'Dentek Slim ...'."""
    words = key.split("-")
    words = [w for i, w in enumerate(words) if i == 0 or w != words[i - 1]]
    text = " ".join(w if w.isdigit() else w.capitalize() for w in words)
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def use_webarena() -> None:
    """Point the demo at WebArena's shop: config, tasks, menu and product names."""
    global CONFIG, TASKS, SHOWCASE
    CONFIG, TASKS, SHOWCASE = WA_CONFIG, WA_TASKS, WA_SHOWCASE
    for t in load_tasks(TASKS):
        items = list(t.initial_state.get("cart", []))
        for s in t.success:
            items += s.params.get("items") or []
        for i in items:
            NAMES.setdefault(i["product_id"], readable(i["product_id"]))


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


# The 16 NF4 levels bitsandbytes uses (QLoRA, Dettmers et al. 2023).
NF4_LEVELS = [
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
]  # fmt: skip


def emulate_nf4(model, block: int = 64) -> int:
    """Round the base model's linear weights to the values 4-bit NF4 loading would give.

    The adapters were trained on the 4-bit model. Without CUDA there's no bitsandbytes, so
    the Mac runs bf16, where the base weights differ slightly from what the adapter learned
    against (25/47 vs 29/47 on test). Rounding each block of 64 weights to absmax x the
    nearest NF4 level, as bitsandbytes does, gives the adapter its training-time weights.
    Skips the LoRA layers and lm_head (tied to the embeddings, never quantized).
    """
    import torch

    levels = torch.tensor(NF4_LEVELS)
    edges = (levels[1:] + levels[:-1]) / 2
    count = 0
    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear) or "lora_" in name or "lm_head" in name:
                continue
            w = module.weight
            flat = w.detach().reshape(-1, block).float()
            absmax = flat.abs().amax(dim=1, keepdim=True).clamp_min(1e-12)
            idx = torch.bucketize(flat / absmax, edges.to(flat.device))
            w.copy_((levels.to(flat.device)[idx] * absmax).reshape(w.shape).to(w.dtype))
            count += 1
    return count


def screen_size() -> tuple[int, int]:
    """Main display size in points (macOS via CoreGraphics); a laptop-ish guess elsewhere."""
    try:
        import ctypes

        cg = ctypes.CDLL("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics")
        cg.CGMainDisplayID.restype = ctypes.c_uint32
        cg.CGDisplayPixelsWide.restype = cg.CGDisplayPixelsHigh.restype = ctypes.c_size_t
        display = cg.CGMainDisplayID()
        return int(cg.CGDisplayPixelsWide(display)), int(cg.CGDisplayPixelsHigh(display))
    except Exception:
        return 1440, 900


def place_window(env, fraction: float) -> None:
    """Dock the browser window at the left edge, full height, ``fraction`` of the screen wide.

    The launch flags already open it roughly there; this uses the screen's real usable area
    (minus menu bar and dock) through the DevTools protocol, once per new browser window.
    """
    page = getattr(env, "page", None)
    if page is None or fraction <= 0:
        return
    try:
        scr = page.evaluate(
            "({x: screen.availLeft, y: screen.availTop, w: screen.availWidth, h: screen.availHeight})"
        )
        cdp = page.context.new_cdp_session(page)
        window_id = cdp.send("Browser.getWindowForTarget")["windowId"]
        bounds = {
            "left": int(scr["x"]),
            "top": int(scr["y"]),
            "width": int(scr["w"] * fraction),
            "height": int(scr["h"]),
            "windowState": "normal",
        }
        cdp.send("Browser.setWindowBounds", {"windowId": window_id, "bounds": bounds})
        cdp.detach()
    except Exception:
        pass  # cosmetic: the window stays where Chromium put it


def window_overrides(args: argparse.Namespace) -> list[str]:
    """Open the headed browser docked left, leaving the right of the screen for the terminal."""
    if args.headless or args.window <= 0:
        return []
    width, height = screen_size()
    size = f"{int(width * args.window)},{height - 40}"  # ~menu bar; place_window() corrects it
    return [
        "env.viewport.width=0",
        "env.viewport.height=0",
        f"env.launch_args=['--window-position=0,0', '--window-size={size}']",
    ]


def build_config(args: argparse.Namespace) -> Config:
    overrides = [
        f"tasks.path={TASKS}",
        "tasks.split=test",
        "policy.name=hf",
        "policy.temperature=0",  # greedy, as in evaluation
        f"env.headless={str(args.headless).lower()}",
        *([] if args.webarena else [f"env.settle_ms={0 if args.headless else 400}"]),
        "run.save_prompts=false",
        f"policy.adapter_path={args.adapter or 'null'}",
        *device_overrides(),
        *window_overrides(args),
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


# ANSI colours, on when stdout is a terminal (off with NO_COLOR=1 or when piped to a file).
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
_CODES = {
    "bold": "1", "dim": "2", "red": "31", "green": "32", "yellow": "33",
    "blue": "34", "magenta": "35", "cyan": "36",
}  # fmt: skip


def paint(text: str, *styles: str) -> str:
    if not COLOR or not styles:
        return text
    return "\033[" + ";".join(_CODES[s] for s in styles) + "m" + text + "\033[0m"


def label_color(label: str) -> str:
    if label.startswith("RL"):
        return "green"
    if label.startswith("SFT"):
        return "yellow"
    return "magenta"  # untrained base model


def item_text(i: dict) -> str:
    return f"{i['quantity']} × {NAMES.get(i['product_id'], i['product_id'])} ({i['option']})"


def describe_cart(cart: list[dict], expected: list[dict] | None = None) -> str:
    """Cart as text. With ``expected``, lines that match it are green and the rest red."""
    if not cart:
        return paint("(empty)", "dim")
    if expected is None:
        return ", ".join(item_text(i) for i in cart)
    want = {(i["product_id"], i["option"]): i["quantity"] for i in expected}
    parts = []
    for i in cart:
        ok = want.get((i["product_id"], i["option"])) == i["quantity"]
        parts.append(paint(item_text(i), "green" if ok else "red", "bold"))
    return ", ".join(parts)


def friendly(error: str) -> str:
    """Short, audience-readable versions of the errors the rollout records."""
    if error.startswith("invalid_action"):
        return "couldn't read an action in the model's reply"
    if "not an <input>" in error:
        return "that element isn't a text field"
    if "no element with id" in error:
        return "that element isn't on the current page"
    if "select_option" in error:
        return "the dropdown has no option with that name"
    if "Timeout" in error:
        return "the page didn't respond in time"
    return error.split(": ", 1)[-1][:90]


def wait_key(prompt: str) -> str:
    """Block until one key is pressed and return it, lower-cased ('' if stdin isn't a terminal)."""
    print(prompt, end="", flush=True)
    try:
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setcbreak(fd)
            key = sys.stdin.read(1)
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)
    except Exception:  # piped stdin or not a tty: fall back to a whole line
        key = (sys.stdin.readline() or "q")[:1]
    print()
    return key.lower()


class LivePolicy(Policy):
    """Wraps the model: prints each action as it's chosen and outlines its target on the page.

    With ``tour`` it waits once per run with the shop open at the task's starting cart, before
    the model's first action. With ``step`` it also waits before every action: the chosen
    action and its outlined target are on screen, and the key press lets it run.
    """

    STEP_PROMPT = (
        "         "
        + "   ".join(
            paint(k, "bold", "cyan") + " " + paint(v, "dim")
            for k, v in [("[n]", "next step"), ("[c]", "continue on its own"), ("[q]", "quit")]
        )
        + "  "
    )

    def __init__(
        self,
        inner: Policy,
        env,
        pause_s: float,
        step: bool = False,
        tour: bool = False,
        window: float = 0.0,
    ) -> None:
        super().__init__(inner.cfg)
        self.inner, self.env, self.pause_s = inner, env, pause_s
        self.step, self.tour, self.window = step, tour, window
        self.model_s: list[float] = []  # model time only, without pauses or key waits

    def _wait(self, prompt: str) -> None:
        key = wait_key(prompt)
        if key == "q":
            raise KeyboardInterrupt
        if key == "c":
            self.step = False

    def act(self, messages: list[dict[str, str]], ctx: PolicyContext) -> PolicyOutput:
        if ctx.history and ctx.history[-1].error:
            print(paint(f"         ↳ failed: {friendly(ctx.history[-1].error)}", "red"))
        if ctx.step_index == 0 and not self.cfg.env.headless:
            place_window(self.env, self.window)
        if ctx.step_index == 0 and (self.step or self.tour) and not self.cfg.env.headless:
            self._wait(
                paint(
                    "         Shop is open with the starting cart (look, don't click: the model "
                    "has already read this page).",
                    "dim",
                )
                + paint(" Press any key to let it start  ", "bold", "cyan")
            )
        start = time.perf_counter()
        out = self.inner.act(messages, ctx)
        seconds = time.perf_counter() - start
        self.model_s.append(seconds)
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
        print(
            paint(f"  step {ctx.step_index + 1:>2}", "bold", "cyan")
            + "  "
            + paint(f"{text[:48]:<48}", "bold")
            + " "
            + paint(f"{target:<52}", "dim" if not target.startswith("(") else "magenta")
            + paint(f" {seconds:4.1f} s", "dim")
        )
        if self.cfg.env.headless:
            return out
        if self.step:
            self._wait(self.STEP_PROMPT)
        elif self.pause_s:
            time.sleep(self.pause_s)
        return out

    def _outline(self, element_id: int) -> None:
        if self.cfg.env.headless:
            return
        try:
            # Clear the previous step's outline first, so only the element about to be acted
            # on is marked. A navigation clears them anyway, but on the cart page (and after
            # a failed action) the old target would otherwise stay highlighted.
            self.env.page.evaluate(
                """([attr, id]) => {
                    for (const old of document.querySelectorAll('[data-demo-outline]')) {
                        old.style.outline = ''; old.removeAttribute('data-demo-outline'); }
                    const el = document.querySelector(`[${attr}="${id}"]`);
                    if (el) { el.style.outline = '3px solid #e8590c';
                              el.setAttribute('data-demo-outline', '1');
                              el.scrollIntoView({block: 'center'}); } }""",
                [AGENT_ID_ATTR, element_id],
            )
        except Exception:  # cosmetic only; never let it break the episode
            pass


def report(task: Task, traj: Trajectory, model_s: float | None = None) -> None:
    last = traj.steps[-1] if traj.steps else None
    if last and last.error:
        print(paint(f"         ↳ failed: {friendly(last.error)}", "red"))
    if (
        model_s is None
    ):  # step latencies include the demo's pauses; LivePolicy passes pure model time
        model_s = sum(s.latency_s for s in traj.steps)
    expected = next((s.params.get("items") for s in task.success if "items" in s.params), None)
    cart = traj.final_state.get("cart", [])
    print(f"\n  Cart now:  {describe_cart(cart, expected)}")
    if task.id == "custom":
        print(
            paint(
                f"  {len(traj.steps)} steps, {model_s:.1f} s of model time (no automatic check "
                "for a free-text instruction)",
                "dim",
            )
        )
        return
    if expected is not None:
        print(f"  Expected:  {describe_cart(expected)}")
    verdict = (
        paint("✅ task complete", "bold", "green")
        if traj.success
        else paint("❌ task not completed", "bold", "red")
    )
    ending = {
        "stop": "agent stopped",
        "max_steps": "ran out of steps",
        "invalid_limit": "too many failed actions in a row",
    }[traj.terminated]
    print(
        f"  {verdict}"
        + paint(f"  ({len(traj.steps)} steps, {ending}, {model_s:.1f} s of model time)", "dim")
    )


# --------------------------------------------------------------------------- main


def pick_task(tasks: dict[str, Task]) -> Task | None:
    print(
        paint("\nTasks", "bold")
        + paint(
            " (WebArena's real shop, never seen in training: zero-shot):"
            if TASKS == WA_TASKS
            else " (held-out product variants, never targets during training):",
            "dim",
        )
    )
    showcase = [tasks[i] for i in SHOWCASE if i in tasks]
    for n, t in enumerate(showcase, 1):
        print(f"  {paint(f'{n}.', 'bold', 'cyan')} {t.intent}")
    print(paint("  or type your own instruction, or q to quit", "dim"))
    choice = input(paint("> ", "bold", "cyan")).strip()
    if choice.lower() in {"q", "quit", ""}:
        return None
    if choice.isdigit() and 1 <= int(choice) <= len(showcase):
        return showcase[int(choice) - 1]
    return tasks.get(choice) or custom_task(choice)


def run(
    policy: Policy,
    env,
    task: Task,
    cfg: Config,
    label: str,
    pause_s: float,
    step: bool = False,
    tour: bool = False,
    window: float = 0.0,
) -> Trajectory:
    print(
        "\n"
        + paint(f"━━ {label} ━━", "bold", label_color(label))
        + "  "
        + paint(task.intent, "bold")
    )
    if task.initial_state.get("cart"):
        print(paint(f"  Cart at start: {describe_cart(task.initial_state['cart'])}", "dim"))
    live = LivePolicy(policy, env, pause_s, step=step, tour=tour, window=window)
    traj = run_episode(env, live, task, cfg)
    report(task, traj, sum(live.model_s))
    return traj


def evaluate(policy: Policy, env, tasks: list[Task], cfg: Config, save: Path | None) -> None:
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
    if save:  # a run folder demo/replay.py can play back
        save_jsonl(trajectories, save / "trajectories.jsonl")
        print(f"Saved the episodes to {save}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--task", help="task id from the v2 task set")
    ap.add_argument("--instruction", help="free-text instruction (starts with an empty cart)")
    ap.add_argument("--compare", action="store_true", help="run the SFT adapter first, then RL")
    ap.add_argument("--adapter", default=str(RL_ADAPTER), help="RL adapter, or 'none'")
    ap.add_argument("--baseline", default=str(SFT_ADAPTER), help="adapter used by --compare")
    ap.add_argument("--pause", type=float, default=0.6, help="seconds to pause on each step")
    ap.add_argument(
        "--step", action="store_true", help="wait for a key before every action (n = next)"
    )
    ap.add_argument(
        "--tour", action="store_true", help="wait once on the open shop before each run starts"
    )
    ap.add_argument(
        "--with-base",
        action="store_true",
        help="also run the untrained base model (no adapter) before the adapter runs",
    )
    ap.add_argument("--headless", action="store_true", help="don't open a browser window")
    ap.add_argument(
        "--window",
        type=float,
        default=0.6,
        metavar="FRACTION",
        help="dock the browser at the left edge, full height, this fraction of the screen wide "
        "(default 0.6, leaving the right for the terminal; 0 = leave it to Chromium)",
    )
    ap.add_argument("--list", action="store_true", help="list the test tasks and exit")
    ap.add_argument("--check", action="store_true", help="headless timing check on one task")
    ap.add_argument("--eval", action="store_true", help="run every test task headless")
    ap.add_argument("--save", type=Path, help="with --eval: folder to save the episodes in")
    ap.add_argument("--no-nf4", action="store_true", help="without CUDA, keep plain bf16 weights")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument(
        "--webarena",
        action="store_true",
        help="use WebArena's real shopping site at WEBARENA_SHOPPING_URL (default localhost:7770)",
    )
    args = ap.parse_args()
    if args.webarena:
        if not WA_TASKS.exists():
            sys.exit(f"error: no WebArena task file at {WA_TASKS} (see demo/WEBARENA.md)")
        use_webarena()
        url = os.environ.get("WEBARENA_SHOPPING_URL", "http://localhost:7770")
        if not args.list:
            import urllib.request

            try:
                urllib.request.urlopen(url, timeout=30)
            except Exception as exc:
                sys.exit(
                    f"error: WebArena's shop doesn't answer at {url} ({exc}).\n"
                    "Start the VM and the tunnel first: see demo/WEBARENA.md."
                )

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
    if not cfg.policy.load_in_4bit and not args.no_nf4:
        n = emulate_nf4(policy.model)
        print(f"Rounded {n} linear layers to 4-bit NF4 values, as in training")
    if args.compare:
        policy.model.load_adapter(args.baseline, adapter_name="baseline")
    print(paint(f"Model ready in {time.perf_counter() - start:.0f} s", "bold", "green"))

    def run_task(task: Task) -> None:
        if args.with_base and args.adapter:
            # The LoRA layers are switched off, leaving the (NF4-rounded) base weights.
            with policy.model.disable_adapter():
                run(
                    policy,
                    env,
                    task,
                    cfg,
                    "Base model, no adapter",
                    args.pause,
                    args.step,
                    args.tour,
                    args.window,
                )
        if args.compare:
            policy.model.set_adapter("baseline")
            run(
                policy,
                env,
                task,
                cfg,
                f"SFT only ({Path(args.baseline).name})",
                args.pause,
                args.step,
                args.tour,
                args.window,
            )
            policy.model.set_adapter("default")
        label = f"RL ({Path(args.adapter).name})" if args.adapter else "Base model, no adapter"
        run(policy, env, task, cfg, label, args.pause, args.step, args.tour, args.window)

    try:
        with make_env(cfg) as env:
            if (
                (args.step or args.tour)
                and not args.headless
                and not (args.eval or args.task or args.instruction)
            ):
                # Showroom: open the shop before the menu so the audience can see the site,
                # already holding menu task 1's starting cart. Showing that cart during the tour
                # is what makes the task (and SFT's failure on it) obvious, and starting task 1
                # then changes nothing on screen. Browse freely: each task starts from a fresh
                # page with its own cart.
                first = tasks.get(SHOWCASE[0])
                env.reset(first or custom_task("showroom"))
                place_window(env, args.window)
                cart = first.initial_state.get("cart", []) if first else []
                print(
                    paint("Browser is open at the shop.", "bold", "green")
                    + paint(
                        f" The cart already holds task 1's starting items ({describe_cart(cart)})."
                        " Click around freely; every task starts from a fresh page with its own "
                        "starting cart.",
                        "dim",
                    ),
                    flush=True,
                )
            if args.eval:
                evaluate(policy, env, list(tasks.values()), cfg, args.save)
            elif args.task or args.instruction:
                run_task(tasks[args.task] if args.task else custom_task(args.instruction))
            else:
                while (task := pick_task(tasks)) is not None:
                    run_task(task)
    except KeyboardInterrupt:
        print(paint("\nStopped.", "dim"))
    finally:
        policy.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
