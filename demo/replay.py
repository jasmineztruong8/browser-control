"""Replay recorded test episodes side by side: what each agent did, step by step, and the tokens it read.

    python demo/replay.py --task add_pens_10pack_x5 \\
        "SFT · full prompt=runs/gcp/20261205-164751-tok_baseline_s0_test" \\
        "SFT · token-optimized=runs/gcp/20261205-190230-tok_combined_s0_test"
    python demo/replay.py --task add_pens_10pack_x5 --video RUN...   # also render an MP4 (ffmpeg)
    python demo/replay.py --suggest RUN...    # test tasks where the runs differ the most

Each RUN is a rollout output folder (from `python -m browser_agent.rollout`), optionally
prefixed with `LABEL=`. Its trajectories.jsonl already holds every observation, the model's
reply and its prompt token count, so this needs no model or GPU: the script re-executes the
recorded actions on the mock shop for screenshots and click positions, and writes
demo/out/<task>.html, a self-contained player (space plays, arrow keys step). --video renders
demo/out/<task>.mp4 from that player.
"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from run import CONFIG, TASKS, describe_cart, friendly

from browser_agent.config import load_config
from browser_agent.observe import AGENT_ID_ATTR
from browser_agent.rollout import make_env
from browser_agent.tasks import load_tasks
from browser_agent.types import Action

HERE = Path(__file__).resolve().parent
ZOOM = 1.6  # the shop is plain HTML in the top-left corner; zoom in so it reads on a slide


def load_run(spec: str) -> dict:
    label, _, path = spec.rpartition("=")
    run = Path(path)
    if not (run / "trajectories.jsonl").exists():
        sys.exit(f"error: {run} has no trajectories.jsonl; the rollout didn't finish (see its log)")
    trajs = {}
    for line in (run / "trajectories.jsonl").read_text().splitlines():
        t = json.loads(line)
        trajs[t["task_id"]] = t
    tokens = [s["prompt_tokens"] for t in trajs.values() for s in t["steps"] if s["prompt_tokens"]]
    return {
        "label": label or run.name.split("-", 2)[-1],
        "trajs": trajs,
        "success": sum(t["success"] for t in trajs.values()) / len(trajs),
        "tokens_per_step": sum(tokens) / len(tokens) if tokens else None,
    }


def snapshot(page, element_id: int | None = None) -> tuple[str, dict | None]:
    """A zoomed screenshot and the element's box in it; the page is unzoomed before acting."""
    page.evaluate(f"document.documentElement.style.zoom = '{ZOOM}'")
    box = None
    loc = page.locator(f'[{AGENT_ID_ATTR}="{element_id}"]')
    if element_id is not None and loc.count():
        loc.scroll_into_view_if_needed()
        box = loc.bounding_box()
    shot = base64.b64encode(page.screenshot(type="jpeg", quality=85)).decode()
    page.evaluate("document.documentElement.style.zoom = ''")
    return "data:image/jpeg;base64," + shot, box


def replay(env, task, traj: dict) -> tuple[list[dict], str, list[str]]:
    """Re-run the recorded actions: a screenshot and click target before each step, plus the end."""
    obs, frames, warnings = env.reset(task), [], []
    for rec in traj["steps"]:
        recorded = [(e["id"], e["label"]) for e in rec["observation"]["elements"]]
        if [(e.id, e.label) for e in obs.elements] != recorded:
            warnings.append(f"step {rec['index'] + 1}: the page differs from the recording")
        action = Action(**rec["action"]) if rec["action"] else None
        element_id = action.element_id if action else None
        target = ""
        if element_id is not None:
            el = next((e for e in obs.elements if e.id == element_id), None)
            target = f'{el.role} "{el.label[:40]}"' if el else "(no such element)"
        shot, box = snapshot(env.page, element_id)
        reply = (rec["model_output"] or "").strip().splitlines()
        frames.append(
            {
                "shot": shot,
                "box": box,
                "kind": action.kind.value if action else "invalid",
                "text": action.text if action else None,
                "output": reply[-1] if reply else "",
                "target": target,
                "tokens": rec["prompt_tokens"],
                "error": friendly(rec["error"]) if rec["error"] else None,
            }
        )
        if action:
            obs = env.step(action).observation
    if env.get_state()["cart"] != traj["final_state"]["cart"]:
        warnings.append("the final cart differs from the recording")
    return frames, snapshot(env.page)[0], warnings


def suggest(runs: list[dict]) -> None:
    """Tasks where the runs disagree on success first, then by the spread in tokens."""
    rows = []
    for tid in runs[0]["trajs"]:
        ts = [r["trajs"][tid] for r in runs]
        tokens = [sum(s["prompt_tokens"] or 0 for s in t["steps"]) for t in ts]
        mixed = len({t["success"] for t in ts}) > 1
        rows.append((mixed, max(tokens) - min(tokens), tid, ts, tokens))
    print(f"{'task':<48}" + "".join(f"{r['label'][:22]:<24}" for r in runs))
    for _, _, tid, ts, tokens in sorted(rows, reverse=True)[:15]:
        cells = [
            f"{'✅' if t['success'] else '❌'} {len(t['steps']):>2} st {n:>5,} tok"
            for t, n in zip(ts, tokens, strict=True)
        ]
        print(f"{tid:<48}" + "".join(f"{c:<24}" for c in cells))


def render_video(player: Path, out: Path, beats: float, step_s: float, fps: int, env) -> None:
    if not shutil.which("ffmpeg"):
        sys.exit("error: --video needs ffmpeg (brew install ffmpeg / apt install ffmpeg)")
    page = env._ensure_browser().new_page(viewport={"width": 1920, "height": 1080})
    page.goto(player.resolve().as_uri() + "?video")
    page.wait_for_function("window.ready === true")
    frames = int(beats * step_s * fps)
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(frames):
            page.evaluate("t => render(t)", i / (step_s * fps))
            page.screenshot(path=f"{tmp}/{i:05d}.png")
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", f"{tmp}/%05d.png",
             "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(out)],
            check=True,
        )  # fmt: skip
    page.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", metavar="[LABEL=]RUN_DIR", help="rollout output folders")
    ap.add_argument("--task", help="test task id to replay")
    ap.add_argument("--suggest", action="store_true", help="list tasks where the runs differ")
    ap.add_argument("--out", type=Path, default=HERE / "out", help="output folder")
    ap.add_argument("--video", action="store_true", help="also render an MP4 (needs ffmpeg)")
    ap.add_argument("--step-seconds", type=float, default=2.5, help="video seconds per step")
    ap.add_argument("--fps", type=int, default=30)
    args = ap.parse_args(argv)

    runs = [load_run(spec) for spec in args.runs]
    if args.suggest or not args.task:
        suggest(runs)
        return 0
    task = next((t for t in load_tasks(TASKS) if t.id == args.task), None)
    if task is None or any(args.task not in r["trajs"] for r in runs):
        sys.exit(f"error: task '{args.task}' isn't in every run")

    cfg = load_config(CONFIG, ["env.headless=true", "env.settle_ms=150"])
    expected = next((s.params.get("items") for s in task.success if "items" in s.params), None)
    data = {
        "task": task.intent,
        "start_cart": describe_cart(task.initial_state.get("cart", [])),
        "expected": describe_cart(expected) if expected is not None else None,
        "viewport": [cfg.env.viewport.width, cfg.env.viewport.height],
        "step_seconds": args.step_seconds,
        "agents": [],
    }
    with make_env(cfg) as env:
        for run in runs:
            traj = run["trajs"][task.id]
            frames, final, warnings = replay(env, task, traj)
            for w in warnings:
                print(f"warning: {run['label']}: {w}")
            data["agents"].append(
                {
                    "label": run["label"],
                    "test_success": run["success"],
                    "tokens_per_step": run["tokens_per_step"],
                    "success": traj["success"],
                    "terminated": traj["terminated"],
                    "cart": describe_cart(traj["final_state"].get("cart", [])),
                    "steps": frames,
                    "final": final,
                }
            )
            print(f"{run['label']}: {len(frames)} steps, {'✅' if traj['success'] else '❌'}")

        args.out.mkdir(parents=True, exist_ok=True)
        player = args.out / f"{task.id}.html"
        template = (HERE / "replay.html").read_text()
        player.write_text(template.replace("/*DATA*/null", json.dumps(data)))
        print(f"Player: {player}")
        if args.video:
            beats = max(len(a["steps"]) for a in data["agents"]) + 2.5  # intro + final hold
            video = player.with_suffix(".mp4")
            render_video(player, video, beats, args.step_seconds, args.fps, env)
            print(f"Video:  {video}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
