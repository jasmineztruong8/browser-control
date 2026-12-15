"""Summarize the WebArena pilot runs into one Markdown report.

    python scripts/webarena/pilot_report.py runs/webarena_pilot/<timestamp>

Reads every run directory below the given folder (``config.yaml`` plus ``trajectories.jsonl``,
as written by ``browser_agent.rollout``) and writes ``summary.md`` and ``results.csv`` next to
them. Standard library only, so it also runs on a laptop after ``vm.sh fetch``.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def read_config(path: Path) -> dict:
    """The few keys the report needs, from the YAML the rollout saved (no PyYAML needed)."""
    out, section = {}, None
    for line in path.read_text().splitlines():
        if line and not line.startswith(" ") and line.endswith(":"):
            section = line[:-1]
        elif section and line.startswith("  ") and ":" in line and not line.startswith("    "):
            k, _, v = line.strip().partition(":")
            out[f"{section}.{k}"] = v.strip().strip("'\"")
    out["trimmed"] = "exclude_selectors: []" not in path.read_text()
    return out


def label(cfg: dict) -> str:
    view = "trimmed" if cfg["trimmed"] else "full"
    if cfg.get("policy.name") == "scripted":
        return f"scripted demos, {view} observation"
    adapter = cfg.get("policy.adapter_path", "null")
    name = "base model" if adapter in ("null", "", None) else Path(adapter).name
    return f"{name}, {view} observation"


def analyse(run: Path) -> dict:
    cfg = read_config(run / "config.yaml")
    trajs = [json.loads(line) for line in (run / "trajectories.jsonl").read_text().splitlines()]
    steps = [s for t in trajs for s in t["steps"]]
    n, k = len(trajs), sum(t["success"] for t in trajs)
    lo, hi = wilson(k, n)
    fam = defaultdict(lambda: [0, 0])
    for t in trajs:
        f = fam[t["metadata"]["family"]]
        f[0] += t["success"]
        f[1] += 1
    model_s = sum(s["latency_s"] for s in steps)
    ep_s = sum(t["metadata"].get("episode_s", 0) for t in trajs)
    reset_s = sum(t["metadata"].get("reset_s", 0) for t in trajs)
    browser_s = max(0.0, ep_s - reset_s - model_s)
    prompts = [s["prompt_tokens"] for s in steps if s.get("prompt_tokens")]
    n_el = [len(s["observation"]["elements"]) for s in steps]
    max_el = int(cfg.get("observation.max_elements", 60) or 60)
    clips = run.parent / f"videos_{run.name.split('-', 2)[-1]}"
    return {
        "run": run.name,
        "label": label(cfg),
        "episodes": n,
        "success": k,
        "rate": k / n if n else 0.0,
        "ci": (lo, hi),
        "families": {f: tuple(v) for f, v in sorted(fam.items())},
        "mean_steps": len(steps) / n if n else 0.0,
        "invalid_rate": sum(1 for s in steps if (s.get("error") or "").startswith("invalid"))
        / max(1, len(steps)),
        "exec_error_rate": sum(1 for s in steps if (s.get("error") or "").startswith("execution"))
        / max(1, len(steps)),
        "ended": dict(Counter(t["terminated"] for t in trajs)),
        "model_s_per_step": model_s / max(1, len(steps)),
        "browser_s_per_step": browser_s / max(1, len(steps)),
        "reset_s": reset_s / max(1, n),
        "prompt_tokens_mean": sum(prompts) / len(prompts) if prompts else None,
        "prompt_tokens_max": max(prompts) if prompts else None,
        "elements_mean": sum(n_el) / max(1, len(n_el)),
        "at_element_cap": sum(1 for x in n_el if x >= max_el) / max(1, len(n_el)),
        "clips": sorted(p.name for p in clips.glob("*.webm")) if clips.is_dir() else [],
        "clip_dir": clips.name,
        "trajs": trajs,
    }


def fmt(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def main(argv: list[str]) -> int:
    root = Path(argv[0] if argv else "runs/webarena_pilot").resolve()
    runs = sorted(p.parent for p in root.glob("*/trajectories.jsonl"))
    if not runs:
        print(f"no runs under {root}", file=sys.stderr)
        return 1
    rows = [analyse(r) for r in runs]
    md = ["# WebArena shopping pilot", ""]
    machine = root / "machine.md"
    if machine.exists():
        md += [machine.read_text().strip(), ""]
    md += [
        "## Task success",
        "",
        "| Policy | Success | 95% CI | " + " | ".join(rows[0]["families"]) + " |",
        "| --- | ---: | ---: | " + " | ".join("---:" for _ in rows[0]["families"]) + " |",
    ]
    for r in rows:
        fams = " | ".join(f"{a}/{b}" for a, b in r["families"].values())
        md.append(
            f"| {r['label']} | {r['success']}/{r['episodes']} ({r['rate']:.0%}) | "
            f"{r['ci'][0]:.0%}–{r['ci'][1]:.0%} | {fams} |"
        )
    md += [
        "",
        "## Behaviour and cost per step",
        "",
        "| Policy | Mean steps | Invalid actions | Execution errors | Episode ends | "
        "Model s/step | Browser s/step | Reset s/episode | Prompt tokens (mean / max) | "
        "Elements per page | Pages at element cap |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        ends = ", ".join(f"{k} {v}" for k, v in sorted(r["ended"].items()))
        md.append(
            f"| {r['label']} | {r['mean_steps']:.1f} | {r['invalid_rate']:.0%} | "
            f"{r['exec_error_rate']:.0%} | {ends} | {fmt(r['model_s_per_step'])} | "
            f"{fmt(r['browser_s_per_step'])} | {fmt(r['reset_s'], 1)} | "
            f"{fmt(r['prompt_tokens_mean'], 0)} / {fmt(r['prompt_tokens_max'], 0)} | "
            f"{r['elements_mean']:.0f} | {r['at_element_cap']:.0%} |"
        )
    md += ["", "## Per-task outcomes", ""]
    ids = [t["task_id"] for t in rows[0]["trajs"]]
    md.append("| Task | " + " | ".join(r["label"] for r in rows) + " |")
    md.append("| --- | " + " | ".join(":---:" for _ in rows) + " |")
    by_run = [{t["task_id"]: t for t in r["trajs"]} for r in rows]
    for tid in ids:
        cells = []
        for runmap in by_run:
            t = runmap.get(tid)
            cells.append(
                "–" if t is None else ("✅" if t["success"] else "❌") + f" {len(t['steps'])}"
            )
        md.append(f"| {tid} | " + " | ".join(cells) + " |")
    md += ["", "Cells: ✅/❌ and the number of steps taken.", "", "## Clips", ""]
    for r in rows:
        if r["clips"]:
            md.append(
                f"- **{r['label']}**: `{r['clip_dir']}/` ({len(r['clips'])} clips, one per task)"
            )
    md += ["", "## Example model outputs", ""]
    for r in rows:
        if r["label"].startswith("scripted"):
            continue
        fails = [t for t in r["trajs"] if not t["success"]][:2]
        for t in fails:
            md.append(f"**{r['label']}, `{t['task_id']}`** ({t['terminated']}):")
            md.append("```")
            for s in t["steps"][:8]:
                err = f"   <- {s['error']}" if s.get("error") else ""
                md.append(f"{s['index']}: {s['model_output'].strip()[:100]}{err}")
            md.append("```")
    (root / "summary.md").write_text("\n".join(md) + "\n")
    with (root / "results.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "run",
                "policy",
                "episodes",
                "success",
                "rate",
                "mean_steps",
                "invalid_rate",
                "model_s_per_step",
                "browser_s_per_step",
                "reset_s",
                "prompt_tokens_mean",
                "elements_mean",
                "at_element_cap",
            ]
        )
        for r in rows:
            w.writerow(
                [
                    r["run"],
                    r["label"],
                    r["episodes"],
                    r["success"],
                    f"{r['rate']:.3f}",
                    f"{r['mean_steps']:.2f}",
                    f"{r['invalid_rate']:.3f}",
                    f"{r['model_s_per_step']:.3f}",
                    f"{r['browser_s_per_step']:.3f}",
                    f"{r['reset_s']:.2f}",
                    fmt(r["prompt_tokens_mean"], 0),
                    f"{r['elements_mean']:.1f}",
                    f"{r['at_element_cap']:.3f}",
                ]
            )
    print(f"wrote {root / 'summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
