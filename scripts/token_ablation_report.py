"""Summarize the token-optimization ablation (scripts/token_ablation.sh) into result tables.

    python scripts/token_ablation_report.py runs/gcp     # writes results/token_ablation/

Reads the latest ``<timestamp>-tok_<variant>_s<seed>`` (SFT), ``..._test`` (evaluation) and
``..._rl`` (throughput) run of each variant and seed, and writes ``results.csv`` (one row per SFT
run), ``throughput.csv`` (one row per RL run) and ``summary.md`` (means over seeds, with changes
relative to the baseline).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

RUN_RE = re.compile(r"^\d{8}-\d{6}-tok_(?P<variant>.+)_s(?P<seed>\d+)(?P<kind>_test|_rl)?$")
FAMILIES = ["add_to_cart", "update_quantity", "remove_item", "swap_item"]
DESCRIPTIONS = {
    "baseline": "current prompt",
    "relative_url": "URL without the machine's directories",
    "dedupe_text": "page text without repeated element labels",
    "text_300": "page text capped at 300 characters",
    "no_text": "no page text",
    "minimal_system": "one-line system prompt",
    "history_1": "1 previous action instead of 3",
    "combined": "relative_url + dedupe_text + minimal_system",
}


def latest_runs(runs_dir: Path) -> dict[tuple[str, int, str], Path]:
    runs = {}
    for d in sorted(p for p in runs_dir.iterdir() if (p / "summary.json").exists()):
        m = RUN_RE.match(d.name)
        if m:  # sorted by timestamp, so a later run of the same name replaces an earlier one
            runs[(m["variant"], int(m["seed"]), m["kind"] or "")] = d
    return runs


def family_successes(test_dir: Path) -> dict[str, str]:
    ok, total = defaultdict(int), defaultdict(int)
    for line in (test_dir / "trajectories.jsonl").read_text().splitlines():
        traj = json.loads(line)
        family = traj["metadata"]["family"]
        total[family] += 1
        ok[family] += bool(traj["success"])
    return {f: f"{ok[f]}/{total[f]}" for f in FAMILIES if total[f]}


def collect(runs_dir: Path) -> list[dict]:
    runs = latest_runs(runs_dir)
    rows = []
    for (variant, seed, kind), test_dir in sorted(runs.items()):
        if kind != "_test":
            continue
        test = json.loads((test_dir / "summary.json").read_text())
        sft_dir = runs.get((variant, seed, ""))
        sft = json.loads((sft_dir / "summary.json").read_text()) if sft_dir else {}
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "test_success": round(test["success_rate"] * test["episodes"]),
                "test_episodes": test["episodes"],
                "success_rate": test["success_rate"],
                "prompt_tokens_per_step": test.get("mean_prompt_tokens"),
                "completion_tokens_per_step": test.get("mean_completion_tokens"),
                "sft_tokens_per_example": (sft.get("sequence_tokens") or {}).get("mean"),
                "step_latency_s": test["mean_step_latency_s"],
                "mean_steps": test["mean_steps"],
                "invalid_action_rate": test["invalid_action_rate"],
                "sft_train_s": sft.get("train_seconds"),
                "sft_peak_gpu_gb": sft.get("peak_gpu_memory_gb"),
                **family_successes(test_dir),
            }
        )
    return rows


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def collect_throughput(runs_dir: Path) -> list[dict]:
    """One row per RL run: interactions per GPU hour and where the time of an interaction goes."""
    rows = []
    for (variant, seed, kind), rl_dir in sorted(latest_runs(runs_dir).items()):
        if kind != "_rl":
            continue
        summary = json.loads((rl_dir / "summary.json").read_text())
        updates = [m for m in _jsonl(rl_dir / "metrics.jsonl") if m.get("type") == "train"]
        steps = [s for t in _jsonl(rl_dir / "rollouts.jsonl") for s in t["steps"]]
        n = summary["interactions"]
        rollout_s = sum(u["rollout_s"] for u in updates)
        generation_s = sum(s.get("latency_s") or 0 for s in steps)
        prompt_tokens = [s["prompt_tokens"] for s in steps if s.get("prompt_tokens") is not None]
        trained = [u for u in updates if u.get("sequences")]
        step_s = [
            (u["rollout_s"] + u["update_s"]) / u["env_steps"] for u in updates if u["env_steps"]
        ]
        rows.append(
            {
                "variant": variant,
                "seed": seed,
                "interactions": n,
                "updates": summary["updates"],
                "train_s": summary["train_seconds"],
                "interactions_per_hour": summary["interactions_per_hour"],
                # A few slow updates (browser hiccups) move the mean; the median update doesn't.
                "interactions_per_hour_median": 3600 / statistics.median(step_s)
                if step_s
                else None,
                "prompt_tokens_per_step": statistics.mean(prompt_tokens) if prompt_tokens else None,
                "generation_s_per_step": generation_s / n,
                "browser_s_per_step": (rollout_s - generation_s) / n,
                "update_s_per_step": sum(u["update_s"] for u in updates) / n,
                # Updates without reward variance train nothing, so time per step depends on luck;
                # time per trained sequence depends only on its length.
                "update_s_per_sequence": (
                    sum(u["update_s"] for u in trained) / sum(u["sequences"] for u in trained)
                    if trained
                    else None
                ),
                "updates_with_signal": len(trained),
                "rollout_success_rate": statistics.mean(u["success_rate"] for u in updates),
                "peak_gpu_gb": summary["peak_gpu_memory_gb"],
            }
        )
    return rows


def throughput_markdown(rows: list[dict]) -> str:
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_variant[r["variant"]].append(r)
    order = [v for v in DESCRIPTIONS if v in by_variant] + sorted(
        v for v in by_variant if v not in DESCRIPTIONS
    )
    base_rows = by_variant.get("baseline", [])
    base = {
        k: _mean(base_rows, k) for k in ("interactions_per_hour", "interactions_per_hour_median")
    }

    def change(value: float | None, key: str) -> str:
        return f"{value / base[key] - 1:+.0%}" if value and base[key] else ""

    lines = [
        "## Training throughput",
        "",
        f"GRPO with the subgoal reward (condition D) from each variant's SFT adapter, same prompt, "
        f"about {rows[0]['interactions']:,} browser interactions per run (each run finishes its "
        "last update past the budget), nothing else on the GPU. "
        "Validation is excluded from the time. Throughput is given over the whole run and from "
        "the median update, which a few slow updates don't move. Update time is per trained "
        "sequence, since updates without reward variance train nothing.",
        "",
        "| Variant | Interactions / GPU hour | vs base | From median update | vs base "
        "| Prompt tokens / step | Generation s / step | Update s / trained sequence "
        "| Updates with signal | Peak GPU (GB) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v in order:
        rs = by_variant[v]
        iph, med = _mean(rs, "interactions_per_hour"), _mean(rs, "interactions_per_hour_median")
        updates = "/".join(f"{r['updates_with_signal']} of {r['updates']}" for r in rs)
        lines.append(
            f"| `{v}` | {_fmt(iph, ',.0f')} | {change(iph, 'interactions_per_hour')} "
            f"| {_fmt(med, ',.0f')} | {change(med, 'interactions_per_hour_median')} "
            f"| {_fmt(_mean(rs, 'prompt_tokens_per_step'), '.0f')} "
            f"| {_fmt(_mean(rs, 'generation_s_per_step'), '.3f')} "
            f"| {_fmt(_mean(rs, 'update_s_per_sequence'), '.3f')} "
            f"| {updates} | {_fmt(_mean(rs, 'peak_gpu_gb'), '.1f')} |"
        )
    return "\n".join(lines) + "\n"


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def _mean(rows: list[dict], key: str) -> float | None:
    values = [r[key] for r in rows if r.get(key) is not None]
    return statistics.mean(values) if values else None


def _fmt(v: float | None, spec: str) -> str:
    return "" if v is None else format(v, spec)


def summary_markdown(rows: list[dict]) -> str:
    by_variant: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_variant[r["variant"]].append(r)
    order = [v for v in DESCRIPTIONS if v in by_variant] + sorted(
        v for v in by_variant if v not in DESCRIPTIONS
    )
    base = by_variant.get("baseline", [])
    base_prompt = _mean(base, "prompt_tokens_per_step")
    base_sft = _mean(base, "sft_tokens_per_example")

    def saving(value: float | None, reference: float | None) -> str:
        return "" if value is None or not reference else f"{value / reference - 1:+.0%}"

    lines = [
        "# Token-optimization ablation",
        "",
        "SFT on the v1 demos (the `sft_v1` setup of `results/v2_sft_vs_rl`), then greedy "
        "evaluation on the 47 held-out v2 test tasks, with the same prompt variant in training "
        "and evaluation. Values are means over seeds; the per-seed test scores are in brackets. "
        "Savings are relative to the baseline (negative = fewer tokens).",
        "",
        "| Variant | Change | Test success | Prompt tokens / step | vs base | SFT tokens / example "
        "| vs base | Step latency (s) | Invalid actions | SFT time (min) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for v in order:
        rs = by_variant[v]
        prompt, sft_tok = _mean(rs, "prompt_tokens_per_step"), _mean(rs, "sft_tokens_per_example")
        train_s = _mean(rs, "sft_train_s")
        seeds = ", ".join(str(r["test_success"]) for r in rs)
        lines.append(
            f"| `{v}` | {DESCRIPTIONS.get(v, '')} "
            f"| {_mean(rs, 'success_rate'):.0%} ({seeds} of {rs[0]['test_episodes']}) "
            f"| {_fmt(prompt, '.0f')} | {saving(prompt, base_prompt)} "
            f"| {_fmt(sft_tok, '.0f')} | {saving(sft_tok, base_sft)} "
            f"| {_fmt(_mean(rs, 'step_latency_s'), '.2f')} "
            f"| {_fmt(_mean(rs, 'invalid_action_rate'), '.1%')} "
            f"| {_fmt(train_s / 60 if train_s else None, '.1f')} |"
        )
    lines += [
        "",
        "Test success by task family (each seed):",
        "",
        "| Variant | Seed | " + " | ".join(f"`{f}`" for f in FAMILIES) + " |",
        "| --- | ---: |" + " ---: |" * len(FAMILIES),
    ]
    for v in order:
        for r in by_variant[v]:
            cells = " | ".join(r.get(f, "") for f in FAMILIES)
            lines.append(f"| `{v}` | {r['seed']} | {cells} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs_dir", type=Path, help="folder with the run directories")
    parser.add_argument("--out", type=Path, default=Path("results/token_ablation"))
    args = parser.parse_args(argv)

    rows = collect(args.runs_dir)
    if not rows:
        print(f"No finished tok_* test runs in {args.runs_dir}")
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    _write_csv(args.out / "results.csv", rows)
    md = summary_markdown(rows)
    throughput = collect_throughput(args.runs_dir)
    if throughput:
        _write_csv(args.out / "throughput.csv", throughput)
        md += "\n" + throughput_markdown(throughput)
    (args.out / "summary.md").write_text(md)
    print(md)
    print(f"Wrote {', '.join(sorted(f.name for f in args.out.iterdir()))} to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
