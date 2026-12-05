"""Summarize the token-optimization ablation (scripts/token_ablation.sh) into result tables.

    python scripts/token_ablation_report.py runs/gcp     # writes results/token_ablation/

Reads the latest ``<timestamp>-tok_<variant>_s<seed>`` (SFT) and ``..._test`` (evaluation) run of
each variant and seed, and writes ``results.csv`` (one row per run) and ``summary.md`` (mean over
seeds per variant, with token savings relative to the baseline).
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

RUN_RE = re.compile(r"^\d{8}-\d{6}-tok_(?P<variant>.+)_s(?P<seed>\d+)(?P<test>_test)?$")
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


def latest_runs(runs_dir: Path) -> dict[tuple[str, int, bool], Path]:
    runs = {}
    for d in sorted(p for p in runs_dir.iterdir() if (p / "summary.json").exists()):
        m = RUN_RE.match(d.name)
        if m:  # sorted by timestamp, so a later run of the same name replaces an earlier one
            runs[(m["variant"], int(m["seed"]), bool(m["test"]))] = d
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
    for (variant, seed, is_test), test_dir in sorted(runs.items()):
        if not is_test:
            continue
        test = json.loads((test_dir / "summary.json").read_text())
        sft_dir = runs.get((variant, seed, False))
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
    with (args.out / "results.csv").open("w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    md = summary_markdown(rows)
    (args.out / "summary.md").write_text(md)
    print(md)
    print(f"Wrote {args.out}/results.csv and {args.out}/summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
