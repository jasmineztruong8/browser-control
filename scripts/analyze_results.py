"""Rebuild the result tables (and, optionally, figures) for the SFT vs RL experiment.

Reads only the committed outputs in ``results/v2_sft_vs_rl/``: each condition's
``metrics.jsonl`` and ``summary.json``, and the per-task ``test_results.csv``. Needs no GPU,
no model and no browser, and uses only the standard library, so it runs right after
``pip install -e .``. Figures additionally need matplotlib (``pip install matplotlib``).

On top of the tables in ``results/v2_sft_vs_rl/summary.md`` it reports 95% Wilson confidence
intervals for every test success rate and exact McNemar tests on the paired per-task outcomes,
which is how the README's "within noise" statements are backed up.

Usage::

    python scripts/analyze_results.py                       # print the markdown report
    python scripts/analyze_results.py --out report.md       # also write it to a file
    python scripts/analyze_results.py --plot results/v2_sft_vs_rl/figures   # write PNGs
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS = REPO_ROOT / "results" / "v2_sft_vs_rl"

# Column prefix in test_results.csv -> display name. Order is the order of every table.
CONDITIONS = {
    "base": "Base model (no adapter)",
    "sft_v1": "A. SFT (v1 demos)",
    "rloo": "B. RLOO, binary",
    "grpo_binary": "C. GRPO, binary",
    "grpo_subgoal": "D. GRPO, subgoal",
    "sft_v2": "SFT on v2 demos (full-coverage reference)",
}
RL_CONDITIONS = ["rloo", "grpo_binary", "grpo_subgoal"]
FAMILIES = {
    "add": "add_to_cart",
    "update": "update_quantity",
    "remove": "remove_item",
    "swap": "swap_item",
}
# Paired comparisons on the 47 test tasks: each RL method against its SFT start, then pairwise.
COMPARISONS = [
    ("sft_v1", "rloo"),
    ("sft_v1", "grpo_binary"),
    ("sft_v1", "grpo_subgoal"),
    ("rloo", "grpo_binary"),
    ("grpo_binary", "grpo_subgoal"),
    ("rloo", "grpo_subgoal"),
]


# --- loading ---------------------------------------------------------------------------------


@dataclass
class TaskResult:
    task_id: str
    family: str
    success: dict[str, bool]
    steps: dict[str, int]
    end: dict[str, str]


def load_test_results(path: Path) -> list[TaskResult]:
    """Per-task test outcomes, one row per held-out task."""
    if not path.exists():
        raise FileNotFoundError(f"missing {path}; is this a full clone of the repository?")
    rows = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            rows.append(
                TaskResult(
                    task_id=row["task_id"],
                    family=FAMILIES.get(row["family"], row["family"]),
                    success={c: row[c] == "1" for c in CONDITIONS},
                    steps={c: int(row[f"{c}_steps"]) for c in CONDITIONS},
                    end={c: row[f"{c}_end"] for c in CONDITIONS},
                )
            )
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def load_metrics(results_dir: Path, condition: str) -> list[dict]:
    path = results_dir / "conditions" / condition / "metrics.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_summary(results_dir: Path, condition: str) -> dict:
    path = results_dir / "conditions" / condition / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    return json.loads(path.read_text())


# --- statistics ------------------------------------------------------------------------------


def wilson_interval(successes: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion (better than normal at small n)."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts.

    Under the null hypothesis that both conditions are equally good, each task solved by exactly
    one of them is equally likely to favour either, so ``only_a ~ Binomial(only_a + only_b, 0.5)``.
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


# --- tables ----------------------------------------------------------------------------------


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"


def test_success_table(rows: list[TaskResult]) -> str:
    n = len(rows)
    lines = [
        f"| Condition | Test success ({n} tasks) | 95% CI | Mean steps | Ran out of steps | Hit invalid-action limit |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c, name in CONDITIONS.items():
        k = sum(r.success[c] for r in rows)
        lo, hi = wilson_interval(k, n)
        steps = sum(r.steps[c] for r in rows) / n
        max_steps = sum(r.end[c] == "max_steps" for r in rows)
        invalid = sum(r.end[c] == "invalid_limit" for r in rows)
        lines.append(
            f"| {name} | {k}/{n} ({_pct(k / n)}) | {_pct(lo)} to {_pct(hi)} | {steps:.1f} "
            f"| {max_steps} | {invalid} |"
        )
    return "\n".join(lines)


def family_table(rows: list[TaskResult]) -> str:
    conds = ["sft_v1", *RL_CONDITIONS]
    header = "| Family (test tasks) | " + " | ".join(CONDITIONS[c] for c in conds) + " |"
    lines = [header, "| --- |" + " ---: |" * len(conds)]
    for fam in FAMILIES.values():
        fam_rows = [r for r in rows if r.family == fam]
        if not fam_rows:
            continue
        cells = [str(sum(r.success[c] for r in fam_rows)) for c in conds]
        lines.append(f"| `{fam}` ({len(fam_rows)}) | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def paired_table(rows: list[TaskResult]) -> str:
    lines = [
        "| Comparison | Both solve | Only first | Only second | Neither | Exact McNemar p |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for a, b in COMPARISONS:
        both = sum(r.success[a] and r.success[b] for r in rows)
        only_a = sum(r.success[a] and not r.success[b] for r in rows)
        only_b = sum(r.success[b] and not r.success[a] for r in rows)
        neither = len(rows) - both - only_a - only_b
        p = mcnemar_exact(only_a, only_b)
        lines.append(
            f"| {CONDITIONS[a]} vs {CONDITIONS[b]} | {both} | {only_a} | {only_b} | {neither} "
            f"| {p:.3f} |"
        )
    return "\n".join(lines)


def coverage_lines(rows: list[TaskResult]) -> str:
    any_rl = sum(any(r.success[c] for c in RL_CONDITIONS) for r in rows)
    all_rl = sum(all(r.success[c] for c in RL_CONDITIONS) for r in rows)
    sft_kept = sum(r.success["sft_v1"] and any(r.success[c] for c in RL_CONDITIONS) for r in rows)
    sft_total = sum(r.success["sft_v1"] for r in rows)
    return (
        f"- Test tasks solved by at least one RL condition: {any_rl}/{len(rows)}; by all three: "
        f"{all_rl}/{len(rows)}.\n"
        f"- SFT-solved test tasks also solved by at least one RL condition: {sft_kept}/{sft_total}."
    )


def val_curves(results_dir: Path) -> dict[str, list[tuple[int, float]]]:
    curves = {}
    for c in RL_CONDITIONS:
        curves[c] = [
            (m["update"], m["val_success_rate"])
            for m in load_metrics(results_dir, c)
            if m["type"] == "eval"
        ]
    return curves


def val_curve_table(curves: dict[str, list[tuple[int, float]]]) -> str:
    updates = sorted({u for pts in curves.values() for u, _ in pts if u % 5 == 0})
    lines = [
        "| Update | " + " | ".join(str(u) for u in updates) + " |",
        "| --- |" + " ---: |" * len(updates),
    ]
    for c, pts in curves.items():
        by_update = dict(pts)
        best = max(v for _, v in pts)
        cells = []
        for u in updates:
            v = by_update.get(u)
            if v is None:
                cells.append("")
            else:
                cell = f"{100 * v:.0f}"
                cells.append(f"**{cell}**" if v == best else cell)
        lines.append(f"| {CONDITIONS[c]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def training_table(results_dir: Path) -> str:
    lines = [
        "| Condition | Updates | Episodes | Interactions | Groups with reward variance "
        "| Selected update | Train time | Interactions / GPU h | Peak GPU |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for c in RL_CONDITIONS:
        s = load_summary(results_dir, c)
        train = [m for m in load_metrics(results_dir, c) if m["type"] == "train"]
        signal = sum(m["groups_with_signal"] for m in train)
        groups = sum(m["groups"] for m in train)
        lines.append(
            f"| {CONDITIONS[c]} | {s['updates']} | {s['episodes']} | {s['interactions']:,} "
            f"| {signal}/{groups} ({_pct(signal / groups)}) | {s['selected_update']} "
            f"| {s['train_seconds'] / 3600:.2f} h | {s['interactions_per_hour']:,} "
            f"| {s['peak_gpu_memory_gb']:.1f} GB |"
        )
    for c in ("sft_v1", "sft_v2"):
        s = load_summary(results_dir, c)
        lines.append(
            f"| {CONDITIONS[c]} | {s['optimizer_steps']} optimizer steps | | "
            f"{s['train_examples']} examples | | epoch {s['selected_epoch']} "
            f"| {s['train_seconds'] / 60:.1f} min | | {s['peak_gpu_memory_gb']:.1f} GB |"
        )
    return "\n".join(lines)


def _display(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def build_report(results_dir: Path) -> str:
    rows = load_test_results(results_dir / "test_results.csv")
    curves = val_curves(results_dir)
    return "\n\n".join(
        [
            "# SFT vs RLOO vs GRPO: analysis",
            f"Generated by `scripts/analyze_results.py` from `{_display(results_dir)}`.",
            "## Test success (greedy, held-out product variants)",
            test_success_table(rows),
            "## Test success by task family",
            family_table(rows),
            "## Paired comparisons on the same test tasks",
            "Each test task is solved or not by both conditions, so the right test is McNemar's on "
            "the tasks where they disagree. p > 0.05 means the difference is within noise at this "
            "sample size.",
            paired_table(rows),
            coverage_lines(rows),
            "## Validation success during RL training (%, greedy, 33 tasks)",
            val_curve_table(curves),
            "## Training cost and learning signal",
            training_table(results_dir),
        ]
    )


# --- figures ---------------------------------------------------------------------------------


def write_figures(results_dir: Path, out_dir: Path) -> list[Path]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("--plot needs matplotlib: pip install matplotlib") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_test_results(results_dir / "test_results.csv")
    curves = val_curves(results_dir)
    colors = {"rloo": "#1f77b4", "grpo_binary": "#ff7f0e", "grpo_subgoal": "#2ca02c"}
    written = []

    # 1. Validation learning curves.
    fig, ax = plt.subplots(figsize=(7, 4))
    for c, pts in curves.items():
        xs, ys = zip(*pts, strict=True)
        ax.plot(xs, [100 * y for y in ys], marker="o", label=CONDITIONS[c], color=colors[c])
    ax.axhline(100 * curves["rloo"][0][1], color="grey", ls="--", lw=1, label="SFT start")
    ax.set_xlabel("Policy update")
    ax.set_ylabel("Validation success (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Validation success during RL (33 tasks, greedy)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path = out_dir / "val_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # 2. Test success with 95% Wilson intervals.
    conds = ["base", "sft_v1", *RL_CONDITIONS]
    n = len(rows)
    rates, errs = [], [[], []]
    for c in conds:
        k = sum(r.success[c] for r in rows)
        lo, hi = wilson_interval(k, n)
        rates.append(100 * k / n)
        errs[0].append(100 * (k / n - lo))
        errs[1].append(100 * (hi - k / n))
    fig, ax = plt.subplots(figsize=(7, 4))
    bar_colors = ["#999999", "#9467bd", *(colors[c] for c in RL_CONDITIONS)]
    ax.bar(range(len(conds)), rates, yerr=errs, capsize=4, color=bar_colors)
    ax.set_xticks(range(len(conds)), [CONDITIONS[c].split(" (")[0] for c in conds], rotation=15)
    ax.set_ylabel(f"Test success (%), n = {n}")
    ax.set_ylim(0, 100)
    ax.set_title("Held-out test success with 95% Wilson intervals")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "test_success.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)

    # 3. Test success per family.
    fams = list(FAMILIES.values())
    conds = ["sft_v1", *RL_CONDITIONS]
    width = 0.2
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, c in enumerate(conds):
        vals = []
        for fam in fams:
            fam_rows = [r for r in rows if r.family == fam]
            vals.append(100 * sum(r.success[c] for r in fam_rows) / len(fam_rows))
        ax.bar(
            [x + (i - 1.5) * width for x in range(len(fams))],
            vals,
            width,
            label=CONDITIONS[c],
            color=bar_colors[i + 1],
        )
    counts = [sum(r.family == f for r in rows) for f in fams]
    ax.set_xticks(
        range(len(fams)), [f"{f}\n({k} tasks)" for f, k in zip(fams, counts, strict=True)]
    )
    ax.set_ylabel("Test success (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Held-out test success by task family")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = out_dir / "test_by_family.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    written.append(path)
    return written


# --- CLI -------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--results", type=Path, default=DEFAULT_RESULTS, help="experiment results directory"
    )
    parser.add_argument("--out", type=Path, help="also write the markdown report to this file")
    parser.add_argument("--plot", type=Path, metavar="DIR", help="write PNG figures to DIR")
    args = parser.parse_args(argv)

    results_dir = args.results.resolve()
    try:
        report = build_report(results_dir)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(report)
    if args.out:
        args.out.write_text(report + "\n")
        print(f"\nwrote {args.out}", file=sys.stderr)
    if args.plot:
        for path in write_figures(results_dir, args.plot):
            print(f"wrote {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
