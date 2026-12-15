"""Figures for the WebArena section of the report, in the style of the other report figures.

    python scripts/webarena/paper_figures.py OUT_DIR

Writes webarena_setup.{pdf,png} (the zero-shot transfer setup) and webarena_by_family.{pdf,png}
(success by task family). The numbers come from the pilot's summary.md
(runs/gcp/webarena_pilot/20261215-065054, VM, L4, 4-bit, full observation).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
    }
)
GREY, SFT, RL = "#999999", "#CC79A7", "#009E73"  # same colours as the other report figures

# Successes per family, of (add 16, update 7, remove 7), from the pilot's summary.md.
FAMILIES = [("add_to_cart", 16), ("update_qty", 7), ("remove_item", 7)]
RESULTS = {
    "Base model": ([0, 0, 0], GREY),
    "SFT": ([0, 5, 5], SFT),
    "RL: GRPO-sub": ([0, 6, 4], RL),
}


def by_family(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    width = 0.26
    for k, (label, (wins, color)) in enumerate(RESULTS.items()):
        xs = [i + (k - 1) * width for i in range(len(FAMILIES))]
        rates = [100 * w / n for w, (_, n) in zip(wins, FAMILIES, strict=True)]
        ax.bar(xs, rates, width, color=color, label=label)
        for x, w, (_, n), r in zip(xs, wins, FAMILIES, rates, strict=True):
            if w:
                ax.text(x, r + 2, f"{w}/{n}", ha="center", va="bottom", fontsize=6.5)
    ax.text(0, 4, "0 for all", ha="center", va="bottom", fontsize=7.5, color="#555555")
    ax.text(1 - width, 4, "0", ha="center", va="bottom", fontsize=7, color="#555555")
    ax.text(2 - width, 4, "0", ha="center", va="bottom", fontsize=7, color="#555555")
    ax.set_xticks(range(len(FAMILIES)), [f"{f}\n(n={n})" for f, n in FAMILIES])
    ax.set_ylabel("Success (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color="#e6e6e6", lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              fontsize=7.5, handlelength=1.2, columnspacing=1.0)  # fmt: skip
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"webarena_by_family.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, title, body, color, dashed=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12", fc=color,
            ec="#999999" if dashed else "#333333", lw=1.0, ls="--" if dashed else "-",
        )
    )  # fmt: skip
    ax.text(x + w / 2, y + h - 0.2, title, ha="center", va="top", fontsize=9,
            fontweight="bold", color="#777777" if dashed else "black")  # fmt: skip
    ax.text(x + w / 2, y + h - 0.62, body, ha="center", va="top", fontsize=7.2,
            linespacing=1.25, color="#666666" if dashed else "black")  # fmt: skip


def arrow(ax, a, b, label="", lx=0.0, ly=0.12, rad=0.0):
    ax.add_patch(
        FancyArrowPatch(
            a,
            b,
            arrowstyle="-|>",
            mutation_scale=10,
            lw=1.3,
            color="#333333",
            connectionstyle=f"arc3,rad={rad}",
        )  # fmt: skip
    )
    if label:
        mx, my = (a[0] + b[0]) / 2 + lx, (a[1] + b[1]) / 2 + ly
        ax.text(mx, my, label, ha="center", va="bottom", fontsize=7.6, style="italic")


def setup(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    w, h, gap = 3.1, 2.05, 1.3
    xs = [0.05 + i * (w + gap) for i in range(4)]
    ax.set_xlim(0, xs[-1] + w + 0.05)
    ax.set_ylim(0, 5.35)
    ax.axis("off")
    top, bot = 3.2, 0.1
    box(ax, xs[0], top, w, h, "Training",
        "mock shop only:\nSFT on v1 demos,\nthen GRPO + subgoal",
        "#e8f3ea")  # fmt: skip
    box(ax, xs[1], top, w, h, "Policy (frozen)",
        "Qwen2.5-3B-Instruct\n+ LoRA (28 MB);\nsame prompt, actions",
        "#fce8d5")  # fmt: skip
    box(ax, xs[2], top, w, h, "WebArena shop",
        "One Stop Market\n(Magento 2, ~104k\nproducts), Docker on VM",
        "#dbe9f6")  # fmt: skip
    box(ax, xs[3], top, w, h, "Success check",
        "reads Magento cart;\nmust exactly match\nthe expected cart",
        "#f6dfe9")  # fmt: skip
    box(ax, xs[0], bot, w, h, "Other sites",
        "forum, GitLab, map,\nadmin, wiki: not run\n(open-ended tasks,\n3B model, budget)",
        "#fafafa", dashed=True)  # fmt: skip
    box(ax, xs[1], bot, w, h, "Laptop demo",
        "shop tunnelled over\nSSH; visible browser,\nmodel on the Mac",
        "#ece7f4")  # fmt: skip
    box(ax, xs[2], bot, w, h, "30 cart tasks",
        "from the site's DB:\n16 add (w/ option)\n7 update, 7 remove",
        "#f0f0f0")  # fmt: skip
    box(ax, xs[3], bot, w, h, "Evaluation",
        "zero-shot, greedy\nbase / SFT / RL\nvideo per episode",
        "#fdf3cc")  # fmt: skip
    y = top + h * 0.42
    arrow(ax, (xs[0] + w + 0.06, y), (xs[1] - 0.06, y), "adapter")
    arrow(ax, (xs[1] + w + 0.06, y), (xs[2] - 0.06, y), "action")
    arrow(ax, (xs[2] + w + 0.06, y), (xs[3] - 0.06, y), "cart")
    arrow(
        ax, (xs[2] + w / 2, bot + h + 0.06), (xs[2] + w / 2, top - 0.06), "reset", lx=0.42, ly=-0.12
    )
    arrow(
        ax,
        (xs[3] + w / 2, top - 0.06),
        (xs[3] + w / 2, bot + h + 0.06),
        "success",
        lx=0.5,
        ly=-0.12,
    )
    fig.tight_layout(pad=0.1)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"webarena_setup.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    out = Path(sys.argv[1] if len(sys.argv) > 1 else ".")
    out.mkdir(parents=True, exist_ok=True)
    by_family(out)
    setup(out)
    print(f"wrote webarena_by_family and webarena_setup (.pdf, .png) to {out}")
