# Results

Curated metrics, figures, representative outputs and failure cases. Raw run outputs are written to `runs/`, which is not committed. A run's `summary.json`, `metrics.jsonl` and resolved `config.yaml` are copied here when it's used in the report, so every reported number traces back to a config.

| Directory | What it holds |
| --- | --- |
| [`v2_sft_vs_rl/`](v2_sft_vs_rl/README.md) | **The main experiment.** Conditions A to D on the hardened shop: SFT on the original catalog, then RLOO, GRPO and GRPO + subgoal rewards from that adapter with matched 5,000-interaction budgets (2026-11-29). Per-condition configs and learning curves, per-task test results, [figures](v2_sft_vs_rl/figures/) and the [statistical analysis](v2_sft_vs_rl/analysis.md) |
| [`demo_eval_mac/`](demo_eval_mac/README.md) | The demo's full test-set evaluation on a MacBook (2026-12-05): per-task results for the SFT and RL adapters that back up the reliability numbers quoted in the demo |
| [`token_ablation/`](token_ablation/README.md) | Prompt-token ablation (8 prompt variants × 2 seeds, 2026-12-05/06): test success and tokens per step for each prompt-compaction variant, written by `scripts/token_ablation_report.py` (see the [README](../README.md#prompt-token-ablation)) |
| [`compute_pilot/`](compute_pilot/README.md) | Throughput and memory measurements from the GCP L4 pilot (notebook run, 2026-11-26), used to size the RL budget |

## Regenerating the tables and figures

Everything in `v2_sft_vs_rl/analysis.md` and `v2_sft_vs_rl/figures/` is produced from the committed files by one script, without a GPU:

```bash
python scripts/analyze_results.py --out results/v2_sft_vs_rl/analysis.md \
  --plot results/v2_sft_vs_rl/figures      # --plot needs matplotlib
```

The same analysis is in [`notebooks/results_analysis.ipynb`](../notebooks/results_analysis.ipynb), and `tests/test_analysis.py` checks that it reproduces the published numbers.
