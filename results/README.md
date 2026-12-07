# Results

Curated metrics, figures, representative outputs and failure cases go here. Raw run outputs are written to `runs/`, which is not committed. Copy a run's `summary.json` and `config.yaml` here when it's used in the report.

| Directory | What it holds |
| --- | --- |
| `compute_pilot/` | Throughput and memory measurements from the GCP L4 pilot (notebook run, 2026-11-26) |
| `v2_sft_vs_rl/` | Conditions A to D on the hardened shop: SFT on the original catalog, then RLOO, GRPO and GRPO + subgoal rewards from that adapter with matched 5,000-interaction budgets (2026-11-29) |
| `token_ablation/` | Prompt-token ablation: test success and tokens per step for each prompt-compaction variant (`scripts/token_ablation_report.py`) |
