# Token-optimization ablation

How much of the agent's prompt can be removed without losing task success, and what that buys
in training. Produced by `scripts/token_ablation.sh` on one NVIDIA L4 (2026-12-05/06) and
summarized with `python scripts/token_ablation_report.py runs/gcp`.

| File | What it holds |
| --- | --- |
| `summary.md` | Result tables: test success, prompt tokens, SFT time per prompt variant (mean of seeds 0 and 1), success by task family, and RL throughput |
| `results.csv` | One row per SFT run and its evaluation on the 47 held-out v2 test tasks |
| `throughput.csv` | One row per short GRPO run (about 1,000 interactions), time per step split into generation, browser and update |

Setup: SFT on the v1 demos (the `sft_v1` setup of `../v2_sft_vs_rl`), then greedy evaluation on
the v2 test tasks, with the same prompt variant in training and evaluation. Throughput runs start
from each variant's seed-0 SFT adapter. The raw runs (configs, metrics, demos and every test
trajectory) are uploaded to Hugging Face with `scripts/hf_upload_results.sh`.

Findings:
- The combined variant (relative URL, page text without repeated labels, one-line system prompt)
  reads 28% fewer prompt tokens per step and solved 65% of test tasks against 59% for the full
  prompt (seeds: 32 and 29 vs 30 and 25 of 47).
- In RL it trains 26% faster per sequence, but only 9% more interactions per GPU hour: generating
  the roughly 6-token action is most of each step and barely depends on prompt length.
- Two seeds per variant. The full prompt alone moved 5 tasks between seeds, so single-variant
  gaps under about 5 tasks are noise.
