# TA feedback and how we addressed it

## Feedback from the proposal discussion

> Try and compare different methods of RL.

## How the project addresses it

The experiment compares RL methods directly, under controls designed so that the method is the only thing that differs.

| What we did | Where |
| --- | --- |
| **Two policy-optimization methods.** RLOO (REINFORCE with a leave-one-out baseline) and GRPO (group-normalized advantages) are implemented in one shared trainer. The two estimators are the only code that differs between them | `src/browser_agent/training/advantages.py`, `src/browser_agent/training/rl.py` |
| **Two reward designs, with the method held fixed.** GRPO with a binary success reward vs. GRPO with bounded, verified subgoal bonuses, so reward design is compared separately from the optimizer | `src/browser_agent/rewards.py`, `experiments/configs/grpo_binary.yaml`, `grpo_subgoal.yaml` |
| **A controlled comparison.** Every RL condition starts from the same SFT adapter, gets the same 5,000-interaction budget, the same group size, learning rate, tasks and validation schedule, and is selected and tested the same way | `experiments/configs/rloo.yaml` (inherited by the GRPO configs), [results/v2_sft_vs_rl/README.md](../results/v2_sft_vs_rl/README.md#setup) |
| **A setting where RL has something to learn.** With demonstrations for every task, SFT already solved the test set and sampled rollouts had no reward variance, so no RL method could be compared. We restricted demonstrations to the original catalog, which gives RL a real gap to close | [results/v2_sft_vs_rl/README.md](../results/v2_sft_vs_rl/README.md#why-demos-cover-only-the-old-catalog) |
| **Comparison on several axes.** Held-out test success, validation learning curves, the share of rollout groups that carry a learning signal, per-family results, training time and GPU memory | [results/v2_sft_vs_rl/README.md](../results/v2_sft_vs_rl/README.md#results), [figures](../results/v2_sft_vs_rl/figures/) |
| **A statistical test of the differences.** Paired exact McNemar tests on the 47 test tasks and 95% confidence intervals | [results/v2_sft_vs_rl/analysis.md](../results/v2_sft_vs_rl/analysis.md), `scripts/analyze_results.py` |

## What the comparison found

| Condition | Test success (47 held-out tasks) |
| --- | ---: |
| A. SFT start | 19/47 (40%) |
| B. RLOO, binary reward | 27/47 (57%) |
| C. GRPO, binary reward | 25/47 (53%) |
| D. GRPO, subgoal reward | 29/47 (62%) |

- RLOO (p = 0.04) and GRPO with subgoal rewards (p = 0.02) significantly improve on the SFT start.
- RLOO and GRPO reach the same validation plateau (70%), and their test difference is not significant (p = 0.69). GRPO's validation curve rose earlier (70% by update 30, against update 50 for RLOO).
- The subgoal reward gave 36% of rollout groups a learning signal against 26% for the binary reward, and reached 58% validation success by update 10, against 42% for GRPO binary and 30% for RLOO.

The full discussion, including caveats (one seed per condition, 47 test tasks), is in [results/v2_sft_vs_rl/README.md](../results/v2_sft_vs_rl/README.md).
