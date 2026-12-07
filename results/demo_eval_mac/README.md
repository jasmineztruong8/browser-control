# Demo evaluation on a MacBook

`python demo/run.py --eval` runs all 47 held-out test tasks of `data/tasks/mock_shop_v2.json`, headless with greedy decoding. These runs used an M5 Pro MacBook (48 GB) on 2026-12-05, in bf16 on Apple's GPU with the base weights rounded to 4-bit NF4 values (see `demo/README.md`). These logs back up the reliability numbers quoted in the demo.

| Adapter | Test success | L4 4-bit ([results/v2_sft_vs_rl](../v2_sft_vs_rl/README.md)) |
| --- | ---: | ---: |
| `sft` (Condition A) | 16/47 | 19/47 |
| `grpo_subgoal` (Condition D) | 28/47 | 29/47 |

- `sft.txt`, `grpo_subgoal.txt`: per-task ✅/❌ and step counts, plus the summary lines.
