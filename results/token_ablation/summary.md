# Token-optimization ablation

SFT on the v1 demos (the `sft_v1` setup of `results/v2_sft_vs_rl`), then greedy evaluation on the 47 held-out v2 test tasks, with the same prompt variant in training and evaluation. Values are means over seeds; the per-seed test scores are in brackets. Savings are relative to the baseline (negative = fewer tokens).

| Variant | Change | Test success | Prompt tokens / step | vs base | SFT tokens / example | vs base | Step latency (s) | Invalid actions | SFT time (min) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | current prompt | 59% (30, 25 of 47) | 546 | +0% | 514 | +0% | 0.73 | 4.3% | 11.7 |
| `relative_url` | URL without the machine's directories | 59% (21, 34 of 47) | 509 | -7% | 501 | -3% | 0.76 | 4.2% | 11.5 |
| `dedupe_text` | page text without repeated element labels | 55% (30, 22 of 47) | 469 | -14% | 464 | -10% | 0.76 | 9.4% | 10.8 |
| `text_300` | page text capped at 300 characters | 64% (33, 27 of 47) | 498 | -9% | 490 | -5% | 0.74 | 3.2% | 11.0 |
| `no_text` | no page text | 61% (33, 24 of 47) | 417 | -24% | 410 | -20% | 0.73 | 4.3% | 9.8 |
| `minimal_system` | one-line system prompt | 68% (35, 29 of 47) | 472 | -13% | 455 | -11% | 0.73 | 4.7% | 10.8 |
| `history_1` | 1 previous action instead of 3 | 71% (34, 33 of 47) | 533 | -2% | 506 | -2% | 0.72 | 1.9% | 11.8 |
| `combined` | relative_url + dedupe_text + minimal_system | 65% (32, 29 of 47) | 395 | -28% | 392 | -24% | 0.76 | 4.8% | 9.6 |

Test success by task family (each seed):

| Variant | Seed | `add_to_cart` | `update_quantity` | `remove_item` | `swap_item` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0 | 11/18 | 13/18 | 6/9 | 0/2 |
| `baseline` | 1 | 14/18 | 6/18 | 5/9 | 0/2 |
| `relative_url` | 0 | 12/18 | 5/18 | 4/9 | 0/2 |
| `relative_url` | 1 | 15/18 | 12/18 | 7/9 | 0/2 |
| `dedupe_text` | 0 | 12/18 | 10/18 | 8/9 | 0/2 |
| `dedupe_text` | 1 | 12/18 | 3/18 | 7/9 | 0/2 |
| `text_300` | 0 | 15/18 | 12/18 | 6/9 | 0/2 |
| `text_300` | 1 | 13/18 | 6/18 | 8/9 | 0/2 |
| `no_text` | 0 | 14/18 | 11/18 | 8/9 | 0/2 |
| `no_text` | 1 | 11/18 | 8/18 | 5/9 | 0/2 |
| `minimal_system` | 0 | 15/18 | 14/18 | 6/9 | 0/2 |
| `minimal_system` | 1 | 14/18 | 6/18 | 9/9 | 0/2 |
| `history_1` | 0 | 16/18 | 12/18 | 6/9 | 0/2 |
| `history_1` | 1 | 14/18 | 12/18 | 7/9 | 0/2 |
| `combined` | 0 | 14/18 | 11/18 | 7/9 | 0/2 |
| `combined` | 1 | 14/18 | 7/18 | 8/9 | 0/2 |

## Training throughput

GRPO with the subgoal reward (condition D) from each variant's SFT adapter, same prompt, about 1,043 browser interactions per run (each run finishes its last update past the budget), nothing else on the GPU. Validation is excluded from the time. Throughput is given over the whole run and from the median update, which a few slow updates don't move. Update time is per trained sequence, since updates without reward variance train nothing.

| Variant | Interactions / GPU hour | vs base | From median update | vs base | Prompt tokens / step | Generation s / step | Update s / trained sequence | Updates with signal | Peak GPU (GB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 3,089 | +0% | 3,378 | +0% | 545 | 0.769 | 0.557 | 6 of 13 | 9.7 |
| `combined` | 3,552 | +15% | 3,672 | +9% | 417 | 0.738 | 0.413 | 7 of 12 | 10.0 |
