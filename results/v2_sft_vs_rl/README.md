# SFT vs RLOO vs GRPO on the hardened shop (GCP, NVIDIA L4)

Conditions A to D of the proposal, run on 2026-11-29 on one L4 with the RL trainer from #8 and the hardened shop and v2 task set from #9. Every RL condition starts from the same SFT adapter and gets the same budget of 5,000 browser interactions. The files here are the runs' outputs:

- `summary.md`: the result tables
- `conditions/<condition>/summary.json`, `metrics.jsonl`, `config.yaml`: every number and the resolved config of each training run
- `test_results.csv`: per-task success, steps and termination on the 47 test tasks for the base model, each SFT adapter and each RL adapter

## Setup

| | |
| --- | --- |
| Hardware | g2-standard-8 + 1× NVIDIA L4 (22 GB), standard, `northamerica-northeast2-a` |
| Model | Qwen2.5-3B-Instruct, 4-bit NF4, bf16 compute, LoRA r=16 on q/k/v/o |
| Environment | the hardened mock shop (18 products, 4 categories, out-of-stock variants, distractor controls) |
| Demonstrations | `data/tasks/mock_shop_v1.json` train split: the **original five products only** (296 examples) |
| Training and evaluation tasks | `data/tasks/mock_shop_v2.json`: 139 train / 33 val / 47 test. Test tasks target 9 product variants that never appear as a target in train or val |
| SFT (A) | `experiments/configs/sft.yaml`, 3 epochs, best epoch by val success |
| RL (B, C, D) | `rloo.yaml`, `grpo_binary.yaml`, `grpo_subgoal.yaml` with `tasks.path=data/tasks/mock_shop_v2.json`: 4 tasks × 4 sampled episodes per update at temperature 0.7, one gradient step per update, learning rate 1e-5, no KL penalty, greedy validation every 5 updates, adapter selected by best validation success |
| Test evaluation | `python -m browser_agent.rollout` with the selected adapter, greedy, `tasks.split=test` |

### Why demos cover only the old catalog

SFT trained on demos for the whole task set solves it: on v1, 100% val and 27/27 test; on v2, 33/33 val and 46/47 test (`conditions/sft_v2`). Sampled rollouts from such a policy have no reward variance, and in a 500-interaction RLOO pilot on v1, 0 of 28 groups produced a gradient. Demonstrations that cover the entire evaluation distribution are the one condition under which imitation needs no RL, and it is not the real-world condition: demos are scarce and cover a fraction of what an agent faces.

The experiment therefore recreates the real-world gap. SFT sees demos for the original five-product catalog only (`conditions/sft_v1`). The catalog has since grown to 18 products with similar names, out-of-stock variants and distractor controls, and the agent must learn the rest from a success reward. The question is how much of that gap each RL method closes with a fixed interaction budget.

## Results

Success rate is the fraction of episodes whose final cart exactly matches the expected cart. Validation is 33 tasks; test is 47 tasks on held-out product variants.

| Condition | Val at start | Best val (update) | Final val | Test | Groups with reward variance |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base model, no adapter | | | 1/33 (3%) | 1/47 (2%) | |
| A. SFT on v1 demos | | | 9/33 (27%)¹ | 19/47 (40%) | |
| B. RLOO, binary reward | 27% | 70% (50) | 64% | 27/47 (57%) | 57 / 216 |
| C. GRPO, binary reward | 27% | 70% (56) | 70% | 25/47 (53%) | 59 / 224 |
| D. GRPO, subgoal reward | 27% | 70% (50) | 67% | **29/47 (62%)** | 86 / 236 |

¹ The standalone greedy evaluation of the same adapter scored 6/33. Greedy decoding of the 4-bit model is not perfectly deterministic on the GPU, and a few tasks sit on the decision boundary. The test numbers are all from standalone evaluations.

Validation success during training (percent, greedy, every 5 updates):

| Update | 0 | 5 | 10 | 15 | 20 | 25 | 30 | 35 | 40 | 45 | 50 | 55 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| B. RLOO | 27 | 30 | 30 | 33 | 36 | 48 | 45 | 48 | 58 | 67 | **70** | |
| C. GRPO binary | 27 | 36 | 42 | 52 | 52 | 55 | **70** | 67 | 67 | 70 | 70 | 67 |
| D. GRPO subgoal | 27 | 42 | **58** | 61 | 61 | 67 | 61 | 61 | 61 | 64 | 70 | 64 |

Test success by task family:

| Family (test tasks) | A. SFT | B. RLOO | C. GRPO binary | D. GRPO subgoal |
| --- | ---: | ---: | ---: | ---: |
| `add_to_cart` (18) | 9 | 7 | 6 | 9 |
| `update_quantity` (18) | 8 | 14 | 15 | 14 |
| `remove_item` (9) | 2 | 6 | 4 | 6 |
| `swap_item` (2) | 0 | 0 | 0 | 0 |

Cost: each RL condition ran 54 to 59 updates (864 to 944 episodes) in 1.7 hours at about 2,950 interactions per GPU hour including validation, with a peak of 12.5 GB. SFT on v1 took 8.5 minutes.

## Findings

- **RL from a partial-coverage SFT start works.** All three conditions took validation success from 27% to 70% and test from 40% to 53 to 62% with 5,000 interactions. Every test task the SFT adapter solved was solved by at least one RL condition; 34 of the 47 were solved by at least one, and 21 by all three.
- **RLOO and GRPO are indistinguishable at this sample size.** Same best validation success; 27 vs 25 on test is within the noise of 47 tasks. GRPO's curve rose earlier and more smoothly (70% by update 30 vs update 50 for RLOO), but the two estimators differ only in the baseline and normalisation, and both ended in the same place.
- **The subgoal reward is more sample-efficient.** D reached 58% validation success by update 10, where C was at 42% and B at 30%. The mechanism is visible in the logs: partial credit gave 36% of rollout groups a non-zero advantage, against 26% for the binary conditions, so fewer updates were skipped for lack of signal. Its plateau was the same 70%, and it had the best test score and the lowest invalid-action rate.
- **Binary-reward RL slightly regressed the family SFT already handled.** B and C lost two or three `add_to_cart` tasks relative to SFT while gaining on cart editing; D held it at 9/18. Most reward variance came from cart-editing failures, so the binary policy drifted on flows it was not being rewarded for. A KL penalty to the SFT reference (`training.kl_coef`, supported but set to 0 here) is the standard fix.
- **What the SFT adapter got wrong, and RL fixed.** The v1 adapter memorised element ids from the smaller page and issued `type` on elements that were no longer inputs, picked `Coffee Mug Set` or `Ceramic Travel Mug` for "Ceramic Coffee Mug", and stopped early after a failed action. The RL adapters read the observation instead of guessing ids and recover from a failed step.

## Caveats

- **One seed per condition.** Differences of one or two tasks between conditions are noise. Repeated runs with different seeds are the right next step before claiming B vs C or C vs D differences.
- **All conditions plateaued near 70% validation.** The remaining failures cluster on the variants with the most same-category distractors (`pens:10-pack`, `speaker:Teal`, `plastic_bottle:1 L`). A larger group size or budget would likely help; only about a quarter of groups carried signal.
- **`swap_item` was never solved** by any adapter. It has two test instances and the longest episodes.
- **Greedy decoding is not exactly reproducible** on the 4-bit model, see note 1 above.

## Reproducing

On a VM set up with `scripts/gcp/vm.sh setup`:

```bash
# A: SFT on the original catalog (adapter -> checkpoints/sft)
python -m browser_agent.training.sft --config experiments/configs/sft.yaml

# B, C, D: each from checkpoints/sft on the v2 tasks (adapters -> checkpoints/<name>)
for c in rloo grpo_binary grpo_subgoal; do
  python -m browser_agent.training.rl --config experiments/configs/$c.yaml \
    --set tasks.path=data/tasks/mock_shop_v2.json
done

# Test evaluation of any adapter
python -m browser_agent.rollout --config experiments/configs/rloo.yaml \
  --set tasks.path=data/tasks/mock_shop_v2.json tasks.split=test \
        policy.adapter_path=checkpoints/grpo_subgoal policy.temperature=0
```

Run names here carry a `_v2` suffix because the VM also held the saturated v1 runs.
