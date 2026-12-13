---
base_model: Qwen/Qwen2.5-3B-Instruct
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
tags:
- base_model:adapter:Qwen/Qwen2.5-3B-Instruct
- lora
- transformers
- web-agents
- browser-control
---

# GRPO with binary success plus bounded subgoal rewards (Condition D)

LoRA adapter (r=16, alpha=32, on q/k/v/o, 7.4M parameters) for Qwen2.5-3B-Instruct loaded in 4-bit NF4, trained for the browser-control project (COMS E6998, Fall 2026): an RL-trained agent that completes shopping-cart tasks in a self-hosted mock shop through Playwright. Code, tasks, configs and the full write-up are in the project repository, https://github.com/jasmineztruong8/browser-control (`results/v2_sft_vs_rl/`).

## What this adapter is

GRPO from the `browser-control-sft` adapter on the hardened shop's v2 train tasks, with the same budget and settings as Conditions B and C but a shaped reward: binary task success plus bounded, normalised bonuses for verified intermediate subgoals (each subgoal can be earned once per episode). 5,000 browser interactions, groups of 4 sampled episodes (temperature 0.7) for 4 tasks per update, one gradient step per update, learning rate 1e-5, no KL penalty. The adapter is the update with the best greedy validation success (update 50 of 59). Best test score of the three RL conditions.

Training run id: `20261129-210847-grpo_subgoal_v2`. Config: `experiments/configs/grpo_subgoal.yaml`.

## Results

Success means the final cart exactly matches the task's expected cart. Evaluation is greedy decoding. "v2" is the hardened 18-product shop and its 219-task set; its test split targets 9 product variants never seen as a target in training.

| | Success |
| --- | ---: |
| v2 val at start (SFT adapter) | 9/33 |
| v2 val, selected update 50 | 23/33 |
| v2 test (47 held-out variants) | 29/47 |

All numbers are single runs; greedy decoding of the 4-bit model is not exactly reproducible on GPU, so differences of a task or two are noise.

## How to use

With the project repository checked out and set up:

```bash
python -m browser_agent.rollout --config experiments/configs/grpo_subgoal.yaml \
  --set policy.adapter_path={ORG}/browser-control-grpo-subgoal tasks.path=data/tasks/mock_shop_v2.json tasks.split=test policy.temperature=0
```

Or directly with PEFT:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", device_map="auto")
model = PeftModel.from_pretrained(base, "{ORG}/browser-control-grpo-subgoal")
```

The adapter was trained with the base model in 4-bit NF4 with bf16 compute; loading the base in another precision works but shifts outputs slightly.

## How it was trained

```bash
python -m browser_agent.training.rl --config experiments/configs/grpo_subgoal.yaml --set tasks.path=data/tasks/mock_shop_v2.json
```

Hardware: one NVIDIA L4 (22 GB) on GCP. Files: `adapter_config.json`, `adapter_model.safetensors`, and `selection.json` with the validation record that selected this checkpoint.
