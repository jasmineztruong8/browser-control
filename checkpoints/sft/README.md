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

# SFT on the original five-product mock shop (Condition A)

LoRA adapter (r=16, alpha=32, on q/k/v/o, 7.4M parameters) for Qwen2.5-3B-Instruct loaded in 4-bit NF4, trained for the browser-control project (COMS E6998, Fall 2026): an RL-trained agent that completes shopping-cart tasks in a self-hosted mock shop through Playwright. Code, tasks, configs and the full write-up are in the project repository, https://github.com/jasmineztruong8/browser-control (`results/v2_sft_vs_rl/`).

## What this adapter is

Supervised fine-tuning on the 296 scripted demonstrations of the original five-product mock shop (`data/tasks/mock_shop_v1.json`, train split), 3 epochs, best epoch by validation success. This is the shared starting point of every RL condition (B, C, D).

Training run id: `20261129-025423-sft`. Config: `experiments/configs/sft.yaml`.

## Results

Success means the final cart exactly matches the task's expected cart. Evaluation is greedy decoding. "v2" is the hardened 18-product shop and its 219-task set; its test split targets 9 product variants never seen as a target in training.

| Split | Success |
| --- | ---: |
| v1 val (16 tasks) | 16/16 |
| v1 test (27 held-out variants) | 27/27 |
| v2 val (33 tasks, hardened shop) | 6/33 |
| v2 test (47 held-out variants, hardened shop) | 19/47 |

All numbers are single runs; greedy decoding of the 4-bit model is not exactly reproducible on GPU, so differences of a task or two are noise.

## How to use

With the project repository checked out and set up:

```bash
python -m browser_agent.rollout --config experiments/configs/sft.yaml \
  --set policy.adapter_path={ORG}/browser-control-sft tasks.path=data/tasks/mock_shop_v2.json tasks.split=test policy.temperature=0
```

Or directly with PEFT:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B-Instruct", device_map="auto")
model = PeftModel.from_pretrained(base, "{ORG}/browser-control-sft")
```

The adapter was trained with the base model in 4-bit NF4 with bf16 compute; loading the base in another precision works but shifts outputs slightly.

## How it was trained

```bash
python -m browser_agent.training.sft --config experiments/configs/sft.yaml
```

Hardware: one NVIDIA L4 (22 GB) on GCP. Files: `adapter_config.json`, `adapter_model.safetensors`, and `selection.json` with the validation record that selected this checkpoint.
