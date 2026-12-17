# browser-control

[![tests](https://github.com/jasmineztruong8/browser-control/actions/workflows/tests.yml/badge.svg)](https://github.com/jasmineztruong8/browser-control/actions/workflows/tests.yml)

COMS E6998-007 Introduction to LLM-Based Generative AI Systems, Columbia University, Fall 2026: final project.

**Team:** Jasmine Truong, Gia Yang, Nicolas Hunt

**Demo video:** https://youtu.be/HolZmMPk2O8

A browser-control agent that completes shopping tasks ("Update my cart so it has 4 of the Bluetooth Speaker (Teal)") by reading a compact view of the page and issuing `click`, `type`, `scroll` and `stop` actions in a real browser. It runs on a self-hosted shopping site modelled on WebArena's Magento store. We study how policy optimization (RLOO vs. GRPO), reward design (binary vs. bounded subgoal rewards) and reasoning prompts (action-only vs. plan-then-act) affect task completion, starting from a supervised fine-tuning (SFT) baseline on Qwen2.5-3B-Instruct.

## Contents

1. [Overview](#overview)
2. [Results at a glance](#results-at-a-glance)
3. [Repository layout](#repository-layout)
4. [Installation](#installation)
5. [Environment setup](#environment-setup)
6. [Quickstart: usage examples](#quickstart-usage-examples)
7. [Reproducing the experiments](#reproducing-the-experiments)
8. [Analysis scripts and notebooks](#analysis-scripts-and-notebooks)
9. [Demo](#demo)
10. [Testing](#testing)
11. [Design notes: error handling and performance](#design-notes-error-handling-and-performance)
12. [Troubleshooting](#troubleshooting)
13. [Limitations](#limitations)
14. [Documentation index](#documentation-index)
15. [References](#references)

## Overview

**Problem.** Many web tasks are short, repetitive, multi-step workflows: find a product, pick the right variant, set a quantity, edit the cart. Small open models can't do them reliably out of the box: the base model in our setup solves 1 of 47 held-out tasks. Imitation learning helps, but demonstrations are expensive and only cover part of what an agent meets. We ask whether reinforcement learning from an automatic success check can close that gap, and which RL design choices matter.

**Research questions.**

1. Starting from the same SFT adapter and the same interaction budget, does RLOO or GRPO improve task success more?
2. Holding GRPO fixed, do bounded, verified subgoal rewards help compared with a binary success reward?
3. Does writing a brief plan before each action help compared with emitting the action alone?

**Experimental conditions** (full details in [docs/proposal.md](docs/proposal.md) and [docs/roadmap.md](docs/roadmap.md)):

| Condition | Method | Reward | Config |
| --- | --- | --- | --- |
| A | SFT on verified scripted demonstrations | | [`sft.yaml`](experiments/configs/sft.yaml) |
| B | SFT → RLOO | binary task success | [`rloo.yaml`](experiments/configs/rloo.yaml) |
| C | SFT → GRPO | binary task success | [`grpo_binary.yaml`](experiments/configs/grpo_binary.yaml) |
| D | SFT → GRPO | binary + bounded subgoal bonuses | [`grpo_subgoal.yaml`](experiments/configs/grpo_subgoal.yaml) |
| Prompt | Plan-then-act vs. action-only, same checkpoint | | [`eval_plan_then_act.yaml`](experiments/configs/eval_plan_then_act.yaml) |

Every RL condition starts from the same SFT checkpoint with the same budget of browser interactions.

The comparison of RL methods follows the TA's feedback on our proposal; see [docs/ta-feedback.md](docs/ta-feedback.md).

**Proposed features and where they live.**

| Proposed | Implemented in | Evaluated in |
| --- | --- | --- |
| Self-hosted shopping site with reliable resets | `src/browser_agent/env/` (mock shop modelled on WebArena's Magento store) | every test and run |
| Compact DOM/accessibility observations | `src/browser_agent/observe.py` | every run |
| Train/val/test task splits with held-out variants | `src/browser_agent/generate_tasks*.py`, `data/tasks/` | [data/README.md](data/README.md) |
| Automatic success and subgoal checks | `src/browser_agent/checks.py`, `rewards.py` | `tests/test_reward_audit.py` |
| SFT baseline (A) | `src/browser_agent/training/sft.py` | [results/v2_sft_vs_rl](results/v2_sft_vs_rl/README.md) |
| RLOO and GRPO (B, C) | `src/browser_agent/training/rl.py`, `advantages.py` | [results/v2_sft_vs_rl](results/v2_sft_vs_rl/README.md) |
| Bounded subgoal reward (D) | `src/browser_agent/rewards.py` | [results/v2_sft_vs_rl](results/v2_sft_vs_rl/README.md) |
| Plan-then-act prompting | `src/browser_agent/prompts/system_plan_then_act.txt` | config provided; results not included in this repository |
| Runnable demo | `demo/run.py` | [results/demo_eval_mac](results/demo_eval_mac/README.md) |
| The self-hosted WebArena shopping site | `src/browser_agent/env/webarena_shop.py`, `scripts/webarena/` | zero-shot pilot, [below](#zero-shot-transfer-to-webarenas-shopping-site) |

## Results at a glance

Held-out test set: 47 tasks whose target product variants never appear as a target in training or validation. Greedy decoding, success = the final cart exactly matches the expected cart. Run on one NVIDIA L4; full setup in [results/v2_sft_vs_rl/README.md](results/v2_sft_vs_rl/README.md).

| Condition | Test success | 95% CI | Groups with reward variance | RL train time |
| --- | ---: | ---: | ---: | ---: |
| Base model, no adapter | 1/47 (2%) | 0–11% | | |
| A. SFT (demos of the original catalog only) | 19/47 (40%) | 28–55% | | 8.6 min (SFT) |
| B. RLOO, binary reward | 27/47 (57%) | 43–70% | 26% | 1.72 h |
| C. GRPO, binary reward | 25/47 (53%) | 39–67% | 26% | 1.72 h |
| D. GRPO, subgoal reward | **29/47 (62%)** | 47–74% | 36% | 1.69 h |

![Validation success during RL](results/v2_sft_vs_rl/figures/val_curves.png)

- **RL from a partial-coverage SFT start works.** RLOO (p = 0.04) and GRPO with subgoal rewards (p = 0.02) significantly beat their SFT start on test (exact McNemar test on paired per-task outcomes).
- **RLOO and GRPO are indistinguishable at this sample size** (p = 0.69). GRPO's validation curve rises earlier, but both plateau at 70%.
- **Subgoal rewards are more sample-efficient.** Partial credit gave 36% of rollout groups a learning signal against 26% for binary rewards, and D reached 58% validation success by update 10, against 42% (C) and 30% (B).
- **On a MacBook Pro** the demo reproduces the result: 28/47 for D and 16/47 for A, at about 0.4 s per step ([results/demo_eval_mac](results/demo_eval_mac/README.md)).

The full tables, per-family breakdown, paired tests and failure analysis are in [results/v2_sft_vs_rl/README.md](results/v2_sft_vs_rl/README.md) and [results/v2_sft_vs_rl/analysis.md](results/v2_sft_vs_rl/analysis.md).

### Zero-shot transfer to WebArena's shopping site

We also ran the trained adapters, with no retraining, on WebArena's own shopping site: "One Stop Market", a real Magento 2 store with about 104,000 products, self-hosted in Docker on the GPU VM. The 30 cart tasks are built from the site's catalog (`data/tasks/webarena_pilot.json`), and success uses the same cart check as on the mock shop.

| Policy | Success (30 tasks) | Add to cart (16) | Update quantity (7) | Remove item (7) |
| --- | ---: | ---: | ---: | ---: |
| Scripted solutions (environment check) | 30/30 | 16/16 | 7/7 | 7/7 |
| Base model | 0/30 | 0/16 | 0/7 | 0/7 |
| A. SFT | 10/30 | 0/16 | 5/7 | 5/7 |
| D. GRPO, subgoal reward | 10/30 | 0/16 | 6/7 | 4/7 |

Greedy decoding on an NVIDIA L4 in 4-bit; on a MacBook the same adapters scored 10/30 (SFT) and 9/30 (RL).

- **Cart editing transfers to a real store**, which the adapters never saw during training.
- **Adding a product fails for every model** (0/16): finding it among about 104,000 products and choosing an option shown as radio buttons rather than the mock shop's dropdown.
- **RL doesn't beat SFT here**, unlike on the mock shop.
- **Scope:** shopping only. WebArena's other sites (forum, GitLab, map, admin panel, wiki) were not evaluated.

To rerun the pilot (about an hour on the VM): `scripts/gcp/vm.sh webarena`, then `scripts/gcp/vm.sh fetch`; see [scripts/webarena/README.md](scripts/webarena/README.md).

## Repository layout

```
src/browser_agent/        shared code used by the experiments and the demo
  types.py                Action / Observation / Trajectory data types + JSONL I/O
  config.py               layered YAML configs with CLI and env-var overrides
  registry.py             name-based registries for swappable components
  env/                    BrowserEnv interface, Playwright implementation, mock shop
  observe.py              DOM -> compact observation
  actions.py              model text -> structured action
  prompts/                editable prompt templates (action_only, plan_then_act)
  policy.py               scripted and Hugging Face policies
  tasks.py, checks.py     task schema and success/subgoal checks
  generate_tasks.py       v1 task generator (5 products) with versioned train/val/test splits
  generate_tasks_v2.py    v2 task generator for the hardened 18-product shop
  rewards.py              binary and subgoal rewards
  rollout.py              episode loop + evaluation CLI
  training/               SFT and RL (RLOO / GRPO) trainers and shared model/tokenization helpers
experiments/configs/      base.yaml + one config per experimental condition
experiments/prompts/      alternative prompt templates (minimal system prompt for the token ablation)
data/                     task files and data documentation
demo/                     live demo (run.py), side-by-side episode replay (replay.py), runbooks for the mock shop and WebArena
results/                  curated metrics, per-task results, figures and analysis
notebooks/                compute pilot and results-analysis notebooks
scripts/                  results analysis, token-ablation runner and report, webarena/ pilot, gcp/ VM management
tests/                    unit, integration (headless browser) and demo smoke tests
docs/                     proposal, architecture, configuration, GCP, troubleshooting
```

How the pieces fit together is described in [docs/architecture.md](docs/architecture.md). The demo, the trainers and the evaluator all use the same episode loop in `rollout.py`, so what is demonstrated is exactly what was evaluated.

## Installation

**Prerequisites:** Python 3.10 or newer and git. Running the model also needs about 6 GB of disk for the downloaded Qwen2.5-3B-Instruct weights.

```bash
git clone https://github.com/jasmineztruong8/browser-control.git
cd browser-control
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core package + tests (no GPU needed)
playwright install chromium        # headless browser used by the environment
cp .env.example .env               # placeholder settings; edit for your machine
```

To train, evaluate a model or run the demo, also install the model dependencies (PyTorch, transformers, PEFT, TRL; bitsandbytes on Linux):

```bash
pip install -e ".[dev,train]"
```

Check the install (about 2 minutes, no GPU):

```bash
pytest -q          # expect: all tests pass
```

## Environment setup

### What runs where

| Task | Hardware | Install | Approximate cost |
| --- | --- | --- | --- |
| Tests, scripted rollouts, task generation, analysis | any laptop (macOS, Linux, Windows) | `.[dev]` | free |
| Demo and test-set evaluation | Apple-silicon Mac (16 GB+) or NVIDIA GPU | `.[dev,train]` + adapters | free locally |
| SFT (Condition A) | NVIDIA GPU, 8 GB+ (we used an L4) | `.[dev,train]` | ~10 min on an L4 |
| Each RL condition (B, C, D) | NVIDIA GPU, 16 GB+ (we used an L4, 22 GB) | `.[dev,train]` | ~1.7 h on an L4 |

The GPU VM used for every reported run is created and managed by `scripts/gcp/vm.sh`; see [docs/gcp.md](docs/gcp.md) for the one-time project and GPU-quota setup. A `g2-standard-8` with one L4 costs roughly $0.70–0.90 per hour while running, so the whole experiment (A plus three RL conditions, about 6 GPU hours) costs a few dollars. No paid API is used.

### Settings (`.env`)

Configs can reference environment variables as `${NAME}` or `${NAME:-default}`. `.env.example` lists them with placeholders; copy it to `.env` (which is git-ignored) and edit:

| Variable | Default | Purpose |
| --- | --- | --- |
| `WEBARENA_SHOPPING_URL` | `http://localhost:7770` | URL of a self-hosted WebArena shopping site, for a WebArena environment. Not needed for the built-in shop |
| `HF_TOKEN` | empty | Hugging Face token; only needed for gated models or private adapters. Never commit it |
| `RUNS_DIR` | `runs` | where rollout and training logs are written |
| `CHECKPOINT_DIR` | `checkpoints` | where trained adapters are written |
| `HF_HOME` | Hugging Face default | model cache location, e.g. a larger disk on the VM |

### Configuration

Every run is driven by a YAML config in `experiments/configs/`. Each one inherits `base.yaml` and lists only what it changes, and any key can be overridden from the command line with `--set section.key=value`. Unknown keys are rejected, so typos fail loudly. Every key, its default and its meaning are in [docs/configuration.md](docs/configuration.md).

### Trained adapters

The two LoRA adapters the demo and the reported results use are included in the repository, about 28 MB each:

| Folder | Adapter | Test success (47 tasks) |
| --- | --- | ---: |
| [`checkpoints/sft/`](checkpoints/sft/README.md) | Condition A: SFT on the original catalog (run `20261129-025423-sft`) | 19/47 |
| [`checkpoints/grpo_subgoal/`](checkpoints/grpo_subgoal/README.md) | Condition D: GRPO + subgoal reward (run `20261129-210847-grpo_subgoal_v2`) | 29/47 |

Each folder holds `adapter_config.json`, `adapter_model.safetensors`, a model card and `selection.json`, the validation record that selected the checkpoint. They are the default adapter paths of the demo and of `sft.yaml`/`grpo_subgoal.yaml`, so the demo runs right after cloning. The base model (Qwen2.5-3B-Instruct) downloads from Hugging Face on first use.

Retraining Condition A or D writes to these same folders and overwrites the committed adapters. Don't commit retrained adapters over them; give a retraining run another name with `--set run.name=<name>` to keep both.

## Quickstart: usage examples

**1. Run the scripted policy on the local mock shop.** No GPU, no model and no WebArena needed:

```bash
python -m browser_agent.rollout --set tasks.split=val
```

Expected output (abridged):

```
OK   add_bottle_1l_1              reward=1.00 steps=5 end=stop
OK   update_mug_2                 reward=1.00 steps=4 end=stop
{
  "episodes": 2,
  "success_rate": 1.0,
  "mean_reward": 1.0,
  "mean_steps": 4.5,
  "invalid_action_rate": 0.0,
  ...
}
Saved run to runs/<run_id>
```

Each run writes `runs/<run_id>/` with the resolved `config.yaml`, every step in `trajectories.jsonl` and the metrics in `summary.json`.

**2. Override any config key, or watch it in a browser window:**

```bash
python -m browser_agent.rollout                                              # train split, defaults from base.yaml
python -m browser_agent.rollout --set env.headless=false env.settle_ms=800   # watch it in a browser
python -m browser_agent.rollout --set tasks.path=data/tasks/mock_shop_v2.json tasks.split=test tasks.limit=5
```

**3. Evaluate a trained adapter on the held-out test tasks** (needs `.[train]` and an adapter):

```bash
python -m browser_agent.rollout --config experiments/configs/rloo.yaml \
  --set tasks.path=data/tasks/mock_shop_v2.json tasks.split=test \
        policy.adapter_path=checkpoints/grpo_subgoal policy.temperature=0
```

**4. Regenerate the task sets** (deterministic; a test checks the committed files match):

```bash
python -m browser_agent.generate_tasks    --out data/tasks/mock_shop_v1.json
python -m browser_agent.generate_tasks_v2 --out data/tasks/mock_shop_v2.json
```

**5. Rebuild the result tables and figures** from the committed results (no GPU):

```bash
python scripts/analyze_results.py
```

## Reproducing the experiments

The reported runs are in [results/v2_sft_vs_rl/](results/v2_sft_vs_rl/README.md). Each condition's folder holds the exact resolved `config.yaml` it ran with, its `metrics.jsonl` learning curve and its `summary.json`, so every number can be traced to a run.

**What's fixed across conditions:** model `Qwen/Qwen2.5-3B-Instruct` in 4-bit NF4 with bf16 compute, LoRA r=16 on q/k/v/o, action-only prompt ([`prompts/`](src/browser_agent/prompts/)), `run.seed: 0`, `env.max_steps: 12`, one NVIDIA L4. The task splits are versioned in the task files and the test variants are fixed regardless of seed ([data/README.md](data/README.md)).

### Condition A: SFT baseline

On the GPU machine (e.g. the GCP VM, see [docs/gcp.md](docs/gcp.md)):

```bash
python -m browser_agent.training.sft --config experiments/configs/sft.yaml
```

This replays the scripted demos on the `train` and `val` tasks of `mock_shop_v1.json`, and trains a LoRA adapter on every demo step, with the loss on the action tokens only. After each epoch it runs the `val` tasks greedily in the browser. It keeps the epoch with the highest validation success and copies it to `checkpoints/sft`, the checkpoint every RL config starts from. Epoch 0 in the logs is the untrained base model, for reference. With the default settings (3 epochs, about 300 examples) it takes a few minutes on an L4. Logs go to `runs/<run_id>/`: `metrics.jsonl`, `val_epoch<k>.jsonl` and `summary.json`.

The demonstrations deliberately cover only the original five-product catalog (`mock_shop_v1.json`), while RL and evaluation use the harder 18-product task set (`mock_shop_v2.json`). Demonstrations covering everything leave RL nothing to learn; [results/v2_sft_vs_rl/README.md](results/v2_sft_vs_rl/README.md#why-demos-cover-only-the-old-catalog) explains this choice.

### RL conditions B, C, D

Each RL condition starts from the SFT adapter (`training.init_checkpoint: checkpoints/sft`) and trains under the same browser-step budget (`training.max_env_interactions`, 5000 in `rloo.yaml`, inherited by the GRPO configs). The reported runs train on the v2 task set:

```bash
for c in rloo grpo_binary grpo_subgoal; do       # B: RLOO, C: GRPO binary, D: GRPO subgoal
  python -m browser_agent.training.rl --config experiments/configs/$c.yaml \
    --set tasks.path=data/tasks/mock_shop_v2.json
done
```

The three runs share one loop: per update it samples `training.tasks_per_update` tasks, runs `training.group_size` episodes of each with sampling on, turns each group's rewards into advantages (leave-one-out baseline for RLOO, group mean and std for GRPO; see `src/browser_agent/training/advantages.py`), and takes one policy-gradient step on every step of those episodes. Greedy validation episodes run at the start, every `training.eval_every` updates and at the end. The adapter with the best validation success is copied to `checkpoints/<run.name>` (`checkpoints/rloo`, `checkpoints/grpo_binary`, `checkpoints/grpo_subgoal`). Logs go to `runs/<run_id>/`: `metrics.jsonl` (one line per update and per validation, i.e. the learning curve), `rollouts.jsonl` (every training episode), `val_update<k>.jsonl` and `summary.json`. A 5,000-interaction condition took about 1.7 hours on an L4.

### Test evaluation

Evaluate any adapter on the 47 held-out test tasks with the normal rollout command:

```bash
python -m browser_agent.rollout --config experiments/configs/rloo.yaml \
  --set tasks.path=data/tasks/mock_shop_v2.json tasks.split=test \
        policy.adapter_path=checkpoints/<condition> policy.temperature=0
```

For the reasoning-prompt comparison, run the same evaluation with `--config experiments/configs/eval_plan_then_act.yaml` and the same adapter.

### Prompt-token ablation

On the v2 shop the prompt is about 560 tokens per step: element list 36%, system prompt 25%, page text 20% (mostly the element labels again), URL 6% (the full path of the repo on the machine). Each variant below shortens one part. `scripts/token_ablation.sh` trains an SFT adapter per variant and seed (the `sft_v1` setup of `results/v2_sft_vs_rl`) and evaluates it on the 47 v2 test tasks with the same prompt, about 15 minutes per run on an L4:

| Variant | Override |
| --- | --- |
| `baseline` | none |
| `relative_url` | `observation.relative_url=true` |
| `dedupe_text` | `observation.dedupe_page_text=true` |
| `text_300` | `observation.max_page_text_chars=300` |
| `no_text` | `observation.include_page_text=false` |
| `minimal_system` | `prompt.template_dir=experiments/prompts/minimal` |
| `history_1` | `agent.history_length=1` |
| `combined` | `relative_url` + `dedupe_text` + `minimal_system` |

```bash
bash scripts/token_ablation.sh                                     # on the GPU VM, in tmux
python scripts/token_ablation_report.py runs/gcp                   # here, after scripts/gcp/vm.sh fetch
```

To measure what the shorter prompt buys in training speed, run a short GRPO run (condition D, 1,000 interactions, about 25 minutes each) from the `baseline` and `combined` SFT adapters, with nothing else on the GPU:

```bash
bash scripts/token_ablation.sh throughput                          # on the GPU VM, after the SFT sweep
```

The report writes `results/token_ablation/summary.md` (test success, prompt tokens per step, SFT tokens per example, step latency and SFT time per variant, with the change against the baseline) and `results.csv` (one row per run). With throughput runs present it adds a table of browser interactions per GPU hour, split into generation, browser and gradient-update seconds per step, and `throughput.csv`. Run summaries now include `mean_prompt_tokens` and `mean_completion_tokens`.

**Results** ([results/token_ablation/](results/token_ablation/README.md), full tables in [summary.md](results/token_ablation/summary.md)): the `combined` variant reads 28% fewer prompt tokens per step and solved 65% of test tasks against 59% for the full prompt (mean of two seeds). In RL it trains 26% faster per sequence but gives only about 9% more interactions per GPU hour, because generating the short action dominates each step. The full prompt alone moved 5 tasks between seeds, so gaps under about 5 tasks between variants are noise.

To publish the runs behind the report (configs, metrics, demos and every test trajectory) to an existing Hugging Face dataset, after `hf auth login`:

```bash
bash scripts/hf_upload_results.sh <user>/<dataset>                 # DRY_RUN=1 lists the files first
```

### Checking the trainers without a GPU

To exercise the RL trainer end to end on a CPU, point it at a tiny test model (random weights, so the numbers mean nothing; this only checks the code path):

```bash
python -m browser_agent.training.rl --config experiments/configs/rloo.yaml --set \
  policy.model_name=trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 policy.load_in_4bit=false \
  policy.compute_dtype=float32 policy.device_map=cpu policy.max_new_tokens=16 \
  training.init_checkpoint=null training.max_env_interactions=40 training.group_size=2 \
  training.tasks_per_update=1 training.eval_every=1 tasks.limit=3
```

### Reproduction limits

- **One seed per condition.** Differences of one or two tasks between conditions are within noise; the paired tests in [analysis.md](results/v2_sft_vs_rl/analysis.md) quantify this.
- **Greedy decoding of the 4-bit model is not bit-for-bit deterministic on the GPU**, so a rerun can flip a few borderline tasks. The standalone validation of the SFT adapter scored 6/33 where the training log scored 9/33.
- **Hardware matters slightly.** On a Mac, without 4-bit kernels, the same adapters score 28/47 and 16/47 instead of 29/47 and 19/47 ([results/demo_eval_mac](results/demo_eval_mac/README.md)).

## Analysis scripts and notebooks

| File | What it does | Needs |
| --- | --- | --- |
| [`scripts/analyze_results.py`](scripts/analyze_results.py) | Rebuilds every result table from the committed `results/v2_sft_vs_rl/` files, adds 95% Wilson intervals and exact McNemar tests, and with `--plot` writes the figures | standard library; matplotlib for `--plot` |
| [`notebooks/results_analysis.ipynb`](notebooks/results_analysis.ipynb) | The same analysis as a notebook, with outputs saved | `pip install matplotlib jupyter` |
| [`scripts/token_ablation_report.py`](scripts/token_ablation_report.py) | Summarizes the prompt-token ablation runs: test success, prompt tokens per step, latency and training throughput per variant | standard library |
| [`notebooks/compute_pilot.ipynb`](notebooks/compute_pilot.ipynb) | Measures memory, SFT step time, rollout and RL-update time and adapter save/reload on a GPU, and turns them into GPU hours per budget | GPU (Colab or the GCP VM) |

```bash
python scripts/analyze_results.py                                   # print the report
python scripts/analyze_results.py --out results/v2_sft_vs_rl/analysis.md --plot results/v2_sft_vs_rl/figures
```

`tests/test_analysis.py` checks that the script reproduces the published numbers, so the tables in the README, the results folder and the report can't drift apart.

**Compute pilot.** The pilot checks that the model trains on a cloud GPU and measures the cost of each stage before the main runs; results are in [results/compute_pilot/](results/compute_pilot/README.md). You can run it in two places:

- **Google Cloud:** `scripts/gcp/vm.sh create`, then `setup`, then `pilot`. See [docs/gcp.md](docs/gcp.md) for the one-time project and GPU quota setup. The same VM is used for training.
- **Colab:** *File → Open notebook → GitHub*, paste this repo's URL, select a GPU runtime and choose *Run all*.

## Demo

Watch the trained agent shop in a visible browser ([recorded demo video](https://youtu.be/HolZmMPk2O8)). The demo gives the agent a plain-English instruction, runs the SFT adapter and then the RL adapter on it, and prints ✅ or ❌ from the same automatic check used in evaluation. It runs on a CUDA GPU or an Apple-silicon Mac, and needs `pip install -e ".[dev,train]"`; the adapters are already in `checkpoints/`.

```bash
python demo/run.py --check     # warm-up: loads the model, runs one task headless, ends with ✅
python demo/run.py --compare   # menu of held-out tasks; each runs with SFT, then RL
python demo/run.py --eval      # success rate and timing over all 47 test tasks
python demo/run.py --list      # list the test tasks (no model needed)
python demo/run.py --instruction "Add two blue Ceramic Travel Mugs to the cart"
python demo/run.py --compare --step --with-base   # paced by hand: base model, then SFT, then RL
```

`demo/replay.py` plays back recorded test episodes of several agents side by side, with the tokens each step read, and needs no model or GPU (see [demo/README.md](demo/README.md#side-by-side-replay-decisions-and-tokens-per-step)).

[demo/README.md](demo/README.md) is the full step-by-step guide: setting up a Mac, checking the demo, the presentation runbook, sample tasks with expected output, and what to do if something goes wrong.

**On WebArena's shopping site:** `python demo/run.py --webarena --compare` runs the same adapters on the real store, which stays on the GPU VM and is forwarded to the laptop with `scripts/gcp/vm.sh tunnel`. It needs the VM running; [demo/WEBARENA.md](demo/WEBARENA.md) has the setup, the task menu and recorded replays.

## Testing

```bash
pytest -q                    # everything (about 2 minutes)
pytest -q -m "not browser"   # unit tests only, no browser (seconds)
ruff check src tests scripts demo
```

| Kind | Files | What they cover |
| --- | --- | --- |
| Unit | `test_actions.py`, `test_config.py`, `test_types.py`, `test_tasks_and_rewards.py`, `test_sft_data.py`, `test_rl_training.py`, `test_analysis.py`, most of `test_token_options.py` | action parsing and rejection of malformed output, config validation and overrides, JSONL round trips, reward invariants, SFT example building, RLOO/GRPO advantages and credit assignment, token-saving observation options and the ablation report, the analysis statistics |
| Integration (headless Chromium, marked `browser`) | `test_rollout_smoke.py`, `test_cli.py`, `test_generate_tasks.py`, `test_generate_tasks_v2.py`, `test_reward_audit.py` | full episodes against the shop, the CLI writing a run directory, every generated demonstration succeeding in the browser, degenerate policies (stopping immediately, repeating invalid or useless actions, picking the wrong variant) earning no reward |
| Demo smoke | `test_demo_smoke.py`, `test_demo_replay.py` | the demo's task list, its showcase tasks being held-out test tasks, clear errors for a missing adapter or unknown task, and the replay rebuilding a recorded episode in the browser |

Tests that need the model libraries skip themselves when `.[train]` isn't installed. GitHub Actions ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)) runs lint and the full suite on every push and pull request.

## Design notes: error handling and performance

### Error handling

- **Bad model output never crashes an episode.** Unparseable text, disallowed actions, missing element ids and browser timeouts are recorded as step errors and shown to the model on the next step. After `agent.max_consecutive_invalid` errors in a row, the episode ends as `invalid_limit`. `env.max_steps` bounds every episode.
- **Configs and task files fail fast with clear messages.** Unknown config keys, malformed overrides, missing environment variables, circular inheritance, duplicate task ids, unknown checks and subgoal caps that could let a failure outscore a success are all rejected at load time. The CLIs print the problem and exit with status 2 instead of a traceback.
- **Rewards read site state, not model claims.** A `stop "done"` with the wrong product, option or quantity in the cart still fails, and extra items fail `cart_exact`. `tests/test_reward_audit.py` checks that degenerate policies earn nothing.
- **The demo checks its inputs before loading the model**, reports missing adapters or unknown tasks in plain language, and stops cleanly on Ctrl-C.

### Performance and resource efficiency

- **4-bit NF4 quantization + LoRA.** The 3B model trains with 7.4M trainable parameters; peak GPU memory was 6.4 GB for SFT and 12.5 GB for RL on a 22 GB L4, and each adapter is about 28 MB.
- **Compact observations.** `observe.py` keeps only actionable elements (up to 60), short labels, form errors and 600 characters of page text, and the prompt keeps 3 steps of history. Prompts average about 330 to 350 tokens on the original five-product shop and about 560 on the hardened v2 shop.
- **Shorter prompts, measured.** Optional observation settings (`observation.relative_url`, `observation.dedupe_page_text`, a minimal system prompt, shorter history) cut prompt tokens; the [prompt-token ablation](#prompt-token-ablation) measures their effect on success and throughput. Run summaries record prompt and completion tokens per step.
- **Loss on action tokens only.** SFT and RL mask the prompt, so compute goes to the model's own output.
- **No wasted updates.** Rollout groups whose episodes all got the same reward have zero advantage; they contribute no sequences and the backward pass is skipped. The subgoal reward raises the share of groups that carry signal from 26% to 36%.
- **Measured before scaling.** The [compute pilot](results/compute_pilot/README.md) measured about 2,500 interactions per GPU hour before the main runs; the runs achieved about 2,950. Gradient checkpointing is on by default.
- **One base model, two adapters in the demo.** `--compare` loads the base model once and switches between the SFT and RL adapters, at about 0.4 s per step on a MacBook.

## Troubleshooting

The most common problems:

| Problem | Fix |
| --- | --- |
| `ModuleNotFoundError` | Activate the environment (`source .venv/bin/activate`) and `pip install -e ".[dev]"`; add `,train` for model code |
| `Executable doesn't exist` (Chromium) | `playwright install chromium` (`--with-deps` on a fresh Linux machine) |
| `Invalid config: ... unknown key` | A typo in a config or `--set` override; valid keys are in [docs/configuration.md](docs/configuration.md) |
| `bitsandbytes` fails on a Mac | Expected; it needs an NVIDIA GPU. The demo runs in bf16 on a Mac instead |
| CUDA out of memory | Lower `training.batch_size` or `training.group_size`; keep 4-bit and gradient checkpointing on |
| RL logs `groups_with_signal: 0` | The policy gets the same reward on every sample; see [why demos cover only the old catalog](results/v2_sft_vs_rl/README.md#why-demos-cover-only-the-old-catalog) |

The full guide, covering installation, configs, task files, rollouts, training, the GCP VM, the demo and the analysis script, is in [docs/troubleshooting.md](docs/troubleshooting.md).

## Limitations

- **Training on a mock store.** All training and the main comparison ran on a self-hosted mock of WebArena's Magento shopping site (18 products, distractor controls, out-of-stock variants). On WebArena's real store the adapters transferred to cart editing (10/30) but could not add products (0/16), and WebArena's other sites were not evaluated.
- **Small test set and one seed.** 47 test tasks and one seed per condition: large effects (SFT → RL) are significant, but differences between RL methods are not.
- **`swap_item` was never solved.** It has two test instances and the longest episodes.
- **No KL penalty.** Binary-reward RL slightly regressed `add_to_cart` tasks that SFT already handled; `training.kl_coef` supports a penalty but was set to 0 in these runs.

## Documentation index

| Document | Contents |
| --- | --- |
| [docs/proposal.md](docs/proposal.md) | The approved final project proposal |
| [docs/ta-feedback.md](docs/ta-feedback.md) | TA feedback from the proposal discussion and how the project addresses it |
| [docs/project-deliverables.md](docs/project-deliverables.md) | Course specification with the grading breakdown, deadlines and rubrics |
| [docs/roadmap.md](docs/roadmap.md) | Schedule, workstreams and experiment plan |
| [docs/architecture.md](docs/architecture.md) | How the components fit together, key design decisions, how to add a component |
| [docs/configuration.md](docs/configuration.md) | Every config key, its default and how to override it |
| [docs/gcp.md](docs/gcp.md) | Setting up the Google Cloud project and running the GPU VM |
| [docs/troubleshooting.md](docs/troubleshooting.md) | Problems and fixes, by activity |
| [demo/WEBARENA.md](demo/WEBARENA.md) | Running the demo on WebArena's shopping site, with replays |
| [scripts/webarena/README.md](scripts/webarena/README.md) | The WebArena shopping pilot: environment, task builder and VM runner |
| [docs/webarena-gcp-feasibility.md](docs/webarena-gcp-feasibility.md) | Feasibility plan for hosting WebArena's shopping site on the GPU VM |
| [data/README.md](data/README.md) | Task file format, task generation, splits and demonstrations |
| [demo/README.md](demo/README.md) | Step-by-step demo setup and presentation runbook |
| [results/README.md](results/README.md) | Index of the curated results |

## References

1. Zhou et al. *WebArena: A Realistic Web Environment for Building Autonomous Agents.* ICLR 2024.
2. Wei et al. *WebAgent-R1: Training Web Agents via End-to-End Multi-Turn Reinforcement Learning.* EMNLP 2025.
3. Qi et al. *WebRL: Training LLM Web Agents via Self-Evolving Online Curriculum Reinforcement Learning.* ICLR 2025.
4. Ahmadian et al. *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs.* 2024.
5. Shao et al. *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* 2024.
6. Qwen Team. *Qwen2.5 Technical Report.* 2024.
7. Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* ICLR 2022.
8. Dettmers et al. *QLoRA: Efficient Finetuning of Quantized LLMs.* NeurIPS 2023.

Built with [Playwright](https://playwright.dev/python/), [Hugging Face Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [TRL](https://github.com/huggingface/trl).
