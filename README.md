# browser-control

COMS6998 Intro to DL and LLM Based GenAI Systems Final Semester Project

A browser-control agent for a self-hosted WebArena shopping site. We study how policy optimization (RLOO vs. GRPO), reward design (binary vs. bounded subgoal rewards) and reasoning prompts (action-only vs. plan-then-act) affect task completion, starting from a supervised fine-tuning (SFT) baseline on Qwen2.5-3B-Instruct.

Team: Jasmine Truong, Gia Yang, Nicolas Hunt

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # core package + tests
playwright install chromium        # headless browser
cp .env.example .env               # then edit values for your machine
```

To train (on a machine with an NVIDIA GPU, such as the GCP VM) or to run the [demo](demo/README.md) (also works on an Apple-silicon Mac), also install the model dependencies:

```bash
pip install -e ".[dev,train]"
```

## Quickstart

Run the scripted policy on the local mock shop. This needs no GPU and no WebArena:

```bash
python -m browser_agent.rollout                              # train split, defaults from base.yaml
python -m browser_agent.rollout --set tasks.split=val        # override any config key
python -m browser_agent.rollout --set env.headless=false env.settle_ms=800   # watch it in a browser
```

Each run writes `runs/<run_id>/` with the resolved `config.yaml`, `trajectories.jsonl` and `summary.json`.

Run the tests:

```bash
pytest -q
ruff check src tests
```

## SFT baseline (Condition A)

On the GPU machine (e.g. the GCP VM, see [docs/gcp.md](docs/gcp.md)):

```bash
python -m browser_agent.training.sft --config experiments/configs/sft.yaml
```

This replays the scripted demos on the `train` and `val` tasks of `mock_shop_v1.json`, and trains a LoRA adapter on every demo step, with the loss on the action tokens only. After each epoch it runs the `val` tasks greedily in the browser. It keeps the epoch with the highest validation success and copies it to `checkpoints/sft`, the checkpoint every RL config starts from. Epoch 0 in the logs is the untrained base model, for reference. With the default settings (3 epochs, about 300 examples) it takes a few minutes on an L4. Logs go to `runs/<run_id>/`: `metrics.jsonl`, `val_epoch<k>.jsonl` and `summary.json`.

Evaluate the adapter on held-out tasks with the normal rollout command:

```bash
python -m browser_agent.rollout --config experiments/configs/sft.yaml --set policy.adapter_path=checkpoints/sft tasks.split=test
```

## RL conditions (B, C, D)

Each RL condition starts from the SFT adapter (`training.init_checkpoint: checkpoints/sft`) and trains under the same browser-step budget (`training.max_env_interactions`, 5000 in `rloo.yaml`, inherited by the GRPO configs). On the GPU machine:

```bash
python -m browser_agent.training.rl --config experiments/configs/rloo.yaml          # B: RLOO, binary reward
python -m browser_agent.training.rl --config experiments/configs/grpo_binary.yaml   # C: GRPO, binary reward
python -m browser_agent.training.rl --config experiments/configs/grpo_subgoal.yaml  # D: GRPO, subgoal reward
```

The three runs share one loop: per update it samples `training.tasks_per_update` tasks, runs `training.group_size` episodes of each with sampling on, turns each group's rewards into advantages (leave-one-out baseline for RLOO, group mean and std for GRPO; see `src/browser_agent/training/advantages.py`), and takes one policy-gradient step on every step of those episodes. Greedy validation episodes run at the start, every `training.eval_every` updates and at the end. The adapter with the best validation success is copied to `checkpoints/<run.name>` (`checkpoints/rloo`, `checkpoints/grpo_binary`, `checkpoints/grpo_subgoal`). Logs go to `runs/<run_id>/`: `metrics.jsonl` (one line per update and per validation, i.e. the learning curve), `rollouts.jsonl` (every training episode), `val_update<k>.jsonl` and `summary.json`. At the pilot's ~2,500 interactions per GPU hour, a 5000-interaction condition takes about two hours on an L4.

Evaluate any condition on the held-out tasks with the normal rollout command:

```bash
python -m browser_agent.rollout --config experiments/configs/rloo.yaml --set policy.adapter_path=checkpoints/rloo policy.temperature=0 tasks.split=test
```

To exercise the trainer without a GPU, point it at a tiny test model (random weights, so the numbers mean nothing; this only checks the code path):

```bash
python -m browser_agent.training.rl --config experiments/configs/rloo.yaml --set \
  policy.model_name=trl-internal-testing/tiny-Qwen2ForCausalLM-2.5 policy.load_in_4bit=false \
  policy.compute_dtype=float32 policy.device_map=cpu policy.max_new_tokens=16 \
  training.init_checkpoint=null training.max_env_interactions=40 training.group_size=2 \
  training.tasks_per_update=1 training.eval_every=1 tasks.limit=3
## Demo

Watch the trained agent shop in a visible browser. This runs on a CUDA GPU or an Apple-silicon Mac, and needs `pip install -e ".[train]"` and the adapters in `checkpoints/`. See [demo/README.md](demo/README.md).

```bash
python demo/run.py --compare   # the SFT adapter, then the RL adapter, on held-out tasks
python demo/run.py --eval      # success rate and timing over all 47 test tasks
```

## Token-optimization ablation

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

To publish the runs behind the report (configs, metrics, demos and every test trajectory) to an existing Hugging Face dataset, after `hf auth login`:

```bash
bash scripts/hf_upload_results.sh <user>/<dataset>                 # DRY_RUN=1 lists the files first
```

## Compute pilot

[`notebooks/compute_pilot.ipynb`](notebooks/compute_pilot.ipynb) checks that the model trains on a Colab GPU and measures the cost of each stage: memory, SFT step time, rollout and RL-update time, and an adapter save/reload. It ends with RL interactions per GPU hour and the GPU hours for a given budget. Results are written to `runs/<timestamp>-pilot/`. You can run it in two places:

- **Google Cloud:** `scripts/gcp/vm.sh create`, then `setup`, then `pilot`. See [docs/gcp.md](docs/gcp.md) for the one-time project and GPU quota setup. The same VM is used for training.
- **Colab:** *File → Open notebook → GitHub*, paste this repo's URL, select a GPU runtime and choose *Run all*.

## Repository layout

```
src/browser_agent/      shared code used by experiments and the demo
  types.py              Action / Observation / Trajectory data types + JSONL I/O
  config.py             layered YAML configs with CLI and env-var overrides
  registry.py           name-based registries for swappable components
  env/                  BrowserEnv interface, Playwright implementation, mock shop
  observe.py            DOM -> compact observation
  actions.py            model text -> structured action
  prompts/              editable prompt templates (action_only, plan_then_act)
  policy.py             scripted and Hugging Face policies
  tasks.py, checks.py   task schema and success/subgoal checks
  generate_tasks.py     mock-shop task generator with versioned train/val/test splits
  rewards.py            binary and subgoal rewards
  rollout.py            episode loop + CLI
  training/             SFT and RL (RLOO / GRPO) trainers and shared model/tokenization helpers
experiments/configs/    base.yaml + one config per experimental condition
data/                   task files and data documentation
demo/                   runnable demo
results/                curated metrics and figures for the report
notebooks/              notebooks (compute pilot), runnable on Colab or a GCP VM
scripts/gcp/            create and manage the team's GPU VM on Google Cloud
tests/                  unit, integration and browser smoke tests
docs/                   project documentation
```

## Docs

- [Project proposal](docs/proposal.md): the approved final project proposal
- [Project deliverables](docs/project-deliverables.md): course specs with the grading breakdown, deadlines and rubrics
- [Roadmap](docs/roadmap.md): schedule, team responsibilities and experiment plan
- [Architecture](docs/architecture.md): how the components fit together and who owns each
- [Configuration](docs/configuration.md): every config key, its default and how to override it
- [Google Cloud](docs/gcp.md): setting up the project and running the GPU VM
- [Data](data/README.md): task file format and how to generate demonstrations
