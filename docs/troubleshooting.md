# Troubleshooting

Common problems and how to fix them, grouped by what you were doing. Run every command from the repository root with the virtual environment active (`source .venv/bin/activate`).

If a problem isn't listed, run `pytest -q` first. The suite exercises the browser, the task files, the configs and the reward logic without a GPU, so a failing test usually points at the broken layer.

## Installation and environment

| Symptom | Cause and fix |
| --- | --- |
| `ModuleNotFoundError: No module named 'browser_agent'` (or `pydantic`, `yaml`, ...) | The virtual environment isn't active, or the package isn't installed in it. Run `source .venv/bin/activate`, then `pip install -e ".[dev]"`. |
| `ModuleNotFoundError: No module named 'torch'` (or `transformers`, `peft`) | The model dependencies are an optional extra. Run `pip install -e ".[dev,train]"`. They aren't needed for the scripted policy, the tests or the analysis script. |
| `ERROR: Package 'browser-agent' requires a different Python` | Python 3.10 or newer is required. Check with `python3 --version` and create the venv with a newer interpreter, e.g. `python3.11 -m venv .venv`. |
| `Executable doesn't exist at .../chromium...` | Playwright's browser isn't downloaded. Run `playwright install chromium`. On a fresh Linux machine or CI image, use `playwright install --with-deps chromium` to also install system libraries. |
| `bitsandbytes` fails to install or import on macOS or Windows | Expected: bitsandbytes needs an NVIDIA GPU, and `pyproject.toml` only installs it on Linux. On a Mac the demo runs in bf16 instead (see [demo/README.md](../demo/README.md#how-it-runs-on-a-mac)). For training, use a Linux machine with an NVIDIA GPU. |
| `ConfigError: Environment variable X is not set and has no default` | A config references `${X}` and neither `.env` nor the shell defines it. Run `cp .env.example .env` and fill in the value. |

## Configs and command-line overrides

Every entry point validates its config before doing any work. The rollout and training commands print the problem and exit with status 2 instead of a traceback; the demo prints `config error: ...` and exits.

| Message | Fix |
| --- | --- |
| `Invalid config: env.bogus: unknown key` | A typo in a YAML key or a `--set` override. Every valid key is listed in [configuration.md](configuration.md). |
| `Override 'x' must look like section.key=value` | Overrides need a section and a key, e.g. `--set env.max_steps=15`, not `--set max_steps=15`. |
| `Config file not found: ...` | Paths are relative to the current directory. Run from the repository root, or pass an absolute path. |
| `Circular 'inherits' chain` | Two configs inherit from each other. Each experiment config should inherit `base.yaml` (directly or through one other config). |
| `reward.subgoal_cap must be smaller than reward.success_reward` | Deliberate: a failed episode must never be able to outscore a successful one. Lower `reward.subgoal_cap` or raise `reward.success_reward`. |

## Task files

| Message | Fix |
| --- | --- |
| `duplicate task id '...'` / `subgoal ids must be unique` / `unknown check` | The task file is malformed. The generated files (`mock_shop_v1.json`, `mock_shop_v2.json`) shouldn't be edited by hand: change the generator and regenerate, as described in [data/README.md](../data/README.md#generating-tasks). |
| `test_committed_file_matches_generator` fails | A generated task file and its generator have drifted apart. Regenerate with the command in [data/README.md](../data/README.md). |
| `task ... has no 'demo' for the scripted policy` | The scripted policy only replays tasks that have a `demo`. Use the `hf` policy, or add a demo to the task. |

## Rollouts and the browser

| Symptom | Cause and fix |
| --- | --- |
| Episodes end with `end=invalid_limit` | The model produced `agent.max_consecutive_invalid` (default 3) actions in a row that couldn't be parsed or failed in the browser (missing element id, timeout). This is recorded as a failure, not a crash. Look at the `error` field of each step in `runs/<run_id>/trajectories.jsonl` to see why. |
| Episodes end with `end=max_steps` | The agent didn't call `stop` within `env.max_steps` (default 12). Increase it with `--set env.max_steps=15` if the task really needs more steps. |
| Actions time out on a slow machine | Raise `env.action_timeout_ms` (default 5000) or `env.navigation_timeout_ms` (default 15000). |
| The browser window closes too quickly to follow | Run with `--set env.headless=false env.settle_ms=800`, or use the demo, which pauses between steps. |
| `Playwright Sync API inside the asyncio loop` (in a notebook) | Playwright's sync API can't run inside Jupyter's event loop. Run rollouts from a terminal; the analysis notebook doesn't use the browser. |

## Training (GPU)

| Symptom | Cause and fix |
| --- | --- |
| `CUDA out of memory` | Peak use in our runs was 6.4 GB for SFT and 12.5 GB for RL on a 22 GB L4. On a smaller GPU, lower `training.batch_size` (SFT) or `training.group_size` / `training.tasks_per_update` (RL), and keep `training.gradient_checkpointing: true` and `policy.load_in_4bit: true`. |
| RL logs `groups_with_signal: 0` and `loss: null` for many updates | Every episode in each group got the same reward, so all advantages are zero and the update is skipped. This is expected when the start policy already solves (or always fails) the training tasks. See [results/v2_sft_vs_rl/README.md](../results/v2_sft_vs_rl/README.md#why-demos-cover-only-the-old-catalog) for why the experiment uses SFT on the original catalog only. The subgoal reward (`reward.type=subgoal`) also gives more groups a signal. |
| `init_checkpoint` not found when starting RL | Every RL config starts from `checkpoints/sft`. Train Condition A first, or point `training.init_checkpoint` at an existing adapter. |
| Greedy evaluation gives a slightly different score from the training log | Known: greedy decoding of the 4-bit model isn't bit-for-bit deterministic on the GPU, so a few borderline tasks can flip between runs. Compare conditions with the standalone test evaluations and treat differences of one or two tasks as noise (see the paired tests in [analysis.md](../results/v2_sft_vs_rl/analysis.md)). |
| You want to check the trainer without a GPU | Use the tiny random model described in the README's [RL section](../README.md#rl-conditions-b-c-d). It runs on a CPU in a few minutes and only checks the code path. |

## Google Cloud VM

Quota, zone capacity and SSH problems are covered in [gcp.md](gcp.md#troubleshooting).

## Demo

The demo has its own table of live-presentation problems (missing adapters, a stuck run, a task failing live) in [demo/README.md](../demo/README.md#if-something-goes-wrong).

## Analysis script and notebook

| Symptom | Fix |
| --- | --- |
| `error: missing .../test_results.csv` | Run from a full clone; the script reads `results/v2_sft_vs_rl/`. Pass `--results <dir>` to point it elsewhere. |
| `--plot needs matplotlib` | `pip install matplotlib`. The tables need only the standard library. |
| The notebook can't import `analyze_results` | Start Jupyter from the repository root or from `notebooks/`; the first cell looks for `scripts/` in either place. |
