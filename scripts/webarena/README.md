# WebArena shopping pilot

A one-day check that the agent runs on WebArena's real shopping site (Magento 2, "One Stop Market", about 104,000 products) instead of the mock shop, on the team's GCP VM.

**Demo:** [demo/WEBARENA.md](../../demo/WEBARENA.md) shows the agent live on this site from a laptop (through an SSH tunnel to the VM), plus side-by-side replays.

## On the GCP VM

```bash
scripts/gcp/vm.sh create && scripts/gcp/vm.sh setup   # as in docs/gcp.md
scripts/gcp/vm.sh webarena                            # runs scripts/webarena/run_pilot.sh in tmux
scripts/gcp/vm.sh webarena-logs                       # follow it
scripts/gcp/vm.sh fetch                               # copies runs/ (report and clips) to runs/gcp/
```

`run_pilot.sh` takes these settings after `webarena`, e.g. `scripts/gcp/vm.sh webarena N_ADD=8 RUNS="rl_trimmed"`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `N_ADD`, `N_UPDATE`, `N_REMOVE` | 16, 7, 7 | Tasks per family |
| `RUNS` | `base_full sft_full rl_full sft_trimmed rl_trimmed` | Policy runs after the scripted check |
| `SHOWCASE_TASKS` | 4 | Clips recorded with product images loaded |

Results go to `runs/webarena_pilot/<timestamp>/`: `summary.md`, `results.csv`, `machine.md`, one run folder per policy (config, trajectories, summary) and `videos_<run>/<task>.webm`.

## Pieces

| File | What it does |
| --- | --- |
| `start_shop.sh` | Pulls and starts the WebArena-Verified shopping image (`am1n3e/webarena-verified-shopping`, 5.4 GB download, 19.5 GB unpacked) on port 7770 |
| `make_pilot_tasks.py` | Picks in-stock products with one radio option (e.g. Color) from the site's database, keeps those a short search query finds within the observation, and writes add/update/remove cart tasks with scripted demos |
| `pilot_report.py` | Success with 95% intervals, per family, steps, invalid actions, model and browser seconds per step, reset time, prompt tokens and element counts per run |
| `src/browser_agent/env/webarena_shop.py` | The environment. Each episode is a fresh guest session (an empty cart), any starting cart is added through the product pages, and the cart is read from Magento's `customer/section/load` endpoint |
| `experiments/configs/webarena_pilot*.yaml` | Full observation, and a trimmed one without the header menu, footer and gallery |

Locally, with Docker: `bash scripts/webarena/start_shop.sh`, then `python scripts/webarena/make_pilot_tasks.py --container webarena-shopping` and `python -m browser_agent.rollout --config experiments/configs/webarena_pilot.yaml`.
