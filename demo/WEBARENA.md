# WebArena demo: the agent on a real shopping website

The mock-shop demo (`demo/README.md`) shows the agent on our own 18-product shop. This one shows the same adapters, with no extra training, on **WebArena's shopping site**: "One Stop Market", a real Magento 2 store with about 104,000 products, a real layout and real search. The site runs in Docker on the team's GPU VM; an SSH tunnel makes it appear on your laptop at `http://localhost:7770`, so the agent's browser window and your own browser both open it there.

What it shows and what it doesn't: this is transfer to an **unseen website in the same domain** (online shopping). WebArena also has a forum, GitLab, a map and an admin panel; the agent was only trained on cart tasks, so those aren't part of this demo.

There are two ways to show it:

| | Needs | Time to start |
| --- | --- | --- |
| **A. Replays** (no model, no VM) | a browser | instant |
| **B. Live** (the agent shops on WebArena in a visible browser) | the VM running, the laptop's Python env with `.[train]` | about 10 min, mostly loading the model |

Have A open as the backup while you do B.

## A. Replays: base, SFT and RL side by side

Recorded test episodes from the pilot on the VM, replayed on the real site with a cursor moving to each element the agent picks, the action it typed, and the tokens it read:

```bash
open demo/out/webarena_v2/wa_update_19.html   # space = play/pause, arrow keys = step
```

Every replay is also an `.mp4` (1920×1080) next to the `.html`. `demo/out/` isn't in git: these were made on 2026-12-15; to remake them, see [Remaking the replays](#remaking-the-replays).

| Replay | Task | Base | SFT | RL |
| --- | --- | :---: | :---: | :---: |
| `wa_update_19` | Change the quantity of a product in the cart (pick the right pack size) | ❌ | ❌ | ✅ |
| `wa_update_16` | Change the quantity of a product in the cart | ❌ | ✅ | ✅ |
| `wa_remove_27` | Remove a product from the cart | ❌ | ✅ | ✅ |
| `wa_update_22` | Change the quantity of a product in the cart | ❌ | ✅ | ✅ |
| `wa_add_00` | Add a product with an option to the cart (the open problem) | ❌ | ❌ | ❌ |

All episodes of the pilot (30 tasks × 6 policies) are also plain clips in `runs/gcp/webarena_pilot/20261215-065054/mp4/`, and the numbers are in its `summary.md`.

## B. Live demo

### Once, on the laptop

```bash
cd browser-control
source .venv/bin/activate
pip install -e ".[dev,train]"            # torch, transformers, peft (Apple GPU works)
gcloud auth login                         # as your Columbia account
```

`scripts/gcp/config.local.env` must say `PROJECT=coms6998-browser-control` and `ZONE=us-central1-c`.

### Before presenting (about 10 minutes)

Use two terminal windows, both in `browser-control/`.

**Terminal 1: VM, shop and tunnel**

```bash
export PROJECT=coms6998-browser-control ZONE=us-central1-c   # see "PROJECT/ZONE" below
scripts/gcp/vm.sh start      # the VM stops itself 8 h after each start
scripts/gcp/vm.sh shop       # starts the shop in Docker on the VM, ~1 min ("site up after ...")
scripts/gcp/vm.sh tunnel     # keep this window open: the shop is at http://localhost:7770
```

Check: open http://localhost:7770 in Chrome. You should see "One Stop Market".

**Terminal 2: the agent**

```bash
source .venv/bin/activate
python demo/run.py --webarena --check     # loads the model, runs one task headless
```

The first model load takes several minutes (about 8 on a MacBook Pro); later loads are faster. `--check` ends with ✅ or ❌: both mean the setup works. ❌ only means the agent got that task wrong.

### Presenting

```bash
python demo/run.py --webarena --compare --with-base --tour
```

A browser window docks on the left of the screen with the shop open; the terminal shows a menu of tasks. Pick one by number: the base model, then SFT, then RL try the same task in the visible browser. Each step prints the action, its target and the model's time, and every run ends with ✅ or ❌ from the same automatic cart check used in evaluation. `--tour` pauses on the shop before each run so you can talk about the site; press a key to go on.

Useful variations:

```bash
python demo/run.py --webarena --task wa_remove_27 --compare      # one task, SFT then RL
python demo/run.py --webarena --compare --step                   # you press n before every action
python demo/run.py --webarena --instruction 'Add 1 "Famous Gold Gift Box of Black" to my cart'
python demo/run.py --webarena --list                             # all 30 tasks
```

Each step takes about 3–4 s on a MacBook (the real site's pages are about twice as long a prompt as the mock shop's), so a task takes 15–40 s per model.

**Results on the Mac differ a little from the VM.** Without CUDA the model runs in bf16 with its weights rounded to 4-bit values, not in true 4-bit, so a few tasks come out differently (as with the mock demo). The menu holds tasks chosen from Mac runs; see [Which tasks to show](#which-tasks-to-show).

### Afterwards

Ctrl-C in terminal 1 closes the tunnel, then:

```bash
scripts/gcp/vm.sh stop       # stops billing for the GPU; nothing on the disk is lost
```

## Showing it from the VM instead

If the laptop can't run the model, run the agent on the VM, where it's about 3× faster (L4, 4-bit, as in the results). The VM has no screen, so the browser there is headless: the terminal shows each step and ✅/❌, and the clips show what happened.

```bash
scripts/gcp/vm.sh ssh
cd browser-control && source .venv/bin/activate
python demo/run.py --webarena --task wa_update_19 --compare --with-base --headless
```

Keep `scripts/gcp/vm.sh tunnel` running on the laptop to show the site itself in Chrome while you talk.

## Which tasks to show

From the pilot on the VM (L4, 4-bit, full observation, 30 tasks):

| Policy | Success | Add | Update quantity | Remove |
| --- | ---: | ---: | ---: | ---: |
| Base model | 0/30 | 0/16 | 0/7 | 0/7 |
| SFT | 10/30 | 0/16 | 5/7 | 5/7 |
| RL (GRPO + subgoal reward) | 10/30 | 0/16 | 6/7 | 4/7 |

Talking points: the base model never succeeds; the adapters trained only on the mock shop update and remove cart items on a real store zero-shot; adding a product with an option (searching a 104k-product catalog, then picking a radio option) fails for every model, which is the clear next step.

On a MacBook Pro (`demo/run.py --webarena --eval`, 2026-12-15; episodes in `runs/mac_webarena_rl` and `runs/mac_webarena_sft`): **RL 9/30, SFT 10/30**, the same pattern (add 0/16 for both). The task menu of `--webarena` uses tasks that went well on the Mac:

| Menu | Task | SFT (Mac) | RL (Mac) | Why show it |
| --- | --- | :---: | :---: | --- |
| 1 | `wa_update_16` change a quantity | ❌ | ✅ | RL succeeds where SFT doesn't |
| 2 | `wa_remove_27` remove an item | ✅ | ✅ | both adapters transfer, in 2 steps |
| 3 | `wa_update_22` change a quantity | ✅ | ✅ | a clean 4-step success |
| 4 | `wa_add_00` add a product with an option | ❌ | ❌ | the honest limit: the next step |

The base model solved none of the 30 tasks on the VM; it wasn't rerun on the Mac. Results can differ between machines (on the VM, `wa_update_16` succeeded for SFT too, and `wa_update_19` only for RL, which is why the replay of `wa_update_19` is the one to show for RL vs SFT). Run your planned tasks once with `--compare` on the presenting machine.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `billing to be enabled on project #crosswatch-...` or the wrong zone | Your shell exports `PROJECT`/`ZONE` for another project, and they override `config.local.env`. Run `export PROJECT=coms6998-browser-control ZONE=us-central1-c` in that terminal. |
| `ZONE_RESOURCE_POOL_EXHAUSTED` on `vm.sh start` | No free L4 in the zone right now. Retry in a minute or two; it usually clears quickly. |
| `Reauthentication failed` | `gcloud auth login` |
| `port 7770 is already in use` | An old tunnel is still open: `lsof -iTCP:7770 -sTCP:LISTEN`, then `kill <PID>`. It must be port 7770: Magento redirects to the address it was set up with. |
| `WebArena's shop doesn't answer at http://localhost:7770` | Start the tunnel (terminal 1). If the tunnel runs, run `scripts/gcp/vm.sh shop` again. |
| The first page load is slow, or the home page redirects once | Magento warms up its caches after a start; load http://localhost:7770 once before presenting. |
| The VM stopped by itself | It stops 8 h after each start. `vm.sh start`, then `vm.sh shop` again (containers don't survive a stop; the image does). |

## Remaking the replays

The replays re-run recorded episodes on the live site, so they're made on the VM, where the pilot's runs are:

```bash
scripts/gcp/vm.sh ssh
cd browser-control
R=runs/webarena_pilot/20261215-065054
.venv/bin/python demo/replay.py --images --video --out demo/out/webarena_v2 --task wa_update_19 \
  "Base model=$R/20261215-065919-base_full" "SFT=$R/20261215-070915-sft_full" \
  "RL (GRPO + subgoal)=$R/20261215-071836-rl_full"
.venv/bin/python demo/replay.py "$R/20261215-071836-rl_full" "$R/20261215-070915-sft_full"  # tasks where they differ
```

Then on the laptop: `gcloud compute scp --recurse --tunnel-through-iap --zone us-central1-c --project coms6998-browser-control browser-agent-gpu:browser-control/demo/out/webarena_v2 demo/out/`.

`replay.py` takes the site and task file from the first run's `config.yaml`, so the same command works for mock-shop runs. On WebArena it loads product images (`--images`), draws a larger cursor and target highlight (`--cursor-scale`, default 2.2), and labels the page as an unseen website.

To rerun the whole pilot (about 1 hour on the VM): `scripts/gcp/vm.sh webarena`, then `scripts/gcp/vm.sh fetch`; see `scripts/webarena/README.md`.
