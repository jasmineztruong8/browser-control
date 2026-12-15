# Demo

The demo shows the trained agent shopping in a real browser window. It gets a plain-English instruction, for example "I need five 1 L Plastic Water Bottles", and it searches, opens the product, picks the size, sets the quantity and adds the items to the cart.

The demo runs each task twice:

1. With the **SFT-only** model, which usually fails.
2. With the **RL-trained** model, which succeeds.

An automatic check prints ✅ or ❌ after each run. It's the same check used in our evaluation. Everything runs locally on a Mac, with no GPU server or GCP. The internet is only needed once, during setup, to download the model.

The guide has three parts:

- **Part 1** sets up your Mac. Do it once, before presentation day.
- **Part 2** checks that the demo works on your Mac. Also before presentation day.
- **Part 3** is what to do in the slot.

Every command runs in Terminal from the repo folder. The examples assume the repo is at `~/src/browser-control`; use your own path if it's elsewhere.

---


For the same agent on WebArena's real shopping site, see [WEBARENA.md](WEBARENA.md).

## Part 1: Set up your Mac (once, about 20 minutes)

You need an **Apple-silicon Mac** (M1 or later) with **16 GB+ of memory** and Python 3.10 or newer.

> **Intel Mac?** The demo still runs, but on the CPU. It's much slower, so time it in Part 2 before relying on it live.

### 1. Get the latest code

```bash
cd ~/src/browser-control
git checkout main
git pull
```

Check that `demo/run.py` exists. It arrived with PR #12.

### 2. Activate the project's Python environment

If the repo already has a `.venv` folder:

```bash
source .venv/bin/activate
```

If it doesn't, create one first:

```bash
python3 --version                    # must be 3.10 or newer
python3 -m venv .venv
source .venv/bin/activate
```

✔️ Your prompt now starts with `(.venv)`. You'll need to run `source .venv/bin/activate` in **every new Terminal window**.

### 3. Install the model libraries and the browser

Run this even if you've installed the project before. The demo needs the `train` extras (PyTorch, transformers, peft), which a basic install leaves out. If they're already installed, this finishes quickly.

```bash
pip install -e ".[dev,train]"
playwright install chromium
```

### 4. Put the two trained adapters in `checkpoints/`

These are the adapters from our 2026-11-29 runs. They are committed to the repository, so after `git pull` (step 1) they are already in place:

```
checkpoints/sft/               # SFT model (Condition A)
checkpoints/grpo_subgoal/      # RL model (Condition D, GRPO + subgoal rewards)
```

Each folder must contain `adapter_config.json` and `adapter_model.safetensors`. Check with:

```bash
ls checkpoints/sft checkpoints/grpo_subgoal
```

> If you have adapters with other names from the VM, for example `checkpoints/grpo_subgoal_v2`, you can copy or rename them to these two names. Or pass them explicitly with `--adapter <path> --baseline <path>`.

### 5. First run: download the base model

```bash
python demo/run.py --check
```

The first time, this downloads Qwen2.5-3B-Instruct, about 6 GB, so it takes a few minutes on good Wi-Fi. After that it's cached and loads in about 10 seconds. It runs the first menu task and ends with:

```
  Cart now:  4 × Bluetooth Speaker (Teal), 1 × Wireless Headphones (Black), 2 × Wired Headphones (Red)
  Expected:  4 × Bluetooth Speaker (Teal), 1 × Wireless Headphones (Black), 2 × Wired Headphones (Red)
  ✅ task complete  (4 steps, agent stopped, ...)
```

✔️ If you see ✅, setup is done.

---

## Part 2: Check it on your Mac (before presentation day, about 15 minutes)

The menu tasks were chosen because SFT failed and RL succeeded on Jasmine's MacBook in repeated runs. A different Mac can behave slightly differently, so confirm them on yours.

**1. Run the menu tasks.** Start the demo:

```bash
python demo/run.py --compare
```

Type `1` and watch both runs. Then do the same for `2` and `3`, and type `q` to quit. Each task should show **SFT ❌, then RL ✅**.

**2. Run them a second time.** Repeat step 1. The model picks its actions the same way every time, so results should repeat, but checking twice is cheap.

**3. Note any task that doesn't show SFT ❌ then RL ✅.** Avoid it live. Task 1 (teal speakers) and task 2 (blue travel mug) are the planned ones.

**4. Measure the full test set** (about 4 minutes, no browser window):

```bash
python demo/run.py --eval
```

Note the last lines, the RL model's success out of 47 and the time per step, then run it for the SFT model:

## Side-by-side replay: decisions and tokens per step

`demo/replay.py` plays back recorded test episodes of several agents next to each other on the same task. Each column shows the shop page with a cursor that moves to the element the agent picked and clicks or types there. Below the page it shows the model's action, the element it targets, the prompt tokens the model read for that step, a log of every step with its token count, and a running token total. At the end it shows whether the cart matches the goal.

It needs no model or GPU. A rollout's `trajectories.jsonl` already holds each step's observation, reply and token count. The script re-runs the recorded actions on the mock shop to take screenshots, and warns if a page differs from the recording. The output is `demo/out/<task>.html`, a self-contained player: space plays, the arrow keys step, and it fits any screen. Add `--video` to also get `demo/out/<task>.mp4` (1920×1080, about 30 s, needs `ffmpeg`).

```bash
# Which tasks show a difference? Lists tasks where the runs disagree, then the largest token gaps
python demo/replay.py --suggest "Full prompt=runs/gcp/<ts>-tok_baseline_s0_test" \
                                "Token-optimized=runs/gcp/<ts>-tok_combined_s0_test"

# Player plus video for one task; 2 to 5 runs, each LABEL=RUN_DIR
python demo/replay.py --task add_pens_10pack_x5 --video \
  "SFT · full prompt=runs/gcp/<ts>-tok_baseline_s0_test" \
  "SFT · token-optimized=runs/gcp/<ts>-tok_combined_s0_test" \
  "RLOO=runs/demo_rloo" "GRPO + subgoal=runs/demo_grpo_subgoal"
```

Any folder written by `python -m browser_agent.rollout` works as a run, and so does `demo/run.py --eval --save <folder>`. To get runs for the RL adapters, use one of these:

- **On the GPU VM, with the adapters in `checkpoints/`**, greedy on the 47 test tasks, as in the results. Each run takes about 5 minutes:

  ```bash
  for c in sft rloo grpo_binary grpo_subgoal; do
    python -m browser_agent.rollout --config experiments/configs/rloo.yaml --set run.name=demo_$c \
      tasks.path=data/tasks/mock_shop_v2.json tasks.split=test policy.adapter_path=checkpoints/$c \
      policy.temperature=0
  done   # then on your machine: scripts/gcp/vm.sh fetch
  ```

- **On a Mac with the adapters:** `python demo/run.py --eval --adapter checkpoints/rloo --save runs/demo_rloo`. It applies the same NF4 rounding as the live demo.
- **No adapters at hand:** train them again on the VM, about 1.7 hours each at the 5,000-interaction budget. Use `training.init_checkpoint=checkpoints/<sft adapter>` and `run.name=<condition>`, as in [results/v2_sft_vs_rl](../results/v2_sft_vs_rl/README.md#reproducing).

Labels are free text, so say what differs: the training method, the prompt, or both. A run evaluated with a different prompt variant needs the same observation and prompt overrides it was trained with. `scripts/token_ablation.sh` (on the `feature/token-optimization` branch) shows them for each variant.

## Measured on a MacBook Pro (M5 Pro, 48 GB)
```bash
python demo/run.py --eval --adapter checkpoints/sft
```

On Jasmine's MacBook the result was RL **28/47** and SFT **16/47**, at about **0.4 s per step**. Slide 7 quotes those numbers. If yours are different, update slide 7 to your numbers, because you'll be presenting on your machine.

**5. Record the backup video.** See [Recording the backup video](#recording-the-backup-video).

---

## Part 3: In the presentation slot

### About 10 minutes before

```bash
cd ~/src/browser-control
source .venv/bin/activate
python demo/run.py --check          # warm-up, ends with ✅
python demo/run.py --compare --step # leave it waiting at the menu; n = next step
```

You'll see the menu:

```
Tasks (held-out product variants, never targets during training):
  1. Update my cart so it has 4 of the Bluetooth Speaker (Teal). Leave the other items unchanged.
  2. Take the Ceramic Travel Mug (Blue) out of my cart. Leave the rest.
  3. Set the quantity of the Wireless Earbuds (White) in my shopping cart to 1.
  or type your own instruction, or q to quit
>
```

**Leave it at the `>` prompt.** Then set up the screen:

- Make the Terminal font big: press **Cmd +** a few times.
- The Chromium window docks itself at the **left edge, full height, 60% of the screen wide**. Put Terminal in the free strip on the right, so the room sees both. `--window 0.73` makes the browser wider, `--window 0` leaves the window where Chromium puts it.
- Turn on Do Not Disturb, so no notifications pop up.

### The demo, about 2–3 minutes

When slide 7 ("Live demo") is up, switch to Terminal.

| You do | The screen shows | You say |
| --- | --- | --- |
| Type `1` and press Enter | The task text and the starting cart (2 teal speakers, headphones) appear; the shop opens at that cart and waits | "One plain-English instruction: make it four teal speakers. This product variant was never a target during training." Press **n**. |
| Press **n** for each step (6) | **SFT run.** Searches for the speaker, opens the product page, picks Teal, types 4 in the quantity box, Add to Cart, stop. The cart now has 6 speakers. Terminal ends with `❌ task not completed`. | "This is the model after imitating add-to-cart demos of the old catalog. It does the one thing it saw: adds four more. It never looked at the cart." |
| Press **n** for each step (4) | **RL run.** Opens the cart → types 4 into the speaker's quantity → Update → stop. The element about to be acted on is outlined in orange before each press. Terminal ends with `✅ task complete`. | "Same model after RL. It edits the cart line in place and stops. The ✅ comes from the automatic check, not from us." |
| (back at the menu) | | "On all 47 test tasks this model succeeds on 24, against 9 for SFT, at about a second per step on this MacBook Air." (Use your numbers from Part 2.) |
| **Only if there's time:** type `2` | Blue travel mug removal. SFT removes the blue mug and then the black one too. RL removes only the blue one, in 3 steps. | "A removal with two near-identical items in the cart. The demos never had that, so SFT can't tell them apart. Removals are where RL improved the most." |

Then switch back to the slides and continue with slide 8 (results).

---

## If something goes wrong

| Problem | What to do |
| --- | --- |
| `ModuleNotFoundError: No module named 'pydantic'` (or another module) | The environment isn't active. Run `source .venv/bin/activate` and try again. |
| `No module named 'torch'` | The `train` extras aren't installed. Run `pip install -e ".[dev,train]"` (Part 1, step 3). |
| `error: no RL adapter at .../checkpoints/grpo_subgoal` | The adapters aren't in place. See Part 1, step 4. |
| `Executable doesn't exist` (Playwright / Chromium) | Run `playwright install chromium`. |
| The agent fails a task live | Say so honestly: "About 4 in 10 test tasks still fail." Then type another menu number you checked in Part 2. |
| A run seems stuck | Press **Ctrl-C** (it stops cleanly), then run `python demo/run.py --compare` again. The model loads in about 10 s. |
| Nothing starts at all | Play the backup recording and say it's a recording. |

---

## Recording the backup video

1. Get to the menu with both windows arranged, as in Part 3.
2. Open **QuickTime Player** → **File → New Screen Recording** → record the entire screen.
3. Type `1` and narrate as in the table above. Optionally, also type `2`.
4. Stop the recording from the menu-bar icon and save it on the Desktop.
5. Watch it once to check that the Terminal text is readable.

---

## Reference

### All commands

Run these from the repo folder with the environment active.

| Command | What it does |
| --- | --- |
| `python demo/run.py --compare` | **The demo.** A menu of tasks; each runs with SFT first, then RL. |
| `python demo/run.py --compare --step` | The demo, paced by hand. The shop opens in Chromium as soon as the model is loaded, before the menu, so you can show the site. Its cart already holds menu task 1's starting items (2 teal speakers, 1 black wireless headphones, 2 red wired headphones): show that cart during the tour, and starting task 1 changes nothing on screen. Browse freely, every task starts from a fresh page with its own cart. Each run then opens at the starting cart and waits (look, don't click: the model has already read that page); before every action it shows the chosen action, outlines the target in orange and waits. **n** runs the step, **c** continues on its own, **q** quits. |
| `python demo/run.py --compare --tour` | The demo with only the pause on the open shop before each run. |
| `python demo/run.py --compare --step --with-base` | Same, but each task runs three times: the untrained base model first, then SFT, then RL. The base model gives up after one step on the menu tasks, so it adds about 10 s. |
| `python demo/run.py` | Same menu, RL model only. |
| `python demo/run.py --check` | Warm-up: loads the model and runs one task without a browser window. |
| `python demo/run.py --task update_pens_10pack_5_to_2 --compare` | Run one specific task. |
| `python demo/run.py --instruction "Add two blue Ceramic Travel Mugs to the cart"` | Free-text instruction on an empty cart. It shows the final cart but has no automatic ✅/❌. |
| `python demo/run.py --list` | List all 47 test tasks. |
| `python demo/run.py --eval` | Run all 47 test tasks without a browser window, then print the success rate and timing. |

Extra options:

- `--step` waits for a key before every action, `--tour` only once per run on the open shop (see the table above).
- `--with-base` adds a run of the untrained base model (LoRA switched off) before the adapter runs.
- `--window FRACTION` docks the browser at the left edge, full height, this fraction of the screen wide (default 0.6). `0` turns the docking off.
- `--adapter PATH` and `--baseline PATH` choose the RL and SFT adapters.
- `--adapter none` runs the untrained base model.
- `--pause 0` removes the 0.6 s pause between steps.
- `--headless` hides the browser.

### Measured on Jasmine's MacBook (M5 Pro, 48 GB)

These numbers come from `python demo/run.py --eval` on all 47 held-out test tasks. The L4 row is the GPU result from [results/v2_sft_vs_rl](../results/v2_sft_vs_rl/README.md). The logs are in [results/demo_eval_mac](../results/demo_eval_mac/README.md).

| | SFT (`checkpoints/sft`) | RL (`checkpoints/grpo_subgoal`) |
| --- | ---: | ---: |
| Test success, MacBook | 16/47 (34%) | **28/47 (60%)** |
| Test success, L4 GPU (4-bit) | 19/47 (40%) | 29/47 (62%) |
| Add / update / remove / swap | 7 / 7 / 2 / 0 | 7 / 14 / 7 / 0 |
| Mean steps per task | 6.6 | 5.4 |
| Invalid-action rate | 13% | 8% |
| Model time per step | 0.42 s | 0.41 s |

- **Differences from the L4 row:** greedy decoding of the 4-bit model on the L4 also varies by a few tasks between runs, so the gaps are within noise.
- **Menu tasks** (`SHOWCASE` in `run.py`): the three shown were checked with two repeated `--compare` runs on the presenting MacBook Air (M5, 24 GB, 2026-12-07). Every time, SFT failed and RL succeeded. Two of the original five were dropped from the menu after those checks: `add_plastic_bottle_1l_x5` failed for both models on the Air (and passed for both with `--no-nf4`), and `update_pens_10pack_5_to_2` was inconsistent. Both still run with `--task`. On that Air the eval gave RL 24/47 and SFT 9/47 at about 0.9 s per step.
- **Styling**: the shop's look (`fixtures/mock_shop.html`, CSS only) was refreshed for the demo. The agent reads roles, labels and page text, none of which changed; `text-transform` is deliberately avoided because it alters `innerText`.

### How it runs on a Mac

- **No 4-bit on a Mac:** the 4-bit library (bitsandbytes) needs an NVIDIA GPU, so on a Mac the model runs in bf16 on the Mac's GPU (or on the CPU on an Intel Mac). It needs about 8 GB of free memory.
- **Matching training:** the adapters were trained against the 4-bit model, so the script rounds the base weights to the same 4-bit (NF4) values. Without that rounding, the RL model drops from 28/47 to 25/47. `--no-nf4` turns it off.
- **On an NVIDIA GPU**, the script loads the model in real 4-bit, as in training.
