# Demo

You type a shopping instruction, and the trained agent carries it out in a visible Chromium window on the mock shop. You can watch it search, open the right product, pick the variant, set the quantity and edit the cart. The terminal prints each step: the model's action, the element it targets, and how long the model took. The page outlines that element just before the action runs.

For a task from the task set, the result is decided by the same automatic check used in evaluation: the final cart must exactly match the expected cart.

## Setup

These steps go on top of the main setup in the repository README.

```bash
pip install -e ".[train]"
```

Then put the trained adapters in `checkpoints/`:

| Folder | Condition | Role in the demo |
| --- | --- | --- |
| `checkpoints/grpo_subgoal/` | D. GRPO with subgoal rewards (best on test, 62%) | The agent |
| `checkpoints/sft/` | A. SFT on the original catalog (40%) | Comparison with `--compare` |

The script finds these folders by default. Each one holds `adapter_config.json` and `adapter_model.safetensors`.

The demo runs:

- **On a CUDA GPU** in 4-bit, as in training.
- **On an Apple-silicon Mac** in bf16 on the Mac's GPU, because bitsandbytes 4-bit needs CUDA. This needs about 8 GB of free memory. The adapters were trained against the 4-bit model, so the script rounds the base weights to the same 4-bit (NF4) values bitsandbytes would produce. Without that, the RL adapter drops from 28/47 to 25/47. `--no-nf4` turns the rounding off.

The first run downloads Qwen2.5-3B-Instruct (about 6 GB).

## Running it

```bash
python demo/run.py                  # menu of held-out tasks, or type your own instruction
python demo/run.py --compare        # same menu; each task runs with SFT first, then RL
python demo/run.py --task update_pens_10pack_5_to_2 --compare
python demo/run.py --instruction "Add two blue Ceramic Travel Mugs to the cart"
python demo/run.py --list           # all 47 test tasks
python demo/run.py --check          # headless: loads the model and runs one task
python demo/run.py --eval           # headless: every test task, success rate and timing
```

More options:

- `--adapter none` runs the base model.
- `--pause 0` removes the pause between steps.
- `--headless` hides the browser.

### Free-text instructions

A free-text instruction starts with an empty cart. It has no automatic check, so the script only shows the final cart.

The model was trained on the shop's own products. Instructions about them, such as mugs, bottles, speakers, pens and t-shirts, are the representative use case.

## Measured on a MacBook Pro (M5 Pro, 48 GB)

These numbers come from `python demo/run.py --eval`, which runs all 47 held-out test tasks with greedy decoding. They use bf16 with NF4 rounding. The L4 column is the 4-bit result from [results/v2_sft_vs_rl](../results/v2_sft_vs_rl/README.md).

| | Base model | A. SFT (`sft`) | D. GRPO + subgoal (`grpo_subgoal`) |
| --- | ---: | ---: | ---: |
| Test success, this Mac | 0/47 | 16/47 (34%) | **28/47 (60%)** |
| Test success, L4 4-bit | 1/47 | 19/47 (40%) | 29/47 (62%) |
| `add_to_cart` / `update_quantity` / `remove_item` / `swap_item` | 0 / 0 / 0 / 0 | 7 / 7 / 2 / 0 | 7 / 14 / 7 / 0 |
| Mean steps per task | 7.1 | 6.6 | 5.4 |
| Invalid-action rate | 15% | 13% | 8% |
| Model time per step | 0.49 s | 0.42 s | 0.41 s |

Other measurements on this Mac:

- **Model load:** 3–8 s. The NF4 rounding is included in that time.
- **Full `--eval`:** 2–4 minutes.
- **Live demo:** a task takes roughly 5–15 s with the default 0.6 s pause per step.

Greedy decoding of the 4-bit model on the L4 also varies by a few tasks between runs (see the results README). So the differences from the L4 column are within that noise.

**Menu tasks.** Every task in the menu (`SHOWCASE` in `run.py`) was checked with two repeated `--compare` runs on this Mac. Each time, the SFT adapter failed and the RL adapter succeeded. Four of the five tasks also showed that pattern on the L4.

## Presenter script (about 2 minutes)

1. **Before the slot.** Run `python demo/run.py --check`, so the model is downloaded, cached and warm. Leave the terminal open at the menu: `python demo/run.py --compare`.
2. **Set up the task (15 s).** "Our agent shops from a plain-English instruction. This task targets a product variant it never saw as a target during training."
3. **Run the comparison (60–90 s).** Menu task 1 is the 1 L Plastic Water Bottle task.
   - **SFT only:** the agent picks the size over and over, never adds anything, and runs out of steps. The check prints ❌.
   - **RL adapter:** it searches, opens the product, picks the size, sets the quantity to 5, adds the bottles to the cart and stops, in 6 steps. The check prints ✅.
   - **If you have time,** run task 2 (Gel Pens). SFT wanders onto the product page, while RL goes straight to the cart and edits the quantity.
4. **Close with the evidence (15 s).** "Across all 47 held-out test tasks, the RL adapter succeeds on 28 on this laptop and the SFT adapter on 16, at about 0.4 s per step." Use the numbers from `--eval`.

### If something goes wrong

- **The agent fails live.** Say so, because that's an honest result: 4 in 10 test tasks still fail, and `swap_item` is never solved. Pick the next menu task, or play the backup recording.
- **The model or browser won't start.** Play the backup recording, and label it as a recording.
- **Interrupt a run** with Ctrl-C. The script stops cleanly.

### Backup recording

Record the whole presenter script with QuickTime: File → New Screen Recording. Capture both the terminal and the browser window. Use the same tasks you'll show live.
