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
| `checkpoints/sft_v1/` | A. SFT on the original catalog (40%) | Comparison with `--compare` |

The script finds these folders by default. Each one holds `adapter_config.json` and `adapter_model.safetensors`.

The demo runs:

- **On a CUDA GPU** in 4-bit, as in training.
- **On an Apple-silicon Mac** in bf16 on the Mac's GPU. bitsandbytes 4-bit needs CUDA. This needs about 8 GB of free memory.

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

## Measured on a MacBook Pro (M5 Pro, 48 GB), bf16

| Measurement | Base model | RL adapter (D) |
| --- | --- | --- |
| Model load | 3–5 s | |
| Model time per step | 0.49 s | |
| Full test set (47 tasks, `--eval`) | 3 min 52 s | |
| Test success | 0/47 (L4, 4-bit: 1/47) | |

The RL column is filled in once the adapters are here. Run `--eval` and copy its last lines.

## Presenter script (about 2 minutes)

1. **Before the slot.** Run `python demo/run.py --check`, so the model is downloaded, cached and warm. Leave the terminal open at the menu: `python demo/run.py --compare`.
2. **Set up the task (15 s).** "Our agent shops from a plain-English instruction. This task targets a product variant it never saw as a target during training."
3. **Run the comparison (60–90 s).** Pick a task where SFT fails and RL succeeds.
   - With SFT only, the agent guesses: wrong product, wrong variant, or it stops early. The check prints ❌.
   - With the RL adapter, it reads the page, picks the right variant and fixes the quantity. The check prints ✅ and the expected cart matches.
4. **Close with the evidence (15 s).** "Across all 47 held-out test tasks this adapter succeeds on N, at about 0.5 s per step on this laptop." Use the numbers from `--eval`.

### If something goes wrong

- **The agent fails live.** Say so, because that's an honest result: about 4 in 10 test tasks still fail. Pick the next menu task, or play the backup recording.
- **The model or browser won't start.** Play the backup recording, and label it as a recording.
- **Interrupt a run** with Ctrl-C. The script stops cleanly.

### Backup recording

Record the whole presenter script with QuickTime: File → New Screen Recording. Capture both the terminal and the browser window. Use the same tasks you'll show live.
