#!/usr/bin/env bash
# Train on WebArena's shopping site itself and evaluate on the pilot's 30 held-out test tasks.
# Run ON the GPU VM (scripts/gcp/vm.sh webarena-train starts it in tmux).
#
#  1. start the shop; build train/val tasks on products not in the test set
#  2. replay every scripted demo once (validate_tasks.py): drop tasks whose reset or demo fails,
#     keep the demos for SFT
#  3. SFT on those demonstrations (webarena_sft.yaml)
#  4. evaluate the new adapter greedily on the 30 test tasks, with a video per episode
#  5. write summary.md next to the zero-shot pilot's numbers
#
# Settings: N_TRAIN_ADD/N_TRAIN_UPDATE/N_TRAIN_REMOVE, N_VAL_ADD/N_VAL_UPDATE/N_VAL_REMOVE, EPOCHS.
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=.venv/bin/python
if docker info >/dev/null 2>&1; then export DOCKER=docker; else export DOCKER="sudo docker"; fi
export WEBARENA_SHOP_CONTAINER=webarena-shopping
OUT="runs/webarena_train/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$OUT"
TEST=data/tasks/webarena_pilot.json
TASKS=data/tasks/webarena_v1.json
DEMOS=runs/webarena_train/demos.jsonl  # validated demos, shared by every rerun
log() { echo; echo "== $(date +%H:%M:%S) $*"; }

log "Starting the shopping site"
bash scripts/webarena/start_shop.sh | tail -2

if [[ ! -f "$TASKS" ]]; then
  log "Building train tasks"
  $PY scripts/webarena/make_pilot_tasks.py --container "$WEBARENA_SHOP_CONTAINER" --seed 1 \
    --split train --prefix wa_train --exclude "$TEST" --out "$OUT/train.json" \
    --add "${N_TRAIN_ADD:-120}" --update "${N_TRAIN_UPDATE:-40}" --remove "${N_TRAIN_REMOVE:-40}" \
    2>&1 | tail -2
  log "Building val tasks"
  $PY scripts/webarena/make_pilot_tasks.py --container "$WEBARENA_SHOP_CONTAINER" --seed 2 \
    --split val --prefix wa_val --exclude "$TEST" "$OUT/train.json" --out "$OUT/val.json" \
    --add "${N_VAL_ADD:-12}" --update "${N_VAL_UPDATE:-6}" --remove "${N_VAL_REMOVE:-6}" \
    2>&1 | tail -2
  $PY - "$OUT/train.json" "$OUT/val.json" "$TEST" "$TASKS" <<'PY'
import json, sys
*parts, out = sys.argv[1:]
tasks = [t for p in parts for t in json.load(open(p))["tasks"]]
site = json.load(open(parts[0]))["site"]
json.dump({"version": "webarena_v1", "site": site, "tasks": tasks}, open(out, "w"), indent=2)
from collections import Counter
print("tasks:", dict(Counter((t["split"], t["family"]) for t in tasks)))
PY
fi

if [[ ! -f "$DEMOS" ]]; then
  log "Validating tasks (one scripted demo each)"
  $PY scripts/webarena/validate_tasks.py "$TASKS" --demos "$DEMOS.tmp" 2>&1 | tail -25
  mv "$DEMOS.tmp" "$DEMOS"
fi

if [[ -f checkpoints/webarena_sft/adapter_config.json ]]; then
  log "Skip SFT (checkpoints/webarena_sft exists)"
else
  log "SFT on WebArena demonstrations"
  $PY -m browser_agent.training.sft --config experiments/configs/webarena_sft.yaml \
    --set run.output_dir="$OUT" training.epochs="${EPOCHS:-3}" training.demos_path="$DEMOS" \
    2>&1 | grep -v "pipe closed" | tee "$OUT/sft.log" | tail -15
fi

log "Test: SFT on WebArena, 30 held-out tasks"
$PY -m browser_agent.rollout --config experiments/configs/webarena_pilot.yaml --set tasks.path="$TEST" \
  run.output_dir="$OUT" run.name=webarena_sft_test env.record_video_dir="$OUT/videos_webarena_sft" \
  env.block_external_requests=true policy.name=hf policy.temperature=0 \
  policy.adapter_path=checkpoints/webarena_sft 2>&1 | grep -v "pipe closed" | tail -4

log "Report"
$PY scripts/webarena/pilot_report.py "$OUT"
head -30 "$OUT/summary.md"
echo
echo "Training done: $OUT"
